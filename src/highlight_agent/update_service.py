"""One update per editor. Only an issued local document may request a handoff."""
from contextlib import suppress
from importlib import metadata
import json
import re
import secrets
import threading
import time

import fastapi
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from . import update_install as install, update_restart as restart, update_source as source
from .update_source import Failure, require


BASE = '/editor/update'
HEX = re.compile('[a-f0-9]{64}')
BUSY = '编辑器还有任务在运行，请完成后重试。'
PROJECT = '请先保存项目并关闭所有项目标签，再重试。'
INVALID = '页面或更新已失效，请重新检测。'


def local(request, port, *, health=False):
    headers = request.headers
    host = headers.get('host', '').lower()
    origin = headers.get('origin')
    return (bool(request.client) and request.client.host in ('127.0.0.1', '::1')
            and host in (f'127.0.0.1:{port}', f'localhost:{port}', f'[::1]:{port}')
            and (origin == 'http://' + host or (health and origin is None))
            and headers.get('sec-fetch-site', 'same-origin') == 'same-origin'
            and not any(h.lower().startswith(('forwarded', 'x-forwarded-', 'x-real-ip')) for h in headers)
            and (not hasattr(headers, 'getlist') or all(len(headers.getlist(k)) <= 1 for k in ('host', 'origin'))))


def parse(raw):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError
        return obj
    data = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(data, dict) or data.get('action') not in ('status', 'check', 'apply'):
        raise ValueError
    fields = {'page', 'ticket'} if data['action'] == 'apply' else {'page'}
    if set(data) != fields | {'action'} or not all(HEX.fullmatch(data[k]) for k in fields):
        raise ValueError
    return data


def idle(pages, page):
    require(len(pages.pages) == 1 and page in pages.pages.values(), '请先关闭其他编辑器页面，再重试。')
    require(not page.closing and not page.inflight and not page.streams and not page.transfer, BUSY)
    ui = pages.ui
    queue = ui.app._queue
    require(not ui._TASK_JOBS and not any(getattr(queue, 'active_jobs', []) or []) and not any(
        q.queue or q.current_concurrency for q in queue.event_queue_per_concurrency_id.values()), BUSY)
    state = page.live(ui)
    if getattr(page, 'state', None) is not None:
        require(not (page.state[ui.project_stage._id] or {}).get('pending'), BUSY)
    require(state is None or isinstance(state, dict), PROJECT)
    source_state = (state or {}).get('_source', {})
    require(not source_state.get('uploading') and not source_state.get('thumb_target'), BUSY)
    require(not state or (not state.get('tasks') and not state.get('active_task')), PROJECT)
    require(not page.draft or not page.draft.ticket, '请先处理暂存项目。')


class Barrier:
    """Serialize admission with the final idle check, including requests not yet in Gradio's queue."""
    def __init__(self, app, updates):
        self.app, self.updates = app, updates

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['path'] in (BASE + '/health', BASE + '/accept'):
            return await self.app(scope, receive, send)
        manager = self.updates
        count = scope['method'] != 'GET' and scope['path'] != BASE
        with manager.pages.lock:
            config_probe = scope['method'] == 'GET' and scope['path'] == '/config' and local(
                fastapi.Request(scope), manager.port, health=True)
            locked = manager.pages.switching or not (manager.accepted or config_probe)
            if not locked and count:
                manager.requests += 1
        if locked:
            return await JSONResponse({'message':'服务正在重启。'}, status_code=503)(scope, receive, send)
        try:
            return await self.app(scope, receive, send)
        finally:
            if count:
                with manager.pages.lock:
                    manager.requests -= 1


class Updates:
    def __init__(self, pages, version, port, lease=None):
        self.pages, self.port, self.lease = pages, port, lease
        self.current = version.removeprefix('v')
        self.lock = threading.RLock()
        self.requests = 0
        self.server = self.prepared = self.worker = None
        self.phase, self.message = 'idle', ''
        self.available = self.commit = self.ticket = ''
        self.boot_ticket = self.secret = self.running_commit = ''
        self.rolled_back = self.closed = False
        if lease and lease.handoff:
            self.boot_ticket, self.secret, rollback = lease.handoff.split(':')
            self.rolled_back = rollback == '1'
            if self.rolled_back:
                self.phase, self.message = 'failed', '新版启动失败，已回滚。请重新检测。'
            else:
                dist, = metadata.distributions(path=[str(install.installed_root())], name='highlight-agent')
                url = json.loads(dist.read_text('direct_url.json'))['url']
                self.running_commit = url.removeprefix('https://codeload.github.com' + source.REPO + '/zip/')
                require(source.SHA.fullmatch(self.running_commit) and dist.version == self.current)
        self.accepted = not self.secret

    def status(self):
        with self.lock:
            return dict(phase=self.phase, message=self.message, current=self.current, available=self.available,
                        commit=self.commit, ticket=self.ticket)

    def progress(self, phase, message):
        with self.lock:
            if self.closed:
                raise Failure('页面已关闭。')
            self.phase, self.message = phase, message

    def check(self):
        with self.lock:
            if self.phase in ('idle', 'current', 'failed') and not self.closed:
                self.available = self.ticket = self.commit = ''
                self.progress('checking', '正在检测 GitHub main…')
                self.worker = threading.Thread(target=self._run, name='editor-update', daemon=True)
                self.worker.start()
            return self.status()

    def prepare(self):
        source.online()
        require(self.server is not None and self.lease is not None, install.UNSUPPORTED)
        install.installed_root()
        release = source.discover(self.current)
        if not release:
            return None
        with self.lock:
            self.available, self.commit = release.version, release.commit
        return install.prepare(self.current, release, self.progress)

    def _run(self):
        try:
            prepared = self.prepare()
            with self.lock:
                if self.closed:
                    if prepared:
                        prepared.discard()
                    return
                if not prepared:
                    self.available = self.current
                    self.progress('current', '没有更高的正式版本。')
                else:
                    self.prepared, self.ticket = prepared, secrets.token_hex(32)
                    self.progress('ready', '更新已就绪')
        except Exception as exc:
            with self.lock:
                self.phase = 'failed'
                self.message = str(exc) if isinstance(exc, Failure) else '更新检查或校验失败，请检查网络和安装目录后重试。'

    def owner(self, token):
        with self.pages.lock:
            page = next((p for p in self.pages.pages.values() if p.issued and p.token == token), None)
            require(page and not page.closing and not self.pages.stopping and not self.pages.switching, INVALID)
            page.seen = time.monotonic()
            return page

    def confirm(self, page, ticket):
        from . import model_fetch, runtime_setup
        with self.lock:
            require(self.phase == 'ready' and self.prepared and self.ticket == ticket
                    and self.server and self.lease and not self.closed, INVALID)
            try:
                self.prepared.verify()
            except Exception as exc:
                self.progress('failed', str(exc) if isinstance(exc, Failure) else install.CHANGED)
                bad, self.prepared, self.ticket = self.prepared, None, ''
                with suppress(Exception):
                    bad.discard()
                return self.status()
            pages = self.pages
            with pages.lock:
                require(not self.requests and not pages.stopping and not pages.switching, BUSY)
                # No handler can enter Pages.using/action between this check and shutdown.
                require(pages.ui._job_lock.acquire(blocking=False), BUSY)
                try:
                    idle(pages, page)
                finally:
                    pages.ui._job_lock.release()
                require(model_fetch.guard.acquire(blocking=False), BUSY)
                try:
                    require(not model_fetch.active and runtime_setup.snapshot()[0] != 'running', BUSY)
                finally:
                    model_fetch.guard.release()
                self.lease.reserve()
                pages.switching = True
                self.progress('restarting', '正在重启编辑器…')
                self.server.should_exit = True
            return self.status()

    async def command(self, request: fastapi.Request):
        if not local(request, self.port):
            raise fastapi.HTTPException(403)
        try:
            if (request.url.query or request.headers.get('content-type') != 'application/json'
                    or not 0 < int(request.headers.get('content-length', '0')) <= 512):
                raise ValueError
            data = parse(await request.body())
            page = self.owner(data['page'])
            if data['action'] == 'apply':
                result = await run_in_threadpool(self.confirm, page, data['ticket'])
                if result['phase'] == 'restarting':
                    # Only the mounted Gradio app owns the browser heartbeat. Wake it on its own loop.
                    for route in request.app.routes:
                        mounted = getattr(route, 'app', None)
                        stop = getattr(mounted, 'stop_event', None)
                        if getattr(route, 'path', None) in ('', '/') and callable(getattr(stop, 'set', None)):
                            stop.set()
                return result
            if data['action'] == 'check':
                return self.check()
            return self.status()
        except (TypeError, ValueError, KeyError):
            raise fastapi.HTTPException(400) from None
        except Failure as exc:
            return JSONResponse({'message':str(exc)}, status_code=409)

    async def health(self, request: fastapi.Request):
        if not local(request, self.port, health=True):
            raise fastapi.HTTPException(403)
        data = dict(ready=self.accepted and not self.pages.switching and not self.pages.stopping,
                    current=self.current, commit=self.running_commit, rolled_back=self.rolled_back,
                    ticket=self.boot_ticket, proof=restart.proof(self.secret) if self.secret else '')
        return JSONResponse(data, headers={'Cache-Control':'no-store'})

    async def accept(self, request: fastapi.Request):
        if not local(request, self.port) or request.headers.get('content-length') != '64' or not self.secret:
            raise fastapi.HTTPException(403)
        if not secrets.compare_digest(await request.body(), self.secret.encode('ascii')):
            raise fastapi.HTTPException(403)
        self.accepted = True
        return {'ready':True}

    def mount(self, app):
        app.add_middleware(Barrier, updates=self)
        for path, method, endpoint in (('', 'POST', self.command), ('/health', 'GET', self.health),
                                       ('/accept', 'POST', self.accept)):
            app.add_api_route(BASE + path, endpoint, methods=[method], include_in_schema=False)

    def serve(self, app):
        import uvicorn
        options = dict(host='127.0.0.1', port=self.port, proxy_headers=False, access_log=False)
        if not self.lease:
            return uvicorn.run(app, **options)
        self.server = uvicorn.Server(uvicorn.Config(app, **options, timeout_graceful_shutdown=10))
        returned = False
        try:
            self.server.run()
            returned = True
        except KeyboardInterrupt:
            # Like uvicorn.run(), treat a re-raised Ctrl+C as a normal editor exit.
            pass
        finally:
            with self.lock:
                self.closed = True
                if not returned and self.phase == 'restarting':
                    self.phase, self.ticket, self.message = 'failed', '', '编辑器已退出，未执行更新。'
                if self.phase != 'restarting' and self.prepared:
                    with suppress(Exception):
                        self.prepared.discard()

    def finish(self):
        if self.phase == 'restarting' and self.closed and self.lease.exclusive:
            try:
                restart.activate(self.prepared, self.current, self.port, self.ticket)
            except Exception as exc:
                raise restart.StartupError('未能重启，请检查端口与虚拟环境后手动启动。') from exc
