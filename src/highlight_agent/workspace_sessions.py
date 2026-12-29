"""Ownership follows a Gradio document, never a project, pathname or global last run."""
import asyncio
import contextvars
import json
import secrets
import threading
import time
import weakref
from contextlib import asynccontextmanager, contextmanager, suppress
from pathlib import Path

import fastapi
import gradio as gr
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders

from . import upload_cache
from .frontend.editor_sessions import _local_editor
from .frontend.timeline_state import _active, _cur_task, _input_path
from .workspace_drafts import Draft, slot_name
from .workspace_store import InUse, Tree, sweep


_current = contextvars.ContextVar('editor_page', default=None)
IDLE = 180
DISCONNECTED = 75
SWEEP = 300


EARLY_LEAVE = b"""<script>
window.addEventListener('beforeunload', e => window.NLE?.confirmLeave?.(e), true);
</script>"""


class EditorIndex:
    """Install the leave prompt before Gradio binds its stream shutdown."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['method'] != 'GET' or scope['path'] != '/':
            return await self.app(scope, receive, send)
        # Gradio normally compresses the shell before returning it to the parent.
        headers = [(k, v) for k, v in scope['headers'] if k.lower() != b'accept-encoding']
        start = None

        async def before_client(message):
            nonlocal start
            if message['type'] == 'http.response.start' and message['status'] == 200:
                meta = MutableHeaders(scope=message)
                if meta.get('content-type', '').split(';')[0] == 'text/html' and 'content-encoding' not in meta:
                    start = message
                    return
            if start is not None:
                if message['type'] == 'http.response.body' and not message.get('more_body'):
                    content = message.get('body', b'')
                    if b'<head>' in content:
                        body = content.replace(b'<head>', b'<head>' + EARLY_LEAVE, 1)
                        message = dict(message, body=body)
                        meta = MutableHeaders(scope=start)
                        meta['content-length'] = str(len(body))
                        if 'etag' in meta:
                            del meta['etag']
                await send(start)
                start = None
            await send(message)

        return await self.app(dict(scope, headers=headers), receive, before_client)


def current_page():
    return _current.get()


def runs_dir(ui):
    page = current_page()
    if page is None:
        return ui.RUNS_DIR  # Non-web callers and direct unit tests.
    return page.runs_root()


class Page:
    def __init__(self, home, session):
        self.home = home
        self.session = session
        self.token = secrets.token_hex(32)
        self.issued = False
        self.seen = time.monotonic()
        self.state = None
        self.closing = False
        self.disconnected = None
        self.draining = False
        self.inflight = 0
        self.streams = weakref.WeakSet()
        self.runs = None
        self.disk_lock = threading.Lock()
        self.media_lock = asyncio.Lock()
        self.draft = None
        self.claim = None
        self.serial = 0
        self.transfer = None

    def runs_root(self):
        with self.disk_lock:
            if self.closing:
                raise InterruptedError
            if not self.runs:
                self.runs = Tree.new_runs(self.home)
            return self.runs.path

    def live(self, ui):
        if self.state is not None:
            return self.state[ui.tl_state._id]

    def snapshot_on_close(self, ui, command):
        live = self.live(ui)
        if self.draft.snapshot(ui, live, command, page=self):
            return True
        # pagehide 可能早于新轨挂载。只认同一项目内仍能核对剪点和关键帧的旧轨。
        with ui._job_lock:
            view = command['view']
            task = _cur_task(live)
            if (not task or self.live(ui) is not live or live.get('_source', {}).get('expired')
                    or type(view) is not dict or view.get('task_id') != task['id']
                    or live['active_task'] != task['id'] or view.get('track_id') == task['active_track']):
                return False
            old = next((row for row in task['tracks'] if row['id'] == view.get('track_id')), None)
            if not old or old['clips'] != command['edl']:
                return False
            media = task.get('_track_media', {}).get(old['id'], task)
            if (media.get('kept_pts') or []) != command['kf']:
                return False
            # 历史按项目和轨道分别校验。旧轨的选区、播放头和缩放不能套在新轨上。
            current = _active(task)
            fresh = dict(task_id=task['id'], track_id=current['id'], t=0, zoom=1, scroll=0,
                         rate=1, loop=False, sel=current.get('sel', -1), selSet=current.get('selSet', []),
                         kfSel=-1, mem=view.get('mem'))
            if fresh.keys() != view.keys():
                raise ValueError
            retry = dict(n=command['n'], view=fresh, edl=current['clips'], kf=task.get('kept_pts') or [])
        # 原序号、恢复票和实时状态仍由 Draft 在写盘前检查；不在任务锁内做 I/O。
        return self.draft.snapshot(ui, live, retry, page=self)

    def cancel(self, ui):
        from . import model_fetch
        with model_fetch.guard:
            transfer = model_fetch.active.get(self.session)
            if transfer is not None:  # Never interrupt a non-cancellable runtime install.
                transfer.set()
        with ui._job_lock:
            for job in ui._TASK_JOBS.values():
                if getattr(job, 'owner', None) is self:
                    job.set()

    def drain(self, ui):
        # If the client disconnected between yields, Gradio may never request
        # another frame. close() drives the same finally/join as a normal cancel.
        with ui._job_lock:
            if any(worker.is_alive() for ev in ui._TASK_JOBS.values() if getattr(ev, 'owner', None) is self
                   for worker in getattr(ev, 'workers', ())):
                return False
        for stream in list(self.streams):
            stream.close()
        with ui._job_lock:
            if any(getattr(ev, 'owner', None) is self for ev in ui._TASK_JOBS.values()):
                return False
            state = self.live(ui)
            if state:
                state.setdefault('_source', {})['expired'] = True
        if self.draft:
            self.draft.close()
        if self.runs:
            if self.runs.stream is None and not self.runs.acquire():
                return False
            self.runs.release(remove=True)
        return True


class Pages:
    def __init__(self, ui):
        self.ui = ui
        root = Path(ui.RUNS_DIR)
        self.home = root.parent if root.name == 'runs' else root
        self.lock = threading.RLock()
        self.collect_lock = threading.Lock()
        self.pages = {}
        self.retired = {}
        self.next_sweep = 0
        self.wake = threading.Event()
        self.stopping = False
        self.switching = False

    @contextmanager
    def using(self, session, state, *, continuing=False):
        with self.lock:
            if self.switching or not session or not isinstance(session, str) or len(session) > 256 or session in self.retired:
                raise gr.Error('页面已失效，请刷新。', print_exception=False)
            if session not in self.pages:
                self.pages[session] = Page(self.home, session)
            page = self.pages[session]
            if page.draining or (page.closing and not continuing):
                raise gr.Error('页面已关闭。', print_exception=False)
            if state is not None:
                page.state = state
            page.inflight += 1
            if not continuing:
                page.seen = time.monotonic()
        token = _current.set(page)
        try:
            yield page
        finally:
            _current.reset(token)
            with self.lock:
                page.inflight -= 1
                if page.closing:
                    self.wake.set()

    def other_open(self, session):
        with self.lock:
            return any(not p.closing and p.session != session for p in self.pages.values())

    def disconnect(self, session):
        # Gradio's SSE may reconnect. It is not an authenticated pagehide and
        # must never directly terminate a job or release a workspace.
        with self.lock:
            page = self.pages.get(session)
            if page and not page.closing:
                page.disconnected = time.monotonic()

    def register(self, request: gr.Request):
        page = current_page()
        if not page or not _local_editor(request) or page.session != request.session_hash:
            return ''
        with self.lock:
            if page.issued:
                return gr.skip()
            page.issued = True
            return page.token

    def attach(self, page, secret):
        name = slot_name(secret)
        with page.disk_lock:
            with self.lock:
                if page.claim and page.claim != name:
                    raise ValueError
                if any(p is not page and p.claim == name for p in self.pages.values()):
                    raise InUse
                page.claim = name
            if not page.draft:
                page.draft = Draft(self.home, name)
            return dict(offer=page.draft.offer())

    def action(self, command):
        op = command.get('action')
        token = command.get('page')
        if type(token) is not str or len(token) != 64:
            raise ValueError
        with self.lock:
            page = next((p for p in self.pages.values() if p.token == token and p.issued), None)
            if self.switching or not page or page.closing:
                raise ValueError
            page.seen = time.monotonic()
            page.disconnected = None
            page.inflight += 1
        try:
            extras = set(command) - {'action', 'page'}
            if op == 'attach' and extras == {'secret'}:
                return self.attach(page, command['secret'])
            if op == 'ping' and not extras:
                return {}
            if op == 'close' and (extras <= {'snapshot'} or extras == {'empty'}):
                if 'empty' in command and (type(command['empty']) is not int or not 0 < command['empty'] < 2**53):
                    raise ValueError
                with self.lock:
                    page.closing = True
                page.cancel(self.ui)
                if command.get('snapshot') and page.draft:
                    page.snapshot_on_close(self.ui, command['snapshot'])
                elif 'empty' in command and page.draft:
                    page.draft.empty(self.ui, page, command['empty'])
                return {}
            if not page.draft:
                raise ValueError
            if op == 'save' and extras == {'snapshot'}:
                with page.draft.lock:
                    ok = page.draft.snapshot(self.ui, page.live(self.ui), command['snapshot'], page=page)
                    return dict(saved=ok, cleared=ok and not page.draft.saved)
            if op in ('discard', 'empty') and extras == {'ticket', 'n'}:
                seq = command['n']
                if type(seq) is not int or not 0 < seq < 2**53:
                    raise ValueError
                if op == 'empty':
                    if command['ticket'] is not None:
                        raise ValueError
                    return dict(cleared=page.draft.empty(self.ui, page, seq))
                if not command['ticket']:
                    raise ValueError
                return dict(cleared=page.draft.clear(seq, ticket=command['ticket']))
            raise ValueError
        finally:
            with self.lock:
                page.inflight -= 1
                if page.closing:
                    self.wake.set()

    async def upload(self, request: fastapi.Request):
        return await upload_cache.upload(self, request)

    async def receive(self, request: fastapi.Request):
        if not _local_editor(request):
            raise fastapi.HTTPException(403)
        try:
            if not 0 < int(request.headers.get('content-length', '0')) <= 64 * 1024 * 1024:
                raise ValueError
            data = json.loads(await request.body())
            if type(data) is not dict:
                raise ValueError
            return await run_in_threadpool(self.action, data)
        except InUse:
            raise fastapi.HTTPException(409, '暂存仍在使用。') from None
        except Exception:
            raise fastapi.HTTPException(400, '页面或暂存已失效，请重新打开。') from None

    def collect(self):
        with self.collect_lock:
            now = time.monotonic()
            with self.lock:
                pages = list(self.pages.values())
                self.retired = {k: t for k, t in self.retired.items() if now < t}
            for page in pages:
                with self.lock:
                    if (self.stopping or now - page.seen >= IDLE
                            or (page.disconnected is not None and now - page.disconnected >= DISCONNECTED)):
                        page.closing = True
                    idle = not page.inflight
                    page.draining = idle and page.closing
                if not page.closing:
                    continue
                page.cancel(self.ui)
                if not idle:
                    continue
                with suppress(OSError, ValueError, RuntimeError, InUse):
                    if page.drain(self.ui):
                        with self.lock:
                            self.pages.pop(page.session, None)
                            self.retired[page.session] = now + 3600
            if now >= self.next_sweep:
                self.next_sweep = now + SWEEP
                with suppress(OSError, ValueError):
                    sweep(self.home)

    def worker(self):
        while not self.stopping:
            self.wake.clear()
            self.collect()
            with self.lock:
                delay = 1 if any(p.closing for p in self.pages.values()) else 5
            self.wake.wait(delay)
        self.collect()

    @asynccontextmanager
    async def lifespan(self, app):
        worker = threading.Thread(target=self.worker, daemon=True, name='editor-pages')
        worker.start()
        try:
            yield
        finally:
            self.stopping = True
            self.wake.set()
            await asyncio.to_thread(worker.join, 5)


class EditorBlocks(gr.Blocks):
    """Keep a lease over preprocessing, each generator step and Gradio's postprocessing."""
    async def preprocess_data(self, block_fn, inputs, state, *args, **kwargs):
        # File is a display of the active source, not a client file capability.
        # Do not let Gradio re-import it (or fetch a URL) on change/run events.
        call = super().preprocess_data
        page = current_page()
        ui = self.workspace_pages.ui
        # 1.6.4 的高级处理请求只缺最后一个版本字段。不能套用当前页面的扩展版偏好。
        if (block_fn.inputs and block_fn.name == 'run_agent'
                and block_fn.inputs[-1] is getattr(ui, 'wemm_selection', None)
                and len(inputs) == len(block_fn.inputs) - 1):
            inputs = [*inputs, 'original']
        if not page or ui.video not in block_fn.inputs:
            return await call(block_fn, inputs, state, *args, **kwargs)
        i = block_fn.inputs.index(ui.video)
        self.validate_inputs(block_fn, inputs)
        clean = list(inputs)
        value, clean[i] = clean[i], None
        result = await call(block_fn, clean, state, *args, **kwargs)
        if block_fn.fn is ui.on_video_change:
            result[i] = value if type(value) is str else None  # opaque receipt only
        elif value:
            source = _input_path(_cur_task(page.live(ui)))
            if not source or not isinstance(value, dict) or value.get('path') != source:
                raise gr.Error('当前项目已变化，请重试。', print_exception=False)
            result[i] = source
        return result

    async def postprocess_data(self, block_fn, predictions, state, *args, **kwargs):
        call = super().postprocess_data
        page = current_page()
        ui = self.workspace_pages.ui
        media = [c for c in (ui.video, ui.monitor, ui.track_out) if c in block_fn.outputs]
        if not page or state is None or not media:
            return await call(block_fn, predictions, state, *args, **kwargs)
        # A gr.skip() creates a fresh per-session component with the global
        # cache default. Rebind before its next output, without racing another
        # skip from e.g. a background processing step in this document.
        async with page.media_lock:
            for component in media:
                target = state[component._id]
                if target is not component:
                    target.GRADIO_CACHE = component.GRADIO_CACHE
            return await call(block_fn, predictions, state, *args, **kwargs)

    async def process_api(self, block_fn, inputs, state=None, request=None, iterator=None,
                          session_hash=None, *args, **kwargs):
        call = super().process_api
        fn = self.fns[block_fn] if isinstance(block_fn, int) else block_fn
        if any(target[1] == 'unload' for target in fn.targets):
            self.workspace_pages.disconnect(session_hash)
            return await call(block_fn, inputs, state, request, iterator, session_hash, *args, **kwargs)
        if not session_hash and request is None:
            return await call(block_fn, inputs, state, request, iterator, session_hash, *args, **kwargs)
        with self.workspace_pages.using(session_hash, state, continuing=iterator is not None) as page:
            output = await call(block_fn, inputs, state, request, iterator, session_hash, *args, **kwargs)
            with self.workspace_pages.ui._job_lock:
                if page.transfer and not page.transfer.current(self.workspace_pages.ui, page.transfer.state):
                    page.transfer = None  # switching away and back cannot revive a receipt
            stream = getattr(output.get('iterator'), 'iterator', None)
            if stream is not None and hasattr(stream, 'close'):
                page.streams.add(stream)
            return output