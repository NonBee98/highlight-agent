"""Page-owned video transfer. Browser callbacks carry single-use receipts, never paths."""
import asyncio
import os
import re
import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from urllib.parse import unquote

import fastapi
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from .agent import project_store as store
from .frontend.editor_sessions import _local_editor
from .frontend.timeline_state import _cur_task, _local_stamp


class PageCache(os.PathLike):
    """Gradio components are shared across requests. Resolve their cache at use time."""

    def __init__(self, fallback):
        self.fallback = fallback

    def __fspath__(self):
        from .workspace_sessions import current_page
        page = current_page()
        if not page:
            return os.fspath(self.fallback)  # startup resources and non-web callers
        return os.path.join(page.runs_root(), 'media')

    __str__ = __fspath__


@dataclass(eq=False)
class Transfer:
    page: object
    state: object
    task: object
    serial: int
    path: str = ''
    stamp: object = None
    receipt: str = ''

    def current(self, ui, state):
        return (not self.page.closing and self.page.serial == self.serial
                and state is self.state and self.page.live(ui) is state
                and not (state or {}).get('_source', {}).get('expired')
                and _cur_task(state) is self.task and not ui._busy(self.task))


def reserve(ui, page, task_id, serial):
    # Called under the job lock, before reading any bytes. A failed replacement
    # must not bring a previous (possibly still uploading) selection back to life.
    if not page.issued or type(serial) is not int or not page.serial < serial < 2**53:
        raise ValueError
    page.serial = serial
    page.transfer = None
    state = page.live(ui)
    task = _cur_task(state)
    transfer = Transfer(page, state, task, serial)
    if (task_id != (task or {}).get('id', '') or task_id != ((state or {}).get('active_task') or '')
            or not transfer.current(ui, state)):
        raise ValueError
    return transfer


def claim(ui, page, request, receipt, state):
    with ui._job_lock:
        transfer = page.transfer
        if (not transfer or type(receipt) is not str or not receipt or transfer.receipt != receipt
                or not _local_editor(request) or request.session_hash != page.session):
            return None
        page.transfer = None
        if transfer.current(ui, state) and _local_stamp(transfer.path) == transfer.stamp:
            return transfer


@contextmanager
def _writer(root, name):
    # The directory capability comes from Tree.new_runs(), not a request. Never
    # unlink an input path on failure: even incomplete bytes belong to that tree.
    if not store._safe(name) or store._suffix(name) not in store._VIDEO_TYPES:
        raise ValueError
    key = secrets.token_hex(32)
    with store._directory(root) as parent, store._subdir(parent, 'media', create=True) as media:
        with store._subdir(media, key, create=True) as bucket:
            path = os.path.join(root, 'media', key, name)
            if os.name == 'nt':  # _directory and _subdir hold non-reparse ancestor pins.
                fd = os.open(path, os.O_WRONLY | os.O_BINARY | os.O_CREAT | os.O_EXCL)
            else:
                fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=bucket)
            with os.fdopen(fd, 'wb') as out:
                yield path, out


async def _copy(request, transfer, out, remaining, name):
    header = bytearray()
    async for part in request.stream():
        if transfer.page.closing or transfer.page.transfer is not transfer:
            raise ValueError
        remaining -= len(part)
        if remaining < 0:
            raise ValueError
        if len(header) < 580:
            header.extend(part[:580 - len(header)])
        if part:
            await run_in_threadpool(out.write, part)
    if remaining or not store._video_header(store._suffix(name), header):
        raise ValueError
    await run_in_threadpool(out.flush)


async def _receive(request, transfer, name, size):
    root = await run_in_threadpool(transfer.page.runs_root)
    with _writer(root, name) as (path, out):
        # A stalled client may not send another chunk after the pagehide beacon.
        async with asyncio.TaskGroup() as group:
            copy = group.create_task(_copy(request, transfer, out, size, name))
            while not copy.done():
                await asyncio.wait([copy], timeout=.5)
                if transfer.page.closing or transfer.page.transfer is not transfer:
                    copy.cancel()
                    raise ValueError
    transfer.path = path
    transfer.stamp = _local_stamp(path)
    if not transfer.stamp or os.stat(path).st_size != size:
        raise ValueError


@contextmanager
def _pending(ui, page, headers):
    with ui._job_lock:
        transfer = reserve(ui, page, headers['x-editor-task'], int(headers['x-editor-serial']))
        page.transfer = transfer
    try:
        yield transfer
    finally:
        with ui._job_lock:
            if page.transfer is transfer and not transfer.receipt:
                page.transfer = None


async def upload(pages, request: fastapi.Request):
    if not _local_editor(request):
        raise fastapi.HTTPException(403)
    try:
        headers = request.headers
        token = headers['x-editor-page']
        if not re.fullmatch('[a-f0-9]{64}', token):
            raise ValueError
        with pages.lock:
            owner = next((p for p in pages.pages.values() if p.issued and p.token == token), None)
            if not owner or owner.closing:
                raise ValueError
        with pages.using(owner.session, None) as page:
            if page is not owner:
                raise ValueError
            with _pending(pages.ui, page, headers) as transfer:
                size = int(headers['content-length'])
                name = unquote(headers['x-editor-name'], errors='strict')
                if not 0 < size < 2**63 or headers.get('content-type') != 'application/octet-stream':
                    raise ValueError
                await _receive(request, transfer, name, size)
                with pages.ui._job_lock:
                    if page.transfer is not transfer or not transfer.current(pages.ui, transfer.state):
                        raise ValueError
                    transfer.receipt = secrets.token_hex(32)
                    return dict(receipt=transfer.receipt)
    except (OSError, ValueError, KeyError, ClientDisconnect, ExceptionGroup):
        raise fastapi.HTTPException(400, '上传已失效，请检查项目和视频后重试。') from None


async def unscoped():
    # No component in this editor needs the global multipart upload endpoint.
    raise fastapi.HTTPException(403, '请从编辑器导入视频。')