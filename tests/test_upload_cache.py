"""Page leases, in-flight raw bodies and non-owned files; no server or models."""
import asyncio
from importlib.util import find_spec
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from urllib.parse import quote


@unittest.skipUnless(find_spec('gradio'), 'requires editor GUI')
class UploadCache(unittest.IsolatedAsyncioTestCase):
    # This fixture only exercises container sniffing and file ownership. Real
    # probe, decode and Gradio postprocessing are covered in test_multisource.
    data = b'\0\0\0\x18ftypisom' + bytes(256)

    def setUp(self):
        from highlight_agent.workspace_sessions import Pages
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.ui = SimpleNamespace(_job_lock=threading.RLock(), _TASK_JOBS={}, _busy=lambda task: False,
                                  tl_state=SimpleNamespace(_id=1), RUNS_DIR=str(self.home / 'runs'))
        self.pages = Pages(self.ui)
        self.addCleanup(self.shutdown)
        self.a, self.b = (self.register(name) for name in ('a', 'b'))

    def shutdown(self):
        self.pages.stopping = True
        self.pages.collect()

    def register(self, name):
        with self.pages.using(name, {1:None}) as page:
            request = SimpleNamespace(headers={'origin':'http://localhost', 'host':'localhost'},
                                      client=SimpleNamespace(host='127.0.0.1'), session_hash=name)
            self.assertEqual(self.pages.register(request), page.token)
            return page

    def close(self, page):
        self.pages.action(dict(action='close', page=page.token))
        self.pages.collect()

    async def upload(self, page, serial=1, name='同名.mp4', data=None, receive=None, **options):
        from starlette.requests import Request
        body = data if data is not None else self.data
        headers = {'origin':'http://localhost', 'host':'localhost', 'content-type':'application/octet-stream',
                   'content-length':str(len(body)), 'x-editor-task':'', 'x-editor-page':page.token,
                   'x-editor-name':quote(name), 'x-editor-serial':str(serial), **options}
        scope = dict(type='http', method='POST', client=('127.0.0.1', 8000),
                     headers=[(k.encode(), v.encode()) for k, v in headers.items()])

        async def single():
            return dict(type='http.request', body=body, more_body=False)

        return await self.pages.upload(Request(scope, receive or single))

    async def test_identical_bytes_shared_history_drafts_and_persistent_media(self):
        from highlight_agent.upload_cache import PageCache
        from highlight_agent.workspace_store import Tree
        from highlight_agent.agent.project_store import save_project
        history = self.home / 'runs' / 'legacy'
        history.mkdir(parents=True)
        cache = self.home / 'gradio'
        cache.mkdir()
        keep = [folder / '同名.mp4' for folder in (history, self.home, cache)]
        for path in keep:
            path.write_bytes(self.data)
        save_project(str(self.home), 'kept', {}, {'original':str(keep[1])})
        draft = Tree(self.home, 'draft-' + 'd' * 32)
        draft.acquire(create=True)
        self.addCleanup(draft.release)
        save_project(draft.path, f'snapshot-{time.time_ns()}', {}, {'original':str(keep[1])})
        keep.extend(self.home.rglob('*.hproj'))
        keep.extend(self.home.glob('**/project_media/*/*'))
        original = {path:path.read_bytes() for path in keep}
        self.assertEqual(len(original), 7)
        dynamic = PageCache(str(cache))

        async def receive(page):
            with self.pages.using(page.session, page.state):
                await self.upload(page)
                path = Path(page.transfer.path)
                await asyncio.sleep(0)
                self.assertTrue(path.is_relative_to(Path(dynamic)))
                self.assertTrue(path.is_relative_to(page.runs.path))
                self.assertEqual(path.read_bytes(), self.data)
                return path

        a, b = await asyncio.gather(receive(self.a), receive(self.b))
        self.assertFalse(a.samefile(b))
        self.close(self.a)
        self.assertFalse(a.exists())
        self.assertEqual(b.read_bytes(), self.data)
        self.close(self.b)
        self.assertFalse(b.exists())
        self.assertEqual({p:p.read_bytes() for p in keep}, original)
        self.assertEqual(Path(dynamic), cache)

    async def test_bad_origin_name_token_body_and_replay(self):
        from fastapi import HTTPException
        for n, options in enumerate(({'origin':'http://example.invalid'}, {'x-editor-page':'0' * 64},
                                     {'name':'../outside.mp4'}, {'name':r'C:\\path\\clip.mp4'},
                                     {'name':'nul.mp4'}, {'name':'clip.mp4:ads'}, {'name':'file.hproj'},
                                     {'content-length':'2'}, {'content-length':'10000'},
                                     {'data':b'#EXTM3U\n'}, {'x-editor-task':'task2'}), 1):
            with self.subTest(n=n), self.assertRaises(HTTPException):
                await self.upload(self.a, n, **options)
            self.assertIsNone(self.a.transfer)
        await self.upload(self.a, 30)
        with self.assertRaises(HTTPException):
            await self.upload(self.a, 30)
        root = Path(self.a.runs.path)
        self.close(self.a)
        with self.assertRaises(HTTPException):
            await self.upload(self.a, 31)
        self.assertFalse(root.exists())
        self.assertFalse((self.home / 'outside.mp4').exists())

    async def test_close_interrupted_or_superseded_during_stream(self):
        from fastapi import HTTPException
        for page in self.a, self.b:
            received = asyncio.Event()

            async def stall():
                if not received.is_set():
                    received.set()
                    return dict(type='http.request', body=self.data[:12], more_body=True)
                await asyncio.Event().wait()

            original = asyncio.create_task(self.upload(page, receive=stall))
            await asyncio.wait_for(received.wait(), 5)
            path = Path(page.runs.path)
            if page is self.a:
                self.close(page)
                self.assertTrue(path.exists())
            else:
                valid = await self.upload(page, serial=2)
            with self.assertRaises(HTTPException):
                await asyncio.wait_for(original, 5)
            if page is self.b:
                self.assertEqual(page.transfer.receipt, valid['receipt'])
                self.close(page)
            self.pages.collect()
            self.assertFalse(path.exists())
            self.assertNotIn(page.session, self.pages.pages)

    @unittest.skipUnless(os.name == 'nt', 'requires Windows share modes')
    async def test_windows_handle_blocks_delete_then_retries(self):
        await self.upload(self.a)
        root = Path(self.a.runs.path)
        with open(self.a.transfer.path, 'rb') as stream:
            self.close(self.a)
            self.assertIn('a', self.pages.pages)
            self.assertEqual(stream.read(), self.data)
        self.pages.collect()
        self.assertFalse(root.exists())
        self.assertNotIn('a', self.pages.pages)