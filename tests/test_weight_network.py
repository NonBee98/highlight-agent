"""Offline weight transport. Substitute the HTTPS connection, not the transfer."""
import errno
import hashlib
import io
import os
from pathlib import Path
import ssl
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from highlight_agent import model_fetch as fetch, weight_manager as wm


DATA = b'abcdefghij'
SPAN = {'Content-Range': 'bytes 3-9/10', 'Content-Length': '7'}


class Reply:
    def __init__(self, *parts, status=200, headers=None):
        self.parts = iter(parts)
        self.status = status
        self.getheader = (headers or {}).get

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read1(self, limit):
        part = next(self.parts, b'')
        if callable(part):
            part = part()
        if isinstance(part, Exception):
            raise part
        return part


class Network(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT=str(root), HIGHLIGHT_PORTABLE='0',
                                     HF_HUB_OFFLINE='0', HIGHLIGHT_OFFLINE='0'))
        if os.name == 'posix':
            self.enterContext(patch.object(sys, 'platform', 'darwin'))
        self.enterContext(patch.object(fetch, '_wait_runtime', return_value=None))
        f, = wm._files('viclip')
        self.file = f._replace(size=len(DATA), sha=hashlib.sha256(DATA).hexdigest())
        self.enterContext(patch.dict(wm._FILES, viclip=(self.file,)))
        self.target = wm._path('viclip') / f.name
        self.enterContext(patch.object(wm, '_POLL', .005))
        self.enterContext(patch.object(wm, '_BACKOFF', .01))
        self.enterContext(patch.object(wm, 'time', SimpleNamespace(monotonic=lambda: time.monotonic() * 100)))
        self.enterContext(patch.object(wm.http.client, 'HTTPSConnection', self.connect))
        self.enterContext(patch.object(ssl, 'SSLContext'))
        self.cancel = threading.Event()
        self.release = threading.Event()
        self.addCleanup(self.release.set)
        self.events, self.requests, self.replies = [], [], []
        self.after_waits = 2

    def connect(self, host, *, timeout, context):
        def request(method, path, headers):
            self.requests.append((host, method, path, dict(headers), timeout))

        def getresponse():
            reply = self.replies.pop(0)
            if callable(reply):
                reply = reply()
            if isinstance(reply, Exception):
                raise reply
            return reply
        return SimpleNamespace(request=request, getresponse=getresponse, close=lambda: None,
                               sock=SimpleNamespace(shutdown=lambda _: self.release.set()))

    def report(self, fraction, text, keep=False):
        self.events.append((fraction, text.removeprefix('ViCLIP · '), keep))
        if len(self.stages('等待网络')) >= self.after_waits:
            self.release.set()

    def stages(self, prefix):
        return [row for row in self.events if row[1].startswith(prefix)]

    def install(self, *replies, automatic=True):
        self.replies = list(replies)
        self.events.clear()
        self.requests.clear()
        if automatic:
            return fetch.ensure('viclip', self.cancel, self.report, session='local')
        return fetch.install('viclip', self.report, self.cancel)

    def failed(self, message):
        self.assertTrue(message)
        self.assertNotIn('private', repr((message, self.events)))
        self.assertNotIn('取消', message)
        self.assertFalse(any(f == 1. or '100%' in t for f, t, _ in self.events))
        self.assertFalse(list(self.target.parent.iterdir()))
        self.assertFalse(fetch.active)

    def test_headers_and_body_stay_alive_past_thirty_seconds(self):
        self.assertGreater(wm._IDLE_TIMEOUT, 35)
        self.after_waits = 7
        for headers in (True, False):
            with self.subTest(headers=headers):
                self.release.clear()
                def stalled():
                    self.release.wait(2)
                    return Reply(DATA) if headers else DATA[3:]
                reply = stalled if headers else Reply(DATA[:3], stalled)
                self.assertIsNone(self.install(reply))
                waits = self.stages('等待网络')
                self.assertGreaterEqual(len(waits), 7)
                self.assertGreater(int(waits[-1][1].split()[1]), 30)
                self.assertEqual(len({n for n, _, _ in waits}), 1)
                self.assertEqual(waits[0][0] == 0, headers)
                self.assertEqual([keep for _, _, keep in waits], [True] + [False] * (len(waits) - 1))
                self.assertTrue(self.stages('已恢复下载')[0][2])
                self.assertEqual(len(self.requests), 1)
                self.assertEqual(self.target.read_bytes(), DATA)
                self.target.unlink()

    def test_idle_then_reset_resumes_on_trusted_redirect_only(self):
        def reset():
            self.release.wait(2)
            return ConnectionResetError('private network details')
        redirect = Reply(status=302, headers={'Location': 'https://cas-bridge.xethub.hf.co/s?token=private'})
        self.assertIsNone(self.install(Reply(DATA[:3], reset), redirect, Reply(DATA[3:], status=206, headers=SPAN)))
        self.assertEqual([r[3].get('Range') for r in self.requests], [None, 'bytes=3-', 'bytes=3-'])
        self.assertEqual([r[0] for r in self.requests], ['huggingface.co', 'huggingface.co', 'cas-bridge.xethub.hf.co'])
        self.assertEqual([t.split()[0] for _, t, keep in self.events if keep and t.startswith(fetch._NETWORK)],
                         ['等待网络', '正在重试', '已恢复下载'])
        self.assertNotIn('private', repr(self.events))
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_short_read_then_ignored_range_restarts_manual_download(self):
        result = self.install(Reply(b'bad'), Reply(DATA), automatic=False)
        self.assertIn('校验完成', result)
        self.assertEqual(self.requests[1][3]['Range'], 'bytes=3-')
        self.assertIn('从头下载', self.stages('已恢复下载')[0][1])
        self.assertEqual(self.target.read_bytes(), DATA)
        self.assertEqual(self.events[-1][0], 1.)

    def test_idle_deadline_reconnects_from_the_committed_prefix(self):
        self.after_waits = 100
        def stalled():
            self.release.wait(2)
            return b'ignored'
        with patch.object(wm, '_IDLE_TIMEOUT', 12):
            self.assertIsNone(self.install(Reply(DATA[:3], stalled), Reply(DATA[3:], status=206, headers=SPAN)))
        self.assertIn('超时', self.stages('正在重试')[0][1])
        self.assertEqual(self.requests[-1][3]['Range'], 'bytes=3-')
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_late_body_after_cancel_cannot_write_to_the_stage(self):
        late, done = threading.Event(), threading.Event()
        def stalled():
            late.wait(2)  # Deliberately ignores shutdown until the owner returns.
            done.set()
            return DATA[3:]
        def tick(n, stage=''):
            if stage.startswith('等待网络'):
                self.cancel.set()
        self.replies = [Reply(DATA[:3], stalled)]
        dst = io.BytesIO()
        try:
            with self.assertRaisesRegex(wm.WeightError, '取消'):
                wm._transfer(self.file, dst, tick, self.cancel)
            self.assertFalse(done.is_set())
        finally:
            late.set()
        self.assertTrue(done.wait(1))
        self.assertEqual(dst.getvalue(), DATA[:3])

    def test_wrong_offset_end_total_length_or_whole_hash_is_terminal(self):
        for extra in ({'Content-Range': 'bytes 2-9/10'}, {'Content-Range': 'bytes 3-8/10'},
                      {'Content-Range': 'bytes 3-9/11'}, {'Content-Length': '6'}, {}):
            with self.subTest(extra=extra):
                result = self.install(Reply(b'bad'), Reply(DATA[3:], status=206, headers={**SPAN, **extra}))
                self.failed(result)
                self.assertEqual(len(self.requests), 2)
                if not extra:
                    self.assertIn('SHA-256', result)

    def test_transient_status_backoff_and_recovery(self):
        with patch.object(self.cancel, 'wait', wraps=self.cancel.wait) as wait:
            self.assertIsNone(self.install(Reply(status=429), Reply(status=503), Reply(DATA)))
        self.assertEqual([args.args[0] for args in wait.call_args_list], [.01, .02])
        self.assertEqual([keep for _, _, keep in self.stages('正在重试')], [True, False])
        self.assertEqual(len(self.stages('已恢复下载')), 1)
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_timeout_and_http_exhaustion_report_reason_not_cancellation(self):
        for reply, reason in ((TimeoutError('private'), '超时'), (Reply(status=503), '503')):
            with self.subTest(reason=reason):
                message = self.install(reply, reply, reply)
                self.failed(message)
                self.assertEqual(len(self.requests), 3)
                self.assertIn(reason, message)
                self.assertIn('重试', message)
                self.assertEqual(self.events[-1][2], True)

    def test_invalid_status_redirect_tls_and_integrity_never_retry(self):
        for reply in (Reply(status=403), Reply(status=206, headers=SPAN), Reply(status=416),
                      Reply(status=302, headers={'Location': 'https://private.invalid/not-a-model'}),
                      ssl.SSLCertVerificationError('private'), Reply(DATA + b'x'), Reply(b'!' * len(DATA))):
            with self.subTest(reply=type(reply).__name__):
                self.failed(self.install(reply))
                self.assertEqual(len(self.requests), 1)
                self.assertFalse(self.stages('正在重试'))

    def test_disk_errors_do_not_enter_network_retry_loop(self):
        dst = Mock()
        dst.write.side_effect = OSError(errno.ENOSPC, 'private disk path')
        self.replies = [Reply(DATA)]
        with self.assertRaises(OSError):
            wm._transfer(self.file, dst, Mock(), self.cancel)
        self.assertEqual(len(self.requests), 1)

    def test_cancel_during_header_body_or_backoff(self):
        self.after_waits = 100
        for mode in ('headers', 'body', 'backoff'):
            with self.subTest(mode=mode):
                self.cancel.clear()
                self.release.clear()
                blocked = threading.Event()
                def block():
                    blocked.set()
                    self.release.wait(2)
                    return Reply(DATA) if mode == 'headers' else DATA
                response = block if mode == 'headers' else Reply(block) if mode == 'body' else Reply(status=503)
                report = self.report
                def stop(f, text, milestone):
                    report(f, text, milestone)
                    # A cold import may trigger a wait notice before the fake
                    # transport reaches the requested cancellation point.
                    if (blocked.is_set() and '等待网络' in text) or (mode == 'backoff' and '正在重试' in text):
                        self.cancel.set()
                started = time.monotonic()
                with patch.object(self, 'report', stop), patch.object(wm, '_BACKOFF', 5):
                    with self.assertRaises(InterruptedError):
                        self.install(response)
                self.assertLess(time.monotonic() - started, 1.)
                self.assertEqual(len(self.requests), 1)
                self.assertIn('取消', self.events[-1][1])
                self.assertFalse(list(self.target.parent.iterdir()))
                self.assertFalse(fetch.active)

    def test_mobile_uses_same_resume_and_hash_checks(self):
        spec = wm._MOBILE._replace(size=len(DATA), sha=self.file.sha)
        self.replies = [Reply(DATA[:3]), Reply(DATA[3:], status=206, headers=SPAN)]
        with patch.object(wm, '_MOBILE', spec):
            self.assertEqual(wm._mobile_archive(self.report, self.cancel), DATA)
        self.assertEqual(self.requests[-1][3]['Range'], 'bytes=3-')
        self.assertEqual(self.requests[-1][0], 'download.pytorch.org')
        self.assertTrue(self.stages('正在重试'))
        self.assertTrue(self.stages('已恢复下载'))


if __name__ == '__main__':
    unittest.main()
