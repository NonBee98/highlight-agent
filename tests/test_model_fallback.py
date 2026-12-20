"""Offline snapshot failover through the job and settings entry points."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import socket
import ssl
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import call, patch

from highlight_agent import model_fetch as fetch, weight_manager as wm


HF = 'huggingface.co'
MS = 'modelscope.cn'
SOURCE = 'HIGHLIGHT_MODEL_SOURCE'
PORT = 'HIGHLIGHT_MODEL_PROXY_PORT'
DATA = b'abcdef'
SPAN = {'Content-Range': 'bytes 2-5/6', 'Content-Length': '4'}
VICLIP = ('/api/v1/models/Shanghai_AI_Laboratory/ViCLIP-B-16-hf/repo?'
          'Revision=ceefa29d3793a0d2dae7fcf628eefcc7d7042c50&FilePath=')
WEMM = ('/api/v1/models/WeChat-Vision/WeMM-Video-2B/repo?'
        'Revision=dc77fb7b261aed76e0dca00f61fccbd2e352e159&FilePath=')


class Reply(io.BytesIO):
    def __init__(self, body=DATA, status=200, **headers):
        super().__init__(body)
        self.status = status
        self.getheader = headers.get


def tiny(f):
    return f._replace(size=len(DATA), sha=hashlib.sha256(DATA).hexdigest())


class Fallback(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_RUNTIME_ROOT=str(root), HIGHLIGHT_PORTABLE='0',
                                     HIGHLIGHT_OFFLINE='0', HF_HUB_OFFLINE='0', HF_ENDPOINT='https://private.invalid'))
        os.environ.pop(SOURCE, None)
        os.environ.pop(PORT, None)
        if os.name == 'posix':
            self.enterContext(patch.object(sys, 'platform', 'darwin'))
        self.enterContext(patch.object(fetch, '_wait_runtime', return_value=None))
        self.enterContext(patch.object(wm, '_BACKOFF', 0))
        self.enterContext(patch.object(ssl, 'SSLContext'))
        self.connect = self.enterContext(patch('http.client.HTTPSConnection'))
        self.conn = self.connect.return_value
        self.file = tiny(wm._FILES['viclip'][-1])
        self.target = wm._path('viclip') / self.file.name
        self.enterContext(patch.dict(wm._FILES, viclip=(wm._VISION, self.file)))
        self.cancel = Event()
        self.events = []

    def report(self, fraction, text, keep=False):
        self.events.append((fraction, text, keep))

    def install(self, *replies, manual=False, key='viclip'):
        self.events.clear()
        self.connect.reset_mock()
        self.conn.getresponse.side_effect = replies
        if manual:
            result = fetch.install(key, self.report, self.cancel)
        else:
            result = fetch.ensure(key, self.cancel, self.report, session='local')
        self.assertFalse(fetch.active)
        for secret in ('private', 'Revision=', 'FilePath=', 'bytes=', 'Highlight-Agent'):
            self.assertNotIn(secret, repr((result, self.events)))
        return result

    def hosts(self):
        return [c.args[0] for c in self.connect.call_args_list]

    def test_fixed_pairs_including_linux_vision_and_native_exclusion(self):
        expected = {f.url: 'https://' + MS + prefix + f.url.rsplit('/', 1)[1]
                    for key, prefix in [('wemm', WEMM), ('viclip', VICLIP)]
                    for f in wm._FILES[key] if f != wm._MANIFEST}
        self.assertEqual(len(expected), 22)
        self.assertEqual(wm._MODELSCOPE, expected)
        for url in (wm._VISION.url, expected[wm._VISION.url], wm._MANIFEST.url):
            with self.assertRaises(wm.WeightError), wm._response(url, self.cancel):
                self.fail('unapproved native file')
        self.connect.assert_not_called()
        with patch.object(sys, 'platform', 'linux'):
            self.conn.getresponse.return_value = Reply()
            with wm._response(expected[wm._VISION.url], self.cancel) as response:
                self.assertEqual(response.read(), DATA)
        self.assertEqual(self.hosts(), [MS])

    def test_first_transient_error_switches_and_logs_in_both_entry_points(self):
        for failure in (socket.gaierror('private'), TimeoutError('private'), ConnectionResetError('private'),
                        Reply(status=408), Reply(status=429), Reply(status=503), Reply(status=599)):
            manual = isinstance(failure, TimeoutError)
            with self.subTest(failure=failure):
                result = self.install(failure, Reply(), manual=manual)
                if manual:
                    self.assertIn('校验完成', result)
                else:
                    self.assertIsNone(result)
                self.assertEqual(self.hosts(), [HF, MS])
                self.conn.request.assert_called_with('GET', VICLIP + 'model.safetensors', headers={
                    'Accept-Encoding': 'identity', 'User-Agent': 'Highlight-Agent'})
                self.assertEqual([keep for _, t, keep in self.events if t.startswith('ViCLIP · 正在重试')
                                  and 'ModelScope' in t], [not manual])
                self.assertEqual(self.target.read_bytes(), DATA)
                self.target.unlink()

    def test_modelscope_reports_complete_range_even_on_200(self):
        full = {'Content-Range': 'bytes 0-5/6', 'Content-Length': '6'}
        self.assertIsNone(self.install(TimeoutError(), Reply(**full)))
        self.assertEqual(self.hosts(), [HF, MS])
        self.target.unlink()
        # A full response to a resume request must replace, never append to, the prefix.
        self.assertIsNone(self.install(Reply(b'xx'), TimeoutError(), Reply(**full)))
        self.assertEqual(self.target.read_bytes(), DATA)
        self.target.unlink()
        self.assertTrue(self.install(Reply(**full)))  # Other origins retain the stricter contract.
        self.assertEqual(self.hosts(), [HF])
        for value in ('bytes 1-5/6', 'bytes 0-4/6', 'bytes 0-5/7', 'bytes 0-5/*'):
            with self.subTest(span=value):
                self.assertTrue(self.install(TimeoutError(), Reply(**{'Content-Range': value})))
                self.assertFalse(self.target.exists())

    def test_resume_first_then_cross_source_range_or_clean_restart(self):
        for reply in (Reply(DATA[2:], 206, **SPAN), Reply()):
            prefix = DATA[:2] if reply.status == 206 else b'xx'
            self.assertIsNone(self.install(Reply(prefix), TimeoutError(), reply))
            self.assertEqual(self.hosts(), [HF, HF, MS])
            self.assertEqual([c.kwargs['headers'].get('Range') for c in self.conn.request.call_args_list],
                             [None, 'bytes=2-', 'bytes=2-'])
            self.assertTrue(any(keep and '正在重试 2/2' in t and 'ModelScope' in t for _, t, keep in self.events))
            self.assertEqual(self.target.read_bytes(), DATA)
            self.target.unlink()

    def test_bad_range_or_combined_digest_never_publishes(self):
        for headers, reason in (({**SPAN, 'Content-Range': 'bytes 1-5/6'}, '范围'),
                                ({**SPAN, 'Content-Length': '5'}, '大小'), (SPAN, 'SHA-256')):
            result = self.install(Reply(b'xx'), Reply(status=502), Reply(DATA[2:], 206, **headers))
            self.assertIn(reason, result)
            self.assertEqual(self.hosts(), [HF, HF, MS])
            self.assertFalse(list(self.target.parent.iterdir()))

    def test_invalid_responses_are_terminal_even_with_a_retry_left(self):
        for backup in (False, True):
            for reply in (Reply(status=403), Reply(status=416), ssl.SSLCertVerificationError('private'),
                          ssl.SSLError('private'), Reply(b'xxxxxx'), Reply(DATA + b'!'),
                          Reply(**{'Content-Length': '7'}), Reply(**{'Content-Encoding': 'gzip'}),
                          Reply(status=302, Location='https://modelscope.cn/private'),
                          Reply(status=302, Location='https://cdn-lfs-cn-1.modelscope.cn/private')):
                with self.subTest(backup=backup, reply=reply):
                    replies = [TimeoutError(), reply] if backup else [reply]
                    self.assertTrue(self.install(*replies, Reply()))
                    self.assertEqual(self.hosts(), [HF, MS] if backup else [HF])
                    self.assertFalse(list(self.target.parent.iterdir()))

    def test_explicit_selection_and_retry_budget(self):
        for source, hosts in [('huggingface', [HF, HF, HF]), ('modelscope', [MS, MS, MS]),
                              ('auto', [HF, MS, MS])]:
            os.environ[SOURCE] = source
            result = self.install(TimeoutError(), Reply(status=503), Reply(status=429), Reply(), manual=True)
            self.assertIn('429', result)
            self.assertEqual(self.hosts(), hosts)
            self.assertFalse(self.target.exists())
        self.assertIn('校验完成', self.install(Reply(), manual=True))
        self.assertEqual(self.hosts(), [HF])

    def test_no_custom_sources_or_arbitrary_urls(self):
        for value in ('', 'unknown', 'modelscope ', 'https://private.invalid'):
            os.environ[SOURCE] = value
            self.assertIn('下载源', self.install(Reply()))
            self.connect.assert_not_called()
        os.environ[SOURCE] = 'modelscope'
        url = 'https://' + MS + VICLIP + 'model.safetensors'
        for bad in (url + '&private', url.replace('ceefa29d', '12345678'), url.replace(MS, MS + '.invalid'),
                    url.replace('model.safetensors', self.file.name), self.file.url + '?private'):
            with self.assertRaises(wm.WeightError), wm._response(bad, self.cancel):
                self.fail('unapproved URL')
        with self.assertRaises(wm.WeightError):
            wm.download(url, self.target, self.file.sha, self.file.size, self.report, self.cancel)
        self.connect.assert_not_called()

    def test_low_level_download_still_takes_only_the_original_identity(self):
        os.environ[SOURCE] = 'modelscope'
        self.conn.getresponse.return_value = Reply()
        wm.download(self.file.url, self.target, self.file.sha, self.file.size, self.report, self.cancel)
        self.assertEqual(self.hosts(), [MS])
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_successful_backup_and_proxy_are_scoped_to_one_install(self):
        files = tuple(map(tiny, wm._FILES['wemm'][:3]))
        self.enterContext(patch.dict(wm._FILES, wemm=files + (wm._MANIFEST,)))
        def report(fraction, text, keep=False):
            self.events.append((fraction, text, keep))
            if 'ModelScope' in text:
                os.environ.pop(PORT, None)
        self.report = report
        os.environ[PORT] = '7890'
        self.assertIsNone(self.install(TimeoutError(), Reply(), Reply(), Reply(), key='wemm'))
        self.assertEqual([c.args for c in self.connect.call_args_list], [('127.0.0.1', 7890)] * 4)
        self.assertEqual(self.conn.set_tunnel.call_args_list, [call(HF, 443)] + [call(MS, 443)] * 3)
        self.assertEqual([c.args[1] for c in self.conn.request.call_args_list[1:]], [WEMM + f.name for f in files])
        for f in files:
            target = wm._path('wemm') / f.name
            self.assertEqual(target.read_bytes(), DATA)
            target.unlink()
        self.assertIn('校验完成', self.install(Reply(), Reply(), Reply(), manual=True, key='wemm'))
        self.assertEqual(self.hosts(), [HF] * 3)
        self.conn.set_tunnel.assert_not_called()

    def test_another_writer_does_not_inherit_the_backup(self):
        files = tuple(map(tiny, wm._FILES['wemm'][:2]))
        self.enterContext(patch.dict(wm._FILES, wemm=files + (wm._MANIFEST,)))
        self.conn.getresponse.side_effect = [TimeoutError(), Reply(), Reply(), Reply()]
        results = []

        def during_write(fraction, text):
            if not results and text.startswith('校验写入'):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    results.append(pool.submit(wm.install, 'viclip', None, Event()).result())

        self.assertIn('校验完成', wm.install('wemm', during_write, self.cancel))
        self.assertIn('校验完成', results[0])
        self.assertEqual(self.hosts(), [HF, MS, HF, MS])

    def test_dead_proxy_never_dials_direct(self):
        os.environ[PORT] = '7890'
        self.conn.request.side_effect = ConnectionRefusedError('private')
        for source, hosts in [('auto', [HF, MS, MS]), ('modelscope', [MS] * 3)]:
            os.environ[SOURCE] = source
            self.assertIn('代理', self.install())
            self.assertEqual([c.args for c in self.connect.call_args_list], [('127.0.0.1', 7890)] * 3)
            self.assertEqual(self.conn.set_tunnel.call_args_list, [call(host, 443) for host in hosts])

    def test_offline_inventory_and_local_manifest_skip_route_lookup(self):
        os.environ['HIGHLIGHT_OFFLINE'] = '1'
        os.environ[SOURCE] = 'modelscope'
        with patch.object(wm, '_model_proxy') as lookup:
            self.assertIn('离线', self.install())
            with patch.dict(wm._FILES, wemm=(wm._MANIFEST,)):
                self.assertIsNone(self.install(key='wemm'))
                self.assertEqual((wm._path('wemm') / wm._MANIFEST.name).read_bytes(), wm._SUMS)
            lookup.assert_not_called()
        self.connect.assert_not_called()

    def test_cancel_at_switch_prevents_the_next_request(self):
        def cancel(fraction, text, keep):
            if 'ModelScope' in text:
                self.cancel.set()
        self.report = cancel
        with self.assertRaises(InterruptedError):
            self.install(TimeoutError(), Reply())
        self.assertEqual(self.hosts(), [HF])
        self.assertFalse(list(self.target.parent.iterdir()))
        self.assertFalse(fetch.active)

    def test_mobile_ignores_modelscope_and_retries_only_official(self):
        os.environ[SOURCE] = 'modelscope'
        self.conn.getresponse.side_effect = [TimeoutError(), Reply()]
        with patch.object(wm, '_MOBILE', tiny(wm._MOBILE)):
            self.assertEqual(wm._mobile_archive(self.report, self.cancel), DATA)
        self.assertEqual(self.hosts(), ['download.pytorch.org'] * 2)
        self.assertNotIn('ModelScope', repr(self.events))
