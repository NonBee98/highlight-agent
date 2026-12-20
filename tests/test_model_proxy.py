"""Offline model transport: never consult the host proxy settings or open a socket."""
import hashlib
import http.client
import io
import os
import ssl
import sys
import threading
import unittest
from unittest.mock import Mock, call, patch
from urllib import request

from highlight_agent import weight_manager as wm


PORT = 'HIGHLIGHT_MODEL_PROXY_PORT'
DATA = b'abcdef'
FILE = wm._FILES['viclip'][-1]._replace(size=len(DATA), sha=hashlib.sha256(DATA).hexdigest())
HTTPS = http.client.HTTPSConnection


class Reply(io.BytesIO):
    def __init__(self, data=DATA, status=200, **headers):
        super().__init__(data)
        self.status = status
        self.getheader = headers.get


class ModelProxy(unittest.TestCase):
    def setUp(self):
        self.env = {'HTTPS_PROXY': 'http://private.invalid:8000', 'NO_PROXY': '*'}
        self.enterContext(patch.object(os, 'environ', self.env))
        self.enterContext(patch.object(sys, 'platform', 'win32'))
        self.windows = self.enterContext(patch.object(request, 'getproxies_registry', create=True))
        self.mac = self.enterContext(patch.object(request, 'getproxies_macosx_sysconf', create=True))
        for name in ('getproxies', 'getproxies_environment'):
            lookup = self.enterContext(patch.object(request, name, side_effect=AssertionError(name)))
            self.addCleanup(lookup.assert_not_called)
        self.addCleanup(wm.set_system_proxy, False)
        self.enterContext(patch.object(wm, '_BACKOFF', 0))
        self.enterContext(patch('certifi.where', return_value='test CA'))
        self.tls = self.enterContext(patch.object(ssl, 'SSLContext'))
        self.connect = self.enterContext(patch.object(http.client, 'HTTPSConnection'))
        self.cancel = threading.Event()
        self.tick = Mock()

    def transfer(self):
        dst = io.BytesIO()
        wm._transfer(FILE, dst, self.tick, self.cancel)
        self.assertEqual(dst.getvalue(), DATA)

    def no_lookup(self):
        self.windows.assert_not_called()
        self.mac.assert_not_called()

    def test_default_and_disabled_connect_directly_without_discovery(self):
        self.assertFalse(wm.has_proxy_override())
        conn = self.connect.return_value
        conn.getresponse.side_effect = [Reply(), Reply()]
        self.transfer()
        wm.set_system_proxy(True)
        wm.set_system_proxy(False)
        self.transfer()
        self.no_lookup()
        self.assertEqual([c.args for c in self.connect.call_args_list], [('huggingface.co',)] * 2)
        conn.set_tunnel.assert_not_called()

    def test_local_import_and_missing_input_never_try_proxy(self):
        wm.set_system_proxy(True)
        token = wm._LOCAL_ONLY.set(True)
        self.addCleanup(wm._LOCAL_ONLY.reset, token)
        with patch.object(wm, '_mobile_input', side_effect=[DATA, None]):
            self.assertEqual(wm._mobile_source(None, None, self.cancel), (DATA, '导入'))
            with self.assertRaisesRegex(wm.WeightError, '本地'):
                wm._mobile_source(None, None, self.cancel)
        with self.assertRaisesRegex(wm.WeightError, '本地'):
            self.transfer()
        self.no_lookup()
        self.connect.assert_not_called()

    def test_override_is_explicit_port_only_and_precedes_system(self):
        for enabled, port in ((False, '1'), (True, '65535')):
            wm.set_system_proxy(enabled)
            self.env[PORT] = port
            self.assertTrue(wm.has_proxy_override())
            self.connect.return_value.getresponse.return_value = Reply()
            self.transfer()
            self.assertEqual(self.connect.call_args.args, ('127.0.0.1', int(port)))
            self.connect.return_value.set_tunnel.assert_called_with('huggingface.co', 443)
        self.connect.reset_mock()
        for port in ('', '0', '-1', '65536', '+80', '８０', '80\n', ' 80', 'localhost:80',
                     'http://private@127.0.0.1:80', '1' * 5000):
            self.env[PORT] = port
            self.assertTrue(wm.has_proxy_override())
            with self.assertRaisesRegex(wm.WeightError, '代理') as error:
                self.transfer()
            self.assertNotIn('private', str(error.exception))
        self.no_lookup()
        self.connect.assert_not_called()

    def test_macos_connect_each_hop_resume_and_keep_original_route(self):
        sys.platform = 'darwin'
        wm.set_system_proxy(True)
        self.mac.return_value = {'https': 'http://localhost:7890'}
        hops = [Mock(), Mock(), Mock()]
        self.connect.side_effect = hops
        hops[0].getresponse.return_value = Reply(DATA[:2])
        hops[1].getresponse.return_value = Reply(status=302, Location='https://cas-bridge.xethub.hf.co/s?private')
        hops[2].getresponse.return_value = Reply(DATA[2:], 206, **{'Content-Range': 'bytes 2-5/6'})
        self.tick.side_effect = lambda *a, **kw: wm.set_system_proxy(False)
        self.transfer()
        self.mac.assert_called_once_with()
        self.windows.assert_not_called()
        self.assertEqual([c.args for c in self.connect.call_args_list], [('127.0.0.1', 7890)] * 3)
        for i, conn in enumerate(hops):
            host = 'cas-bridge.xethub.hf.co' if i == 2 else 'huggingface.co'
            headers = {'Accept-Encoding': 'identity'}
            if i:
                headers['Range'] = 'bytes=2-'
            self.assertEqual(conn.method_calls[0], call.set_tunnel(host, 443))
            path = '/s?private' if i == 2 else FILE.url.removeprefix('https://huggingface.co')
            conn.request.assert_called_once_with('GET', path, headers=headers)
            conn.close.assert_called_once_with()
        self.assertNotIn('private', str(self.tick.call_args_list))

    def test_windows_http_connect_uses_origin_for_tls_and_host(self):
        # Exercise stdlib CONNECT and SNI against in-memory sockets, including IPv6.
        wm.set_system_proxy(True)
        self.enterContext(patch.object(http.client, 'HTTPSConnection', HTTPS))
        for endpoint, address in (('localhost:80', '127.0.0.1'), ('http://127.0.0.1:80', '127.0.0.1'),
                                  ('http://[::1]:80', '::1')):
            with self.subTest(endpoint=endpoint), patch('socket.create_connection') as dial:
                self.windows.return_value = {'https': endpoint}
                raw = dial.return_value
                raw.makefile.return_value = io.BytesIO(b'HTTP/1.1 200 OK\r\n\r\n')
                ctx = self.tls.return_value
                tls = ctx.wrap_socket.return_value
                tls.makefile.return_value = io.BytesIO(b'HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\n' + DATA)
                with wm._response(FILE.url, self.cancel) as response:
                    self.assertEqual(response.read(), DATA)
                self.assertEqual(dial.call_args.args[0], (address, 80))
                self.assertTrue(raw.sendall.call_args.args[0].startswith(b'CONNECT huggingface.co:443 '))
                self.tls.assert_called_with(ssl.PROTOCOL_TLS_CLIENT)
                ctx.load_verify_locations.assert_called_with(cafile='test CA')
                ctx.wrap_socket.assert_called_with(raw, server_hostname='huggingface.co')
                self.assertIn(b'Host: huggingface.co\r\n', tls.sendall.call_args.args[0])
        self.mac.assert_not_called()

    def test_untrusted_or_unavailable_settings_never_fall_back(self):
        wm.set_system_proxy(True)
        for value in (None, '', 'http://private.invalid:80', 'http://localhost.private:80', '127.0.0.2:80',
                      'http://private@127.0.0.1:80', 'http://user:private@localhost:80', 'localhost',
                      'localhost:0', 'localhost:65536', 'localhost:80/', 'localhost:80?private',
                      'localhost:80#private', 'localhost:80\n', 'http://localhost:80/private.pac',
                      'https://localhost:80', 'socks5://localhost:80', 'http://[::2]:80'):
            with self.subTest(value=value):
                self.windows.return_value = {'https': value, 'http': 'http://localhost:80'}
                with self.assertRaisesRegex(wm.WeightError, '代理') as error:
                    self.transfer()
                self.assertNotIn('private', str(error.exception))
        for failure in (AttributeError('private'), OSError('private'), RuntimeError('private')):
            self.windows.side_effect = failure
            with self.assertRaisesRegex(wm.WeightError, '代理') as error:
                self.transfer()
            self.assertNotIn('private', str(error.exception))
        sys.platform = 'linux'
        with self.assertRaisesRegex(wm.WeightError, '代理'):
            self.transfer()
        self.connect.assert_not_called()

    def test_bad_redirect_tls_tunnel_and_digest_fail_closed(self):
        self.env[PORT] = '8080'
        for result, reason in ((Reply(status=302, Location='https://private.invalid/file'), '拒绝'),
                               (Reply(status=302, Location='http://huggingface.co/private'), '拒绝'),
                               (ssl.SSLCertVerificationError('private'), '证书'),
                               (OSError('407 private: header /path'), '代理'), (Reply(b'!!!!!!'), 'SHA-256')):
            with self.subTest(reason=reason):
                self.connect.reset_mock()
                conn = self.connect.return_value
                conn.request.side_effect = result if isinstance(result, Exception) else None
                conn.getresponse.return_value = result
                with self.assertRaisesRegex(wm.WeightError, reason) as error:
                    self.transfer()
                self.assertNotIn('private', str((error.exception, self.tick.call_args_list)))
                self.connect.assert_called_once()
                conn.set_tunnel.assert_called_once_with('huggingface.co', 443)
                conn.close.assert_called_once_with()

    def test_refused_proxy_retries_only_proxy_and_honors_cancel(self):
        self.env[PORT] = '8080'
        self.connect.return_value.request.side_effect = ConnectionRefusedError('private')
        self.tick.side_effect = lambda *a, **kw: self.cancel.set()
        with self.assertRaisesRegex(wm.WeightError, '取消'):
            self.transfer()
        self.connect.assert_called_once()
        self.assertIn('代理', str(self.tick.call_args_list))
        self.assertNotIn('private', str(self.tick.call_args_list))
