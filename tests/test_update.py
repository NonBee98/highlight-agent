"""Offline checks. Never launch a service or access the network here."""
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile


class UpdateTests(unittest.TestCase):
    def setUp(self):
        # Mocks exercise transport checks regardless of the host's offline settings.
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_OFFLINE='0', HF_HUB_OFFLINE='0',
                                     TRANSFORMERS_OFFLINE='0'))

    def test_tls_failure_never_retries_without_verification(self):
        from highlight_agent import update_source as u
        import ssl
        with patch.object(u.http.client, 'HTTPSConnection') as connection:
            connection.return_value.request.side_effect = ssl.SSLCertVerificationError('untrusted')
            with self.assertRaisesRegex(u.Failure, '证书验证失败'):
                u.discover('1.6.1')
            connection.assert_called_once()
            connection.return_value.close.assert_called_once()
            if u.sys.platform in ('win32', 'darwin'):
                context = connection.call_args.kwargs['context']
                self.assertTrue(context.check_hostname)
                self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
                self.assertTrue(context.get_ca_certs())

    def test_settings_has_confirmation_and_health_barrier(self):
        from highlight_agent.frontend.nle_assets import NLE_JS
        for text in ('检测更新', '稍后', '重启并更新', '/editor/update/health', 'rolled_back'):
            self.assertIn(text, NLE_JS if text in NLE_JS else '')

    def test_no_downgrade_or_equal_version_overlay(self):
        from highlight_agent import update_source as u
        for candidate in ('1.6.0', '1.6.1'):
            self.assertFalse(u.newer('1.6.1', candidate))
        self.assertTrue(u.newer('1.6.1', '1.10.0'))
        for candidate in ('1.6.2rc1', 'v1.7.0', '999', '1.6.3+local', '1.6.3\n'):
            with self.assertRaises(u.Failure):
                u.newer('1.6.1', candidate)

    def test_offline_never_connects(self):
        from highlight_agent import update_source as u
        for key in ('HIGHLIGHT_OFFLINE', 'HF_HUB_OFFLINE'):
            with patch.dict(os.environ, {key:'1'}), patch.object(u.http.client, 'HTTPSConnection') as connect:
                with self.assertRaisesRegex(u.Failure, '离线'):
                    u.discover('1.6.1')
                connect.assert_not_called()

    def test_source_and_portable_mode_fail_closed(self):
        from highlight_agent import update_source as u, update_install as inst
        with patch.object(inst.sys, 'prefix', inst.sys.base_prefix), self.assertRaises(u.Failure):
            inst.installed_root()
        with patch.dict(os.environ, HIGHLIGHT_PORTABLE='1'), patch.object(u, '_read') as get:
            with self.assertRaises(u.Failure):
                u.discover('1.6.1')
            get.assert_not_called()

    def test_transport_rejects_redirects_and_external_hosts(self):
        from highlight_agent import update_source as u
        with patch.object(u.http.client, 'HTTPSConnection') as connection:
            with self.assertRaises(u.Failure):
                u._read('invalid.test', '/repos/NonBee98/highlight-agent/commits/main', 100)
            connection.assert_not_called()
            response = connection.return_value.getresponse.return_value
            response.status = 302
            with self.assertRaises(u.Failure):
                u._read('api.github.com', '/repos/NonBee98/highlight-agent/commits/main', 100)
            connection.assert_called_once()
            response.read1.assert_not_called()

    def test_pinned_anonymous_main_only(self):
        from highlight_agent import update_source as u
        sha = 'c' * 40
        tree = 'd' * 40
        item = dict(sha=sha, url=f'https://api.github.com/repos/NonBee98/highlight-agent/commits/{sha}',
                    commit=dict(tree=dict(sha=tree)))
        spec = (Path(__file__).parents[1] / 'pyproject.toml').read_bytes()
        with patch.dict(os.environ, HIGHLIGHT_OFFLINE='0', HF_HUB_OFFLINE='0'), \
                patch.object(u, '_read', side_effect=[json.dumps(item).encode(), spec]) as get:
            self.assertIsNone(u.discover(u.tomllib.loads(spec.decode('utf-8'))['project']['version']))
            self.assertEqual(get.call_count, 2)
            self.assertEqual(get.call_args_list[0].args[:2], ('api.github.com','/repos/NonBee98/highlight-agent/commits/main'))
            self.assertEqual(get.call_args_list[1].args[:2], ('raw.githubusercontent.com',f'/NonBee98/highlight-agent/{sha}/pyproject.toml'))
        for bad in (dict(item, sha='a'*39+';'), dict(item, url='https://invalid.test')):
            with patch.object(u, '_read', return_value=json.dumps(bad).encode()) as get:
                with self.assertRaises(u.Failure):
                    u.discover('1.6.1')
                self.assertEqual(get.call_count, 1)

    def test_archive_limits_and_hashes(self):
        from highlight_agent import update_source as u
        commit = 'a' * 40
        data = b'x'
        blob = hashlib.sha1(b'blob 1\0x').hexdigest()
        files = {'requirements.txt':dict(sha=blob, size=1, mode='100644', type='blob')}
        def archive(name='requirements.txt', payload=data, mode=0o100644, extra=None):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w') as z:
                info = zipfile.ZipInfo(f'highlight-agent-{commit}/' + name)
                info.external_attr = mode << 16
                z.writestr(info, payload)
                if extra:
                    z.writestr(f'highlight-agent-{commit}/' + extra, b'')
            return buf.getvalue()
        self.assertEqual(u.unpack(archive(), commit, files), {'requirements.txt':data})
        for bad in [archive(payload=b'!'), archive(mode=0o120777), archive(extra='REQUIREMENTS.TXT'),
                    archive(extra='dir_evil').replace(b'dir_evil', br'dir\evil'),
                    *(archive(extra=n) for n in ('../x', 'nul.txt', 'a:stream', 'dir./file', '/absolute'))]:
            with self.assertRaises(u.Failure):
                u.unpack(bad, commit, files)

    def test_unchanged_and_satisfied_dependencies_only(self):
        from highlight_agent import update_source as u
        u.dependencies(b'packaging>=1,<999\n', ['packaging<999,>=1'])
        for bad in ('packaging>=1,<3', 'absent-xyz-abc==3', 'packaging @ https://invalid.test', '-r x'):
            with self.assertRaises(u.Failure):
                u.dependencies(bad.encode(), [bad])
        with self.assertRaises(u.Failure):
            u.dependencies(b'packaging>=1,<999', ['packaging>=2'])

    def test_swap_preserves_unrelated_files_and_reverses_partial_failure(self):
        from highlight_agent import update_install as inst
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            stage = root / 'stage'
            stage.mkdir()
            package = 'highlight_agent'
            old = 'highlight_agent-1.6.1.dist-info'
            new = 'highlight_agent-1.7.0.dist-info'
            for path in (root / package, root / old, stage / package, stage / new):
                path.mkdir()
                (path / 'x').write_bytes(path.parent.name.encode())
            marker = root / 'other'
            marker.write_bytes(b'do not touch')
            with self.assertRaises(TimeoutError):
                with inst.switch(root, stage, old, new):
                    self.assertTrue((root / new).is_dir())
                    self.assertEqual((root / package / 'x').read_bytes(), b'stage')
                    raise TimeoutError
            self.assertFalse((root / new).exists())
            self.assertEqual((root / package / 'x').read_bytes(), root.name.encode())
            self.assertEqual((root / old / 'x').read_bytes(), root.name.encode())
            self.assertEqual(marker.read_bytes(), b'do not touch')
            original = Path.rename
            def fault(src, dst):
                if src == stage / new:
                    raise PermissionError
                return original(src, dst)
            with patch.object(Path, 'rename', fault), self.assertRaises(PermissionError):
                with inst.switch(root, stage, old, new):
                    self.fail('partial switch')
            self.assertTrue((root / old).is_dir())
            self.assertEqual((root / package / 'x').read_bytes(), root.name.encode())

    def test_reject_tampered_stage(self):
        from highlight_agent import update_install as inst
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'file').write_bytes(b'123')
            seal = inst.seal(root)
            (root / 'file').write_bytes(b'124')
            self.assertNotEqual(inst.seal(root), seal)
            os.link(root / 'file', root / 'linked')
            with self.assertRaises(inst.Failure):
                inst.seal(root)

    def test_origin_and_payload_gate(self):
        from highlight_agent import update_service as svc
        origin = 'http://127.0.0.1:49163'
        def request(host='127.0.0.1:49163', source=origin, peer='127.0.0.1', **extra):
            return NS(client=NS(host=peer), headers={'host':host, 'origin':source, **extra})
        self.assertTrue(svc.local(request(), 49163))
        self.assertFalse(svc.local(request(), 49162))
        for req in (request(source='null'), request(source=''), request(peer='10.0.0.1'),
                    request(source=origin + '/'), request(host='evil.test', source='http://evil.test'),
                    request(**{'x-forwarded-for':'127.0.0.1'})):
            self.assertFalse(svc.local(req, 49163))
        for extra in (dict(url='https://invalid.test'),dict(command='run'),dict(branch='main'),dict(port=3218)):
            with self.assertRaises(ValueError):
                svc.parse(json.dumps(dict(page='a'*64, action='check', **extra)))
        for raw in ('{"action":"check","action":"status","page":"'+'0'*64+'"}', '{}', '[]'):
            with self.assertRaises(ValueError):
                svc.parse(raw)

    def test_async_check_single_flight_and_retry(self):
        from highlight_agent import update_service as svc
        manager = svc.Updates(None, 'v1.6.1', 49163)
        started, proceed = threading.Event(), threading.Event()
        def slow():
            started.set()
            proceed.wait(3)
            raise svc.Failure('请重试')
        with patch.object(manager, 'prepare', side_effect=slow) as run:
            self.assertEqual(manager.check()['phase'], 'checking')
            self.assertTrue(started.wait(1))
            self.assertEqual(manager.check()['phase'], 'checking')
            self.assertEqual(run.call_count, 1)
            proceed.set()
            manager.worker.join(2)
        self.assertEqual(manager.status()['phase'], 'failed')
        with patch.object(manager, 'prepare', return_value=None):
            manager.check()
            manager.worker.join(2)
            self.assertEqual(manager.status()['phase'], 'current')

    def test_session_gate_fail_closed(self):
        from highlight_agent import update_service as svc
        page = NS(inflight=0, streams=[], transfer=None, closing=False, live=lambda _:None, draft=None)
        ui = NS(_TASK_JOBS={}, app=NS(_queue=NS(event_queue_per_concurrency_id={})))
        pages = NS(ui=ui, pages={'a':page})
        svc.idle(pages, page)
        for obj, key, val in [(pages,'pages',{'a':page,'b':object()}), (ui,'_TASK_JOBS',{'x':object()}),
                              (page,'inflight',1),(page,'transfer',object()),(page,'streams',[object()]),
                              (page,'live',lambda _:dict(tasks=[{'video_path':'unsaved'}]))]:
            with patch.object(obj, key, val), self.assertRaises(svc.Failure):
                svc.idle(pages, page)
