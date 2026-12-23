"""Native path and transaction tests. The pip/venv/worker boundary is inert."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from highlight_agent import windows_install as install


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == 'win32', 'requires native Windows handles')
class WindowsInstall(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(prefix='测试 安装 ')))
        self.source = self.tmp / '项目 空间'
        self.source.mkdir()
        self.target = self.source / '.venv'
        self.site = self.target / 'Lib/site-packages'
        self.defaults = self.site / 'highlight_roots.pth'
        self.cache = self.tmp / '离线 包'
        self.home = self.tmp / '本地 数据'
        self.runtime = self.tmp / '模型 目录'
        self.env = dict(SystemRoot=os.environ['SystemRoot'], PROCESSOR_ARCHITECTURE='AMD64',
                        HIGHLIGHT_HOME=str(self.home), HIGHLIGHT_RUNTIME_ROOT=str(self.runtime),
                        CUDA_VISIBLE_DEVICES='-1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
                        PIP_INDEX_URL='private', PIP_EXTRA_INDEX_URL='private', PYTHONPATH='private',
                        PIP_CONFIG_FILE='private', HTTPS_PROXY='private', OPENAI_API_KEY='private')
        self.enterContext(patch.object(os, 'environ', self.env))
        self.out = self.enterContext(redirect_stdout(io.StringIO()))
        self.err = self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch.object(install.bootstrap, '_download', side_effect=AssertionError('download')))
        self.run_child = self.enterContext(patch.object(subprocess, 'run', side_effect=self.child))
        self.fail_step = None

    def stage(self):
        install._stage(ROOT, self.source)

    def invoke(self, *args):
        return install.main(list(args), source=self.source)

    @staticmethod
    def wheel(path, requires=''):
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, 'x') as z:
            z.writestr('fixture.dist-info/METADATA', 'Metadata-Version: 2.1\n' + requires)

    def child(self, cmd, *, cwd, env, check, stdin, stdout, stderr):
        self.assertTrue(check)
        self.assertEqual(cmd[1:4], ['-IB', '-X', 'utf8'])
        self.assertEqual(stdin, subprocess.DEVNULL)
        self.assertNotIn('private', env.values())
        self.assertEqual(env['NO_PROXY'], '*')
        self.assertEqual(env['PIP_CONFIG_FILE'], os.devnull)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '-1')
        self.assertEqual(env['USERPROFILE'], env['TMPDIR'])
        if self.fail_step and self.fail_step in cmd:
            raise subprocess.CalledProcessError(1, ['private'])
        if 'venv' in cmd:
            self.assertEqual(cmd[-1], str(self.target))
            self.site.mkdir(parents=True)
            (self.target / 'Scripts').mkdir()
            (self.target / 'Scripts/python.exe').write_bytes(b'inert')
            (self.target / 'pyvenv.cfg').write_bytes(b'inert')
        else:
            self.assertEqual(Path(cmd[0]), self.target / 'Scripts/python.exe')
        if 'wheel' in cmd:
            self.assertNotEqual(cwd, self.source)
            self.assertTrue((cwd / 'src/highlight_agent/agent/wemm_worker.py').is_file())
            self.wheel(cwd / 'dist/highlight_agent-1.0-py3-none-any.whl')
        if 'pip' in cmd:
            self.assertIn('--isolated', cmd)
            self.assertIn('--require-virtualenv', cmd)
            self.assertEqual(stdout, subprocess.DEVNULL)
            if 'check' not in cmd:
                self.assertIn('--only-binary=:all:', cmd)
                self.assertNotIn('-e', cmd)
        if 'highlight_agent.bootstrap' in cmd:
            self.assertEqual(env['HIGHLIGHT_HOME'], str(self.home))
            self.assertEqual(env['HIGHLIGHT_RUNTIME_ROOT'], str(self.runtime))
            self.assertEqual(env['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
            self.assertNotIn('安装完成', self.out.getvalue())

    def commands(self):
        return [call.args[0][4:] for call in self.run_child.call_args_list]

    def test_entry_help_reexec_and_quoted_path(self):
        # Real script, no environment creation or installer invocation.
        self.stage()
        shutil.copyfile(ROOT / 'install.py', self.source / 'install.py')
        env = {k: self.env[k] for k in ('SystemRoot', 'PROCESSOR_ARCHITECTURE')}
        with subprocess.Popen([sys._base_executable, '-IB', self.source / 'install.py', '--bundle',
                               self.cache, '--help'], env=env, cwd=self.tmp, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as proc:
            out, err = proc.communicate(timeout=30)
        self.assertEqual(proc.returncode, 0, err)
        for flag in (b'--cpu', b'--cuda', b'--auto', b'--editor-only', b'--bundle', b'--offline'):
            self.assertIn(flag, out)
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.source.rglob('__pycache__')))

    def test_exact_manifest_no_private_or_build_content(self):
        self.stage()
        for suffix in ('.git/config', '.venv/secret', '.env', 'setup.py', 'src/highlight_agent/private.py',
                       'src/highlight_agent/assets/icons/private.svg', 'src/highlight_agent/agent/password.py',
                       'src/highlight_agent/frontend/private.py', 'src/highlight_agent/preprocessing/private.py',
                       'src/highlight_agent/advanced/private.py'):
            file = self.source / suffix
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(b'private')
        build = self.tmp / 'build'
        install._stage(self.source, build)
        files = {p.relative_to(build) for p in build.rglob('*') if p.is_file()}
        self.assertEqual(files, {Path(d) / n for d, names in install._FILES.items() for n in names})
        for folder, pattern in (('src/highlight_agent', '*.py'), ('src/highlight_agent/agent', '*.py'),
                                ('src/highlight_agent/frontend', '*.py'), ('src/highlight_agent/preprocessing', '*.py'),
                                ('src/highlight_agent/advanced', '*.py'), ('src/highlight_agent/assets/icons', '*.svg')):
            self.assertEqual({p.name for p in (ROOT / folder).glob(pattern)}, {p.name for p in (build / folder).glob(pattern)})
        self.run_child.assert_not_called()

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_online_default_checks_editor_then_waits_for_full(self):
        self.stage()
        self.assertEqual(self.invoke(), 0, self.err.getvalue())
        commands = self.commands()
        self.assertEqual(commands[-1], ['-m', 'highlight_agent.bootstrap', '--full'])
        self.assertIn('import highlight_agent', commands[-2][1])
        self.assertEqual(commands[-3][-1], 'check')
        installs = [c for c in commands if 'install' in c]
        self.assertEqual(len(installs), 2)
        for c in installs:
            self.assertIn('https://pypi.org/simple', c)
            self.assertNotIn('--find-links', c)
        self.assertTrue(installs[-1][-1].endswith('-py3-none-any.whl'))
        self.assertNotIn('HF_HUB_OFFLINE', self.run_child.call_args.kwargs['env'])
        self.assertIn('安装完成', self.out.getvalue())
        self.assertFalse(list(self.source.glob('.install-*')))
        self.assertFalse((self.source / 'build').exists())
        self.assertTrue(self.target.exists())
        self.run_child.reset_mock()
        self.assertNotEqual(self.invoke(), 0)
        self.run_child.assert_not_called()
        self.assertEqual((self.target / 'Scripts/python.exe').read_bytes(), b'inert')

    def test_new_python_uses_current_editor_prefix_not_the_worker_abi(self):
        self.stage()
        for minor in (13, 14, 15):
            with self.subTest(minor=minor), patch.object(sys, 'version_info', (3, minor, 0)):
                self.run_child.reset_mock()
                self.assertEqual(self.invoke(), 1)
                commands = self.commands()
                self.assertNotIn('highlight_agent.bootstrap', [part for c in commands for part in c])
                self.assertIn(['-c', install.native._prefix((3, minor)), str(self.target)], commands)
                self.assertEqual(commands[-1][1], install.native._prefix((3, minor)) + install._IMPORT)
                self.assertIn('(3, 12)', install.native._PREFIX)
                self.assertTrue(any('--require-hashes' in c for c in commands))
                self.assertIn('已保留编辑器', self.err.getvalue())
                self.assertIn('3.12', self.err.getvalue())
                self.assertIn('python -m highlight_agent.bootstrap --auto', self.err.getvalue())
                self.assertTrue(self.target.is_dir())
                self.assertNotIn('安装完成', self.out.getvalue())
                self.assertFalse(self.home.exists())
                shutil.rmtree(self.target)

    def test_missing_worker_fails_explicit_modes_and_unlocked_abi_explains_pip(self):
        self.stage()
        with patch.object(sys, 'version_info', (3, 99, 0)):
            self.assertEqual(self.invoke(), 1)
            self.assertIn('python -m pip install --only-binary=:all: .', self.err.getvalue())
            self.run_child.assert_not_called()
            self.assertFalse(self.target.exists())
        with patch.object(sys, 'version_info', (3, 13, 0)):
            for mode in ('--cpu', '--cuda'):
                self.assertEqual(self.invoke(mode), 1)
                self.assertTrue(self.target.exists())
                self.assertNotIn('安装完成', self.out.getvalue())
                self.assertIn('CPython 3.12', self.err.getvalue())
                self.assertFalse(any('highlight_agent.bootstrap' in c for c in self.commands()))
                shutil.rmtree(self.target)

    def test_new_process_reads_explicit_defaults_and_can_override(self):
        self.stage()
        self.home = self.tmp / "用户's 数据"
        self.env['HIGHLIGHT_HOME'] = str(self.home)
        self.assertEqual(self.invoke(), 0)
        text = self.defaults.read_text('ascii')
        self.assertEqual(len(text.splitlines()), 2)
        self.assertNotIn('private', text)
        # Process the generated file using CPython site, with no actual install.
        probe = ('import os, site, sys; site.addsitedir(sys.argv[1]); '
                 'assert os.environ["HIGHLIGHT_HOME"] == sys.argv[2]; '
                 'assert os.environ["HIGHLIGHT_RUNTIME_ROOT"] == sys.argv[3]')
        env = {'SystemRoot': self.env['SystemRoot']}
        for override in (False, True):
            if override:
                env.update(HIGHLIGHT_HOME='override', HIGHLIGHT_RUNTIME_ROOT='other')
            with subprocess.Popen([sys._base_executable, '-ISB', '-c', probe, self.site,
                                   env.get('HIGHLIGHT_HOME', self.home), env.get('HIGHLIGHT_RUNTIME_ROOT', self.runtime)],
                                  cwd=self.tmp, env=env, stderr=subprocess.PIPE) as proc:
                _, err = proc.communicate(timeout=20)
            self.assertEqual(proc.returncode, 0, err)

    def test_no_implicit_defaults_or_external_interpreter(self):
        self.stage()
        self.env.update(LOCALAPPDATA=str(self.tmp), HIGHLIGHT_WEMM_PYTHON='private')
        del self.env['HIGHLIGHT_RUNTIME_ROOT']
        self.assertEqual(self.invoke('--editor-only'), 0)
        self.assertEqual(self.defaults.read_text('ascii'),
                         f"import os; os.environ.setdefault('HIGHLIGHT_HOME', {ascii(str(self.home))})\n")
        shutil.rmtree(self.target)
        del self.env['HIGHLIGHT_HOME']
        self.assertEqual(self.invoke('--editor-only'), 0)
        self.assertFalse(self.defaults.exists())

    def test_defaults_reject_existing_file_and_junction(self):
        import _winapi
        self.site.mkdir(parents=True)
        self.defaults.write_bytes(b'original')
        with ExitStack() as pins, self.assertRaises(FileExistsError):
            install._defaults(self.target, pins, self.home, self.runtime)
        self.assertEqual(self.defaults.read_bytes(), b'original')
        self.site.rename(self.tmp / 'original')
        self.home.mkdir()
        _winapi.CreateJunction(str(self.home), str(self.site))
        with ExitStack() as pins, self.assertRaises(install.StartupError):
            install._defaults(self.target, pins, self.home, self.runtime)
        self.assertFalse(list(self.home.iterdir()))

    def test_pip_options_parse_without_install(self):
        self.stage()
        self.wheel(self.cache / 'editor/setuptools-1-py3-none-any.whl')
        self.assertEqual(self.invoke('--editor-only', '--offline', '--bundle', str(self.cache)), 0)
        # Parse the exact argv with the runner's pip and the ensurepip seed.
        # Never dispatch a command, resolve requirements or access an index.
        probe = '''
import sys
if sys.argv[1] == 'seed':
    import ensurepip
    from pathlib import Path
    wheel, = Path(ensurepip.__file__).with_name('_bundled').glob('pip-*.whl')
    sys.path.insert(0, str(wheel))
from pip._internal.cli.main_parser import parse_command
from pip._internal.commands import create_command
name, argv = parse_command(sys.argv[2:])
opts, args = create_command(name, isolated=True).parse_args(argv)
if name == 'install':
    assert opts.no_index and len(opts.find_links) == 1 and ' ' in opts.find_links[0]
    if not opts.upgrade:
        assert len(args) == 1 and ' ' in args[0] and args[0].endswith('.whl')
'''
        env = install.native._env(self.tmp)
        for cmd in self.commands():
            if cmd[:2] != ['-m', 'pip']:
                continue
            with subprocess.Popen([sys.executable, '-IB', '-X', 'utf8', '-c', probe,
                                   'seed' if '--upgrade' in cmd else 'current', *cmd[2:]],
                                  env=env, cwd=self.tmp, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                _, err = proc.communicate(timeout=30)
            self.assertEqual(proc.returncode, 0, err)

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_offline_cpu_and_mask(self):
        self.stage()
        for name in ('setuptools', 'pip', 'dep'):
            self.wheel(self.cache / f'editor/{name}-1-py3-none-any.whl')
        (self.cache / 'wemm-win-amd64').mkdir()
        self.assertEqual(self.invoke('--cpu', '--offline', '--bundle', str(self.cache)), 0)
        commands = self.commands()
        self.assertEqual(commands[-1], ['-m', 'highlight_agent.bootstrap', '--cpu', '--bundle', str(self.cache), '--offline'])
        for c in commands:
            self.assertNotIn('--index-url', c)
            if 'install' in c:
                self.assertIn('--no-index', c)
                self.assertIn('--find-links', c)

    def test_implicit_offline_missing_bundle_and_direct_reference(self):
        self.stage()
        for key in ('HIGHLIGHT_OFFLINE', 'HF_HUB_OFFLINE'):
            self.env[key] = '1'
            self.assertNotEqual(self.invoke(), 0)
            del self.env[key]
        self.wheel(self.cache / 'editor/setuptools-1-py3-none-any.whl', 'Requires-Dist: pkg @ https://invalid/\n')
        self.assertNotEqual(self.invoke('--offline', '--bundle', str(self.cache)), 0)
        self.assertFalse(self.target.exists())
        self.run_child.assert_not_called()

    def test_skip_explicit_and_unmanaged(self):
        self.stage()
        for opts, flags in [({}, ['--editor-only']), ({'HIGHLIGHT_PORTABLE': '1'}, []),
                            ({'HIGHLIGHT_WEMM_PYTHON': ''}, []), ({'HIGHLIGHT_AUTO_RUNTIME': '0'}, [])]:
            with self.subTest(opts=opts), patch.dict(self.env, opts):
                self.run_child.reset_mock()
                self.assertEqual(self.invoke(*flags), 0 if flags else 1)
                self.assertFalse(any('highlight_agent.bootstrap' in c for c in self.commands()))
                self.assertTrue(self.target.is_dir())
                shutil.rmtree(self.target)
        self.assertNotIn('安装完成', self.out.getvalue())

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_worker_failure_keeps_editor_and_retry(self):
        self.stage()
        self.fail_step = 'highlight_agent.bootstrap'
        self.assertNotEqual(self.invoke('--cuda'), 0)
        self.assertTrue(self.target.is_dir())
        self.assertNotIn('安装完成', self.out.getvalue())
        self.assertIn(r'.\.venv\Scripts\python.exe -I -m highlight_agent.bootstrap --cuda', self.err.getvalue())
        self.assertNotIn('private', self.err.getvalue())
        self.assertFalse(list(self.source.glob('.install-*')))

    @patch.object(sys, 'version_info', (3, 12, 0))
    def test_default_keeps_editor_on_failed_full_check(self):
        self.stage()
        self.fail_step = '--full'
        self.assertEqual(self.invoke(), 1)
        self.assertTrue(self.target.is_dir())
        self.assertNotIn('安装完成', self.out.getvalue())
        self.assertIn(r'.\.venv\Scripts\python.exe -I -m highlight_agent.bootstrap --full', self.err.getvalue())

    def test_rollback_only_own_directory(self):
        self.stage()
        prefix = install.native._prefix(sys.version_info[:2])
        for self.fail_step in ('venv', 'ensurepip', 'check', prefix + install._IMPORT):
            with self.subTest(step=self.fail_step):
                self.assertNotEqual(self.invoke(), 0)
                self.assertFalse(self.target.exists())
                self.assertFalse(list(self.source.glob('.install-*')))
        with self.assertRaises(ValueError), install._owned(self.target) as (_, pins):
            pins.close()  # simulate a replacement between unpin and cleanup
            self.target.rename(self.source / 'original')
            self.target.mkdir()
            raise ValueError
        self.assertTrue(self.target.is_dir())

    def test_reject_redirected_paths_and_untrusted_requirements(self):
        import _winapi
        self.stage()
        for path in ('..\\elsewhere', 'C:relative', r'\\host\share\wheels', 'https://invalid', str(self.target / 'cache')):
            with self.subTest(path=path):
                self.assertNotEqual(self.invoke('--bundle', path), 0)
        _winapi.CreateJunction(str(self.home.parent), str(self.cache))
        self.assertNotEqual(self.invoke('--bundle', str(self.cache)), 0)
        agent = self.source / 'src/highlight_agent/agent'
        agent.rename(self.tmp / 'files')
        _winapi.CreateJunction(str(self.tmp / 'files'), str(agent))
        self.assertNotEqual(self.invoke(), 0)
        agent.rmdir()
        (self.tmp / 'files').rename(agent)
        (self.source / 'requirements.txt').write_text('pkg @ https://invalid/')
        self.assertNotEqual(self.invoke(), 0)
        self.assertFalse(self.target.exists())
        self.run_child.assert_not_called()


if __name__ == '__main__':
    unittest.main()
