"""Platform selection is simulated; the offline payload test uses the installed host wheel."""
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.request

from packaging.requirements import Requirement

from highlight_agent import entrypoints, media_tools, paths


class MacStartup(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.home = Path(tmp).resolve()
        self.enterContext(patch.dict(os.environ, HOME=str(self.home)))
        os.environ.pop('HIGHLIGHT_HOME', None)

    def test_dependencies(self):
        requirements = Path(__file__).resolve().parents[1] / 'requirements.txt'
        pins = [Requirement(s) for s in requirements.read_text('utf-8').splitlines() if s and not s.startswith('#')]
        for system, py, cv, np in [('darwin', '3.12', '>=4.12.0.88,<4.13', '>=2.2.6,<2.3'),
                                   ('darwin', '3.13', '>=4.12.0.88,<4.13', '>=2.2.6,<2.3'),
                                   ('darwin', '3.14', '>=4.11.0.86,<4.14', '>=2.4.6,<3'),
                                   ('linux', '3.14', '>=5.0.0.93,<5.2', '>=2.4.6,<3')]:
            env = {'sys_platform': system, 'platform_machine': 'x86_64', 'python_version': py}
            selected = [r for r in pins if not r.marker or r.marker.evaluate(env)]
            for name, spec in [('opencv-python-headless', cv), ('numpy', np), ('portable-ffmpeg-full', '==0.5.0')]:
                self.assertEqual([r.specifier for r in selected if r.name == name],
                                 [Requirement(name + spec).specifier])

    def test_wheel_markers_match_editor_selection(self):
        requirements = Path(__file__).resolve().parents[1] / 'requirements.txt'
        wheels = [Requirement(s) for s in requirements.read_text('utf-8').splitlines()
                  if s.startswith('portable-ffmpeg-full')]
        for system, machine in [('linux', 'aarch64'), ('linux', 'arm64'), ('linux', 'riscv64'),
                                ('darwin', 'arm64'), ('darwin', 'x86_64'), ('win32', 'AMD64'),
                                ('win32', 'ARM64'), ('freebsd14', 'amd64')]:
            env = {'sys_platform': system, 'platform_machine': machine, 'python_version': '3.11'}
            with self.subTest(system=system, machine=machine), patch.object(sys, 'platform', system), \
                    patch.object(platform, 'machine', return_value=machine), \
                    patch('sysconfig.get_platform', return_value='win-arm64' if machine == 'ARM64' else 'win-amd64'):
                selected = [str(r.specifier) for r in wheels if not r.marker or r.marker.evaluate(env)]
                self.assertEqual(selected, ['==0.5.0'] if media_tools.editor_payload() else [])

    @unittest.skipUnless(os.name == 'posix', 'POSIX paths')
    def test_platform_and_home(self):
        with patch.object(sys, 'platform', 'darwin'), patch.object(platform, 'machine', return_value='x86_64'), \
                patch.object(platform, 'mac_ver', return_value=('13.0', (), 'x86_64')):
            self.assertEqual(media_tools.editor_payload(), 'osx')
            root = entrypoints._prepare_data()
            self.assertEqual(root, self.home / 'Library/Application Support/highlight-agent')
            self.assertTrue((root / 'runs').is_dir() and (root / 'assets').is_dir())
            os.environ['HIGHLIGHT_HOME'] = str(self.home / '自选 目录')
            self.assertEqual(entrypoints._prepare_data(), self.home / '自选 目录')
            os.environ.pop('HIGHLIGHT_HOME')
        with patch.object(sys, 'platform', 'darwin'), patch.object(platform, 'machine', return_value='arm64'), \
                patch.object(platform, 'mac_ver', return_value=('15.2', (), 'arm64')):
            self.assertEqual(media_tools.editor_payload(), 'osx-arm64')
            self.assertEqual(entrypoints._prepare_data(), root)
        with patch.object(sys, 'platform', 'linux'), patch.object(platform, 'machine', return_value='AMD64'):
            self.assertEqual(media_tools.editor_payload(), 'linux')
            self.assertEqual(paths.data_root(), self.home / '.local/share/highlight-agent')

    @unittest.skipUnless(os.name == 'posix', 'POSIX paths')
    def test_editor_home_independent_of_wheel_and_release(self):
        for system, machine, release in [('darwin', 'arm64', '14.7'), ('darwin', 'aarch64', '15.2'),
                                         ('darwin', 'x86_64', '12.7'),
                                         ('darwin', 'x86_64', ''), ('linux', 'aarch64', ''), ('freebsd14', 'amd64', '')]:
            with self.subTest(system=system, machine=machine, release=release), \
                    patch.object(sys, 'platform', system), patch.object(platform, 'machine', return_value=machine), \
                    patch.object(platform, 'mac_ver', return_value=(release, (), machine)) as mac:
                self.assertEqual(entrypoints._prepare_data(), paths.data_root())
                self.assertTrue((paths.data_root() / 'runs').is_dir())
                mac.assert_not_called()

    @unittest.skipUnless(os.name == 'posix', 'POSIX permissions')
    def test_unsafe_home(self):
        link = self.home / 'link'
        link.symlink_to(self.home, target_is_directory=True)
        for invalid in ('relative', link / 'child', self.home / 'a:b', self.home / '..' / 'outside'):
            with patch.dict(os.environ, HIGHLIGHT_HOME=str(invalid)), self.assertRaises(media_tools.StartupError):
                entrypoints._prepare_data()
        self.assertFalse((self.home / 'child').exists())
        # Exercise the Unix permission check even on a WSL drive with synthetic 0777 permissions.
        public = self.home / 'public'
        public.mkdir()
        public.chmod(0o755)
        with patch.object(platform, 'release', return_value='Darwin'), self.assertRaises(media_tools.StartupError):
            media_tools.private_dir(public)

    @unittest.skipUnless(os.name == 'posix', 'POSIX installer')
    def test_installer_rollback_checks_the_open_directory(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/install.sh'
        env = dict(HOME=str(self.home), PATH='/usr/bin:/bin', PYTHON=sys.executable,
                   TMPDIR=str(self.home), OSTYPE='darwin22', BASH_COMPAT='3.2')
        for replace in ('no', 'yes'):
            dest = self.home / 'test env'
            dest.mkdir()
            (dest / 'original').touch()
            result = subprocess.run(['bash', '-c', '''
                source "$1"
                prepare
                [[ $repo == "$2" ]]
                env_dir=$3
                exec 9<"$env_dir"
                trap rollback EXIT
                if [[ $4 == yes ]]; then
                    mv "$env_dir" "$env_dir.old"
                    mkdir "$env_dir"
                    touch "$env_dir/new"
                fi
                exit 17
            ''', 'bash', str(script), str(script.parents[1]), str(dest), replace],
                                    env=env, cwd=self.home, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 17, result.stderr)
            if replace == 'yes':
                self.assertTrue((dest / 'new').is_file() and (self.home / 'test env.old/original').is_file())
            else:
                self.assertFalse(dest.exists())

    @unittest.skipUnless(media_tools.editor_payload(), 'requires portable-ffmpeg dependency')
    def test_wheel_manifest_matches_upstream(self):
        from portable_ffmpeg import Architectures, OperatingSystems, core
        for system in (OperatingSystems.OSX, OperatingSystems.LINUX):
            for arch in (Architectures.AMD64, Architectures.ARM64):
                config = core.DOWNLOAD_URLS[system][arch]
                key = system.value + ('-arm64' if arch == Architectures.ARM64 else '')
                self.assertEqual(media_tools._PAYLOADS[key],
                                 (config.cache_id, config.sha256, config.binary_sha256))

    @unittest.skipUnless(os.name == 'posix', 'POSIX archive guard')
    def test_macos_bad_archive_never_falls_back(self):
        (self.home / 'ffmpeg.tar.xz').write_bytes(b'corrupt')
        with patch.object(sys, 'platform', 'darwin'), patch.object(platform, 'machine', return_value='x86_64'), \
                patch.object(platform, 'mac_ver', side_effect=AssertionError('macOS release gate')), \
                patch.object(media_tools, '_posix_tools', side_effect=AssertionError('external fallback')), \
                patch.object(media_tools.resources, 'files', return_value=self.home), \
                patch.object(urllib.request, 'urlopen', side_effect=AssertionError('unexpected download')), \
                self.assertRaisesRegex(media_tools.StartupError, 'portable-ffmpeg-full'):
            with media_tools.media_path(self.home):
                self.fail('accepted a corrupt archive')

    @unittest.skipUnless(os.name == 'posix' and media_tools.editor_payload(), 'POSIX wheel')
    def test_offline_start_guard_and_tamper(self):
        root = entrypoints._prepare_data()
        names = ('ffmpeg', 'ffprobe')
        for name in names:
            fallback = self.home / name
            fallback.write_bytes(b'#!/bin/sh\nexit 42\n')
            fallback.chmod(0o700)
        os.environ['PATH'] = str(self.home)
        os.environ['HIGHLIGHT_FFMPEG_DIR'] = str(self.home)
        with patch.object(socket.socket, 'connect', side_effect=AssertionError('network access')):
            with media_tools.media_path(root):
                directory, guard = map(Path, os.get_exec_path()[:2])
                self.assertEqual(directory.parent, root / 'media-tools')
                system = media_tools.editor_payload()
                prefix = system if system.endswith('-arm64') else f'{system}-amd64'
                self.assertEqual(directory.name, f'{prefix}-{media_tools._PAYLOADS[system][0]}')
                for name in names:
                    binary = directory / name
                    self.assertEqual(shutil.which(name), str(binary))
                    held = binary.rename(binary.with_suffix('.held'))
                    self.assertEqual(subprocess.run([name], timeout=10).returncode, 1)
                    held.rename(binary)
            self.assertEqual(os.environ['PATH'], str(self.home))
            self.assertFalse(guard.exists())
            for name in names:
                binary = directory / name
                held = binary.rename(binary.with_suffix('.held'))
                for bad in ('missing', 'symlink', 'corrupt'):
                    if bad == 'symlink':
                        binary.symlink_to(held)
                    elif bad == 'corrupt':
                        binary.write_bytes(b'changed')
                        binary.chmod(0o700)
                    with self.subTest(name=name, bad=bad), self.assertRaisesRegex(media_tools.StartupError, '缓存'):
                        with media_tools.media_path(root):
                            self.fail('accepted an unsafe cache')
                    self.assertTrue(held.is_file())
                    self.assertEqual(os.path.lexists(binary), bad != 'missing')
                    binary.unlink(missing_ok=True)
                held.rename(binary)


if __name__ == '__main__':
    unittest.main()
