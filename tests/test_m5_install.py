"""Release channel, native installation guards and module dispatch; no pip or GUI."""
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys
import tomllib
import unittest
from unittest.mock import patch

from highlight_agent import entrypoints


ROOT = Path(__file__).resolve().parents[1]
URL = 'https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip'
INSTALL = 'python -m pip install --upgrade --only-binary=:all: ' + URL + ' && python -I -m highlight_agent.bootstrap --full'
MAC = (ROOT / 'docs/apple-silicon.md').read_text('utf-8')


def commands(text):
    return re.findall(r'^```sh\n(.*?)\n```', text, re.M | re.S)


class MainInstallation(unittest.TestCase):
    def test_main_is_the_only_install_channel(self):
        for path in ('README.md', 'docs/install.md', 'docs/apple-silicon.md'):
            text = (ROOT / path).read_text('utf-8')
            with self.subTest(path=path):
                links = re.findall(r'https://github\.com/NonBee98/highlight-agent/archive/[^\s`]+', text)
                self.assertEqual(set(links), {URL})
                if path != 'docs/apple-silicon.md':
                    self.assertEqual(commands(text)[:2], [INSTALL, 'python -m highlight_agent'])

    def test_distribution_and_module_entry(self):
        config = tomllib.loads((ROOT / 'pyproject.toml').read_text('utf-8'))
        project = config['project']
        self.assertEqual(project['version'], '1.6.3')
        self.assertEqual(project['scripts']['highlight-agent'], 'highlight_agent.entrypoints:gui')
        packaging = config['tool']['setuptools']
        self.assertIn('highlight_agent', packaging['packages'])
        self.assertEqual(packaging['dynamic']['dependencies']['file'], ['requirements.txt'])
        for module in ('__main__', 'mac_check', 'bootstrap', 'media_tools', 'editor_wheels', 'native_bundle_lock'):
            self.assertTrue((ROOT / f'src/highlight_agent/{module}.py').is_file(), module)
        # -m must reach the installed GUI directly, never the console script in PATH.
        with patch.object(entrypoints, 'gui', return_value=17) as gui, \
                patch.object(subprocess, 'Popen', side_effect=AssertionError('unexpected child')), \
                self.assertRaises(SystemExit) as stopped:
            runpy.run_module('highlight_agent', run_name='__main__')
        gui.assert_called_once_with()
        self.assertEqual(stopped.exception.code, 17)

    def test_new_and_existing_environments(self):
        blocks = commands(MAC)
        create = next(block for block in blocks if '-m venv' in block)
        guard, mkdir, venv = map(shlex.split, create.split(' &&\n'))
        self.assertEqual(guard[:3], ['python3.12', '-I', '-c'])
        self.assertEqual(mkdir, ['mkdir', '-m', '700', '$HOME/.highlight-m5'])
        self.assertEqual(venv, ['python3.12', '-I', '-m', 'venv', '$HOME/.highlight-m5'])
        for name in ('m5', 'mac'):
            python = f'~/.highlight-{name}/bin/python'
            block, = [b for b in blocks if URL in b and python in b]
            check, install, complete, verify = map(shlex.split, block.split(' &&\n'))
            self.assertEqual(check, [python, *guard[1:]])
            self.assertEqual(install, [python, '-I', '-m', 'pip', '--isolated', '--require-virtualenv',
                                       'install', '--upgrade', '--only-binary=:all:', URL])
            self.assertEqual(verify[:3], [python, '-I', '-c'])
            self.assertIn('mac_check', verify[3])
            self.assertEqual(complete, [python, '-I', '-m', 'highlight_agent.bootstrap', '--full'])
            self.assertIn(python + ' -I -m highlight_agent' + ('`' if name == 'mac' else '\n'), MAC)
        self.assertIn('~/.highlight-m5/bin/python -I -m highlight_agent', blocks)
        for block in blocks:
            for line in block.splitlines():
                self.assertNotRegex(line, r'^\s*(?:rm|source|highlight-agent|python)\b')
                if ' -m highlight_agent.' in line:
                    self.assertTrue(line.startswith(('~/.highlight-m5/bin/python -I -m ',
                                                     '~/.highlight-mac/bin/python -I -m ')))

    def test_translated_editor_skips_ai_and_native_ai_stops_before_install(self):
        # Run only isolated Python preflights, not the shell, installer, or printed startup commands.
        guard = shlex.split(commands(MAC)[0].split(' &&\n')[0])[-1]
        for name in ('install.sh', 'install-ai.sh'):
            script = (ROOT / 'scripts' / name).read_text('utf-8')
            probe = '/usr/bin/arch -arm64 /usr/bin/true'
            boundary = 'new_env "$repo/.venv"' if name == 'install.sh' else 'exec "$python"'
            self.assertLess(script.index(probe), script.index(boundary))
            code = script.split(probe, 1)[1].split("-IB -c '", 1)[1].split("'", 1)[0]
            self.check_arch(code, 'arm64', 12, 0)
            self.check_arch(code, 'arm64', 13, 0)  # Do not cap editor Python at 3.12.
            if name == 'install-ai.sh':
                self.check_arch(code, 'x86_64', 12, 1)
            else:
                self.check_arch(code, 'x86_64', 12, 1, diagnostic=False)
                self.assertIn('只安装编辑器。使用 Apple GPU 请选原生 arm64 Python', script)
                self.assertIn('! "$python" -IB -c', script.split(probe, 1)[1])
                self.assertIn('export HIGHLIGHT_AUTO_RUNTIME=0', script.split(probe, 1)[1])
                self.assertIn('sys.version_info[:2] < (3, 11)', script)
        self.check_arch(guard, 'arm64', 12, 0)
        self.check_arch(guard, 'x86_64', 12, 1)
        self.check_arch(guard, 'arm64', 13, 1)  # Recommended M5 environment also supports AI.

    def check_arch(self, code, machine, minor, expected, diagnostic=True):
        setup = (f'import platform, sys\nplatform.machine = lambda: {machine!r}\n'
                 f'sys.version_info = (3, {minor}, 0)\n')
        result = subprocess.run([sys.executable, '-IB', '-X', 'utf8', '-c', setup + code],
                                capture_output=True, timeout=15)
        self.assertEqual(result.returncode, expected, result.stderr)
        if expected and diagnostic:
            self.assertIn(b'arm64', result.stderr)
        else:
            self.assertEqual(result.stderr, b'')
