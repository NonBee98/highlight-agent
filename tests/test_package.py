"""Smoke-test the installed distribution, not the source tree or a running editor."""
from importlib import metadata, resources
import json
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile
import unittest


class InstalledPackage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='highlight-test-')
        self.addCleanup(temp.cleanup)
        self.cwd = Path(temp.name).resolve()
        self.home = self.cwd / 'application data'
        self.bin = Path(sysconfig.get_path('scripts'))
        self.env = dict(HOME=str(self.cwd), HIGHLIGHT_HOME=str(self.home),
                        TMPDIR=str(self.cwd), PATH='/usr/bin:/bin', LANG='C.UTF-8',
                        CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                        GRADIO_ANALYTICS_ENABLED='False', OPENBLAS_NUM_THREADS='1',
                        OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')

    def invoke(self, *args, fail=False):
        proc = subprocess.run([str(self.bin / 'highlight'), *args], cwd=self.cwd,
                              env=self.env, capture_output=True, text=True,
                              encoding='utf-8', timeout=120)
        self.assertEqual(proc.returncode, 2 if fail else 0, proc.stderr)
        message = proc.stderr if fail else proc.stdout
        self.assertEqual(len(message.splitlines()), 1, message)
        self.assertFalse(proc.stdout if fail else proc.stderr)
        data = json.loads(message)
        self.assertIs(data['ok'], not fail)
        return data

    def test_distribution(self):
        dist = metadata.distribution('highlight-agent')
        scripts = {e.name: e.value for e in dist.entry_points if e.group == 'console_scripts'}
        for command in ('highlight', 'highlight-agent'):
            self.assertTrue(scripts[command].startswith('highlight_agent.'))
            self.assertTrue(os.access(self.bin / command, os.X_OK))
        package = resources.files('highlight_agent')
        self.assertIn('transformers==', (package / 'requirements-wemm.txt').read_text(encoding='utf-8'))
        assets = package / 'assets'
        self.assertTrue((assets / 'icons' / 'play.svg').is_file())
        self.assertTrue((assets / 'mobile_graph.bin').is_file())
        self.assertTrue((assets.parent / 'agent' / 'cpubone_nano.onnx').is_file())
        self.assertFalse((assets / 'shot_features.onnx').is_file())

    def test_commands_outside_checkout(self):
        for name in ('highlight', 'highlight-agent'):
            with self.subTest(command=name):
                p = subprocess.run([str(self.bin / name), '--help'], cwd=self.cwd,
                                   env=self.env, capture_output=True, timeout=60)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertTrue(p.stdout.strip())
        self.invoke('auto', 'missing.mp4', '-o', 'result.mp4', fail=True)
        self.assertFalse((self.cwd / 'result.mp4').exists())

    def test_render_and_no_overwrite(self):
        # The first invocation must work without a system-wide FFmpeg or model.
        self.invoke('probe', 'missing.mp4', fail=True)
        self.assertTrue((resources.files('portable_ffmpeg_full') / 'ffmpeg.tar.xz').is_file())
        ffmpeg, = (self.home / 'media-tools').glob('*/ffmpeg')
        self.assertTrue(os.access(ffmpeg, os.X_OK))
        source = '本地 样片.mp4'
        subprocess.run([str(ffmpeg), '-v', 'error', '-n', '-nostdin',
                        '-f', 'lavfi', '-i', 'testsrc2=size=192x108:rate=24:duration=2',
                        '-f', 'lavfi', '-i', 'sine=frequency=440:duration=2',
                        '-c:v', 'libx264', '-threads:v', '1', '-c:a', 'aac', source],
                       cwd=self.cwd, env=self.env, check=True, timeout=60)
        self.assertTrue(self.invoke('probe', source)['has_audio'])
        args = ('render', source, '--range', '0:0.5', '--range', '1:1.5', '-o', 'out.mp4')
        render = self.invoke(*args)
        self.assertEqual(render['clips'], 2)
        self.assertAlmostEqual(render['duration'], 1., delta=.05)
        output = self.cwd / 'out.mp4'
        saved = output.read_bytes()
        self.invoke(*args, fail=True)
        self.assertEqual(output.read_bytes(), saved)
        self.assertTrue(self.invoke('probe', output.name)['has_audio'])
        subprocess.run([str(ffmpeg), '-v', 'error', '-nostdin', '-xerror', '-i', output.name,
                        '-map', '0:v', '-map', '0:a', '-f', 'null', '-'],
                       cwd=self.cwd, env=self.env, check=True, timeout=60)


if __name__ == '__main__':
    unittest.main()
