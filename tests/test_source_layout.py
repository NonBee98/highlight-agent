from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
CODE = {'.py', '.css', '.js', '.mjs', '.sh', '.ps1', '.html', '.ts', '.tsx'}


class SourceLayout(unittest.TestCase):
    def test_source_file_length(self):
        files = [ROOT / 'install.py']
        for folder in ('src/highlight_agent', 'scripts', 'tests'):
            files.extend(p for p in (ROOT / folder).rglob('*')
                         if p.suffix in CODE and p.is_file() and not p.is_symlink())
        self.assertIn(ROOT / 'src/highlight_agent/app.py', files)
        too_long = {}
        for path in files:
            count = len(path.read_bytes().splitlines())
            if count > 1200:
                too_long[str(path.relative_to(ROOT))] = count
        self.assertEqual(too_long, {}, 'Split large files by responsibility')
