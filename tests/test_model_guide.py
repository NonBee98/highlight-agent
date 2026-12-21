"""Read-only checks of the instructions against the actual pinned inventory."""
from html import escape
from html.parser import HTMLParser
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from highlight_agent import model_guide as guide, weight_manager as wm


class Links(HTMLParser):
    def __init__(self, markup):
        super().__init__()
        self.items = []
        self.tags = set()
        self.disclosures = []
        self.feed(markup)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.add(tag)
        if tag == 'a':
            self.items.append(dict(attrs))
        if tag == 'details':
            self.disclosures.append(dict(attrs))


class ModelGuide(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.data = root / 'private-data & <img src=x>'
        self.runtime = root / 'private-models 空格'
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_HOME=str(self.data),
                                     HIGHLIGHT_RUNTIME_ROOT=str(self.runtime)))
        self.enterContext(patch.object(wm, '_ROOTS', {'wemm': self.runtime / 'models/WeMM-Video-2B',
                                                      'viclip': self.runtime / 'viclip'}))
        self.root = root

    def tearDown(self):
        self.assertEqual(list(self.root.iterdir()), [])  # Opening help must not create model directories.

    def links(self, markup):
        parsed = Links(markup)
        self.assertTrue(markup.startswith('<details id="weight_manual"'))
        self.assertIn('<summary>保存位置与手动下载</summary>', markup)
        self.assertIn('请勿覆盖同名文件', markup)
        self.assertNotIn('使用说明', markup)
        self.assertTrue(all('open' not in item for item in parsed.disclosures))
        self.assertFalse(parsed.tags & {'img', 'iframe', 'script', 'link', 'input', 'form'})
        for link in parsed.items:
            self.assertEqual(link['target'], '_blank')
            self.assertEqual(set(link['rel'].split()), {'noopener', 'noreferrer'})
            self.assertEqual(link['referrerpolicy'], 'no-referrer')
            self.assertRegex(link['href'], r'^https://(download\.pytorch\.org|huggingface\.co)/')
            self.assertNotIn('private-', link['href'])
        return [a['href'] for a in parsed.items]

    def test_mobile_download_keep_name_and_protect_html(self):
        markup = guide.location('mobile', ('mobile',))
        self.assertIn(escape(str(self.data / 'assets')), markup)
        self.assertIn('mobilenet_v3_small-047dcff4.pth', markup)
        self.assertIn('shot_features.onnx', markup)
        self.assertIn('下载或检查', markup)
        self.assertEqual(self.links(markup), [wm._MOBILE.url])
        self.assertNotIn('private-models', markup)
        self.assertNotIn('其他模型', markup)
        self.assertNotIn('<img', markup)

    def test_viclip_rename_and_platform_files(self):
        for platform in ('win32', 'darwin', 'linux'):
            with self.subTest(platform=platform), patch.object(sys, 'platform', platform):
                markup = guide.location('viclip', tuple(guide.NAMES))
                selected = markup.split('<div class="weight-steps"', 1)[0]
                self.assertIn(escape(str(wm._path('viclip'))), selected)
                self.assertIn(escape(str(wm._path('wemm'))), markup)
                self.assertIn(escape(str(self.data / 'assets')), markup)
                self.assertIn('model.safetensors', markup)
                self.assertIn('改名为', markup)
                self.assertIn('viclip.safetensors', markup)
                links = self.links(markup)
                self.assertEqual(links[0], wm._VICLIP.replace('/resolve/', '/tree/').rstrip('/'))
                self.assertIn(wm._VICLIP + 'model.safetensors', links)
                self.assertEqual('viclip_vision.py' in markup, platform == 'linux')

    def test_wemm_required_files_and_exact_revision(self):
        markup = guide.location('wemm', tuple(guide.NAMES), info='技术说明 <test>')
        self.assertIn(escape(str(wm._path('wemm'))), markup.split('<div class="weight-steps"', 1)[0])
        self.assertEqual([item['id'] for item in Links(markup).disclosures],
                         ['weight_manual', 'weight_files', 'weight_others'])
        self.assertEqual(markup.count('<div id="weight_info">'), 1)
        self.assertIn('技术说明 &lt;test&gt;', markup.split('id="weight_info"')[1])
        self.assertIn('下载或检查', markup)
        self.assertIn('不要运行', markup)
        links = self.links(markup)
        self.assertEqual(links[0], wm._WEMM.replace('/resolve/', '/tree/').rstrip('/'))
        self.assertEqual(links[1:], [spec.url for spec in wm._files('wemm') if spec != wm._MANIFEST])
        self.assertNotIn('/main/', markup)
        self.assertNotIn(wm._MANIFEST.url, links)
        for name in wm._SIZES:
            self.assertIn(f'>{name}</a>', markup)
        failed = guide.location('wemm', tuple(guide.NAMES), failed=True)
        self.assertEqual(self.links(failed), links[1:])  # Official page already in the visible alert.
        self.assertNotIn('下载或检查', failed)
        self.assertNotIn('weight_info', failed)

    def test_invalid_key_or_bad_root_never_becomes_a_link_or_a_path(self):
        for key in ('../../private', 'https://invalid.example', None, [], 'wemm'):
            self.assertEqual(guide.location(key, ('mobile',)), '')
        with patch.object(wm, '_path', side_effect=ValueError('private-base')):
            markup = guide.location('viclip', ('viclip',))
        self.assertNotIn('private-base', markup)
        self.assertIn('无法确定', markup)
        for url in ('https://invalid.example/data', 'https://huggingface.co/unverified/model',
                    wm._MOBILE.url + '?token=private', 'file:///private'):
            with patch.object(wm, '_MOBILE', wm._MOBILE._replace(url=url)):
                self.assertNotIn('href=', guide.location('mobile', ('mobile',)))
        for path in (Path('//remote/share/private'), Path('relative/private'), self.runtime / '..' / 'private'):
            with patch.object(wm, '_path', return_value=path):
                self.assertNotIn('private', guide.location('viclip', ('viclip',)))
