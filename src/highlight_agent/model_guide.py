"""Local model help. Only render locations inside a verified editor request."""
from html import escape
from urllib.parse import urlsplit

from . import paths, weight_manager as wm


NAMES = {'mobile': 'MobileNet', **wm._NAMES}
ACTION = '下载或检查'
RETRY = '重试下载'
_PAGES = {key: source.replace('/resolve/', '/tree/').rstrip('/')
          for key, source in (('viclip', wm._VICLIP), ('wemm', wm._WEMM))}
_OFFICIAL = frozenset([wm._MOBILE.url, *_PAGES.values(),
                       *(f.url for files in wm._FILES.values() for f in files if f != wm._MANIFEST)])


def _link(url, label):
    # Links are built only from the application's pinned download inventory.
    # Never forward the editor's URL, credentials or local file names as parameters.
    if url not in _OFFICIAL:
        return escape(label)
    source = urlsplit(url)
    if (source.scheme != 'https' or source.netloc not in ('download.pytorch.org', 'huggingface.co')
            or source.query or source.fragment):
        return escape(label)
    return (f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer" '
            f'referrerpolicy="no-referrer">{escape(label)}</a>')


def official_link(key, label=None):
    if key == 'mobile':
        return _link(wm._MOBILE.url, label or '从 PyTorch 官网下载')
    return _link(_PAGES[key], label or '打开官方下载页')


def _folder(key):
    try:
        folder = paths.data_root() / 'assets' if key == 'mobile' else wm._path(key)
        text = str(folder)
        if (folder.is_absolute() and '..' not in folder.parts and not text.replace('\\', '/').startswith('//')
                and not any(char in text for char in '\0\r\n')):
            return f'<code class="weight-path" dir="ltr">{escape(text)}</code>'
    except (OSError, ValueError, RuntimeError):
        pass
    return '无法确定保存位置，请检查应用的数据文件夹。'


def _instructions(key, failed):
    # On failure the working download link and retry action are already in the
    # alert above the disclosure. Don't repeat them or expand a list of files.
    page = '' if failed else official_link(key) + '，'
    if key == 'mobile':
        steps = (f'{page}将 <code>{escape(wm._MOBILE.name)}</code> 原名放进上面的文件夹。'
                 '编辑器会生成 <code>shot_features.onnx</code>，不用手动转换。')
    elif key == 'viclip':
        files = wm._files(key)
        model = next(f for f in files if f.name == 'viclip.safetensors')
        steps = (f'{page}将 {_link(model.url, "model.safetensors")} '
                 f'改名为 <code>{escape(model.name)}</code>，放进上面的文件夹。')
        if wm._VISION in files:  # Linux uses the pinned vision tower as well.
            steps += f' 还需把 {_link(wm._VISION.url, wm._VISION.name)} 原名放在一起，不要运行。'
    else:
        # The installer supplies its own pinned SHA256SUMS without a network request.
        files = [f for f in wm._files('wemm') if f != wm._MANIFEST]
        links = ''.join(f'<li>{_link(f.url, f.name)}</li>' for f in files)
        steps = (f'{page}将以下文件原名放进上面的文件夹，不要运行。'
                 f'<details id="weight_files"><summary>文件清单（{len(files)} 个）</summary>'
                 f'<ul>{links}</ul>只需下载此版本的文件，不用下载 <code>SHA256SUMS</code>。</details>')
    finish = '' if failed else f' 放好后点<strong>「{ACTION}」</strong>。'
    return f'<div class="weight-steps">{steps}{finish}</div>'


def location(key, keys, *, failed=False, statuses=None, info=''):
    """Use the same server-selected directories as installation; do no file I/O."""
    if type(key) is not str or key not in NAMES or key not in keys:
        return ''
    statuses = statuses or {}
    other = ''.join(f'<div><b>{NAMES[k]}</b>　{escape(statuses.get(k, ""))}{_folder(k)}</div>'
                    for k in keys if k != key)
    if other:
        other = f'<details id="weight_others"><summary>其他模型</summary>{other}</details>'
    return (f'<details id="weight_manual" data-model="{escape(key)}">'
            '<summary>保存位置与手动下载</summary>'
            f'<div class="weight-folder"><b>{NAMES[key]}</b>{_folder(key)}</div>'
            f'{_instructions(key, failed)}{other}'
            f'<details id="weight_info"><summary>使用说明</summary>{escape(info)}</details></details>')
