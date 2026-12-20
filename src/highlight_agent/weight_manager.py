"""固定快照补缺。只有 status、install 的 key 可来自界面。

install 和底层 download 在调用方的后台线程同步执行；progress 应只投递进度，
不要在回调里等 UI。status 不联网、不写盘、也不等安装锁。不要注册 download 为路由。
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import errno
import hashlib
import http.client
import io
import os
from pathlib import Path
from queue import Empty, Full, Queue
import re
import secrets
import shutil
import socket
import ssl
import stat
import sys
import threading
import time
from typing import NamedTuple
from urllib.parse import urljoin, urlsplit


_ROOT = os.environ.get('HIGHLIGHT_RUNTIME_ROOT')
if _ROOT is not None and (not Path(_ROOT).is_absolute() or '..' in Path(_ROOT).parts):
    raise ValueError('HIGHLIGHT_RUNTIME_ROOT 必须是绝对路径，且不能包含 ..')
if sys.platform in ('win32', 'darwin'):
    _ROOTS = {}  # Native entry points set the runtime root before first use.
elif _ROOT is not None:
    _ROOTS = {'wemm': Path(_ROOT) / 'models/WeMM-Video-2B', 'viclip': Path(_ROOT) / 'viclip'}
else:
    _ROOTS = {'wemm': Path('/mnt/e/models/WeMM-Video-2B'), 'viclip': Path('/mnt/e/cache/highlight_viclip_runtime')}
_NAMES = {'wemm': 'WeMM-Video-2B', 'viclip': 'ViCLIP'}
_WEMM = 'https://huggingface.co/tencent/WeMM-Video-2B/resolve/f569414674a7452f60352c2981ee68f7c548e7f8/'
_VICLIP = 'https://huggingface.co/OpenGVLab/ViCLIP-B-16-hf/resolve/8484a9cb5b1b86e43c3ded53abe7485f52d8b789/'
_SOURCE_SHA = '5074eb19dcb6aca03c73395ab16752a9d117cf9780d59400e4bb4f7df7c08b3c'
_SUMS_SHA = 'af4bcbd6e1de34f54fbaf76c24f406e0c556424c082b8c34ea253d0156eba6a6'
# 原版 ASCII 清单（含文档摘要）；与 worker 一样仅取运行所需的文件。
_SUMS = b"""e838a72327862c29f585b6a5be697b93b1bd92f425b3ad93915f68be3d42263a  LICENSE
8902924ebde28b2241e7cc9ef966dbbd22d175d94088a2ba68f23d99cb9420d5  README.md
5cf26c5a561880138295ce9921c270e1a4c5ca7ac11b489b83fb9c8acbebaf37  README_PROCESSOR.md
273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80  chat_template.jinja
ffdb6cd49251e49f27adf229acae2cf474053b59f629cd516d6825d324366e7b  config.json
43ee3ec8477c6677f06835a893a146d18024aea0145086ceca3b6039e2d91887  configuration_wemm.py
b91f22ecb30192b6919660eb61c01d7602f93ff6764556b1991c71fbe9ca82e6  generation_config.json
b2eac797422294be10295c27f5709c8fda362c55d6f476dcebfd5f38aa65c6dd  h5_modeling_bert.py
b507884daee13857c17d2d97290183e71a5a1044253a49c5a9cb109ba3332907  h5_modeling_whisper.py
2c05a5a88d893d867252b634de82ad03690f3186c6c93004b967c228daa28072  model-00001-of-00002.safetensors
331cd6f66e76e99e1d5060acdeb6e8ccfe35cf86e6d486ed2a4ad6159466ceec  model-00002-of-00002.safetensors
56192ed969c18b52bd53e3b4eb241dee68c4b02c43aaa797d269ddb0b290f99a  model.safetensors.index.json
30c9e34d16f4b3720410c47034b2b807a3686c88f4558d5aab6c102fc1db0bde  modeling_wemm.py
27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516  preprocessor_config.json
8f907439e011c47293a851e28efec1501c36b862ba8c04784d23a0a4a5aa36a8  processing_wemm.py
8bc32c6b513528a11f5bbffcf39fcc93ffebf361f725a829d153565f2f7f70c7  processor_config.json
510fd6ff51823f6b1c820595b5eed750b8ff0ee85961d2f330623b3cf5ff4019  tokenizer.json
83febe739ecefd99f984f546dfdc10149cedf293b9ee0291b99894341188b613  tokenizer_config.json
7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13  video_preprocessor_config.json
2e4b427e3ddabc526f7984066a982bfa7c0a4d56f3d7c979fc41651463461122  wemm_media.py
5a08358f04b011c401d6355cf396caebae4536442df76ae17dc89470c2b1a50e  wemm_video_policy.py
016d7a2bc9b50cf2bed2e901d7ec445260eff890751e94683c8fac0be09eecdb  wemm_zip.py
f4029f5015cf6342da1bfacaa6b4847d7f20ca450019ff7bc5f4ad899e3706c8  wemm_zip_policy.py
57d892abb395c639078b49ecf317698f038303adf1fc976ddf13ff9e9273c77f  wemm-video-capabilities-compact.png
9902c081a70abeaacf34c898c86c44587eebe0fd62f1923225d1726766eb0a7a  wemm-video-architecture.png
"""
_SIZES = {
    'chat_template.jinja': 7_755,
    'config.json': 5_297,
    'configuration_wemm.py': 37_064,
    'generation_config.json': 138,
    'h5_modeling_bert.py': 50_024,
    'h5_modeling_whisper.py': 69_582,
    'model-00001-of-00002.safetensors': 4_296_516_368,
    'model-00002-of-00002.safetensors': 2_270_879_536,
    'model.safetensors.index.json': 103_486,
    'modeling_wemm.py': 103_798,
    'preprocessor_config.json': 390,
    'processing_wemm.py': 24_880,
    'processor_config.json': 2_734,
    'tokenizer.json': 19_989_343,
    'tokenizer_config.json': 1_098,
    'video_preprocessor_config.json': 385,
    'wemm_media.py': 11_378,
    'wemm_video_policy.py': 5_670,
    'wemm_zip.py': 12_156,
    'wemm_zip_policy.py': 1_625,
}


class _File(NamedTuple):
    name: str
    url: str
    sha: str
    size: int


_MOBILE = _File('mobilenet_v3_small-047dcff4.pth',
                'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth',
                '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f', 10_306_551)
_LOCAL_ONLY = ContextVar('local_model_import', default=False)
_LOCAL_CHANGED = '本地模型文件已变化，请重新检查文件后再导入。'


if hashlib.sha256(_SUMS).hexdigest() != _SUMS_SHA:
    raise RuntimeError('内置 WeMM 清单校验失败')
_hashes = {name: sha for sha, name in (line.split() for line in _SUMS.decode('ascii').splitlines())}
_MANIFEST = _File('SHA256SUMS', _WEMM + 'SHA256SUMS', _SUMS_SHA, len(_SUMS))
_VISION = _File('viclip_vision.py', _VICLIP + 'viclip_vision.py',
                'd4098f7dce2b572cdab8c02feb4e325e5e1f0891a4243dff5f5ea109c8ff04fd', 13648)
_FILES = {
    'wemm': tuple(_File(k, _WEMM + k, _hashes[k], n) for k, n in _SIZES.items()) + (_MANIFEST,),
    'viclip': (_VISION, _File('viclip.safetensors', _VICLIP + 'model.safetensors',
                              'af9cfba8b30a4d62fec6bf7a033f748514ae86d04bd53b3a47f17dd4c7af2741',
                              598_452_684)),
}
# 两个快照共用 _FILES 的长度和摘要。远端文件名不一定等于本地文件名。
_MS_REPOS = {
    'wemm': ('WeChat-Vision/WeMM-Video-2B', 'dc77fb7b261aed76e0dca00f61fccbd2e352e159'),
    'viclip': ('Shanghai_AI_Laboratory/ViCLIP-B-16-hf', 'ceefa29d3793a0d2dae7fcf628eefcc7d7042c50'),
}
_MODELSCOPE = {
    f.url: f'https://modelscope.cn/api/v1/models/{repo}/repo?Revision={rev}&FilePath={f.url.rsplit("/", 1)[-1]}'
    for key, (repo, rev) in _MS_REPOS.items() for f in _FILES[key] if f != _MANIFEST
}
_VENDOR_ERROR = 'ViCLIP 运行库缺失或校验失败，请先恢复原版 vendor（einops 和 timm），不能只下载权重'
_BLOCK = 1 << 20


class WeightError(RuntimeError):
    """可直接显示的中文错误，不携带网址、路径或服务端返回内容。"""


def _path(key):
    if sys.platform not in ('win32', 'darwin'):
        return _ROOTS[key]
    from .paths import data_root
    configured = os.environ.get('HIGHLIGHT_RUNTIME_ROOT')
    try:
        root = data_root() if configured is None else Path(configured)
    except ValueError:
        raise WeightError('模型目录无效，请检查用户数据目录') from None
    if not root.is_absolute() or '..' in root.parts or '\0' in str(root):
        raise WeightError('模型目录必须是绝对路径，且不能包含 ..')
    return root / ('models/WeMM-Video-2B' if key == 'wemm' else 'viclip')


def _files(key):
    # Native ViCLIP uses the bundled vision tower, never downloaded Python.
    if key == 'viclip' and sys.platform in ('win32', 'darwin'):
        weights, = (f for f in _FILES[key] if f.name == 'viclip.safetensors')
        return (weights,)
    return _FILES[key]


def _check(cancel):
    if cancel.is_set():
        raise WeightError('已取消下载')


def _stat(fd, name, directory=False):
    s = os.stat(name, dir_fd=fd, follow_symlinks=False)
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (stat.S_ISLNK(s.st_mode) or getattr(s, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not kind(s.st_mode)):
        raise WeightError('路径不安全：拒绝符号链接、重解析点或异常文件类型')
    return s


@contextmanager
def _directory(path, create=False):
    # 整条目录链都用 openat，不对 resolve 后的结果写入；WSL 目录联接按链接拒绝。
    if sys.platform == 'win32':
        raise WeightError('Windows 请使用原生文件句柄')
    if path.anchor != '/' or '..' in path.parts:
        raise WeightError('安装目录无效')
    if (sys.platform == 'linux' and create and Path('/mnt/e') in path.parents
            and not os.path.ismount('/mnt/e')):
        raise WeightError('请先挂载 E 盘')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open('/', flags)
    try:
        for name in path.parts[1:]:
            try:
                info = _stat(fd, name, True)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(name, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
                info = _stat(fd, name, True)
            child = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child
            if not os.path.samestat(info, os.fstat(fd)):
                raise WeightError('安装目录已变更')
        yield fd
    finally:
        os.close(fd)


def _lock(fd, write):
    # 目录描述符随上下文关闭即解锁，不创建可被替换的锁文件。
    import fcntl
    try:
        fcntl.flock(fd, (fcntl.LOCK_EX if write else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BlockingIOError:
        raise WeightError('正在下载或校验中，请稍后再试') from None


@contextmanager
def _locked_directory(path, *, write=False, create=False):
    with _directory(path, create=create) as fd, ExitStack() as release:
        try:
            _lock(fd, write)
        except OSError as exc:
            # Some macOS volumes only support flock on regular files. Readers
            # never create a lock. Writers never truncate or remove a prior one.
            if sys.platform != 'darwin' or exc.errno not in (
                    errno.EISDIR, errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
            name = '.weights.lock'
            flags = os.O_NOFOLLOW | os.O_NONBLOCK
            try:
                info = _stat(fd, name)
            except FileNotFoundError:
                if not write:
                    yield fd
                    return
                info = None
                flags |= os.O_CREAT | os.O_EXCL
            lock = os.open(name, flags | (os.O_RDWR if write else os.O_RDONLY), 0o600, dir_fd=fd)
            release.callback(os.close, lock)
            entry = os.fstat(lock)
            if (not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1 or entry.st_size
                    or (info is not None and not os.path.samestat(info, entry))):
                raise WeightError('模型安装锁异常，请检查目录')
            _lock(lock, write)
            if not os.path.samestat(entry, _stat(fd, name)):
                raise WeightError('模型安装锁已变更')
            if info is None:
                release.callback(_remove_owned, release, fd, name, entry)
        yield fd


def _fingerprint(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _read_digest(src, size, cancel=None, tick=None):
    sha = hashlib.sha256()
    left = size
    while left:
        if cancel is not None:
            _check(cancel)
        block = src.read(min(left, _BLOCK))
        if not block:
            raise WeightError('文件读取不完整')
        left -= len(block)
        sha.update(block)
        if tick:
            tick(size - left)
    return sha.digest()


def _digest(fd, name, info, cancel=None, tick=None):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=fd), 'rb') as src:
        if _fingerprint(os.fstat(src.fileno())) != _fingerprint(info):
            raise WeightError('校验时文件已变更')
        digest = _read_digest(src, info.st_size, cancel, tick)
        if _fingerprint(_stat(fd, name)) != _fingerprint(info):
            raise WeightError('校验时文件已变更')
    return digest


def _vendor(path, cancel=None):
    # 快查只看包入口；安装时复现 worker 的排序与聚合哈希。绝不执行或修改 vendor。
    parts = {'viclip_vision.py': bytes.fromhex(_VISION.sha)}

    def scan(folder):
        _check(cancel)
        with _directory(folder) as fd:
            for name in os.listdir(fd):
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    scan(folder / name)
                elif name.endswith('.py'):
                    info = _stat(fd, name)
                    if info.st_size > 16 << 20 or len(parts) >= 297:
                        raise WeightError(_VENDOR_ERROR)
                    rel = (folder / name).relative_to(path).as_posix()
                    parts[rel] = _digest(fd, name, info, cancel)
                elif stat.S_ISLNK(info.st_mode):
                    raise WeightError(_VENDOR_ERROR)

    try:
        for pkg in ('einops', 'timm'):
            folder = path / 'vendor' / pkg
            with _directory(folder) as fd:
                _stat(fd, '__init__.py')
            if cancel is not None:
                scan(folder)
    except FileNotFoundError:
        raise WeightError(_VENDOR_ERROR) from None
    if cancel is not None:
        sha = hashlib.sha256()
        for name, digest in sorted(parts.items()):
            sha.update(name.encode() + b'\0' + digest)
        if sha.hexdigest() != _SOURCE_SHA:
            raise WeightError(_VENDOR_ERROR)


def _inspect(fd, files, quick=False):
    have, missing = {}, []
    for f in files:
        try:
            info = _stat(fd, f.name)
        except FileNotFoundError:
            missing.append(f)
            continue
        if info.st_nlink != 1:
            raise WeightError('路径不安全：拒绝多重链接的模型文件')
        if info.st_size != f.size or (quick and f.size <= _BLOCK and
                                    _digest(fd, f.name, info).hex() != f.sha):
            raise WeightError(f'已有文件校验不符，未覆盖：{f.name}')
        have[f] = info
    return have, missing


def _missing(key):
    """Read-only inventory. An invalid/locked snapshot is NOT a missing snapshot."""
    files = _files(key)
    vendor = _VISION in files
    try:
        path = _path(key)
        if sys.platform == 'win32':
            from . import weight_win
            return weight_win.missing_files(path, files)
        with _locked_directory(path) as fd:
            if vendor:
                _vendor(path)
            return _inspect(fd, files, quick=True)[1]
    except FileNotFoundError:
        if vendor:
            raise WeightError(_VENDOR_ERROR) from None
        return files


def status(key) -> str:
    """Windows 完整校验 MobileNet；大文件完整性由安装和加载时验证。"""
    if sys.platform == 'win32' and type(key) is str and key == 'mobile':
        from . import weight_win
        return weight_win.status()
    if type(key) is not str or key not in _NAMES:
        return '不支持的本地模型'
    try:
        missing = _missing(key)
    except WeightError as e:
        return str(e)
    except (OSError, ImportError, ValueError):
        return '无法检查本地模型，请检查目录和权限'
    if missing:
        size = sum(f.size for f in missing if f != _MANIFEST)
        if not size:
            return 'WeMM-Video-2B 缺少清单，可离线校验并补齐'
        amount = f'{size / 1e6:.1f} MB' if size >= 100_000 else f'{(size + 999) // 1000} KB'
        return f'{_NAMES[key]} 缺少 {len(missing)} 个文件，需下载约 {amount}'
    return f'{_NAMES[key]} 文件已就位，加载时完整校验'


_HF_HOSTS = {'huggingface.co', 'cas-bridge.xethub.hf.co', 'cdn-lfs.huggingface.co',
             'cdn-lfs.hf.co', 'cdn-lfs-us-1.hf.co', 'cdn-lfs-eu-1.hf.co'}
_IDLE_TIMEOUT = 90
_WAIT_NOTICE = 5
_POLL = .1
_RETRIES = 2
_BACKOFF = 1.
_PROXY_PORT = 'HIGHLIGHT_MODEL_PROXY_PORT'
_LOCAL_PROXY = re.compile(r'(?:http://)?(localhost|127\.0\.0\.1|\[::1\]):([0-9]{1,5})', re.ASCII | re.I)
_proxy_lock = threading.Lock()
_system_proxy = False


def set_system_proxy(enabled: bool) -> None:
    """仅设置本进程的模型下载偏好，不读取或修改系统设置。"""
    global _system_proxy
    with _proxy_lock:
        _system_proxy = enabled is True


def has_proxy_override() -> bool:
    """即使指定的端口无效，也不能回退到其他连接方式。"""
    return _PROXY_PORT in os.environ


def _model_proxy() -> tuple[str, int] | None:
    port = os.environ.get(_PROXY_PORT)
    if port is not None:
        if not re.fullmatch(r'[0-9]{1,5}', port) or not 1 <= int(port) <= 65535:
            raise WeightError('模型代理端口无效，请填写 1 到 65535 的数字')
        return '127.0.0.1', int(port)
    with _proxy_lock:
        if not _system_proxy:
            return None

    # “https” 指目标协议。只接受明文 HTTP CONNECT 端点，不合并环境代理。
    try:
        from urllib import request
        if sys.platform == 'darwin':
            settings = request.getproxies_macosx_sysconf()
        elif sys.platform == 'win32':
            settings = request.getproxies_registry()
        else:
            settings = {}
        endpoint = settings.get('https')
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError, TypeError):
        raise WeightError('无法读取系统代理，请检查本机代理设置') from None
    match = _LOCAL_PROXY.fullmatch(endpoint) if isinstance(endpoint, str) else None
    if not match or not 1 <= int(match[2]) <= 65535:
        raise WeightError('未找到可用的本机 HTTP 代理，请检查系统的 HTTPS 代理设置和端口')
    return ('::1' if match[1] == '[::1]' else '127.0.0.1'), int(match[2])


class _InstallRoute:
    """Only the writer selects a route. Local verification must never look up a proxy."""
    source = None
    proxy = None

    def select(self, url):
        if url != _MOBILE.url and url not in _MODELSCOPE:
            raise WeightError('拒绝非白名单下载')
        if self.source is None:
            source = os.environ.get('HIGHLIGHT_MODEL_SOURCE', 'auto')
            if source not in ('auto', 'huggingface', 'modelscope'):
                raise WeightError('模型下载源无效，HIGHLIGHT_MODEL_SOURCE 仅支持 auto、huggingface 或 modelscope')
            self.proxy = _model_proxy()
            self.source = source
        if url == _MOBILE.url:
            return url, None
        if self.source == 'modelscope':
            return _MODELSCOPE[url], None
        return url, _MODELSCOPE[url] if self.source == 'auto' else None


_INSTALL_ROUTE = ContextVar('model_install_route', default=None)


class _Retry(WeightError):
    """Only transient errors from the network reader, never from the writer."""


@contextmanager
def _response(url, cancel):
    # 不读取 netrc、HF 登录或浏览器 Cookie，不自动转发任何头或重定向。
    pytorch = url == _MOBILE.url
    modelscope = url in _MODELSCOPE.values()
    if not pytorch and not any(url in (f.url, _MODELSCOPE[f.url]) for key in _NAMES
                               for f in _files(key) if f.url in _MODELSCOPE):
        raise WeightError('拒绝非白名单下载')
    options = {}
    offset = cancel.offset if isinstance(cancel, _Reader) else 0
    headers = {'Accept-Encoding': 'identity'}
    if modelscope:
        headers['User-Agent'] = 'Highlight-Agent'
    if offset:
        headers['Range'] = f'bytes={offset}-'
    if sys.platform in ('win32', 'darwin'):
        # Use the packaged CA set, not an environment override or SSL key log.
        try:
            import certifi
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.load_verify_locations(cafile=certifi.where())
        except (ImportError, OSError):
            raise WeightError('下载证书组件不可用，请检查应用依赖') from None
        options['context'] = context
    proxy = cancel.proxy if isinstance(cancel, _Reader) else _model_proxy()
    for _ in range(6):
        _check(cancel)
        u = urlsplit(url)
        if modelscope:
            allowed = u.netloc == 'modelscope.cn'
        elif pytorch:
            allowed = (u.netloc in {'download.pytorch.org', 'download-r2.pytorch.org'}
                       and u.path == '/models/' + _MOBILE.name)
        else:
            allowed = u.netloc in _HF_HOSTS or re.fullmatch(r'[a-z0-9-]+\.aws\.cdn\.hf\.co', u.netloc)
        if u.scheme != 'https' or not allowed or u.fragment or '\\' in url:
            raise WeightError('拒绝非官方或不安全的下载地址')
        target = proxy or (u.netloc,)
        conn = http.client.HTTPSConnection(*target, timeout=_IDLE_TIMEOUT, **options)
        try:
            if proxy:
                # http.client uses the tunnel destination for TLS SNI and verification.
                conn.set_tunnel(u.netloc, 443)
            conn.request('GET', u.path + ('?' + u.query if u.query else ''), headers=headers)
            if isinstance(cancel, _Reader):
                cancel.sock = getattr(conn, 'sock', None)
            _check(cancel)
            with conn.getresponse() as r:
                if r.status in (301, 302, 303, 307, 308) and r.getheader('Location'):
                    if modelscope:
                        raise WeightError('拒绝 ModelScope 下载重定向')
                    url = urljoin(url, r.getheader('Location'))
                    continue
                if r.status in (408, 429) or 500 <= r.status < 600:
                    raise _Retry(f'服务器暂时不可用（HTTP {r.status}）')
                if r.status != 200 and not (offset and r.status == 206):
                    raise WeightError(f'官方下载失败（HTTP {r.status}），请稍后重试')
                yield r
                return
        finally:
            conn.close()
    raise WeightError('官方下载重定向次数过多')


class _Reader(threading.Event):
    """One GET. The I/O thread owns no file, hash, UI callback or user event."""
    sock = None

    def __init__(self, offset, proxy):
        super().__init__()
        self.offset = offset
        self.proxy = proxy
        self.queue = Queue(maxsize=2)

    def send(self, item):
        while not self.is_set():
            try:
                self.queue.put(item, timeout=_POLL)
                return
            except Full:
                pass

    def run(self, f, url):
        route = '代理' if self.proxy else '网络'
        try:
            with _response(url, self) as r:
                pos = self.offset
                span = r.getheader('Content-Range')
                if getattr(r, 'status', 200) == 206:
                    if not pos or span != f'bytes {pos}-{f.size - 1}/{f.size}':
                        raise WeightError('续传范围与原文件不符，已停止，请重新下载')
                else:
                    # ModelScope LFS also sends Content-Range for a complete 200.
                    # A retry returning the whole file must reset the old prefix.
                    if span is not None and not (url in _MODELSCOPE.values()
                                                 and span == f'bytes 0-{f.size - 1}/{f.size}'
                                                 and r.getheader('Content-Length') == str(f.size)):
                        raise WeightError('下载范围响应异常，已停止，请重新下载')
                    pos = 0
                if (r.getheader('Content-Length') not in (None, str(f.size - pos)) or
                        r.getheader('Content-Encoding') not in (None, 'identity')):
                    raise WeightError('下载文件大小或编码不符，请重新下载')
                if pos != self.offset:
                    self.send('restart')  # HTTP 200 ignored Range: never append it.
                while not self.is_set():
                    block = r.read1(min(_BLOCK, f.size + 1 - pos))
                    if not block:
                        if pos != f.size:
                            raise _Retry('连接提前断开，文件接收不完整')
                        break
                    pos += len(block)
                    if pos > f.size:
                        raise WeightError('下载超出预期大小，请重新下载')
                    self.send(block)
            self.send(None)
        except WeightError as exc:
            self.send(exc.with_traceback(None))
        except TimeoutError:
            self.send(_Retry(f'{route}连接超时'))
        except (ConnectionError, socket.gaierror, http.client.IncompleteRead):
            self.send(_Retry(f'{route}连接中断或无法连接服务器'))
        except ssl.SSLError:
            self.send(WeightError('TLS 安全连接或证书校验失败，请检查系统时间和网络后重试'))
        except OSError as exc:
            if exc.errno in (errno.ENETDOWN, errno.ENETUNREACH, errno.ENETRESET, errno.EHOSTUNREACH):
                self.send(_Retry(f'{route}不可达'))
            elif self.proxy:
                self.send(WeightError('本机代理无法建立下载连接，请检查代理端口和 HTTP CONNECT 支持'))
            else:
                self.send(WeightError('无法建立下载连接，请检查网络和系统权限后重试'))
        except Exception:
            self.send(WeightError(f'下载响应异常，请检查{route}后重试'))

    def stop(self):
        self.set()
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)  # unblock headers or a body read
            except OSError:
                pass


def _transfer(f, dst, tick, cancel):
    # Only the owner may write or reset the stage. A blocked DNS resolver or
    # late socket response cannot touch it after cancellation or a new attempt.
    _check(cancel)
    if _LOCAL_ONLY.get():
        raise WeightError(_LOCAL_CHANGED)
    route = _INSTALL_ROUTE.get() or _InstallRoute()
    url, backup = route.select(f.url)
    proxy = route.proxy
    sha = hashlib.sha256()
    count = 0
    for attempt in range(_RETRIES + 1):
        _check(cancel)
        reader = _Reader(count, proxy)
        worker = threading.Thread(target=reader.run, args=(f, url), daemon=True, name='weight-reader')
        worker.start()
        resume = '断点续传' if count else ''
        recovering = bool(attempt)
        since, notice = time.monotonic(), _WAIT_NOTICE
        try:
            while True:
                _check(cancel)
                try:
                    block = reader.queue.get(timeout=_POLL)
                except Empty:
                    idle = time.monotonic() - since
                    if idle >= _IDLE_TIMEOUT:
                        raise _Retry('等待代理连接超时' if proxy else '等待网络超时')
                    if idle >= notice:
                        tick(count, stage=f'等待网络 {int(idle)} 秒')
                        recovering = True
                        notice = idle + _WAIT_NOTICE
                    continue
                _check(cancel)
                if isinstance(block, WeightError):
                    raise block
                if block is None:
                    break
                if block == 'restart':
                    dst.seek(0)
                    dst.truncate()
                    sha, count = hashlib.sha256(), 0
                    resume = '源站不支持续传，已从头下载'
                    tick(count, stage='正在重试 ' + resume)
                else:
                    dst.write(block)
                    sha.update(block)
                    count += len(block)
                    if recovering:
                        tick(count, stage=('已恢复下载 ' + resume).rstrip())
                        recovering, resume = False, ''
                    else:
                        tick(count)
                since, notice = time.monotonic(), _WAIT_NOTICE
            break
        except _Retry as exc:
            _check(cancel)
            if attempt == _RETRIES or count == f.size:
                raise WeightError(f'{f.name} 下载失败：{exc}。请检查网络后重试') from None
            reason = str(exc)
        finally:
            reader.stop()
            worker.join(timeout=_POLL)
        delay = _BACKOFF * 2 ** attempt
        action = '尝试断点续传' if count else '重新连接'
        # A partial file gets one same-origin resume within the existing retry budget.
        if backup and (not count or attempt):
            if attempt:
                # model_fetch coalesces consecutive retry notices in the job log.
                tick(count, stage='原站续传中断')
            url, backup = backup, None
            action = '切换到 ModelScope ' + action
        tick(count, stage=f'正在重试 {attempt + 1}/{_RETRIES}：{reason}，{delay:g} 秒后{action}')
        cancel.wait(delay)
    _check(cancel)
    if count != f.size or sha.hexdigest() != f.sha:
        raise WeightError(f'下载不完整或 SHA-256 校验失败：{f.name}，请重新下载')
    if url != f.url:
        route.source = 'modelscope'


def _remove_owned(deferred, fd, name, info):
    def unlink_if_same(parent):
        try:
            if os.path.samestat(os.stat(name, dir_fd=parent, follow_symlinks=False), info):
                os.unlink(name, dir_fd=parent)
        except FileNotFoundError:
            pass

    try:
        unlink_if_same(fd)
    except OSError as exc:
        if sys.platform != 'linux' or exc.errno != errno.ENXIO:
            raise
        # WSL 的挂载盘在目录被改名后，旧 dir_fd 的 *at 可能返回 ENXIO。
        # 仅重开内核记录的原目录、按设备和 inode 核实本次创建的文件后清理。
        moved = Path(os.readlink(f'/proc/self/fd/{fd}'))
        parent_info = os.fstat(fd)

        @deferred.callback
        def after_directory_closed():
            # 旧句柄关闭前，9p 不一定能重新打开这个目录。
            with _directory(moved) as fresh:
                if os.path.samestat(parent_info, os.fstat(fresh)):
                    unlink_if_same(fresh)


def _emit(progress, fraction, stage, name, n, size):
    # Bytes describe the current file. The percentage is for the whole operation,
    # including verification and publication, never a rounded-up file fraction.
    if progress is None:
        return
    amount = (f'{n / 1e6:.1f}/{size / 1e6:.1f} MB' if size >= 1_000_000
              else f'{n}/{size} 字节')
    progress(fraction, f'{stage} {name} · {amount} · {int(fraction * 100)}%')


def _mobile_input(folder, progress=None, cancel=None):
    """Read only the fixed archive inside the already pinned assets directory."""
    f = _MOBILE
    with ExitStack() as pins:
        if sys.platform == 'win32':
            from .weight_win import reader
            try:
                src = pins.enter_context(reader(folder / f.name))
            except FileNotFoundError:
                return None
            info = os.fstat(src.fileno())
        else:
            try:
                info = _stat(folder, f.name)
            except FileNotFoundError:
                return None
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            src = pins.enter_context(os.fdopen(os.open(f.name, flags, dir_fd=folder), 'rb'))
            if _fingerprint(info) != _fingerprint(os.fstat(src.fileno())):
                raise WeightError(_LOCAL_CHANGED)
        if info.st_nlink != 1:
            raise WeightError('路径不安全：请放入原始文件，不要使用链接')
        if info.st_size != f.size:
            raise WeightError(f'{f.name} 大小不符，请移走后重新下载')
        _emit(progress, .05, '校验本地文件', f.name, 0, f.size)
        if cancel is not None:
            _check(cancel)
        data = src.read(f.size)
        current = os.fstat(src.fileno()) if sys.platform == 'win32' else _stat(folder, f.name)
        if current.st_nlink != 1 or _fingerprint(info) != _fingerprint(current):
            raise WeightError(_LOCAL_CHANGED)
        if len(data) != f.size or hashlib.sha256(data).hexdigest() != f.sha:
            raise WeightError(f'{f.name} 校验失败，请移走后重新下载')
        return data


def _mobile_status(state):
    if state == 'ready':
        return 'MobileNet 已就位，校验通过'
    if state == 'local':
        return 'MobileNet 已找到本地文件，校验后即可离线导入。'
    return 'MobileNet 缺少权重，需下载约 10.3 MB'


def _mobile_source(folder, progress, cancel):
    data = _mobile_input(folder, progress, cancel)
    if data is not None:
        _emit(progress, .9, '校验并转换本地文件', _MOBILE.name, len(data), _MOBILE.size)
        _check(cancel)
        return data, '导入'
    if _LOCAL_ONLY.get():
        raise WeightError(_LOCAL_CHANGED)
    return _mobile_archive(progress, cancel), '下载'


def _mobile_archive(progress, cancel):
    """Bounded, pinned input to mobile_restore. No pickle or persistent raw file."""
    last = 0.

    def tick(n, *, stage=None):
        nonlocal last
        now = time.monotonic()
        if stage or not n or now - last >= .15:
            _emit(progress, .85 * n / _MOBILE.size, stage or '下载', _MOBILE.name, n, _MOBILE.size)
            last = now
        _check(cancel)

    tick(0)
    with io.BytesIO() as raw:
        _transfer(_MOBILE, raw, tick, cancel)
        _emit(progress, .9, '校验并转换', _MOBILE.name, _MOBILE.size, _MOBILE.size)
        _check(cancel)
        return raw.getvalue()


def _steps(disk, have, missing, progress, cancel, embedded):
    # Verify every existing file before opening any network connection.
    if _LOCAL_ONLY.get() and any(not embedded or f != _MANIFEST for f in missing):
        raise WeightError(_LOCAL_CHANGED)
    need = sum(f.size for f in missing)
    if need and shutil.disk_usage(disk).free < need + (32 << 20):
        raise WeightError(f'磁盘空间不足，请预留至少 {need / 1e6 + 34:.0f} MB')
    total = need + sum(f.size for f in have)
    done = 0
    for f in [*have, *missing]:
        _check(cancel)
        label = '校验' if f in have else '准备' if embedded and f == _MANIFEST else '下载'
        last = 0.

        def tick(n, verify=False, *, stage=None):
            nonlocal last
            now = time.monotonic()
            if stage or n == 0 or now - last >= .15:
                # Reserve part of each new file for the on-disk SHA-256 pass.
                count = n if f in have else (.9 * f.size + .1 * n if verify else .9 * n)
                _emit(progress, .99 * ((done + count) / total),
                      stage or ('校验写入' if verify else label), f.name, n, f.size)
                last = now
            _check(cancel)

        tick(0)
        yield f, tick
        done += f.size


def _write(f, dst, tick, cancel, embedded):
    if embedded and f == _MANIFEST:
        dst.write(_SUMS)
    else:
        _transfer(f, dst, tick, cancel)
    tick(0, True)
    return _verify_write(f, dst, cancel, lambda n: tick(n, True))


def _verify_write(f, dst, cancel, tick=None):
    dst.flush()
    os.fsync(dst.fileno())
    info = os.fstat(dst.fileno())
    dst.seek(0)
    if (info.st_nlink != 1 or info.st_size != f.size or
            _read_digest(dst, f.size, cancel, tick).hex() != f.sha or
            _fingerprint(info) != _fingerprint(os.fstat(dst.fileno()))):
        raise WeightError(f'安装文件写入校验失败，未安装：{f.name}')
    return info


def _run(path, files, progress, cancel, *, viclip=False, embedded=False):
    _check(cancel)
    token = _INSTALL_ROUTE.set(_InstallRoute())
    try:
        if sys.platform == 'win32':
            from . import weight_win
            missing = weight_win.run(path, files, progress, cancel, embedded)
        else:
            missing = _run_posix(path, files, progress, cancel, viclip, embedded)
    finally:
        _INSTALL_ROUTE.reset(token)
    last = missing[-1] if missing else files[-1]
    _emit(progress, 1., '文件校验及安装完成', last.name, last.size, last.size)
    if embedded and missing == [_MANIFEST]:
        return '本地校验完成，已离线补齐清单'
    return '下载并校验完成' if missing else '本地文件校验通过，无需下载'


@contextmanager
def _stage_posix(fd, temps, deferred):
    tmp = '.weights-' + secrets.token_hex(16) + '.part'
    flags = os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_RDWR
    with os.fdopen(os.open(tmp, flags, 0o600, dir_fd=fd), 'w+b') as dst:
        temps.callback(_remove_owned, deferred, fd, tmp, os.fstat(dst.fileno()))
        yield tmp, dst


def _publish_posix(path, fd, have, staged, cancel, deferred):
    # 全部校验通过后才提交；同目录硬链接是原子且不覆盖的，清单最后发布。
    _check(cancel)
    with _directory(path) as current, ExitStack() as rollback:
        if not os.path.samestat(os.fstat(current), os.fstat(fd)):
            raise WeightError('安装目录已变更')
        for f, info in have.items():
            if _fingerprint(info) != _fingerprint(_stat(fd, f.name)):
                raise WeightError('已有文件已变更，停止安装')
        for f, (tmp, info) in staged.items():
            _check(cancel)
            if info.st_size != f.size or _fingerprint(info) != _fingerprint(_stat(fd, tmp)):
                raise WeightError('临时文件已变更，停止安装')
            os.link(tmp, f.name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            rollback.callback(_remove_owned, deferred, fd, f.name, info)
            if not os.path.samestat(info, _stat(fd, f.name)):
                raise WeightError('安装文件已变更')
        _check(cancel)
        rollback.pop_all()


def _run_posix(path, files, progress, cancel, viclip, embedded):
    with ExitStack() as deferred, _locked_directory(path, write=True, create=not viclip) as fd, ExitStack() as temps:
        _emit(progress, 0., '检查本地文件和磁盘空间', files[0].name, 0, files[0].size)
        if viclip:
            _vendor(path, cancel)
        have, missing = _inspect(fd, files)
        staged = {}
        for f, tick in _steps(fd, have, missing, progress, cancel, embedded):
            if f in have:
                if _digest(fd, f.name, have[f], cancel, tick).hex() != f.sha:
                    raise WeightError(f'已有文件校验不符，未覆盖：{f.name}')
            else:
                with _stage_posix(fd, temps, deferred) as (tmp, dst):
                    staged[f] = tmp, _write(f, dst, tick, cancel, embedded)
        _emit(progress, .99, '校验通过，准备安装', f.name, f.size, f.size)
        _publish_posix(path, fd, have, staged, cancel, deferred)
    return missing


def _safe_run(*args, **kwargs):
    try:
        return _run(*args, **kwargs)
    except WeightError:
        raise
    except FileExistsError:
        raise WeightError('目标文件已出现，未覆盖，请重新检查') from None
    except FileNotFoundError:
        if kwargs.get('viclip'):
            raise WeightError(_VENDOR_ERROR) from None
        raise WeightError('安装目录或文件缺失，请先检查本地环境') from None
    except (http.client.HTTPException, OSError, ValueError, ImportError, NotImplementedError):
        raise WeightError('下载或写入失败，请检查网络、目录权限和磁盘空间后重试') from None


def install(key, progress, cancel) -> str:
    """后台线程入口；成功、错误及取消均返回中文状态，不向外暴露异常详情。"""
    if sys.platform == 'win32' and type(key) is str and key == 'mobile':
        from . import weight_win
        return weight_win.install(progress, cancel)
    if type(key) is not str or key not in _NAMES:
        return '不支持的本地模型'
    try:
        files = _files(key)
        result = _safe_run(_path(key), files, progress, cancel,
                           viclip=_VISION in files, embedded=key == 'wemm')
        return f'{_NAMES[key]} {result}'
    except WeightError as e:
        return str(e)


def download(url, path, sha, size, progress, cancel) -> str:
    """仅供服务端固定常量复用，成功返回中文，失败或取消抛 WeightError。"""
    if not (type(url) is str and type(sha) is str and re.fullmatch('[0-9a-f]{64}', sha)
            and type(size) is int and size > 0):
        raise WeightError('下载参数无效')
    mobile = (url, sha, size) == _MOBILE[1:]
    if sys.platform in ('win32', 'darwin'):
        if mobile and sys.platform == 'win32':
            raise WeightError('请在本机编辑器选择 MobileNet')
        if not mobile:
            # Do not let callers redirect pinned snapshots to unrelated directories.
            for key in _NAMES:
                for f in _files(key):
                    if (url, sha, size) == f[1:]:
                        parent = _path(key)
                        if Path(path) != parent / f.name:
                            raise WeightError('下载目标无效')
                        return _safe_run(parent, (f,), progress, cancel, embedded=f == _MANIFEST)
            raise WeightError('拒绝非白名单下载')
    if not mobile and not any(
            (url, sha, size) == f[1:] for files in _FILES.values() for f in files):
        raise WeightError('拒绝非白名单下载')
    path = Path(path)
    if not path.name or path.name == '..' or ':' in path.name or '\\' in path.name:
        raise WeightError('下载目标无效')
    return _safe_run(path.parent, (_File(path.name, url, sha, size),), progress, cancel,
                     embedded=url == _MANIFEST.url)