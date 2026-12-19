"""固定快照补缺。只有 status、install 的 key 可来自界面。

install 和底层 download 在调用方的后台线程同步执行；progress 应只投递进度，
不要在回调里等 UI。status 不联网、不写盘、也不等安装锁。不要注册 download 为路由。
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import errno
import hashlib
import http.client
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import sys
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
        if sys.platform == 'darwin' and info.st_nlink != 1:
            raise WeightError('路径不安全：拒绝多重链接的模型文件')
        if info.st_size != f.size or (quick and f.size <= _BLOCK and
                                    _digest(fd, f.name, info).hex() != f.sha):
            raise WeightError(f'已有文件校验不符，未覆盖：{f.name}')
        have[f] = info
    return have, missing


def status(key) -> str:
    """Windows 完整校验 MobileNet；大文件完整性由安装和加载时验证。"""
    if sys.platform == 'win32' and type(key) is str and key == 'mobile':
        from . import weight_win
        return weight_win.status()
    if type(key) is not str or key not in _NAMES:
        return '不支持的本地模型'
    files = _files(key)
    vendor = _VISION in files
    try:
        path = _path(key)
        if sys.platform == 'win32':
            from . import weight_win
            missing = weight_win.missing_files(path, files)
        else:
            with _directory(path) as fd:
                _lock(fd, False)
                if vendor:
                    _vendor(path)
                _, missing = _inspect(fd, files, quick=True)
    except FileNotFoundError:
        if vendor:
            return _VENDOR_ERROR
        missing = files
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


@contextmanager
def _response(url, cancel):
    # 不读取 netrc、HF 登录、浏览器 Cookie 或代理配置，不自动转发任何头或重定向。
    pytorch = url.startswith('https://download.pytorch.org/')
    options = {}
    native = sys.platform in ('win32', 'darwin')
    if native:
        if url != _MOBILE.url and not any(url == f.url for key in _NAMES for f in _files(key) if f != _MANIFEST):
            raise WeightError('拒绝非白名单下载')
        # Use the packaged CA set, not an environment override or SSL key log.
        import ssl
        try:
            import certifi
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.load_verify_locations(cafile=certifi.where())
        except (ImportError, OSError):
            raise WeightError('下载证书组件不可用，请检查应用依赖') from None
        options['context'] = context
    for _ in range(6):
        _check(cancel)
        u = urlsplit(url)
        allowed = (u.netloc in {'download.pytorch.org', 'download-r2.pytorch.org'} if pytorch else
                   u.netloc in _HF_HOSTS or re.fullmatch(r'[a-z0-9-]+\.aws\.cdn\.hf\.co', u.netloc))
        if (u.scheme != 'https' or not allowed or u.fragment or '\\' in url
                or (native and pytorch and u.path != '/models/' + _MOBILE.name)):
            raise WeightError('拒绝非官方或不安全的下载地址')
        conn = http.client.HTTPSConnection(u.netloc, timeout=15, **options)
        try:
            conn.request('GET', u.path + ('?' + u.query if u.query else ''),
                         headers={'Accept-Encoding': 'identity'})
            with conn.getresponse() as r:
                if r.status in (301, 302, 303, 307, 308) and r.getheader('Location'):
                    url = urljoin(url, r.getheader('Location'))
                    continue
                if r.status != 200:
                    raise WeightError(f'官方下载失败（HTTP {r.status}），请稍后重试')
                yield r
                return
        finally:
            conn.close()
    raise WeightError('官方下载重定向次数过多')


def _transfer(f, dst, tick, cancel):
    sha = hashlib.sha256()
    count = 0
    with _response(f.url, cancel) as r:
        if r.getheader('Content-Length') not in (None, str(f.size)):
            raise WeightError('下载文件大小不符')
        while True:
            _check(cancel)
            block = r.read1(min(_BLOCK, f.size + 1 - count))
            if not block:
                break
            count += len(block)
            if count > f.size:
                raise WeightError('下载超出预期大小')
            dst.write(block)
            sha.update(block)
            tick(count)
    if count != f.size or sha.hexdigest() != f.sha:
        raise WeightError(f'下载不完整或 SHA-256 校验失败：{f.name}')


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


def _steps(disk, have, missing, progress, cancel, embedded):
    # Verify every existing file before opening any network connection.
    need = sum(f.size for f in missing)
    if need and shutil.disk_usage(disk).free < need + (32 << 20):
        raise WeightError(f'磁盘空间不足，请预留至少 {need / 1e6 + 34:.0f} MB')
    total = need + sum(f.size for f in have)
    done = 0
    for f in [*have, *missing]:
        _check(cancel)
        label = ('校验 ' if f in have else '准备 ' if embedded and f == _MANIFEST else '下载 ') + f.name
        last = 0.

        def tick(n):
            nonlocal last
            now = time.monotonic()
            if n == 0 or now - last >= .15:
                progress(.99 * ((done + n) / total), f'{label} · {n / f.size:.1%}')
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
    dst.flush()
    os.fsync(dst.fileno())
    info = os.fstat(dst.fileno())
    if sys.platform in ('win32', 'darwin'):
        dst.seek(0)
        if (info.st_nlink != 1 or info.st_size != f.size or
                _read_digest(dst, f.size, cancel).hex() != f.sha or
                _fingerprint(info) != _fingerprint(os.fstat(dst.fileno()))):
            raise WeightError(f'安装文件写入校验失败，未安装：{f.name}')
    return info


def _run(path, files, progress, cancel, *, viclip=False, embedded=False):
    _check(cancel)
    if sys.platform == 'win32':
        from . import weight_win
        missing = weight_win.run(path, files, progress, cancel, embedded)
    else:
        missing = _run_posix(path, files, progress, cancel, viclip, embedded)
    progress(1., '文件校验及安装完成')
    if embedded and missing == [_MANIFEST]:
        return '本地校验完成，已离线补齐清单'
    return '下载并校验完成' if missing else '本地文件校验通过，无需下载'


def _run_posix(path, files, progress, cancel, viclip, embedded):
    with ExitStack() as deferred, _directory(path, create=not viclip) as fd, ExitStack() as temps:
        _lock(fd, True)
        progress(0., '检查本地运行文件和磁盘空间')
        if viclip:
            _vendor(path, cancel)
        have, missing = _inspect(fd, files)
        staged = {}
        for f, tick in _steps(fd, have, missing, progress, cancel, embedded):
            if f in have:
                if _digest(fd, f.name, have[f], cancel, tick).hex() != f.sha:
                    raise WeightError(f'已有文件校验不符，未覆盖：{f.name}')
            else:
                tmp = '.weights-' + secrets.token_hex(16) + '.part'
                readback = sys.platform == 'darwin'
                flags = os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | (os.O_RDWR if readback else os.O_WRONLY)
                with os.fdopen(os.open(tmp, flags, 0o600, dir_fd=fd), 'w+b' if readback else 'wb') as dst:
                    temps.callback(_remove_owned, deferred, fd, tmp, os.fstat(dst.fileno()))
                    staged[f] = tmp, _write(f, dst, tick, cancel, embedded)

        # 全部校验通过后才提交；同目录硬链接是原子且不覆盖的，清单最后发布。
        progress(.99, '校验完成，准备安装')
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
            rollback.pop_all()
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
    mobile = re.fullmatch(r'https://download\.pytorch\.org/models/mobilenet_[a-z0-9_]+-([a-f0-9]{8})\.pth', url)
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
        if (url, sha, size) != _MOBILE[1:]:
            raise WeightError('拒绝非白名单下载')
    if not (mobile and sha.startswith(mobile[1])) and not any(
            (url, sha, size) == f[1:] for files in _FILES.values() for f in files):
        raise WeightError('拒绝非白名单下载')
    path = Path(path)
    if not path.name or path.name == '..' or ':' in path.name or '\\' in path.name:
        raise WeightError('下载目标无效')
    return _safe_run(path.parent, (_File(path.name, url, sha, size),), progress, cancel)