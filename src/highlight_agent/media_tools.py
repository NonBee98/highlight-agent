"""Use only the verified Linux x86-64 payload supplied by portable-ffmpeg-full 0.5.0."""
from contextlib import ExitStack, contextmanager, redirect_stdout
import hashlib
from importlib import metadata, resources
import io
import os
from pathlib import Path
import platform
import stat
import tarfile
import tempfile


_SHA256 = {
    'ffmpeg': '384742b75419584d065bbf372613f9f7e8ccf22525b421c16a2ee679a78ee748',
    'ffprobe': 'ae9051af68f52e7ad5706b442577689c74c02da618ca1590caf1ac7199f2931c',
}
_REINSTALL = 'FFmpeg 离线包缺失或损坏，请重新安装 portable-ffmpeg-full==0.5.0。'
_BAD_CACHE = 'FFmpeg/ffprobe 缓存不完整或校验失败。请移走用户数据目录中的 media-tools 后重试。'


class StartupError(Exception):
    """An actionable startup error, safe to print without disclosing paths."""


def private_dir(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    # DrvFS without metadata reports 0777 regardless of mode; Windows ACLs apply.
    drvfs = (stat.S_IMODE(info.st_mode) == 0o777 and 'microsoft' in platform.release().lower()
             and len(path.parts) > 3
             and path.parts[1] == 'mnt' and len(path.parts[2]) == 1
             and Path(*path.parts[:3]).is_mount())
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or (not drvfs and info.st_mode & 0o077)):
        raise StartupError('用户数据目录须为当前用户的私有目录（权限 700），不能使用符号链接。')


def _executable(path: Path) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise StartupError(_BAD_CACHE) from exc
    if not stat.S_ISREG(info.st_mode) or not info.st_size or not os.access(path, os.X_OK):
        raise StartupError(_BAD_CACHE)


def _sha256(path: Path) -> str:
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _verified_dir(cache: Path) -> Path:
    import portable_ffmpeg
    from portable_ffmpeg import Architectures, OperatingSystems, core

    if any(metadata.version(p) != '0.5.0' for p in ('portable-ffmpeg-full', 'portable-ffmpeg')):
        raise StartupError(_REINSTALL)
    # Import the full package first: get_ffmpeg() would otherwise try the network.
    archive = resources.files('portable_ffmpeg_full').joinpath('ffmpeg.tar.xz')
    config = core.DOWNLOAD_URLS[OperatingSystems.LINUX][Architectures.AMD64]
    if (not isinstance(archive, Path) or archive.is_symlink() or not archive.is_file()
            or _sha256(archive) != config.sha256):
        raise StartupError(_REINSTALL)
    directory = cache / f'linux-amd64-{config.cache_id}'
    paths = tuple(directory / name for name in _SHA256)
    # The upstream helper deletes incomplete caches. Never let it replace unexpected files.
    if os.path.lexists(directory):
        if directory.is_symlink() or not directory.is_dir():
            raise StartupError(_BAD_CACHE)
        for path in paths:
            _executable(path)

    # 0.5.0 otherwise writes inside site-packages and prints download progress even for file://.
    previous = core.CACHE_DIR
    try:
        core.CACHE_DIR = cache
        with redirect_stdout(io.StringIO()):
            result = portable_ffmpeg.get_ffmpeg()
    finally:
        core.CACHE_DIR = previous
    if result != paths or directory.is_symlink():
        raise StartupError(_BAD_CACHE)
    # A cache hit upstream checks size only. Verify both executables on every launch.
    for path in paths:
        _executable(path)
        if _sha256(path) != _SHA256[path.name]:
            raise StartupError(_BAD_CACHE)
    return directory


@contextmanager
def media_path(root: Path):
    import fcntl

    cache = root / 'media-tools'
    with ExitStack() as stack:
        try:
            private_dir(cache)
            fd = os.open(cache, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                directory = _verified_dir(cache)
            finally:
                os.close(fd)
            # The legacy editor calls tools by name. If one disappears mid-run, stop
            # PATH lookup before it reaches a similarly named, unverified executable.
            guard = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='.media-guard-', dir=root)))
            for name in _SHA256:
                (guard / name).symlink_to('/bin/false')
                if not os.access(guard / name, os.X_OK):
                    raise StartupError('无法保护 FFmpeg 的执行路径，请检查 /bin/false 和数据目录的执行权限。')
        except (ImportError, ValueError, tarfile.TarError) as exc:
            raise StartupError(_REINSTALL) from exc
        except OSError as exc:
            raise StartupError('无法准备离线 FFmpeg，请检查用户数据目录权限、执行权限及剩余空间。') from exc

        previous = os.environ.get('PATH')
        os.environ['PATH'] = os.pathsep.join([str(directory), str(guard), *os.get_exec_path()])
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop('PATH', None)
            else:
                os.environ['PATH'] = previous