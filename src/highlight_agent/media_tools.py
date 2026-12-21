"""Prefer pinned offline media tools; probe trusted native tools on other hosts."""
from contextlib import ExitStack, contextmanager, redirect_stdout
from functools import lru_cache
import hashlib
from importlib import metadata, resources
import io
import json
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys
import tarfile
import tempfile


# Pin each wheel's cache ID, ffmpeg.tar.xz and both uncompressed binaries.
_PAYLOADS = {
    'linux': ('b6cf22b9a0bf7ff4', 'f78d9e9833dc773cd45ef03f20368b8cd67fd353fd8e85bb61c6aabb69ef0148', {
        'ffmpeg': '384742b75419584d065bbf372613f9f7e8ccf22525b421c16a2ee679a78ee748',
        'ffprobe': 'ae9051af68f52e7ad5706b442577689c74c02da618ca1590caf1ac7199f2931c',
    }),
    'linux-arm64': ('6b3d7c7a46f21588', '3caedf22f31b4fbd53e394ec0127d3ba7cae6b891ee5fe7b1c511015dd123077', {
        'ffmpeg': '091fe4df4902fedd20f4d5accab14d02947a531d14d789cc7e8f18b0a808e6d1',
        'ffprobe': '8e967d51f1e9e7d1c84423417e68625d267128c5014e0c20ae470f53506631ef',
    }),
    'osx': ('b1da83aa4e7e3c46', '8b28cf14b576fa4485fe50d9f2fbc5d8fdafa14ca4d2adff85a6e52af84f4597', {
        'ffmpeg': 'b25689cf2211c0582d317e849912769a1f1c93904fe102c485b5364a425633d1',
        'ffprobe': 'b5df9964b0c2048318fafedcd4e3bbafbc561033cee77de8da1840685d8a9d0d',
    }),
    # PyPI portable_ffmpeg_full-0.5.0-py3-none-macosx_12_0_arm64.whl, SHA-256
    # c146f8c37e25f964c1333a65e27c42068e2b33b727a0ad67df8b7f523329e3b6
    'osx-arm64': ('671856b6c592ba81', '38436f085276ba1325d82481aaa5d9818645fbfb3e4078c8938c06cdb8160512', {
        'ffmpeg': '2e11c6f90993cdb79fff84d3f90044d28316b310e75b3e030cfc9a54f2c9d384',
        'ffprobe': '2738aa46a7f9acbc8ab09a6715554c90f7de603171ac403726765685df6a0059',
    }),
    # PyPI portable_ffmpeg_full-0.5.0-py3-none-win_amd64.whl, SHA-256
    # cfeb70fbde4582cef12b930ba5fa6cba10657c3bf23a1b36f0baeee089fc0c64
    'windows': ('1643a4825efd33e6', '0e9e40b1e0305c84904163de7215b9c879f9a6aa74196045a5060cd1ca093e73', {
        'ffmpeg.exe': 'c930b63cb1ee8b7e2eaf9c15161160edd5c9acad34f0303b5855c8eb142a7e8d',
        'ffprobe.exe': '075848c1bbb8b4e2e0b0ecba06e8ad06c889a8902ed219d6a9f5758c417ca108',
    }),
}
_REINSTALL = 'FFmpeg 离线包缺失或损坏，请重新安装 portable-ffmpeg-full==0.5.0。'
_BAD_CACHE = 'FFmpeg/ffprobe 缓存不完整或校验失败。请移走用户数据目录中的 media-tools 后重试。'
_EXTERNAL = ('找不到可信的 FFmpeg/ffprobe。请将 HIGHLIGHT_FFMPEG_DIR 设为同时包含两者的'
             '本地可信绝对目录，不能使用工作目录或链接。')
_SYSTEM_DIRS = ('/usr/bin', '/usr/local/bin', '/opt/local/bin', '/opt/homebrew/bin')


class StartupError(Exception):
    """An actionable startup error, safe to print without disclosing paths."""


_MAC_REQUIRED = 'Intel Mac 需要 macOS 13 及以上，Apple Silicon 需要 macOS 15 及以上。'
_MAC_COMPAT = r'10\.16(?:\.(?:0|[1-9][0-9]{0,2}))?'


def _require_macos(version: str, source: str, minimum: int) -> None:
    if not re.fullmatch(r'[1-9][0-9]{0,2}(?:\.(?:0|[1-9][0-9]{0,2})){1,2}', version):
        raise StartupError(f'{source}未返回有效的 macOS 版本。{_MAC_REQUIRED}')
    if re.fullmatch(_MAC_COMPAT, version):
        raise StartupError(f'{source}仍返回兼容版本 {version}，无法确认实际系统版本。{_MAC_REQUIRED}')
    if int(version.partition('.')[0]) < minimum:
        raise StartupError(f'{source}检测到 macOS {version}。{_MAC_REQUIRED}')


@lru_cache(maxsize=1)
def _check_compat_macos(reported: str, minimum: int, run) -> None:
    # Startup preflight and FFmpeg verification check the same host. Only a
    # successful probe is reusable; never cache a failed or inconclusive check.
    source = f'Python 报告兼容版本 {reported}，/usr/bin/sw_vers '
    try:
        result = run(['/usr/bin/sw_vers', '-productVersion'], env={'SYSTEM_VERSION_COMPAT': '0'},
                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                     timeout=3, shell=False, check=False)
        output = result.stdout
        if isinstance(output, bytes):
            output = output.decode('ascii')
    except subprocess.TimeoutExpired:
        raise StartupError(f'{source}查询超时，无法确认实际系统版本。{_MAC_REQUIRED}') from None
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise StartupError(f'{source}查询失败，无法确认实际系统版本。{_MAC_REQUIRED}') from None
    if result.returncode != 0:
        raise StartupError(f'{source}查询失败，无法确认实际系统版本。{_MAC_REQUIRED}')
    _require_macos(output.removesuffix('\n') if isinstance(output, str) else '', source, minimum)


def media_platform() -> str:
    """Strict target of the locked installers and native self-check, not the pip editor."""
    if sys.version_info[:2] < (3, 12):
        raise StartupError('离线安装器需要 Python 3.12 或更高版本。')
    machine = platform.machine().lower()
    if sys.platform == 'win32':
        import sysconfig
        if (os.name == 'nt' and machine == 'amd64' and sys.implementation.name == 'cpython'
                and sysconfig.get_platform() == 'win-amd64' and sys.maxsize >= 2**32):
            return 'windows'
        raise StartupError('Windows 仅支持 x64 系统和 AMD64 版 CPython 3.12 或更高版本。')
    if sys.platform == 'linux' and machine in ('x86_64', 'amd64'):
        return 'linux'
    if sys.platform == 'darwin':
        if machine not in ('x86_64', 'arm64'):
            raise StartupError('Mac 需要 x86_64 或 arm64 Python。')
        # The Apple Silicon OpenCV 5.1 wheel targets macOS 15.
        minimum = 15 if machine == 'arm64' else 13
        try:
            version = platform.mac_ver()[0]
        except (OSError, ValueError, IndexError, TypeError):
            raise StartupError(f'Python 无法读取 macOS 版本。{_MAC_REQUIRED}') from None
        if not isinstance(version, str):
            raise StartupError(f'Python 未返回有效的 macOS 版本。{_MAC_REQUIRED}')
        if re.fullmatch(_MAC_COMPAT, version):
            _check_compat_macos(version, minimum, subprocess.run)
        else:
            _require_macos(version, 'Python ', minimum)
        return 'osx-arm64' if machine == 'arm64' else 'osx'
    raise StartupError(f'此版本需要 Windows x64、WSL2、Linux x86-64 或 Mac。{_MAC_REQUIRED}')


def editor_payload() -> str | None:
    """Select a pinned wheel, never infer editor or AI compatibility from it."""
    machine = platform.machine().lower()
    if sys.platform == 'win32':
        import sysconfig
        if machine in ('amd64', 'x86_64') and sysconfig.get_platform() == 'win-amd64':
            return 'windows'
    if sys.platform == 'linux':
        if machine in ('arm64', 'aarch64'):
            return 'linux-arm64'
        if machine in ('x86_64', 'amd64'):
            return 'linux'
    if sys.platform == 'darwin':
        return {'arm64': 'osx-arm64', 'x86_64': 'osx'}.get(machine)
    return None


def private_dir(path: Path) -> None:
    if sys.platform == 'win32':
        from .win_media import pin_directory
        with ExitStack() as stack:
            pin_directory(stack, path, create=True)
        return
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


def _verified_dir(cache: Path, system: str) -> Path:
    from portable_ffmpeg import Architectures, OperatingSystems, core

    if any(metadata.version(p) != '0.5.0' for p in ('portable-ffmpeg-full', 'portable-ffmpeg')):
        raise StartupError(_REINSTALL)
    cache_id, archive_sha, binaries = _PAYLOADS[system]
    host = OperatingSystems(system.removesuffix('-arm64'))
    arch = Architectures.ARM64 if system.endswith('-arm64') else Architectures.AMD64
    config = core.DOWNLOAD_URLS[host][arch]
    archive = resources.files('portable_ffmpeg_full').joinpath('ffmpeg.tar.xz')
    if (config.cache_id != cache_id or config.sha256 != archive_sha or config.binary_sha256 != binaries
            or not isinstance(archive, Path) or archive.is_symlink() or not archive.is_file()
            or _sha256(archive) != archive_sha):
        raise StartupError(_REINSTALL)
    directory = cache / f'{host.value}-{arch.value}-{cache_id}'
    if not os.path.lexists(directory):
        # Never call get_ffmpeg(): it can delete an incomplete cache or fall back to HTTPS.
        # Use only the preverified wheel payload; publish both tools together under the lock.
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            staging = Path(tmp) / 'binaries'
            staging.mkdir(mode=0o700)
            with redirect_stdout(io.StringIO()):
                config.download_files(staging, archive_url=archive.resolve(strict=True).as_uri())
            staging.rename(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise StartupError(_BAD_CACHE)
    for name, digest in binaries.items():
        path = directory / name
        _executable(path)
        if _sha256(path) != digest:
            raise StartupError(_BAD_CACHE)
    return directory


def _probe_tools(tools) -> None:
    """Exercise the software export and probe paths with no user media or network."""
    ffmpeg, ffprobe = (str(tools[name][0]) for name in ('ffmpeg', 'ffprobe'))
    options = dict(cwd=tools['ffmpeg'][0].parent, check=True, timeout=10, shell=False,
                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        sample = subprocess.run([
            ffmpeg, '-nostdin', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=32x32:r=10',
            '-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=mono', '-t', '0.1', '-c:v', 'libx264',
            '-threads:v', '1', '-c:a', 'aac', '-movflags', '+frag_keyframe+empty_moov',
            '-f', 'mp4', 'pipe:1'], stdin=subprocess.DEVNULL, **options).stdout
        if not sample:
            raise ValueError
        result = subprocess.run([
            ffprobe, '-v', 'error', '-protocol_whitelist', 'pipe', '-show_entries',
            'stream=codec_name', '-of', 'json', 'pipe:0'], input=sample, **options)
        if {item['codec_name'] for item in json.loads(result.stdout)['streams']} != {'h264', 'aac'}:
            raise ValueError
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError) as exc:
        raise StartupError('FFmpeg/ffprobe 未通过 H.264 (libx264) 和 AAC 的 MP4 读写检查，请检查 HIGHLIGHT_FFMPEG_DIR。') from exc


def _posix_tools(stack):
    explicit = os.environ.get('HIGHLIGHT_FFMPEG_DIR')
    owners = {0} if explicit is None else {0, os.geteuid()}
    for candidate in _SYSTEM_DIRS if explicit is None else (explicit,):
        directory = Path(candidate)
        if directory.anchor != '/' or '..' in directory.parts or re.search(r'[:\x00-\x1f]', candidate):
            raise StartupError(_EXTERNAL)
        try:
            for parent in (*reversed(directory.parents), directory):
                info = parent.lstat()
                sticky = parent != directory and info.st_uid == 0 and info.st_mode & stat.S_ISVTX
                if (not stat.S_ISDIR(info.st_mode) or info.st_uid not in owners
                        or (info.st_mode & 0o022 and not sticky)):
                    raise StartupError(_EXTERNAL)
            if directory.samefile(Path.cwd()):
                raise StartupError(_EXTERNAL)
            tools = {}
            for name in ('ffmpeg', 'ffprobe'):
                path = directory / name
                _executable(path)
                stream = stack.enter_context(os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb'))
                info = os.fstat(stream.fileno())
                if (info.st_uid not in owners or info.st_nlink != 1 or not stat.S_ISREG(info.st_mode)
                        or info.st_mode & (0o022 | stat.S_ISUID | stat.S_ISGID)):
                    raise StartupError(_EXTERNAL)
                tools[name] = path, stream
            return tools
        except (OSError, StartupError):
            continue
    raise StartupError(_EXTERNAL)


@contextmanager
def media_path(root: Path):
    system = editor_payload()
    if sys.platform == 'win32':
        from .win_media import windows_media
        with windows_media(root, bundled=system is not None):
            yield
        return
    if system is None:
        # Only an unlisted target may use external tools. Never catch a failed
        # wheel/cache verification here. Pin each subprocess to the probed file.
        from .win_media import _process_guard
        with ExitStack() as stack:
            tools = _posix_tools(stack)
            with _process_guard(tools):
                _probe_tools(tools)
                yield
        return
    import fcntl

    cache = root / 'media-tools'
    with ExitStack() as stack:
        try:
            private_dir(cache)
            if sys.platform == 'darwin':
                # Do not depend on flock supporting directories on macOS filesystems.
                fd = os.open(cache / '.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            else:
                fd = os.open(cache, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                if sys.platform == 'darwin' and not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise StartupError(_BAD_CACHE)
                fcntl.flock(fd, fcntl.LOCK_EX)
                directory = _verified_dir(cache, system)
            finally:
                os.close(fd)
            # The legacy editor calls tools by name. If one disappears mid-run, stop
            # PATH lookup before it reaches a similarly named, unverified executable.
            guard = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='.media-guard-', dir=root)))
            for name in ('ffmpeg', 'ffprobe'):
                stop = guard / name
                # /bin/sh is present on both systems; /bin/false is not.
                with stop.open('xb') as script:
                    script.write(b'#!/bin/sh\nexit 1\n')
                stop.chmod(0o700)
                if not os.access(stop, os.X_OK):
                    raise StartupError('无法保护 FFmpeg 的执行路径，请检查数据目录的执行权限。')
        except (ImportError, AttributeError, KeyError, ValueError, tarfile.TarError) as exc:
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