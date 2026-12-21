"""Windows media pins and the subprocess guard shared with external tools."""
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
from importlib import metadata, resources
import ntpath
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile

from .media_tools import StartupError, _BAD_CACHE, _EXTERNAL, _PAYLOADS, _REINSTALL, _probe_tools


_CACHE_ID, _ARCHIVE_SHA, _BINARIES = _PAYLOADS['windows']
_MEMBERS = set(_BINARIES) | {'FFmpeg-GPL-3.0.txt', 'THIRD_PARTY_NOTICES.txt', 'SOURCE.txt', 'PROVENANCE.json'}
_UNSAFE = '请将 HIGHLIGHT_HOME 指向安装目录外的本地私有目录，不能使用链接、重解析点或分号。'


def _is_reserved(part: str) -> bool:
    if hasattr(ntpath, 'isreserved'):
        return ntpath.isreserved(part)
    return PureWindowsPath(part).is_reserved()  # CPython 3.11–3.12


def _local_path(path: PureWindowsPath) -> None:
    if (not path.is_absolute() or not re.fullmatch('[A-Za-z]:', path.drive) or len(path.parts) < 2
            or any(part.endswith((' ', '.')) or re.search(r'[\x00-\x1f:;"<>|?*]', part)
                   or _is_reserved(part) for part in path.parts[1:])):
        raise StartupError(_UNSAFE)


def _open(path: Path, *, folder: bool):
    """Inspect the object itself, including reparse tags that lstat may follow."""
    import _winapi
    import ctypes

    # OPEN_REPARSE_POINT | BACKUP_SEMANTICS. Deny delete/rename along the
    # entire path and additionally deny concurrent writes to the file bytes.
    handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, 3 if folder else 1,
                                0, _winapi.OPEN_EXISTING, 0x00200000 | 0x02000000, 0)
    try:
        tag = (ctypes.c_uint32 * 2)()  # FILE_ATTRIBUTE_TAG_INFO
        if not ctypes.windll.kernel32.GetFileInformationByHandleEx(
                ctypes.c_void_p(handle), 9, ctypes.byref(tag), ctypes.sizeof(tag)):
            raise ctypes.WinError()
        if (tag[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or bool(tag[0] & stat.FILE_ATTRIBUTE_DIRECTORY) != folder):
            raise StartupError(_UNSAFE if folder else _BAD_CACHE)
        return handle
    except BaseException:
        _winapi.CloseHandle(handle)
        raise


def _folder(stack: ExitStack, path: Path, *, create=False) -> None:
    import _winapi

    try:
        handle = _open(path, folder=True)
    except FileNotFoundError:
        if not create:
            raise
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:  # concurrent first launch: inspect the winner
            pass
        handle = _open(path, folder=True)
    stack.callback(_winapi.CloseHandle, handle)


def pin_directory(stack: ExitStack, path: Path, *, create=False) -> None:
    _local_path(path)
    for parent in (*reversed(path.parents), path):
        _folder(stack, parent, create=create and parent != Path(path.anchor))


def prepare_data(root: Path) -> None:
    _local_path(root)
    if (root.is_relative_to(Path(__file__).resolve().parents[1])
            or (sys.prefix != sys.base_prefix and root.is_relative_to(Path(sys.prefix).resolve()))):
        raise StartupError(_UNSAFE)
    with ExitStack() as stack:
        pin_directory(stack, root, create=True)
        for name in ('assets', 'runs'):
            _folder(stack, root / name, create=True)


def _reader(stack, path):
    import _winapi
    import msvcrt

    handle = _open(path, folder=False)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise
    stream = stack.enter_context(os.fdopen(fd, 'rb'))  # owns handle
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_size:
        raise StartupError(_BAD_CACHE)
    return stream


def _publish(cache, directory, archive):
    # Only copy known regular members; never extract arbitrary archive paths,
    # create symlinks, use a downloader, or repair an existing damaged cache.
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        staging = Path(tmp) / 'binaries'
        remaining = _MEMBERS.copy()
        with ExitStack() as pins:
            _folder(pins, Path(tmp))
            staging.mkdir(mode=0o700)
            _folder(pins, staging)
            with tarfile.open(fileobj=archive, mode='r|xz') as package:
                for item in package:
                    if not item.isfile() or item.name not in remaining:
                        raise StartupError(_REINSTALL)
                    remaining.remove(item.name)
                    with package.extractfile(item) as source, (staging / item.name).open('xb') as target:
                        shutil.copyfileobj(source, target, 1024 * 1024)
            if remaining:
                raise StartupError(_REINSTALL)
        try:
            staging.rename(directory)  # Win32 never replaces an existing directory
        except FileExistsError:
            pass  # Another process published first; verify its files below.


def _verify_archive(cache, directory):
    from portable_ffmpeg import Architectures, OperatingSystems, core

    config = core.DOWNLOAD_URLS[OperatingSystems.WINDOWS][Architectures.AMD64]
    if (any(metadata.version(p) != '0.5.0' for p in ('portable-ffmpeg-full', 'portable-ffmpeg'))
            or (config.cache_id, config.sha256, config.binary_sha256) != _PAYLOADS['windows']):
        raise StartupError(_REINSTALL)
    path = resources.files('portable_ffmpeg_full').joinpath('ffmpeg.tar.xz')
    if not isinstance(path, Path):
        raise StartupError(_REINSTALL)
    with ExitStack() as pins:
        try:
            pin_directory(pins, path.parent)
            archive = _reader(pins, path)
            if hashlib.file_digest(archive, 'sha256').hexdigest() != _ARCHIVE_SHA:
                raise StartupError(_REINSTALL)
        except (OSError, StartupError) as exc:
            raise StartupError(_REINSTALL) from exc
        try:
            directory.lstat()
        except FileNotFoundError:
            archive.seek(0)
            _publish(cache, directory, archive)


def _verified_tools(pins, root, *, bundled=True):
    cache = root / 'media-tools'
    pin_directory(pins, root)
    for child in ('assets', 'runs', 'media-tools'):
        _folder(pins, root / child, create=True)
    if not bundled:
        import ctypes

        directory = Path(os.environ.get('HIGHLIGHT_FFMPEG_DIR', ''))
        try:
            _local_path(directory)
            if ctypes.windll.kernel32.GetDriveTypeW(directory.anchor) not in (2, 3):
                raise StartupError(_EXTERNAL)
            pin_directory(pins, directory)
            if directory.samefile(Path.cwd()):
                raise StartupError(_EXTERNAL)
            return {name[:-4]: (directory / name, _reader(pins, directory / name)) for name in _BINARIES}
        except (OSError, ValueError, StartupError) as exc:
            raise StartupError(_EXTERNAL) from exc
    directory = cache / f'windows-amd64-{_CACHE_ID}'
    _verify_archive(cache, directory)
    _folder(pins, directory)
    if {p.name for p in directory.iterdir()} != _MEMBERS:
        raise StartupError(_BAD_CACHE)
    for name in _MEMBERS - _BINARIES.keys():
        _reader(pins, directory / name)  # notices must also be regular files, not links
    tools = {}
    for name, digest in _BINARIES.items():
        path = directory / name
        stream = _reader(pins, path)
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise StartupError(_BAD_CACHE)
        tools[name[:-4]] = (path, stream)
    return tools


def _command(args, pos, options, tools):
    # All editor and ffmpy calls are argv lists. Never let raw command lines,
    # caller-specified executable overrides or shell=True bypass the guard.
    argv = isinstance(args, (list, tuple)) and bool(args)
    if argv:
        first = os.fsdecode(args[0])
    elif isinstance(args, (str, bytes, os.PathLike)):
        raw = os.fsdecode(args).lstrip()
        first = raw[1:].partition('"')[0] if raw.startswith('"') else (raw.split(None, 1) or [''])[0]
    else:
        return args
    executable = os.fsdecode((pos[1] if len(pos) > 1 else options.get('executable')) or first)
    for value in (first, executable):
        tool = ntpath.basename(value).lower().removesuffix('.exe')
        if tool in tools:
            break
    else:
        return args
    path, stream = tools[tool]
    allowed = (tool, tool + '.exe', ntpath.normcase(str(path)))
    if (not argv or pos or options.get('shell') or ntpath.normcase(first) not in allowed
            or ntpath.normcase(executable) not in allowed):
        raise OSError(_BAD_CACHE)
    info = path.lstat()
    if (info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not os.path.samestat(info, os.fstat(stream.fileno()))):
        raise OSError(_BAD_CACHE)
    source = options.get('env')
    if source is None:
        source = os.environ
    keys = ('SystemRoot', 'WINDIR', 'SystemDrive', 'TEMP', 'TMP', 'TMPDIR', 'LANG', 'LC_ALL', 'LC_CTYPE',
            'OMP_NUM_THREADS', 'CUDA_VISIBLE_DEVICES', 'PROGRAMFILES', 'PROGRAMW6432', 'PROGRAMFILES(X86)', 'PROGRAMDATA')
    env = {k: source[k] if k in source else source[k.upper()] for k in keys if k in source or k.upper() in source}
    env['PATH'] = str(path.parent)
    options.update(executable=str(path), env=env,
                   creationflags=options.get('creationflags', 0) | getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if (options.get('text') or options.get('universal_newlines')) and not options.get('encoding'):
        options.update(encoding='utf-8', errors=options.get('errors') or 'replace')
    return [str(path), *args[1:]]


@contextmanager
def _process_guard(tools):
    # Patch the class method, not the class binding: Gradio/ffmpy caches Popen
    # and asyncio.windows_utils subclasses it. OpenCV can prepend its own PATH.
    original = subprocess.Popen.__init__

    @wraps(original)
    def checked(self, args, *pos, **options):
        original(self, _command(args, pos, options, tools), *pos, **options)

    previous = os.environ.get('PATH')
    folder = str(tools['ffmpeg'][0].parent)
    os.environ['PATH'] = folder + (os.pathsep + previous if previous else '')  # Gradio's which() check
    subprocess.Popen.__init__ = checked
    try:
        yield
    finally:
        subprocess.Popen.__init__ = original
        if previous is None:
            os.environ.pop('PATH', None)
        else:
            os.environ['PATH'] = previous


@contextmanager
def windows_media(root, *, bundled=True):
    with ExitStack() as pins:
        try:
            tools = _verified_tools(pins, root, bundled=bundled)
        except (ImportError, KeyError, AttributeError, ValueError, tarfile.TarError) as exc:
            raise StartupError(_REINSTALL) from exc
        except OSError as exc:
            raise StartupError('无法准备 FFmpeg 缓存，请检查目录权限、文件是否被占用及剩余空间。') from exc
        with _process_guard(tools):
            if not bundled:
                _probe_tools(tools)
            yield
