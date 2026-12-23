"""Win32 filesystem primitives for project_store (no third-party packages).

Python on Windows lacks openat/dir_fd. Keep non-delete-sharing handles to
*every* directory component until the child operation completes. Open entries
without traversing a final reparse point, including junctions and cloud tags.
"""
import ctypes as ct
import msvcrt
import os
import re
import secrets
import stat
from contextlib import ExitStack, contextmanager, suppress
from ctypes import wintypes as wt

_kernel = ct.WinDLL('kernel32', use_last_error=True)
_advapi = ct.WinDLL('advapi32', use_last_error=True)


def _api(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result
    return fn


_PTR, _STR, _DWORD, _BOOL = wt.HANDLE, wt.LPCWSTR, wt.DWORD, wt.BOOL
_open = _api(_kernel, 'CreateFileW', _PTR, _STR, _DWORD, _DWORD, _PTR, _DWORD, _DWORD, _PTR)
_close = _api(_kernel, 'CloseHandle', _BOOL, _PTR)
_drive_type = _api(_kernel, 'GetDriveTypeW', wt.UINT, _STR)
_device = _api(_kernel, 'QueryDosDeviceW', _DWORD, _STR, wt.LPWSTR, _DWORD)
_mkdir = _api(_kernel, 'CreateDirectoryW', _BOOL, _STR, _PTR)
_set_info = _api(_kernel, 'SetFileInformationByHandle', _BOOL, _PTR, ct.c_int, _PTR, _DWORD)
_mutex = _api(_kernel, 'CreateMutexW', _PTR, _PTR, _BOOL, _STR)
_wait = _api(_kernel, 'WaitForSingleObject', _DWORD, _PTR, _DWORD)
_release = _api(_kernel, 'ReleaseMutex', _BOOL, _PTR)
_security = _api(_advapi, 'ConvertStringSecurityDescriptorToSecurityDescriptorW', _BOOL,
                 _STR, _DWORD, ct.POINTER(_PTR), _PTR)
_free = _api(_kernel, 'LocalFree', _PTR, _PTR)


class _SecurityAttributes(ct.Structure):
    _fields_ = [('size', _DWORD), ('descriptor', _PTR), ('inherit', _BOOL)]


@contextmanager
def _private():
    # Equivalent to private creation modes: owner, SYSTEM and administrators,
    # not every account that happens to inherit access from the export folder.
    descriptor = _PTR()
    if not _security('D:P(A;;FA;;;OW)(A;;FA;;;SY)(A;;FA;;;BA)', 1, ct.byref(descriptor), None):
        raise ct.WinError(ct.get_last_error())
    try:
        yield ct.byref(_SecurityAttributes(ct.sizeof(_SecurityAttributes), descriptor, False))
    finally:
        _free(descriptor)


_RESERVED = re.compile(r'CON|PRN|AUX|NUL|CLOCK\$|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]', re.I)


def _component(name):
    if (not name or name.endswith((' ', '.')) or re.search(r'[\x00-\x1f:/*?"<>|\\]', name)
            or _RESERVED.fullmatch(name.partition('.')[0].rstrip())):
        raise ValueError('本地路径无效。')
    return name


def _parts(path):
    if not isinstance(path, str) or not re.match(r'^[a-zA-Z]:[\\/]', path):
        raise ValueError('请使用本机磁盘上的文件夹。')
    root = path[:2] + '\\'
    target = ct.create_unicode_buffer(32768)
    # Reject mapped network drives and SUBST aliases, not just UNC syntax.
    if (not _device(root[:2], target, len(target)) or not target.value.startswith('\\Device\\')
            or _drive_type(root) not in (2, 3)):
        raise ValueError('请使用本机磁盘上的文件夹。')
    parts = path[3:].replace('/', '\\').rstrip('\\')
    return root, [_component(p) for p in parts.split('\\')] if parts else []


def _fd(path, access, *, security=None, share=1):
    # OPEN_REPARSE_POINT | BACKUP_SEMANTICS. Never share delete access.
    creating = security is not None
    handle = _open(path, access, 0 if creating else share, security, 1 if creating else 3,
                   0x00200000 | 0x02000000, None)
    if handle == _PTR(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        flags = os.O_BINARY | os.O_NOINHERIT | (os.O_WRONLY if creating else os.O_RDONLY)
        return msvcrt.open_osfhandle(handle, flags)  # fd now owns the handle
    except BaseException:
        _close(handle)
        raise


def _checked(fd, directory=False):
    info = os.fstat(fd)
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or not expected(info.st_mode):
        raise ValueError('本地文件或文件夹无效。')
    return info


@contextmanager
def _pin(path):
    # Metadata-only opens are exempt from Windows sharing checks. Include
    # FILE_TRAVERSE so an ancestor cannot be renamed while its handle is live.
    # Creating hardlinks needs FILE_SHARE_WRITE on the target directory.
    fd = _fd(path, 0x80 | 0x20, share=3)
    try:
        yield _checked(fd, directory=True)
    finally:
        os.close(fd)


@contextmanager
def _locked(info):
    # All readers and writers serialize across app processes, without putting
    # lockfiles into user folders. Windows releases an abandoned mutex on exit.
    handle = _mutex(None, False, f'Local\\HighlightStore-{info.st_dev:x}-{info.st_ino:x}')
    if not handle:
        raise ct.WinError(ct.get_last_error())
    try:
        if _wait(handle, 0xffffffff) not in (0, 0x80):  # acquired or abandoned
            raise ct.WinError(ct.get_last_error())
        try:
            yield
        finally:
            _release(handle)
    finally:
        _close(handle)


@contextmanager
def _directory(path, lock=None):
    root, parts = _parts(path)
    with ExitStack() as pins:
        for part in ['', *parts]:
            if part:
                root = os.path.join(root, part)
            info = pins.enter_context(_pin(root))
        expected = getattr(path, "folder_identity", None)
        if expected is not None and expected != (info.st_dev, info.st_ino):
            raise ValueError('所选位置已失效，请重新选择。')
        if lock is not None:
            pins.enter_context(_locked(info))
        yield root


def _identity(directory):
    with _pin(directory) as info:
        return info.st_dev, info.st_ino


@contextmanager
def _subdir(parent, name, create=False):
    child = os.path.join(parent, _component(name))
    if create:
        with suppress(FileExistsError), _private() as security:
            if not _mkdir(child, security):
                raise ct.WinError(ct.get_last_error())
    with _pin(child):
        yield child


def _stat(parent, name):
    fd = _fd(os.path.join(parent, _component(name)), 0x80)
    try:
        return _checked(fd)
    finally:
        os.close(fd)


def _open_read(parent, name):
    fd = _fd(os.path.join(parent, _component(name)), 0x80000000)  # GENERIC_READ
    try:
        _checked(fd)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _link(parent, source, directory, name):
    # Only aliases of an already verified asset need a hard link.
    src = os.path.join(parent, _component(source))
    target = os.path.join(directory, _component(name))
    info = _stat(parent, source)
    os.link(src, target)
    if not os.path.samestat(info, _stat(directory, name)):
        raise ValueError('文件已变化，请重试。')
    return info


def _set(fd, kind, data):
    if not _set_info(msvcrt.get_osfhandle(fd), kind, ct.byref(data), ct.sizeof(data)):
        raise ct.WinError(ct.get_last_error())


def _unlink_if_same(directory, name, identity):
    # Check and remove through the same handle, never a reopened path.
    fd = _fd(os.path.join(directory, _component(name)), 0x10000 | 0x80, share=0)
    try:
        if os.path.samestat(identity, _checked(fd)):
            _set(fd, 4, _BOOL(True))  # FileDispositionInfo
    finally:
        os.close(fd)


def _rename(fd, directory, name, *, replace):
    # Only a private draft may replace the previous file.
    target = os.path.join(directory, _component(name))
    size = len(target.encode('utf-16-le'))

    class RenameInfo(ct.Structure):
        _fields_ = [('ReplaceIfExists', _BOOL), ('RootDirectory', _PTR),
                    ('FileNameLength', _DWORD), ('FileName', wt.WCHAR * (size // 2 + 1))]

    _set(fd, 3, RenameInfo(replace, None, size, target))


@contextmanager
def _staged(directory, write):
    # Unlike POSIX linkat, a handle-based rename works even without hard links.
    # Keep the original private, non-shared handle through commit or rollback.
    tmp = os.path.join(directory, '.highlight-' + secrets.token_hex(16) + '.tmp')
    with _private() as security:
        fd = _fd(tmp, 0x40000000 | 0x10000 | 0x80, security=security)
    moved = False
    try:
        with os.fdopen(fd, 'wb', closefd=False) as out:
            write(out)
            out.flush()
            os.fsync(fd)
        identity = _checked(fd)
        if identity.st_nlink != 1:
            raise ValueError('文件已变化，请重试。')

        def install(parent, name, *, replace=False):
            nonlocal moved
            _rename(fd, parent, name, replace=replace)
            moved = True
            # Removable filesystems can derive the file ID from the directory entry.
            with suppress(OSError):
                return os.fstat(fd)
            return identity

        yield install
    finally:
        try:
            if not moved:
                _set(fd, 4, _BOOL(True))
        finally:
            os.close(fd)
