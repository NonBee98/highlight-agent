"""Shared standalone loader for isolated Linux workers (runpy.run_path, no app import)."""
import ctypes
import errno
import hashlib
import os
from pathlib import Path
import stat
import sys


_SONAME = 'libseccomp.so.2'
# mephi42-seccomp 2.5.6, CPython 3.12 Linux x86-64 wheel's native member.
SEC_SHA256 = '65bcd1a5d5f7378bee82c3700bc58d461848c87ab766239432d6c25e4d93854f'
_SIZE = 2_038_240


def _system():
    try:
        return ctypes.CDLL(_SONAME)
    except OSError as exc:
        # glibc dlopen usually reports ENOENT only in its message. Do not
        # treat permission, ABI, or dependent-library failures as absence.
        message = str(exc)
        if (exc.errno == errno.ENOENT or isinstance(exc, FileNotFoundError)
                or (message.startswith(_SONAME + ': ') and message.endswith(os.strerror(errno.ENOENT)))):
            return None
        raise


def _private(path):
    import fcntl

    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise RuntimeError('私有 libseccomp 路径不安全')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as src:
        info = os.fstat(src.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != _SIZE:
            raise RuntimeError('私有 libseccomp 文件异常')
        blob = src.read(_SIZE + 1)
    if hashlib.sha256(blob).hexdigest() != SEC_SHA256:
        raise RuntimeError('私有 libseccomp 校验失败')
    # Only dlopen the verified bytes, never the replaceable on-disk path.
    fd = os.memfd_create('seccomp', os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        if os.write(fd, blob) != len(blob):
            raise RuntimeError('私有 libseccomp 快照写入不完整')
        seals = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
        if fcntl.fcntl(fd, fcntl.F_GET_SEALS) & seals != seals:
            raise RuntimeError('私有 libseccomp 快照封印失败')
        return ctypes.CDLL(f'/proc/self/fd/{fd}')
    finally:
        os.close(fd)


def load_seccomp():
    """Return a CDLL or raise. The caller must still install its isolation rules."""
    sec = _system()
    if sec is not None:
        return sec
    return _private(Path(sys.prefix) / 'lib' / _SONAME)
