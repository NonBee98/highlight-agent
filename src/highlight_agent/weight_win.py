"""Windows-only handles for weight_manager. Never follow a reparse point.

Windows has no Python dir_fd/O_NOFOLLOW. Pin each component before opening
its child; rename the verified file by handle, not by a reopenable path.
"""
from contextlib import contextmanager, ExitStack
import ctypes as ct
from ctypes import wintypes as wt
import hashlib
import http.client
import msvcrt
import os
from pathlib import Path
import secrets
import shutil
import stat

from . import weight_manager as wm
from .agent.project_store_windows import _close, _mkdir, _open, _parts, _private, _rename, _set
from .paths import data_root
from .weight_manager import WeightError


_LIST_DIRECTORY = 1
_READ, _WRITE, _DELETE = 0x80000000, 0x40000000, 0x10000
_SHARE_READ, _SHARE_WRITE = 1, 2
_CREATE_NEW, _OPEN_EXISTING = 1, 3
_NO_FOLLOW = 0x00200000  # FILE_FLAG_OPEN_REPARSE_POINT
_BACKUP = 0x02000000     # FILE_FLAG_BACKUP_SEMANTICS, required for directories
_DELETE_ON_CLOSE = 0x04000000


@contextmanager
def _pin(path, access, share, *, directory=False, create=False, security=None):
    handle = _open(str(path), access, share, security, _CREATE_NEW if create else _OPEN_EXISTING,
                   _NO_FOLLOW | (_BACKUP if directory else 0), None)
    if handle == wt.HANDLE(-1).value:
        error = ct.get_last_error()
        if error == 32:  # ERROR_SHARING_VIOLATION
            raise WeightError('正在下载、校验或文件正被占用，请稍后再试')
        raise ct.WinError(error)
    try:
        mode = os.O_RDWR if access & _WRITE else os.O_RDONLY
        fd = msvcrt.open_osfhandle(handle, mode | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        _close(handle)
        raise
    try:
        info = os.fstat(fd)
        kind = stat.S_ISDIR if directory else stat.S_ISREG
        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or not kind(info.st_mode):
            raise WeightError('路径不安全：拒绝符号链接、重解析点或异常文件类型')
        yield fd
    finally:
        os.close(fd)


def _mobile_lock(pins, path, write):
    # CREATE_NEW never follows or replaces a previous entry. Only our private,
    # non-shared handle owns deletion, even if the process is terminated.
    lock = path / '.mobile-install.lock'
    if write:
        with _private() as security:
            handle = _open(str(lock), _READ | _DELETE, 0, security, _CREATE_NEW,
                           _NO_FOLLOW | _DELETE_ON_CLOSE, None)
            if handle != wt.HANDLE(-1).value:
                pins.callback(_close, handle)
                return
            error = ct.get_last_error()
            if error not in (5, 32, 80, 183):
                raise ct.WinError(error)
    else:
        try:
            with _pin(lock, _READ, _SHARE_READ):
                pass
        except FileNotFoundError:
            return
        except PermissionError:
            pass
    raise WeightError('MobileNet 正在安装或安装锁被占用，请检查权限或稍后重试')


@contextmanager
def directory(path, write, *, create=False):
    # Use the same drive, component, alias and device checks as project storage.
    try:
        _parts(str(path))
    except ValueError:
        raise WeightError('请使用本机磁盘上的普通目录') from None
    mobile = path.name.lower() == 'assets' and path == _target().parent
    with ExitStack() as pins:
        def pin(folder, share):
            return pins.enter_context(_pin(folder, _LIST_DIRECTORY, share, directory=True))

        # FILE_READ_ATTRIBUTES alone would NOT prevent renaming a parent.
        # Each parent is pinned before even attempting to create its child.
        for folder in [*reversed(path.parents), path]:
            # Deny sharing reads during install, but allow Windows FILE_ADD_FILE
            # for the no-replace rename. Readers never create missing directories.
            share = _SHARE_READ | _SHARE_WRITE
            # media_path holds GENERIC_READ on assets for the entire GUI/CLI
            # lifetime. Keep denying delete/rename but lock this writer separately.
            if folder == path and not mobile:
                share = _SHARE_WRITE if write else _SHARE_READ
            try:
                fd = pin(folder, share)
            except FileNotFoundError:
                if not create or folder == folder.parent:
                    raise
                with _private() as security:
                    if not _mkdir(str(folder), security) and ct.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
                        raise ct.WinError(ct.get_last_error())
                fd = pin(folder, share)  # Also check a competing creator's entry.
        if mobile:
            _mobile_lock(pins, path, write)
        yield fd


@contextmanager
def reader(path):
    with _pin(path, _READ, _SHARE_READ) as fd, os.fdopen(fd, 'rb', closefd=False) as src:
        yield src


@contextmanager
def staging(tmp, target):
    tmp.mkdir(mode=0o700)
    with _pin(tmp, _LIST_DIRECTORY | _DELETE, 0, directory=True) as folder:
        try:
            with _pin(tmp / 'ready.part', _READ | _WRITE | _DELETE, 0, create=True) as fd:
                try:
                    with os.fdopen(fd, 'w+b', closefd=False) as dst:
                        yield dst
                    _rename(fd, str(target.parent), target.name, replace=False)
                except BaseException:
                    _set(fd, 4, wt.BOOL(True))  # FileDispositionInfo, only this handle
                    raise
        finally:
            _set(folder, 4, wt.BOOL(True))  # Only this empty directory; never recurse.


def _inspect(path, files, pins, *, quick):
    have, missing = {}, []
    for f in files:
        try:
            src = pins.enter_context(reader(path / f.name))
        except FileNotFoundError:
            missing.append(f)
            continue
        info = os.fstat(src.fileno())
        if info.st_nlink != 1:
            raise WeightError('路径不安全：拒绝多重链接的模型文件')
        if info.st_size != f.size or (quick and f.size <= wm._BLOCK and
                                     wm._read_digest(src, f.size).hex() != f.sha):
            raise WeightError(f'已有文件校验不符，未覆盖：{f.name}')
        have[f] = src
    return have, missing


def missing_files(path, files):
    with directory(path, False), ExitStack() as pins:
        return _inspect(path, files, pins, quick=True)[1]


def run(path, files, progress, cancel, embedded):
    # Keep every verified input and every new file pinned through the entire
    # transaction. Roll back by handle even after partial publication.
    with directory(path, True, create=True), ExitStack() as pins, ExitStack() as rollback:
        wm._emit(progress, 0., '检查本地文件和磁盘空间', files[0].name, 0, files[0].size)
        have, missing = _inspect(path, files, pins, quick=False)
        staged = {}
        for f, tick in wm._steps(path, have, missing, progress, cancel, embedded):
            if f in have:
                if wm._read_digest(have[f], f.size, cancel, tick).hex() != f.sha:
                    raise WeightError(f'已有文件校验不符，未覆盖：{f.name}')
            else:
                tmp = path / ('.weights-' + secrets.token_hex(16) + '.part')
                with _private() as security:
                    fd = pins.enter_context(_pin(tmp, _READ | _WRITE | _DELETE, 0, create=True, security=security))
                rollback.callback(_set, fd, 4, wt.BOOL(True))  # FileDispositionInfo
                with os.fdopen(fd, 'w+b', closefd=False) as dst:
                    wm._write(f, dst, tick, cancel, embedded)
                staged[f] = fd
        wm._emit(progress, .99, '校验通过，准备安装', f.name, f.size, f.size)
        wm._check(cancel)
        for f, fd in staged.items():
            if os.fstat(fd).st_nlink != 1:
                raise WeightError('临时文件已变化，已停止')
            _rename(fd, str(path), f.name, replace=False)
            wm._check(cancel)
        rollback.pop_all()
    return missing


# Only the graph template is bundled; the ONNX file belongs to the user data root.
_GRAPH = Path(__file__).absolute().parent / 'assets' / 'mobile_graph.bin'
_GRAPH_SIZE = 21_624
_MODEL_SIZE = 3_706_203
_READY = 'MobileNet 已就位，校验通过'


def _target():
    return data_root() / 'assets' / 'shot_features.onnx'


def _matches(src, size, sha):
    if os.fstat(src.fileno()).st_size != size:
        return False
    data = src.read(size + 1)
    return len(data) == size and hashlib.sha256(data).hexdigest() == sha


def _ready(target):
    from .mobile_restore import _MODEL_SHA
    try:
        with reader(target) as src:
            if os.fstat(src.fileno()).st_nlink != 1:
                raise WeightError('路径不安全：拒绝多重链接的模型文件')
            if not _matches(src, _MODEL_SIZE, _MODEL_SHA):
                raise WeightError('MobileNet 校验失败，请移走异常文件再下载，未覆盖')
    except FileNotFoundError:
        return False
    return True


@contextmanager
def _graph():
    from . import mobile_restore
    if mobile_restore._GRAPH != _GRAPH:
        raise WeightError('MobileNet 网络结构路径异常，请检查应用目录')
    with directory(_GRAPH.parent, False), reader(_GRAPH) as src:
        if not _matches(src, _GRAPH_SIZE, mobile_restore._GRAPH_SHA):
            raise WeightError('MobileNet 网络结构校验失败，请恢复应用原文件')
        yield mobile_restore.restore


def mobile_state():
    target = _target()
    with directory(target.parent, False):
        if _ready(target):
            return 'ready'
        with _graph():
            return 'local' if wm._mobile_input(target.parent) is not None else 'missing'


def status():
    try:
        return wm._mobile_status(mobile_state())
    except WeightError as exc:
        return str(exc)
    except FileNotFoundError:
        return 'MobileNet 模型目录或网络结构缺失，请检查安装'
    except (ImportError, OSError, ValueError, NotImplementedError):
        return 'MobileNet 无法检查，请检查应用组件和目录权限'


def install(progress, cancel):
    try:
        from .mobile_restore import _MODEL_SHA
        wm._check(cancel)
        target = _target()
        with directory(target.parent, True):
            wm._emit(progress, 0., '检查本地文件', target.name, 0, _MODEL_SIZE)
            wm._check(cancel)
            if _ready(target):
                wm._emit(progress, 1., '本地校验通过', target.name, _MODEL_SIZE, _MODEL_SIZE)
                return _READY
            with _graph():
                if shutil.disk_usage(target.parent).free < _MODEL_SIZE + (32 << 20):
                    raise WeightError('磁盘空间不足，请预留至少 38 MB')
            tmp = target.parent / ('.mobile-' + secrets.token_hex(16))
            with staging(tmp, target) as dst:
                raw, action = wm._mobile_source(target.parent, progress, cancel)
                with _graph() as restore:
                    data = restore(raw)
                if len(data) != _MODEL_SIZE or hashlib.sha256(data).hexdigest() != _MODEL_SHA:
                    raise WeightError('模型完整性校验失败，未安装')
                wm._emit(progress, .98, '校验安装文件', target.name, len(data), _MODEL_SIZE)
                wm._check(cancel)
                if os.fstat(dst.fileno()).st_nlink != 1:
                    raise WeightError('临时文件已变化，已停止')
                dst.write(data)
                dst.flush()
                os.fsync(dst.fileno())
                dst.seek(0)
                if not _matches(dst, _MODEL_SIZE, _MODEL_SHA):
                    raise WeightError('安装文件写入校验失败，未安装')
                wm._check(cancel)
            if not _ready(target):
                raise WeightError('未找到已安装的 MobileNet，请重新检查')
        wm._emit(progress, 1., action + '并校验完成', target.name, _MODEL_SIZE, _MODEL_SIZE)
        return f'MobileNet {action}完成，校验通过'
    except WeightError as exc:
        return str(exc)
    except FileExistsError:
        return '目标文件已出现，未覆盖，请重新检查'
    except FileNotFoundError:
        return 'MobileNet 模型目录或网络结构缺失，请检查安装'
    except (ImportError, ValueError):
        return 'MobileNet 运行库或转换校验失败，请检查应用组件后重试'
    except (http.client.HTTPException, OSError, NotImplementedError):
        return 'MobileNet 下载或写入失败，请检查网络、目录权限和磁盘空间后重试'