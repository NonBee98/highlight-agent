"""Only reclaim server-created, identity-bound editor trees. Never scan runs for ages."""
import json
import os
import re
import secrets
import shutil
import stat
import time
from contextlib import contextmanager, suppress
from pathlib import Path

from .agent import project_store as store

PRIVATE = '.editor-work'
_NAME = re.compile(r'(page|draft)-[a-f0-9]{32}')
_SNAPSHOT = re.compile(r'snapshot-([1-9][0-9]{18})\.hproj')


class InUse(Exception):
    pass


class _BoundPath(str):
    """project_store rechecks the pinned folder identity on every open."""


def _lock(stream):
    try:
        if os.name == 'nt':
            import msvcrt
            stream.seek(4096)  # Lock beyond EOF, not the record itself.
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise InUse from None


@contextmanager
def _registry(home):
    with store._directory(str(home)) as parent, store._subdir(parent, PRIVATE, create=True):
        with store._directory(str(home / PRIVATE), 'write') as directory:
            yield directory


def _empty_windows(parent):
    # Unlike walking paths with rmtree on Windows, pin each ancestor and refuse
    # every reparse point. A replaced file is never deleted by name alone.
    for name in os.listdir(parent):
        path = os.path.join(parent, name)
        info = os.lstat(path)
        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError
        if stat.S_ISDIR(info.st_mode):
            with store._subdir(parent, name) as child:
                if store._identity(child) != (info.st_dev, info.st_ino):
                    raise ValueError
                _empty_windows(child)
            os.rmdir(path)
        elif stat.S_ISREG(info.st_mode):
            store._unlink_if_same(parent, name, info)
        else:
            raise ValueError


def _remove(folder):
    parent, name = os.path.split(folder)
    with store._directory(parent) as directory:
        with store._directory(folder) as child:
            if os.name == 'nt':
                _empty_windows(child)
        if os.name == 'nt':
            os.rmdir(folder)
        elif shutil.rmtree.avoids_symlink_attacks:
            shutil.rmtree(name, dir_fd=directory)
        else:
            raise OSError('无法安全清理目录')


class Tree:
    def __init__(self, home, name):
        if not _NAME.fullmatch(name):
            raise ValueError
        self.home = Path(home)
        self.name = name
        self.draft = name.startswith('draft-')
        self.parent = self.home / (PRIVATE if self.draft else 'runs')
        self.path = _BoundPath(str(self.parent / name))
        self.record = name + '.lease'
        self.stream = None

    @classmethod
    def new_runs(cls, home):
        with store._directory(str(home)) as base, store._subdir(base, 'runs', create=True):
            pass
        tree = cls(home, 'page-' + secrets.token_hex(16))
        tree.acquire(create=True)
        return tree

    def acquire(self, create=False):
        with _registry(self.home) as registry:
            if self.stream is not None:
                raise InUse
            if create:
                return self._create(registry)
            return self._claim(registry, self.path)

    def _claim(self, registry, path, installed=None):
        try:
            info = store._stat(registry, self.record)
        except FileNotFoundError:
            if installed is not None:
                raise
            return False
        if installed is not None and not os.path.samestat(installed, info):
            raise ValueError
        if info.st_nlink != 1 or not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 512:
            raise ValueError
        stream = os.fdopen(store._open_read(registry, self.record), 'rb')
        try:
            if not os.path.samestat(info, os.fstat(stream.fileno())):
                raise ValueError
            _lock(stream)
            stream.seek(0)
            data = json.loads(stream.read(513))
            with store._directory(path) as directory:
                identity = store._identity(directory)
            if (type(data) is not list or len(data) != 5 or data[:4] != ['editor-v1', self.name, *identity]
                    or type(data[4]) is not int or data[4] <= 0):
                raise ValueError
            path.folder_identity = identity
            self.path = path
            self.created = data[4]
            self.stream = stream
            return True
        except BaseException:
            stream.close()
            raise

    def _create(self, registry):
        if self.record in os.listdir(registry):
            raise InUse
        with store._directory(str(self.parent)) as parent:
            # A retired path may still be held by another caller. Only an exclusive
            # mkdir gives this acquisition a new binding, never an existing lease.
            path = _BoundPath(str(self.parent / self.name))
            if os.name == 'nt':
                os.mkdir(path, 0o700)
            else:
                os.mkdir(self.name, mode=0o700, dir_fd=parent)
            created = os.lstat(path) if os.name == 'nt' else os.lstat(self.name, dir_fd=parent)
            if (not stat.S_ISDIR(created.st_mode)
                    or getattr(created, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ValueError
            path.folder_identity = (created.st_dev, created.st_ino)
            installed = None
            try:
                with store._subdir(parent, self.name) as folder:
                    if store._identity(folder) != path.folder_identity:
                        raise ValueError
                    data = json.dumps(['editor-v1', self.name, *path.folder_identity, time.time_ns()]).encode()
                    with store._staged(registry, lambda out: out.write(data)) as install:
                        installed = install(registry, self.record)
                    return self._claim(registry, path, installed)
            except BaseException:
                # Still under the registry lock. Only undo this mkdir if empty;
                # never recursively clean a failed creation or unlink a replacement.
                with suppress(OSError, ValueError):
                    current = os.lstat(path) if os.name == 'nt' else os.lstat(self.name, dir_fd=parent)
                    if os.path.samestat(created, current):
                        if os.name == 'nt':
                            os.rmdir(path)
                        else:
                            os.rmdir(self.name, dir_fd=parent)
                # A moved directory must not strand our unclaimed record either.
                if installed is not None:
                    with suppress(OSError, ValueError):
                        store._unlink_if_same(registry, self.record, installed)
                raise

    def release(self, *, remove=False):
        if self.stream is None:
            return
        try:
            if remove:
                # The lease is outside the tree, so a sharing violation on one
                # file never loses the proof required for a later retry.
                _remove(self.path)
                with _registry(self.home) as registry:
                    identity = os.fstat(self.stream.fileno())
                    self.stream.close()
                    store._unlink_if_same(registry, self.record, identity)
        finally:
            self.stream.close()
            self.stream = None

    def snapshots(self):
        with store._directory(self.path) as directory:
            entries = os.listdir(directory)
            legacy = sorted((int(m[1]), name) for name in entries if (m := _SNAPSHOT.fullmatch(name)))
            # A crash between publish and legacy cleanup must not revive an older draft.
            if store._DRAFT in entries:
                info = store._stat(directory, store._DRAFT)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError
                legacy.append((info.st_mtime_ns, store._DRAFT))
            return legacy

    def latest(self):
        snapshots = self.snapshots()
        stamp, name = snapshots[-1] if snapshots else (0, None)
        return name, stamp / 10**9

    def trim(self, keep, retired=()):
        with store._directory(self.path, 'write') as directory:
            old = [name for _, name in self.snapshots() if name != keep]
            retired = set(retired)
            for name in old:
                info = store._stat(directory, name)
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    if keep:
                        with suppress(OSError, ValueError):
                            retired.update(self._digests(directory, name))
                    store._unlink_if_same(directory, name, info)
            if retired:
                # Removing/replacing one tab must not keep its large source alive
                # just because the remaining tabs are still being edited.
                for digest in retired - self._digests(directory, keep):
                    with store._subdir(directory, 'project_media') as media:
                        with store._subdir(media, digest) as bucket:
                            path = _BoundPath(os.path.join(self.path, 'project_media', digest))
                            path.folder_identity = store._identity(bucket)
                        _remove(path)

    @staticmethod
    def _digests(directory, name):
        _, manifest = store._read_project(directory, name)
        return {entry['sha256'] for entry in manifest.values()}


def sweep(home):
    """Crash recovery is driven only by our private registry and OS leases."""
    home = Path(home)
    if not (home / PRIVATE).is_dir():
        return
    with _registry(home) as registry:
        records = os.listdir(registry)
    for entry in records:
        if not entry.endswith('.lease') or not _NAME.fullmatch(entry[:-6]):
            continue
        tree = Tree(home, entry[:-6])
        with suppress(InUse, OSError, ValueError, RecursionError):
            if tree.acquire():
                try:
                    tree.release(remove=not tree.draft or not tree.latest()[0])
                finally:
                    tree.release()


def check_user_folder(home, location):
    """An explicit save/export must never land in a reclaimable directory."""
    home, location = Path(home).resolve(), Path(location).resolve()
    if location.is_relative_to(home / PRIVATE):
        raise ValueError('请选择临时目录以外的位置。')
    if location.is_relative_to(home / 'runs'):
        parts = location.relative_to(home / 'runs').parts
        if parts and _NAME.fullmatch(parts[0].lower()):
            raise ValueError('请选择临时目录以外的位置。')
