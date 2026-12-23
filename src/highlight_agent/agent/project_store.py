"""Local highlight projects. Only the server supplies root and input files.

.hproj is JSON, not an archive. Media lives in project_media/<sha256>/<safe name>.
The checksum detects damage; it is not authentication. The caller still validates
editor state and must never interpret document fields as filesystem paths.
"""

import errno
import hashlib
import json
import os
import re
import secrets
import stat
import sys
import unicodedata
from contextlib import ExitStack, contextmanager, suppress


_MEDIA = "project_media"
_PROJECT = ".hproj"
_DRAFT = "draft.hproj"
_MAX_PROJECT = 128 * 1024 * 1024
_BLOCK = 1024 * 1024
_VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".3gp", ".webm", ".mkv", ".avi", ".ts",
                ".mts", ".m2ts", ".mpg", ".mpeg", ".flv", ".wmv"}
_DEVICE = re.compile(r"CON|PRN|AUX|NUL|CLOCK\$|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9]", re.I)
_BAD_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]')
_PATH = re.compile(r"^(?:[/\\]|[a-z]:[/\\]|file:)|(?:^|[/\\])\.\.(?:[/\\]|$)", re.I)
_HEX = re.compile(r"[0-9a-f]{64}")
_BAD_PROJECT = "项目文件无效或已损坏。"
_BAD_VIDEO = "视频文件缺失、损坏或格式不支持。"
_BAD_FILE = "文件名无效，请勿输入路径或特殊名称。"


class _Invalid(ValueError):
    pass


@contextmanager
def _errors(message):
    try:
        yield
    except _Invalid:
        raise
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
            raise _Invalid("磁盘空间不足。") from None
        raise _Invalid(message) from None
    except (ValueError, TypeError, RecursionError, OverflowError, MemoryError):
        raise _Invalid(message) from None


def _safe(name):
    if not isinstance(name, str) or not name or len(name.encode()) > 255:
        return False
    normal = unicodedata.normalize("NFKC", name)
    return (normal == normal.strip() and not normal.startswith(".")
            and not normal.endswith(".") and ".." not in normal
            and not _BAD_NAME.search(normal)
            and not _DEVICE.fullmatch(normal.split(".", 1)[0].rstrip()))


def _filename(name, suffix):
    if not _safe(name):
        raise _Invalid(_BAD_FILE)
    stem = name[:-len(suffix)] if name.lower().endswith(suffix) else name
    if not _safe(stem) or not _safe(stem + suffix):
        raise _Invalid(_BAD_FILE)
    return stem + suffix


if os.name == "nt":
    from .project_store_windows import (_directory, _identity, _link, _open_read,
                                        _staged, _stat, _subdir, _unlink_if_same)
else:
    import fcntl

    _DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    @contextmanager
    def _directory(path, lock=None):
        # Pin every component, including ancestors of trusted local source paths.
        if not isinstance(path, str) or not path.startswith("/") or ".." in path.split("/"):
            raise _Invalid("本地目录无效。")
        expected = getattr(path, "folder_identity", None)
        # macOS supplies /var/folders/... as TMPDIR. Map only the system aliases;
        # keep O_NOFOLLOW on every component, including the actual private tree.
        if sys.platform == "darwin" and path.startswith(("/var/", "/tmp/")):
            alias = "/" + path.split("/", 2)[1]
            if os.path.islink(alias) and os.readlink(alias) in ("private" + alias, "/private" + alias):
                path = "/private" + path
        fd = os.open("/", _DIR_FLAGS)
        try:
            for part in path.split("/"):
                if part and part != ".":
                    child = os.open(part, _DIR_FLAGS, dir_fd=fd)
                    os.close(fd)
                    fd = child
            if expected is not None:
                info = os.fstat(fd)
                if expected != (info.st_dev, info.st_ino):
                    raise _Invalid("所选位置已失效，请重新选择。")
            if lock is not None:
                fcntl.flock(fd, fcntl.LOCK_EX if lock == "write" else fcntl.LOCK_SH)
            yield fd
        finally:
            os.close(fd)


    @contextmanager
    def _subdir(parent, name, create=False):
        if create:
            with suppress(FileExistsError):
                os.mkdir(name, mode=0o700, dir_fd=parent)
        fd = os.open(name, _DIR_FLAGS, dir_fd=parent)
        try:
            yield fd
        finally:
            os.close(fd)


    def _identity(directory):
        st = os.fstat(directory)
        return st.st_dev, st.st_ino


    def _stat(parent, name):
        return os.stat(name, dir_fd=parent, follow_symlinks=False)


    def _open_read(parent, name):
        return os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)


    def _link(parent, source, directory, name):
        identity = _stat(parent, source)
        os.link(source, name, src_dir_fd=parent, dst_dir_fd=directory, follow_symlinks=False)
        return identity


    def _unlink_if_same(directory, name, identity):
        with suppress(FileNotFoundError):
            if os.path.samestat(identity, _stat(directory, name)):
                os.unlink(name, dir_fd=directory)


    @contextmanager
    def _staged(directory, write):
        # Same-filesystem link is atomic and, unlike replace/rename, never clobbers.
        tmp = ".highlight-" + secrets.token_hex(16) + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=directory)
        identity = None
        try:
            with os.fdopen(fd, "wb") as out:
                identity = os.fstat(fd)
                write(out)
                out.flush()
                os.fsync(fd)

            def install(parent, name, *, replace=False):
                if not replace:
                    return _link(directory, tmp, parent, name)
                current = _stat(directory, tmp)
                if not os.path.samestat(identity, current) or current.st_nlink != 1:
                    raise _Invalid(_BAD_PROJECT)
                os.replace(tmp, name, src_dir_fd=directory, dst_dir_fd=parent)
                return identity

            yield install
        finally:
            if identity is not None:
                _unlink_if_same(directory, tmp, identity)
            # Some WSL mounts cannot fsync a directory. Never undo a published file.
            with suppress(OSError):
                os.fsync(directory)


@contextmanager
def _reader(parent, name, links=None):
    before = _stat(parent, name)
    if not stat.S_ISREG(before.st_mode) or (links is not None and before.st_nlink != links):
        raise _Invalid("本地文件无效。")
    fd = _open_read(parent, name)
    with os.fdopen(fd, "rb") as stream:
        if not os.path.samestat(before, os.fstat(fd)):
            raise _Invalid("文件已变化，请重试。")
        yield stream, before.st_size
        after = os.fstat(fd)
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise _Invalid("文件已变化，请重试。")


def _publish(directory, name, write, rollback=None):
    stem, extension = os.path.splitext(name)
    with _staged(directory, write) as install:
        used = {entry.casefold() for entry in os.listdir(directory)}
        version = 1
        while True:
            tail = extension if version == 1 else f" ({version}){extension}"
            while len((stem + tail).encode()) > 255:
                stem = stem[:-1].rstrip(". ")
            candidate = stem + tail
            if candidate.casefold() not in used:
                try:
                    install(directory, candidate)
                    if rollback is not None:
                        rollback.pop_all()  # Media is now referenced, even if unlink fails.
                    return candidate
                except FileExistsError:
                    pass
            if version == 1:
                # Ctrl+S may pass back the last filename. Keep a flat version
                # sequence instead of appending another " (2)" on every save.
                match = re.fullmatch(r"(.+) \(([1-9][0-9]*)\)", stem)
                if match and (match[1] + extension).casefold() in used:
                    stem, version = match[1], int(match[2])
            version += 1


def _suffix(name):
    return os.path.splitext(name)[1].lower()


def _video_header(ext, data):
    # Reject playlists, concat scripts and arbitrary files renamed to *.mp4.
    # This is a container check, not a decoder or a media probe.
    if ext in (".mp4", ".mov", ".m4v", ".3gp"):
        return (len(data) >= 12 and data[0] == 0
                and data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free"))
    if ext in (".webm", ".mkv"):
        return data.startswith(b"\x1aE\xdf\xa3")
    if ext == ".avi":
        return data.startswith(b"RIFF") and data[8:12] == b"AVI "
    if ext in (".ts", ".mts", ".m2ts"):
        return data[:564:188] == b"GGG" or data[4:580:192] == b"GGG"
    if ext in (".mpg", ".mpeg"):
        return data.startswith(b"\x00\x00\x01\xba")
    if ext == ".flv":
        return data.startswith(b"FLV\x01")
    if ext == ".wmv":
        return data.startswith(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c")
    return False


def _digest(stream, size, ext, out=None):
    stream.seek(0)
    digest = hashlib.sha256()
    block = stream.read(_BLOCK)
    if not _video_header(ext, block):
        raise _Invalid(_BAD_VIDEO)
    while block:
        size -= len(block)
        if size < 0:
            raise _Invalid(_BAD_VIDEO)
        digest.update(block)
        if out is not None:
            out.write(block)
        block = stream.read(_BLOCK)
    if size:
        raise _Invalid(_BAD_VIDEO)
    return digest.hexdigest()


@contextmanager
def _source(path):
    if not isinstance(path, str) or not os.path.isabs(path) or _suffix(path) not in _VIDEO_TYPES:
        raise _Invalid(_BAD_VIDEO)
    folder, name = os.path.split(path)
    with _directory(folder) as parent, _reader(parent, name) as (stream, size):
        yield stream, size, name


def _verify(bucket, name, size, digest, hashed=None):
    # Identical bytes with different video suffixes may have in-bucket aliases.
    # Never follow links or accept a hard link into an unrelated directory.
    aliases = os.listdir(bucket)
    # HFS+ can decompose a filename on write. Accept only one canonical match,
    # then verify the actual inode, links and digest exactly as before.
    if sys.platform in ("darwin", "win32") and name not in aliases:
        nfc = unicodedata.normalize("NFC", name)
        matches = [n for n in aliases if unicodedata.normalize("NFC", n) == nfc]
        if len(matches) == 1:
            name = matches[0]
    if name not in aliases or any(not _safe(n) or _suffix(n) not in _VIDEO_TYPES for n in aliases):
        raise _Invalid(_BAD_VIDEO)
    with _reader(bucket, name, links=len(aliases)) as (stream, actual):
        identity = os.fstat(stream.fileno())
        for other in aliases:
            entry = _stat(bucket, other)
            if not os.path.samestat(identity, entry):
                raise _Invalid(_BAD_VIDEO)
        # Re-saving an opened project already hashed this exact managed file.
        same = hashed is not None and os.path.samestat(identity, hashed)
        if actual != size or (not same and _digest(stream, actual, _suffix(name)) != digest):
            raise _Invalid(_BAD_VIDEO)
    return name


def _remove_new_file(directory, digest, name, identity):
    # Called only before commit and under the exclusive root lock. Don't remove
    # anything preexisting or subsequently replaced by another filesystem user.
    with suppress(OSError), _subdir(directory, _MEDIA) as store, _subdir(store, digest) as bucket:
        _unlink_if_same(bucket, name, identity)


def _persist(directory, store, path, verified, rollback):
    with _source(path) as (stream, size, original):
        ext = _suffix(original)
        digest = _digest(stream, size, ext)
        name = original if _safe(original) else "video" + os.path.splitext(original)[1]
        with _subdir(store, digest, create=True) as bucket:
            entries = os.listdir(bucket)
            if entries:
                existing = next((n for n in entries if _suffix(n) == ext), entries[0])
                if digest not in verified:
                    _verify(bucket, existing, size, digest, os.fstat(stream.fileno()))
                if _suffix(existing) == ext:
                    name = existing
                else:
                    identity = _link(bucket, existing, bucket, name)
                    rollback.callback(_remove_new_file, directory, digest, name, identity)
            else:
                def copy(out):
                    if _digest(stream, size, ext, out) != digest:
                        raise _Invalid(_BAD_VIDEO)

                with _staged(store, copy) as install:
                    identity = install(bucket, name)
                    rollback.callback(_remove_new_file, directory, digest, name, identity)
            verified.add(digest)
            if os.name != "nt":
                with suppress(OSError):
                    os.fsync(bucket)
        return {"name": name, "sha256": digest, "size": size}


def _check_document(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise _Invalid(_BAD_PROJECT)
            _check_document(key)
            _check_document(item)
    elif isinstance(value, list):
        for item in value:
            _check_document(item)
    elif isinstance(value, str):
        if "\x00" in value or _PATH.search(value.strip()):
            raise _Invalid(_BAD_PROJECT)
    elif value is not None and type(value) not in (int, float, bool):
        raise _Invalid(_BAD_PROJECT)


def _check_inputs(document, media):
    if not isinstance(document, dict) or not isinstance(media, dict):
        raise _Invalid(_BAD_PROJECT)
    _check_document(document)
    if any(not _safe(key) for key in media):
        raise _Invalid(_BAD_PROJECT)


def _encode(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _Invalid(_BAD_PROJECT)
    return result


def _invalid_number(_):
    raise _Invalid("JSON 数值无效。")


def _read_project(directory, name):
    with _reader(directory, name, links=1) as (stream, size):
        if size > _MAX_PROJECT:
            raise _Invalid("项目文件过大。")
        data = json.loads(stream.read(size + 1).decode("utf-8"), object_pairs_hook=_object,
                          parse_constant=_invalid_number)
    if (not isinstance(data, dict) or set(data) != {"version", "document", "media", "checksum"}
            or type(data["version"]) is not int or data["version"] != 1):
        raise _Invalid(_BAD_PROJECT)
    checksum = data.pop("checksum")
    if checksum != hashlib.sha256(_encode(data)).hexdigest():
        raise _Invalid(_BAD_PROJECT)
    document, manifest = data["document"], data["media"]
    _check_inputs(document, manifest)
    for item in manifest.values():
        if (not isinstance(item, dict) or set(item) != {"sha256", "size", "name"}
                or not _safe(item["name"]) or _suffix(item["name"]) not in _VIDEO_TYPES
                or not isinstance(item["sha256"], str)
                or not _HEX.fullmatch(item["sha256"])
                or type(item["size"]) is not int or item["size"] <= 0):
            raise _Invalid(_BAD_PROJECT)
    return document, manifest


def list_projects(root: str) -> list[str]:
    """List only regular top-level projects; validate contents on open."""
    found = []
    with _errors("无法读取项目列表。"), _directory(root, "read") as directory:
        for name in os.listdir(directory):
            if not name.lower().endswith(_PROJECT):
                continue
            try:
                _filename(name, _PROJECT)
                info = _stat(directory, name)
            except (OSError, ValueError):
                continue
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                found.append((info.st_mtime_ns, name))
    return [name for _, name in sorted(found, reverse=True)]


def _persist_media(directory, media, rollback):
    manifest, cached, verified = {}, {}, set()
    if media:
        with _errors(_BAD_VIDEO), _subdir(directory, _MEDIA, create=True) as store:
            for key, path in media.items():
                if path not in cached:
                    cached[path] = _persist(directory, store, path, verified, rollback)
                manifest[key] = cached[path]
    return manifest


def save_project(root: str, name: str, document: dict, media: dict[str, str], *, digests=None) -> str:
    """Snapshot server-selected videos before publishing a new project version."""
    with _errors("项目保存失败，请检查文件和磁盘。"):
        filename = _filename(name, _PROJECT)
        _check_inputs(document, media)
        with _directory(root, "write") as directory, ExitStack() as rollback:
            manifest = _persist_media(directory, media, rollback)
            saved = _publish_project(directory, filename, document, manifest, rollback)
            if digests is not None:
                digests.update((key, entry['sha256']) for key, entry in manifest.items())
            return saved


def _revision(manifest, media_keys):
    # The internal slot map is bound to the previous verified digests.
    if not all(old in manifest and manifest[old]['sha256'] == digest
               for old, digest in media_keys.values()):
        raise _Invalid(_BAD_PROJECT)
    return {key: manifest[old] for key, (old, _) in media_keys.items()}


def save_revision(root: str, previous: str, name: str, document: dict, *, media_keys=None) -> str:
    """Reuse an unchanged internal media manifest; load_project still verifies every byte."""
    with _errors(_BAD_PROJECT), _directory(root, 'write') as directory:
        _, manifest = _read_project(directory, _filename(previous, _PROJECT))
        if media_keys is not None:
            manifest = _revision(manifest, media_keys)
        _check_inputs(document, manifest)
        return _publish_project(directory, _filename(name, _PROJECT), document, manifest)


def save_draft(root, document, media, *, media_keys=None):
    """Only the leased private slot has a replaceable document. Never accept a filename."""
    if (not getattr(root, 'folder_identity', None) or not re.fullmatch('draft-[a-f0-9]{32}', os.path.basename(root))
            or os.path.basename(os.path.dirname(root)) != '.editor-work'):
        raise _Invalid(_BAD_PROJECT)
    with _errors(_BAD_PROJECT), _directory(root, 'write') as directory, ExitStack() as rollback:
        _check_inputs(document, media)
        old = {}
        try:
            previous = _stat(directory, _DRAFT)
        except FileNotFoundError:
            previous = None
        else:
            _, old = _read_project(directory, _DRAFT)
        if media_keys is not None:
            if media.keys() != media_keys.keys():
                raise _Invalid(_BAD_PROJECT)
            manifest = _revision(old, media_keys)
        else:
            manifest = _persist_media(directory, media, rollback)
        hashes = {key: item['sha256'] for key, item in manifest.items()}
        retired = {item['sha256'] for item in old.values()} - set(hashes.values())
        with _staged(directory, _project_writer(document, manifest)) as install:
            if previous is not None:
                current = _stat(directory, _DRAFT)
                if not os.path.samestat(previous, current) or current.st_nlink != 1:
                    raise _Invalid(_BAD_PROJECT)
            install(directory, _DRAFT, replace=previous is not None)
            rollback.pop_all()
        return hashes, retired


def _publish_project(directory, filename, document, manifest, rollback=None):
    return _publish(directory, filename, _project_writer(document, manifest), rollback)


def _project_writer(document, manifest):
    body = _encode({"version": 1, "document": document, "media": manifest})
    checksum = hashlib.sha256(body).hexdigest()
    prefix = f'{{"checksum":"{checksum}",'.encode()
    if len(prefix) + len(body) - 1 > _MAX_PROJECT:
        raise _Invalid("项目文件过大。")

    def write(out):
        out.write(prefix)
        out.write(memoryview(body)[1:])

    return write


def load_project(root: str, name: str) -> tuple[dict, dict[str, str]]:
    """Return the document and verified absolute paths within this app's store."""
    with _errors(_BAD_PROJECT), _directory(root, "read") as directory:
        filename = _filename(name, _PROJECT)
        if name.lower().endswith(_PROJECT) and name != filename and name in os.listdir(directory):
            filename = name
        document, manifest = _read_project(directory, filename)
        paths, verified = {}, {}
        if manifest:
            with _errors(_BAD_VIDEO), _subdir(directory, _MEDIA) as store:
                for key, item in manifest.items():
                    digest, basename, size = item["sha256"], item["name"], item["size"]
                    record = (digest, basename, size)
                    if record not in verified:
                        with _subdir(store, digest) as bucket:
                            verified[record] = _verify(bucket, basename, size, digest)
                    paths[key] = os.path.join(root, _MEDIA, digest, verified[record])
        return document, paths


def write_export(root: str, name: str, suffix: str, source: bytes | str) -> str:
    """Write JSON bytes or copy a server-rendered MP4, never replacing a file."""
    with _errors("文件导出失败，请检查文件和磁盘。"):
        if suffix == ".json" and isinstance(source, bytes):
            json.loads(source.decode("utf-8"), parse_constant=_invalid_number)

            def write(out):
                out.write(source)
        elif suffix == ".mp4" and isinstance(source, str) and _suffix(source) == suffix:
            def write(out):
                with _source(source) as (stream, size, _):
                    _digest(stream, size, suffix, out)
        else:
            raise _Invalid("导出文件类型无效。")
        with _directory(root, "write") as directory:
            return _publish(directory, _filename(name, suffix), write)
