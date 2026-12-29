"""GitHub Smart HTTP fallback for REST quota exhaustion. No external git, shell or credentials."""
import hashlib
import re
import zlib

from .update_source import Failure, MIB, REPO, SHA, require

REFS = REPO + '.git/info/refs?service=git-upload-pack'
UPLOAD = REPO + '.git/git-upload-pack'
ADVERT = 'application/x-git-upload-pack-advertisement'
RESULT = 'application/x-git-upload-pack-result'


def _sha(data):
    # Git's repository object format is SHA-1. TLS authenticates the server.
    return hashlib.sha1(data, usedforsecurity=False).digest()


def oid(kind, data):
    return _sha(kind + b' %d\0' % len(data) + data)


def _packet(data):
    return b'%04x' % (len(data) + 4) + data


def _lines(raw):
    pos = 0
    while pos < len(raw):
        length = raw[pos:pos + 4]
        require(re.fullmatch(b'[a-f0-9]{4}', length))
        n = int(length, 16)
        if n == 0:
            require(pos + 4 == len(raw))
            return
        require(4 < n <= min(len(raw) - pos, 65520))
        yield raw[pos + 4:pos + n].removesuffix(b'\n')
        pos += n
    raise Failure('GitHub 分支信息不完整，请稍后重试。')


def main_commit(read):
    raw = read('github.com', REFS, 2 * MIB)
    banner = _packet(b'# service=git-upload-pack\n') + b'0000'
    require(raw.startswith(banner))
    found = None
    for index, line in enumerate(_lines(raw[len(banner):])):
        ref, sep, caps = line.partition(b'\0')
        require(not sep or index == 0)
        if sep:
            require(b'object-format=sha1' in caps.split() and b'filter' in caps.split())
        obj, _, name = ref.partition(b' ')
        require(re.fullmatch(b'[a-f0-9]{40}', obj) and name and not any(c in name for c in (b' ', b'\r', b'\n')))
        if name == b'refs/heads/main':
            require(found is None and obj != b'0' * 40)
            found = obj.decode('ascii')
    require(found, '无法确认 GitHub 主分支，请稍后重试。')
    return found


def request_body(commit):
    require(SHA.fullmatch(commit))
    # Request just the commit object. Never let an archive choose its own expected tree.
    want = b'want ' + commit.encode('ascii') + b' no-progress filter\n'
    return (_packet(want) + _packet(b'deepen 1\n') + _packet(b'filter tree:0\n')
            + b'0000' + _packet(b'done\n'))


def commit_tree(read, commit):
    require(SHA.fullmatch(commit))
    raw = read('github.com', UPLOAD, 2 * MIB, want=commit)
    shallow = b'shallow ' + commit.encode('ascii')
    for prefix in (_packet(shallow), _packet(shallow + b'\n'), b''):
        marker = prefix + b'0000' + _packet(b'NAK\n')
        if raw.startswith(marker):
            pack = raw[len(marker):]
            break
    else:
        raise Failure('GitHub 提交信息不完整，请稍后重试。')
    require(len(pack) > 33 and pack[:12] == b'PACK\0\0\0\2\0\0\0\1' and _sha(pack[:-20]) == pack[-20:])
    pos = 12
    require(pack[pos] & 0x70 == 0x10)  # Only one ordinary commit; no deltas or other object types.
    size, shift = pack[pos] & 15, 4
    while pack[pos] & 128:
        pos += 1
        require(pos < len(pack) - 20 and shift <= 18)
        size |= (pack[pos] & 127) << shift
        shift += 7
    require(46 <= size <= MIB)
    stream = zlib.decompressobj()
    try:
        body = stream.decompress(pack[pos + 1:-20], size + 1)
    except zlib.error as exc:
        raise Failure('GitHub 提交内容校验失败。') from exc
    require(stream.eof and not stream.unused_data and not stream.unconsumed_tail and len(body) == size)
    require(oid(b'commit', body).hex() == commit and re.match(b'tree [0-9a-f]{40}\n', body))
    return body[5:45].decode('ascii')


def _tree(node):
    entries = []
    for name, item in node.items():
        directory = isinstance(item, dict)
        mode, object_id = (b'40000', _tree(item)) if directory else item
        # Git compares a directory as if its name ended with a slash.
        key = name + ('/' if directory else '')
        entries.append((key, mode + b' ' + name.encode('ascii') + b'\0' + object_id))
    return oid(b'tree', b''.join(b for _, b in sorted(entries)))


def archive_tree(archive, entries, expected):
    """Rebuild the exact repository tree, including files we will never install."""
    root, blobs = {}, []
    for name, info in entries:
        require(info.file_size <= 96 * MIB)
        buf = archive.read(info)
        require(len(buf) == info.file_size)
        digest = oid(b'blob', buf)
        mode = '100755' if (info.external_attr >> 16) & 0o111 else '100644'
        node = root
        *parents, leaf = name.split('/')
        for parent in parents:
            node = node.setdefault(parent, {})
            require(isinstance(node, dict))
        require(leaf not in node)
        node[leaf] = mode.encode('ascii'), digest
        blobs.append(dict(path=name, type='blob', mode=mode, size=len(buf), sha=digest.hex()))
    require(_tree(root).hex() == expected, '更新包与 GitHub 提交不一致，已停止更新。')
    return blobs
