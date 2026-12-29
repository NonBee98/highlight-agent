"""Code-only updates for an ordinary, private, non-editable installed distribution."""
import base64
from configparser import ConfigParser
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from email.parser import BytesHeaderParser
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import sysconfig
import tempfile

from . import update_source as source
from .update_source import Failure, require


PACKAGE = 'highlight_agent'
UNSUPPORTED = '仅支持独立虚拟环境中的非 editable 安装，请使用完整安装命令更新。'
CHANGED = '安装文件或更新包已改变，未覆盖本地修改。请核对后重试。'
INVALID = '安装目录存在链接或异常文件，已停止更新。'


def _plain(path, directory):
    attrs = path.lstat()
    require(not getattr(attrs, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            and (stat.S_ISDIR(attrs.st_mode) if directory else
                 stat.S_ISREG(attrs.st_mode) and attrs.st_nlink == 1 and attrs.st_size <= 64 * source.MIB), INVALID)
    return attrs


def _directory(path):
    require(path.is_absolute() and '..' not in path.parts, INVALID)
    if os.name == 'nt':
        from .windows_install import _local
        _local(path)
    for p in (*reversed(path.parents), path):
        _plain(p, True)


def installed_root():
    root = Path(sysconfig.get_path('purelib'))
    prefix = Path(sys.prefix)
    require(sys.prefix != sys.base_prefix and not getattr(sys, 'frozen', False)
            and sys.platform in ('win32', 'linux', 'darwin') and root.is_relative_to(prefix)
            and Path(sys.executable).is_relative_to(prefix)
            and Path(__file__).absolute() == root / PACKAGE / 'update_install.py', UNSUPPORTED)
    _directory(root)
    _plain(prefix / 'pyvenv.cfg', False)
    require(root.stat().st_dev == prefix.stat().st_dev and os.access(root, os.W_OK), UNSUPPORTED)
    return root


def info_name(version):
    require(source.VERSION.fullmatch(version), UNSUPPORTED)
    return f'highlight_agent-{version}.dist-info'


def _record_hash(data):
    return 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode('ascii')


def _known_bytecode(key):
    # pip records caches for each subpackage. Only a listed module's disposable cache is exempt.
    match = re.fullmatch(r'(?P<sub>(?:[a-z_]+/)?)__pycache__/(?P<stem>[A-Za-z_]\w*)\.[\w-]+(?:\.opt-[0-9]+)?\.pyc', key)
    return bool(match and PACKAGE + '/' + match['sub'] + match['stem'] + '.py' in _inventory())


def seal(root, *, caches=False):
    """Bind relative names, directory identities and contents, including unlisted additions."""
    _directory(root)
    result = {}
    def visit(folder):
        info = _plain(folder, True)
        result[folder.relative_to(root).as_posix() + '/'] = info.st_dev, info.st_ino
        for path in folder.iterdir():
            key = path.relative_to(root).as_posix()
            if path.is_dir():
                visit(path)
            else:
                _plain(path, False)
                if caches and path.parent.name == '__pycache__' and path.name.endswith('.pyc'):
                    require(_known_bytecode(key), INVALID)
                    continue
                data = path.read_bytes()
                result[key] = _record_hash(data), str(len(data))
    visit(root)
    return result


def _live(root, name):
    return {folder + '/' + key: val for folder in (PACKAGE, name)
            for key, val in seal(root / folder, caches=folder == PACKAGE).items()
            if not key.endswith('__pycache__/')}


def _verify_record(root, name, live):
    keys = {key for key in live if not key.endswith('/')}
    record = name + '/RECORD'
    external, seen = [], set()
    scripts = os.path.relpath(sysconfig.get_path('scripts'), root).replace(os.sep, '/')
    launchers = {scripts + '/' + cmd + ('.exe' if os.name == 'nt' else '') for cmd in source.SCRIPTS}
    for row in csv.reader(io.StringIO((root / record).read_text('utf-8'))):
        require(len(row) == 3 and row[0] not in seen, CHANGED)
        path, digest, size = row
        seen.add(path)
        if path in launchers:
            external.append(row)
            continue
        if path.startswith(PACKAGE + '/') and _known_bytecode(path.removeprefix(PACKAGE + '/')):
            continue
        require(path in keys and (path == record or live[path] == (digest, size)), CHANGED)
        keys.remove(path)
    require(not keys, CHANGED)
    return external


def _inventory():
    from .windows_install import _FILES
    return {folder.removeprefix('src/') + '/' + filename for folder, files in _FILES.items()
            if folder.startswith('src/') for filename in files}


def inspect(root, current):
    name = info_name(current)
    _directory(root / name)
    _directory(root / PACKAGE)
    live = _live(root, name)
    require({x for x in live if x.startswith(PACKAGE + '/') and not x.endswith('/')} == _inventory(), CHANGED)
    external = _verify_record(root, name, live)
    dists = list(metadata.distributions(name='highlight-agent', path=[str(root)]))
    require(len(dists) == 1 and dists[0].name == 'highlight-agent' and dists[0].version == current,
            UNSUPPORTED)
    origin = dists[0].read_text('direct_url.json')
    require(not origin or not json.loads(origin).get('dir_info', {}).get('editable'), UNSUPPORTED)
    return live, external


def _payload(root, old, release, files, archive_hash):
    """Retain verified launcher metadata only when the dependency and script contracts match."""
    new = info_name(release.version)
    info = source.check_project(release)
    require(files['pyproject.toml'] == release.spec)
    payload = {k.removeprefix('src/'): v for k, v in files.items() if k.startswith(source.PACKAGE)}
    require(_inventory() <= payload.keys(), '新版缺少必要模块，请使用完整安装命令更新。')
    dist = root / old
    headers = (dist / 'METADATA').read_bytes().replace(b'\r\n', b'\n').partition(b'\n\n')[0]
    fields = BytesHeaderParser().parsebytes(headers)
    wheel = BytesHeaderParser().parsebytes((dist / 'WHEEL').read_bytes())
    entry = ConfigParser(interpolation=None)
    entry.read_string((dist / 'entry_points.txt').read_text('utf-8'))
    require(wheel['Root-Is-Purelib'] == 'true' and wheel.get_all('Tag') == ['py3-none-any']
            and entry.sections() == ['console_scripts'] and dict(entry['console_scripts']) == source.SCRIPTS, UNSUPPORTED)
    require(info_name(fields['Version']) == old and fields['Name'] == 'highlight-agent'
            and fields['Requires-Python'] == info['requires-python'], UNSUPPORTED)
    source.dependencies(files['requirements.txt'], fields.get_all('Requires-Dist', []))
    headers, count = re.subn(rb'(?m)^Version: [0-9.]+$', b'Version: ' + release.version.encode('ascii'), headers)
    require(count == 1, UNSUPPORTED)
    payload[new + '/METADATA'] = headers + b'\n\n' + files['README.md']
    for filename in ('LICENSE', 'THIRD_PARTY_NOTICES.txt'):
        payload[new + '/licenses/' + filename] = files[filename]
    for filename in ('WHEEL', 'INSTALLER', 'REQUESTED', 'entry_points.txt', 'top_level.txt'):
        if (dist / filename).is_file():
            payload[new + '/' + filename] = (dist / filename).read_bytes()
    receipt = dict(url=release.url, archive_info=dict(hashes=dict(sha256=archive_hash)))
    payload[new + '/direct_url.json'] = json.dumps(receipt).encode('ascii')
    return payload


def _record(payload, new, external):
    text = io.StringIO()
    writer = csv.writer(text, lineterminator='\n')
    writer.writerows(external)
    for path, data in sorted(payload.items()):
        writer.writerow((path, _record_hash(data), len(data)))
    writer.writerow((new + '/RECORD', '', ''))
    payload[new + '/RECORD'] = text.getvalue().encode('utf-8')


def _write(stage, payload):
    for name, data in payload.items():
        source._safe(name)
        dst = stage / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        _directory(dst.parent)
        with dst.open('xb') as out:
            out.write(data)
    manifest = seal(stage)
    expected = {k: (_record_hash(v), str(len(v))) for k, v in payload.items()}
    require({k:v for k,v in manifest.items() if not k.endswith('/')} == expected, CHANGED)
    return manifest


@dataclass
class Prepared:
    root: Path
    old: str
    new: str
    stage: Path
    release: source.Release
    live: dict
    manifest: dict

    def verify(self):
        source.online()
        require(installed_root() == self.root and _live(self.root, self.old) == self.live
                and not os.path.lexists(self.root / self.new) and seal(self.stage) == self.manifest, CHANGED)
        fields = BytesHeaderParser().parsebytes((self.stage / self.new / 'METADATA').read_bytes())
        deps = fields.get_all('Requires-Dist', [])
        source.dependencies('\n'.join(deps).encode(), deps)

    def retire_backup(self):
        # Startup may take a minute. Re-check the private directory and both
        # original trees, rather than deleting whatever is now at this path.
        info = _plain(self.stage, True)
        require((info.st_dev, info.st_ino) == self.manifest['./'] and
                {p.name for p in self.stage.iterdir()} == {'old-code', 'old-info'}, CHANGED)
        backup = {folder + '/' + key: val for folder, path in ((PACKAGE, 'old-code'), (self.old, 'old-info'))
                  for key, val in seal(self.stage / path, caches=folder == PACKAGE).items()
                  if not key.endswith('__pycache__/')}
        require(backup == self.live, CHANGED)
        shutil.rmtree(self.stage)

    def discard(self):
        # Never remove an unrecognized path or the only rollback copy.
        if seal(self.stage) == self.manifest:
            shutil.rmtree(self.stage)


def prepare(current, release, progress):
    require(source.newer(current, release.version))
    root = installed_root()
    old, new = info_name(current), info_name(release.version)
    live, external = inspect(root, current)
    files, archive_hash = source.download(release, progress)
    data = _payload(root, old, release, files, archive_hash)
    _record(data, new, external)
    progress('staging', '正在准备可回滚的更新…')
    stage = Path(tempfile.mkdtemp(prefix='.highlight-update-', dir=sys.prefix))
    try:
        manifest = _write(stage, data)
        result = Prepared(root, old, new, stage, release, live, manifest)
        result.verify()
        return result
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


@contextmanager
def switch(root, stage, old, new):
    """Rename on one volume; reverse exactly the moves that succeeded, including partial swaps."""
    moves = []
    def move(src, dst):
        _plain(src, True)
        require(not os.path.lexists(dst), CHANGED)
        src.rename(dst)
        moves.append((src, dst))
    try:
        move(root / old, stage / 'old-info')
        move(root / PACKAGE, stage / 'old-code')
        move(stage / PACKAGE, root / PACKAGE)
        move(stage / new, root / new)
        yield
    except BaseException:
        for src, dst in reversed(moves):
            require(not os.path.lexists(src), CHANGED)
            dst.rename(src)
        raise
