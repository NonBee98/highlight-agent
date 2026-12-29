"""Anonymous main discovery. Never execute setup.py, a build backend or downloaded commands."""
from dataclasses import dataclass
import hashlib
import http.client
from importlib import metadata
import io
import json
import os
import re
import ssl
import stat
import sys
import time
import tomllib
import zipfile


REPO = '/NonBee98/highlight-agent'
API = '/repos' + REPO
MIB = 1024 * 1024
SHA = re.compile('[0-9a-f]{40}')
VERSION = re.compile(r'(?:0|[1-9][0-9]{0,7})(?:\.(?:0|[1-9][0-9]{0,7})){2}')
PACKAGE = 'src/highlight_agent/'
METADATA = {'pyproject.toml', 'requirements.txt', 'LICENSE', 'THIRD_PARTY_NOTICES.txt', 'README.md'}
SCRIPTS = {'highlight': 'highlight_agent.entrypoints:cli', 'highlight-agent': 'highlight_agent.entrypoints:gui'}


class Failure(Exception):
    """Only these locally authored messages may be displayed in the editor."""


def require(predicate, message='更新来源或文件校验失败，请重新检测。'):
    if not predicate:
        raise Failure(message)


def online():
    require(not any(os.getenv(k, '').lower() in ('1', 'yes', 'on', 'true') for k in
                    ('HIGHLIGHT_OFFLINE', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')),
            '当前为离线模式，联网后请重试。')
    require(os.getenv('HIGHLIGHT_PORTABLE') != '1' and not getattr(sys, 'frozen', False),
            '便携版请使用完整安装包更新。')


class _APILimited(Failure):
    """Only a reported GitHub REST quota, never a TLS, integrity or access denial."""


_api_retry_at = 0.


def _check_quota(response):
    global _api_retry_at
    if response.status not in (403, 429):
        return
    retry = response.getheader('Retry-After', '') or ''
    limited = response.getheader('X-RateLimit-Remaining') == '0'
    if not limited and response.status != 429 and not re.fullmatch(r'[0-9]{1,8}', retry):
        raise Failure('GitHub API 拒绝访问，请检查网络或稍后重试。')
    reset = response.getheader('X-RateLimit-Reset', '') or ''
    wait = int(retry) if re.fullmatch(r'[0-9]{1,8}', retry) else 60
    if limited and re.fullmatch(r'[0-9]{1,12}', reset):
        wait = max(wait, int(reset) - time.time() + 1)
    _api_retry_at = max(_api_retry_at, time.monotonic() + max(1, wait))
    raise _APILimited('GitHub API 请求额度已用完，请稍后重试。')


def _read(host, path, limit, *, want=None):
    from . import update_git as git

    online()
    # No redirect handler, proxies, cookies, netrc or environment-provided URLs.
    patterns = {
        'api.github.com': API + r'/(?:commits/main|git/trees/[a-f0-9]{40}\?recursive=1)',
        'raw.githubusercontent.com': REPO + r'/[a-f0-9]{40}/pyproject\.toml',
        'codeload.github.com': REPO + r'/zip/[a-f0-9]{40}',
    }
    headers = {'User-Agent': 'highlight-agent-updater', 'Accept-Encoding': 'identity'}
    body, mime = None, None
    if host == 'github.com':
        if want is None:
            require(path == git.REFS)
            mime = git.ADVERT
        else:
            require(path == git.UPLOAD and type(want) is str and SHA.fullmatch(want))
            body = git.request_body(want)
            mime = git.RESULT
            headers.update({'Accept': mime, 'Content-Type': 'application/x-git-upload-pack-request'})
    else:
        require(want is None and host in patterns and re.fullmatch(patterns[host], path))
    if host == 'api.github.com' and time.monotonic() < _api_retry_at:
        raise _APILimited('GitHub API 请求额度已用完，请稍后重试。')
    options = {}
    if sys.platform in ('win32', 'darwin'):
        # Match the desktop downloader: packaged roots, no per-shell CA or key-log overrides.
        try:
            import certifi
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.load_verify_locations(cafile=certifi.where())
        except (ImportError, OSError) as exc:
            raise Failure('无法加载证书，请检查应用依赖。') from exc
        options['context'] = context
    conn = http.client.HTTPSConnection(host, timeout=15, **options)
    until = time.monotonic() + 180
    try:
        conn.request('POST' if body else 'GET', path, body=body, headers=headers)
        response = conn.getresponse()
        if host == 'api.github.com':
            _check_quota(response)
        require(response.status not in (403, 429), 'GitHub 暂时限制访问，请稍后重试。')
        require(response.status == 200 and response.getheader('Content-Encoding', 'identity') == 'identity')
        if mime is not None:
            require(response.getheader('Content-Type') == mime)
        size = response.getheader('Content-Length')
        require(size is None or (size.isdecimal() and 0 < int(size) <= limit))
        buf = bytearray()
        while block := response.read1(128 * 1024):
            require(len(buf) + len(block) <= limit and time.monotonic() < until, '更新包过大或下载超时，请重试。')
            buf.extend(block)
        require(buf and (size is None or len(buf) == int(size)))
        return bytes(buf)
    except ssl.SSLCertVerificationError as exc:
        raise Failure('GitHub 证书验证失败，已停止更新。请核对系统时间和网络。') from exc
    except (OSError, http.client.HTTPException) as exc:
        raise Failure('无法连接 GitHub，请检查网络后重试。') from exc
    finally:
        conn.close()


def newer(current, available):
    require(VERSION.fullmatch(current) and VERSION.fullmatch(available), '仅支持正式版本，无法安全比较版本。')
    return tuple(map(int, available.split('.'))) > tuple(map(int, current.split('.')))


@dataclass(frozen=True)
class Release:
    version: str
    commit: str
    tree: str
    spec: bytes

    @property
    def url(self):
        return 'https://codeload.github.com' + REPO + '/zip/' + self.commit


def discover(current):
    from . import update_git as git

    online()
    try:
        ref = json.loads(_read('api.github.com', API + '/commits/main', 4 * MIB))
    except _APILimited:
        commit, tree = git.main_commit(_read), None
    else:
        commit, tree = ref['sha'], ref['commit']['tree']['sha']
        require(SHA.fullmatch(commit) and SHA.fullmatch(tree)
                and ref['url'] == 'https://api.github.com' + API + '/commits/' + commit)
    spec = _read('raw.githubusercontent.com', REPO + '/' + commit + '/pyproject.toml', 65536)
    info = tomllib.loads(spec.decode('utf-8'))['project']
    require(info['name'] == 'highlight-agent')
    if newer(current, info['version']):
        if tree is None:
            tree = git.commit_tree(_read, commit)
        return Release(info['version'], commit, tree, spec)
    return None


def check_project(release):
    from packaging.specifiers import SpecifierSet
    spec = tomllib.loads(release.spec.decode('utf-8'))
    project = spec['project']
    tools = spec['tool']['setuptools']
    require(project['name'] == 'highlight-agent' and project['version'] == release.version
            and project['dynamic'] == ['dependencies'] and project['scripts'] == SCRIPTS
            and project['license'] == 'LicenseRef-MITNC-1.0'
            and project['license-files'] == ['LICENSE', 'THIRD_PARTY_NOTICES.txt']
            and not {'dependencies', 'entry-points', 'gui-scripts', 'optional-dependencies'} & project.keys()
            and tools['packages'] == ['highlight_agent', 'highlight_agent.agent',
                                          'highlight_agent.frontend', 'highlight_agent.preprocessing',
                                          'highlight_agent.advanced']
            and tools['package-dir'] == {'': 'src'} and tools['include-package-data'] is False
            and tools['package-data'] == {'highlight_agent': ['assets/icons/*.svg', 'assets/mobile_graph.bin',
                                                               'agent/cpubone_nano.onnx', 'requirements-wemm.txt']}
            and tools['dynamic'] == {'dependencies': {'file': ['requirements.txt']}},
            '新版打包方式已改变，请使用完整安装命令更新。')
    python = '.'.join(map(str, sys.version_info[:3]))
    require(python in SpecifierSet(project['requires-python']), '新版需要不同的 Python，请使用完整安装命令更新。')
    return project


def dependencies(data, installed):
    from packaging.requirements import InvalidRequirement, Requirement
    message = '依赖不兼容或缺失，请使用完整安装命令更新。'
    try:
        lines = [x.strip() for x in data.decode('utf-8').splitlines() if x.strip() and not x.lstrip().startswith('#')]
        wanted = [Requirement(x) for x in lines]
        require(wanted and sorted(map(str, wanted)) == sorted(str(Requirement(x)) for x in installed), message)
        for item in wanted:
            require(not item.url and not item.extras and item.specifier, message)
            if item.marker is None or item.marker.evaluate():
                require(metadata.version(item.name) in item.specifier, message)
    except (InvalidRequirement, metadata.PackageNotFoundError, ValueError) as exc:
        raise Failure(message) from exc


def _safe(name):
    require(0 < len(name) < 240)
    for part in name.split('/'):
        require(re.fullmatch(r'[a-zA-Z0-9_.+-]+', part) and not part.endswith('.') and not re.fullmatch(
            r'CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]', part.split('.')[0], re.I))


def _files(release):
    require(SHA.fullmatch(release.tree) and SHA.fullmatch(release.commit))
    tree = json.loads(_read('api.github.com', API + '/git/trees/' + release.tree + '?recursive=1', 4 * MIB))
    require(tree['truncated'] is False and tree['sha'] == release.tree and len(tree['tree']) <= 4096)
    return _approved_files(tree['tree'])


def _approved_files(entries):
    files, names = {}, set()
    for entry in entries:
        name = entry['path']
        _safe(name)
        require(name.lower() not in names)
        names.add(name.lower())
        if entry['type'] == 'tree':
            require(entry['mode'] == '040000')
            continue
        require(entry['mode'] in ('100644', '100755') and entry['type'] == 'blob')
        if name.startswith(PACKAGE):
            require(re.fullmatch(r'(?:(?:(?:agent|frontend|preprocessing|advanced)/)?[A-Za-z_]\w*\.py|agent/cpubone_nano\.onnx|'
                                 r'assets/icons/[a-z0-9-]+\.svg|assets/mobile_graph\.bin|requirements-wemm\.txt)',
                                 name[len(PACKAGE):]), '新版资源布局不兼容，请使用完整安装命令更新。')
        elif name not in METADATA:
            continue
        require(SHA.fullmatch(entry['sha']) and 0 <= entry['size'] <= 32 * MIB)
        files[name] = entry
    require(METADATA <= files.keys() and sum(e['size'] for e in files.values()) <= 64 * MIB)
    return files


def _entries(archive, commit):
    prefix = 'highlight-agent-' + commit + '/'
    seen, total = set(), 0
    require(len(archive.infolist()) <= 4096 and archive.comment in (b'', commit.encode('ascii')))
    for info in archive.infolist():
        require(info.filename == info.orig_filename and info.filename.startswith(prefix))
        name = info.filename[len(prefix):].removesuffix('/')
        mode = stat.S_IFMT(info.external_attr >> 16)
        require(mode in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG)
                and not info.flag_bits & 1 and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED))
        total += info.file_size
        require(total <= 160 * MIB and name.lower() not in seen)
        seen.add(name.lower())
        if name:
            _safe(name)
        if info.is_dir():
            require(info.file_size == 0)
            continue
        require(name)
        yield name, info


def unpack(data, commit, files, *, tree=None):
    from . import update_git as git

    payload = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = list(_entries(archive, commit))
        if files is None:
            require(type(tree) is str and SHA.fullmatch(tree))
            files = _approved_files(git.archive_tree(archive, entries, tree))
        for name, info in entries:
            require(not name.startswith(PACKAGE) or name in files)
            if name not in files:
                continue
            entry = files[name]
            require(info.file_size == entry['size'] <= 32 * MIB)
            buf = archive.read(info)
            digest = hashlib.sha1(b'blob %d\0' % len(buf) + buf, usedforsecurity=False).hexdigest()
            require(digest == entry['sha'])
            payload[name] = buf
    require(payload.keys() == files.keys())
    return payload


def download(release, progress):
    check_project(release)
    try:
        files = _files(release)
    except _APILimited:
        files = None  # Reconstruct from the ZIP and match the independent, pinned tree ID.
    progress('downloading', '正在从 GitHub 下载…')
    data = _read('codeload.github.com', REPO + '/zip/' + release.commit, 96 * MIB)
    progress('verifying', '正在核对提交、文件和依赖…')
    payload = unpack(data, release.commit, files, tree=release.tree)
    require(payload['pyproject.toml'] == release.spec)
    return payload, hashlib.sha256(data).hexdigest()
