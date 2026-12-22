"""Isolated native WeMM/ViCLIP worker. No model or editor downloads."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile

from . import bootstrap as boot, native_bundle_lock as lock
from .media_tools import StartupError, media_platform, private_dir
from .paths import data_root


def _safe(path):
    if sys.platform == 'win32':
        from .win_media import _local_path
        _local_path(path)
        for part in (*reversed(path.parents), path):
            try:
                attrs = part.lstat().st_file_attributes
            except FileNotFoundError:
                break
            if attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError('运行库路径不能包含重解析点。')
    else:
        boot._safe(path)
    if (path.is_relative_to(Path(__file__).resolve().parents[1]) or
            (sys.prefix != sys.base_prefix and path.is_relative_to(Path(sys.prefix).resolve()))):
        raise ValueError('请使用编辑器安装目录外的私有数据目录。')
    return path


def _roots():
    # Inspecting and reusing a verified prefix doesn't create a new venv.
    if (sys.platform not in ('win32', 'darwin') or sys.version_info[:2] < (3, 12)
            or sys.implementation.name != 'cpython' or sys.maxsize < 2**32):
        raise RuntimeError('需要 Windows x64、Intel macOS 13+ 或 Apple Silicon macOS 15+ 的 CPython 3.12+。')
    media_platform()  # includes the macOS 10.16 compatibility-mode probe
    if os.getenv('HIGHLIGHT_PORTABLE') == '1' or 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
        raise RuntimeError('便携版或外置解释器模式下不自动安装运行库。')
    home = _safe(data_root())
    runtime = _safe(Path(os.environ.get('HIGHLIGHT_RUNTIME_ROOT', home)))
    worker = home / '.venv-wemm'
    boot._outside_workers(home, runtime)
    return home, worker


def available():
    try:
        boot._require_worker_python()
        home, worker = _roots()
        return (not os.path.lexists(worker) and not os.path.lexists(home / '.ai-repair-ready')
                and not os.path.lexists(home / '.wemm-installing')
                and not boot.ai_busy())
    except (ValueError, RuntimeError, OSError, StartupError):
        return False


def _env(tmp):
    # Whitelist only. In particular do not activate, query or register with any
    # installed Python/conda, or inherit its Python paths, rc files or caches.
    env = boot._env(tmp, True)
    env.update(USERNAME='highlight', USER='highlight', TMP=str(tmp), TEMP=str(tmp),
               TORCHINDUCTOR_CACHE_DIR=str(tmp / 'inductor'), TORCH_COMPILE_DISABLE='1',
               TORCH_DEVICE_BACKEND_AUTOLOAD='0', CUDA_DISABLE_PTX_JIT='1', HF_HUB_DISABLE_TELEMETRY='1',
               HF_HOME=str(tmp / 'hf'), XDG_CACHE_HOME=str(tmp / 'cache'),
               XDG_CONFIG_HOME=str(tmp / 'config'), XDG_DATA_HOME=str(tmp / 'data'))
    if sys.platform == 'win32':
        system = os.environ['SystemRoot']
        env.update(SystemRoot=system, WINDIR=system, PATH=str(Path(system) / 'System32'),
                   USERPROFILE=str(tmp), LOCALAPPDATA=str(tmp), APPDATA=str(tmp))
    else:
        env.update(SYSTEM_VERSION_COMPAT='0', PATH='/usr/bin:/bin',
                   MAMBA_ROOT_PREFIX=str(tmp / 'mamba'), CONDA_PKGS_DIRS=str(tmp / 'mamba/pkgs'),
                   CONDA_ENVS_PATH=str(tmp / 'mamba/envs'))
    return env


def _plan(system, mode):
    if system == 'darwin' and mode != 'cpu':
        raise ValueError('Mac 不支持 CUDA，请使用 --auto。')
    if system not in ('darwin', 'win32') or mode not in ('cpu', 'cuda'):
        raise ValueError('无效的本地运行库版本。')
    intel = system == 'darwin' and not boot._apple_silicon()
    if system == 'win32':
        wheels = lock.SHARED + lock.WINDOWS + lock.TORCH[mode]
    else:
        wheels = lock.SHARED + (lock.MAC if intel else lock.APPLE)
    records = [line for line in wheels.splitlines() if line]
    conda = lock.CONDA.strip().splitlines() if intel else []
    pins = {}
    for line in records:
        name, version, _ = line.rsplit('/', 1)[1].split('-', 2)
        if name in pins:
            raise ValueError(f'运行库版本重复：{name}')
        pins[name] = version
    if intel:
        for line in conda:
            name, version, _ = line.rsplit('/', 1)[1].rsplit('-', 2)
            if name in ('pytorch', 'torchvision', 'numpy', 'pillow', 'pip'):
                pins['torch' if name == 'pytorch' else name] = version
    requirements = Path(__file__).with_name('requirements-wemm.txt').read_text(encoding='utf-8')
    expected = [f'{k}=={v}' for k, v in pins.items()]
    for line in requirements.splitlines():
        pin = line.partition('#')[0].strip().lower().replace('-', '_')
        if pin and pin not in expected:
            raise ValueError(f'WeMM 清单与发行锁定版本不符：{pin}')
    return records, conda, expected


def _directory(stack, path, *, create):
    if sys.platform == 'win32':
        from .win_media import pin_directory
        pin_directory(stack, path, create=create)
    elif create:
        private_dir(path)
    elif not path.is_dir():
        raise FileNotFoundError(f'离线包目录不存在：{path}，未联网。')


@contextmanager
def _install_lock(home):
    if sys.platform == 'win32':
        # Exclusive creation; the kernel also releases it on process exit.
        fd = os.open(home / '.wemm-installing', os.O_CREAT | os.O_EXCL | os.O_TEMPORARY | os.O_RDWR, 0o600)
        try:
            yield
        finally:
            os.close(fd)
    else:
        with boot._ai_lock(home):
            yield


def _conda_prefix(tmp, root, env, files, records):
    # Extract exactly one member of the hash-pinned archive. Neither micromamba
    # nor pip resolves or downloads anything; all URLs below are local files.
    exe = tmp / 'micromamba'
    archive = files[lock.MICROMAMBA]
    # Never execute bytes reopened from a potentially shared offline bundle.
    private = tmp / archive.name
    shutil.copyfile(archive, private)
    boot._verify(private, lock.MICROMAMBA.split()[0])
    try:
        with tarfile.open(private, 'r:bz2') as package:
            item = package.getmember('bin/micromamba')
            if not item.isfile():
                raise ValueError('micromamba 格式无效。')
            with package.extractfile(item) as src, exe.open('xb') as out:
                shutil.copyfileobj(src, out)
    except (tarfile.TarError, KeyError) as exc:
        raise ValueError('micromamba 归档无效。') from exc
    exe.chmod(0o700)
    spec = tmp / 'explicit.txt'
    spec.write_text('@EXPLICIT\n' + ''.join(files[r].as_uri() + '#' + r.split()[0] + '\n'
                                            for r in records), encoding='ascii')
    stage = tmp / 'prefix'
    subprocess.run([exe, 'create', '--no-rc', '--no-env', '--offline', '--no-pyc', '--copy',
                    '--no-shortcuts', '--platform', 'osx-64', '-r', tmp / 'mamba', '-p', stage,
                    '--relocate-prefix', root, '-y', '--quiet', '-f', spec],
                   cwd=tmp, env=env, stdin=subprocess.DEVNULL, check=True)
    return stage


@contextmanager
def _worker(root, tmp, env, files, conda):
    # Only remove our own newly created directory. Never give micromamba -y
    # against an existing prefix, even if another installer won the race.
    boot._require_new(root)
    if conda:
        boot._stage('conda')
        staged = _conda_prefix(tmp, root, env, files, conda)
        (staged / '.installing').touch(exist_ok=False)
        original = staged.lstat()
        boot._require_new(root)
        staged.rename(root)
    else:
        root.mkdir(mode=0o700)
        original = root.lstat()
    try:
        with ExitStack() as pins:
            _directory(pins, root, create=False)
            if not conda:
                (root / '.installing').touch(exist_ok=False)
                boot._run(sys.executable, env, '-m', 'venv', '--without-pip', '--copies', root)
            python = root / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
            if boot._apple_silicon():
                _safe(python)  # Require a real --copies launcher, never a symlink.
            if not python.resolve(strict=True).is_relative_to(root.resolve()):
                raise ValueError('独立解释器路径无效。')
            prefix = _PREFIX + (_APPLE_PREFIX if boot._apple_silicon() else '')
            boot._run(python, env, '-c', prefix, root)
            yield python
            # Publish readiness only after pip check and the isolated import probe.
            if not os.path.samestat(original, root.lstat()):
                raise ValueError('独立环境目录已更换。')
            with (root / '.highlight-verified').open('xb') as marker:
                if boot._apple_silicon():
                    marker.write(_apple_receipt(root, _plan('darwin', 'cpu')[0]))
            (root / '.installing').unlink()
    except BaseException:
        if os.path.lexists(root) and os.path.samestat(original, root.lstat()):
            shutil.rmtree(root)
        raise


def _prefix(version):
    return f"""
import os, sys, sysconfig
from pathlib import Path
root = Path(sys.argv[1]).resolve(strict=True)
if (sys.version_info[:2] != {version!r} or not os.path.samefile(root, sys.prefix)
        or (sys.platform == 'win32' and sys.prefix == sys.base_prefix)
        or any(not Path(sysconfig.get_path(k)).resolve().is_relative_to(root)
               for k in ('purelib', 'platlib', 'scripts'))):
    sys.exit('独立解释器校验失败')
"""


_PREFIX = _prefix((3, 12))  # Native worker ABI, including Intel Mac's own conda Python.
_APPLE_PREFIX = """
import platform
if (sys.platform != 'darwin' or platform.machine().lower() != 'arm64'
        or sys.implementation.name != 'cpython' or sys.prefix == sys.base_prefix
        or not Path(sys.executable).resolve(strict=True).is_relative_to(root)):
    sys.exit('需要独立的 Apple Silicon CPython 3.12 环境')
"""


def _apple_receipt(root, records):
    """Bind the verified installation to the ARM lock and local venv metadata.

    The startup check must not execute the saved interpreter or load extensions.
    Inspect small files only; always reject links, mixed conda/venv and x86 tags.
    """
    def small(path):
        if not _safe(path).is_file():
            raise ValueError('缺少独立环境元数据。')
        with path.open('rb') as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            raise ValueError('独立环境元数据异常。')
        return data

    cfg = small(root / 'pyvenv.cfg')
    if (os.path.lexists(root / 'conda-meta') or b'include-system-site-packages = false' not in cfg.splitlines()
            or not any(line.startswith(b'version = 3.12.') for line in cfg.splitlines())):
        raise ValueError('独立环境不是 CPython 3.12 venv。')
    site = root / 'lib/python3.12/site-packages'
    digest = hashlib.sha256(('\n'.join(records) + '\n').encode('ascii'))
    digest.update(cfg)
    # Cheap replacement detection on restart. The full wheel hashes and
    # imports were checked at install time, not on the GUI's hot path.
    for path in (root / 'bin/python', site / 'torch/_C.cpython-312-darwin.so',
                 site / 'torchvision/_C.so', site / 'transnetv2_pytorch/transnetv2-pytorch-weights.pth'):
        info = _safe(path).lstat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise ValueError('独立环境文件不完整。')
        digest.update(f'{info.st_size}:{info.st_mtime_ns}\n'.encode('ascii'))
    for record in records:
        filename = record.rsplit('/', 1)[1]
        package, version, _ = filename.split('-', 2)
        if package in ('torch', 'torchvision'):
            wheel = small(site / f'{package}-{version}.dist-info/WHEEL')
            tag = '-'.join(filename[:-4].rsplit('-', 3)[-3:])
            if not tag.endswith('_arm64') or ('Tag: ' + tag).encode('ascii') not in wheel.splitlines():
                raise ValueError('独立环境架构不匹配。')
            digest.update(wheel)
    for name in ('transnetv2_pytorch', 'ffmpeg', 'pandas', 'tqdm'):
        if not _safe(site / name / '__init__.py').is_file():
            raise ValueError('智能镜头切依赖不完整。')
    return b'osx-arm64-cp312:' + digest.hexdigest().encode('ascii') + b'\n'


_PROBE = """
from importlib.metadata import distribution
from pathlib import Path
import sys
for pin in sys.argv[1:]:
    name, version = pin.split('==')
    dist = distribution(name)
    if dist.version != version or not Path(dist.locate_file('')).resolve().is_relative_to(Path(sys.prefix).resolve()):
        sys.exit('运行库版本或路径不符：' + pin)
import torch, torchvision, av, scipy, soundfile, psutil, accelerate
from transformers import AutoModelForImageTextToText, AutoProcessor
"""


def _install_wheels(python, env, files, records, pins):
    boot._stage('install')
    if sys.platform == 'win32' or boot._apple_silicon():
        record = boot._PIP.strip()
        pip = Path(env['TMPDIR']) / files[record].name
        shutil.copyfile(files[record], pip)
        boot._verify(pip, record.split()[0])
        runner = ['-c', 'import sys,runpy; sys.path.insert(0,sys.argv.pop(1)); '
                  'runpy.run_module("pip",run_name="__main__")', pip, '--require-virtualenv']
    else:
        runner = ['-m', 'pip']  # exact conda package in the verified private prefix
    urls = [files[r].as_uri() + '#sha256=' + r.split()[0] for r in records]
    boot._run(python, env, *runner, '--isolated', '--no-cache-dir', '--disable-pip-version-check',
              'install', '--no-index', '--no-deps', '--ignore-installed', '--require-hashes',
              '--only-binary=:all:', '--no-compile', '--quiet', *urls)
    boot._stage('verify')
    boot._run(python, env, '-m', 'pip', '--isolated', '--disable-pip-version-check', 'check')
    probe = _PROBE
    if boot._apple_silicon():
        # The wheel includes the checkpoint; verify it without constructing a model.
        boot._verify(_safe(python.parents[1] / 'lib/python3.12/site-packages/transnetv2_pytorch'
                           / 'transnetv2-pytorch-weights.pth'),
                     'a313d0b3bebfa9a71914b375bfdf918a30b5c3b1e6be51972d35dd8078b442de')
        probe += '\nimport ffmpeg, pandas, tqdm\nfrom transnetv2_pytorch import TransNetV2\n'
    boot._run(python, dict(env, CUDA_VISIBLE_DEVICES=''), '-c', probe, *pins)


def _smart_plan(system):
    # Keep the extension separate from the base prefix on both first install
    # and upgrade. Intel conda's tzdata is not the Python tzdata distribution.
    if system == 'darwin' and boot._apple_silicon():
        return ()
    return (*lock.SMART_SHARED, lock.SMART_PANDAS[system])


def smart_site(home):
    return _safe(home / ('.smart-cut-' + lock.SMART_TREE[sys.platform][:16]))


def _check_tree(site):
    # Never trust a local marker or a wheel's editable RECORD. Reject added
    # modules (including bytecode) as well as changed files and links.
    files = {}
    pending = [_safe(site)]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                path = Path(entry.path)
                if getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise boot.InstallError('verify')
                if stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                elif stat.S_ISREG(info.st_mode) and path.lstat().st_nlink == 1:
                    with path.open('rb') as stream:
                        files[path.relative_to(site).as_posix()] = hashlib.file_digest(stream, 'sha256').digest()
                else:
                    raise boot.InstallError('verify')
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode('utf-8') + b'\0' + files[name])
    if digest.hexdigest() != lock.SMART_TREE[sys.platform]:
        raise boot.InstallError('smart-cut')


def _check_smart_base(home):
    boot._verified_mode(home)
    root = home / '.venv-wemm'
    if sys.platform == 'win32':
        site = root / 'Lib/site-packages'
        with _safe(root / 'pyvenv.cfg').open('rb') as stream:
            cfg = stream.read(65537)
        if (len(cfg) > 65536 or b'include-system-site-packages = false' not in cfg.splitlines()
                or not any(line.startswith(b'version = 3.12.') for line in cfg.splitlines())
                or not _safe(site / 'torch/_C.cp312-win_amd64.pyd').is_file()):
            raise boot.InstallError('verify')
    else:
        site = root / 'lib/python3.12/site-packages'
        if not _safe(root / 'conda-meta/history').is_file():
            raise boot.InstallError('verify')
    if not _safe(site / 'tqdm/__init__.py').is_file():
        raise boot.InstallError('verify')


def smart_python(home):
    _check_smart_base(home)
    _check_tree(smart_site(home))
    return boot._wemm_at(home)


_SMART_PROBE = _PREFIX + """
from importlib.metadata import distribution
site = Path(sys.argv[2]).resolve(strict=True)
sys.path.insert(0, str(site))
for pin in sys.argv[3:]:
    name, version = pin.split('==')
    dist = distribution(name)
    if dist.version != version or Path(dist.locate_file('')).resolve() != site:
        sys.exit('智能镜头切依赖版本或路径不符：' + pin)
import torch, numpy, PIL, tqdm, ffmpeg, pandas, dateutil, tzdata, future
from transnetv2_pytorch import TransNetV2
if numpy.__version__ != '2.2.6' or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
    sys.exit('智能镜头切 CPU 环境校验失败')
"""


def _install_smart(home, tmp, files, records):
    # These pinned wheels contain only importable trees and dist-info, with
    # no .data relocation. Do not install console scripts or process .pth.
    import zipfile
    target = smart_site(home)
    if os.path.lexists(target):
        _check_tree(target)
        site = target
    else:
        site = tmp / 'smart-cut'
        site.mkdir(mode=0o700)
        for record in records:
            private = tmp / files[record].name
            shutil.copyfile(files[record], private)
            boot._verify(private, record.split()[0])
            with zipfile.ZipFile(private) as wheel:
                wheel.extractall(site, (n for n in wheel.namelist() if not n.startswith(('tests/', 'pandas/tests/'))))
        _check_tree(site)
    pins = ['=='.join(r.rsplit('/', 1)[1].split('-', 2)[:2]) for r in records]
    env = dict(_env(tmp), CUDA_VISIBLE_DEVICES='')
    boot._run(boot._wemm_at(home), env, '-c', _SMART_PROBE, home / '.venv-wemm', site, *pins)
    if site != target:
        boot._require_new(target)
        site.rename(target)


def _bundle_dir(home, bundle):
    cache = _safe(Path(bundle).expanduser().absolute() if bundle is not None else home / 'offline')
    boot._outside_workers(home, cache)
    if not boot._apple_silicon() and cache.is_relative_to(smart_site(home)):
        raise ValueError('离线包不能位于智能镜头切依赖目录内。')
    return _safe(cache / (boot._mac_bundle() if sys.platform == 'darwin' else 'wemm-win-amd64'))


def ensure_smart_cut(*, offline, bundle):
    """Complete an already verified x64 worker without modifying its prefix."""
    if sys.platform not in ('win32', 'darwin') or boot._apple_silicon():
        return
    home, _ = _roots()
    with ExitStack() as stack:
        _directory(stack, home, create=False)
        stack.enter_context(_install_lock(home))
        active = boot._active_home(home)
        _directory(stack, active, create=False)
        _check_smart_base(active)
        target = smart_site(active)
        if os.path.lexists(target):
            _check_tree(target)
            return
        offline = offline or boot.offline_requested()
        folder = _bundle_dir(home, bundle)
        _directory(stack, folder, create=not offline)
        records = _smart_plan(sys.platform)
        files = {r: boot._wheel(folder, r, offline) for r in records}
        with tempfile.TemporaryDirectory(dir=active, prefix='.bootstrap-') as tmp:
            _install_smart(active, Path(tmp), files, records)


def install(mode, *, offline, bundle, prepare_only):
    try:
        return _install(mode, offline=offline, bundle=bundle, prepare_only=prepare_only)
    except StartupError as exc:
        raise RuntimeError(str(exc)) from exc


def _install(mode, *, offline, bundle, prepare_only):
    home, root = _roots()
    boot._require_worker_python()
    folder = _bundle_dir(home, bundle)
    if mode == 'cuda' and sys.platform == 'darwin':
        raise ValueError('Mac 不支持 CUDA，请使用 --auto。')
    if not prepare_only:
        boot._require_new(root)
    with ExitStack() as stack:
        _directory(stack, home, create=True)
        if not prepare_only:
            stack.enter_context(_install_lock(home))
            boot._require_new(root)
        _directory(stack, folder, create=not offline)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=home, prefix='.bootstrap-')))
        env = _env(tmp)
        boot._stage('select')
        if mode == 'auto':
            mode = 'cuda' if sys.platform == 'win32' and boot._cuda(env) else 'cpu'
        records, conda, pins = _plan(sys.platform, mode)
        boot._stage('apple' if boot._apple_silicon() else mode)
        smart = _smart_plan(sys.platform)
        all_records = records + ([lock.MICROMAMBA, *conda] if conda else []) + list(smart)
        with ThreadPoolExecutor(max_workers=4) as pool:
            files = dict(zip(all_records, pool.map(lambda r: boot._wheel(folder, r, offline), all_records)))
        if not prepare_only:
            with _worker(root, tmp, env, files, conda) as python:
                _install_wheels(python, env, files, records, pins)
                if smart:
                    _install_smart(home, tmp, files, smart)
    return mode