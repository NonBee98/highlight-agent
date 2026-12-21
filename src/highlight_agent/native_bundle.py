"""Isolated native WeMM/ViCLIP worker. No model or editor downloads."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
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
        raise RuntimeError('需要 Windows x64 或 Intel macOS 13 及以上的 CPython 3.12+。')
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
        raise ValueError('Intel Mac 仅支持 CPU。')
    if system not in ('darwin', 'win32') or mode not in ('cpu', 'cuda'):
        raise ValueError('无效的本地运行库版本。')
    mac = system == 'darwin'
    wheels = lock.SHARED + (lock.MAC if mac else lock.WINDOWS + lock.TORCH[mode])
    records = [line for line in wheels.splitlines() if line]
    conda = lock.CONDA.strip().splitlines() if mac else []
    pins = {}
    for line in records:
        name, version, _ = line.rsplit('/', 1)[1].split('-', 2)
        if name in pins:
            raise ValueError(f'运行库版本重复：{name}')
        pins[name] = version
    if mac:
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
            python = root / ('bin/python' if conda else 'Scripts/python.exe')
            if not python.resolve(strict=True).is_relative_to(root.resolve()):
                raise ValueError('独立解释器路径无效。')
            boot._run(python, env, '-c', _PREFIX, root)
            yield python
            # Publish readiness only after pip check and the isolated import probe.
            if not os.path.samestat(original, root.lstat()):
                raise ValueError('独立环境目录已更换。')
            (root / '.highlight-verified').touch(exist_ok=False)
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
    if sys.platform == 'win32':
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
    boot._run(python, dict(env, CUDA_VISIBLE_DEVICES=''), '-c', _PROBE, *pins)


def install(mode, *, offline, bundle, prepare_only):
    try:
        return _install(mode, offline=offline, bundle=bundle, prepare_only=prepare_only)
    except StartupError as exc:
        raise RuntimeError(str(exc)) from exc


def _install(mode, *, offline, bundle, prepare_only):
    home, root = _roots()
    boot._require_worker_python()
    cache = _safe(Path(bundle).expanduser().absolute() if bundle is not None else home / 'offline')
    folder = _safe(cache / ('wemm-osx-64' if sys.platform == 'darwin' else 'wemm-win-amd64'))
    boot._outside_workers(home, cache)
    if mode == 'cuda' and sys.platform == 'darwin':
        raise ValueError('Intel Mac 仅支持 CPU。')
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
        boot._stage(mode)
        all_records = records + ([lock.MICROMAMBA, *conda] if conda else [])
        with ThreadPoolExecutor(max_workers=4) as pool:
            files = dict(zip(all_records, pool.map(lambda r: boot._wheel(folder, r, offline), all_records)))
        if not prepare_only:
            with _worker(root, tmp, env, files, conda) as python:
                _install_wheels(python, env, files, records, pins)
    return mode
