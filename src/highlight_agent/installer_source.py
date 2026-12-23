"""POSIX source editor and Linux worker-pair installation transactions."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import importlib.util
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import tempfile

from . import bootstrap as boot
from .media_tools import StartupError


def editor_records(system):
    if system not in ('darwin', 'linux'):
        raise boot.InstallError('verify')
    minor = boot._editor_minor()
    try:
        lock = boot.editor_wheels.select(boot._MAC if system == 'darwin' else boot._LINUX, minor)
    except ValueError as exc:
        raise boot.InstallError('editor-abi') from exc
    if system == sys.platform == 'linux' and minor == 15 and hasattr(os, 'confstr'):
        try:
            libc = os.confstr('CS_GNU_LIBC_VERSION')
        except (ValueError, OSError):
            libc = None
        version = re.fullmatch(r'glibc (\d+)\.(\d+)(?:\.\d+)?', libc or '')
        if not version or tuple(map(int, version.groups())) < (2, 39):
            raise boot.InstallError('glibc')
    return [line for line in (boot._COMMON + lock).splitlines() if line]


def wheels(cache, system, offline, *, editor):
    records = boot._editor_records(system) if editor else []
    directory = boot._safe(cache / 'editor')
    if not offline:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    pip = boot._wheel(directory, boot._PIP.strip(), offline)
    if not editor:
        return pip, []
    print('正在校验编辑器及构建工具依赖…' if offline else '正在准备并校验编辑器及构建工具依赖…', flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        wheels = list(pool.map(lambda line: boot._wheel(directory, line, offline), records))
    return pip, wheels


def minimal_venv(path):
    # Distributions may ship venv separately. Never copy an activated environment.
    base = Path(sys._base_executable).resolve(strict=True)
    (path / 'pyvenv.cfg').write_text(
        f'home = {base.parent}\ninclude-system-site-packages = false\n'
        f'version = {platform.python_version()}\nexecutable = {base}\n', encoding='utf-8')
    (path / 'bin').mkdir()
    interpreter = f'python{sys.version_info[0]}.{sys.version_info[1]}'
    (path / 'lib' / interpreter / 'site-packages').mkdir(parents=True)
    for name in ('python', 'python3', interpreter):
        (path / 'bin' / name).symlink_to(base)


@contextmanager
def venv(path, env, *, installing=False):
    # Console scripts embed absolute paths. Roll back only the inode we created.
    boot._require_new(boot._safe(path))
    path.mkdir(mode=0o700)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if installing:
            (path / '.installing').touch(exist_ok=False)
        if importlib.util.find_spec('venv') is None:
            boot._minimal_venv(path)
        else:
            boot._run(sys.executable, env, '-m', 'venv', '--without-pip', path)
        python = path / 'bin/python'
        boot._run(python, env, '-c',
                 'import sys, os, sysconfig; from pathlib import Path; '
                 f'sys.exit(sys.version_info[:2] != {sys.version_info[:2]!r} or sys.prefix == sys.base_prefix '
                 'or not os.path.samefile(sys.prefix, sys.argv[1]) '
                 'or not Path(sysconfig.get_path("purelib")).resolve().is_relative_to(Path(sys.argv[1])))', path)
        yield python
    except BaseException:
        if os.path.lexists(path) and os.path.samestat(path.lstat(), os.fstat(fd)):
            shutil.rmtree(path)
        raise
    finally:
        os.close(fd)


def install_wheels(python, env, pip, wheels):
    # Execute pip from the hash-pinned wheel, not from the parent interpreter.
    boot._run(python, env, '-c',
              'import sys, runpy; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module("pip",run_name="__main__")',
              pip, '--require-virtualenv', 'install', '--no-index', '--no-deps',
              '--only-binary=:all:', '--no-compile', '--quiet', *wheels)


def install_editor(source, python, env, pip, wheels):
    # The cache may have changed since download. Recheck before invoking pip.
    pins = {line.rsplit('/', 1)[1]: line.split()[0]
            for line in [boot._PIP.strip(), *boot._editor_records(sys.platform)]}
    if [p.name for p in (pip, *wheels)] != list(pins):
        raise boot.InstallError('verify')
    boot._verify(pip, pins[pip.name])
    files = [p.as_uri() + '#sha256=' + pins[p.name] for p in (pip, *wheels)]
    boot._install_wheels(python, env, pip, ['--require-hashes', *files])
    # Keep build/ and *.egg-info out of the original source tree.
    build = Path(env['TMPDIR']) / 'source'
    build.mkdir()
    for pattern in ('pyproject.toml', 'requirements.txt', 'README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.txt',
                    'src/highlight_agent/*.py', 'src/highlight_agent/agent/*.py', 'src/highlight_agent/agent/cpubone_nano.onnx',
                    'src/highlight_agent/frontend/*.py', 'src/highlight_agent/preprocessing/*.py',
                    'src/highlight_agent/advanced/*.py',
                    'src/highlight_agent/assets/icons/*.svg', 'src/highlight_agent/assets/mobile_graph.bin',
                    'src/highlight_agent/requirements*.txt', 'requirements-wemm.txt'):
        for src in source.glob(pattern):
            dest = build / src.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(boot._safe(src), dest)
    boot._run(python, env, '-m', 'pip', '--require-virtualenv', 'wheel', '--no-index',
              '--no-build-isolation', '--no-deps', '--quiet', '--wheel-dir', 'dist', '.', cwd=build)
    wheel, = (build / 'dist').glob('highlight_agent-*.whl')
    boot._install_wheels(python, env, pip, [wheel])
    from .installer_cli import check_editor
    check_editor(python)


def defaults(python, home, runtime_root, *, worker=False):
    # ASCII only: .pth files on CPython 3.12 are read in the locale encoding.
    interpreter = 'python3.12' if worker else f'python{sys.version_info[0]}.{sys.version_info[1]}'
    site = python.parents[1] / 'lib' / interpreter / 'site-packages'
    with (site / 'highlight_roots.pth').open('x', encoding='ascii') as out:
        for key, path in [('HIGHLIGHT_HOME', home), ('HIGHLIGHT_RUNTIME_ROOT', runtime_root)]:
            if (key == 'HIGHLIGHT_RUNTIME_ROOT' and 'HIGHLIGHT_WEMM_PYTHON' in os.environ
                    and key not in os.environ):
                continue
            print(f'import os; os.environ.setdefault({key!r}, {ascii(str(path))})', file=out)


def prepare_initial_ai(mode='auto', *, offline=False, bundle=None, prepare_only=False, required=False):
    """Prepare or reuse a worker after the editor has committed independently."""
    external = os.getenv('HIGHLIGHT_PORTABLE') == '1' or 'HIGHLIGHT_WEMM_PYTHON' in os.environ
    explicit = mode in ('cpu', 'cuda', 'repair')
    if external and (required or explicit):
        raise boot.InstallError('external')
    if required and mode == 'auto' and os.getenv('HIGHLIGHT_AUTO_RUNTIME') == '0':
        raise boot.InstallError('disabled')
    if required or explicit:
        offline = offline or boot.offline_requested()
    if (mode == 'editor-only' or external
            or (mode == 'auto' and os.getenv('HIGHLIGHT_AUTO_RUNTIME') == '0')
            or (boot.offline_requested() and not offline)):
        print('已跳过自动准备 PyTorch，未修改独立环境。')
        return 'editor-only'
    if prepare_only:
        return boot._install(mode, offline=offline, bundle=bundle, prepare_only=True)
    os.environ.setdefault('HIGHLIGHT_RUNTIME_ROOT', str(boot.data_root()))
    if required:
        return boot._ensure_ai(mode, offline=offline, bundle=bundle, progress=boot._print_stage)
    if boot._editor_without_ai(mode):
        return 'editor-only'
    if mode == 'repair' or not boot.can_install_ai():
        state = boot.ai_state()
        if mode != 'auto' or state in ('ready', 'legacy'):
            return boot._ensure_ai(mode, offline=offline, bundle=bundle, progress=boot._print_stage)
        print((boot.error_message(state) if state in boot._ERRORS else '未修改独立 PyTorch 环境') + '。')
        return 'editor-only'
    return boot.install_ai(mode, offline=offline, bundle=bundle, progress=boot._print_stage)


class _InstallPaths:
    def __init__(self, source, bundle):
        self.home = boot._safe(boot.data_root())
        self.runtime = boot._safe(Path(os.environ.get('HIGHLIGHT_RUNTIME_ROOT', self.home)))
        cache = Path(bundle).expanduser().absolute() if bundle is not None else self.home / 'offline'
        self.cache = boot._safe(cache)
        boot._outside_workers(self.home, self.runtime, self.cache)
        self.source = source
        self.worker = self.home / '.venv-wemm'
        self.editor = source / '.venv' if source else self.home / '.venv-transnet'

    def check_targets(self, ai, offline, prepare_only):
        if not prepare_only:
            for target in ((self.editor, self.worker) if ai else (self.editor,)):
                boot._require_new(target)
                if any(p.is_relative_to(target) for p in (self.home, self.runtime, self.cache)):
                    raise ValueError('数据、运行库和离线包不能位于虚拟环境内。')
        if offline and not self.cache.is_dir():
            raise FileNotFoundError(f'离线包目录不存在：{self.cache}，未联网。')
        from .media_tools import private_dir
        try:
            private_dir(self.home)
        except StartupError as exc:
            raise RuntimeError(str(exc)) from exc


def _install_editor_first(paths, system, mode, offline, prepare_only):
    # AI failure must not roll back an already usable editor.
    boot._install('editor-only', offline=offline, bundle=paths.cache, source=paths.source,
                  prepare_only=prepare_only)
    if prepare_only and mode == 'auto' and boot.needs_worker_python():
        print('仅准备了编辑器离线包。准备 AI 离线包请用 CPython 3.12。')
        return 'editor-only'
    if (prepare_only and system == 'darwin' and offline and mode == 'auto'
            and not (paths.cache / boot._mac_bundle()).is_dir()):
        print('离线包仅含编辑器，已跳过 PyTorch。')
        return 'editor-only'
    return boot.prepare_initial_ai(mode, offline=offline, bundle=paths.cache,
                                   prepare_only=prepare_only, required=not prepare_only)


def _install_worker_pair(paths, stack, backend, mode, env, pip, editor):
    boot._stage('install')
    worker = stack.enter_context(boot._venv(paths.worker, env, installing=True))
    created = [(path, path.lstat()) for path in (paths.editor, paths.worker)]
    boot._defaults(worker, paths.home, paths.runtime, worker=True)
    backend.install(mode=mode, cache=paths.cache, pip=pip, env=env, editor=editor,
                    worker=worker, runtime_root=paths.runtime)
    boot._stage('verify')
    probe_env = dict(env, CUDA_VISIBLE_DEVICES='', TORCH_COMPILE_DISABLE='1',
                     TORCH_DEVICE_BACKEND_AUTOLOAD='0', HF_HUB_DISABLE_TELEMETRY='1')
    boot._run(editor, probe_env, '-c', 'import torch, ffmpeg, numpy, tqdm, transnetv2_pytorch')
    boot._run(worker, probe_env, '-c',
              'import torch, torchvision, av, scipy, soundfile, psutil, accelerate; '
              'from transformers import AutoModelForImageTextToText, AutoProcessor')
    if not all(os.path.samestat(info, path.lstat()) for path, info in created):
        raise ValueError('独立环境目录已更换。')
    (paths.worker / '.highlight-verified').touch(exist_ok=False)
    (paths.editor / '.installing').unlink()
    (paths.worker / '.installing').unlink()


def install(mode, *, offline, bundle, source, prepare_only):
    system = boot._platform(editor=bool(source) or mode == 'editor-only')
    if system == 'darwin' and (mode == 'cuda' or (not source and not prepare_only)):
        raise RuntimeError('Mac 不支持 CUDA，请使用 --auto。')
    paths = _InstallPaths(source, bundle)
    if source and mode != 'editor-only':
        return _install_editor_first(paths, system, mode, offline, prepare_only)

    ai = mode != 'editor-only'
    if ai:
        if os.getenv('HIGHLIGHT_PORTABLE') == '1' or 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
            raise RuntimeError('便携版或外置解释器模式下不安装独立运行库。')
        from . import ai_bundle as backend
    paths.check_targets(ai, offline, prepare_only)
    with tempfile.TemporaryDirectory(dir=paths.home, prefix='.bootstrap-') as scratch, ExitStack() as stack:
        if ai and not prepare_only:
            stack.enter_context(boot._ai_lock(paths.home))
            boot._require_new(paths.editor)
            boot._require_new(paths.worker)
        env = boot._env(Path(scratch), offline)
        if ai:
            boot._stage('select')
        pip, packages = boot._wheels(paths.cache, system, offline, editor=bool(source or prepare_only))
        if ai:
            if mode == 'auto':
                mode = 'cuda' if boot._cuda(env) else 'cpu'
            boot._stage(mode)
            result = backend.prepare(mode=mode, cache=paths.cache, offline=offline, pip=pip, env=env)
            if result != mode:
                raise RuntimeError('AI 运行库模式与所选安装模式不符。')
        if prepare_only:
            return mode
        editor = stack.enter_context(boot._venv(paths.editor, env, installing=ai))
        if source:
            boot._install_editor(source, editor, env, pip, packages)
        boot._defaults(editor, paths.home, paths.runtime, worker=ai)
        if ai:
            _install_worker_pair(paths, stack, backend, mode, env, pip, editor)
    return mode
