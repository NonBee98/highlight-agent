"""Windows source install. Only the new editor is provisional until verified."""
import argparse
from contextlib import ExitStack, contextmanager
import ctypes
from email.parser import BytesHeaderParser
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
import zipfile

from . import bootstrap, native_bundle as native, win_media
from .media_tools import StartupError, media_platform
from .paths import data_root


# Explicit per-package manifests exclude untracked files from offline installers.
_PACKAGE = '''__init__ __main__ ai_bundle app bootstrap clip_notes editor_wheels entrypoints highlight_cli
installer_cli installer_runtime installer_source job_cancellation mac_check manual_physics
media_tools mobile_restore model_fetch model_guide native_bundle native_bundle_lock paths
processing_jobs project_folder runtime_setup update_git update_install update_restart update_service
update_source upload_cache weight_manager weight_win win_media windows_install
workspace_drafts workspace_sessions workspace_store'''
_AGENT = '''__init__ acceleration assessment_runtime config core device_ui hardware_video
internvl_runtime internvl_worker local_models local_visual memory model_devices
native_runtime project_state project_store project_store_windows qwen_runtime qwen_worker
routes seccomp_loader tools trace track_video viclip_runtime viclip_worker wemm_batch
wemm_decisions wemm_devices wemm_inputs wemm_lora wemm_native wemm_pool wemm_runtime wemm_segments
wemm_snapshot wemm_windows_pool wemm_worker'''
_FRONTEND = '''__init__ clip_details clip_gallery clip_review desktop_layout editor_dialog editor_events
editor_layout editor_preferences editor_sessions export_actions frame_actions frame_tools lora_ui
nle_assets nle_base_styles nle_controls nle_files nle_inspector nle_menu nle_pins
nle_playback nle_processing nle_settings nle_shortcuts nle_state nle_timeline
nle_workspace_styles project_actions project_ui provider_settings settings_hub source_actions
timeline_state timeline_updates timeline_view ui_scale update_ui weight_panel_transfer
weight_ui workspace_split workspace_ui'''
_PREPROCESSING = '''__init__ motion prep_actions prep_defaults preprocess preprocess_media preprocess_merge
shot_features shot_merge target_merge'''
_ADVANCED = '''__init__ agent_actions clip_assessment event_focus pipeline_local pipeline_motion
pipeline_wemm scene_actions scene_anchor scene_backend scene_highlight scene_pairs
scene_physics scene_ui shot_tags'''
_ICONS = '''check clapperboard download minus pause play plus redo repeat reset scissors settings
skip-back skip-forward square-plus trash undo x zoom-in zoom-out'''
_PKG = 'src/highlight_agent'
_FILES = {
    '.': ('pyproject.toml', 'requirements.txt', 'requirements-windows.lock', 'README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.txt'),
    _PKG: ('requirements-wemm.txt', *(m + '.py' for m in _PACKAGE.split())),
    _PKG + '/agent': ('cpubone_nano.onnx', *(m + '.py' for m in _AGENT.split())),
    _PKG + '/frontend': tuple(m + '.py' for m in _FRONTEND.split()),
    _PKG + '/preprocessing': tuple(m + '.py' for m in _PREPROCESSING.split()),
    _PKG + '/advanced': tuple(m + '.py' for m in _ADVANCED.split()),
    _PKG + '/assets': ('mobile_graph.bin',),
    _PKG + '/assets/icons': tuple(m + '.svg' for m in _ICONS.split()),
}


def _local(path):
    win_media._local_path(path)
    if ctypes.windll.kernel32.GetDriveTypeW(path.anchor) not in (2, 3):  # removable / fixed
        raise ValueError
    return path


def _copy(src, dst):
    with ExitStack() as pins, dst.open('xb') as out:
        shutil.copyfileobj(win_media._reader(pins, src), out, 1024 * 1024)


# The source installer runs with -S. Accept only the subset used by requirements.txt.
_VERSION = r'[0-9]+(?:\.[0-9]+)*'
_REQUIREMENT = re.compile(
    r'[A-Za-z0-9](?:[A-Za-z0-9_.-]*[A-Za-z0-9])?'
    rf'(?:=={_VERSION}|>={_VERSION},<{_VERSION})'
)
_MARKERS = {
    'python_version < "3.12"',
    'python_version >= "3.12"',
    'sys_platform == "win32" and (platform_machine == "AMD64" or platform_machine == "x86_64" or platform_machine == "amd64")',
    'sys_platform == "linux" and (platform_machine == "x86_64" or platform_machine == "amd64" or platform_machine == "aarch64" or platform_machine == "arm64")',
    'sys_platform == "darwin" and (platform_machine == "x86_64" or platform_machine == "arm64")',
    'sys_platform == "darwin" and platform_machine == "x86_64" and python_version < "3.14"',
    'sys_platform == "darwin" and platform_machine == "x86_64" and python_version >= "3.14"',
    'sys_platform != "darwin" or platform_machine != "x86_64"',
}


def _check_requirements(text):
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        requirement, separator, marker = line.partition(';')
        if not _REQUIREMENT.fullmatch(requirement) or (separator and marker.strip() not in _MARKERS):
            raise ValueError


def _check_lock(text):
    # pip requirements can otherwise contain URLs, nested includes and index options.
    seen = set()
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        pin, sep, hashes = line.partition(' --hash=sha256:')
        name, _, version = pin.partition('==')
        if (not sep or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', name) or name in seen
                or not re.fullmatch(r'[0-9a-f]{64}(?: --hash=sha256:[0-9a-f]{64})*', hashes)):
            raise ValueError
        if name == 'audioop-lts':
            if version != '0.2.2; python_version >= "3.13"':
                raise ValueError
        elif not re.fullmatch(_VERSION, version):
            raise ValueError
        seen.add(name)
    if not {'pip', 'setuptools'} <= seen:
        raise ValueError


def _stage(source, build):
    with ExitStack() as pins:
        for folder, names in _FILES.items():
            win_media.pin_directory(pins, source / folder)
            (build / folder).mkdir(parents=True, exist_ok=True)
            for name in names:
                _copy(source / folder / name, build / folder / name)
    spec = tomllib.loads((build / 'pyproject.toml').read_text('utf-8'))
    backend, project, tools = spec['build-system'], spec['project'], spec['tool']['setuptools']
    if (backend.get('build-backend') != 'setuptools.build_meta' or 'backend-path' in backend
            or project['name'] != 'highlight-agent' or project['dynamic'] != ['dependencies']
            or project['readme'] != 'README.md' or project.get('license') != 'LicenseRef-MITNC-1.0'
            or project['license-files'] != ['LICENSE', 'THIRD_PARTY_NOTICES.txt']
            or tools['dynamic'] != {'dependencies': {'file': ['requirements.txt']}}
            or tools.keys() - {'dynamic', 'package-dir', 'packages', 'include-package-data', 'package-data'}
            or tools['package-dir'] != {'': 'src'} or tools['packages'] != ['highlight_agent', 'highlight_agent.agent',
                                          'highlight_agent.frontend', 'highlight_agent.preprocessing',
                                          'highlight_agent.advanced']
            or tools['package-data'] != {'highlight_agent': ['assets/icons/*.svg', 'assets/mobile_graph.bin', 'agent/cpubone_nano.onnx',
                                                            'requirements-wemm.txt']}
            or len(backend['requires']) != 1 or not re.fullmatch(r'setuptools>=[0-9.]+', backend['requires'][0])):
        raise ValueError
    _check_requirements((build / 'requirements.txt').read_text('utf-8'))
    lock = build / 'requirements-windows.lock'
    _check_lock(lock.read_text('ascii'))
    return lock


def _check_wheel(path):
    # --no-index alone does not block direct references in Requires-Dist.
    # Vendored libraries in pip/setuptools may have nested dist-info of their own.
    with zipfile.ZipFile(path) as wheel:
        metadata, = [n for n in wheel.namelist() if n.count('/') == 1 and n.endswith('.dist-info/METADATA')]
        headers = BytesHeaderParser().parsebytes(wheel.read(metadata))
        if any('@' in req for req in headers.get_all('Requires-Dist', [])):
            raise ValueError


def _feed(cache, tmp, offline):
    if not offline:
        return ['--index-url', 'https://pypi.org/simple']
    folder = cache / 'editor'
    wheels = tmp / 'wheels'
    wheels.mkdir()
    with ExitStack() as pins:
        win_media.pin_directory(pins, folder)
        for path in folder.glob('*.whl'):
            if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.+-]*\.whl', path.name):
                raise ValueError
            local = wheels / path.name
            _copy(path, local)
            _check_wheel(local)
    if not any(wheels.glob('setuptools-*.whl')):
        raise FileNotFoundError
    return ['--no-index', '--find-links', str(wheels)]


@contextmanager
def _owned(path, *, temporary=False):
    if temporary:
        path = Path(tempfile.mkdtemp(dir=path, prefix='.install-'))
    else:
        path.mkdir(mode=0o700)  # exclusive; never inspect or run an existing editor
    original = path.lstat()
    remove = True
    try:
        with ExitStack() as pins:
            win_media._folder(pins, path)
            if not os.path.samestat(original, path.lstat()):
                raise ValueError
            yield path, pins
            remove = temporary
    finally:
        if remove and os.path.lexists(path):
            current = path.lstat()
            if not current.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT and os.path.samestat(original, current):
                shutil.rmtree(path)


def _run(python, env, *args, cwd=None, show=False):
    subprocess.run([str(python), '-IB', '-X', 'utf8', *map(str, args)], check=True,
                   env=env, cwd=cwd or env['TMPDIR'], stdin=subprocess.DEVNULL,
                   stdout=None if show else subprocess.DEVNULL, stderr=None if show else subprocess.DEVNULL)


_IMPORT = '''
import highlight_agent, highlight_agent.bootstrap, highlight_agent.editor_wheels
site = Path(sysconfig.get_path('purelib')).resolve() / 'highlight_agent'
for module, name in [(highlight_agent, '__init__.py'), (highlight_agent.bootstrap, 'bootstrap.py'),
                     (highlight_agent.editor_wheels, 'editor_wheels.py')]:
    if Path(module.__file__).resolve(strict=True) != site / name:
        sys.exit(1)
'''


def _defaults(target, pins, home, runtime):
    # CPython 3.12 reads .pth using the local code page. Never capture an
    # inferred root (or the temporary profile used by pip).
    roots = [('HIGHLIGHT_HOME', home), ('HIGHLIGHT_RUNTIME_ROOT', runtime)]
    lines = [f'import os; os.environ.setdefault({key!r}, {ascii(str(path))})\n'
             for key, path in roots if key in os.environ]
    if lines:
        site = target / 'Lib/site-packages'
        win_media.pin_directory(pins, site)
        file = site / 'highlight_roots.pth'
        with file.open('x', encoding='ascii') as out:
            out.writelines(lines)
        win_media._reader(pins, file)


def _editor(source, target, pins, tmp, env, cache, offline):
    build = tmp / 'source'
    lock = _stage(source, build)
    feed = _feed(cache, tmp, offline)
    _run(sys._base_executable, env, '-S', '-m', 'venv', '--without-pip', '--copies', target)
    python = target / 'Scripts/python.exe'
    win_media._folder(pins, python.parent)
    win_media._reader(pins, python)
    win_media._reader(pins, target / 'pyvenv.cfg')
    prefix = native._prefix(sys.version_info[:2])
    _run(python, env, '-c', prefix, target)
    _run(python, env, '-m', 'ensurepip', '--default-pip')

    def pip(*args, cwd=None):
        _run(python, env, '-m', 'pip', '--isolated', '--require-virtualenv', '--no-input',
             '--disable-pip-version-check', '--no-cache-dir', '--keyring-provider', 'disabled', *args, cwd=cwd)

    binary = '--only-binary=:all:'
    pip('install', binary, *feed, '--require-hashes', '--no-deps', '--upgrade', '-r', lock)
    pip('wheel', binary, '--no-index', '--no-build-isolation', '--no-deps', '--wheel-dir', 'dist', '.', cwd=build)
    wheel, = (build / 'dist').glob('*.whl')
    if not re.fullmatch(r'highlight_agent-[\w.]+-py3-none-any\.whl', wheel.name):
        raise ValueError
    _check_wheel(wheel)
    pip('install', binary, *feed, '--no-deps', wheel)
    pip('check')
    _run(python, env, '-c', prefix + _IMPORT, target)
    return python


def _install(source, args):
    if media_platform() != 'windows':
        raise StartupError('仅支持 Windows x64 CPython 3.12+。')
    if bootstrap._editor_minor() not in (12, 13, 14, 15):  # requirements-windows.lock
        raise bootstrap.InstallError('editor-abi')
    target = _local(source) / '.venv'
    bootstrap._require_new(target)
    home = native._safe(_local(data_root()))
    runtime = native._safe(_local(Path(os.environ.get('HIGHLIGHT_RUNTIME_ROOT', home))))
    cache = args.bundle if args.bundle is not None else home / 'offline'
    if not cache.anchor:
        cache = Path.cwd() / cache
    native._safe(_local(cache))
    bootstrap._outside_workers(home, runtime, cache)
    if any(p.is_relative_to(target) for p in (home, runtime, cache)):
        raise ValueError
    offline = args.offline or bootstrap.offline_requested()
    external = os.getenv('HIGHLIGHT_PORTABLE') == '1' or 'HIGHLIGHT_WEMM_PYTHON' in os.environ
    if external and args.mode in ('cpu', 'cuda'):
        raise bootstrap.InstallError('external')
    mode = 'full' if args.mode == 'auto' else args.mode
    with ExitStack() as stack:
        win_media.pin_directory(stack, source)
        tmp, _ = stack.enter_context(_owned(source, temporary=True))
        env = native._env(tmp)
        env.update(NO_PROXY='*', NETRC=str(tmp / 'no-netrc'), PROCESSOR_ARCHITECTURE='AMD64')
        if not offline:
            env.pop('PIP_NO_INDEX', None)
            env.pop('HF_HUB_OFFLINE', None)
        print('正在安装并校验独立编辑器…', flush=True)
        with _owned(target) as (_, pins):
            python = _editor(source, target, pins, tmp, env, cache, offline)
            _defaults(target, pins, home, runtime)
            # Keep the exact directory, launcher and cfg pinned through bootstrap,
            # but end rollback here: a worker failure leaves a usable editor.
            stack.enter_context(pins.pop_all())
        print(r'启动编辑器：.\.venv\Scripts\highlight-agent.exe', flush=True)
        if mode == 'editor-only':
            print('仅安装编辑器，未修改独立 PyTorch 运行库。')
            return 0
        if external:
            raise bootstrap.InstallError('external')
        if mode == 'full' and os.getenv('HIGHLIGHT_AUTO_RUNTIME') == '0':
            raise bootstrap.InstallError('disabled')
        bootstrap._editor_without_ai(args.mode, required=True)
        env.update(HIGHLIGHT_HOME=str(home), HIGHLIGHT_RUNTIME_ROOT=str(runtime))
        cmd = ['-m', 'highlight_agent.bootstrap', '--' + mode]
        if args.bundle is not None:
            cmd.extend(['--bundle', str(cache)])
        if offline:
            env['HIGHLIGHT_OFFLINE'] = '1'
            cmd.append('--offline')
        try:
            _run(python, env, *cmd, show=True)
        except (OSError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
            if bootstrap.needs_worker_python():
                print('独立运行库未完成，已保留编辑器。请在 CPython 3.12 环境中检查或修复运行库。', file=sys.stderr)
                return 130 if isinstance(exc, KeyboardInterrupt) else 1
            print('独立运行库未完成，已保留可用编辑器。请在源码目录重试：',
                  r'.\.venv\Scripts\python.exe -I -m highlight_agent.bootstrap --' + mode,
                  '--bundle "DIR"' if args.bundle is not None else '', '--offline' if offline else '',
                  '（DIR 替换为原依赖包目录）' if args.bundle is not None else '', file=sys.stderr)
            return 130 if isinstance(exc, KeyboardInterrupt) else 1
    print('编辑器已安装，复用已校验的独立 PyTorch 运行库。' if bootstrap.needs_worker_python()
          else '编辑器和独立 PyTorch 运行库安装完成。')
    return 0


def main(argv=None, *, source):
    parser = argparse.ArgumentParser(description='Windows x64 CPython 3.12+：新建 .venv。新建独立 PyTorch 环境需要 3.12。',
                                     allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    for mode in ('auto', 'cpu', 'cuda', 'editor-only'):
        modes.add_argument('--' + mode, dest='mode', action='store_const', const=mode)
    parser.set_defaults(mode='auto')
    parser.add_argument('--bundle', type=Path, metavar='DIR', help='包含 editor 和 wemm-win-amd64 的本地目录')
    parser.add_argument('--offline', action='store_true', help='只使用本地依赖包')
    args = parser.parse_args(argv)
    try:
        return _install(Path(source), args)
    except KeyboardInterrupt:
        print('已取消安装。', file=sys.stderr)
        return 130
    except FileExistsError:
        print('已有安装目录，未覆盖或执行。请在新解压的源码目录重试。', file=sys.stderr)
    except bootstrap.InstallError as exc:
        if exc.reason == 'worker-abi':
            print('已保留编辑器，未安装 PyTorch。', file=sys.stderr)
        print('安装停止：' + str(exc) + '。', file=sys.stderr)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.SubprocessError,
            StartupError, zipfile.BadZipFile):
        print('安装停止。请检查 Windows x64 Python 3.12+、本地路径、源码和依赖包后重试。', file=sys.stderr)
    return 1
