"""Installer CLI and private status protocol for child installations."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from . import bootstrap as boot
from .media_tools import StartupError


def _child_environment(target_home):
    home = str(target_home or boot.data_root())
    env = {key: os.environ[key] for key in ('SystemRoot', 'WINDIR', 'SystemDrive', 'PROCESSOR_ARCHITECTURE',
                                          'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
                                          'HIGHLIGHT_RUNTIME_ROOT', 'HIGHLIGHT_PORTABLE', 'HIGHLIGHT_WEMM_PYTHON')
           if key in os.environ}
    if target_home is not None:
        env.setdefault('HIGHLIGHT_RUNTIME_ROOT', str(boot.data_root()))
    env.update(HIGHLIGHT_HOME=home, HOME=home, USERPROFILE=home, LANG='C.UTF-8', PATH=os.defpath)
    if sys.platform == 'win32':
        env['PATH'] = str(Path(env['SystemRoot']) / 'System32')
    return env


def _child_result(proc, progress):
    result, reason = None, 'subprocess'
    for line in proc.stdout:
        key = line.strip().decode('ascii', 'replace')
        if key in boot._STAGES:
            progress(boot._STAGES[key])
        elif key in ('done:cpu', 'done:cuda'):
            result = key[5:]
        elif key.startswith('error:') and key[6:] in boot._ERRORS:
            reason = key[6:]
    if proc.wait() or result is None:
        raise boot.InstallError(reason)
    return result


def run_isolated(mode, offline, bundle, progress, *, target_home=None):
    # Never redirect the editor’s own streams, even temporarily.
    package = Path(boot.__file__).resolve().parents[1]
    args = [sys.executable, '-IB', '-X', 'utf8', '-c',
            'import sys; sys.path.insert(0,sys.argv[1]); '
            'from highlight_agent.bootstrap import _installer_main; raise SystemExit(_installer_main())',
            package, mode, '1' if offline else '0', str(Path(bundle).expanduser().absolute()) if bundle else '']
    env = _child_environment(target_home)
    with subprocess.Popen(args, cwd=package, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, close_fds=True, start_new_session=os.name == 'posix',
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
        return _child_result(proc, progress)


def _arguments(argv, source):
    parser = argparse.ArgumentParser(
        description=('可选：从源码新建独立编辑器环境。' if source else
                     '可选：为已安装的编辑器准备独立 AI 运行库，不重装当前环境。') +
                    '不下载 WeMM 和 ViCLIP 权重。Windows 自动选择 CUDA 12.8 / CPU，Linux 选择 CUDA 12.9 / CPU，'
                    'Intel Mac 使用 CPU；Apple Silicon 使用原生 CPython 3.12 安装 CPU / MPS 共用包。', allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    for mode, message in [('auto', '按兼容驱动和可见显卡选择版本；加装显卡后可再次执行'),
                          ('cpu', '使用非 CUDA 包（Apple Silicon 同包支持 MPS；强制 CPU 请在编辑器中选择）'),
                          ('cuda', '指定 CUDA 运行库，Windows 12.8、Linux 12.9，也可使用 CPU'),
                          ('editor-only', '仅编辑器，跳过 AI；已装软件仅准备离线包')]:
        modes.add_argument('--' + mode, dest='mode', action='store_const', const=mode, help=message)
    if not source:
        modes.add_argument('--full', dest='mode', action='store_const', const='full',
                           help='检查已安装的编辑器和 FFmpeg，自动选择设备并装齐独立 AI 运行库')
        modes.add_argument('--repair', dest='mode', action='store_const', const='repair',
                           help='保留原目录，自动选择设备并另建独立运行库；已有校验通过的环境则复用')
    parser.add_argument('--offline', action='store_true', help='仅校验并使用本地依赖，不联网')
    parser.add_argument('--bundle', type=Path, help='依赖包目录，默认在用户数据目录下的 offline')
    parser.add_argument('--prepare-only', action='store_true', help='只准备离线包，不创建环境')
    args = parser.parse_args(argv)
    mode = args.mode or 'auto'
    if mode in ('repair', 'full') and args.prepare_only:
        parser.error(f'--{mode} 不能与 --prepare-only 同用')
    prepare_only = args.prepare_only or (not source and mode == 'editor-only')
    return args, mode, prepare_only


def _probe_editor():
    """Run only in the installed editor, with a clean cwd and no user settings."""
    from importlib import metadata

    dist = metadata.distribution('highlight-agent')
    module = Path(__file__).resolve()
    if (not dist.requires or not module.is_relative_to(Path(sys.prefix).resolve())
            or module != Path(dist.locate_file('highlight_agent/installer_cli.py')).resolve()):
        raise SystemExit(1)
    _exercise_editor()
    print('editor-ok')


def _exercise_editor():
    from . import media_tools
    from .entrypoints import _prepare_data

    try:
        root = _prepare_data()
        with media_tools.media_path(root):
            # External tools are probed inside media_path. Bundled tools are
            # digest-checked there; exercise those exact files, not a PATH fallback.
            if media_tools.editor_payload() is not None:
                folder = Path(os.get_exec_path()[0])
                if folder.parent != root / 'media-tools':
                    raise ValueError
                suffix = '.exe' if sys.platform == 'win32' else ''
                media_tools._probe_tools({name: (folder / (name + suffix), None)
                                          for name in ('ffmpeg', 'ffprobe')})
            # pip check alone misses broken native extensions.
            import av, cv2, fastapi, gradio, httpx, numpy, openai, uvicorn
            from PIL import Image
    except StartupError:
        raise SystemExit(2) from None


def check_editor(python):
    from . import media_tools, native_bundle

    print('正在检查编辑器依赖和 FFmpeg/ffprobe…', flush=True)
    home = native_bundle._safe(boot.data_root())
    media_tools.private_dir(home)
    with tempfile.TemporaryDirectory(dir=home, prefix='.editor-check-') as tmp:
        env = native_bundle._env(Path(tmp))
        env.update(HIGHLIGHT_HOME=str(home), CUDA_VISIBLE_DEVICES='-1',
                   HIGHLIGHT_RUNTIME_ROOT=os.environ.get('HIGHLIGHT_RUNTIME_ROOT', str(home)))
        opts = dict(env=env, cwd=tmp, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, timeout=120)
        try:
            subprocess.run([python, '-IB', '-m', 'pip', '--isolated', 'check'], check=True, **opts)
            probe = subprocess.run([python, '-IB', '-X', 'utf8', '-c',
                                    'from highlight_agent.installer_cli import _probe_editor; _probe_editor()'], **opts)
        except (OSError, subprocess.SubprocessError) as exc:
            raise boot.InstallError('editor') from exc
        if probe.returncode or probe.stdout.splitlines()[-1:] != [b'editor-ok']:
            raise boot.InstallError('media' if probe.returncode == 2 else 'editor')
    print('编辑器依赖和 FFmpeg/ffprobe（H.264、AAC）检查通过。', flush=True)


def _verify_full(mode, *, offline, bundle):
    # A child exit code is not proof that the editor can select the new worker.
    if mode not in ('cpu', 'cuda') or boot.ai_state() != 'ready':
        raise boot.InstallError('incomplete')
    if boot._verified_mode(boot._active_home(boot.data_root())) != mode:
        raise boot.InstallError('verify')
    if boot.transnet_python() is not None:
        return
    if sys.platform == 'win32' or (sys.platform == 'darwin' and not boot._apple_silicon()):
        from . import native_bundle
        print('正在补装智能镜头切依赖…', flush=True)
        native_bundle.ensure_smart_cut(offline=offline, bundle=bundle)
        if boot.transnet_python() is not None:
            return
    raise boot.InstallError('smart-cut')


def _report_success(mode, source, prepare_only):
    if prepare_only:
        print(f'已校验本机依赖包（{mode}）。请连同同版源码保存，重装时指定 --offline 和相同模式。')
    else:
        if source:
            commands = source / '.venv/bin'
            print('启动编辑器：', shlex.quote(str(commands / 'highlight-agent')))
            print('命令行帮助：', shlex.quote(str(commands / 'highlight')), '--help')
        if mode != 'editor-only':
            print(f'{boot.runtime_label(mode)} 运行库已就绪。请重启编辑器，按需在「设置 → 通用 → 本地模型」下载权重。')


def main(argv=None, *, source=None):
    args, mode, prepare_only = _arguments(argv, source)
    try:
        offline = args.offline or boot.offline_requested()
        if mode == 'full':
            import sysconfig
            installed = Path(sysconfig.get_path('purelib')).resolve() / 'highlight_agent/installer_cli.py'
            if Path(__file__).resolve() != installed:
                raise boot.InstallError('editor')
            if os.getenv('HIGHLIGHT_PORTABLE') == '1' or 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
                raise boot.InstallError('external')
            if os.getenv('HIGHLIGHT_AUTO_RUNTIME') == '0':
                raise boot.InstallError('disabled')
            check_editor(sys.executable)
            mode = boot._ensure_ai('auto', offline=offline, bundle=args.bundle, progress=boot._print_stage)
        elif not source and not prepare_only:
            mode = boot._ensure_ai(mode, offline=offline, bundle=args.bundle)
        else:
            mode = boot._install(mode, offline=offline, bundle=args.bundle,
                                 source=source, prepare_only=prepare_only)
        if args.mode == 'full' or (source and not prepare_only and args.mode != 'editor-only'):
            _verify_full(mode, offline=offline, bundle=args.bundle)
    except KeyboardInterrupt:
        print('已取消。', file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, ImportError, StartupError) as exc:
        reason = boot._reason(exc)
        message = boot.error_message(reason)
        if reason == 'worker-abi' and mode == 'repair':
            message = message.replace('--auto', '--repair')
        if source and reason == 'worker-abi' and not prepare_only:
            print('已保留编辑器，未安装 PyTorch。', file=sys.stderr)
        print('安装停止：' + message + '。', file=sys.stderr)
        if args.mode == 'full':
            print('排除问题后，在原环境重试：python -I -m highlight_agent.bootstrap --full', file=sys.stderr)
        elif source and not prepare_only and args.mode != 'editor-only' and reason != 'exists':
            print('若编辑器已安装，可在源码目录重试：.venv/bin/python -I -m highlight_agent.bootstrap',
                  '--' + (args.mode if args.mode in ('cpu', 'cuda') else 'full'), file=sys.stderr)
        return 1
    _report_success(mode, source, prepare_only)
    return 0
