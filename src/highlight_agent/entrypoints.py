"""Installed commands and source launchers share the same startup checks."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import sys

from .media_tools import StartupError, media_path, private_dir
from .paths import data_root
from .update_restart import running


def _prepare_data() -> Path:
    if sys.version_info[:2] < (3, 11):
        raise StartupError('编辑器需要 Python 3.11 或更高版本。')
    try:
        root = data_root()
        if sys.platform in ('win32', 'darwin'):
            from .native_bundle import _safe
            from .paths import _configured_python
            _safe(Path(os.environ.get('HIGHLIGHT_RUNTIME_ROOT', root)))
            python = _configured_python()  # Check the actual path even when the worker is disabled.
            if 'HIGHLIGHT_WEMM_PYTHON' not in os.environ:
                _safe(python.parent)
                if sys.platform == 'win32':
                    _safe(python)
                elif not python.resolve().is_relative_to(python.parents[1]):
                    raise StartupError('独立解释器指向环境外。外置解释器请设置 HIGHLIGHT_WEMM_PYTHON。')
        if sys.platform == 'win32':
            from .win_media import prepare_data
            prepare_data(root)
            os.environ.setdefault('HIGHLIGHT_RUNTIME_ROOT', str(root))
            return root
        if (root.anchor != '/' or '..' in root.parts or os.pathsep in str(root)
                or any(p.is_symlink() for p in (root, *root.parents))
                or root.is_relative_to(Path(__file__).resolve().parents[1])
                or (sys.prefix != sys.base_prefix and root.is_relative_to(Path(sys.prefix).resolve()))):
            raise StartupError('请将 HIGHLIGHT_HOME 指向安装目录外、不含符号链接和冒号的私有目录。')
        for directory in (root, root / 'assets', root / 'runs'):
            private_dir(directory)
        if sys.platform != 'linux' or 'HIGHLIGHT_WEMM_PYTHON' not in os.environ:
            # Fresh pip installs keep model data and GPU leases under one root.
            # Existing external WSL workers retain their original paths.
            os.environ.setdefault('HIGHLIGHT_RUNTIME_ROOT', str(root))
    except (OSError, ValueError) as exc:
        raise StartupError('无法建立用户数据目录，请检查 HIGHLIGHT_HOME 的绝对路径及写入权限。') from exc
    return root


def cli() -> int:
    from . import highlight_cli

    argv = sys.argv[1:]
    # Help needs neither disk access nor media tools. After --, even --help is a filename.
    for arg in argv:
        if arg == '--':
            break
        if arg in ('-h', '--help'):
            return highlight_cli.main(argv)
    try:
        with running(), media_path(_prepare_data()):
            return highlight_cli.main(argv)
    except StartupError as exc:
        message = str(exc)
    except KeyboardInterrupt:
        message = '操作已取消。'
    highlight_cli._write(sys.stderr, json.dumps({'ok': False, 'error': message}, ensure_ascii=False) + '\n')
    return 2


def gui() -> int:
    if sys.platform == 'win32':
        # Redirected Windows consoles may otherwise reject Chinese diagnostics.
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, 'reconfigure'):
                stream.reconfigure(encoding='utf-8')
    if sys.argv[1:] in (['-h'], ['--help']):
        print('用法: highlight-agent [--port 端口]\n默认地址：http://127.0.0.1:7860/\n命令行剪辑请用 highlight --help。')
        return 0
    port = 7860
    if (len(sys.argv) == 3 and sys.argv[1] == '--port' and sys.argv[2].isascii()
            and sys.argv[2].isdigit() and len(sys.argv[2]) <= 5 and 1024 <= int(sys.argv[2]) <= 65535):
        port = int(sys.argv[2])
    elif sys.argv[1:]:
        print('参数无效，请查看 highlight-agent --help。', file=sys.stderr)
        return 2
    try:
        with running(gui=True) as lease, ExitStack() as stack:
            stack.enter_context(media_path(_prepare_data()))
            os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
            # 只为实际启动的桌面编辑器启用单槽。命令行、导入和自检不创建后台模型。
            if sys.platform == 'win32':
                os.environ.setdefault('HIGHLIGHT_WIN_WARM', '1')
            elif sys.platform == 'darwin':
                os.environ.setdefault('HIGHLIGHT_MAC_WARM', '1')
            if sys.platform in ('win32', 'darwin'):
                os.environ.setdefault('HIGHLIGHT_LOCAL_REUSE', '1')
            # Check optional AI only after the data and media security checks.
            from . import runtime_setup
            runtime_setup.use_console(sys.stderr)
            try:
                try:
                    runtime_setup.start()
                except (ImportError, OSError, RuntimeError, ValueError, StartupError):
                    print('本地 AI 运行库检查失败，仍可手工剪辑。', file=sys.stderr)
                result = runpy.run_module('highlight_agent.app', run_name='__main__', alter_sys=True,
                                          init_globals={'_LISTEN_PORT': port, '_UPDATE_LEASE': lease})
            finally:
                runtime_setup.use_console(None)
            stack.close()  # Restore the original media PATH before starting a fresh interpreter.
            if lease and isinstance(result, dict):
                result['_updates'].finish()
    except StartupError as exc:
        print(f'highlight-agent: {exc}', file=sys.stderr)
        return 2
    return 0