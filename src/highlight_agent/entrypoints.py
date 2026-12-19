"""Installed commands and source launchers share the same startup checks."""
import json
import os
from pathlib import Path
import platform
import runpy
import sys

from .media_tools import StartupError, media_path, private_dir
from .paths import data_root


def _prepare_data() -> Path:
    if sys.platform != 'linux' or platform.machine().lower() not in ('x86_64', 'amd64'):
        raise StartupError('此版本需要 WSL2 或 Linux x86-64。')
    try:
        root = data_root()
        if (root.anchor != '/' or '..' in root.parts or os.pathsep in str(root)
                or any(p.is_symlink() for p in (root, *root.parents))
                or root.is_relative_to(Path(__file__).resolve().parents[1])
                or (sys.prefix != sys.base_prefix and root.is_relative_to(Path(sys.prefix).resolve()))):
            raise StartupError('请将 HIGHLIGHT_HOME 指向安装目录外、不含符号链接和冒号的私有目录。')
        for directory in (root, root / 'assets', root / 'runs'):
            private_dir(directory)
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
        with media_path(_prepare_data()):
            return highlight_cli.main(argv)
    except StartupError as exc:
        message = str(exc)
    except KeyboardInterrupt:
        message = '操作已取消。'
    highlight_cli._write(sys.stderr, json.dumps({'ok': False, 'error': message}, ensure_ascii=False) + '\n')
    return 2


def gui() -> int:
    if sys.argv[1:] in (['-h'], ['--help']):
        print('用法: highlight-agent\n启动本地视频剪辑器：http://127.0.0.1:7860/\n命令行剪辑请用 highlight --help。')
        return 0
    if sys.argv[1:]:
        print('参数无效，请查看 highlight-agent --help。', file=sys.stderr)
        return 2
    try:
        with media_path(_prepare_data()):
            os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
            runpy.run_module('highlight_agent.app', run_name='__main__')
    except StartupError as exc:
        print(f'highlight-agent: {exc}', file=sys.stderr)
        return 2
    return 0