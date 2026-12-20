"""安装目录仅放代码和静态资源；用户数据与独立解释器不依赖启动目录。"""
import os
from pathlib import Path
import sys


def _absolute(path: Path, name: str) -> Path:
    if not path.is_absolute():
        raise ValueError(f'{name} 必须是绝对路径')
    return path


def data_root() -> Path:
    home = os.environ.get('HIGHLIGHT_HOME')
    if home is not None:
        return _absolute(Path(home), 'HIGHLIGHT_HOME')
    if sys.platform == 'win32':
        local = os.environ.get('LOCALAPPDATA')
        base = Path(local) if local is not None else Path.home() / 'AppData' / 'Local'
        return _absolute(base, 'LOCALAPPDATA') / 'highlight-agent'
    base = _absolute(Path.home(), 'HOME')
    if sys.platform == 'darwin':
        return base / 'Library/Application Support/highlight-agent'
    return base / '.local/share/highlight-agent'


def _wemm_at(home: Path) -> Path:
    return home / '.venv-wemm' / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')


def _configured_python() -> Path:
    # venv 的 bin/python 往往是符号链接，resolve 会丢失独立环境。
    python = os.environ.get('HIGHLIGHT_WEMM_PYTHON')
    if python is not None:
        return _absolute(Path(python), 'HIGHLIGHT_WEMM_PYTHON')
    from .bootstrap import _active_home
    return _wemm_at(_active_home(data_root()))


def wemm_python() -> Path:
    python = _configured_python()
    if (sys.platform in ('win32', 'darwin') and 'HIGHLIGHT_WEMM_PYTHON' not in os.environ
            and os.getenv('HIGHLIGHT_PORTABLE') != '1'):
        root = python.parents[1]
        if root.is_dir() and root.parent == data_root():
            # Both clients cache the path at import, including for prefetch
            # before a job checks setup. A directory fails their is_file()
            # gate and cannot launch an unverified interpreter. Leave a
            # missing environment selectable for a first install in the UI.
            from .bootstrap import InstallError, _verified_mode
            try:
                _verified_mode(root.parent)
            except InstallError:
                return root
    return python