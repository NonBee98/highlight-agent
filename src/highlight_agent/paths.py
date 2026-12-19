"""安装目录仅放代码和静态资源；用户数据与独立解释器不依赖启动目录。"""
import os
from pathlib import Path


def _absolute(path: Path, name: str) -> Path:
    if not path.is_absolute():
        raise ValueError(f'{name} 必须是绝对路径')
    return path


def data_root() -> Path:
    home = os.environ.get('HIGHLIGHT_HOME')
    if home is not None:
        return _absolute(Path(home), 'HIGHLIGHT_HOME')
    return _absolute(Path.home(), 'HOME') / '.local/share/highlight-agent'


def wemm_python() -> Path:
    # venv 的 bin/python 往往是符号链接，resolve 会丢失独立环境。
    python = os.environ.get('HIGHLIGHT_WEMM_PYTHON')
    if python is not None:
        return _absolute(Path(python), 'HIGHLIGHT_WEMM_PYTHON')
    return data_root() / '.venv-wemm/bin/python'