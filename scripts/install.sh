#!/usr/bin/env bash
# 可选的源码开发环境。已使用 pip 安装的用户无需运行。
set -euo pipefail

fail() { printf '安装停止：%s\n' "$*" >&2; exit 1; }

prepare() {
    unset CDPATH VIRTUAL_ENV PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
    # 保留索引、离线 wheel 目录和缓存设置，但不接受外部安装目标。
    # pip 自身的递归标记会让它忽略 --python，不能从调用方继承。
    unset _PIP_RUNNING_IN_SUBPROCESS PIP_PYTHON PIP_TARGET PIP_PREFIX PIP_ROOT PIP_USER
    unset PIP_NO_BINARY PIP_REQUIREMENT PIP_NO_DEPS
    export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ONLY_BINARY=:all:
    if [[ ${HIGHLIGHT_OFFLINE:-} == 1 || ${HF_HUB_OFFLINE:-} == 1 ]]; then
        export PIP_NO_INDEX=1
    fi
    python=${PYTHON:-python3}
    if [[ -z ${PYTHON:-} ]] && ! "$python" -IB -c 'import sys; sys.exit(sys.version_info[:2] < (3, 11))' 2>/dev/null; then
        for alternative in python3.12 python3.11 python3.13 python3.14 python3.15; do
            if command -v "$alternative" >/dev/null; then python=$alternative; break; fi
        done
    fi
    "$python" -IB -c 'import sys, venv; sys.exit(sys.version_info[:2] < (3, 11))' ||
        fail '需要带 venv 的 Python 3.11 或更高版本，可用 PYTHON 指定解释器路径。'
    # 翻译环境仍能剪辑；独立 AI 安装器才需要原生架构。
    if [[ $OSTYPE == darwin* ]] && /usr/bin/arch -arm64 /usr/bin/true 2>/dev/null &&
        ! "$python" -IB -c 'import platform, sys; sys.exit(platform.machine().lower() != "arm64")'; then
        export HIGHLIGHT_AUTO_RUNTIME=0
        printf '%s\n' '当前解释器以兼容模式运行，将只安装编辑器。使用 Apple GPU 请选原生 arm64 Python。' >&2
    fi
    # macOS 的 realpath 不支持 GNU -e；从脚本实际位置定位源码（也支持软链接）。
    repo=$("$python" -IB -c 'from pathlib import Path
import sys
print(Path(sys.argv[1]).resolve(strict=True).parents[1])' "${BASH_SOURCE[0]}")
}

require_new() {
    [[ ! -e $1 && ! -L $1 ]] || fail "$1 已存在，不会覆盖。重装前请先备份并移开。"
}

rollback() {
    # 仅清理本次独占创建的目录；路径被替换时不触碰新目标。
    if [[ $OSTYPE == darwin* ]]; then
        # macOS 没有 /proc；用继承的目录描述符核对设备和 inode，拒绝跟随链接。
        "$python" -IB -c 'import os, shutil, sys
path = sys.argv[1]
if os.path.lexists(path) and os.path.samestat(os.lstat(path), os.fstat(9)):
    shutil.rmtree(path)' "$env_dir"
    elif [[ ! -L $env_dir && $env_dir -ef /proc/self/fd/9 ]]; then
        rm -rf --one-file-system -- "$env_dir"
    fi
}

new_env() {
    env_dir=$1
    env_python=$env_dir/bin/python
    require_new "$env_dir"
    # venv 的入口写入绝对路径，不能先在临时目录安装再搬迁。
    mkdir -m 700 "$env_dir"
    # 系统 Bash 3.2 不支持动态分配文件描述符。
    exec 9<"$env_dir"
    trap rollback EXIT
    "$python" -IB -m venv --without-pip "$env_dir"
    "$env_python" -IB -c 'import os, sys
sys.exit(sys.prefix == sys.base_prefix or not os.path.samefile(sys.prefix, sys.argv[1]))' "$env_dir" ||
        fail '解释器未进入新虚拟环境。'

    if "$env_python" -IB -c 'import ensurepip' 2>/dev/null &&
        "$env_python" -IB -m ensurepip --default-pip; then
        return 0
    fi
    # Debian 精简环境可能没有 ensurepip 或内置 wheel。宿主 pip 只负责引导。
    "$python" -IB -m pip --require-virtualenv --python "$env_python" install --only-binary=:all: pip ||
        fail '引导失败：需要 ensurepip 或支持 --python 的 pip（≥22.3），并能获取 pip wheel。'
}

pip_install() {
    "$env_python" -IB -m pip --require-virtualenv install --only-binary=:all: "$@"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    if [[ ${1:-} == --help ]]; then
        printf '%s\n' '用法：bash scripts/install.sh  在全新 .venv 安装编辑器和 FFmpeg。Linux 和 Apple Silicon 新建 PyTorch 环境需要 CPython 3.12。' \
            '设置 HIGHLIGHT_AUTO_RUNTIME=0 可跳过自动准备。离线安装可用 python install.py --offline。'
        exit 0
    fi
    (( $# == 0 )) || fail '用法：bash scripts/install.sh'
    prepare
    [[ -f $repo/pyproject.toml ]] || fail '仓库缺少 pyproject.toml。'
    new_env "$repo/.venv"
    cd -- "$repo"
    pip_install .
    "$env_python" -IB -m pip check
    "$env_python" -IB -m highlight_agent --help >/dev/null
    "$env_dir/bin/highlight-agent" --help >/dev/null
    "$env_dir/bin/highlight" --help >/dev/null
    trap - EXIT
    # The verified editor is usable independently; never roll it back on
    # runtime failure. The AI installer owns its own locks and rollback.
    exec 9<&-
    "$env_python" -IB -c 'from highlight_agent.bootstrap import prepare_initial_ai, runtime_label, safe_error
try:
    mode = prepare_initial_ai()
except Exception as exc:
    raise SystemExit(safe_error(exc) + "基础剪辑器已保留。")
if mode != "editor-only":
    print("独立 PyTorch " + runtime_label(mode) + " 运行库已就绪。")'
    printf '基础安装完成。直接运行：\n  %q -I -m highlight_agent\n  %q --help\n' \
        "$env_python" "$env_dir/bin/highlight"
fi