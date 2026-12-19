#!/usr/bin/env bash
set -euo pipefail
script=$(realpath -e -- "${BASH_SOURCE[0]}")
source "${script%/*}/install.sh"

# 只查询驱动和可见设备属性，不创建推理上下文、不固定卡号。驱动会处理设备掩码。
supports_cuda() {
    case ${CUDA_VISIBLE_DEVICES-unset} in ''|-1) return 1 ;; esac
    CUDA_CACHE_DISABLE=1 timeout -k 2s 8s "$python" -IB - <<'PY'
from ctypes import CDLL, byref, c_int
from pathlib import Path
import sys

try:
    wsl = Path('/usr/lib/wsl/lib/libcuda.so.1')
    cuda = CDLL(str(wsl) if wsl.is_file() else 'libcuda.so.1')
    driver, count = c_int(), c_int()
    if (cuda.cuInit(0) or cuda.cuDriverGetVersion(byref(driver)) or driver.value < 12090
            or cuda.cuDeviceGetCount(byref(count))):
        sys.exit(1)
    # 原生 BF16 需要计算能力 8.0 及以上。任一可见卡满足即可，运行时由界面选卡。
    compute_capability_major = 75  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
    for ordinal in range(count.value):
        device, major = c_int(), c_int()
        if (not cuda.cuDeviceGet(byref(device), ordinal)
                and not cuda.cuDeviceGetAttribute(byref(major), compute_capability_major, device)
                and major.value >= 8):
            sys.exit(0)
except (OSError, AttributeError):
    pass
sys.exit(1)
PY
}

# 先检查目录和已有快照，避免下载数 GB 后才发现冲突。复用界面的完整哈希校验，
# 不导入 torch 或模型，不调用下载接口。新 vendor 只在整个环境通过检查后发布。
viclip() {
    "$1" -IB - "$repo" "${@:2}" <<'PY'
import ctypes
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event

repo, home = map(Path, sys.argv[1:3])
sys.path.insert(0, str(repo / 'src'))
from highlight_agent import weight_manager as wm

runtime = wm._ROOTS['viclip']
if home.is_relative_to(repo / '.venv') or home.is_relative_to(runtime):
    sys.exit('HIGHLIGHT_HOME 不能位于基础环境或 ViCLIP 运行库内。')

def setup():
    if sys.argv[3] == 'preflight':
        ctypes.CDLL('libseccomp.so.2')
        with wm._directory(home, create=True):
            pass
    else:
        for pin in sys.argv[4:]:
            package, expected = pin.split('==')
            if version(package) != expected:
                sys.exit(f'运行库版本不符：需要 {pin}。')

    with wm._directory(runtime, create=True) as fd:
        if 'vendor' in os.listdir(fd):
            with wm._directory(runtime / 'vendor') as existing:
                if os.listdir(existing):
                    wm._vendor(runtime, Event())
                    if sys.argv[3] == 'install':
                        print('已有 ViCLIP vendor 校验通过，未修改。')
                    return  # 非空时只读校验，绝不混装或覆盖。
        if sys.argv[3] == 'preflight':
            return
        with tempfile.TemporaryDirectory(prefix='.viclip-', dir=runtime) as tmp:
            staged = Path(tmp) / 'vendor'
            subprocess.run([sys.executable, '-IB', '-m', 'pip', '--require-virtualenv',
                            'install', '--only-binary=:all:', '--no-deps', '--no-compile',
                            '--target', str(staged), 'einops==0.8.1', 'timm==1.0.22'], check=True)
            wm._vendor(Path(tmp), Event())
            # 同一文件系统原子提交；即使此时有人填入 vendor，rename 也会拒绝替换。
            os.rename(staged, 'vendor', dst_dir_fd=fd)

try:
    setup()
except (wm.WeightError, OSError, subprocess.CalledProcessError) as exc:
    sys.exit(f'ViCLIP 运行库安装停止：{exc}')
PY
}

install_ai() {
    local home index mode=--auto
    local -a pins
    local usage='用法：bash scripts/install-ai.sh [--auto | --cpu | --cuda]'
    local switch='切换后端不混装：请先备份并移开 .venv-wemm 再重建，或为新环境指定另一个 HIGHLIGHT_HOME。'
    (( $# <= 1 )) || fail "$usage"
    if (( $# )); then mode=$1; fi
    case $mode in
        --auto|--cpu|--cuda) ;;
        --help|-h)
            printf '%s\n' "$usage" '默认 --auto：有支持 CUDA 12.9 和原生 BF16 的可见 NVIDIA 显卡时优先装 CUDA 版，否则装 CPU 版。' \
                '--cpu 或 --cuda 跳过检测，指定运行库；不改变模型，具体使用哪张卡由界面选择。' \
                '环境：${HIGHLIGHT_HOME:-$HOME/.local/share/highlight-agent}/.venv-wemm' \
                '仅在缺失或为空时安装 /mnt/e/cache/highlight_viclip_runtime/vendor。' "$switch"
            return 0 ;;
        *) fail "$usage" ;;
    esac
    printf '%s\n' '仅安装 WeMM / ViCLIP 运行库，不下载权重、不上传素材、不更换模型。选卡请在界面设置。' \
        '需要 x86-64 WSL2、可写的 E 盘和 libseccomp.so.2。' "$switch"
    prepare
    home=${HIGHLIGHT_HOME:-${HOME:?请设置 HOME 或 HIGHLIGHT_HOME}/.local/share/highlight-agent}
    [[ $home == /* ]] || fail '请用绝对路径指定 HIGHLIGHT_HOME。'
    [[ -f $repo/requirements-wemm.txt ]] || fail '仓库缺少 requirements-wemm.txt。'
    require_new "$home/.venv-wemm"
    viclip "$python" "$home" preflight
    if [[ $mode == --auto ]]; then
        if supports_cuda; then
            printf '%s\n' '自动检测到兼容的 NVIDIA 显卡，优先安装 CUDA 版。'
            mode=--cuda
        else
            printf '%s\n' '未检测到兼容的可见 NVIDIA 显卡或检测失败，安装 CPU 版。可用 --cuda 覆盖。'
            mode=--cpu
        fi
    fi
    if [[ $mode == --cuda ]]; then
        index=https://download.pytorch.org/whl/cu129
        pins=(torch==2.10.0+cu129 torchvision==0.25.0+cu129)
        printf '%s\n' 'CUDA 版需要支持 CUDA 12.9 的 WSL NVIDIA 驱动，WeMM 还需要支持 BF16 的 GPU。'
    else
        index=https://download.pytorch.org/whl/cpu
        pins=(torch==2.10.0+cpu torchvision==0.25.0+cpu)
        printf '%s\n' 'CPU 版无需 NVIDIA 显卡或驱动。'
    fi
    new_env "$home/.venv-wemm"
    # PyTorch 只从所选官方索引获取。第二次解析仍锁定本地版本标签，避免换成 PyPI 的 GPU 包。
    (
        unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_CONSTRAINT
        pip_install --index-url "$index" "${pins[@]}"
    )
    pip_install -r "$repo/requirements-wemm.txt" "${pins[@]}"
    "$env_python" -IB -m pip check
    viclip "$env_python" "$home" install "${pins[@]}"
    trap - EXIT
    printf '独立运行库安装完成：%s\n请在「设置 → 通用 → 本地模型」自行安装所需权重。\n' "$env_dir"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then install_ai "$@"; fi