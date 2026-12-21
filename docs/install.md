# 安装与升级

[返回首页](../README.md) · [时间轴](editing.md) · [命令行](cli.md)

编辑器需要 64 位 CPython 3.12 或更高版本。Windows 和 Linux 支持 x86-64。Intel Mac 需 macOS 13+；[M 系列 Mac（含 M5）](apple-silicon.md)需 macOS 15+ 和原生 arm64 Python。已用 M5 验证 VideoToolbox 和 WeMM 的 MPS 推理；其他芯片及配置需本机确认。

## 用 pip 安装或升级

M5 请先按 [Mac 指南](apple-silicon.md)创建或检查独立的 Python 3.12 环境。其他平台在要使用的 Python 环境中运行。pip 从 GitHub 获取 `main` 源码，只安装编辑器和 FFmpeg，不需要 Git 或手动解压。更新前先保存项目，回到终端按 `Ctrl+C` 停止编辑器，在原环境重跑同一条命令：

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip
```

安装成功后，用同一个 Python 启动：

```sh
python -m highlight_agent
```

打开 <http://127.0.0.1:7860/>。端口被占用时，在启动命令末尾加 `--port 7861`，改用 <http://127.0.0.1:7861/>。ViCLIP 和 WeMM 还需要[本地 AI 运行库](#pytorch-和显卡)。

**M5**：使用 Mac 指南创建的环境时，下文的 `python` 用 `~/.highlight-m5/bin/python -I` 替代，启动用 `~/.highlight-m5/bin/python -I -m highlight_agent`，避免 PATH 指向旧的 Intel 版。沿用原生 `~/.highlight-mac` 时，将上述路径中的 `.highlight-m5` 换成 `.highlight-mac`。已有 1.4.1 或预览版请看 [Mac 升级步骤](apple-silicon.md#安装或升级并启动)。

如果用过 `install.py`，先按下表激活原 `.venv`，再执行上面的更新命令。不要从 PyPI 按同名项目安装。

### 还没有独立环境

Windows、Linux 和 Intel Mac 建议使用 64 位 CPython 3.12，方便后续安装本地 AI。选一个空的工作目录，确认没有名为 `.venv` 的文件或目录，再运行 `python -m venv .venv`（也可用 `py -3.12` 或 `python3.12` 替代 `python`）。按下表激活后回到上面的安装步骤。已有兼容的虚拟环境或 Conda 环境可直接激活使用，无需删除旧环境。

| 系统 | 激活环境 | 不激活，直接启动 |
| --- | --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` | `.\.venv\Scripts\python.exe -I -m highlight_agent` |
| Linux、macOS | `source .venv/bin/activate` | `.venv/bin/python -I -m highlight_agent` |

## 从源码安装

已有源码、希望按锁定版本创建独立环境时，在有 `install.py` 的那一层运行（与上面的 pip 安装二选一，不要先创建 `.venv`）：

```sh
python install.py
```

安装器用当前 Python 在源码目录创建 `.venv`，装入编辑器和 FFmpeg。只做剪辑、预览和导出可以用 `python install.py --editor-only`。

默认还会检查用户数据目录里的独立 AI 环境。Windows、Linux 和 Apple Silicon 新建这个环境需要 CPython 3.12；用更新的 Python 时会复用已通过校验的环境，没有就只安装编辑器。[补装 AI](#pytorch-和显卡)不用重装原编辑器。Intel Mac 的独立环境自带解释器。

`install.py` 随附标准 CPython 3.12–3.15 的编辑器安装锁。Linux 的 3.15 锁中，orjson 需要 glibc 2.39 或更高版本。当前 Python 没有对应锁时，请用[上面的 pip 命令](#用-pip-安装或升级)查找兼容的预编译包。

`.venv` 已存在时安装器会停止。已有虚拟环境且想安装手头的源码，可在源码根目录运行 `python -m pip install --upgrade --only-binary=:all: .`。pip 会沿用兼容的依赖。FFmpeg 工具包与内置校验值配套，不要单独升级。

### Mac 找不到 av 或 OpenCV

如果 pip 只列出很老的 `av` 版本，先核对系统版本和当前解释器：

```sh
SYSTEM_VERSION_COMPAT=0 /usr/bin/sw_vers -productVersion
python -V
python -m pip debug --verbose 2>/dev/null | grep -m1 macosx_
```

系统已经达到要求（Intel Mac 13+，M 系列 15+），但 pip 仍显示 `macosx_10_16` 时，换用能识别真实系统版本且与机器架构一致的 Python 3.12+ 环境。不要伪造平台标签。系统和解释器都符合要求、镜像缺包时，可在本次安装中指定官方源：

```sh
SYSTEM_VERSION_COMPAT=0 python -m pip --isolated install --upgrade --index-url https://pypi.org/simple --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip
```

如果第一条安装命令失败，先处理第一处错误。此时 `No module named highlight_agent` 或 `command not found` 通常是安装没完成。

## PyTorch 和显卡

通过 pip 安装的编辑器不含 PyTorch 或模型权重。关闭编辑器后按平台操作。M5 用 `~/.highlight-m5/bin/python -I -m highlight_agent.bootstrap --auto`，详见 [Mac 自检步骤](apple-silicon.md#另装本地-ai可选)。

- **Windows / Linux / Apple Silicon，编辑器使用 CPython 3.12**，或 **Intel Mac，编辑器使用任意受支持版本**：在编辑器环境运行 `python -m highlight_agent.bootstrap --auto`。
- **Windows / Linux / Apple Silicon，编辑器使用 Python 3.13 或更新版本**：受管 AI 依赖使用 `cp312-cp312` 二进制包。已有通过校验的运行库可直接复用。需要新建时，另建并激活一个 64 位 CPython 3.12 虚拟环境，依次执行以下两行。不要替换原编辑器的 Python。

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip
python -m highlight_agent.bootstrap --auto
```

两个环境使用同一用户和数据目录。如果自定义了 `HIGHLIGHT_HOME` 或 `HIGHLIGHT_RUNTIME_ROOT`，请保持两边一致。等运行库校验通过后，保留基础 Python 3.12，切回原编辑器环境启动。以后需要新建、修复或升级运行库，也在上述准备 AI 的环境里操作。

Windows 和 Linux 上，安装器检查可见的 NVIDIA 显卡、驱动和 BF16 支持，再选择 CUDA 或 CPU 版。Intel Mac 上两款模型用 CPU。Apple Silicon 使用同一套 PyTorch 运行库提供 MPS 和 CPU 推理，设备在运行任务时选择。视频能用硬件编码，不代表模型也能用显卡。

- **换显卡**：装好驱动，关闭编辑器，在准备 AI 的 3.12 环境再执行 `python -m highlight_agent.bootstrap --auto`。升级成功后保留原 CPU 环境。在「设置 → 通用 → 加速设备」选「自动」。
- **显卡临时不可用**：自动模式可用 CPU 运行原模型。指定某张卡时不会擅自换卡。
- **从旧版本升级**：旧安装有时缺少校验标记。`--auto` 能识别旧版安装结构时会另建环境，先用已有依赖缓存，校验通过才切换。原目录不动。
- **另一个安装任务正在运行**：等它结束，不要删锁文件。

### 编辑器能打开，但 AI 组件没装好

`Successfully installed highlight-agent` 只说明编辑器已安装。看到「未覆盖」「缺少校验标记」或「未完成安装」时，先确认没有其他安装任务。关闭编辑器，在上面准备 AI 的环境里运行：

```sh
python -m highlight_agent.bootstrap --repair
```

修复命令只用于已安装的包。它保留原目录，已有可用的受管环境时直接复用。完成后重新打开编辑器。不要手动创建校验标记，也不要把 PyTorch 装进剪辑器环境来代替独立运行库。

## 浏览器能下载模型，编辑器却连不上

模型由本机 Python 下载。浏览器插件、系统代理和 VPN 隧道可能走不同的线路。先看右侧日志：如果提示的是运行库未就绪，先修复 PyTorch；如果是连接超时，再检查下载线路。

**切换来源。** ViCLIP 和 WeMM 默认先从 Hugging Face 下载，连接失败时可自动改用魔搭。两个来源使用同一份文件大小和 SHA-256 清单。MobileNet 仍从 PyTorch 官网下载。

已知 Hugging Face 不可用时，可以在启动前直接指定魔搭。下面任选一种，只影响这次设置所在的进程或终端。

```sh
HIGHLIGHT_MODEL_SOURCE=modelscope python -m highlight_agent
```

```powershell
$env:HIGHLIGHT_MODEL_SOURCE = 'modelscope'
python -m highlight_agent
```

可选值为 `auto`、`huggingface`、`modelscope`。固定来源后只访问所选平台。`highlight weights` 也接受这个环境变量。

**使用本机代理。** 在 Mac 或 Windows 的「设置 → 通用」勾选「模型下载使用系统代理」，重新点下载。这里只支持本机的 HTTP 代理或混合端口，代理要支持 CONNECT。仅浏览器插件、远程代理、需要认证的代理、PAC 和纯 SOCKS 端口不适用。使用系统隧道时通常不必勾选。

没有设置系统代理，或在 Linux 上使用本机代理时，可在启动前设置 `HIGHLIGHT_MODEL_PROXY_PORT`。只填代理软件显示的本机 HTTP 端口号，不填网址、账号或密码。它优先于界面选项。此设置只管模型文件，不影响 pip、PyTorch 安装和云端调用。

**手动下载。** 打开「通用 → 本地模型 → 保存位置与手动下载」，按[文件放置说明](editing.md)操作。也可以从魔搭的 [ViCLIP](https://modelscope.cn/models/Shanghai_AI_Laboratory/ViCLIP-B-16-hf) 或 [WeMM](https://modelscope.cn/models/WeChat-Vision/WeMM-Video-2B) 下载。校验不符时不要跳过检查。

## 数据目录和离线使用

| 系统 | 默认数据目录 |
| --- | --- |
| Windows | `%LOCALAPPDATA%\highlight-agent` |
| macOS | `~/Library/Application Support/highlight-agent` |
| Linux | `~/.local/share/highlight-agent` |

`HIGHLIGHT_HOME` 可指定其他可写的绝对路径。`HIGHLIGHT_RUNTIME_ROOT` 可单独指定模型目录。使用外置解释器时设置 `HIGHLIGHT_WEMM_PYTHON`，内置安装器不会改写它。项目另存到自己选择的文件夹，备份时保留 `.hproj` 和 `project_media/`。

先在有网络时装好运行库、下载需要的模型，再设置 `HIGHLIGHT_OFFLINE=1` 或 `HF_HUB_OFFLINE=1` 禁止自动下载。离线剪辑请使用本地模型，不要主动点下载或选择云端服务。只有明确设置 `HIGHLIGHT_AUTO_RUNTIME=1` 才会在启动编辑器时尝试补装缺失的运行库。

离线重装请使用同一系统、CPU 架构和 Python 小版本，Intel 与 Apple Silicon 依赖包不能混用。以下 CPU 全量安装示例适用于 Linux（CPython 3.12）或 Intel Mac。仅装编辑器时，把两条命令中的 `--cpu` 都换成 `--editor-only`。联网时在源码目录准备依赖：

```sh
python install.py --cpu --prepare-only --bundle ./offline
```

把 `offline/` 和同一份源码放在目标电脑的全新目录，再运行：

```sh
python install.py --cpu --offline --bundle ./offline
```

Windows x64 先用目标编辑器的 Python 运行 `python -m pip download --only-binary=:all: --require-hashes -r requirements-windows.lock -d offline/editor`。仅装编辑器时使用 `python install.py --editor-only --offline --bundle ./offline`。全量安装另需 `wemm-win-amd64/`：用已安装本项目的 CPython 3.12 执行 `python -m highlight_agent.bootstrap --cpu --prepare-only --bundle ./offline`，再用 3.12 执行上面的离线重装命令。CPU 和 CUDA 依赖不能混用。依赖包不含模型权重。