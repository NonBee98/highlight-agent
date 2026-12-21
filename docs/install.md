# 安装与升级

[返回首页](../README.md) · [时间轴](editing.md) · [命令行](cli.md)

Windows、Linux、macOS 共用同一份 pip 安装包。基础编辑器需要 Python 3.11 或更新版本，没有写死最高版本。能否安装还取决于当前系统、架构和 Python 是否有对应的预编译依赖。手动剪辑和云端选片不要求安装本地 PyTorch。

## 用 pip 安装或升级

首次安装时，先[创建并激活独立环境](#还没有独立环境)。更新时，保存项目，在启动编辑器的终端按 `Ctrl+C` 停止服务，激活原来的环境。两种情况都用下面的命令，无需 Git 或手动解压：

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip
```

安装成功后，用同一个 Python 启动：

```sh
python -m highlight_agent
```

打开 <http://127.0.0.1:7860/>。端口被占用时，在启动命令末尾加 `--port 7861`，改用 <http://127.0.0.1:7861/>。ViCLIP 和 WeMM 还需要[本地 AI 运行库](#pytorch-和显卡)。

如果没有激活虚拟环境，请用该环境中的 Python 完整路径替换下文的 `python`。

如果用过 `install.py`，先按下表激活原 `.venv`，再执行上面的更新命令。不要从 PyPI 按同名项目安装。

### 还没有独立环境

建议使用 64 位 CPython 3.12，方便后续安装本地 AI。选一个空的工作目录，确认没有名为 `.venv` 的文件或目录，再运行 `python -m venv .venv`（也可用 `py -3.12` 或 `python3.12` 替代 `python`）。按下表激活后回到上面的安装步骤。已有兼容的虚拟环境或 Conda 环境可直接激活使用，无需删除旧环境。

| 系统 | 激活环境 | 不激活，直接启动 |
| --- | --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` | `.\.venv\Scripts\python.exe -I -m highlight_agent` |
| Linux、macOS | `source .venv/bin/activate` | `.venv/bin/python -I -m highlight_agent` |

## FFmpeg 与处理器架构

Windows x64、Linux x86-64 和 ARM64、Intel Mac 和 Apple Silicon 默认安装配套的 FFmpeg 与 ffprobe。编辑器不会因为系统版本号或处理器名称不在测试清单中就退出。

没有对应内置包时，例如原生 Windows ARM64，请准备可信的 FFmpeg 和 ffprobe，将 `HIGHLIGHT_FFMPEG_DIR` 设为同时包含两者的绝对目录。需要支持 H.264、AAC 和 MP4。已安装的内置包校验失败时请修复安装，不会改用 PATH 里的同名程序。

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

如果 pip 仍显示 `macosx_10_16`，请换用能识别真实系统版本且与机器架构一致的 Python。不要伪造平台标签。系统和解释器都符合要求、镜像缺包时，可在本次安装中指定官方源：

```sh
SYSTEM_VERSION_COMPAT=0 python -m pip --isolated install --upgrade --index-url https://pypi.org/simple --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip
```

如果第一条安装命令失败，先处理第一处错误。此时 `No module named highlight_agent` 或 `command not found` 通常是安装没完成。

## PyTorch 和显卡

通过 pip 安装的编辑器不含 PyTorch 或模型权重。先关闭编辑器，再按平台和 Python 版本选择安装方式。Apple Silicon 用户也可以参考[本地 AI 安装与自检](apple-silicon.md#另装本地-ai可选)。

- **Windows x64 / Linux x86-64 / Apple Silicon，编辑器使用 CPython 3.12**，或 **Intel Mac，编辑器使用 CPython 3.12 及以上版本**：在编辑器环境运行 `python -m highlight_agent.bootstrap --auto`。
- **Windows x64 / Linux x86-64 / Apple Silicon，编辑器使用 Python 3.11 或 3.13 及以上版本**：受管 AI 依赖使用 `cp312-cp312` 二进制包。已有通过校验的运行库可直接复用。需要新建时，另建并激活一个 64 位 CPython 3.12 虚拟环境，依次执行以下两行。不要替换原编辑器的 Python。

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip
python -m highlight_agent.bootstrap --auto
```

两个环境使用同一用户和数据目录。如果自定义了 `HIGHLIGHT_HOME` 或 `HIGHLIGHT_RUNTIME_ROOT`，请保持两边一致。等运行库校验通过后，保留基础 Python 3.12，切回原编辑器环境启动。以后需要新建、修复或升级运行库，也在上述准备 AI 的环境里操作。

本地 AI 的受管安装包有单独的架构、系统和 Python 要求，并不限制编辑器启动。Windows x64 和 Linux x86-64 上，安装器检查可见的 NVIDIA 显卡、驱动和 BF16 支持，再选择 CUDA 或 CPU 版。Intel Mac 上两款模型用 CPU。Apple Silicon 使用同一套 PyTorch 运行库提供 MPS 和 CPU 推理，设备在运行任务时选择。视频能用硬件编码，不代表模型也能用显卡。

- **显存分配**：按设备容量、当前可用量和工作区需求计算，给系统和其他应用留余量。预算不足时优先缩小批量；自动模式允许按任务回退到 CPU，不会将本地素材转发到云端。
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
