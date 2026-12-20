# 安装与升级

[返回首页](../README.md) · [时间轴](editing.md) · [命令行](cli.md)

用 64 位 CPython 3.12。Windows 和 Linux 支持 x86-64；Mac 支持 Intel 机型，系统至少为 macOS 13。Apple 芯片的原生 Python 暂不支持。

## 从源码安装

把源码解压到可写目录，在有 `install.py` 的那一层运行：

```sh
python install.py
```

安装器在当前目录创建 `.venv`。编辑器和 FFmpeg 装在这里，PyTorch 另装在用户数据目录里。只有剪辑、预览和导出需求，可以改用 `python install.py --editor-only`。

| 系统 | 激活环境 | 不激活，直接启动 |
| --- | --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` | `.\.venv\Scripts\highlight-agent.exe` |
| Linux、Intel Mac | `source .venv/bin/activate` | `.venv/bin/highlight-agent` |

激活后运行 `highlight-agent`，浏览器打开 <http://127.0.0.1:7860/>。退出前先保存项目，再回到终端按 `Ctrl+C`。端口已经占用时，用 `highlight-agent --port 7861`，网址的端口也换成 `7861`。

`.venv` 已存在时安装器会停止。要更新原来的安装，激活这个环境后按下一节操作。不要在里面再建一层环境。

## 用 pip 安装或升级

已在用 Conda 或 venv 的用户可以跳过 `install.py`。关闭编辑器，激活要用的 Python 3.12 环境，在这份源码的根目录运行：

```sh
python -m pip install --upgrade --only-binary=:all: .
```

安装成功后，手动剪辑可以直接启动。要运行 ViCLIP 和 WeMM，再执行：

```sh
python -m highlight_agent.bootstrap --auto
```

等终端显示运行库已就绪，再运行 `highlight-agent`。如果找不到启动命令，先在同一个环境执行 `python -m pip show highlight-agent`。已安装也可以用 `python -m highlight_agent` 启动。不要从 PyPI 按同名项目安装。

直接用 pip 时，兼容的依赖可以沿用。一键安装使用各平台验证过的版本和文件摘要。FFmpeg 工具包与内置校验值配套，单独升级它可能会导致启动失败。

### Mac 找不到 av 或 OpenCV

如果 pip 只列出很老的 `av` 版本，先核对系统版本和当前解释器：

```sh
SYSTEM_VERSION_COMPAT=0 /usr/bin/sw_vers -productVersion
python -V
python -m pip debug --verbose 2>/dev/null | grep -m1 macosx_
```

系统已经是 macOS 13 或更高，但 pip 仍显示 `macosx_10_16` 时，换用能识别真实系统版本的 x86-64 Python 3.12 环境。不要伪造平台标签。系统和解释器都符合要求、镜像缺包时，可在本次安装中指定官方源：

```sh
SYSTEM_VERSION_COMPAT=0 python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: .
```

如果第一条安装命令失败，先处理第一处错误。此时 `No module named highlight_agent` 或 `command not found` 通常是安装没完成。

## PyTorch 和显卡

Windows 和 Linux 上，安装器检查可见的 NVIDIA 显卡、驱动和 BF16 支持，再选择 CUDA 或 CPU 版。Intel Mac 上两款模型用 CPU。视频能用硬件编码，不代表模型也能用显卡。

- **换显卡**：装好驱动，关闭编辑器，在原环境再执行 `python -m highlight_agent.bootstrap --auto`。升级成功后保留原 CPU 环境。在「设置 → 通用 → 加速设备」选「自动」。
- **显卡临时不可用**：自动模式可用 CPU 运行原模型。指定某张卡时不会擅自换卡。
- **从旧版本升级**：旧安装有时缺少校验标记。`--auto` 能识别旧版安装结构时会另建环境，先用已有依赖缓存，校验通过才切换。原目录不动。
- **另一个安装任务正在运行**：等它结束，不要删锁文件。

### 编辑器能打开，但 AI 组件没装好

`Successfully installed highlight-agent` 只说明编辑器已安装。看到「未覆盖」「缺少校验标记」或「未完成安装」时，先确认没有其他安装任务。关闭编辑器，在安装编辑器的环境里运行：

```sh
python -m highlight_agent.bootstrap --repair
```

修复命令只用于已安装的包。它保留原目录，已有可用的受管环境时直接复用。完成后重新打开编辑器。不要手动创建校验标记，也不要把 PyTorch 装进剪辑器环境来代替独立运行库。

## 浏览器能下载模型，编辑器却连不上

模型由本机 Python 下载。浏览器插件、系统代理和 VPN 隧道可能走不同的线路。先看右侧日志：如果提示的是运行库未就绪，先修复 PyTorch；如果是连接超时，再检查下载线路。

**切换来源。** ViCLIP 和 WeMM 默认先从 Hugging Face 下载，连接失败时可自动改用魔搭。两个来源使用同一份文件大小和 SHA-256 清单。MobileNet 仍从 PyTorch 官网下载。

已知 Hugging Face 不可用时，可以在启动前直接指定魔搭。下面任选一种，只影响这次设置所在的进程或终端。

```sh
HIGHLIGHT_MODEL_SOURCE=modelscope highlight-agent
```

```powershell
$env:HIGHLIGHT_MODEL_SOURCE = 'modelscope'
highlight-agent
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

同一平台离线重装的例子，适用于 Linux 或 Intel Mac。联网时在源码目录准备 CPU 依赖：

```sh
python install.py --cpu --prepare-only --bundle ./offline
```

把 `offline/` 和同一份源码放在目标电脑的全新目录，再运行：

```sh
python install.py --cpu --offline --bundle ./offline
```

Windows 的离线安装需要 `--bundle` 指定的目录里同时有 `editor/` 和 `wemm-win-amd64/`。前者可在 Windows x64 的 Python 3.12 环境中用 `python -m pip download --only-binary=:all: -r requirements-windows.lock -d offline/editor` 准备，后者用已安装的编辑器执行 `python -m highlight_agent.bootstrap --cpu --prepare-only --bundle ./offline` 准备。两步都完成后再用上面的离线重装命令。CPU 和 CUDA 依赖不能混用。依赖包不含模型权重。
