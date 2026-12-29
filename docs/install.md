# 安装与更新

![一次装好编辑器、FFmpeg 和 PyTorch。](examples/guide-install.webp)

[首页](../README.md) · [新建环境](#新建环境) · [源码安装](#从源码安装) · [断点续装](#安装中断后怎么继续) · [Mac](apple-silicon.md)

## 在编辑器里更新

从 1.6.3 或更早版本跨到新目录结构时，旧更新器不认识新的子包。请保存项目、关闭编辑器，使用下方的完整安装方式更新一次。

已在独立虚拟环境安装的编辑器，打开 **设置 → 通用 → 检测更新**。只在点击后匿名访问 `NonBee98/highlight-agent` 的 `main`，仅接受版本号更高的正式版。后台准备时可以继续剪辑。选择「稍后」可在本次服务运行期间从原处继续。

网页能打开但 1.6.4 提示 GitHub 暂时无法访问，可能是匿名 API 请求额度用完。可以等额度恢复，或按下方完整安装方式更新。新版在明确收到额度耗尽的回执时，改从同一仓库读取 `main`，仍校验提交、源码树和安装文件。证书或文件校验失败不会跳过。

保存项目，关闭全部项目标签、其他编辑器页面和使用同一安装的任务，再点 **重启并更新**。服务使用原端口、原数据和模型目录。页面等新版本健康后刷新；启动失败会尝试恢复原版。如果端口已被其他程序占用，请确认端口空闲后再手动启动，不要重复更新。

此入口只更新兼容的应用代码和配套资源，不安装依赖、替换模型或合并本地改动。离线、便携、源码、editable、系统级或不可写安装不支持热切换。依赖或打包方式变化时，请保存并停服，按下方完整安装步骤更新。

## 装好编辑器和本地推理环境

- **首次安装**：用 64 位 CPython 3.12 [新建并激活环境](#新建环境)。
- **原地更新**：保存项目，按 `Ctrl+C` 停服，激活原环境。

Windows 命令提示符、PowerShell 7、macOS 和 Linux 都用这一行：

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip && python -I -m highlight_agent.bootstrap --full
```

等命令全部执行成功，再启动：

```sh
python -m highlight_agent
```

打开 <http://127.0.0.1:7860/>。端口已被占用时，用 `python -m highlight_agent --port 7861`，浏览器也改成 <http://127.0.0.1:7861/>。

`&&` 左边的 pip 安装编辑器和配套的 FFmpeg、ffprobe。右边的 `--full` 检查编辑器和媒体工具，按设备安装或复用独立的 PyTorch 环境。任一步失败，整行都不会报成功。看到 `Successfully installed highlight-agent` 时别关终端，后面还有运行库要装。

### Windows PowerShell 5.1

如果报「标记 && 不是此版本中的有效语句分隔符」，在同一个已激活环境的窗口粘贴这一行，交给系统的命令提示符执行：

```powershell
cmd /d /c "python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip && python -I -m highlight_agent.bootstrap --full"
```

### 新建环境

在自己选的目录里打开终端。下面会新建 `.venv`，如果已有同名目录，先确认它是否就是你要更新的环境。不要在旧目录上重新创建。

**Windows 命令提示符**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS 或 Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

确认 `python -V` 显示 `Python 3.12.x`，再跑[完整安装](#装好编辑器和本地推理环境)。如果系统没有 `venv` 或 `ensurepip`，先装对应版本的 Python 虚拟环境组件。激活脚本被策略拦住时，用命令提示符，或把安装行里的两处 `python` 都换成 `.\.venv\Scripts\python.exe`。

### 只剪视频或用云端

如果不需要智能镜头切、ViCLIP 和 WeMM，可以只安装编辑器，使用 Python 3.11 或更新版本。具体能装哪些版本取决于平台有没有对应的预编译包。

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip
```

例如只想把开场和结束拼起来，直接用 [按时间范围导出](cli.md)。需要合并相邻镜头时选「极速」，CPUBone-Nano 随编辑器安装。以后想用本地推理，再跑完整安装行即可。

### 从源码安装

拿到源码 ZIP 后先解压，进入有 `install.py` 的目录。使用 CPython 3.12，不用提前建 `.venv`：

```sh
python install.py
```

脚本在源码目录里新建 `.venv`，用锁定的依赖安装编辑器，再准备本地运行库。Windows 用 `.\.venv\Scripts\python.exe -m highlight_agent` 启动，macOS 和 Linux 用 `.venv/bin/python -m highlight_agent`。只装编辑器用 `python install.py --editor-only`。

如果这个目录已有 `.venv`，先激活它。升级手里的源码时，在 `pyproject.toml` 所在目录运行下面这行。这也适用于还没发布到 GitHub 的本地修改：

```sh
python -m pip install --upgrade --only-binary=:all: . && python -I -m highlight_agent.bootstrap --full
```

## 检查安装结果

在同一个环境里执行 `highlight devices`，查看可选设备。再拿一段自己拍的有声视频试剪：

1. 拖入视频，选「按场景变换切」，关闭「合并相邻切片」，点「开始预处理」。看时间轴上有没有剪辑轨。
2. 选中剪辑轨，点「下载视频」。打开导出的 MP4，检查画面和声音。
3. 换一段包含明显转场的视频，试「智能镜头切」。要试精细合并，打开「合并相邻切片」并选「精细」。要试本地选片，在剪辑轨上运行「高级处理 → 本地小模型」。

运行库和模型文件分开存放。第一次用精细合并或本地选片时，可能还要下载 ViCLIP 或 WeMM 权重。准备离线剪片，先到「设置 → 通用 → 本地模型」下载要用的权重，再断网。

## PyTorch 和显卡

- **Windows x64、Linux x86-64**：安装时检查可见的 NVIDIA 显卡、驱动和 BF16 支持，选择 CUDA 或 CPU 包。换显卡后先装好驱动，停服再重新执行完整安装行。
- **Apple Silicon**：使用原生 arm64 Python，同一套 PyTorch 支持 CPU 和 MPS。见 [Mac 自检](apple-silicon.md)。
- **Intel Mac**：受管环境自带解释器，模型用 CPU。用 CPython 3.12 或更新版本启动安装器。

「设置 → 通用 → 加速设备」默认自动选择。资源不足时自动模式可改用 CPU，指定显卡时不会暗换设备。能用显卡编码 MP4 不代表模型也在用显卡。

**原环境不是 Python 3.12。** Windows x64、Linux x86-64 和 Apple Silicon 新建本地运行库需要 CPython 3.12。保留原来的环境，另建一个 3.12 环境跑完整安装。要继续使用原编辑器，两边须使用同一用户和同一数据目录，并保留创建运行库用的 Python。不要把 `torch` 直接装到编辑器环境里代替受管环境。

**没有内置媒体包。** Windows x64、Linux x86-64 和 ARM64、Intel Mac、Apple Silicon 有配套媒体包。其他架构可把 `HIGHLIGHT_FFMPEG_DIR` 设为同时包含可信 FFmpeg 和 ffprobe 的绝对目录，需支持 H.264、AAC 和 MP4。随包文件校验失败时请重装，不能靠修改 PATH 跳过校验。能用外置工具剪片不代表该架构有配套的 AI 环境。

## 安装中断后怎么继续

**pip 报错。** 看第一条失败信息。先用 `python -m pip --version` 核对路径。`No module named highlight_agent` 往往是上一步没装成，或换了 Python。Mac 上找不到 `av` 时，见 [检查平台标签](apple-silicon.md#找不到-av-或-opencv)。

**编辑器能打开，但 PyTorch 没装完。** 关闭编辑器，回到安装时的环境，只重试后半段：

```sh
python -I -m highlight_agent.bootstrap --full
```

遇到「另一个安装任务正在运行」，等任务结束，别删锁文件。如果提示旧目录缺少校验标记、未完成安装或未覆盖，先修复，再做完整检查：

```sh
python -I -m highlight_agent.bootstrap --repair && python -I -m highlight_agent.bootstrap --full
```

修复会保留原目录。已验证的环境可以复用，不要自行创建校验文件。便携版或自行指定 `HIGHLIGHT_WEMM_PYTHON` 时，内置安装器不会接管外部解释器。

## 模型下载超时

ViCLIP 和 WeMM 默认先尝试 Hugging Face，连接失败可转用魔搭。若浏览器能访问，编辑器却超时，先确认浏览器用的是不是单独的代理插件。想直接用魔搭，在启动时指定下载源：

```sh
HIGHLIGHT_MODEL_SOURCE=modelscope python -m highlight_agent
```

Windows PowerShell：

```powershell
$env:HIGHLIGHT_MODEL_SOURCE = 'modelscope'
python -m highlight_agent
```

可选 `auto`、`huggingface`、`modelscope`。固定来源后只访问该平台。也可以从 [ViCLIP](https://modelscope.cn/models/Shanghai_AI_Laboratory/ViCLIP-B-16-hf) 或 [WeMM](https://modelscope.cn/models/WeChat-Vision/WeMM-Video-2B) 手动下载，按「通用 → 本地模型 → 保存位置与手动下载」放好文件。

Mac 或 Windows 可勾选「模型下载使用系统代理」。如需指定本机 HTTP 或混合端口，设置 `HIGHLIGHT_MODEL_PROXY_PORT`，只填端口号。代理须支持 CONNECT，不支持需要认证的代理、PAC 和纯 SOCKS 端口。这里的设置只影响模型文件，不影响 pip、PyTorch 或云端调用。

## 迁移和离线安装

Windows 默认数据目录为 `%LOCALAPPDATA%\highlight-agent`，macOS 为 `~/Library/Application Support/highlight-agent`，Linux 为 `~/.local/share/highlight-agent`。可用 `HIGHLIGHT_HOME` 指定其他可写的绝对路径，`HIGHLIGHT_RUNTIME_ROOT` 单独指定模型目录。移动项目时，把 `.hproj` 和 `project_media/` 一起带走。

离线使用前备好依赖和权重。设置 `HIGHLIGHT_OFFLINE=1` 或 `HF_HUB_OFFLINE=1` 禁止自动下载。断网时选本地模型，不要切到云端。

**例：在另一台 Linux x86-64 机器上装 CPU 版。** 两边使用相同平台、架构和 CPython 3.12。在联网机器的源码目录运行：

```sh
python install.py --cpu --prepare-only --bundle ./offline
```

复制 `offline/` 和同一版源码到目标机器的新目录，然后运行：

```sh
python install.py --cpu --offline --bundle ./offline
```

**Windows x64**：在装有本项目的 CPython 3.12 环境中，进入同版源码目录，先准备两组文件：

```bat
python -m pip download --only-binary=:all: --require-hashes -r requirements-windows.lock -d offline/editor
python -I -m highlight_agent.bootstrap --cpu --prepare-only --bundle ./offline
```

把整个 `offline/` 与源码一起复制，再用上面的 `--cpu --offline` 命令安装。只要编辑器就只准备 `offline/editor`，在目标机运行 `python install.py --editor-only --offline --bundle ./offline`。不要混用 CPU 和 CUDA 包，也不要混用 Intel 与 Apple Silicon 的依赖。
