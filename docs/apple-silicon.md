# M 系列 Mac：安装、升级与自检

M1 至 M5 使用同一份 `main` 安装包。旧版 **1.4.1** 只支持 Intel Mac；在 M5 上看到只支持 Intel 的提示，先检查安装版本和启动路径，不要改用 Rosetta。已在一台 M5 上用合成短片实测 H.264 硬件编解码、WeMM 音视频问答和片对比较。不同机型和系统的可用统一内存可能不同。

需要 macOS 15 或更新版本。在「终端」的「显示简介」中取消勾选「使用 Rosetta 打开」，重新打开终端。没有原生 Python 3.12 时可安装 [Python 官方 macOS universal2 安装包](https://www.python.org/downloads/release/python-31210/)。无需 Git、Homebrew 或系统 FFmpeg，也不用卸载已有 Python。

## 初装或从 Intel 环境迁移

使用独立的 `~/.highlight-m5`，不修改旧环境。**已有这个目录时不要重建**，直接看下一节。已有原生 `~/.highlight-mac` 也可[原地升级](#已有-highlight-mac)。

```sh
python3.12 -I -c 'import platform, sys; sys.exit(0 if sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12) and platform.machine() == "arm64" else "请使用原生 arm64 CPython 3.12")' &&
mkdir -m 700 "$HOME/.highlight-m5" &&
python3.12 -I -m venv "$HOME/.highlight-m5"
```

如果第一行报错，先确认 `python3.12` 指向正确的解释器。官方安装包的路径通常是 `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12`，可用它替换上面两处 `python3.12`。如果目录已存在但不可用，换一个新目录并同步替换后续命令的路径，不要覆盖或删除原目录。

## 安装或升级并启动

初装在创建环境后执行；升级先保存项目，回到原终端按 `Ctrl+C` 停止编辑器，再执行同一段。pip 只安装编辑器和 FFmpeg。每一步成功才会继续。

```sh
~/.highlight-m5/bin/python -I -c 'import platform, sys; sys.exit(0 if sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12) and platform.machine() == "arm64" else "请使用原生 arm64 CPython 3.12")' &&
~/.highlight-m5/bin/python -I -m pip --isolated --require-virtualenv install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip &&
~/.highlight-m5/bin/python -I -c 'import platform; from importlib.metadata import version; from highlight_agent import mac_check; print(version("highlight-agent"), platform.machine())' &&
~/.highlight-m5/bin/python -I -m highlight_agent
```

启动前确认输出的版本号和 `arm64`。打开 <http://127.0.0.1:7860/>，拖入短片，选「按场景变换切」，在「设置 → 预处理」关闭「合并相邻切片」。点「开始预处理」，再点「下载视频」，检查画面和声音。这个测试不需要模型。

**以后启动**（无需激活环境）：

```sh
~/.highlight-m5/bin/python -I -m highlight_agent
```

始终指定这个 Python。直接输入 `highlight-agent` 可能会从 PATH 找到旧版；`-I` 还会忽略当前目录、用户级包和 `PYTHONPATH`。如果仍看到旧页面，先确认旧编辑器已经停止，或在启动命令末尾加 `--port 7861`，打开 <http://127.0.0.1:7861/>。

### 已有 highlight-mac

如果之前按旧指南建了 `~/.highlight-mac`，可改用下面这段升级和启动。第一行不通过就停下，保留原环境，按初装步骤另建 `~/.highlight-m5`。若继续沿用旧目录，下文所有 `.highlight-m5` 都替换为 `.highlight-mac`。

```sh
~/.highlight-mac/bin/python -I -c 'import platform, sys; sys.exit(0 if sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12) and platform.machine() == "arm64" else "请使用原生 arm64 CPython 3.12")' &&
~/.highlight-mac/bin/python -I -m pip --isolated --require-virtualenv install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip &&
~/.highlight-mac/bin/python -I -c 'import platform; from importlib.metadata import version; from highlight_agent import mac_check; print(version("highlight-agent"), platform.machine())' &&
~/.highlight-mac/bin/python -I -m highlight_agent
```

## 检查版本和硬件加速

保存项目并停止编辑器。第一行只读版本和架构，旧版也能用；第二行用临时合成片段检查 VideoToolbox，不读取私人视频。

```sh
~/.highlight-m5/bin/python -I -c 'import platform; from importlib.metadata import version; print(version("highlight-agent"), platform.machine())' &&
~/.highlight-m5/bin/python -I -m highlight_agent.mac_check
```

- `1.4.1` 或找不到 `highlight_agent.mac_check`：检查上面安装命令是否成功，确认升级和启动用了同一路径。看到 `x86_64` 时不要继续安装，回到原生终端和解释器。
- 找不到 `av` 或 OpenCV：核对[系统版本和 pip 平台标签](install.md#mac-找不到-av-或-opencv)。
- VideoToolbox 只检查视频编解码。当前硬件解码仅对符合条件的逐行 H.264 8-bit 4:2:0 视频启用。预处理净片仍用软件编码，避免硬编改变关键帧切点。导出时可用硬件编码。

## 另装本地 AI（可选）

关闭编辑器后执行：

```sh
~/.highlight-m5/bin/python -I -m highlight_agent.bootstrap --auto &&
~/.highlight-m5/bin/python -I -m highlight_agent.mac_check --ai
```

第一行安装独立的 PyTorch 运行库，不会下载全部模型权重。第二行除了视频自检，还用小张量检查 MPS；通过不代表 WeMM 每个算子都能运行。若旧的 AI 环境校验失败，见[修复运行库](install.md#编辑器能打开但-ai-组件没装好)，仍用同一个绝对路径的 Python。

重新启动后，在「设置 → 通用 → 本地模型」按需下载 ViCLIP 和 WeMM。要测 ViCLIP，打开「合并相邻切片」，选「精细」。要测 WeMM，选中剪辑轨，在「高级处理」选择「本地小模型」再运行。排查 CPU 回退时可在「设置 → 通用 → 加速设备」指定 Apple GPU。

### 指定 Apple GPU 报不可用，或自动模式很慢

从 1.5.1 起，WeMM 在 Apple GPU 上按层调入视觉和音频权重，计算仍在 MPS 上执行，不降低输入分辨率。旧版可能通过设备自检，却在首次分析时内存不足。先升级编辑器，再运行下方自检。已通过校验的独立运行库和模型无需重复下载。

保存项目并停止编辑器后，用已安装的受管 AI 运行库离线检查：

```sh
~/.highlight-m5/bin/python -I -m highlight_agent.mac_check --wemm
```

视频自检与 WeMM 预检分开报告。后者检查系统能否列出 Apple GPU、MPS 初始化、WeMM 的 BF16 算子、PyTorch 与系统设备名是否一致，以及统一内存预算。若独占锁或预算检查失败，先关闭其他推理任务、释放内存再试。WeMM 启动时根据可用统一内存和 Metal 建议值确定预算。可用内存先给系统留出 4 GiB，再与 Metal 建议值的 80%、9 GB 取最小值。预算低于 7 GB 时不加载模型。

自检不读取个人素材、不下载或加载模型、不编译，也不更改设备设置。通过只代表当前满足这些启动条件，不能证明实际推理成功；自动模式慢也不能单凭耗时认定已回退 CPU。

反馈问题时只需提供版本、架构、出错步骤和第一条错误，请隐去私人路径和密钥。
