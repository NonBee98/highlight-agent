# 在 Apple Silicon 上安装和剪片

![在 Mac 上剪片，试剪与硬件加速检查。](examples/guide-apple-silicon.webp)

[首页](../README.md) · [新建环境](#新建环境) · [升级](#旧目录升级) · [试剪](#拿一段有声视频试剪) · [硬件加速](#分开检查视频编码和模型加速)

先确认要用哪个环境。新装用 `~/.highlight-m5`。已经在用 `~/.highlight-mac`，直接看[旧目录升级](#旧目录升级)。下文的命令都指定解释器路径，不需要激活环境。

## 新建环境

本地推理用 macOS 15 或更新版本、原生 arm64 CPython 3.12。在「终端」的「显示简介」中取消「使用 Rosetta 打开」，重新打开终端。缺 Python 3.12 时可用 [Python 官方 universal2 安装包](https://www.python.org/downloads/release/python-31210/)。

只在第一次安装时执行这一组。第一行检查 Python 架构，第二行遇到同名目录就停，不会覆盖现有环境。

```sh
python3.12 -I -c 'import platform, sys; sys.exit(0 if sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12) and platform.machine() == "arm64" else "请使用原生 arm64 CPython 3.12")' &&
mkdir -m 700 "$HOME/.highlight-m5" &&
python3.12 -I -m venv "$HOME/.highlight-m5"
```

如果找不到 `python3.12`，检查 `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12` 是否存在。可以用它的绝对路径替换上面两处 `python3.12`。

## 安装或更新

更新前先保存项目，在原终端按 `Ctrl+C` 停止编辑器。复制整段执行，任何一步失败都会停下。最后一行打印安装版本和 `arm64`。

```sh
~/.highlight-m5/bin/python -I -c 'import platform, sys; sys.exit(0 if sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12) and platform.machine() == "arm64" else "请使用原生 arm64 CPython 3.12")' &&
~/.highlight-m5/bin/python -I -m pip --isolated --require-virtualenv install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip &&
~/.highlight-m5/bin/python -I -m highlight_agent.bootstrap --full &&
~/.highlight-m5/bin/python -I -c 'import platform; from importlib.metadata import version; from highlight_agent import mac_check; print(version("highlight-agent"), platform.machine())'
```

这一步装好编辑器、FFmpeg 和独立的 PyTorch 环境。MPS 和 CPU 共用一套 PyTorch，不需要再装 CUDA。启动时只用这一行：

```sh
~/.highlight-m5/bin/python -I -m highlight_agent
```

打开 <http://127.0.0.1:7860/>。如果看到的还是旧页面，确认之前的进程已经退出，或在启动命令末尾加 `--port 7861`，改开 <http://127.0.0.1:7861/>。

### 旧目录升级

原来装在 `~/.highlight-mac` 的用户直接执行下面这段。架构检查失败就保留原目录，按上面的步骤新建原生环境。后面的自检也要用同一目录的 Python。

```sh
~/.highlight-mac/bin/python -I -c 'import platform, sys; sys.exit(0 if sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12) and platform.machine() == "arm64" else "请使用原生 arm64 CPython 3.12")' &&
~/.highlight-mac/bin/python -I -m pip --isolated --require-virtualenv install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip &&
~/.highlight-mac/bin/python -I -m highlight_agent.bootstrap --full &&
~/.highlight-mac/bin/python -I -c 'import platform; from importlib.metadata import version; from highlight_agent import mac_check; print(version("highlight-agent"), platform.machine())'
```

用 `~/.highlight-mac/bin/python -I -m highlight_agent` 启动。

## 拿一段有声视频试剪

没有现成素材，可以用[海边列车有声样片](examples/coast.mp4)。中间有两秒黑场，方便检查画面和声音是否一起切掉。

1. 拖入视频，选「按场景变换切」，在「设置 → 预处理」关闭合并，点「开始预处理」。选中剪辑轨，点「下载视频」，确认 MP4 有画面、有声音。
2. 打开「合并相邻切片」，先选「极速」。要比较「精细」，选一段包含连续动作和明显转场的素材。精细模式需要 ViCLIP，首次使用可能下载权重。
3. 在剪辑轨上运行「高级处理 → 本地小模型」，检查新轨上的片段。想提前下载 WeMM，打开「设置 → 通用 → 本地模型」。

## 分开检查视频编码和模型加速

先保存项目，停止编辑器。根据症状选一条命令。自检使用合成片段或小张量，不会拿你的素材跑模型。

```sh
~/.highlight-m5/bin/python -I -m highlight_agent.mac_check
```

这条检查 VideoToolbox。视频能硬编，不表示模型已经用上 GPU。

```sh
~/.highlight-m5/bin/python -I -m highlight_agent.mac_check --ai
```

加 `--ai` 后还会在受管 PyTorch 里运行 MPS 小张量运算。指定 Apple GPU 后仍提示不可用，继续检查 WeMM 的启动条件：

```sh
~/.highlight-m5/bin/python -I -m highlight_agent.mac_check --wemm
```

`--wemm` 检查设备、独占锁、BF16 算子和统一内存预算，不加载模型。遇到锁占用先停掉其他推理任务；预算不足先释放内存。要确认实际选片能运行，还得用自己的视频试一次。

用 Apple GPU 比较候选时，处理后的图片、网格和精度完全一致，才会复用上一次的图像特征。问题和答案每次重算。切换任务时清空，统一内存预算仍然生效。

## 找不到 av 或 OpenCV

如果 pip 只列出很老的版本，先比较系统版本和 pip 识别的平台：

```sh
SYSTEM_VERSION_COMPAT=0 /usr/bin/sw_vers -productVersion
~/.highlight-m5/bin/python -I -m pip debug --verbose 2>/dev/null | grep -m1 macosx_
```

实际系统较新，标签却是 `macosx_10_16` 或 `x86_64`，先检查 Rosetta 和 Python 架构。不要手动伪造标签。架构正确但镜像缺包时，给上面的 pip 安装行加 `--index-url https://pypi.org/simple`，放在 `install` 之后。

如果只完成了 pip 那一步，先处理终端里第一条报错，再重跑[安装或更新](#安装或更新)。旧运行库损坏时，按[安装中断后的处理方法](install.md#安装中断后怎么继续)修复，把其中的 `python` 换成正在使用的 Python 完整路径。
