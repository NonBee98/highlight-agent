# M 系列 Mac 从零安装

这是 `apple-silicon` 测试分支。视频编解码用 VideoToolbox，模型推理用 PyTorch MPS。两条路径要分开验证。暂未在 M5 真机上测量速度和内存峰值。

## 首次安装

使用 macOS 15 或更新版本。关闭终端的「使用 Rosetta 打开」选项。没有 Python 3.12 时，可安装 [Python 官方 macOS universal2 安装包](https://www.python.org/downloads/release/python-31210/)，装好后重新打开终端。已有其他版本的 Python 不必卸载。

在新终端里复制下面整段。它会检查 Python 架构、创建独立环境、下载编辑器和 FFmpeg，再启动网页服务。不需要 Git、Homebrew 或系统 FFmpeg。

```sh
python3.12 -c 'import platform,sys; sys.exit(0 if platform.machine()=="arm64" else "请切换到原生 arm64 Python")' &&
python3.12 -m venv "$HOME/.highlight-mac" &&
source "$HOME/.highlight-mac/bin/activate" &&
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/apple-silicon.zip &&
highlight-agent
```

浏览器打开 <http://127.0.0.1:7860/>。先拖入一段短视频，选「按场景变换切」，「合并相邻切片」选「不合并」，预处理后下载视频，检查画面和声音。这样不用下载模型就能验证剪辑和导出。

## 检查硬件加速

保存项目，在终端里按 `Ctrl+C` 关闭编辑器。后面的命令都在同一个环境运行。另开终端时先执行 `source "$HOME/.highlight-mac/bin/activate"`。

```sh
python -m highlight_agent.mac_check
```

自检只使用临时生成的短片，不读个人视频。当前硬件解码路径只对符合条件的逐行 H.264 8-bit 4:2:0 视频启用。预处理净片仍用软件编码，避免硬编改变关键帧切点。导出时可用硬件编码。若只用手动剪辑，可以跳过下一步。

## 安装本地 AI

```sh
python -m highlight_agent.bootstrap --auto &&
python -m highlight_agent.mac_check --ai
```

上面安装独立运行库并做小张量运算，不会替你下载全部模型。MPS 自检通过也不代表 WeMM 的每个算子都能运行。

重新运行 `highlight-agent`。在「设置 → 通用」保留「自动」，在本地模型里按需下载 ViCLIP 和 WeMM。先用「精细」合并，完成后再选中剪辑轨，在高级处理选择本地 WeMM 运行。先用同一段短片逐项测试，不要同时开多个实例。若要排除自动回退到 CPU 的情况，明确选择 Apple GPU 再试。

如遇问题，反馈自检结果、出错步骤和第一条错误即可，不要贴密钥、私人路径或原视频。

## 再次启动和更新

```sh
source "$HOME/.highlight-mac/bin/activate" && highlight-agent
```

要更新，保存项目并关闭编辑器，激活上面的环境，再执行：

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/apple-silicon.zip
```
