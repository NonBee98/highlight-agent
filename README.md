# Highlight Agent · Apple Silicon 预览版

在浏览器里剪本地视频。可以自己在时间轴上选段，也可以让 WeMM 从每个事件里挑一段，放到新轨道上。两条轨道可以来回切换，改完剪点再导出 MP4。

[M 系列 Mac 从零安装](docs/apple-silicon.md) · [安装与升级](docs/install.md) · [时间轴操作](docs/editing.md) · [命令行](docs/cli.md)

## 一键安装或更新

M 系列 Mac 请用 macOS 15 或更新版本和原生 ARM64 Python。首次安装建议用 Python 3.12，方便同时使用本地 AI。无需 Git 或手动解压。更新前保存项目、关闭编辑器，在原 Python 环境运行同一条命令：

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/apple-silicon.zip
```

启动编辑器：

```sh
highlight-agent
```

pip 安装编辑器和 FFmpeg。[本地 AI 运行库](docs/install.md#pytorch-和显卡)单独安装。Apple Silicon 的 VideoToolbox 和 MPS 路径待真机验证。Windows x64、Linux x86-64 和 Intel Mac 用户可继续使用[稳定版](https://github.com/NonBee98/highlight-agent/tree/main)。

打开 <http://127.0.0.1:7860/>，拖入一段视频。选「按场景变换切」，没有安装 AI 时把「合并相邻切片」设为「不合并」，点「开始预处理」。检查剪点，删掉不需要的片段，点「下载视频」。

- 用本地模型挑选片段：先[准备 AI 环境](docs/install.md#pytorch-和显卡)，选中剪辑轨再点「开始运行」。
- 在线选片：在「高级处理」选择云端方式，选服务商，填 API Key 并按回车。默认使用本地 WeMM。
- 只评一段：在「通用 → 右键切片评估」选模型，再右键点切片，选「AI 评估」。

## 按时间截取

保留 `input.mp4` 的前 1.5 秒和第 3 秒到第 4 秒之间的画面，拼成 `sample.mp4`。不需要模型。先[激活安装环境](docs/install.md)，再运行：

```sh
highlight render input.mp4 --range 0:1.5 --range 3:4 -o sample.mp4
```

## 文档

- [安装与升级](docs/install.md)：已有 Conda 环境、修复 PyTorch、下载代理、离线安装。
- [时间轴操作](docs/editing.md)：用图钉截取片段、按镜头切片、挑选高光、保存项目。
- [命令行](docs/cli.md)：按秒剪辑、修改剪辑表、自动选片、读取 JSON 结果。

## 源码

- `src/highlight_agent/`： [界面](src/highlight_agent/app.py)、[命令行](src/highlight_agent/highlight_cli.py)、[安装器](src/highlight_agent/bootstrap.py)。
- `src/highlight_agent/agent/`： [切片](src/highlight_agent/agent/preprocess.py)、[选片](src/highlight_agent/agent/scene_highlight.py)、[合成](src/highlight_agent/agent/track_video.py)。
- `tests/`：安装、编辑、模型与导出测试。`scripts/`：开发环境与离线安装脚本。

本地模式不上传视频。使用云端选片或评估时，对应服务商会收到采样画面和文字。模型与第三方组件各有许可条款，图标来源见 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
