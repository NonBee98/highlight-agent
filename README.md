# Highlight Agent

在浏览器里剪本地视频。可以自己在时间轴上选段，也可以让 WeMM 从每个事件里挑一段，放到新轨道上。两条轨道可以来回切换，改完剪点再导出 MP4。

[安装与升级](docs/install.md) · [时间轴操作](docs/editing.md) · [命令行](docs/cli.md)

## 安装

需要 64 位 Python 3.12。支持 Windows x64、Linux x86-64 和 Intel Mac，Mac 需要 macOS 13 或更高版本。

在解压后的源码目录运行：

```sh
python install.py
```

安装器会新建 `.venv`，装好编辑器、FFmpeg 和独立的 PyTorch 环境。有兼容的 NVIDIA 显卡时用 CUDA，否则用 CPU。模型文件等用到时再下载。

| 系统 | 启动命令 |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\highlight-agent.exe` |
| Linux、Intel Mac | `.venv/bin/highlight-agent` |

打开 <http://127.0.0.1:7860/>，拖入一段视频。选「按场景变换切」，点「开始预处理」。检查时间轴上的剪点，删掉不需要的片段，点「下载视频」。要让模型先挑一遍，选中剪辑轨再点「开始运行」。

已有 Python 环境时也可以直接用 pip。手动剪辑只需第一行，使用本地模型再执行第二行。

```sh
python -m pip install --only-binary=:all: .
python -m highlight_agent.bootstrap --auto
```

- 保留所有剪点：在「预处理」把「合并相邻切片」设为「不合并」。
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
