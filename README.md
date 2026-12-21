# Highlight Agent

在浏览器里剪本地视频。把视频拖到时间轴上，自己选段，或让模型从剪辑轨里挑选高光。检查剪点后导出 MP4。

## 安装或升级

**M 系列 Mac（含 M5）**：请先按[原生 Python 3.12 指南](docs/apple-silicon.md)安装或升级，用 `~/.highlight-m5/bin/python -I -m highlight_agent` 启动，避免误开旧的 Intel 版。M5 已验证 VideoToolbox 和 WeMM 的 MPS 推理。

已有 64 位 CPython 3.12+ 环境，在该环境中运行以下命令。无需 Git 或手动解压。升级前保存项目、关闭编辑器，在原环境重跑同一条命令：

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip
```

安装成功后，用同一个 Python 启动：

```sh
python -m highlight_agent
```

pip 只安装编辑器和 FFmpeg，不安装本地 AI 运行库或模型权重。[系统要求、独立环境与补装 AI](docs/install.md)

## 剪出第一段视频

打开 <http://127.0.0.1:7860/>，拖入一段视频。选「按场景变换切」，在「设置 → 预处理」关闭「合并相邻切片」，点「开始预处理」。检查剪点，删掉不需要的片段，点「下载视频」。这一步不用模型或 API Key。

想让模型选片，先选中有切片的剪辑轨。在「高级处理」选「本地小模型」或「云端」。片段数和总时长可以分别设为自动，也可以只固定其中一项。

- 本地小模型：先[准备 AI 环境](docs/install.md#pytorch-和显卡)，默认用 WeMM。
- 云端：选服务商，填 API Key 并按回车。服务商会收到采样画面和文字，可能收费。
- 只评一段：在「设置 → 通用 → 右键切片评估」选模型，再右键点切片，选「AI 评估」。

## 按时间截取

保留 `input.mp4` 的前 1.5 秒和第 3 秒到第 4 秒之间的画面，拼成 `sample.mp4`。不需要模型。先[激活安装环境](docs/install.md)，再运行（M5 可把 `highlight` 换成 `~/.highlight-m5/bin/highlight`）：

```sh
highlight render input.mp4 --range 0:1.5 --range 3:4 -o sample.mp4
```

## 文档

- [M 系列 Mac](docs/apple-silicon.md)：独立安装、从旧版升级、检查 VideoToolbox 和 MPS。
- [安装与升级](docs/install.md)：系统要求、修复 PyTorch、下载代理、离线安装。
- [时间轴操作](docs/editing.md)：用图钉截取片段、按镜头切片、挑选高光、保存项目。
- [命令行](docs/cli.md)：按秒剪辑、修改剪辑表、自动选片、读取 JSON 结果。

## 源码

- `src/highlight_agent/`： [界面](src/highlight_agent/app.py)、[命令行](src/highlight_agent/highlight_cli.py)、[安装器](src/highlight_agent/bootstrap.py)。
- `src/highlight_agent/agent/`： [切片](src/highlight_agent/agent/preprocess.py)、[选片](src/highlight_agent/agent/scene_highlight.py)、[合成](src/highlight_agent/agent/track_video.py)。
- `tests/`：安装、编辑、模型与导出测试。`scripts/`：开发环境与离线安装脚本。

本地模式不上传视频。使用云端选片或评估时，对应服务商会收到采样画面和文字。模型与第三方组件各有许可条款，图标来源见 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。