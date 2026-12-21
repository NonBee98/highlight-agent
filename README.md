# Highlight Agent

把本地视频拖进浏览器，在时间轴上选出要保留的片段，导出为一个 MP4。可以手动剪，也可以让模型先挑选高光，再调整剪点。

## 安装或更新

- **首次安装**：使用 64 位 Python 3.12 或更高版本。建议先[创建并激活独立环境](docs/install.md#还没有独立环境)。如果要用本地 AI，建议选 Python 3.12。
- **更新**：保存项目，回到启动编辑器的终端按 `Ctrl+C` 停止服务，激活原来的 Python 环境。

安装和更新用同一条命令，无需 Git 或手动下载源码：

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip
```

在同一环境中启动编辑器：

```sh
python -m highlight_agent
```

打开 <http://127.0.0.1:7860/>。下次使用时只需启动编辑器。

## 剪出第一段视频

1. 拖入视频，选择「按场景变换切」。在「设置 → 预处理」中关闭「合并相邻切片」。
2. 点「开始预处理」，在时间轴上检查剪点，删掉不需要的片段。
3. 选中剪辑轨，点「下载视频」，保存 MP4。

手动剪辑只需要上面安装的编辑器和 FFmpeg，不需要模型或 API Key。

## 用 AI 选片

选中已有切片的剪辑轨，在「高级处理」中选择：

- **本地小模型**：先[安装本地 AI 运行库](docs/install.md#pytorch-和显卡)，再按需下载模型。默认使用 WeMM，视频留在本机。
- **云端**：选择服务商，输入 API Key 后按回车。服务商会收到采样画面和文字，可能收费。

片段数和总时长可以分别设置，也可以让模型自动决定。只想评估一段时，在「设置 → 通用 → 右键切片评估」中选好模型，再右键点击切片，选择「AI 评估」。

## 命令行剪辑

如果已经知道起止时间，不用启动编辑器。在当前目录放一段至少 4 秒的 `input.mp4`，运行：

```sh
highlight render input.mp4 --range 0:1.5 --range 3:4 -o sample.mp4
```

`sample.mp4` 依次保留开头 1.5 秒和第 3 到第 4 秒的画面。

## 文档

- [安装与更新](docs/install.md)：系统要求、虚拟环境、可选依赖和离线安装。
- [Apple Silicon 安装指南](docs/apple-silicon.md)：配置原生 Python，检查硬件加速。
- [时间轴操作](docs/editing.md)：用图钉截取片段、按镜头切片、保存项目。
- [命令行](docs/cli.md)：按秒剪辑、修改剪辑表、自动选片和读取 JSON 结果。

## 项目结构

- `src/highlight_agent/`：[界面](src/highlight_agent/app.py)、[命令行](src/highlight_agent/highlight_cli.py)、[安装器](src/highlight_agent/bootstrap.py)。
- `src/highlight_agent/agent/`：[切片](src/highlight_agent/agent/preprocess.py)、[选片](src/highlight_agent/agent/scene_highlight.py)、[合成](src/highlight_agent/agent/track_video.py)。
- `tests/`：安装、编辑、模型与导出测试。`scripts/`：开发环境与离线安装脚本。

模型和第三方组件各有许可条款。图标来源见 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
