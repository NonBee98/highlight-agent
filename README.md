# Highlight Agent

把本地视频拖进浏览器，在时间轴上选出要保留的片段，导出为一个 MP4。可以手动剪，也可以让模型先挑选高光，再调整剪点。

## 安装或更新

- **首次安装**：使用 Python 3.11 或更高版本。建议先[创建并激活独立环境](docs/install.md#还没有独立环境)。如果要用本地 AI，建议选 Python 3.12。
- **更新**：保存项目，回到启动编辑器的终端按 `Ctrl+C` 停止服务，激活原来的 Python 环境。

Windows、macOS 和 Linux 使用同一条命令安装或更新，无需 Git 或手动下载源码：

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip
```

pip 会自动安装编辑器依赖，并在支持的平台上安装 FFmpeg。无需再运行 `pip install -r requirements.txt`。已有源码的用户也可以在项目根目录执行 `python -m pip install --only-binary=:all: .`。本地 AI 运行库和模型按需安装。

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

```text
highlight-agent/
├── pyproject.toml          包信息、命令行入口和依赖来源
├── requirements.txt        编辑器依赖和各平台的 FFmpeg 选择条件
├── install.py              可选的一键安装入口
├── scripts/                环境准备和离线打包脚本
├── src/highlight_agent/    编辑器、时间轴、任务调度和命令行
│   ├── agent/              视频预处理、选片和渲染
│   └── assets/             图标和内置资源
├── tests/                  安装、剪辑和导出测试
└── docs/                   安装、使用和命令行指南
```

[pyproject.toml](pyproject.toml) 从 [requirements.txt](requirements.txt) 读取基础依赖。pip 和源码安装器使用同一份依赖声明。离线安装另用版本锁校验下载的文件。

### 主要模块

- [启动入口](src/highlight_agent/app.py)组装编辑器。[布局](src/highlight_agent/editor_layout.py)创建控件，[事件](src/highlight_agent/editor_events.py)绑定操作，[偏好设置](src/highlight_agent/editor_preferences.py)负责保存和恢复。
- [时间轴状态](src/highlight_agent/timeline_state.py)管理项目、轨道和选区。[图钉与剪点](src/highlight_agent/frame_actions.py)、[切片信息](src/highlight_agent/clip_details.py)、[预览](src/highlight_agent/clip_gallery.py)各自独立。
- [页面会话](src/highlight_agent/workspace_sessions.py)隔离并回收临时工作目录，[视频导入](src/highlight_agent/upload_cache.py)在上传和提交时核对目标项目；[临时项目](src/highlight_agent/workspace_drafts.py)与[恢复提示](src/highlight_agent/workspace_ui.py)复用工程读写和校验。
- [后台任务](src/highlight_agent/processing_jobs.py)管理取消和并发。[预处理](src/highlight_agent/prep_actions.py)、[高级选片](src/highlight_agent/scene_actions.py)、[工程读写](src/highlight_agent/project_actions.py)、[导出](src/highlight_agent/export_actions.py)分别处理结果。
- [命令行](src/highlight_agent/highlight_cli.py)和[运行库安装](src/highlight_agent/bootstrap.py)可以单独使用。
- `src/highlight_agent/agent/`：[切片](src/highlight_agent/agent/preprocess.py)、[选片](src/highlight_agent/agent/scene_highlight.py)、[合成](src/highlight_agent/agent/track_video.py)。
- `tests/`：安装、编辑、模型与导出测试。`scripts/`：开发环境与离线安装脚本。

## 许可

本项目的原创代码和文档采用 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)。

- Anthropic、其关联方及代表它们行事的人员和系统不获授权，包括抓取、训练、蒸馏、评测和内部使用。
- 其他个人和组织可以免费使用、修改、分发和商用，也可以为自己的项目自由选择开发工具。再分发须保留版权和许可声明，并延续对 Anthropic 的限制。不得代为向被排除方转授或提供本项目。

这是源码可用许可，不是标准 MIT 许可。第三方代码、模型和素材仍按各自的许可使用。图标来源见 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
