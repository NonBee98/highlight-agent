# Highlight Agent · 本地视频剪辑器

把一段长视频剪成可逐片复查的时间轴。可以自己标记起止帧，也可以先按场景或关键帧切片，再让模型从当前剪辑轨选出高光。分析结果默认写入新轨道，方便对照、修剪和撤销。

**1.1.0 源码版** · 浏览器界面与命令行 · WSL2 / Linux x86-64 · Python 3.12

[直接安装](#直接安装) · [第一次剪辑](#用时间轴剪第一条视频) · [命令行](#命令行) · [可选模型](#可选模型) · [项目结构](#项目结构)

| 你想做什么 | 从哪里开始 | 是否需要模型 |
| --- | --- | --- |
| 截取几段已知时间的视频 | [直接按时间段剪辑](#直接按时间段剪辑) | 不需要 |
| 看缩略图、改剪点、保存工程 | [用时间轴剪第一条视频](#用时间轴剪第一条视频) | 手工剪辑不需要 |
| 判断相邻镜头能否合并 | 预处理设置中的「合并模型」 | MobileNet 或 ViCLIP |
| 按事件筛选高光 | 选中有切片的剪辑轨，运行「高级处理」 | 本地 WeMM 或自行配置的云端服务 |

## 直接安装

在 **WSL2 的 x86-64 Linux 终端**中操作。已有 Python 3.12 虚拟环境、pip 和 Git 时，激活环境后执行：

```sh
python -m pip install git+https://github.com/NonBee98/highlight-agent.git
highlight-agent
```

打开 [http://127.0.0.1:7860/](http://127.0.0.1:7860/)。`highlight-agent` 启动浏览器界面，`highlight` 是独立的命令行工具。程序只监听本机回环地址，不要通过反向代理或端口转发对外开放。

基础安装会拉取 Python 依赖和 [FFmpeg、ffprobe 离线工具包](https://pypi.org/project/portable-ffmpeg-full/)，不用再手动配置系统 `PATH`。首次处理媒体时会解压工具。基础安装不包含 CUDA、模型权重或示例视频，手工剪辑无需 API 密钥。安装来源是本仓库，不是 PyPI 上的同名项目。

### 没有虚拟环境，或打算修改源码

准备 Python 3.12、`venv`、pip 和 Git。安装脚本会在仓库中创建 `.venv`，不改系统 Python。

```sh
git clone https://github.com/NonBee98/highlight-agent.git
cd highlight-agent
bash scripts/install.sh
source .venv/bin/activate
highlight-agent
```

已在源码根目录并激活虚拟环境时，也可直接 `python -m pip install .`。开发时用 `python -m pip install -e .`，修改 Python 文件后重启即可。只用命令行时不需要启动 Web 服务。

### 界面与设备

- 首次启动不需要显卡。没有安装智能镜头切片依赖时，默认按场景变换切，已有的有效选择会保留。
- 在 **设置 → 通用 → 加速设备** 选择自动、指定显卡或 CPU。自动模式优先用各阶段支持的 GPU，不可用时可用 CPU。任务启动后不会跟随下拉框切换。指定卡失效时不换到另一张卡。预处理的部分步骤和 MobileNet 仍使用 CPU，硬件编码不代表模型已启用 GPU。
- 界面按原版网页缩放 125% 的显示大小适配。时间轴上左右滚轮或 Shift 加纵向滚轮用于平移，普通纵向滚轮缩放时间轴。

## 用时间轴剪第一条视频

1. **导入。** 拖入一段浏览器和 FFmpeg 都能解码的视频。第一次可以先用 H.264 编码的 MP4。
2. **切片。** 在时间轴用图钉标出边界，或选「按场景变换切」后点「开始预处理」。按关键帧切使用编码器写入的关键帧，不等于识别场景变化。质量筛选可能删去黑屏、静止或模糊部分。
3. **复查。** 点击左侧缩略图定位到切片，再点同一张可以取消选择。选中剪辑轨后可修剪、删除、撤销和重做。只想手工剪辑，可以直接导出。
4. **可选：选高光。** 配置好模型后，在「高级处理」中运行。分析对象是当前剪辑轨的全部切片，不只限于高亮的几片。先看有哪些事件，再观察和归类每片，最后判断哪些片段值得保留。开启「原轨道修改」才会改写当前剪辑轨；没有选出高光时保留原轨。
5. **保存或导出。** 要继续剪，用「保存项目」；要交付成片，选中目标剪辑轨，点左下角「下载视频」；只要剪点，用「导出 EDL」。监视器自带的下载入口保存的是当前播放的视频。

> **备份时请把 `.hproj` 和同目录的 `project_media/` 一起复制。** 工程文件记录编辑状态，不内嵌视频。`runs/` 是临时工作目录，启动时可能清理旧任务，不要把它当作工程备份。

## 命令行

激活安装时的虚拟环境后，可以在任意目录操作。把 `input.mp4` 换成本地视频路径。输出目录必须已存在，输出文件不能已存在。处理成功时标准输出为一行 JSON，失败时从标准错误读取原因。

用 `highlight devices` 查看设备。渲染命令可加 `--device cpu` 强制使用 CPU，或把 `cpu` 替换为设备列表中的 `key`。省略时默认自动选择。

### 直接按时间段剪辑

以下示例使用一条至少 4 秒的视频，保留开头 1.5 秒和第 3 秒到第 4 秒之间的画面。单位为秒，包含起点、不含终点。多个区间按时间排列，不能交叠。

```sh
highlight probe input.mp4
highlight render input.mp4 --range 0:1.5 --range 3:4 -o sample.mp4
```

### 先切片，再按剪点渲染

`preprocess` 按场景变换切片，生成净片和可编辑的 JSON 剪点表。可从 `cuts.json` 的 `clips` 数组删除不想保留的区间，然后渲染。**务必使用同一次生成的 `clean.mp4`**：如果原片开头删掉了几秒黑屏，净片的第 0 秒就不再是原片的第 0 秒。

```sh
highlight preprocess input.mp4 -o clean.mp4 --edl cuts.json
highlight render clean.mp4 --edl cuts.json -o highlights.mp4
```

### 自动选片

先查看参数。第二条命令需要完成下方的 WeMM 配置；如果没有片段入选，不会生成空视频。

```sh
highlight auto --help
highlight auto input.mp4 --wemm -o auto.mp4
```

命令行的云端模式需要显式指定 `--allow-cloud`。通过 `--provider` 选择服务商，用服务商对应的环境变量或 `--key-stdin` 提供密钥。`--wemm` 与 `--allow-cloud` 不能同时使用。云端服务会收到采样画面和文本，可能产生费用。只处理有权使用的素材，不要在命令行参数、日志或仓库中粘贴密钥。服务商配置见 [agent/config.py](src/highlight_agent/agent/config.py)。

## 可选模型

在 **设置 → 通用 → 本地模型** 检查缺项，点击安装对应权重。模型权重和 Python 运行库是两项独立依赖。仅使用与本版本校验值一致的官方文件，不要关闭文件校验。

| 功能 | 模型及位置 |
| --- | --- |
| 相邻切片快速合并 | MobileNetV3-Small，保存在应用数据目录的 `assets/shot_features.onnx`。仓库里的 `mobile_graph.bin` 只是转换用的图结构。 |
| 精细合并 | [ViCLIP-B/16](https://huggingface.co/OpenGVLab/ViCLIP-B-16-hf)，`/mnt/e/cache/highlight_viclip_runtime`。只在可合并候选通过边界检查后才调用。 |
| 本地高级处理 | [WeMM-Video-2B](https://huggingface.co/tencent/WeMM-Video-2B)，`/mnt/e/models/WeMM-Video-2B`。 |

**按需安装本地推理环境。** ViCLIP 和 WeMM 使用独立的 Python 环境，避免和界面依赖冲突。安装脚本面向 WSL2，需要 `/mnt/e` 可写和 `libseccomp.so.2`。检测到兼容 CUDA 12.9 且支持原生 BF16 的 NVIDIA 显卡时优先安装 CUDA 版，否则安装 CPU 版。可加 `--cpu` 指定 CPU 运行库。基础剪辑不需要此步骤。在源码根目录执行：

```sh
bash scripts/install-ai.sh
```

该脚本只安装推理依赖，模型权重仍需在界面中自行选择安装。智能镜头切片是另一项可选功能，需要在主环境中另装 `transnetv2-pytorch` 和匹配的 PyTorch。

## 项目结构

```text
highlight-agent/
├── pyproject.toml               包信息、构建配置、两个命令行入口
├── requirements.txt             基础依赖
├── requirements-wemm.txt        独立推理环境的依赖
├── scripts/
│   ├── install.sh               创建虚拟环境并安装编辑器
│   └── install-ai.sh            按需安装本地推理依赖
├── src/highlight_agent/
│   ├── entrypoints.py           启动界面与命令行
│   ├── app.py                   Gradio 界面与任务调度
│   ├── highlight_cli.py         参数检查、批处理与文件输出
│   ├── nle_assets.py            时间轴交互和样式
│   ├── ui_scale.py              网页缩放和紧凑布局
│   ├── clip_gallery.py          切片缩略图
│   ├── scene_ui.py              场景分析与剪辑轨衔接
│   ├── weight_manager.py        模型下载和完整性校验
│   ├── agent/
│   │   ├── acceleration.py      设备枚举与任务选卡
│   │   ├── hardware_video.py    视频编码与设备校验
│   │   ├── preprocess.py        质量筛选与切片
│   │   ├── shot_merge.py        相邻切片合并
│   │   ├── scene_highlight.py   场景识别、主片选择与复核
│   │   ├── scene_backend.py     本地和云端模型调用
│   │   ├── project_store.py     工程存取
│   │   └── track_video.py       按剪点渲染成片
│   └── assets/                  内置图标与模型转换图结构
├── tests/                       安装与剪辑冒烟测试
└── THIRD_PARTY_NOTICES.txt      第三方图标声明
```

代码入口：[界面](src/highlight_agent/app.py) · [CLI](src/highlight_agent/highlight_cli.py) · [预处理](src/highlight_agent/agent/preprocess.py) · [选片](src/highlight_agent/agent/scene_highlight.py) · [渲染](src/highlight_agent/agent/track_video.py)

**数据和代码分开。** 默认数据目录为 `~/.local/share/highlight-agent`。启动前可将 `HIGHLIGHT_HOME` 指向可写的绝对路径。已有独立推理环境时，可以用 `HIGHLIGHT_WEMM_PYTHON` 指定它的 Python 解释器绝对路径。不要把工程、密钥或权重放进 `site-packages`。从旧源码布局升级时，保留原来的工作目录和工程媒体，新版不会自动搬移这些文件。

## 安装验证

在源码根目录激活虚拟环境，运行下列命令。界面脚本测试需要 Node.js；未安装时会跳过这部分测试，编辑器本身不需要 Node.js。

```sh
python -m pip check
python -m unittest discover -s tests -v
```

## 常见问题

| 现象 | 检查项 |
| --- | --- |
| 预处理没有调用 ViCLIP | 先看日志。没有满足片长和边界条件的相邻候选时，不需要运行视觉模型。 |
| 视频能导入，但预览无法播放 | 确认浏览器支持视频和音频编码，试用 H.264 + AAC 的 MP4。 |
| 找不到 `highlight` | 激活安装时的虚拟环境。运行 `python -m pip show highlight-agent` 检查安装位置。 |
| 导出报错 | 确认虚拟环境可写、输出目录可写且文件系统支持硬链接。命令行输出文件请使用新名字。 |
| 保存的工程找不到素材 | 检查 `.hproj` 旁边的 `project_media/` 是否完整，里面的目录和文件名是否保持原样。 |

下载前请阅读各模型、依赖及媒体工具的许可和使用条件。图标声明见 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
