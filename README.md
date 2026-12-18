# Highlight Agent · 本地视频剪辑器

把一段长视频剪成可逐片复查的时间轴。可以自己标记起止帧，也可以先按场景或关键帧切片，再让模型从当前剪辑轨选出高光。分析结果默认写入新轨道，方便对照、修剪和撤销。

**1.0.0 源码版** · 浏览器界面与命令行 · 面向 Windows + WSL2。仓库不含模型权重、视频素材、历史工程或打包好的运行环境。

| 你想做什么 | 从哪里开始 | 是否需要模型 |
| --- | --- | --- |
| 截取几段已知时间的视频 | [直接按时间段剪辑](#直接按时间段剪辑) | 不需要 |
| 看缩略图、改剪点、保存工程 | [用时间轴剪第一条视频](#用时间轴剪第一条视频) | 手工剪辑不需要 |
| 判断相邻镜头能否合并 | 预处理设置中的「合并模型」 | MobileNet 或 ViCLIP |
| 按事件筛选高光 | 选中有切片的剪辑轨，运行「高级处理」 | 本地 WeMM 或自行配置的云端服务 |

## 启动源码版

在 **WSL2 的 x86-64 Linux 终端**中操作，准备 Python 3.12、`venv`、Git，以及能从 `PATH` 调用的 `ffmpeg` 和 `ffprobe`。建议使用带 `libx264` 和 AAC 编码器的 FFmpeg 9 系列。只使用命令行时不需要启动 Web 服务。

```sh
git clone https://github.com/NonBee98/highlight-agent.git
cd highlight-agent
ffmpeg -version
ffprobe -version
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python app.py
```

打开 [http://127.0.0.1:7860/](http://127.0.0.1:7860/)。服务默认只监听本机回环地址，不要通过反向代理或端口转发对外开放。手工编辑、场景切片、按关键帧切片和渲染都不需要大语言模型。可选的智能镜头切片另需在主环境安装 `transnetv2-pytorch` 和匹配的 PyTorch。

## 用时间轴剪第一条视频

1. **导入。** 拖入一段浏览器和 FFmpeg 都能解码的视频。第一次可以先用 H.264 编码的 MP4。
2. **切片。** 在时间轴用图钉标出边界，或选「按场景变换切」后点「开始预处理」。按关键帧切使用编码器写入的关键帧，不等于识别场景变化。质量筛选可能删去黑屏、静止或模糊部分。
3. **复查。** 点击左侧缩略图定位到切片，再点同一张可以取消选择。选中剪辑轨后可修剪、删除、撤销和重做。只想手工剪辑，可以直接导出。
4. **可选：选高光。** 配置好模型后，在「高级处理」中运行。分析对象是当前剪辑轨的全部切片，不只限于高亮的几片。先看有哪些事件，再观察和归类每片，最后判断哪些片段值得保留。开启「原轨道修改」才会改写当前剪辑轨；没有选出高光时保留原轨。
5. **保存或导出。** 要继续剪，用「保存项目」；要交付成片，选中目标剪辑轨，点左下角「下载视频」；只要剪点，用「导出 EDL」。监视器自带的下载入口保存的是当前播放的视频。

> **备份时请把 `.hproj` 和同目录的 `project_media/` 一起复制。** 工程文件记录编辑状态，不内嵌视频。`runs/` 是临时工作目录，启动时可能清理旧任务，不要把它当作工程备份。

## 命令行

在仓库根目录运行以下命令。把 `input.mp4` 换成本地视频路径。输出目录必须已存在，输出文件不能已存在。成功时标准输出为一行 JSON，失败时从标准错误读取原因。

### 直接按时间段剪辑

以下示例使用一条至少 4 秒的视频，保留开头 1.5 秒和第 3 秒到第 4 秒之间的画面。单位为秒，包含起点、不含终点。多个区间按时间排列，不能交叠。

```sh
.venv/bin/python highlight_cli.py probe input.mp4
.venv/bin/python highlight_cli.py render input.mp4 --range 0:1.5 --range 3:4 -o sample.mp4
```

### 先切片，再按剪点渲染

`preprocess` 按场景变换切片，生成净片和可编辑的 JSON 剪点表。可从 `cuts.json` 的 `clips` 数组删除不想保留的区间，然后渲染。**务必使用同一次生成的 `clean.mp4`**：如果原片开头删掉了几秒黑屏，净片的第 0 秒就不再是原片的第 0 秒。

```sh
.venv/bin/python highlight_cli.py preprocess input.mp4 -o clean.mp4 --edl cuts.json
.venv/bin/python highlight_cli.py render clean.mp4 --edl cuts.json -o highlights.mp4
```

### 自动选片

先查看参数。第二条命令需要完成下方的 WeMM 配置；如果没有片段入选，不会生成空视频。

```sh
.venv/bin/python highlight_cli.py auto --help
.venv/bin/python highlight_cli.py auto input.mp4 --wemm -o auto.mp4
```

命令行的云端模式需要显式指定 `--allow-cloud`。通过 `--provider` 选择服务商，用服务商对应的环境变量或 `--key-stdin` 提供密钥。`--wemm` 与 `--allow-cloud` 不能同时使用。云端服务会收到采样画面和文本，可能产生费用。只处理有权使用的素材，不要在命令行参数、日志或仓库中粘贴密钥。服务商配置见 [agent/config.py](agent/config.py)。

## 可选模型

在 **设置 → 通用 → 本地模型** 检查缺项，点击安装对应权重。模型权重和 Python 运行库是两项独立依赖。仅使用与本版本校验值一致的官方文件，不要关闭文件校验。

| 功能 | 模型及位置 |
| --- | --- |
| 相邻切片快速合并 | MobileNetV3-Small 特征，`assets/shot_features.onnx`。仓库内 `mobile_graph.bin` 是转换所需的图结构，不是模型权重。 |
| 精细合并 | [ViCLIP-B/16](https://huggingface.co/OpenGVLab/ViCLIP-B-16-hf)，`/mnt/e/cache/highlight_viclip_runtime`。只在可合并候选通过边界检查后才调用。 |
| 本地高级处理 | [WeMM-Video-2B](https://huggingface.co/tencent/WeMM-Video-2B)，`/mnt/e/models/WeMM-Video-2B`。 |

ViCLIP 和 WeMM 使用仓库下独立的 `.venv-wemm` 和固定的 E 盘目录，需要 `/mnt/e` 可写并安装 `libseccomp.so.2`。WeMM 还需要支持 BF16 的 NVIDIA GPU、可用的 WSL2 GPU 驱动和匹配的 CUDA 运行库。以下示例适用于驱动支持 CUDA 12.9 的环境：

```sh
python3.12 -m venv .venv-wemm
.venv-wemm/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu129 torch==2.10.0 torchvision==0.25.0
.venv-wemm/bin/python -m pip install --only-binary=:all: -r requirements-wemm.txt
```

ViCLIP 还需要下面两个依赖。只对空的 `vendor` 目录执行一次，不要混装其他版本。

```sh
.venv-wemm/bin/python -m pip install --only-binary=:all: --no-deps --target /mnt/e/cache/highlight_viclip_runtime/vendor einops==0.8.1 timm==1.0.22
```

## 常见问题

| 现象 | 检查项 |
| --- | --- |
| 预处理没有调用 ViCLIP | 先看日志。没有满足片长和边界条件的相邻候选时，不需要运行视觉模型。 |
| 视频能导入，但预览无法播放 | 确认浏览器支持视频和音频编码，试用 H.264 + AAC 的 MP4。 |
| 导出报错 | 确认 `ffmpeg`、`ffprobe` 在同一终端可执行，输出目录可写，文件系统支持硬链接。命令行输出文件请使用新名字。 |
| 保存的工程找不到素材 | 检查 `.hproj` 旁边的 `project_media/` 是否完整，里面的目录和文件名是否保持原样。 |

## 源码入口

- [app.py](app.py) 和 [nle_assets.py](nle_assets.py)：浏览器界面、时间轴交互与任务调度。
- [highlight_cli.py](highlight_cli.py)：命令行参数、剪点检查和输出文件管理。
- [agent/preprocess.py](agent/preprocess.py) 和 [agent/shot_merge.py](agent/shot_merge.py)：质量筛选、切片与相邻片合并。
- [agent/scene_highlight.py](agent/scene_highlight.py) 和 [agent/scene_backend.py](agent/scene_backend.py)：场景分析与模型调用。
- [agent/project_store.py](agent/project_store.py) 和 [agent/track_video.py](agent/track_video.py)：工程存取与剪辑轨渲染。

下载前请阅读各模型、依赖及媒体工具的许可和使用条件。图标声明见 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
