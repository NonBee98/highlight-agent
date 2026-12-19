# Highlight Agent · 本地视频剪辑器

把一段长视频剪成可逐片复查的时间轴。可以自己标记起止帧，也可以先按场景或关键帧切片，再让模型从当前剪辑轨选出高光。分析结果默认写入新轨道，方便对照、修剪和撤销。

**1.3.0 源码版** · Python 3.12 · Windows x64 · Linux x86-64 · Intel Mac

同一套编辑器、时间轴和命令行。预处理可以指定目标切片数，ViCLIP 提取视频特征，WeMM 根据画面和声音选高光。模型运行库与权重按需安装，不影响基础剪辑。

[直接安装](#直接安装) · [第一次剪辑](#用时间轴剪第一条视频) · [命令行](#命令行) · [可选模型](#可选模型) · [项目结构](#项目结构)

| 你想做什么 | 从哪里开始 | 是否需要模型 |
| --- | --- | --- |
| 截取几段已知时间的视频 | [直接按时间段剪辑](#直接按时间段剪辑) | 不需要 |
| 看缩略图、改剪点、保存工程 | [用时间轴剪第一条视频](#用时间轴剪第一条视频) | 手工剪辑不需要 |
| 判断相邻镜头能否合并 | 预处理设置中的「合并模型」 | MobileNet 或 ViCLIP |
| 按事件筛选高光 | 选中有切片的剪辑轨，运行「高级处理」 | 本地 WeMM 或自行配置的云端服务 |

## 直接安装

三端共用同一份源码。Windows 原生运行，无需 WSL。Linux 也可运行在 WSL2 中。进入独立 Python 3.12 环境后执行：

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip
highlight-agent
```

打开 [http://127.0.0.1:7860/](http://127.0.0.1:7860/)。`highlight-agent` 启动浏览器界面，`highlight` 是独立的命令行工具。程序只监听本机回环地址，不要通过反向代理或端口转发对外开放。

基础安装会拉取 Python 依赖和 [FFmpeg、ffprobe 离线工具包](https://pypi.org/project/portable-ffmpeg-full/)，不用再手动配置系统 `PATH`。首次处理媒体时会解压工具。基础安装不包含 CUDA、模型权重或示例视频，手工剪辑无需 API 密钥。安装来源是本仓库，不是 PyPI 上的同名项目。

### Windows x64

在 PowerShell 中使用上面的两条命令。如果装了多个 Python，确认 `python` 来自当前 3.12 环境。若命令目录不在 PATH，可用 `python -m highlight_agent` 启动。如果默认端口被 WSL 或其他进程占用，用 `highlight-agent --port 7861` 并打开 `http://127.0.0.1:7861/`。不要为切换版本而停止正在剪辑的服务。

编辑器不要求系统安装 CUDA。使用 WeMM 或 ViCLIP 时，选择 CPU 或兼容的 NVIDIA 显卡。NVENC、QSV 和 AMF 是视频编码器，能硬件导出不代表可以运行 CUDA 推理。

### Intel Mac

使用 macOS 13 及以上版本和 x86-64 Python 3.12。若 Python 报告的是兼容版本 10.16，程序会向系统查询实际版本，无需更改全局环境变量。

如果此前遇到 `Failed building wheel for opencv-python-headless`，请使用本版的完整依赖清单重装，不要先安装最新版 OpenCV。若镜像源缺包，换用官方 PyPI。新开终端后需要重新激活虚拟环境，也可直接用 `.venv/bin/highlight-agent` 启动。程序不自动打开网页，请用浏览器访问上方本机地址。

Intel Mac 的 WeMM 和 ViCLIP 使用 CPU。VideoToolbox 只用于视频编码。不要把 Linux 的 CUDA 环境复制到 Mac，也不要在编辑器环境中直接安装最新版 PyTorch。

### 可选：源码开发

以下是 Linux、WSL2 和 Intel Mac 的开发流程。在项目根目录运行，脚本会创建 `.venv`，不改系统 Python。

```sh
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

### 控制预处理的切片数

打开 **预处理设置 → 切片合并 → 目标切片数**。设为 `0` 时仍按余弦相似度阈值自动合并。设为正整数时，按目标数合并相邻片段，优先保留画面变化大的剪点。此时相似度用于排序，不再用阈值阻止合并。

例如，初切有 14 段，设为 `8` 会尝试合成 8 段，再交给高级处理。只调整剪点，不另删画面。目标数不是最终高光数量。数值太小可能把不同动作放进同一段，建议先复查缩略图和边界。目标高于现有段数时不会为凑数拆片。删减接缝、片长限制或缺少可用特征可能使实际数量与目标不同，请查看预处理日志。

### 批量生成

**设置 → 高级处理 → 批量生成** 默认开启，也可以从高级处理旁的齿轮进入。关闭后按原顺序逐片处理。选择会保存，改动从下一次运行生效。

本地 WeMM 在支持 BF16 的 CUDA 显卡上一次处理两个切片。先分别观察各自的画面和声音，再用每片自己的描述匹配事件。两片不会拼成一段输入。CPU、落单的切片和未通过显存预检的批次仍逐条处理。云端路线、单片评估和主片比选不使用这个开关。

批量和逐条生成的措辞或细节可能不同，后续选片也可能受影响。需要和逐条结果对照时，关闭开关后选中原剪辑轨重新运行。

### WeMM 如何选主片

同一事件的候选切片不必相邻。WeMM 按需双向比选，每次选两片，交换位置再比一次。有争议就补比；一旦确定主片，就跳过不影响结果的比较。仍无法选出唯一主片时，留待人工复核。

补片检查不变：只检查同一事件中能与主片无缝相接的邻片，仅给建议，不自动合并。只有审核通过的主片才写入剪辑轨。日志列出实际比较对数和各事件全部候选组合的总对数，每对只计一次，不含补片检查。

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

在 `preprocess` 命令中加 `--target-clips 8` 可指定预处理目标数。省略时仍使用原来的自动合并逻辑。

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
| 精细合并 | [ViCLIP-B/16](https://huggingface.co/OpenGVLab/ViCLIP-B-16-hf)，运行目录下的 `viclip/`。 |
| 本地高级处理 | [WeMM-Video-2B](https://huggingface.co/tencent/WeMM-Video-2B)，运行目录下的 `models/WeMM-Video-2B/`。 |

**Linux / WSL2 的本地 AI。** 基础剪辑不需要安装推理环境。需要时，在设置中准备本地运行库，或在已安装的 Python 环境中执行下方命令。系统会为智能镜头切和 WeMM / ViCLIP 分别创建环境，不修改编辑器的依赖。驱动兼容 CUDA 12.9 且显卡支持原生 BF16 时优先选择 CUDA，否则用 CPU。也可用 `--cpu` 或 `--cuda` 明确指定。完成后重启编辑器，单独选择需要下载的模型。

```sh
python -m highlight_agent.bootstrap --auto
```

**可选：离线重装。** Linux / WSL2 可用 `python -m highlight_agent.bootstrap --cpu --prepare-only --bundle ./offline` 准备完整 CPU 依赖，CUDA 环境改用 `--cuda`，Intel Mac 编辑器使用 `--editor-only`。保留同版源码 ZIP 和依赖目录。在相同平台、相同 Python 版本的全新源码目录运行 `python install.py --cpu --offline --bundle ./offline`，选择与准备时相同的模式。已有环境不会被覆盖。依赖包不包含另行下载的模型或系统显卡驱动。

## 项目结构

```text
highlight-agent/
├── pyproject.toml               包信息、构建配置、两个命令行入口
├── requirements.txt             基础依赖
├── requirements-wemm.txt        指向包内的推理依赖清单
├── install.py                   可选的 Python 自举与离线重装入口
├── scripts/
│   ├── install.sh               创建虚拟环境并安装编辑器
│   └── install-ai.sh            按需安装本地推理依赖
├── src/highlight_agent/
│   ├── entrypoints.py           启动界面与命令行
│   ├── bootstrap.py             独立环境和离线依赖缓存
│   ├── ai_bundle.py             CPU 与 CUDA 依赖校验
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
│   │   ├── target_merge.py      受时间边界约束的目标数聚类
│   │   ├── scene_anchor.py      按需双向比选与补片证据
│   │   ├── wemm_pool.py         预读与空闲回收
│   │   ├── wemm_batch.py        WeMM 双条生成与显存预检
│   │   ├── scene_highlight.py   场景识别、主片选择与复核
│   │   ├── scene_backend.py     本地和云端模型调用
│   │   ├── project_store.py     工程存取
│   │   └── track_video.py       按剪点渲染成片
│   └── assets/                  内置图标与模型转换图结构
├── tests/                       安装与剪辑冒烟测试
└── THIRD_PARTY_NOTICES.txt      第三方图标声明
```

代码入口：[界面](src/highlight_agent/app.py) · [CLI](src/highlight_agent/highlight_cli.py) · [预处理](src/highlight_agent/agent/preprocess.py) · [选片](src/highlight_agent/agent/scene_highlight.py) · [渲染](src/highlight_agent/agent/track_video.py)

**数据和代码分开。** Linux 默认使用 `~/.local/share/highlight-agent`，Windows 使用 `%LOCALAPPDATA%\highlight-agent`，macOS 使用 `~/Library/Application Support/highlight-agent`。启动前可将 `HIGHLIGHT_HOME` 指向可写的绝对路径。Linux 全新安装的模型运行目录默认与数据目录相同，可用 `HIGHLIGHT_RUNTIME_ROOT` 指定。使用外部 `HIGHLIGHT_WEMM_PYTHON` 解释器且未指定运行目录时保留旧版 WSL 路径。不要把工程、密钥或权重放进 `site-packages`。升级时请保留原工作目录和工程媒体，新版不会自动搬移这些文件。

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
| 找不到 `highlight` 或 `highlight-agent` | 激活安装时的虚拟环境。运行 `python -m pip show highlight-agent` 检查安装位置。只看到 `Successfully built` 不表示安装完成。 |
| 导出报错 | 确认虚拟环境可写、输出目录可写且文件系统支持硬链接。命令行输出文件请使用新名字。 |
| 保存的工程找不到素材 | 检查 `.hproj` 旁边的 `project_media/` 是否完整，里面的目录和文件名是否保持原样。 |

下载前请阅读各模型、依赖及媒体工具的许可和使用条件。图标声明见 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
