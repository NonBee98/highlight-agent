# Highlight Agent · 本地视频剪辑器

把一段长视频剪成可逐片复查的时间轴。可以自己标记起止帧，也可以先按场景或关键帧切片，再让模型从当前剪辑轨选出高光。分析结果默认写入新轨道，方便对照、修剪和撤销。

**1.3.1 源码版** · Python 3.12 · Windows x64 · Linux x86-64 · Intel Mac

中间是视频和时间轴。左边放工具和缩略图，右边看切片信息和日志。两边都可以收起。

[直接安装](#直接安装) · [第一次剪辑](#用时间轴剪第一条视频) · [命令行](#命令行) · [可选模型](#可选模型) · [项目结构](#项目结构)

| 你想做什么 | 从哪里开始 | 是否需要模型 |
| --- | --- | --- |
| 截取几段已知时间的视频 | [直接按时间段剪辑](#直接按时间段剪辑) | 不需要 |
| 看缩略图、改剪点、保存工程 | [用时间轴剪第一条视频](#用时间轴剪第一条视频) | 手工剪辑不需要 |
| 判断相邻镜头能否合并 | 设置 → 预处理 → 合并相邻切片 | 默认精细 ViCLIP，可选极速 MobileNet |
| 按事件筛选高光 | 选中有切片的剪辑轨，运行「高级处理」 | 默认本地 WeMM，只有主动选择才使用云端 |

## 直接安装

**全新安装**：用 64 位 Python 3.12，下载并解压 [本版源码 ZIP](https://github.com/NonBee98/highlight-agent/archive/refs/tags/v1.3.1.zip)，在解压目录运行：

```sh
python install.py
```

安装器新建 `.venv`，用 pip 安装编辑器和 FFmpeg，接着安装并校验独立的 PyTorch 运行库。**等安装完成再打开编辑器**。Windows 运行 `.\.venv\Scripts\highlight-agent.exe`，Linux 和 Intel Mac 运行 `.venv/bin/highlight-agent`。安装器不会覆盖已有 `.venv`。

**按设备安装**：Windows 和 Linux 会检查可用的 NVIDIA 显卡、驱动和模型所需的 BF16 支持。兼容时优先安装 CUDA 版，其他情况安装 CPU 版。Intel Mac 使用 CPU。没有可用 GPU 时，自动模式仍在本机运行 ViCLIP 和 WeMM，不会转到云端。已保存的模型和设备选择会保留。只需手工剪辑时可用 `python install.py --editor-only`。

**以后加装显卡**：关闭编辑器，安装好显卡驱动后，在编辑器的 Python 环境中再运行 `python -m highlight_agent.bootstrap --auto`。Windows 源码安装可直接运行 `.\.venv\Scripts\python.exe -m highlight_agent.bootstrap --auto`。检测到兼容显卡后会单独安装 CUDA 版，校验成功才启用，保留原来的受管 CPU 环境。重新启动后把「加速设备」设为「自动」。已有 CUDA 版在没有显卡时也能使用 CPU。不会改写外置解释器或未受管理的旧环境。

### 直接用 pip 或升级

三端共用同一份源码，Windows 无需 WSL。激活独立的 Python 3.12 环境，先装编辑器，再在启动前准备推理依赖：

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/tags/v1.3.1.zip
python -m highlight_agent.bootstrap --auto
highlight-agent
```

打开 [http://127.0.0.1:7860/](http://127.0.0.1:7860/)。`highlight-agent` 启动浏览器界面，`highlight` 是独立的命令行工具。程序只监听本机回环地址，不要通过反向代理或端口转发对外开放。

也可以把命令末尾的网址换成本地源码 ZIP 路径，无须先解压。安装时 pip 会拉取编辑器依赖和 [FFmpeg、ffprobe 离线工具包](https://pypi.org/project/portable-ffmpeg-full/)，不需要额外安装器。请使用这份源码，不要安装 PyPI 上的同名项目。

单独执行 pip 命令只装编辑器。正常启动只检查本地环境，不自动安装 PyTorch。模型权重不随源码分发，可以在设置中提前下载，也可以等任务用到时再下载。

### Windows x64

如果装了多个 Python，确认 `python` 来自当前 3.12 环境。若命令目录不在 PATH，可用 `python -m highlight_agent` 启动。如果默认端口被 WSL 或其他进程占用，用 `highlight-agent --port 7861` 并打开 `http://127.0.0.1:7861/`。不要为切换版本而停止正在剪辑的服务。

编辑器不要求系统安装 CUDA。使用 WeMM 或 ViCLIP 时，选择 CPU 或兼容的 NVIDIA 显卡。NVENC、QSV 和 AMF 是视频编码器，能硬件导出不代表可以运行 CUDA 推理。

### Intel Mac

使用 macOS 13 及以上版本和 x86-64 Python 3.12。若 Python 报告的是兼容版本 10.16，程序会向系统查询实际版本，无需更改全局环境变量。

如果此前遇到 `Failed building wheel for opencv-python-headless`，请使用本版的完整依赖清单重装，不要先安装最新版 OpenCV。若镜像源缺包，换用官方 PyPI。新开终端后需要重新激活虚拟环境，也可直接用 `.venv/bin/highlight-agent` 启动。程序不自动打开网页，请用浏览器访问上方本机地址。

Intel Mac 的 WeMM 和 ViCLIP 使用 CPU。VideoToolbox 只用于视频编码。不要把 Linux 的 CUDA 环境复制到 Mac，也不要在编辑器环境中直接安装最新版 PyTorch。

### 可选：源码开发

以下是 Linux、WSL2 和 Intel Mac 的开发流程。在项目根目录运行，脚本会创建 `.venv`，并在安装阶段准备独立 PyTorch 环境，不改系统 Python。

```sh
bash scripts/install.sh
source .venv/bin/activate
highlight-agent
```

已在源码根目录并激活虚拟环境时，也可直接 `python -m pip install .`。开发时用 `python -m pip install -e .`，修改 Python 文件后重启即可。只用命令行时不需要启动 Web 服务。

### 界面与设备

- 设置改完自动保存。输入撤销步数后点别处或关闭设置即可生效。调低上限会清除较早的操作记录。已开始的任务不会中途改用新参数。
- 首次启动不需要显卡。没有安装智能镜头切片依赖时，默认按场景变换切，已有的有效选择会保留。
- 在 **设置 → 通用 → 加速设备** 选择自动、指定显卡或 CPU。自动模式优先用各阶段支持的 GPU，不可用时可用 CPU。任务启动后不会跟随下拉框切换。指定卡失效时不换到另一张卡。预处理的部分步骤和 MobileNet 仍使用 CPU，硬件编码不代表模型已启用 GPU。
- 窗口变宽时，左右栏不会无限扩张，更多空间留给预览和时间轴。时间轴上左右滚轮或 Shift 加纵向滚轮用于平移，普通纵向滚轮缩放时间轴。
- 点侧栏开关收起或展开。拖动分隔条调节栏宽和时间轴高度，双击复位。浏览器允许本地存储时会记住布局。

## 用时间轴剪第一条视频

1. **导入。** 拖入一段浏览器和 FFmpeg 都能解码的视频。第一次可以先用 H.264 编码的 MP4。
2. **切片。** 在时间轴用图钉标出边界，或选「按场景变换切」后点「开始预处理」。按关键帧切使用编码器写入的关键帧，不等于识别场景变化。质量筛选可能删去黑屏、静止或模糊部分。
3. **复查。** 点击左侧缩略图定位到切片，再点同一张可以取消选择。选中剪辑轨后可修剪、删除、撤销和重做。只想手工剪辑，可以直接导出。
4. **可选：选高光。** 在「高级处理」中点「开始运行」。分析对象是当前剪辑轨的全部切片，不只限于高亮的几片。默认把高光放到新轨，只有勾选覆盖选项才会替换当前剪辑轨。没有选出高光时保留原轨。
5. **保存或导出。** 「保存项目」方便下次继续剪。点「生成成片」预览剪辑结果，或点「下载视频」把当前剪辑轨存成 MP4。「导出剪辑表」只保存剪点和标注，不含视频。预览区的下载按钮保存的是当前播放的视频。

> **备份时请把 `.hproj` 和同目录的 `project_media/` 一起复制。** 工程文件记录编辑状态，不内嵌视频。`runs/` 是临时工作目录，启动时可能清理旧任务，不要把它当作工程备份。

### 控制预处理的切片数

打开 **设置 → 预处理 → 合并数量与相似度 → 目标切片数**。设为 `0` 时按相似度自动合并。设为正整数时，按目标数合并相邻片段，优先保留画面变化大的剪点。此时相似度用于排序，不再用阈值阻止合并。

例如，初切有 14 段，设为 `8` 会尝试合成 8 段，再交给高级处理。只调整剪点，不另删画面。目标数不是最终高光数量。数值太小可能把不同动作放进同一段，建议先复查缩略图和边界。目标高于现有段数时不会为凑数拆片。删减接缝、片长限制或缺少可用特征可能使实际数量与目标不同，请查看预处理日志。

### 批量生成

选择「本地小模型」，打开 **设置 → 高级处理 → 选片说明与性能**，就能看到「批量生成」。它默认开启，关闭后按原顺序逐片处理。选择会自动保存，下次运行生效。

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

`preprocess` 和 `auto` 默认使用 ViCLIP 精细合并，加 `--merge-encoder mobilenet` 可改为极速模式。`auto` 默认使用本地 WeMM 选片，无需云端密钥。如果没有片段入选，不会生成空视频。

```sh
highlight auto --help
highlight auto input.mp4 -o auto.mp4
```

命令行的云端模式需要显式指定 `--allow-cloud`。通过 `--provider` 选择服务商，用服务商对应的环境变量或 `--key-stdin` 提供密钥。`--wemm` 与 `--allow-cloud` 不能同时使用。云端服务会收到采样画面和文本，可能产生费用。只处理有权使用的素材，不要在命令行参数、日志或仓库中粘贴密钥。服务商配置见 [agent/config.py](src/highlight_agent/agent/config.py)。

## 可选模型

- **提前下载**：打开 **设置 → 通用 → 本地模型**，选择模型，点「下载或检查」。面板显示进度，结果写入右侧日志。点「取消下载」可以停止下载。只想看本机缺哪些文件，点「检查状态」。
- **运行时下载**：不必先打开设置。任务需要某个模型时，程序会补齐缺少的文件并继续处理。仅导入视频、浏览设置或播放不会下载模型权重。精细合并也要先用 MobileNet 检查切片，实际需要比较候选时才取 ViCLIP。本地高级处理和本地单片评估会用到 WeMM。
- **网络停顿**：进度停在已收到的数据量，等待提示会显示持续时间。短暂断线后会自动重试，服务器支持时从已收到的位置继续。本次重试仍会校验完整文件。手动取消后不会自动重试。
- **手动下载**：在同一面板展开「保存位置与手动下载」，查看所选模型的文件夹和官网链接。下载失败时也可直接点「官网手动下载」。按提示放好文件后点「下载或检查」或「重试下载」。文件损坏时先移走备份。下载模型不会上传视频，也不会自动改用云端。

| 功能 | 模型及位置 |
| --- | --- |
| 相邻切片快速合并 | [MobileNetV3-Small](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) 放进 `assets/`，保留原名。检查通过后编辑器会生成 `shot_features.onnx`，不要自行改后缀。 |
| 精细合并 | [ViCLIP-B/16](https://huggingface.co/OpenGVLab/ViCLIP-B-16-hf/tree/8484a9cb5b1b86e43c3ded53abe7485f52d8b789) 的 `model.safetensors` 改名为 `viclip.safetensors`，放进 `viclip/`。Linux 还需按面板提示放入 `viclip_vision.py`。 |
| 本地高级处理 | [WeMM-Video-2B](https://huggingface.co/tencent/WeMM-Video-2B/tree/f569414674a7452f60352c2981ee68f7c548e7f8) 按面板所列文件原名放进 `models/WeMM-Video-2B/`，无需自行打开或运行这些文件。 |

**安装与离线使用。** 如果之前只安装了编辑器，可用上面的 `bootstrap --auto` 补齐推理依赖。Linux 的智能镜头切使用单独的依赖环境。仅在希望启动时自动补装缺失的运行库时，设置 `HIGHLIGHT_AUTO_RUNTIME=1`。设置 `HIGHLIGHT_OFFLINE=1` 或 `HF_HUB_OFFLINE=1` 可禁止自动联网补齐运行库和模型，使用前请先准备所需文件。

**可选：离线重装。** Linux / WSL2 可用 `python -m highlight_agent.bootstrap --cpu --prepare-only --bundle ./offline` 准备完整 CPU 依赖，CUDA 环境改用 `--cuda`，Intel Mac 编辑器使用 `--editor-only`。保留同版源码 ZIP 和依赖目录。在相同平台、相同 Python 版本的全新源码目录运行 `python install.py --cpu --offline --bundle ./offline`，选择与准备时相同的模式。已有环境不会被覆盖。依赖包不包含另行下载的模型或系统显卡驱动。

## 项目结构

```text
highlight-agent/
├── pyproject.toml               包信息、构建配置、两个命令行入口
├── requirements.txt             基础依赖
├── requirements-wemm.txt        指向包内的推理依赖清单
├── install.py                   完整安装入口，自动选 CPU 或 CUDA
├── scripts/
│   ├── install.sh               创建虚拟环境并安装编辑器
│   └── install-ai.sh            按需安装本地推理依赖
├── src/highlight_agent/
│   ├── entrypoints.py           启动界面与命令行
│   ├── windows_install.py       Windows 源码安装
│   ├── runtime_setup.py         本机运行库检查与手动补装
│   ├── bootstrap.py             独立环境和离线依赖缓存
│   ├── ai_bundle.py             CPU 与 CUDA 依赖校验
│   ├── app.py                   Gradio 界面与任务调度
│   ├── highlight_cli.py         参数检查、批处理与文件输出
│   ├── nle_assets.py            时间轴交互和样式
│   ├── ui_scale.py              网页缩放和界面样式组合
│   ├── desktop_layout.py        预览、时间轴和侧栏布局
│   ├── workspace_split.py       侧栏收起、尺寸调整和复位
│   ├── clip_gallery.py          切片缩略图
│   ├── scene_ui.py              场景分析与剪辑轨衔接
│   ├── weight_ui.py             设置中的模型下载、进度与日志
│   ├── model_guide.py           保存位置和手动下载指引
│   ├── model_fetch.py           按需准备模型和协调下载
│   ├── weight_manager.py        官方文件下载和完整性校验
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
