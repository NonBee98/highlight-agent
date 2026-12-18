# Highlight Agent

本机视频剪辑器。可以手工切片、按关键帧切分，或对当前剪辑轨做场景高光分析。默认把高级处理的结果放到新轨道；开启「原轨道修改」才会覆盖当前剪辑轨。支持撤销、重做、项目恢复、EDL 和视频导出。

## 启动源码版

面向 **Windows + WSL2，Linux x86-64，Python 3.12**。需要在 WSL 的 `PATH` 中提供 `ffmpeg` 和 `ffprobe`。建议使用空目录，不要把未备份的素材放到 `runs/`。只在本机使用，不要通过反向代理或端口转发对外开放。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python app.py
```

浏览器打开 `http://127.0.0.1:7860/`。默认绑定本机回环。手工编辑、按关键帧切片、场景切片、渲染不需要大模型。可选的智能镜头切片另需在主环境安装 `transnetv2-pytorch` 和匹配的 PyTorch。音视频容器需能被 FFmpeg 和浏览器解码。

### 使用

1. 拖入视频，手动建片或选择预处理策略。切片预览与时间轴联动，再点同一张缩略图取消选择。
2. 选中有切片的剪辑轨，再执行高级处理。开关位于通用设置和高级处理设置。没有结果时不删除原片。
3. 选中要导出的轨道，下载视频或导出 EDL。保存项目时保留 `.hproj` 与同目录的 `project_media/`。源码版 `runs/` 是临时工作目录，启动时可能清理旧任务，不能替代保存项目。

## 命令行

以下示例在仓库根目录运行，指定的输出文件必须不存在。只接受本地视频。预处理 EDL 对应**净片**，不是原片。

```sh
.venv/bin/python highlight_cli.py probe input.mp4
.venv/bin/python highlight_cli.py preprocess input.mp4 -o clean.mp4 --edl cuts.json
.venv/bin/python highlight_cli.py render clean.mp4 --edl cuts.json -o highlights.mp4
.venv/bin/python highlight_cli.py render input.mp4 --range 0:1.5 --range 3:4 -o sample.mp4
.venv/bin/python highlight_cli.py auto --help
```

`auto --wemm` 需要已装好的本机推理环境。云端模式必须显式授权，按所选服务商计费，会发送采样画面和文本。不要在命令行、日志或仓库中粘贴密钥。源码版支持本机环境变量，界面输入的密钥仅在当前进程生效。只在受信环境中处理拥有授权的素材。

## 可选模型

本仓库不分发模型、视频、历史工程和运行缓存。**设置 → 通用 → 本地模型** 可检查缺项，明确点击安装后才会下载对应模型。运行库需要另装。仅使用与本版本校验值一致的官方文件，不要关闭文件校验。

| 功能 | 模型及位置 |
| --- | --- |
| 相邻切片快速合并 | MobileNetV3-Small 特征，`assets/shot_features.onnx`。仓库内 `mobile_graph.bin` 是转换所需的图结构，不是模型权重。 |
| 精细合并 | [ViCLIP-B/16](https://huggingface.co/OpenGVLab/ViCLIP-B-16-hf)，`/mnt/e/cache/highlight_viclip_runtime`。只在可合并候选通过边界检查后才调用。 |
| 本地高级处理 | [WeMM-Video-2B](https://huggingface.co/tencent/WeMM-Video-2B)，`/mnt/e/models/WeMM-Video-2B`。 |

本地模型工作进程使用仓库下独立的 `.venv-wemm`、WSL2 NVIDIA 驱动、CUDA 和 `libseccomp.so.2`。需要挂载可写的 E 盘。本版本按固定布局校验模型快照和运行库。以下是独立 Python 环境的安装示例，仅在驱动支持对应 CUDA 版本时采用：

```sh
python3.12 -m venv .venv-wemm
.venv-wemm/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu129 torch==2.10.0 torchvision==0.25.0
.venv-wemm/bin/python -m pip install --only-binary=:all: -r requirements-wemm.txt
```

ViCLIP 还需要在空目录 `/mnt/e/cache/highlight_viclip_runtime/vendor` 安装原版 `einops==0.8.1` 和 `timm==1.0.22`。用 `pip install --only-binary=:all: --no-deps --target` 指定该目录，不要混入其他版本。下载前请阅读各模型、依赖及媒体工具的许可和使用条件。图标声明见 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
