# 用 highlight 剪视频

## 截取开头 1.5 秒和第 3 到第 4 秒

激活[安装时的虚拟环境](install.md)，在当前目录放一段至少 4 秒的 `input.mp4`。不用启动浏览器界面，也不需要模型。

```sh
highlight probe input.mp4
highlight render input.mp4 --range 0:1.5 --range 3:4 -o sample.mp4
```

`probe` 只读视频，打印时长 `duration`、宽高 `width` 和 `height`、帧率 `fps`、有无音轨 `has_audio`。`render` 把两段依次拼成 `sample.mp4`，中间的画面不保留。

- `--range 起点:终点` 用秒，可写小数，含起点、不含终点。每段起点要早于终点，终点不能超过视频时长。按时间顺序重复指定，区间可以相接，不能重叠。
- `-o` 和 `--output` 都指定输出 MP4。只用本地路径，不接受网址或网络共享路径。相对路径从当前目录算起。
- 输出目录要事先建好，输出文件必须用新名字。再次运行时记得改名，另存的 JSON 也不会覆盖已有文件。

## 先切片，删掉不想要的段落

```sh
highlight preprocess input.mp4 -o clean.mp4 --edl cuts.json
```

`preprocess` 按场景变换切片，筛掉黑屏、长时间静止或模糊的画面，输出净片 `clean.mp4`。加上 `--edl cuts.json` 会另存净片的剪点。打开 `cuts.json`，从 `clips` 数组删去不要的区间，至少留一段，再运行：

```sh
highlight render clean.mp4 --edl cuts.json -o highlights.mp4
```

`highlights.mp4` 只包含表中保留的段落。**请用同一次预处理生成的 `clean.mp4`。** 如果片头去掉了 2 秒黑屏，净片的第 0 秒就对应原片的第 2 秒。把这份表套到 `input.mp4` 上会剪错位置。

`render` 的 `--edl` 和 `--range` 必须二选一。剪点表用 UTF-8 JSON，可以直接写区间数组，也可以把数组放在 `clips` 字段里。`start` 和 `end` 都用数字，顺序和范围要求与 `--range` 相同。视频路径由命令指定，表内的标注不影响渲染。

## 把预处理结果合到指定段数

```sh
highlight preprocess input.mp4 --target-clips 8 --merge-encoder mobilenet -o clean8.mp4 --edl cuts8.json
```

这次用 MobileNet 合并相邻段，尽量在 `cuts8.json` 里保留 8 段。`clean8.mp4` 仍包含质量筛选后留下的画面。合并只调整剪点。

以下选项同时适用于 `preprocess` 和 `auto`：

| 选项 | 作用 |
| --- | --- |
| `--merge-encoder none` | 不合并相邻段，保留短片段，忽略目标数。不调用合并模型。质量筛选仍生效 |
| `--target-clips 0` | 默认按相似度阈值合并 |
| `--merge-continuity` | 默认关闭。相邻两段的首尾帧相似度不足时，用已有的多帧样本复核边界，组内各段的中心相似度仍须达标。仅在启用合并且 `--target-clips` 为 `0` 时生效 |
| `--target-clips N` | `N` 取 `1` 到 `9999` 的整数。优先合并相似的相邻段，不再用阈值阻止合并，也不会为了凑数拆片 |
| `--merge-encoder viclip` | 默认精细合并。先用 MobileNet 检查候选，需要进一步比较时才用 ViCLIP |
| `--merge-encoder mobilenet` | 极速合并，跳过 ViCLIP。不会改变 `auto` 用来选高光的模型 |

预处理不会跨过删减留下的接缝合并。片长限制或缺少可用特征也会影响段数。用 `segments` 看实际段数，指定正数目标并启用合并时看 `target_note`。`merge_fallback` 为 `true` 表示视觉合并没能完成，原因见 `merge_note`。主动关闭合并时，`merge_disabled` 为 `true`。

```sh
highlight preprocess input.mp4 --merge-encoder none -o unmerged.mp4 --edl unmerged.json
```

## 在本机选高光

```sh
highlight auto input.mp4 -o auto.mp4
```

`auto` 先预处理，再用本地 WeMM 从全部切片中按事件选片，最后只保存 `auto.mp4`。默认无需密钥，显式加 `--wemm` 也一样。本地模型不可用时不会改用云端。没有片段入选时返回错误，不生成空视频。

`--target-clips` 控制送去分析的段数，不能指定成片要留几段。WeMM 每个事件最多保留一段审核通过的主片。要逐段复查或保留多个版本，可用[时间轴编辑器](editing.md)。

### 检查设备

```sh
highlight devices
highlight render input.mp4 --device cpu --range 0:1.5 -o opening.mp4
```

第一条列出设备名称 `label` 和标记 `key`。第二条用 CPU 把开头 1.5 秒存为 `opening.mp4`。

`render`、`preprocess` 和 `auto` 都接受 `--device`。省略时用 `auto`，各阶段优先使用支持的 GPU。指定显卡时填列表里的 `key`，不要填显示名称。命令行不沿用或更改界面的选卡设置。硬件编码可用不代表显卡能运行 WeMM 或 ViCLIP。

### 检查或下载权重

```sh
highlight weights viclip
highlight weights wemm
```

这两条只查本地文件清单和大小，结果见 `status`。要校验文件并从官方来源补齐缺失的权重，运行：

```sh
highlight weights viclip --install
highlight weights wemm --install
```

`weights` 只接受 `viclip` 和 `wemm`，不会安装推理运行库。MobileNet 可在[编辑器的本地模型面板](editing.md)提前准备。便携版默认用 MobileNet，不含 ViCLIP 和 WeMM。

本地 `preprocess` 和本地 `auto` 可按需下载缺少的模型，下载不上传视频。要离线使用，先备齐[运行库](install.md)和权重，再设置 `HIGHLIGHT_OFFLINE=1` 或 `HF_HUB_OFFLINE=1` 禁止自动补齐。离线时不要指定云端处理或请求下载。

## 允许云端选片

只对有权交给服务商处理的素材使用 `--allow-cloud`。服务商会收到采样画面和文字，可能收费。云端命令不会替你下载预处理模型。

如果已通过环境变量 `KIMI_API_KEY` 提供密钥，可运行：

```sh
highlight auto input.mp4 --allow-cloud --provider kimi -o cloud.mp4
```

有片段入选时，结果保存为 `cloud.mp4`。省略 `--provider` 时使用 `volcengine`。

| `--provider` | 密钥环境变量 |
| --- | --- |
| `volcengine` | `VOLCENGINE_API_KEY` |
| `kimi` | `KIMI_API_KEY` |
| `dashscope` | `DASHSCOPE_API_KEY` |
| `zhipu` | `ZHIPU_API_KEY` |
| `openrouter` | `OPENROUTER_API_KEY` |

也可用 `--key-stdin` 从管道读取一行密钥，不接受在终端直接输入。不要把密钥写进命令参数、日志或仓库。`--provider` 和 `--key-stdin` 都要求显式指定 `--allow-cloud`，不能和 `--wemm` 混用。

## 在脚本里判断结果

- 退出码 `0`：处理成功，标准输出为一行 UTF-8 JSON，含 `ok` 和 `command`。`render` 和 `auto` 的 `clips` 是成片段数，`auto` 的 `scenes` 是识别出的事件数。
- 退出码 `2`：处理失败或取消，从标准错误读取一行 JSON，原因在 `error` 字段。先检查输入时长、输出目录和文件名，再检查模型或设备。
- `highlight --help` 列出命令，`highlight auto --help` 查看选片参数。帮助输出为文本。
