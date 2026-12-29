# 用 highlight 按秒剪视频

![按秒剪视频，保留原声并输出 MP4。](examples/guide-cli.webp)

[首页](../README.md) · [截两段](#截取两段跳过中间的停顿) · [剪辑表](#剪点多时写成一份剪辑表) · [选高光](#让模型选片并输出-mp4) · [设备](#查设备和本地模型)

打开终端，激活[安装编辑器](install.md)时用的环境。把一段至少 12 秒、带原声的 `input.mp4` 放在当前目录。要试自动切片，选一段有动作、切换过几次镜头的视频。不用启动浏览器界面，按秒剪辑也不需要模型。

## 截取两段，跳过中间的停顿

假设第 1 到 4 秒是提问，第 7 到 10 秒是回答。先看时长和音轨，再把这两段接起来：

```sh
highlight probe input.mp4
highlight render input.mp4 --range 1:4 --range 7:10 -o interview.mp4
```

![保留提问和回答，导出约 6 秒。](examples/ranges.webp)

`probe` 只读文件。看 `duration`（秒）和 `has_audio`（有音轨时为 `true`），还可以查 `width`、`height` 和 `fps`。

`interview.mp4` 约 6 秒，播放到第 3 秒左右，画面和声音一起跳到回答。`render` 的结果里应有 `"clips": 2` 和 `"has_audio": true`。有多条音轨时取第一条，输出为 AAC；原片无音轨，成片也无音轨。

只留一段，例如从第 2 秒开始，剪到第 8.5 秒：

```sh
highlight render input.mp4 --range 2:8.5 -o trim.mp4
```

`trim.mp4` 约 6.5 秒。`8.5` 是**结束时间**，不是要截取的时长。

- `--range 起点:终点` 用秒，可写小数。含起点、不含终点。按时间顺序写，允许首尾相接，不能重叠、倒序或超出片长。`1:04` 表示从第 1 秒到第 4 秒，不是 1 分 4 秒。
- `-o` 和 `--output` 都指定输出 MP4。只接受本地文件路径，不接受网址或网络共享路径。相对路径从当前目录算起，带空格的路径用双引号括起来。
- **输出目录须已存在，文件名须未被占用。** 再跑一遍时，MP4 和另存的 JSON 都要改名。

## 剪点多时，写成一份剪辑表

把下面的内容用 UTF-8 保存为 `plan.json`。例如第一次试剪后，发现提问末尾还留了半秒杂音，就把第一段的 `end` 从 `4` 改成 `3.5`：

```json
{
  "clips": [
    {"start": 1, "end": 3.5},
    {"start": 7, "end": 10}
  ]
}
```

```sh
highlight render input.mp4 --edl plan.json -o revised.mp4
```

`revised.mp4` 约 5.5 秒。剪辑表（EDL）也可以直接写成区间数组，去掉外层对象和 `"clips":` 即可。至少留一段，`start` 和 `end` 必须是数字，顺序和范围与 `--range` 相同。

`render` 只读每段的起止时间，不根据表里的文件名找视频，也不用 `duration`、评分或描述决定保留哪段。`--edl` 和 `--range` 二选一。

## 先按镜头切，再按表导出

不知道剪点时，让 `preprocess` 按场景变换切一遍。先关闭相邻合并，方便逐个检查剪点：

```sh
highlight preprocess input.mp4 --merge-encoder none -o clean.mp4 --edl cuts.json
```

这条命令输出两个文件，不会给每个镜头各写一个 MP4：

- `clean.mp4` 是净片，保留质量筛选后剩下的画面和对应原声。默认筛掉黑屏、持续静止和模糊的区间。看 `removed_seconds` 知道共删了多少秒。
- `cuts.json` 列出净片上的所有切片，`timebase` 为 `cleaned`。`segments` 是实际段数。只要净片时可省略 `--edl cuts.json`。

打开 `clean.mp4` 核对画面。先备份一份 `cuts.json`，方便稍后对照初切结果。想跳过第二个镜头，就在 `cuts.json` 的 `clips` 数组里删掉第二个对象，修正逗号，保留其余时间不变。如果只有一段，可缩短它的 `end`，或先不改表，直接验证导出：

```sh
highlight render clean.mp4 --edl cuts.json -o selected.mp4
```

`selected.mp4` 只包含表里剩下的区间。这里 `--edl` 是**读表**，上一条 `preprocess` 里是**写表**。

**净片和剪辑表要配对。** 例如只删了开头 2 秒黑屏，净片的第 1 秒对应原片的第 3 秒。用 `input.mp4` 代替 `clean.mp4` 会剪早 2 秒。中间也删过画面时，各段偏移量还会不同。

## 相邻镜头太碎，怎么合并

`preprocess` 和 `auto` 共用下面的合并参数。合并改变剪辑表里的分段，不额外删画面。要缩短成片，仍需删段、修剪或选片。

### 按相似度合并

用内置的 CPUBone-Nano 做极速合并。连续动作在运镜时被切开，可以加 `--merge-continuity` 复核剪点：

```sh
highlight preprocess input.mp4 --merge-encoder mobilenet --merge-threshold 0.991 --merge-continuity -o fast.mp4 --edl fast.json
```

把 `fast.json` 和之前备份的初切表对照，检查哪些剪点被去掉了。想保留更多剪点，调高阈值。`mobilenet` 是命令行参数名，实际使用 CPUBone-Nano。

需要用视频特征比较整段时选精细合并。下面这条使用默认设置，可能按需下载 ViCLIP 权重：

```sh
highlight preprocess input.mp4 -o fine.mp4 --edl fine.json
```

| 参数 | 作用 |
| --- | --- |
| `--merge-encoder viclip` | 默认精细合并。按阈值合并时，先用 CPUBone-Nano 比较相邻段首尾，需要再比较整段时才调用 ViCLIP |
| `--merge-encoder mobilenet` | 极速合并，只用 CPUBone-Nano，不改变 `auto` 的选片模型 |
| `--merge-encoder none` | 保留初切短段，不调用合并模型，忽略目标数。质量筛选照常执行 |
| `--target-clips 0` | 默认值，按相似度阈值合并。`0` 不代表关闭合并 |
| `--merge-threshold T` | 范围 `0` 到 `1`。极速默认 `0.991`，精细默认 `0.930`。组内任意两段的整体相似度都要达标 |
| `--merge-continuity` | 默认关闭。仅在按阈值合并且 `0 < T < 1` 时生效。首尾比较未通过时，用剪点两侧的多帧画面再判断一次，不能绕过组内检查 |

### 尽量合到 3 段

```sh
highlight preprocess input.mp4 --merge-encoder mobilenet --target-clips 3 -o three.mp4 --edl three.json
```

`--target-clips` 设为 `1` 到 `9999` 的整数时，优先合并相似的相邻段，不再使用相似度阈值或运动剪点复核。例如初切有 6 段，目标是让 `three.json` 剩 3 段，`three.mp4` 仍保留整个净片。

看 `segments`，别只看文件名。初切只有 2 段时不会拆成 3 段；质量筛选留下的接缝也不能跨过。片长限制或缺少画面特征都可能让实际段数偏离目标。启用合并且指定正数目标时，差异原因见 `target_note`。

## 让模型选片并输出 MP4

### 本机处理

先按[安装指南](install.md)准备本地推理环境。只用 WeMM 选片、不用 ViCLIP 合并时，运行：

```sh
highlight auto input.mp4 --merge-encoder mobilenet -o local.mp4
```

`auto` 先预处理，再用本地 WeMM 根据画面和可用原声识别事件、比较候选。每个事件最多保留一个通过审核的主片。默认不需要密钥，显式加 `--wemm` 也是本地处理。模型不可用时不会转到云端。

成功时只保存 `local.mp4`，不另存净片或剪辑表。`segments` 是预处理段数，`scenes` 是识别出的事件数，`clips` 是成片段数。`--target-clips` 只能调第一项。要先挑候选、限定成片段数或总时长，再逐段精剪，用[时间轴编辑器](editing.md)。

只在本次调用使用 LoRA：

```sh
highlight auto input.mp4 --lora "./models/adapter_model.safetensors" -o custom.mp4
```

配置文件 `adapter_config.json` 和权重放在同一目录。命令行不读取编辑器的适配器设置；省略 `--lora` 使用原始权重。不能和 `--allow-cloud` 同时使用。支持范围见[本地 LoRA](editing.md#使用本地-lora)。

### 云端处理

**只有素材允许发给服务商时才用 `--allow-cloud`。** 云端选片发送采样画面和文字，不发原声音频，可能收费。云端命令不会自动下载预处理模型。下面关闭相邻合并，使用环境变量 `KIMI_API_KEY` 中的密钥：

```sh
highlight auto input.mp4 --merge-encoder none --allow-cloud --provider kimi -o cloud.mp4
```

有片段入选时生成 `cloud.mp4`。省略 `--provider` 时使用 `volcengine`。

| `--provider` | 密钥环境变量 |
| --- | --- |
| `volcengine` | `VOLCENGINE_API_KEY` |
| `kimi` | `KIMI_API_KEY` |
| `dashscope` | `DASHSCOPE_API_KEY` |
| `zhipu` | `ZHIPU_API_KEY` |
| `openrouter` | `OPENROUTER_API_KEY` |

脚本也可用 `--key-stdin` 从管道读一行密钥，不接受终端直接输入。不要把密钥写进命令参数、日志或仓库。`--provider` 和 `--key-stdin` 都要求显式指定 `--allow-cloud`，不能和 `--wemm` 混用。

## 查设备和本地模型

```sh
highlight devices
highlight render input.mp4 --device cpu --range 0:1.5 -o opening.mp4
```

第一条列出设备名称 `label` 和标记 `key`。第二条强制用 CPU 截取开头 1.5 秒。指定显卡时把 `cpu` 换成列表里的 `key`，不要填显示名称。

`render`、`preprocess` 和 `auto` 都接受 `--device`，默认 `auto`，各阶段优先使用支持的 GPU。命令行不读取或改动编辑器的选卡偏好。显卡能编码视频，不代表它也能运行 WeMM 或 ViCLIP。

先查文件清单和大小，看返回的 `status`，这两条不会下载权重：

```sh
highlight weights viclip
highlight weights wemm
```

需要校验并从官方来源补齐文件时再加 `--install`：

```sh
highlight weights viclip --install
highlight weights wemm --install
```

`weights` 只接受 `viclip` 和 `wemm`，不安装推理运行库。CPUBone-Nano 随编辑器安装。本地预处理和选片可以按需下载缺失权重，不上传视频。离线前先备齐运行库和权重，再设 `HIGHLIGHT_OFFLINE=1` 或 `HF_HUB_OFFLINE=1` 禁止自动补齐。离线时不要请求下载或指定云端处理。

## 脚本返回值和常见问题

处理成功时退出码为 `0`，标准输出是一行 UTF-8 JSON，含 `ok` 和 `command`。处理失败或取消时退出码为 `2`，从标准错误读取 JSON 的 `error` 字段。`highlight --help` 和 `highlight auto --help` 输出的是帮助文本。

| 现象 | 检查方法 |
| --- | --- |
| 提示「输出已存在」 | 检查 `-o` 和预处理的 `--edl`，两者都不能覆盖已有文件 |
| 提示「剪点或 EDL 无效」 | 用 `probe` 核对所用视频的实际时长。检查是否有空数组、带引号的秒数、末尾多余的逗号或重叠区间 |
| 预处理成功，剪点却没合并 | `"merge_disabled": true` 表示主动关闭。`"merge_fallback": true` 表示视觉合并未完成，只做了片长校正，原因见 `merge_note`。只有一段时无需合并 |
| 静态课件被删掉，或筛完没有可用画面 | 已知起止时间就对原片用 `render`。要保留静止镜头再自动切片，在编辑器的「设置 → 预处理 → 质量筛选」取消「去掉静止画面」 |
| `auto` 提示没有入选的高光片段 | 不会写出空视频。先用 `preprocess` 导出净片和表检查内容，或直接用 `render` 保留指定区间 |
