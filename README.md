# Highlight Agent

![滑雪场景：绿框跟随五张预览图，金框标出原片中间 2.36 秒的腾空转体。](docs/examples/ski.gif)

**一条原片，不止一个高光。** 自动挑出精彩片段，按原片顺序剪成一条集锦。

[安装](#安装) · [剪第一条集锦](#剪第一条集锦) · [更多示例](docs/examples.md) · [命令行](docs/cli.md)

[![多段高光，全部拿下。火箭升空：72 秒里挑出点火、离塔和高空尾焰，剪成 8 秒集锦。](docs/examples/rocket.webp)](docs/examples.md#一条原片剪出三段高光)

[河流冲浪 · 3 段](docs/examples.md#河流冲浪) · [海上观鲸 · 3 段](docs/examples.md#海上观鲸) · [热气球节 · 4 段](docs/examples.md#热气球节)

## 安装

Windows、macOS、Linux · [激活 Python 3.12 环境](docs/install.md#新建环境) · [PowerShell 5.1](docs/install.md#windows-powershell-51)

```sh
python -m pip install --upgrade --only-binary=:all: https://github.com/NonBee98/highlight-agent/archive/refs/heads/main.zip && python -I -m highlight_agent.bootstrap --full
```

编辑器、FFmpeg 和 PyTorch 一次装好。模型权重按需下载。更新时先停服，在原环境重跑这一行。

## 剪第一条集锦

```sh
python -m highlight_agent
```

1. 打开 [本机编辑器](http://127.0.0.1:7860/)，拖入视频，点 **开始预处理**。
2. 选中剪辑轨，点 **开始高级处理**，自动挑出高光。
3. 预览结果，拖动片段边缘微调，点 **下载视频**。

[![滑雪原片在编辑器中切成 4 段的实际界面](docs/examples/editor.webp)](docs/editing.md)

[安装排错](docs/install.md) · [时间轴操作](docs/editing.md) · [设置用例](docs/examples.md#按素材调设置) · [框架](docs/framework.md) · [素材署名](docs/credits.md) · [许可](LICENSE)