"""配置：加载 .env、多 MaaS 服务商管理。
支持的服务商（运行时可通过 UI 或环境变量 VLM_PROVIDER 切换）：
- kimi：月之暗面 coding API，VLM=k3.1-pro
- volcengine：火山引擎 Agent Plan 套餐专属入口（OpenAI 兼容），默认模型 doubao-seed-2.1-pro（多模态：文本+图片+视频输入）
- dashscope / zhipu / openrouter：OpenAI 兼容 VLM
文本小任务（role3 剪辑师等无图调用）走 CHEAP 便宜文本模型（deepseek-chat），
未配置 DEEPSEEK_API_KEY 时回落主 VLM。
环境变量优先级：VLM_BASE_URL/VLM_MODEL/VLM_API_KEY 显式覆盖 > 当前 provider 配置。
"""
import os

from ..paths import data_root

ROOT_DIR = str(data_root())
RUNS_DIR = os.path.join(ROOT_DIR, "runs")
PORTABLE = False  # The source edition uses the local WSL runtime.

PROVIDERS = {
    "kimi": {
        "label": "Kimi（月之暗面）",
        "base_url": "https://api.kimi.com/coding/v1",
        # coding plan 最新款（2026-12 /models 实测：k3.1-pro 系 > k3）。
        # 用户指定用普通版不用 highspeed（慢点无所谓）；注意 pro 是
        # 重思考模型，小 max_tokens 下可能全耗在 thinking 不出 content
        # （agent 调用 max_tokens=4000，够用）
        "model": "k3.1-pro",
        "key_env": "KIMI_API_KEY",
    },
    "volcengine": {
        "label": "火山引擎 Agent Plan（豆包）",
        "base_url": "https://ark.cn-beijing.volces.com/api/plan/v3",
        "model": "doubao-seed-2.1-pro",
        "key_env": "VOLCENGINE_API_KEY",
    },
    "dashscope": {
        "label": "阿里百炼（通义 qwen-vl）",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-vl-max-latest",
        "key_env": "DASHSCOPE_API_KEY",
    },
    "zhipu": {
        "label": "智谱（GLM-4V）",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4v-flash",
        "key_env": "ZHIPU_API_KEY",
    },
    "openrouter": {
        "label": "OpenRouter（聚合）",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "qwen/qwen-2.5-vl-72b-instruct",
        "key_env": "OPENROUTER_API_KEY",
    },
}

DEFAULT_PROVIDER = "volcengine"

# 便宜文本模型（build69 用户：小任务用便宜模型）——只接纯文本调用
# （role3 剪辑师合并/标题等无图请求）；视觉调用仍走主 VLM
CHEAP = {
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-chat",
    "key_env": "DEEPSEEK_API_KEY",
}


def cheap_available():
    return bool(os.environ.get(CHEAP["key_env"]))


def get_cheap_base_url():
    return CHEAP["base_url"]


def get_cheap_model():
    return CHEAP["model"]


def get_cheap_api_key():
    return os.environ.get(CHEAP["key_env"], "")


def load_env(path=None):
    """解析用户数据目录中的 .env，不覆盖已有环境变量。"""
    path = path or os.path.join(ROOT_DIR, ".env")
    if not os.path.isabs(path):
        raise ValueError(".env 必须使用绝对路径")
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            # 仅允许进程环境指定数据目录和可执行文件，不能由 .env 二次重定向。
            if k.strip().upper() in {"HOME", "HIGHLIGHT_HOME", "HIGHLIGHT_WEMM_PYTHON",
                                     "HIGHLIGHT_RUNTIME_ROOT", "HIGHLIGHT_FFMPEG_DIR"}:
                continue
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# 模块加载时先吃 .env，再读后端配置
load_env()


def current_provider():
    """当前 provider 名。环境变量 > .env > 默认。"""
    name = os.environ.get("VLM_PROVIDER", DEFAULT_PROVIDER)
    return name if name in PROVIDERS else DEFAULT_PROVIDER


def set_provider(name):
    """运行时切换 provider（UI 下拉框用）。"""
    if name not in PROVIDERS:
        raise ValueError(f"未知服务商 {name}，可选：{list(PROVIDERS)}")
    os.environ["VLM_PROVIDER"] = name
    return name


def get_base_url():
    if os.environ.get("VLM_BASE_URL"):
        return os.environ["VLM_BASE_URL"]
    return PROVIDERS[current_provider()]["base_url"]


def get_model():
    if os.environ.get("VLM_MODEL"):
        return os.environ["VLM_MODEL"]
    # 各 provider 可用 .env 里的 <NAME>_MODEL 覆盖默认模型
    p = current_provider()
    return os.environ.get(f"{p.upper()}_MODEL") or PROVIDERS[p]["model"]


def get_asr_model():
    """ASR 专用模型（路线 B 云端转录），与视觉打分主模型独立。
    环境变量 ASR_MODEL 覆盖，默认 doubao-seed-2.0-mini（火山 Agent Plan，支持 input_audio）。"""
    return os.environ.get("ASR_MODEL", "doubao-seed-2.0-mini")


def get_api_key():
    """优先显式 VLM_API_KEY，否则只取当前服务商的密钥。"""
    if os.environ.get("VLM_API_KEY"):
        return os.environ["VLM_API_KEY"]
    p = PROVIDERS[current_provider()]
    key = os.environ.get(p["key_env"])
    if key:
        return key
    if "localhost" in get_base_url() or "127.0.0.1" in get_base_url():
        return "EMPTY"
    raise RuntimeError(f"未找到 API key（需要 {p['key_env']} 或 VLM_API_KEY）")


# 兼容旧引用（模块级常量，仅反映 import 时刻的默认值；新代码请用 get_* 函数）
BASE_URL = get_base_url()
MODEL = get_model()
