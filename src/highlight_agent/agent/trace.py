"""UI 事件始终发送。仅显式测试时在本地任务目录保留诊断文件。"""
import json
import os
import time


def diagnostics_enabled():
    """进程启动前设置 HIGHLIGHT_DIAGNOSTICS=1；不接受页面或模型传入的开关。"""
    return os.environ.get("HIGHLIGHT_DIAGNOSTICS") == "1"


def diagnostic_text(text):
    """旧路线的文本也执行场景后端的认证和推理字段检查。"""
    from ..advanced.scene_backend import _private_text

    return isinstance(text, str) and not _private_text(text)


def _trace_record(event):
    # 原始工具参数、结果、异常、路径和用户编辑内容只走内存，不复制到诊断流。
    fields = ("ts", "type", "state", "stage", "role", "tool", "duration", "frac", "eta_s", "done", "total")
    return {k: v for k, v in event.items() if k in fields
            and (type(v) in (int, float, bool) or diagnostic_text(v))}


class TraceLogger:
    def __init__(self, run_dir):
        self.path = os.path.join(run_dir, "trace.jsonl")
        self.listeners = []

    def add_listener(self, fn):
        """注册事件监听（如 UI 回调），fn(event_dict)。"""
        self.listeners.append(fn)

    def emit(self, event):
        event = {"ts": round(time.time(), 3), **event}
        if diagnostics_enabled():
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(_trace_record(event), ensure_ascii=False) + "\n")
        for fn in self.listeners:
            try:
                fn(event)
            except Exception:
                pass
        return event


def summarize(obj, limit=300):
    """生成结果的简短摘要，用于 trace 和 UI 日志。"""
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + "…"
