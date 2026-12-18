"""事件追踪：每个工具调用产生结构化事件，写入 runs/<run_id>/trace.jsonl，
同时通过监听器回调给 UI 实时滚动展示。"""
import json
import os
import time


class TraceLogger:
    def __init__(self, run_dir):
        self.path = os.path.join(run_dir, "trace.jsonl")
        self.listeners = []

    def add_listener(self, fn):
        """注册事件监听（如 UI 回调），fn(event_dict)。"""
        self.listeners.append(fn)

    def emit(self, event):
        event = {"ts": round(time.time(), 3), **event}
        # 落盘一行 JSON
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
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
