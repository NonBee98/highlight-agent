"""列出和读取既有产物；日常任务无需有诊断文件。"""
import json
import os
from pathlib import Path

from .config import RUNS_DIR
from .trace import diagnostic_text, diagnostics_enabled


def save_params(run_dir, params):
    """只记录已知的分析选项，不能把任意请求参数、媒体路径或账号写入文件。"""
    if not diagnostics_enabled():
        return
    fields = ("route", "pipeline", "model", "asr_model", "noise_db", "min_silence", "min_clip_len",
              "target_clips", "target_duration", "interval", "auto", "preprocessed")
    params = {k: v for k, v in params.items() if k in fields
              and (v is None or type(v) in (int, float, bool) or diagnostic_text(v))}
    with open(os.path.join(run_dir, "params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)


def list_runs(runs_dir=RUNS_DIR):
    """列出历史 run（按时间倒序），供 UI 侧栏回看。"""
    if not os.path.isdir(runs_dir):
        return []
    runs = []
    for run_id in sorted(os.listdir(runs_dir), reverse=True):
        d = os.path.join(runs_dir, run_id)
        if not os.path.isdir(d):
            continue
        edl_path = os.path.join(d, "edl.json")
        comp = os.path.join(d, "clips", "compilation.mp4")
        runs.append({
            "run_id": run_id,
            "has_edl": os.path.exists(edl_path),
            "has_compilation": os.path.exists(comp),
            "clips": len(json.loads(Path(edl_path).read_text(encoding="utf-8")))
            if os.path.exists(edl_path) else 0,
        })
    return runs


def load_run(run_id, runs_dir=RUNS_DIR):
    """加载历史 run 的产物：EDL、片段、合集、trace 行数。"""
    d = os.path.join(runs_dir, run_id)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"run 不存在: {run_id}")
    edl_path = os.path.join(d, "edl.json")
    edl = json.loads(Path(edl_path).read_text(encoding="utf-8")) if os.path.exists(edl_path) else []
    clips_dir = os.path.join(d, "clips")
    clips = sorted(os.path.join(clips_dir, f) for f in os.listdir(clips_dir)
                   if f.startswith("clip_") and f.endswith(".mp4")) \
        if os.path.isdir(clips_dir) else []
    comp = os.path.join(clips_dir, "compilation.mp4")
    frames_dir = os.path.join(d, "frames")
    frames = sorted(os.path.join(frames_dir, f) for f in os.listdir(frames_dir)
                    if f.endswith(".jpg")) if os.path.isdir(frames_dir) else []
    trace_path = os.path.join(d, "trace.jsonl")
    trace_lines = Path(trace_path).read_text(encoding="utf-8").splitlines() \
        if os.path.exists(trace_path) else []
    params_path = os.path.join(d, "params.json")
    params = json.loads(Path(params_path).read_text(encoding="utf-8")) \
        if os.path.exists(params_path) else {}
    return {"run_id": run_id, "edl": edl, "clips": clips,
            "compilation": comp if os.path.exists(comp) else None,
            "frames": frames, "trace_lines": trace_lines, "params": params,
            "edl_path": edl_path if os.path.exists(edl_path) else None}
