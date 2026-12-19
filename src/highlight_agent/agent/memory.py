"""记忆：runs/ 下每个 run 的 EDL、参数、产物持久化；支持历史 run 列表与加载。"""
import json
import os

from .config import RUNS_DIR


def save_params(run_dir, params):
    """持久化本次 run 的运行参数。"""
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
            "clips": len(json.load(open(edl_path, encoding="utf-8")))
            if os.path.exists(edl_path) else 0,
        })
    return runs


def load_run(run_id, runs_dir=RUNS_DIR):
    """加载历史 run 的产物：EDL、片段、合集、trace 行数。"""
    d = os.path.join(runs_dir, run_id)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"run 不存在: {run_id}")
    edl_path = os.path.join(d, "edl.json")
    edl = json.load(open(edl_path, encoding="utf-8")) if os.path.exists(edl_path) else []
    clips_dir = os.path.join(d, "clips")
    clips = sorted(os.path.join(clips_dir, f) for f in os.listdir(clips_dir)
                   if f.startswith("clip_") and f.endswith(".mp4")) \
        if os.path.isdir(clips_dir) else []
    comp = os.path.join(clips_dir, "compilation.mp4")
    frames_dir = os.path.join(d, "frames")
    frames = sorted(os.path.join(frames_dir, f) for f in os.listdir(frames_dir)
                    if f.endswith(".jpg")) if os.path.isdir(frames_dir) else []
    trace_path = os.path.join(d, "trace.jsonl")
    trace_lines = open(trace_path, encoding="utf-8").read().splitlines() \
        if os.path.exists(trace_path) else []
    params_path = os.path.join(d, "params.json")
    params = json.load(open(params_path, encoding="utf-8")) \
        if os.path.exists(params_path) else {}
    return {"run_id": run_id, "edl": edl, "clips": clips,
            "compilation": comp if os.path.exists(comp) else None,
            "frames": frames, "trace_lines": trace_lines, "params": params,
            "edl_path": edl_path if os.path.exists(edl_path) else None}
