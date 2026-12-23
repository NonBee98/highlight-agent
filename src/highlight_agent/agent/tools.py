"""工具集：probe_video / sample_frames / score_frames / plan_edl / render_clips / export_edl。
所有工具均为纯函数，由 agent.core 的工具调用循环驱动。"""
import base64
import json
import os
import re
import subprocess
import threading
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from . import acceleration as accel
from . import hardware_video as hw
from .config import get_api_key, get_base_url, get_model

# 打分四维度
DIMENSIONS = ["event", "emotion", "visual", "completeness"]

# 注册给 LLM 的 JSON schema
TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "probe_video",
        "description": "用 ffprobe 探测视频元信息：时长/分辨率/帧率/有无音轨",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "sample_frames",
        "description": "用 ffmpeg 均匀抽帧存 jpg，返回帧路径+时间戳列表",
        "parameters": {"type": "object", "properties": {
            "interval": {"type": "number", "description": "抽帧间隔秒数，0 表示自适应（目标 24-48 帧）"},
            "max_frames": {"type": "integer", "description": "最多抽帧数，默认 48"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "score_frames",
        "description": "调 VLM 对全部抽帧批量打分（event/emotion/visual/completeness 四维，各 1-10）",
        "parameters": {"type": "object", "properties": {
            "rubric": {"type": "string", "description": "可选的自定义打分标准说明"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "plan_edl",
        "description": "根据全部帧分数聚合成 3-15 秒的高光片段并选出 top-N，输出 EDL JSON",
        "parameters": {"type": "object", "properties": {
            "target_clips": {"type": "integer", "description": "目标片段数"},
            "target_duration": {"type": "number", "description": "目标总时长（秒）"}},
            "required": ["target_clips", "target_duration"]}}},
    {"type": "function", "function": {
        "name": "render_clips",
        "description": "用 ffmpeg 按 EDL 切出每个片段（含音频），再 concat 一个 compilation.mp4 合集",
        "parameters": {"type": "object", "properties": {
            "edl": {"type": "array", "items": {"type": "object"},
                    "description": "EDL 数组，元素含 start/end/title/reason/scores；省略则用已确认的 EDL"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "export_edl",
        "description": "把 EDL 存成 JSON 文件（runs/<run_id>/edl.json）",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
]


def _client():
    return OpenAI(base_url=get_base_url(), api_key=get_api_key(),
                      timeout=180.0)


# 只重定向当前同步调用。评分/兼容工具仍拿到原有 CompletedProcess 文本接口。
_LOG_TARGET = ContextVar('media_log_target', default=None)


@contextmanager
def _media_logs(cmd, runner, cancel_event=None):
    """两个独立文件避免双管道死锁、communicate 一次性读入和管道线程泄漏。"""
    options = dict(mode='w+', encoding='utf-8', errors='replace')
    with tempfile.TemporaryFile(**options) as out, tempfile.TemporaryFile(**options) as err:
        token = _LOG_TARGET.set((cmd, out, err, cancel_event))
        try:
            result = runner(cmd)
        finally:
            _LOG_TARGET.reset(token)
        # 硬解等其他执行器可能直接返回文本。
        if getattr(result, 'stdout', None):
            out.write(result.stdout)
        if getattr(result, 'stderr', None):
            err.write(result.stderr)
        out.seek(0)
        err.seek(0)
        yield result.returncode, out, err


def _run_logged(cmd, out, err, cancel):
    if cancel is not None:
        hw.check(cancel)
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err) as proc:
        try:
            if cancel is None:
                proc.wait()
            else:
                while proc.poll() is None:
                    hw.check(cancel)
                    try:
                        proc.wait(timeout=.1)
                    except subprocess.TimeoutExpired:
                        pass
                hw.check(cancel)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    return subprocess.CompletedProcess(cmd, proc.returncode)


def _run(cmd, cancel_event=None):
    if cancel_event is not None:
        hw.check(cancel_event)
        if accel.apple_silicon() and accel.selected(cancel_event) != 'cpu':
            accelerated = hw.preprocess(cmd, cancel_event)
            if accelerated is not None:
                return accelerated
    target = _LOG_TARGET.get()
    if target is not None and target[0] is cmd:
        return _run_logged(*target)
    return subprocess.run(cmd, capture_output=True, text=True)


def probe_video(path):
    """ffprobe 拿时长/分辨率/帧率/有无音轨。"""
    r = _run(["ffprobe", "-v", "error", "-print_format", "json",
              "-show_entries", "format=duration:stream=codec_type,r_frame_rate,width,height", path])
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe 失败: {r.stderr[:300]}")
    info = json.loads(r.stdout)
    vstream = next((s for s in info["streams"] if s["codec_type"] == "video"), {})
    astream = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    num, den = vstream.get("r_frame_rate", "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    return {
        "duration": round(float(info["format"]["duration"]), 2),
        "width": vstream.get("width"), "height": vstream.get("height"),
        "fps": round(fps, 2), "has_audio": astream is not None,
    }


def sample_frames(path, interval=0, max_frames=48, out_dir="frames"):
    """ffmpeg 均匀抽帧存 jpg。interval<=0 时自适应：目标 24-48 帧。
    返回 {"frames": [{"path", "timestamp"}], "interval": ...}，时间戳由 showinfo 的 pts_time 精确解析。"""
    os.makedirs(out_dir, exist_ok=True)
    duration = probe_video(path)["duration"]
    if not interval or interval <= 0:
        interval = duration / 36.0                      # 目标 ~36 帧
        interval = max(interval, duration / 48.0)       # 不超过 48 帧
        interval = min(interval, duration / 24.0)       # 不少于 24 帧
        interval = round(interval, 2)
    pattern = os.path.join(out_dir, "frame_%03d.jpg")
    # showinfo 让 ffmpeg 在 stderr 打印每帧 pts_time，保证时间戳精确
    limit = ["-frames:v", str(max_frames)] if type(max_frames) is int and max_frames > 0 else []
    r = _run(["ffmpeg", "-y", "-nostats", "-i", path,
              "-vf", f"fps=1/{interval},showinfo", *limit, "-q:v", "3", pattern])
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg 抽帧失败: {r.stderr[-300:]}")
    pts = [float(m) for m in re.findall(r"pts_time:([\d.]+)", r.stderr)]
    frames = []
    for i, ts in enumerate(pts[:max_frames]):
        fp = os.path.join(out_dir, f"frame_{i + 1:03d}.jpg")
        if os.path.exists(fp):
            frames.append({"path": fp, "timestamp": round(ts, 2)})
    return {"frames": frames, "interval": interval, "count": len(frames)}


def _b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _extract_json(text):
    """从模型输出中提取 JSON（容错 markdown 代码块）。"""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    start = min([i for i in (text.find("["), text.find("{")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("输出中找不到 JSON")
    return json.loads(text[start:])


def checked_reply(client, response):
    """只读最终正文；在解析、回填提示、写入诊断前拒绝认证信息回显。"""
    from ..advanced.clip_assessment import _check_cloud_answer

    text = response.choices[0].message.content
    key = getattr(client, "api_key", None)
    if isinstance(key, str) and key:
        _check_cloud_answer(text, key)
    return "" if text is None else text


def _score_batch(batch, rubric, attempt_note=""):
    """单批（≤4 张图）VLM 打分。"""
    prompt = (
        "你是视频高光时刻评审。下面给出同一视频的若干抽帧（已标注时间戳）。"
        "请对每一帧按四个维度打 1-10 分：\n"
        "- event：事件/动作峰值（画面中是否有关键动作、冲突、转折）\n"
        "- emotion：情感强度（表情、氛围、感染力）\n"
        "- visual：画面美感/构图（光影、色彩、构图）\n"
        "- completeness：独立成段可看性（此刻开始的片段是否自成一体）\n"
        f"{('附加打分标准：' + rubric) if rubric else ''}\n"
        "严格输出 JSON 数组，不要输出任何其他文字。每个元素格式：\n"
        '{"index": <从0开始的批内序号>, "event": <int>, "emotion": <int>, '
        '"visual": <int>, "completeness": <int>, '
        '"description": "<一句画面描述>", "reason": "<一句高光理由>"}\n'
        f"{attempt_note}"
        f"本批共 {len(batch)} 帧：\n" +
        "\n".join(f"[{i}] 时间戳 {f['timestamp']}s" for i, f in enumerate(batch))
    )
    content = [{"type": "text", "text": prompt}]
    for f in batch:
        content.append({"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{_b64(f['path'])}"}})
    # k3.1-pro 系重思考，max_tokens 必须给足，否则 content 可能为空
    client = _client()
    resp = client.chat.completions.create(
        model=get_model(), max_tokens=4000,
        messages=[{"role": "user", "content": content}])
    return checked_reply(client, resp)


def score_frames(frames, rubric="", progress_cb=None):
    """VLM 批量打分：每批最多 4 张图，线程池并发（最多 4 线程）。
    解析失败 retry 一次。返回按时间排序的分数数组。
    progress_cb(done_frames, total_frames) 按已打分帧数回报进度。"""
    batches = [frames[i:i + 4] for i in range(0, len(frames), 4)]
    total = len(frames)
    done_count = [0]

    def note_progress(n):
        done_count[0] += n
        if progress_cb:
            progress_cb(min(done_count[0], total), total)

    def work(batch):
        note = ""
        for attempt in range(2):  # 失败重试一次
            try:
                raw = _score_batch(batch, rubric, note)
                arr = _extract_json(raw)
                if not isinstance(arr, list):
                    raise ValueError("JSON 不是数组")
                out = []
                for item in arr:
                    idx = int(item.get("index", len(out)))
                    if 0 <= idx < len(batch):
                        row = {"path": batch[idx]["path"],
                               "timestamp": batch[idx]["timestamp"]}
                        for d in DIMENSIONS:
                            row[d] = max(1, min(10, int(round(float(item.get(d, 5))))))
                        row["description"] = str(item.get("description", ""))
                        row["reason"] = str(item.get("reason", ""))
                        row["total"] = round(sum(row[d] for d in DIMENSIONS) / 4, 1)
                        out.append(row)
                return out
            except Exception:
                note = "【注意】你上次输出不是合法 JSON，请只输出 JSON 数组。\n"
        raise RuntimeError("VLM 打分两次解析均失败")

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for out in pool.map(work, batches):
            results.extend(out)
            note_progress(len(out))
    results.sort(key=lambda r: r["timestamp"])
    return results


def plan_edl(scores, target_clips, target_duration, duration):
    """LLM 根据全部帧分数聚合成片段（相邻高分帧合并成 3-15 秒的段），选出 top-N。
    LLM 两次失败时回退到本地确定性算法，保证流程不断。"""
    brief = [{"t": s["timestamp"], "event": s["event"], "emotion": s["emotion"],
              "visual": s["visual"], "completeness": s["completeness"],
              "total": s["total"], "desc": s["description"]} for s in scores]
    prompt = (
        f"你是剪辑师。视频总长 {duration} 秒，下面是均匀抽帧的四维打分（JSON）：\n"
        f"{json.dumps(brief, ensure_ascii=False)}\n\n"
        "任务：规划高光剪辑决策表（EDL）。规则：\n"
        "1. 把相邻（时间戳间隔≤3秒）的高分帧聚合成片段，每段 3-15 秒，"
        "以高分帧为中心向前后适当延伸，但不得超出 [0, 视频总长]\n"
        f"2. 选出综合分最高的 top-{target_clips} 段，总时长尽量接近 {target_duration} 秒\n"
        "3. 片段之间不得重叠\n"
        "严格输出 JSON 数组，不要输出任何其他文字。每个元素：\n"
        '{"start": <秒>, "end": <秒>, "title": "<片段标题>", "reason": "<选它的理由>", '
        '"scores": {"event": <int>, "emotion": <int>, "visual": <int>, "completeness": <int>}}'
    )
    note = ""
    for _ in range(2):  # 失败重试一次
        try:
            client = _client()
            resp = client.chat.completions.create(
                model=get_model(), max_tokens=4000,
                messages=[{"role": "user", "content": prompt + note}])
            edl = _extract_json(checked_reply(client, resp))
            if not isinstance(edl, list) or not edl:
                raise ValueError("EDL 为空或不是数组")
            return _sanitize_edl(edl, duration)
        except Exception:
            note = "\n【注意】你上次输出不是合法 JSON，请只输出 JSON 数组。"
    return _fallback_edl(scores, target_clips, duration)


def _sanitize_edl(edl, duration):
    """裁剪/校验 EDL：时间范围合法、start<end、不重叠。"""
    out = []
    for item in edl:
        try:
            start = max(0.0, min(float(item["start"]), duration))
            end = max(0.0, min(float(item["end"]), duration))
        except (KeyError, TypeError, ValueError):
            continue
        if end - start < 1.0:
            continue
        if out and start < out[-1]["end"]:  # 去掉重叠
            continue
        sc = item.get("scores") or {}
        row = {"start": round(start, 2), "end": round(end, 2),
               "title": str(item.get("title", f"片段{len(out) + 1}")),
               "reason": str(item.get("reason", "")),
               "scores": {d: int(sc.get(d, 5)) for d in DIMENSIONS}}
        # build82：结构化标签/来源分段随 EDL 保留（HITL 确认再清洗不丢）
        if isinstance(item.get("tags"), dict):
            row["tags"] = item["tags"]
        if item.get("seg_ids"):
            row["seg_ids"] = list(item["seg_ids"])
        out.append(row)
    out.sort(key=lambda c: c["start"])
    return out


def _fallback_edl(scores, target_clips, duration):
    """LLM 失败时的确定性回退：按 total 取 top 帧，向两侧各扩 2 秒，去重叠。"""
    picked = []
    for s in sorted(scores, key=lambda x: -x["total"]):
        if len(picked) >= target_clips:
            break
        start, end = max(0, s["timestamp"] - 2), min(duration, s["timestamp"] + 3)
        if any(start < p["end"] and end > p["start"] for p in picked):
            continue
        picked.append({"start": round(start, 2), "end": round(end, 2),
                       "title": f"高光@{s['timestamp']}s",
                       "reason": s.get("reason", "综合分最高"),
                       "scores": {d: s[d] for d in DIMENSIONS}})
    picked.sort(key=lambda c: c["start"])
    return picked


def _render_event(cancel_event=None):
    """按任务冻结设备；上游已绑定时复用同一份选择、取消信号和执行记录。"""
    if cancel_event is None:
        cancel_event = threading.Event()
    accel.bind(cancel_event)
    return cancel_event


def _render_ranges(video, items, path, cancel_event=None):
    """所有入口共用原时间基的半开区间；不通过 GOP 拷贝猜测首尾帧。"""
    from .track_video import render_track
    if cancel_event is None:
        cancel_event = _render_event()
    hw.check(cancel_event)
    render_track(os.path.abspath(video), items, path, cancel_event)
    hw.check(cancel_event)


def render_clips(video, edl, out_dir, cancel_event=None):
    """分片与合集分别从原片按真实 PTS 渲染，避免拼接时复制接缝帧。"""
    cancel_event = _render_event(cancel_event)
    os.makedirs(out_dir, exist_ok=True)
    clips = []
    for i, item in enumerate(edl):
        out = os.path.join(out_dir, f"clip_{i + 1:02d}.mp4")
        _render_ranges(video, [item], out, cancel_event)
        clips.append(out)
    comp = os.path.join(out_dir, "compilation.mp4")
    _render_ranges(video, edl, comp, cancel_event)
    return {"clips": clips, "compilation": comp}


def render_previews(video, edl, out_dir, cancel_event=None):
    """人审预览也只显示实际入选的帧；单段不可渲染时跳过。"""
    cancel_event = _render_event(cancel_event)
    os.makedirs(out_dir, exist_ok=True)
    previews = []
    for i, item in enumerate(edl):
        out = os.path.join(out_dir, f"clip_{i + 1:02d}.mp4")
        try:
            _render_ranges(video, [item], out, cancel_event)
        except (accel.DeviceError, InterruptedError):
            raise
        except (OSError, RuntimeError):
            hw.check(cancel_event)
            continue
        previews.append({"path": out, "start": item["start"], "end": item["end"],
                         "title": str(item.get("title", "")),
                         "reason": str(item.get("reason", "")),
                         "scores": item.get("scores") or {}})
    return previews


def export_edl(edl, path):
    """把 EDL 存成 JSON 文件。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(edl, f, ensure_ascii=False, indent=2)
    return {"path": path, "clips": len(edl)}
