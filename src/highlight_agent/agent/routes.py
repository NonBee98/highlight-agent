"""四条自动剪辑技术路线（SPEC v2）：

- 路线 A 信号规则驱动：零模型。ffmpeg silencedetect 去静音粗剪 +
  scenedetect 镜头切分 + 响度/运动阈值打分选段。
- 路线 B ASR 文本驱动：云端多模态 ASR（doubao-seed-2.0-mini，input_audio）
  句级时间戳转录 + LLM 读转写文本选段，映射回时间码剪辑。
- 路线 C 视觉学习驱动：抽帧 + Kimi VLM 四维打分 + 纯分数排序选段
  （不经过 LLM 规划，相邻高分帧直接合并成段）。
- 路线 D LLM Agent 驱动：agent.core 的 ReAct 工具循环，本模块仅包装。

A/B/C 的 run() 都是生成器，产出与 agent.core 相同结构的事件流
（status/todo/tool_call/tool_result/llm/error/done），
产物统一落盘 runs/<run_id>/（edl.json、clips/、compilation.mp4 等）。
"""
import base64
import json
import os
import re
import time
import tempfile
from datetime import datetime

from openai import OpenAI

from . import tools as T
from .config import (RUNS_DIR, get_api_key, get_asr_model, get_base_url,
                     get_model)
from .memory import save_params
from .trace import TraceLogger, diagnostic_text, diagnostics_enabled, summarize

DIMENSIONS = T.DIMENSIONS


# ---------------------------------------------------------------- 公共基类

class _RouteRunner:
    """轻量路线执行器：run_dir/trace/todo/事件发射，与 HighlightAgent 事件结构一致。"""

    route = "?"
    TODO_TEMPLATE = []

    def __init__(self, run_id=None, runs_dir=RUNS_DIR, cancel_event=None):
        self._cancel = cancel_event
        self.run_id = run_id or f"{self.route}_{datetime.now():%Y%m%d_%H%M%S}"
        self.run_dir = os.path.join(runs_dir, self.run_id)
        os.makedirs(self.run_dir, exist_ok=True)
        self.trace = TraceLogger(self.run_dir)
        self.todos = [{"key": k, "label": v, "status": "pending"}
                      for k, v in self.TODO_TEMPLATE]
        self.ctx = {}
        self.state = "idle"
        self.progress_cb = None   # 可选：进度回调 progress_cb(fraction, desc)

    def _prog(self, frac, desc):
        """回报进度（单调推进，由 UI 轮询转发到 gr.Progress）。"""
        if self.progress_cb:
            self.progress_cb(round(frac, 3), desc)

    def _emit(self, event):
        return self.trace.emit(event)

    def _set_todo(self, key, status):
        for t in self.todos:
            if t["key"] == key:
                t["status"] = status
        return self._emit({"type": "todo",
                           "todos": [dict(t) for t in self.todos]})

    def _step(self, key, label, fn, *args, **kwargs):
        """执行一个步骤：tool_call →（todo in_progress）→ fn → tool_result/done。"""
        yield self._emit({"type": "tool_call", "tool": label,
                          "args": summarize(kwargs or args)})
        yield self._set_todo(key, "in_progress")
        t0 = time.time()
        result = fn(*args, **kwargs)
        yield self._set_todo(key, "done")
        yield self._emit({"type": "tool_result", "tool": label,
                          "duration": round(time.time() - t0, 2),
                          "result": summarize(result)})
        return result

    def _start(self, video_path, params, cancel_event=None):
        self._cancel = T._render_event(self._cancel if cancel_event is None else cancel_event)
        self.state = "running"
        self.ctx["video_path"] = video_path
        self.ctx["params"] = params
        save_params(self.run_dir, params)
        return self._emit({"type": "status", "state": "running",
                           "run_id": self.run_id, "video": video_path,
                           "params": params})

    def _finish(self, extra=None):
        event = {"type": "done", "run_id": self.run_id,
                 "clips": self.ctx["clips"],
                 "compilation": self.ctx["compilation"],
                 "edl_path": self.ctx.get("edl_path")}
        event.update(extra or {})
        self.state = "done"
        return self._emit(event)

    def _map_edl(self, edl, mapping):
        """预处理映射：EDL 代理时间码 → 原始时间码（相邻映射点线性插值）。"""
        from ..preprocessing.preprocess import map_edl
        orig_duration = T.probe_video(self.ctx["render_video"])["duration"]
        self.ctx["orig_duration"] = orig_duration
        return map_edl(edl, mapping, orig_duration)

    def _render_and_export(self, edl):
        """共用收尾：渲染片段 + 合集。build79：不再自动导出 edl.json，
        EDL 保留在 ctx，用户点「导出 EDL」手动保存。
        有预处理结果时 EDL 已是原始时间码，从 render_video（原片）切保画质。"""
        src = self.ctx.get("render_video") or self.ctx["video_path"]
        r = T.render_clips(src, edl,
                           os.path.join(self.run_dir, "clips"), cancel_event=self._cancel)
        self.ctx["clips"], self.ctx["compilation"] = r["clips"], r["compilation"]
        return {"clips": len(r["clips"]), "compilation": r["compilation"],
                "edl_path": None}


# ---------------------------------------------------------------- 路线 A：信号规则

def detect_silences(video, noise_db=-35.0, min_silence=0.5, duration=0.0):
    """ffmpeg silencedetect 找静音段，返回 (静音段列表, 非静音段列表)。"""
    r = T._run(["ffmpeg", "-i", video,
                "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}",
                "-f", "null", "-"])
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    silences = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else duration  # 收尾未闭合的静音到片尾
        silences.append((s, min(e, duration)))
    keeps, cur = [], 0.0
    for s, e in silences:
        if s - cur > 0.1:
            keeps.append((round(cur, 2), round(s, 2)))
        cur = max(cur, e)
    if duration - cur > 0.1:
        keeps.append((round(cur, 2), round(duration, 2)))
    return silences, keeps


def render_desilenced(video, keeps, out_path, has_audio):
    """把非静音段拼接成一条去静音粗剪视频（filter_complex 一次成型）。"""
    if not keeps:
        return None
    keeps = keeps[:100]  # 防 filter 图过长
    fc, streams = [], []
    for i, (s, e) in enumerate(keeps):
        fc.append(f"[0:v]trim=start={s}:end={e},setpts=PTS-STARTPTS[v{i}]")
        streams.append(f"[v{i}]")
        if has_audio:
            fc.append(f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS[a{i}]")
            streams.append(f"[a{i}]")
    fc.append("".join(streams)
              + f"concat=n={len(keeps)}:v=1:a={1 if has_audio else 0}[v]"
              + ("[a]" if has_audio else ""))
    cmd = ["ffmpeg", "-y", "-i", video, "-filter_complex", ";".join(fc),
           "-map", "[v]"] + (["-map", "[a]"] if has_audio else []) + [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-movflags", "+faststart"] + (["-c:a", "aac"] if has_audio else []) + [out_path]
    r = T._run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"去静音拼接失败: {r.stderr[-300:]}")
    return out_path


def detect_scenes(video, threshold=0.3, duration=0.0):
    """ffmpeg scene 分数检测镜头切换点，返回镜头段列表 [(start, end)]。"""
    r = T._run(["ffmpeg", "-i", video,
                "-vf", f"select='gt(scene,{threshold})',showinfo",
                "-f", "null", "-"])
    cuts = sorted(float(m) for m in re.findall(r"pts_time:([\d.]+)", r.stderr))
    bounds = [0.0] + cuts + [duration]
    return [(round(bounds[i], 2), round(bounds[i + 1], 2))
            for i in range(len(bounds) - 1) if bounds[i + 1] - bounds[i] > 0.2]


def seg_loudness(video, s, e):
    """片段平均响度（volumedetect mean_volume，dB，越大越响）。"""
    r = T._run(["ffmpeg", "-ss", f"{s}", "-to", f"{e}", "-i", video,
                "-af", "volumedetect", "-f", "null", "-"])
    m = re.search(r"mean_volume: ([-\d.]+) dB", r.stderr)
    return float(m.group(1)) if m else -60.0


def seg_motion(video, s, e):
    """片段运动强度：低帧率缩略帧做帧间差分，YAVG 均值即运动量。"""
    r = T._run(["ffmpeg", "-ss", f"{s}", "-to", f"{e}", "-i", video,
                "-vf", "fps=6,scale=64:36,tblend=all_mode=difference,"
                       "signalstats,metadata=mode=print",
                "-f", "null", "-"])
    vals = [float(m) for m in
            re.findall(r"lavfi\.signalstats\.YAVG=([\d.]+)", r.stdout + r.stderr)]
    return sum(vals) / len(vals) if vals else 0.0


def _norm10(vals):
    """min-max 归一化到 1-10 整数；无区分度时给 7。"""
    mn, mx = min(vals), max(vals)
    if mx - mn < 1e-9:
        return [7] * len(vals)
    return [max(1, min(10, round(1 + 9 * (v - mn) / (mx - mn)))) for v in vals]


def signal_edl(scenes, loud_scores, motion_scores, duration,
               min_clip_len=2.0, target_clips=4):
    """按响度/运动综合分选 top-N 镜头段（不重叠），生成 EDL。"""
    loud10, motion10 = _norm10(loud_scores), _norm10(motion_scores)
    cand = []
    for (s, e), l10, m10 in zip(scenes, loud10, motion10):
        combined = round(0.6 * m10 + 0.4 * l10, 1)
        # 镜头短于最短短片长时向后补足（不越界），长于 15s 截断
        end = e if e - s >= min_clip_len else min(duration, s + min_clip_len)
        if end - s > 15.0:
            end = s + 15.0
        cand.append({"start": round(s, 2), "end": round(end, 2),
                     "title": f"镜头 {s:.1f}s-{end:.1f}s",
                     "reason": f"运动 {m10}/10，响度 {l10}/10，综合 {combined}",
                     "scores": {"event": m10, "emotion": l10,
                                "visual": max(1, min(10, round(combined))),
                                "completeness": max(1, min(10, round(combined)))},
                     "_rank": combined})
    picked = []
    for c in sorted(cand, key=lambda x: -x["_rank"]):
        if len(picked) >= target_clips:
            break
        if any(c["start"] < p["end"] and c["end"] > p["start"] for p in picked):
            continue
        picked.append(c)
    picked.sort(key=lambda c: c["start"])
    for c in picked:
        c.pop("_rank")
    return picked


class RouteA(_RouteRunner):
    """路线 A：信号规则驱动（零模型）。"""

    route = "a"
    TODO_TEMPLATE = [("probe", "探测视频元信息"),
                     ("silence", "静音检测 + 去静音粗剪"),
                     ("scenes", "镜头切换检测"),
                     ("score", "响度/运动打分"),
                     ("edl", "规则选段生成 EDL"),
                     ("render", "渲染片段与合集")]

    def run(self, video_path, noise_db=-35.0, min_silence=0.5,
            min_clip_len=2.0, target_clips=4,
            analysis_video=None, render_video=None, mapping=None,
            progress_cb=None, cancel_event=None, **_):
        # 有预处理结果时：检测/打分跑代理视频，EDL 映射回原始时间码后从原片渲染
        self.progress_cb = progress_cb
        av = analysis_video or video_path
        self.ctx["render_video"] = render_video
        params = {"video": video_path, "route": "a", "noise_db": noise_db,
                  "min_silence": min_silence, "min_clip_len": min_clip_len,
                  "target_clips": int(target_clips),
                  "preprocessed": bool(mapping), "analysis_video": av}
        yield self._start(video_path, params, cancel_event)
        try:
            self._prog(0.02, "正在读取视频信息")
            probe = yield from self._step("probe", "probe_video",
                                          T.probe_video, av)
            self.ctx["probe"] = probe
            dur, has_audio = probe["duration"], probe["has_audio"]

            def silence_step():
                self._prog(0.08, "正在检测静音段")
                silences, keeps = detect_silences(av, noise_db,
                                                  min_silence, dur)
                out = render_desilenced(av, keeps,
                                        os.path.join(self.run_dir,
                                                     "desilenced.mp4"),
                                        has_audio)
                self.ctx["silences"], self.ctx["keeps"] = silences, keeps
                self.ctx["desilenced"] = out
                return {"silences": len(silences), "kept": len(keeps),
                        "desilenced": out}
            yield from self._step("silence", "silence_detect", silence_step)

            self._prog(0.2, "正在检测镜头切换")
            scenes = yield from self._step("scenes", "scene_detect",
                                           detect_scenes, av, 0.3, dur)
            self.ctx["scenes"] = scenes
            if not scenes:
                raise RuntimeError("未检测到任何镜头段")

            def score_step():
                n = len(scenes)
                loud, motion = [], []
                for i, (s, e) in enumerate(scenes):
                    self._prog(0.25 + 0.45 * i / n,
                               f"正在分析第 {i + 1}/{n} 段")
                    loud.append(seg_loudness(av, s, e))
                    motion.append(seg_motion(av, s, e))
                self.ctx["seg_scores"] = {"loud_db": loud, "motion": motion}
                return {"segments": len(scenes),
                        "loud_range": [round(min(loud), 1), round(max(loud), 1)],
                        "motion_range": [round(min(motion), 2),
                                         round(max(motion), 2)]}
            yield from self._step("score", "signal_score", score_step)

            self._prog(0.75, "正在按规则选段")
            edl = yield from self._step(
                "edl", "signal_edl", signal_edl,
                scenes, self.ctx["seg_scores"]["loud_db"],
                self.ctx["seg_scores"]["motion"], dur,
                min_clip_len, int(target_clips))
            if mapping:
                edl = yield from self._step(
                    "edl", "map_to_orig", self._map_edl, edl, mapping)
            if len(edl) < 2:
                raise RuntimeError(f"有效片段不足（{len(edl)} 个），请调低阈值")
            self.ctx["edl"] = edl

            self._prog(0.85, "正在渲染片段")
            yield from self._step("render", "render_clips",
                                  self._render_and_export, edl)
            self._prog(1.0, "完成")
        except Exception as e:
            self.state = "error"
            yield self._emit({"type": "error", "message": str(e)})
            return
        yield self._finish({"desilenced": self.ctx.get("desilenced")})


# ---------------------------------------------------------------- 路线 B：ASR 文本

ASR_CHUNK = 60.0  # 云端 input_audio 单块时长上限（秒），超过则分块


def extract_audio_chunks(video, run_dir, duration, chunk=ASR_CHUNK):
    """ffmpeg 抽 16kHz 单声道 mp3；超过 chunk 秒按 chunk 分块。
    返回 [(chunk_path, 时间偏移秒)]，分块偏移即 i*chunk（segment muxer 等长切）。"""
    out_dir = os.path.join(run_dir, "audio")
    os.makedirs(out_dir, exist_ok=True)
    if duration <= chunk:
        out = os.path.join(out_dir, "chunk_000.mp3")
        r = T._run(["ffmpeg", "-y", "-i", video, "-vn", "-ac", "1",
                    "-ar", "16000", "-b:a", "64k", out])
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg 音频抽取失败: {r.stderr[-300:]}")
        return [(out, 0.0)]
    pattern = os.path.join(out_dir, "chunk_%03d.mp3")
    r = T._run(["ffmpeg", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "16000",
                "-b:a", "64k", "-f", "segment", "-segment_time", str(chunk),
                pattern])
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg 音频分块失败: {r.stderr[-300:]}")
    files = sorted(f for f in os.listdir(out_dir) if f.endswith(".mp3"))
    if not files:
        raise RuntimeError("音频分块产物为空")
    return [(os.path.join(out_dir, f), i * chunk) for i, f in enumerate(files)]


def _parse_json_array(raw):
    """解析模型输出的 JSON 数组；失败时截取方括号之间内容再解析。"""
    try:
        arr = T._extract_json(raw)
    except Exception:
        start, end = raw.find("["), raw.rfind("]")
        if start < 0 or end <= start:
            raise ValueError("输出中找不到 JSON 数组")
        arr = json.loads(raw[start:end + 1])
    if not isinstance(arr, list):
        raise ValueError("JSON 不是数组")
    return arr


def asr_chunk(chunk_path, offset, model, base_url=None, api_key=None):
    """单块云端 ASR：input_audio（OpenAI 兼容）转录成句级 [{start,end,text}]，
    时间戳加上分块偏移。失败重试 1 次，仍失败返回 None（调用方跳过该块）。
    base_url/api_key 缺省走当前 provider；路线 D 调用时显式传火山配置
    （ASR 模型 doubao-seed 系列只存在于火山端点，不能跟随主 VLM）。"""
    with open(chunk_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    prompt = (
        "请转录这段音频中的全部语音（保留原文语言）。"
        "严格输出 JSON 数组，不要输出任何其他文字。每个元素是一句/一段：\n"
        '[{"start": <句起点秒数>, "end": <句终点秒数>, "text": "<转写文本>"}]\n'
        "要求：时间戳相对于本段音频起点（从 0 开始），精确到 0.1 秒；"
        "句与句不得重叠；没有语音内容时输出空数组 []。")
    content = [{"type": "input_audio",
                "input_audio": {"data": b64, "format": "mp3"}},
               {"type": "text", "text": prompt}]
    for _ in range(2):  # 失败重试 1 次
        try:
            client = OpenAI(base_url=base_url or get_base_url(), api_key=api_key or get_api_key(), timeout=180.0)
            resp = client.chat.completions.create(
                model=model, max_tokens=4000,
                messages=[{"role": "user", "content": content}])
            arr = _parse_json_array(T.checked_reply(client, resp))
            out = []
            for item in arr:
                try:
                    s, e = float(item["start"]) + offset, float(item["end"]) + offset
                except (KeyError, TypeError, ValueError):
                    continue
                text = str(item.get("text", "")).strip()
                if text and e > s:
                    out.append({"start": round(s, 2), "end": round(e, 2),
                                "text": text})
            return out
        except Exception:
            continue
    return None


def transcribe(video, run_dir, progress_cb=None):
    """云端多模态 ASR 转录（get_asr_model()，默认 doubao-seed-2.0-mini）。
    分块转录后按时间合并，诊断时落盘 transcript.txt（段级文本）与
    transcript_segments.json（句级时间戳）。某块失败重试 1 次再跳过。
    progress_cb(frac, desc) 按分块数回报进度。"""
    model = get_asr_model()
    duration = T.probe_video(video)["duration"]
    with tempfile.TemporaryDirectory(dir=run_dir) as tmp:
        chunks = extract_audio_chunks(video, tmp, duration)
        segs, failed = [], 0
        for i, (path, offset) in enumerate(chunks):
            if progress_cb:
                progress_cb(i / len(chunks), f"正在转写第 {i + 1}/{len(chunks)} 块")
            r = asr_chunk(path, offset, model)
            if r is None:
                failed += 1
                continue
            segs.extend(r)
    segs.sort(key=lambda s: s["start"])
    if not segs:
        raise RuntimeError(f"转录结果为空（共 {len(chunks)} 块，失败 {failed} 块）")
    if diagnostics_enabled() and diagnostic_text(model) and all(diagnostic_text(s["text"]) for s in segs):
        with open(os.path.join(run_dir, "transcript.txt"), "w",
                  encoding="utf-8") as f:
            f.write(f"# model={model} chunks={len(chunks)} failed={failed}\n")
            for s in segs:
                f.write(f"[{s['start']:7.2f} - {s['end']:7.2f}] {s['text']}\n")
        with open(os.path.join(run_dir, "transcript_segments.json"), "w",
                  encoding="utf-8") as f:
            json.dump(segs, f, ensure_ascii=False, indent=1)
    return {"segments": segs, "count": len(segs), "chunks": len(chunks),
            "failed_chunks": failed, "model": model}


def llm_pick_segments(segs, target_clips):
    """Kimi LLM 读转写文本选出值得保留的句子（返回序号），两次失败回退本地规则。"""
    listing = "\n".join(f"[{i}] ({s['start']:.2f}s - {s['end']:.2f}s) {s['text']}"
                        for i, s in enumerate(segs))
    prompt = (
        "你是视频剪辑师。下面是一段视频旁白/对话的 ASR 转录（带时间码）：\n"
        f"{listing}\n\n"
        f"任务：选出最具高光价值的 {target_clips} 句/段（预告片钩子、冲突、"
        "金句、情绪峰值优先）。严格输出 JSON 数组，不要输出任何其他文字：\n"
        '[{"index": <上面的序号>, "title": "<片段标题>", '
        '"reason": "<选它的理由>", "score": <1-10整数>}]')
    note = ""
    for _ in range(2):
        try:
            client = OpenAI(base_url=get_base_url(), api_key=get_api_key(), timeout=180.0)
            resp = client.chat.completions.create(
                model=get_model(), max_tokens=4000,
                messages=[{"role": "user", "content": prompt + note}])
            arr = T._extract_json(T.checked_reply(client, resp))
            if not isinstance(arr, list) or not arr:
                raise ValueError("LLM 输出为空或不是数组")
            picks = []
            for item in arr:
                idx = int(item.get("index", -1))
                if 0 <= idx < len(segs):
                    picks.append({"seg": segs[idx],
                                  "title": str(item.get("title", f"片段{idx}")),
                                  "reason": str(item.get("reason", "")),
                                  "score": max(1, min(10, int(item.get("score", 7))))})
            if picks:
                return picks
        except Exception:
            note = "\n【注意】你上次输出不是合法 JSON，请只输出 JSON 数组。"
    # 回退：按文本长度均匀取 top-N（保证流程不断）
    order = sorted(range(len(segs)), key=lambda i: -len(segs[i]["text"]))
    return [{"seg": segs[i], "title": f"转录段{i}",
             "reason": "LLM 选段失败，按文本长度回退", "score": 6}
            for i in sorted(order[:target_clips])]


def transcript_edl(picks, duration, target_clips):
    """把 LLM 选中的转录段映射回时间码：相邻（间隙≤1s）合并，钳制 2-15 秒。"""
    picks.sort(key=lambda p: p["seg"]["start"])
    merged = []
    for p in picks:
        if merged and p["seg"]["start"] - merged[-1]["end"] <= 1.0:
            m = merged[-1]
            m["end"] = p["seg"]["end"]
            m["score"] = max(m["score"], p["score"])
            m["reason"] += " / " + p["reason"]
        else:
            merged.append({"start": p["seg"]["start"], "end": p["seg"]["end"],
                           "title": p["title"], "reason": p["reason"],
                           "score": p["score"]})
    edl = []
    for m in sorted(merged, key=lambda x: -x["score"])[:target_clips]:
        start, end = max(0.0, m["start"] - 0.3), min(duration, m["end"] + 0.3)
        if end - start < 2.0:
            end = min(duration, start + 2.0)
        if end - start > 15.0:
            end = start + 15.0
        sc = m["score"]
        edl.append({"start": round(start, 2), "end": round(end, 2),
                    "title": m["title"], "reason": m["reason"],
                    "scores": {d: sc for d in DIMENSIONS}})
    edl.sort(key=lambda c: c["start"])
    return T._sanitize_edl(edl, duration)


class RouteB(_RouteRunner):
    """路线 B：ASR 文本驱动（云端多模态 ASR 转录 + LLM 选段）。"""

    route = "b"
    TODO_TEMPLATE = [("probe", "探测视频元信息"),
                     ("asr", "云端 ASR 句级转录"),
                     ("select", "LLM 读文本选段"),
                     ("edl", "时间码映射生成 EDL"),
                     ("render", "渲染片段与合集")]

    def run(self, video_path, target_clips=4, asr_audio=None,
            progress_cb=None, cancel_event=None, **_):
        # asr_audio：预处理导出的原片音轨（audio.wav），有则直接用它转录，
        # 不再从原片重复提取（时间码本来就是原始时间码，不映射）
        self.progress_cb = progress_cb
        params = {"video": video_path, "route": "b",
                  "asr_model": get_asr_model(), "asr_audio": asr_audio,
                  "target_clips": int(target_clips)}
        yield self._start(video_path, params, cancel_event)
        try:
            self._prog(0.02, "正在读取视频信息")
            probe = yield from self._step("probe", "probe_video",
                                          T.probe_video, video_path)
            self.ctx["probe"] = probe
            if not probe["has_audio"]:
                raise RuntimeError("视频无音轨，ASR 路线不可用")
            if asr_audio and not os.path.exists(asr_audio):
                asr_audio = None  # 预处理未导出音轨则回退原片

            def asr_step():
                return transcribe(asr_audio or video_path, self.run_dir,
                                  progress_cb=lambda f, d:
                                      self._prog(0.05 + 0.5 * f, d))
            tr = yield from self._step("asr", "transcribe", asr_step)
            self.ctx["segments"] = tr["segments"]

            self._prog(0.65, "正在请 LLM 挑选精彩句子")
            picks = yield from self._step("select", "llm_pick_segments",
                                          llm_pick_segments,
                                          tr["segments"], int(target_clips))
            self.ctx["picks"] = [{"index_seg": p["seg"], "score": p["score"]}
                                 for p in picks]

            self._prog(0.8, "正在把时间码排成剪辑方案")
            edl = yield from self._step("edl", "transcript_edl",
                                        transcript_edl, picks,
                                        probe["duration"], int(target_clips))
            if len(edl) < 2:
                raise RuntimeError(f"有效片段不足（{len(edl)} 个）")
            self.ctx["edl"] = edl

            self._prog(0.9, "正在渲染片段")
            yield from self._step("render", "render_clips",
                                  self._render_and_export, edl)
            self._prog(1.0, "完成")
        except Exception as e:
            self.state = "error"
            yield self._emit({"type": "error", "message": str(e)})
            return
        transcript = os.path.join(self.run_dir, "transcript.txt")
        yield self._finish({"transcript": transcript if diagnostics_enabled() and os.path.isfile(transcript) else None})


# ---------------------------------------------------------------- 路线 C：视觉打分

def score_only_edl(scores, target_clips, duration, interval):
    """纯分数排序选段（无 LLM 规划）：高于均值的相邻帧合并成段，按均分取 top-N。"""
    if not scores:
        return []
    frames = sorted(scores, key=lambda s: s["timestamp"])
    mean_total = sum(s["total"] for s in frames) / len(frames)
    gap_max = max(2 * interval, 3.0)
    # 1. 相邻高分帧（间隔≤2倍抽帧间隔）聚合成段
    groups, cur = [], []
    for s in frames:
        if (cur and s["total"] >= mean_total
                and s["timestamp"] - cur[-1]["timestamp"] <= gap_max):
            cur.append(s)
        else:
            if cur:
                groups.append(cur)
            cur = [s] if s["total"] >= mean_total else []
    if cur:
        groups.append(cur)
    # 2. 段 → 时间区间（向前后各扩半个间隔），钳制 3-15 秒
    cands = []
    for g in groups:
        start = max(0.0, g[0]["timestamp"] - interval / 2)
        end = min(duration, g[-1]["timestamp"] + interval / 2)
        if end - start < 3.0:
            end = min(duration, start + 3.0)
        if end - start > 15.0:
            end = start + 15.0
        avg = round(sum(s["total"] for s in g) / len(g), 1)
        best = max(g, key=lambda s: s["total"])
        cands.append({"start": round(start, 2), "end": round(end, 2),
                      "title": f"高分段 {start:.1f}s-{end:.1f}s",
                      "reason": f"{len(g)} 帧均分 {avg}：{best.get('reason', '')}",
                      "scores": {d: best[d] for d in DIMENSIONS},
                      "_rank": avg})
    # 3. 按均分排序取 top-N（不重叠）
    picked = []
    for c in sorted(cands, key=lambda x: -x["_rank"]):
        if len(picked) >= target_clips:
            break
        if any(c["start"] < p["end"] and c["end"] > p["start"] for p in picked):
            continue
        picked.append(c)
    # 4. 高分帧太分散凑不够时，回退到 top 帧直接扩段
    if len(picked) < min(2, target_clips):
        picked = T._fallback_edl(scores, target_clips, duration)
    else:
        for c in picked:
            c.pop("_rank")
        picked.sort(key=lambda c: c["start"])
    return picked


class RouteC(_RouteRunner):
    """路线 C：视觉学习驱动（抽帧 + VLM 四维打分 + 纯分数排序选段）。"""

    route = "c"
    TODO_TEMPLATE = [("probe", "探测视频元信息"),
                     ("sample", "均匀抽帧"),
                     ("score", "VLM 四维打分"),
                     ("edl", "纯分数排序选段"),
                     ("render", "渲染片段与合集")]

    def run(self, video_path, interval=0, target_clips=4,
            analysis_video=None, render_video=None, mapping=None,
            progress_cb=None, cancel_event=None, **_):
        # 有预处理结果时：抽帧/打分跑代理视频，EDL 映射回原始时间码后从原片渲染
        self.progress_cb = progress_cb
        av = analysis_video or video_path
        self.ctx["render_video"] = render_video
        params = {"video": video_path, "route": "c", "interval": interval,
                  "target_clips": int(target_clips),
                  "preprocessed": bool(mapping), "analysis_video": av}
        yield self._start(video_path, params, cancel_event)
        try:
            self._prog(0.02, "正在读取视频信息")
            probe = yield from self._step("probe", "probe_video",
                                          T.probe_video, av)
            self.ctx["probe"] = probe

            self._prog(0.08, "正在均匀抽帧")
            r = yield from self._step(
                "sample", "sample_frames", T.sample_frames, av,
                interval=interval or 0, max_frames=48,
                out_dir=os.path.join(self.run_dir, "frames"))
            self.ctx["frames"] = r["frames"]

            def score_step():
                return T.score_frames(
                    self.ctx["frames"], "",
                    progress_cb=lambda d, n: self._prog(
                        0.15 + 0.6 * d / max(n, 1),
                        f"正在给第 {d}/{n} 帧打分"))
            scores = yield from self._step("score", "score_frames", score_step)
            self.ctx["scores"] = scores

            self._prog(0.8, "正在按分数选段")
            edl = yield from self._step("edl", "score_only_edl",
                                        score_only_edl, scores,
                                        int(target_clips),
                                        probe["duration"], r["interval"])
            if mapping:
                edl = yield from self._step(
                    "edl", "map_to_orig", self._map_edl, edl, mapping)
            if len(edl) < 2:
                raise RuntimeError(f"有效片段不足（{len(edl)} 个）")
            self.ctx["edl"] = edl

            self._prog(0.9, "正在渲染片段")
            yield from self._step("render", "render_clips",
                                  self._render_and_export, edl)
            self._prog(1.0, "完成")
        except Exception as e:
            self.state = "error"
            yield self._emit({"type": "error", "message": str(e)})
            return
        yield self._finish()


# ---------------------------------------------------------------- 路线 D：LLM Agent

def run_route_d(video_path, interval=0, target_clips=4, target_duration=30,
                run_id=None, auto=True,
                analysis_video=None, render_video=None, mapping=None,
                segments_path=None, cancel_event=None):
    """路线 D：分层多角色 prompt 流水线（编导总览→评审精评→剪辑师合并）。
    有预处理结果时传 segments_path（分段即最小单位，原始时间码）。"""
    from .core import HighlightAgent

    agent = HighlightAgent(
        auto=auto, cancel_event=cancel_event,
        runs_dir=getattr(cancel_event, 'runs_dir', RUNS_DIR),
        run_id=run_id or f"d_{datetime.now():%Y%m%d_%H%M%S}")
    yield from agent.run(video_path, interval=interval,
                         target_clips=target_clips,
                         target_duration=target_duration, auto=auto,
                         analysis_video=analysis_video,
                         render_video=render_video, mapping=mapping,
                         segments_path=segments_path)
    return agent  # 生成器返回值，调用方可取回 agent 实例


ROUTE_CLASSES = {"a": RouteA, "b": RouteB, "c": RouteC}
