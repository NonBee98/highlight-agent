"""预处理媒体读写：检测区间、提取剪点、转码及净时间轴产物。"""
import json
import tempfile
import shutil
from array import array
from contextlib import ExitStack
from itertools import chain
import math
import os
import re
from contextvars import ContextVar

from ..agent import acceleration as accel
from ..agent import tools as T
from ..agent.trace import diagnostics_enabled


# 同步流水线的设备快照，旁路重试也不能重读界面设置。
_DEVICE_EVENT = ContextVar('preprocess_device', default=None)
_RAW_FRAME_BYTES = 160 * 96 * 3


# mobilenet 是旧工程和 CLI 的兼容 ID，实际共用 CPUBone-Nano 特征。
MERGE_THRESHOLDS = {"mobilenet": 0.991, "viclip": 0.930, "none": 0.930}


DEFAULTS = {
    "scene_threshold": 0.3,
    "use_black": True,
    "black_pix_th": 0.10,
    "black_min_d": 0.1,
    "use_freeze": True,
    "freeze_min_d": 1.5,
    "freeze_noise": 0.001,
    "use_blur": True,
    "blur_th": 0.15,
    "blur_min_d": 0.5,
    "use_motion": False,
    "motion_sensitivity": 0.5,
    "repeat_strength": 0.0,
    "merge_threshold": MERGE_THRESHOLDS["mobilenet"],
    "merge_encoder": "mobilenet",
    "target_clips": 0,  # 正数按目标数聚类；零按阈值合并。
    "min_clip_d": 1.0,
    "max_clip_d": 0.0,
}


def _check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("预处理已取消")


def _media_run(cmd):
    event = _DEVICE_EVENT.get()
    if event is not None and accel.apple_silicon():
        return T._run(cmd, cancel_event=event)
    return T._run(cmd)


def _logs(cmd):
    return T._media_logs(cmd, _media_run, _DEVICE_EVENT.get())


def _lines(log):
    log.seek(0)
    while line := log.readline(65537):
        _check_cancel(_DEVICE_EVENT.get())
        if len(line) > 65536:
            raise ValueError("媒体探测日志单行过长")
        yield line.rstrip("\r\n")


def _tail(log):
    last = ""
    for line in _lines(log):
        last = (last + line + "\n")[-300:]
    return last


def _quality_pass(video, duration, *, black=None, freeze=None, blur=None):
    # 同一输入流只解码一次。每路独立 -vf/-f null，沿用单项扫描的自动选流和
    # 像素格式协商。串联时 blackdetect 会先将 RGB 转为 YUV，改变后两项结果。
    filters = []
    if black is not None:
        pix_th, min_d = black
        filters.append(f"blackdetect=d={min_d}:pix_th={pix_th}")
    if freeze is not None:
        noise, min_d = freeze
        filters.append(f"freezedetect=n={noise}:d={min_d}")
    if blur is not None:
        # 多路时只把模糊分数及其时间戳写到 stdout，隔离并行日志和其他元数据。
        output = ":key=lavfi.blur:file=-" if filters else ""
        filters.append("fps=4,blurdetect,metadata=mode=print" + output)
    cmd = ["ffmpeg", "-nostats", "-loglevel", "level+info", "-hwaccel", "none", "-i", video]
    for vf in filters:
        cmd.extend(["-vf", vf, "-an", "-f", "null", "-"])
    with _logs(cmd) as (rc, out, err):
        # VFR 经空封装器舍入后的 DTS 重复不是输入错误，检测器拿到的是原始 PTS。
        diagnostic = re.compile(r"^(?:\[(?!null @ )[^\]\n]+ @ [^\]\n]+\] )*"
                                r"\[(?:error|fatal|panic)\] .+")
        empty = False
        for line in _lines(err):
            if diagnostic.match(line):
                raise RuntimeError(f"视频质量检测失败: {line[-300:]}")
            empty |= "Output file is empty" in line
        if rc:
            raise RuntimeError(f"视频质量检测失败: {_tail(err)}")
        black_iv = _detected_intervals(_lines(err), "black", duration) if black is not None else []
        freeze_iv = _detected_intervals(_lines(err), "freeze", duration) if freeze is not None else []
        blur_iv = []
        if blur is not None:
            metadata = _lines(out)
            if len(filters) == 1:
                metadata = chain(metadata, (value for line in _lines(err)
                                            for value in _filter_lines(line, "metadata")
                                            if value.startswith(("frame:", "lavfi.blur="))))
            first = next(metadata, None)
            if first is None:
                if not empty:
                    raise ValueError("模糊检测未输出帧信息")
            else:
                blur_iv = _blur_intervals(chain((first,), metadata), *blur, duration)
    return black_iv, freeze_iv, blur_iv


def _filter_lines(log, name):
    # 只解析检测器日志，不把输入标签、文件名或其他滤镜的元数据当作区间。
    return re.findall(rf"^\[(?:Parsed_)?{name}(?:_\d+)? @ [^\]\n]+\] (?:\[info\] )?(.*)$", log, re.M)


def _detected_intervals(log, kind, duration):
    # 沿用原正则的冒号后紧跟数值规则，不能在提速时改变既有剔除范围。
    starts, ends = [], []
    for line in log.splitlines() if isinstance(log, str) else log:
        for text in _filter_lines(line, kind + "detect"):
            starts.extend(float(x) for x in re.findall(rf"{kind}_start:([\d.]+)", text))
            ends.extend(float(x) for x in re.findall(rf"{kind}_end:([\d.]+)", text))
    return _pair_intervals(starts, ends, duration)


def _blur_intervals(metadata, blur_th, min_d, duration):
    # 帧头和分数必须配对；纯色帧的 ±nan 仍按旧逻辑跳过，不能算作清晰帧。
    iv, start = [], None
    lines = iter(metadata)
    for line in lines:
        value = next(lines, None)
        if value is None:
            raise ValueError("模糊检测帧信息不完整")
        header = re.fullmatch(r"frame:\s*\d+\s+pts:\s*-?\d+\s+pts_time:(\S+)\s*", line)
        score = re.fullmatch(r"lavfi\.blur=(\S+)", value)
        if not header or not score:
            raise ValueError("模糊检测帧信息格式错误")
        t, b = float(header[1]), float(score[1])
        if not (t >= 0 and math.isfinite(t) and math.isfinite(b)):
            continue
        if b < blur_th:
            if start is None:
                start = t
        else:
            if start is not None:
                if t - start >= min_d:
                    iv.append((start, t))
                start = None
    if start is not None and duration - start >= min_d:
        iv.append((start, duration))
    return iv


def _pair_intervals(starts, ends, duration):
    """把 start/end 日志配成区间；末尾未闭合的区间延伸到 duration。"""
    out = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else duration
        if e > s:
            out.append((s, min(e, duration)))
    return out


def _merge_intervals(ivs):
    """合并重叠/相接的区间。"""
    ivs = sorted(ivs)
    out = []
    for s, e in ivs:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _complement(bad, duration):
    """好区间 = [0, duration] 减去坏区间的补集。"""
    good, cur = [], 0.0
    for bs, be in sorted(bad):
        if bs > cur:
            good.append((cur, bs))
        cur = max(cur, be)
    if cur < duration:
        good.append((cur, duration))
    return [(s, e) for s, e in good if e - s > 0]


def _finite_time(value):
    if isinstance(value, bool):
        return None
    try:
        t = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return t if math.isfinite(t) else None


def _keyframe_pts(video):
    # nokey 仅作解码优化，部分解码器仍会输出非关键帧。时间原点与
    # ffmpeg 的 trim 一致，不能减去首个视频帧时间而消掉音视频偏移。
    cmd = ["ffprobe", "-v", "error", "-skip_frame", "nokey", "-select_streams", "v:0",
           "-show_entries", "frame=key_frame,pts_time,best_effort_timestamp_time:frame_side_data=:format=start_time",
           "-of", "compact", video]
    with _logs(cmd) as (rc, out, err):
        if rc:
            raise RuntimeError(f"ffprobe 关键帧探测失败: {_tail(err)}")
        return _keyframe_times(_lines(out))


def _keyframe_times(lines):
    # format 写在 frames 之后；只暂存每个候选的一个 double，不保留逐帧字典。
    times = array('d')
    origin = 0.0
    for line in lines:
        if line.startswith('{'):
            # 兼容直接回传单行 JSON 的旧执行器。
            data = json.loads(line)
            origin = _finite_time(data.get('format', {}).get('start_time')) or 0.0
            frames = data.get('frames', ())
        else:
            section, *fields = line.split('|')
            item = dict(field.split('=', 1) for field in fields if '=' in field)
            if section == 'format':
                origin = _finite_time(item.get('start_time')) or 0.0
            frames = (item,) if section == 'frame' else ()
        for frame in frames:
            if not isinstance(frame, dict) or str(frame.get('key_frame')) != '1':
                continue
            t = _finite_time(frame.get('pts_time'))
            if t is None:
                t = _finite_time(frame.get('best_effort_timestamp_time'))
            if t is not None:
                times.append(t)
    # 常规解码按显示顺序输出，异常的乱序或重复 PTS 仍按旧逻辑排序去重。
    pts = [round(t - origin, 6) for t in times if t >= origin and math.isfinite(t - origin)]
    if any(pts[i] <= pts[i - 1] for i in range(1, len(pts))):
        return sorted(set(pts))
    return pts


def extract_iframes(video, out_dir, extract_jpg=True):
    """返回 (关键帧路径, 容器起点相对秒数)。只取切点时不生成图片。"""
    if not extract_jpg:
        return [], _keyframe_pts(video)
    # 抽图和取时间共用一次解码。按选中后的 n 关联文件，不能把缺图或
    # 无效时间后的图片前移。用微秒整数避免 showinfo 的 pts_time 丢精度。
    os.makedirs(out_dir, exist_ok=True)
    pattern = os.path.join(out_dir, "i_%05d.jpg")
    cmd = ["ffmpeg", "-y", "-nostats", "-hwaccel", "none", "-copyts", "-start_at_zero", "-skip_frame",
           "nokey", "-i", video, "-map", "0:v:0", "-vf", "select=key,settb=AVTB,showinfo",
           "-fps_mode", "passthrough", "-q:v", "3", pattern]
    images = {}
    info = re.compile(r"\[Parsed_showinfo_\d+ [^\]]+\]\s+n:\s*(\d+)"
                      r"\s+pts:\s*(\d+)\s+.*?\biskey:1\b")
    with _logs(cmd) as (rc, _, err):
        if rc:
            raise RuntimeError(f"关键帧抽取失败: {_tail(err)}")
        for line in _lines(err):
            for n, us in info.findall(line):
                path = os.path.join(out_dir, f"i_{int(n) + 1:05d}.jpg")
                if os.path.isfile(path):
                    images.setdefault(int(us) / 1_000_000, path)
    if not images:
        raise RuntimeError("未探测到任何有效关键帧")
    pts = sorted(images)
    return [images[t] for t in pts], pts


def extract_scene_frames(video, out_dir,
                         threshold=DEFAULTS["scene_threshold"],
                         extract_jpg=True):
    """返回切换帧路径和 PTS；只取切点时不生成图片。"""
    cmd = ["ffmpeg", "-nostats", "-hwaccel", "none", "-i", video,
           "-vf", f"select='gt(scene,{threshold})',showinfo"]
    if extract_jpg:
        os.makedirs(out_dir, exist_ok=True)
        pattern = os.path.join(out_dir, "s_%05d.jpg")
        cmd.extend(["-y", "-fps_mode", "vfr", "-q:v", "4", pattern])
    else:
        cmd.extend(["-an", "-f", "null", "-"])
    with _logs(cmd) as (rc, _, err):
        if rc:
            if extract_jpg and any("Nothing was written" in line for line in _lines(err)):
                return [], []
            raise RuntimeError(f"场景切换帧抽取失败: {_tail(err)}")
        pts = [float(m) for line in _lines(err) for m in re.findall(r"pts_time:([\d.]+)", line)]
    if not extract_jpg:
        pts.sort()
        return [], pts
    frames = [os.path.join(out_dir, f"s_{i + 1:05d}.jpg")
              for i in range(len(pts))]
    frames = [f for f in frames if os.path.exists(f)]
    return frames, pts[:len(frames)]


def _merge_fragments(bounds, min_clip_d):
    """仅处理一个连续好区间。连续短段攒够最短时长即在该切点结段。"""
    merged = []
    start = bounds[0]
    for i, end in enumerate(bounds[1:], 1):
        if round(end - start, 9) < min_clip_d:
            has_next = i + 1 < len(bounds)
            next_d = round(bounds[i + 1] - end, 9) if has_next else 0
            if has_next and next_d < min_clip_d:
                continue  # 下一段也短，先一起累积，不让前面长段吞掉整串
            # 孤立碎段或不足最短时长的余段，选较长邻居；等长优先前段。
            if merged and round(merged[-1][1] - merged[-1][0], 9) >= next_d:
                start = merged.pop()[0]
            elif has_next:
                continue
            # 两侧均无邻居时保留整个短区间。
        merged.append((start, end))
        start = end
    return merged


def _concat_filters(good, has_audio, prefix=""):
    filters, labels = [], []
    for i, (s, e) in enumerate(good):
        filters.append(f"[0:v]trim=start={s}:end={e},"
                       f"setpts=PTS-STARTPTS[{prefix}v{i}]")
        labels.append(f"[{prefix}v{i}]")
        if has_audio:
            filters.append(f"[0:a]atrim=start={s}:end={e},"
                           f"asetpts=PTS-STARTPTS[{prefix}a{i}]")
            labels.append(f"[{prefix}a{i}]")
    output = f"[{prefix}v]" + (f"[{prefix}a]" if has_audio else "")
    filters.append("".join(labels) +
                   f"concat=n={len(good)}:v=1:a={int(bool(has_audio))}{output}")
    return filters


def _render_cleaned(video, cleaned_path, good, has_audio, raw_path=None):
    filters = _concat_filters(good, has_audio)
    audio = ["-map", "[a]", "-c:a", "aac"] if has_audio else ["-an"]
    sidecar = []
    source = "[v]"
    if raw_path:
        # 共用一次解码；不要在主路 concat 后 split，否则 RGB 转换会丢失
        # HDR 环境光元数据。旁路沿用音视频共同计时，避免多段累积偏移。
        filters.extend(_concat_filters(good, has_audio, "sample"))
        if has_audio:
            filters.append("[samplea]anullsink")
        filters.append("[samplev]fps=4:start_time=0,"
                       "scale=160:96:force_original_aspect_ratio=decrease,"
                       "pad=160:96:(ow-iw)/2:(oh-ih)/2:color=0x7c7468,"
                       "format=rgb24[small]")
        # RGB 直接落盘，提取特征时只按索引读取一批。限制临时磁盘占用而非片长。
        budget = shutil.disk_usage(os.path.dirname(os.path.abspath(raw_path))).free // 4
        max_frames = budget // _RAW_FRAME_BYTES
        if not max_frames:
            raise RuntimeError("旁路抽帧超出临时空间预算")
        sidecar = ["-frames:v", str(max_frames),
                   "-map", "[small]", "-c:v", "rawvideo", "-threads:v", "1",
                   "-f", "rawvideo", raw_path]
    graph = ";".join(filters)
    with ExitStack() as stack:
        args = ["-filter_complex", graph]
        # Windows 命令行有长度上限；不得只拼前 N 段。保持原有 trim 与 concat 计时。
        if len(graph) > 24000 and not accel.apple_silicon():
            tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=os.path.dirname(cleaned_path)))
            script = os.path.join(tmp, 'clean.ffscript')
            with open(script, 'x', encoding='ascii') as f:
                f.write(graph)
            args = ['-/filter_complex', script]
        cmd = ["ffmpeg", "-y", "-hwaccel", "none", "-i", video, *args,
               *sidecar, "-map", source, *audio, "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "20", "-pix_fmt", "yuv420p", cleaned_path]
        with _logs(cmd) as (rc, _, err):
            if rc or not os.path.exists(cleaned_path):
                raise RuntimeError(f"视频转码失败: {_tail(err)}")
            if raw_path and os.path.getsize(raw_path) >= max_frames * _RAW_FRAME_BYTES:
                raise RuntimeError("旁路抽帧达到上限，不能使用可能截断的样本")


def cleaned_time(t, good):
    """原片时间映射到净片；编码后提取的关键帧不再映射。"""
    acc = 0.0
    for gs, ge in good:
        if t >= ge:
            acc += ge - gs
        elif t > gs:
            acc += t - gs
            break
        else:
            break
    return round(acc, 3)


def _export_audio(video, out_dir, probe, report):
    # ASR 使用原片而非净片音轨。
    audio_path = None
    if probe["has_audio"]:
        report(.96, "正在提取音频")
        audio_path = os.path.join(out_dir, "audio.wav")
        cmd = ["ffmpeg", "-y", "-nostats", "-hwaccel", "none", "-i", video, "-vn", "-ac", "1",
               "-ar", "16000", audio_path]
        with _logs(cmd) as (rc, _, err):
            if rc:
                audio_path = None
    return audio_path


def _save_motion(out_dir, motion_result, good, cancel_event):
    if motion_result is None:
        return None, 0

    def kept_samples():
        for sample in motion_result["samples"]:
            _check_cancel(cancel_event)
            if any(gs <= sample.mid < ge for gs, ge in good):
                yield sample

    if out_dir is None:
        # 场景路线不读取旧的光流文件；仅保留已筛选样本的统计。
        return None, sum(1 for _ in kept_samples())
    count = 0
    motion_path = os.path.join(out_dir, "motion.json")
    with open(motion_path, "w", encoding="utf-8") as f:
        f.write('[')
        for m in kept_samples():
            row = m.to_dict()
            for k in ("t0", "t1", "mid"):
                row[k] = cleaned_time(row[k], good)
            if count:
                f.write(', ')
            f.write(json.dumps(row))
            count += 1
        f.write(']')
    return motion_path, count


def save_outputs(video, out_dir, *, strategy, strategy_label, probe, good, bad, removed_sec,
                 motion_result, cleaned_path, initial, clips, seams, merge, note, params,
                 report, cancel_event, scene_only=False):
    diagnostics = diagnostics_enabled()
    legacy_files = not scene_only or diagnostics
    clean_dur = round(sum(e - s for s, e in good), 2)
    avg_clip_len = round(clean_dur / len(clips), 2)
    audio_path = clips_path = mapping_path = None
    if legacy_files:
        audio_path = _export_audio(video, out_dir, probe, report)
        _check_cancel(cancel_event)
        clips_path = os.path.join(out_dir, "clips.json")
        with open(clips_path, "w", encoding="utf-8") as f:
            json.dump(clips, f, ensure_ascii=False, indent=1)
        # mapping.json：恒等映射（下游 run_agent/map_time 兼容）
        mapping_path = os.path.join(out_dir, "mapping.json")
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump([{"proxy_time": 0.0, "orig_time": 0.0},
                       {"proxy_time": clean_dur, "orig_time": clean_dur}],
                      f, ensure_ascii=False, indent=1)
    motion_path, motion_count = _save_motion(out_dir if legacy_files else None, motion_result, good, cancel_event)
    stats = {
        "strategy": strategy,
        "strategy_label": strategy_label,
        "orig_duration": probe["duration"],
        "clean_duration": clean_dur,
        "proxy_duration": clean_dur,        # 兼容旧键
        "removed_sec": removed_sec,
        "removed": dict(removed_sec),       # 兼容旧 stats 明细键
        "removed_total": round(sum(e - s for s, e in bad), 2),
        "n_segments": len(clips),
        "avg_clip_len": avg_clip_len,
        "good_intervals": [[round(s, 3), round(e, 3)] for s, e in good],
        "pre_merge_clips": initial,
        "seams": seams,
        "merge": merge,
        "note": note,
        "has_audio": probe["has_audio"],
        "audio_exported": audio_path is not None,
        "params": params,
        "proxy": cleaned_path,
        "audio": audio_path,
        "mapping_path": mapping_path,
        "motion_path": motion_path,         # 运动分析切：cleaned 时间轴采样
        "motion_samples": motion_count,
        "segments_path": clips_path,        # 兼容：路线 D 读分段
        "clips_path": clips_path,
        "stats_path": os.path.join(out_dir, "stats.json") if diagnostics else None,
        "frames_dir": None,
        "kept_pts": [],
    }
    _check_cancel(cancel_event)
    if not legacy_files:
        stats["clips"] = clips
    if diagnostics:
        with open(stats["stats_path"], "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
    report(1.0, f"预处理完成：{len(clips)} 段，平均 {avg_clip_len:g} 秒")
    return stats


def load_mapping(path):
    """加载 mapping.json：[{proxy_time, orig_time}]，按 proxy_time 排序。"""
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    return sorted(m, key=lambda p: p["proxy_time"])


def map_time(t, mapping):
    """代理时间 → 原始时间：相邻映射点线性插值，两端钳制。"""
    if not mapping:
        return t
    if t <= mapping[0]["proxy_time"]:
        return mapping[0]["orig_time"]
    if t >= mapping[-1]["proxy_time"]:
        return mapping[-1]["orig_time"]
    for i in range(len(mapping) - 1):
        p0, p1 = mapping[i], mapping[i + 1]
        if p0["proxy_time"] <= t <= p1["proxy_time"]:
            span = p1["proxy_time"] - p0["proxy_time"]
            ratio = (t - p0["proxy_time"]) / span if span > 1e-9 else 0.0
            return p0["orig_time"] + ratio * (p1["orig_time"] - p0["orig_time"])
    return mapping[-1]["orig_time"]


def map_edl(edl, mapping, orig_duration):
    """把 EDL（代理时间码）整体映射回原始时间码并做合法性校验。"""
    mapped = []
    for c in edl:
        s = max(0.0, min(map_time(c["start"], mapping), orig_duration))
        e = max(0.0, min(map_time(c["end"], mapping), orig_duration))
        if e - s < 0.5:
            e = min(orig_duration, s + 1.0)
        if e - s < 0.5:
            continue
        mapped.append({"start": round(s, 2), "end": round(e, 2),
                       "title": c.get("title", ""), "reason": c.get("reason", ""),
                       "scores": c.get("scores", {})})
    mapped.sort(key=lambda c: c["start"])
    return T._sanitize_edl(mapped, orig_duration)
