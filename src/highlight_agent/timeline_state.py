import copy
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from . import scene_ui
from .agent import tools as T
from .agent.tools import DIMENSIONS
from .clip_notes import _manual_note


@dataclass
class Clip:
    start: float
    end: float
    title: str = ""
    score: "float | None" = None
    description: "str | None" = None
    source: str = "manual"
    reason: str = ""
    scores: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)
    seg_ids: list = field(default_factory=list)
    physical: dict | None = None
    grades: dict | None = None
    views: int | None = None
    auto_lines: list | None = None

    def to_dict(self):
        data = asdict(self)
        for k in ("physical", "grades", "views", "auto_lines"):
            if data[k] is None:
                del data[k]
        return data

    @staticmethod
    def from_dict(d):
        d = dict(d or {})
        scores = d.get("scores") if isinstance(d.get("scores"), dict) else {}
        sc = d.get("score", scores.get("total") if scores else None)
        return Clip(start=float(d.get("start", 0)), end=float(d.get("end", 0)),
                    title=str(d.get("title", "")),
                    score=sc,
                    description=d.get("description", d.get("reason") or ""),
                    source=d.get("source") or "manual",
                    reason=str(d.get("reason", "")), scores=scores,
                    tags=d.get("tags") if isinstance(d.get("tags"), dict) else {},
                    seg_ids=list(d.get("seg_ids") or []),
                    physical=d.get("physical"), grades=d.get("grades"), views=d.get("views"),
                    auto_lines=d.get('auto_lines'))


@dataclass
class Track:
    id: str
    name: str
    kind: str
    clips: list = field(default_factory=list)
    sel: int = -1
    undo_stack: list = field(default_factory=list)

    def to_dict(self):
        d = asdict(self)
        d["clips"] = [c.to_dict() if isinstance(c, Clip) else c
                      for c in self.clips]
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d or {})
        return Track(id=d["id"], name=d["name"], kind=d["kind"],
                     clips=[Clip.from_dict(c) for c in d.get("clips", [])],
                     sel=d.get("sel", -1),
                     undo_stack=list(d.get("undo_stack", [])))


@dataclass
class Task:
    """一个剪辑任务 = 一组轨道 + 视频源（标签页）。"""
    id: str
    name: str
    video_path: str
    tracks: list = field(default_factory=list)
    active_track: str = "source"
    track_seq: int = 0
    duration: float = 0.0
    fps: float = 25.0
    kept_pts: list = field(default_factory=list)
    thumbs: list = field(default_factory=list)
    compilation: "str | None" = None
    run_dir: "str | None" = None
    clips: list = field(default_factory=list)   # 最近渲染片段文件（兼容旧键）

    def to_dict(self):
        d = asdict(self)
        d["tracks"] = [t.to_dict() if isinstance(t, Track) else t
                       for t in self.tracks]
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d or {})
        return Task(id=d["id"], name=d["name"], video_path=d["video_path"],
                    tracks=[Track.from_dict(t) for t in d.get("tracks", [])],
                    active_track=d.get("active_track", "source"),
                    track_seq=d.get("track_seq", 0),
                    duration=d.get("duration", 0.0), fps=d.get("fps", 25.0),
                    kept_pts=d.get("kept_pts") or [],
                    thumbs=d.get("thumbs") or [],
                    compilation=d.get("compilation"),
                    run_dir=d.get("run_dir"),
                    clips=d.get("clips") or [])


def _sanitize_user_edl(ui, text, duration, prev=None):
    try:
        data = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(data, list) or len(data) > max(500, len(prev or [])):
        return None
    # 增删相邻片会改变下标。舍入前按原始剪点找服务端切片，不能从浏览器
    # 回填评分、来源等元数据，也不能把已有的高帧率短片当成新片过滤掉。
    originals = {(c["start"], c["end"]): c for c in prev or []}
    # 合并、拆片和单边修剪不能把原始帧界重新舍入至毫秒。
    edges = {t for pair in originals for t in pair}
    frame = 1 / 24.0
    out = []
    for item in data:
        if not isinstance(item, dict):
            continue
        try:
            s, e = float(item["start"]), float(item["end"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(s) or not math.isfinite(e):
            continue
        if (s, e) in originals and 0 <= s < e <= duration + .001:
            out.append((s, True, originals[s, e]))
            continue
        s, e = max(0., s), min(e, duration)
        if e - s < frame:
            continue
        scores = None if item.get("scores", {}) is None else {d: 0 for d in DIMENSIONS}
        if ui.SCENE_LAB and prev:
            notes = [_manual_note(old) for old in prev if old['start'] < e and s < old['end']]
            if notes:
                item = dict(item, reason='\n'.join(dict.fromkeys(n for n in notes if n)))
        out.append((s, False, {
            "start": s if s in edges else round(s, 3), "end": e if e in edges else round(e, 3),
            "title": str(item.get("title") or f"镜头{len(out) + 1}"),
            "reason": str(item.get("reason") or ""), "scores": scores}))
    clean = []
    for _, unchanged, c in sorted(out, key=lambda row: row[0]):
        if unchanged:
            if clean and clean[-1]["end"] > c["start"]:
                if (clean[-1]["start"], clean[-1]["end"]) in originals:
                    return None
                clean[-1]["end"] = c["start"]
                if clean[-1]["end"] - clean[-1]["start"] < frame:
                    clean.pop()
            clean.append(dict(c))
            continue
        if clean and c["start"] < clean[-1]["end"]:
            c["start"] = clean[-1]["end"]
        if c["end"] - c["start"] >= frame:
            clean.append(Clip.from_dict(c).to_dict())
    return clean


def _norm_clips(clips, default_source=None):
    out = []
    for c in clips or []:
        cl = Clip.from_dict(c)
        if "source" not in (c or {}) and default_source:
            cl.source = default_source
        out.append(cl.to_dict())
    return out


def _source_track():
    return Track(id="source", name="默认", kind="source").to_dict()


def _high_water(rows, prefix, saved=0):
    numbers = (int(m[1]) for row in rows
               if (m := re.fullmatch(prefix + r"(\d+)", str(row.get("id", "")))))
    return max(saved, max(numbers, default=0))


def _new_task_id(ui, state):
    with ui._task_seq_lock:
        previous = _high_water(state.get("tasks", []), "task", state.get("task_seq", 0))
        ui._task_seq = max(ui._task_seq, previous) + 1
        state["task_seq"] = ui._task_seq
        return f"task{ui._task_seq}"


def _new_edit_track(task, clips):
    tracks = task["tracks"]
    n = _high_water(tracks, "t", task.get("track_seq", 0)) + 1
    task["track_seq"] = n
    return Track(id=f"t{n}", name=_unique_track_name(tracks), kind="edit",
                 clips=clips).to_dict()


def _unique_track_name(tracks):
    names = {t.get("name") for t in tracks}
    n = 1
    while f"剪辑{n}" in names:
        n += 1
    return f"剪辑{n}"


def _active(state):
    """当前激活轨道；兜底源视频轨。"""
    tracks = state.get("tracks") or []
    for t in tracks:
        if t["id"] == state.get("active_track"):
            return t
    return tracks[0] if tracks else _source_track()


def _cur_task(state):
    """tl_state 中当前激活的 Task（dict）；无则 None。"""
    tasks = (state or {}).get("tasks") or []
    for t in tasks:
        if t["id"] == state.get("active_task"):
            return t
    return tasks[0] if tasks else None


def _edit_state(ui, state):
    if state.get("_source", {}).get("uploading") or any(ui._busy(t) for t in state.get("tasks", [])):
        return state
    return dict(state)


def _replace_task(state, task):
    state["tasks"] = [task if t["id"] == task["id"] else t
                      for t in state["tasks"]]
    return state


def _selection(track):
    clips = track.get("clips", []) if track["kind"] == "edit" else []
    idx = track.get("sel", -1)
    return idx if isinstance(idx, int) and 0 <= idx < len(clips) else -1


def _set_selection(track, payload):
    track["sel"] = payload.get("sel", -1)
    track["sel"] = _selection(track)
    indices = payload.get("selSet")
    if isinstance(indices, list):
        track["selSet"] = [i for i in indices if isinstance(i, int)
                           and 0 <= i < len(track["clips"])]
    else:
        track.pop("selSet", None)


def _matches_track(task, payload, assess_cursor=None):
    # 兼容无标识的旧版桥；新桥必须同时匹配项目和轨道，不能把迟到事件写进当前轨。
    if "task_id" not in payload and "track_id" not in payload:
        return True
    # 评估、手编、撤销和时间轴写入共享轨道水位，较早发出的事件不能覆盖新内容。
    if assess_cursor and type(payload.get("n")) is int:
        committed = assess_cursor.get((task["id"], _active(task)["id"]))
        if committed and payload["n"] <= committed:
            return False
    return (payload.get("task_id") == task["id"]
            and payload.get("track_id") == _active(task)["id"])


def _mark_track_write(data, cursor):
    if (cursor is not None and "task_id" in data and "track_id" in data
            and type(data.get("n")) is int and 0 < data["n"] < 2**53):
        cursor[data["task_id"], data["track_id"]] = data["n"]


def _tracks_undo_msg(ui, before_task, after_task):
    before = before_task["tracks"]
    after = after_task["tracks"]
    changed, = {t["id"] for t in before} ^ {t["id"] for t in after}
    # 撤销必须从 after 所在轨发起；恢复必须从 before 所在轨发起。
    def snapshot(target, origin):
        return {"task_id": target["id"], "track_id": origin["active_track"],
                "changed_id": changed, "tracks": target["tracks"],
                "active_track": target["active_track"]}

    snap = {"kind": "tracks", "task_id": after_task["id"],
            "track_id": after_task["active_track"],
            "before": snapshot(before_task, after_task),
            "after": snapshot(after_task, before_task)}
    return json.dumps({"nonce": ui.time.time_ns(), "snap": snap}, ensure_ascii=False)


def _edl_undo_msg(ui, task, clips, previous=None, *, kept_pts=None):
    previous = previous or {}
    snap = {"task_id": task["id"], "track_id": task["active_track"],
            "edl": clips, "kf": (task.get("kept_pts") or []) if kept_pts is None else kept_pts,
            "sel": _selection(previous) if previous else -1, "selSet": previous.get("selSet") or []}
    return json.dumps({"nonce": ui.time.time_ns(), "snap": snap}, ensure_ascii=False)


def _range_clip(start, end, previous=None):
    return Clip(start=start, end=end, title=(previous or {}).get('title') or '图钉切片',
                description=_manual_note(previous) if previous else '',
                tags=copy.deepcopy(previous.get('tags') or {}) if previous else {}).to_dict()


def _snap_edl_to_bounds(ui, edl, bounds, dur, fps):
    """把 EDL 边界吸附到最近的合法边界点（保留帧时间点 + 片尾）。"""
    def nearest(p):
        return min(bounds, key=lambda x: abs(x - p))

    out = []
    for c in edl:
        s, e = nearest(c["start"]), nearest(c["end"])
        if e - s < 1 / fps:
            i = bounds.index(e)
            if i + 1 < len(bounds):
                e = bounds[i + 1]
            else:
                j = bounds.index(s)
                if j > 0:
                    s = bounds[j - 1]
        if e - s < 1 / fps:
            continue
        if ui.SCENE_LAB and (c['start'], c['end']) != (round(s, 3), round(e, 3)):
            c = _range_clip(round(s, 3), round(e, 3), c)
        else:
            c = dict(c)
        c["start"], c["end"] = round(s, 3), round(e, 3)
        out.append(c)
    return T._sanitize_edl(out, dur) if out else []


def _local_stamp(path):
    if isinstance(path, str) and '://' not in path and not path.replace('\\', '/').startswith('//'):
        try:
            if os.path.isfile(path):
                return scene_ui._stamp(path)
        except OSError:
            pass
    return None


def _scene_basis(task):
    """只认发起任务自己的原片。缺少绑定的旧工程不能回退到净片或共用上传框。"""
    video = task['video_path']
    timing = task.get('_scene_timing')
    prior = task.get('_scene_prep')
    if not timing and (prior or '_scene_input' in task):
        return None
    orig = task.get('_scene_input') if timing else video
    if not orig or (timing and orig == video and (
            timing['seams'] or timing['good_intervals'] != [[0, timing['orig_duration']]])):
        return None
    try:
        source_stamp = scene_ui._stamp(orig) if os.path.isfile(orig) else None
        stamp = scene_ui._stamp(video) if timing else source_stamp
    except OSError:
        return None
    if timing and not prior and source_stamp is None:
        return None
    if prior and (prior.get('task_id') != task['id'] or prior.get('video') != video
                  or prior.get('stamp') != stamp or prior.get('original') != (orig, source_stamp)):
        return None
    return orig, source_stamp, stamp


def _scene_can_recut(task, media, timing):
    prior = task.get('_scene_timing')
    if not (prior or task.get('track_seq') or task.get('kept_pts') or 'frame_pins' in task or any(
            t['kind'] != 'source' or t['clips'] or t.get('undo_stack') or t.get('history_limit')
            for t in task['tracks'])):
        return True
    if task['duration'] != media['duration'] or task['fps'] != media['fps']:
        return False
    if prior:
        return prior == timing
    return (timing['orig_duration'] == timing['clean_duration'] == timing['end'] == task['duration']
            and timing['good_intervals'] == [[0, task['duration']]])
