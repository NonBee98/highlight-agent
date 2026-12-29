import copy
import json
import math
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from ..advanced import scene_ui
from ..agent import tools as T
from ..agent.tools import DIMENSIONS
from ..clip_notes import _user_note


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
    main_id: int | None = None

    def to_dict(self):
        data = asdict(self)
        for k in ("physical", "grades", "views", "auto_lines", "main_id"):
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
                    auto_lines=d.get('auto_lines'), main_id=d.get('main_id'))


@dataclass
class Track:
    id: str
    name: str
    kind: str
    clips: list = field(default_factory=list)
    sel: int = -1
    undo_stack: list = field(default_factory=list)
    frame_pins: list | None = None
    selSet: list | None = None
    history_limit: int | None = None

    def to_dict(self):
        d = asdict(self)
        for key in ('frame_pins', 'selSet', 'history_limit'):
            if d[key] is None:
                del d[key]
        d["clips"] = [c.to_dict() if isinstance(c, Clip) else c
                      for c in self.clips]
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d or {})
        return Track(id=d["id"], name=d["name"], kind=d["kind"],
                     clips=[Clip.from_dict(c) for c in d.get("clips", [])],
                     sel=d.get("sel", -1),
                     undo_stack=list(d.get("undo_stack", [])),
                     frame_pins=list(d["frame_pins"]) if "frame_pins" in d else None,
                     selSet=list(d["selSet"]) if "selSet" in d else None,
                     history_limit=d.get("history_limit"))


@dataclass
class Task:
    """一个剪辑任务 = 一组轨道 + 视频源（标签页）。"""
    id: str
    name: str
    video_path: str | None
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
    input_path: str | None = None
    global_description: str = ""

    def to_dict(self):
        d = asdict(self)
        if not self.global_description:
            d.pop('global_description')
        if self.input_path is None and self.video_path:
            d.pop("input_path")  # 旧格式 Task 不声明原片身份。
        d["tracks"] = [t.to_dict() if isinstance(t, Track) else t
                       for t in self.tracks]
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d or {})
        tracks = [Track.from_dict(t) for t in d.get("tracks", [])]
        if "frame_pins" in d:
            for track in tracks:
                if track.id == d.get("active_track", "source") and track.frame_pins is None:
                    track.frame_pins = list(d["frame_pins"])
        return Task(id=d["id"], name=d["name"], video_path=d["video_path"],
                    input_path=d.get("input_path"), global_description=d.get("global_description", ""),
                    tracks=tracks,
                    active_track=d.get("active_track", "source"),
                    track_seq=d.get("track_seq", 0),
                    duration=d.get("duration", 0.0), fps=d.get("fps", 25.0),
                    kept_pts=d.get("kept_pts") or [],
                    thumbs=d.get("thumbs") or [],
                    compilation=d.get("compilation"),
                    run_dir=d.get("run_dir"),
                    clips=d.get("clips") or [])


def _sanitize_user_edl(ui, text, duration, prev=None, *, fps=25.0):
    """整轨更新：空数组表示主动清空，任何非法成员都必须拒绝整次写入。"""
    try:
        data = json.loads(text)
        if (not isinstance(data, list) or len(data) > max(500, len(prev or []))
                or type(duration) not in (int, float) or not math.isfinite(duration)
                or type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0):
            return None
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None
    # 仅从服务端按原始剪点复用元数据，保留已有短片和工程允许的精确尾点。
    originals = {(c["start"], c["end"]): c for c in prev or []}
    tails = {end for _, end in originals if duration < end <= duration + .001}
    clean = []
    last = 0.
    for item in data:
        if not isinstance(item, dict):
            return None
        s, e = item.get('start'), item.get('end')
        if (type(s) not in (float, int) or type(e) not in (float, int)
                or not last <= s < e or s >= duration or not (e <= duration or e in tails)):
            return None
        last = e
        if (s, e) in originals:
            clean.append(dict(originals[s, e]))
            continue
        # 与菜单一致按当前素材的一帧校验；容差仅用于浮点相减，绝不重写端点。
        if e - s < 1 / fps - 1e-9:
            return None
        scores = None if item.get("scores", {}) is None else {d: 0 for d in DIMENSIONS}
        if ui.SCENE_LAB and prev:
            notes = [_user_note(old) for old in prev if old['start'] < e and s < old['end']]
            if notes:
                item = dict(item, reason='\n'.join(dict.fromkeys(n for n in notes if n)))
        clean.append(Clip.from_dict({
            "start": s, "end": e,
            "title": str(item.get("title") or f"镜头{len(clean) + 1}"),
            "reason": str(item.get("reason") or ""), "scores": scores}).to_dict())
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


def _input_path(task):
    if not task:
        return None
    if 'input_path' in task:
        return task['input_path']
    return task.get('_scene_input') or task.get('video_path')


def _edit_state(ui, state):
    # 多源工作区只有一个活对象。后台写入的是发起页，不以当时的整棵快照替换前台。
    source = state.get("_source", {})
    if source.get("workspace") or source.get("uploading") or any(ui._busy(t) for t in state.get("tasks", [])):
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
        return "input_path" not in task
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
    # 只保留可恢复的轨道信息，不能把旧 Python 栈递归塞到浏览器双栈中。
    def rows(task):
        return [{k: v for k, v in t.items() if k != "undo_stack"} for t in task["tracks"]]

    def snapshot(target, origin):
        # 删除前置条件由回放端从另一侧取，双栈不再复制一整条轨。
        return {"task_id": target["id"], "track_id": origin["active_track"],
                "changed_id": changed, "tracks": rows(target),
                "active_track": target["active_track"]}

    snap = {"kind": "tracks", "task_id": after_task["id"],
            "track_id": after_task["active_track"],
            "before": snapshot(before_task, after_task),
            "after": snapshot(after_task, before_task)}
    return json.dumps({"nonce": ui.time.time_ns(), "snap": snap}, ensure_ascii=False, separators=(",", ":"))


def _edl_undo_msg(ui, task, clips, previous=None, *, kept_pts=None):
    previous = previous or {}
    snap = {"task_id": task["id"], "track_id": task["active_track"],
            "restore_kf": kept_pts is not None,
            "edl": clips, "kf": (task.get("kept_pts") or []) if kept_pts is None else kept_pts,
            "sel": _selection(previous) if previous else -1, "selSet": previous.get("selSet") or []}
    return json.dumps({"nonce": ui.time.time_ns(), "snap": snap}, ensure_ascii=False)


def _range_clip(start, end, previous=None):
    return Clip(start=start, end=end, title=(previous or {}).get('title') or '图钉切片',
                description=_user_note(previous) if previous else '',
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
    if 'input_path' in task and orig != task['input_path']:
        return None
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
    """是否能沿用本轨的图钉和关键帧，不控制其他轨或阻止合法重切。"""
    if task['duration'] != media['duration'] or task['fps'] != media['fps']:
        return False
    prior = task.get('_scene_timing')
    if prior:
        return prior == timing
    return (timing['orig_duration'] == timing['clean_duration'] == timing['end'] == task['duration']
            and timing['good_intervals'] == [[0, task['duration']]] and not timing['seams'])


# 非活动轨的媒体只停放在服务端，不进入浏览器的轨道增删历史。
_TRACK_MEDIA = ('video_path', 'duration', 'fps', 'kept_pts', 'thumbs', 'compilation', 'clips',
                'run_dir', '_scene_input', '_scene_timing', '_scene_prep', '_preview_original',
                '_preview_cache', 'global_description')


def _recut_entry(task, token):
    # 剪点与媒体成对保存；不把整个项目、其他轨或历史本身递归放进快照。
    media = {k: task[k] for k in _TRACK_MEDIA if k in task}
    track = {k: v for k, v in _active(task).items() if k != 'undo_stack'}
    return dict(token=token, track=copy.deepcopy(track), media=media, basis=_scene_basis(task))


def _recut_undo_msg(ui, before, after):
    from ..agent.project_state import _MAX_STACK
    owner = before['active_track']
    token = uuid.uuid4().hex
    bank = dict(before.get('_recuts', {}))
    undo = bank.get(owner, {}).get('undo', []) + [_recut_entry(before, token)]
    # 浏览器按用户上限裁剪所有操作；服务端只缓存有限的媒体边界，保存时只收仍在栈中的项。
    bank[owner] = dict(undo=undo[-_MAX_STACK:], redo=[])
    after['_recuts'] = bank
    snap = dict(kind='recut', task_id=before['id'], track_id=owner, token=token)
    return json.dumps(dict(nonce=ui.time.time_ns(), snap=snap))


def _replay_recut(task, payload):
    owner = task['active_track']
    if (set(payload) != {'task_id', 'track_id', 'n', 'kind', 'token', 'undo', 'base'}
            or type(payload['undo']) is not bool or _active(task)['kind'] != 'edit'):
        raise ValueError('重切历史无效')
    src, dst = ('undo', 'redo') if payload['undo'] else ('redo', 'undo')
    stacks = task['_recuts'][owner]
    if not stacks[src] or stacks[src][-1]['token'] != payload['token']:
        raise ValueError('重切历史已过期')
    entry = stacks[src][-1]
    track = dict(entry['track'], name=_active(task)['name'], undo_stack=[])
    updated = {k: v for k, v in task.items() if k not in _TRACK_MEDIA}
    updated.update(entry['media'])
    updated['tracks'] = [track if row['id'] == owner else row for row in task['tracks']]
    reverse = _recut_entry(task, entry['token'])
    basis = _scene_basis(updated)
    if (not basis or not basis[1] or basis != entry.get('basis', basis)
            or not reverse['basis'] or reverse['basis'][:2] != basis[:2]):
        raise ValueError('媒体已变化')
    updated['_recuts'] = {**task['_recuts'], owner: {
        src: stacks[src][:-1], dst: stacks[dst] + [reverse]}}
    return updated


def _park_media(before, after):
    if '_track_media' not in before and '_scene_timing' not in before and '_scene_timing' not in after:
        # 不能把缺少原片绑定的旧工程升级为已验证的多轨时间基。
        if '_scene_input' in before or _input_path(before) != before.get('video_path'):
            return
        if all(before.get(k) == after.get(k) for k in ('video_path', 'kept_pts', 'global_description')):
            return
    bank = dict(before.get('_track_media', {}))
    current = {k:before[k] for k in _TRACK_MEDIA if k in before}
    for track in before['tracks']:
        bank.setdefault(track['id'], current)
    bank[before['active_track']] = current
    bank.pop(after['active_track'], None)
    if bank:
        after['_track_media'] = bank
    else:
        after.pop('_track_media', None)


def _switch_media(before, after, *, copy_from=None):
    if before['active_track'] == after['active_track']:
        return after
    target = copy_from or after['active_track']
    saved = before.get('_track_media', {}).get(target)
    _park_media(before, after)
    if saved is not None:
        for key in _TRACK_MEDIA:
            after.pop(key, None)
        after.update(saved)
    if copy_from:
        after['compilation'] = None
    return after