import json
import math
import re
import uuid
import gradio as gr
from . import frame_tools
from ..advanced import scene_ui
from ..advanced import shot_tags as ST
from ..agent.tools import DIMENSIONS
from ..clip_notes import _merged_desc, _replace_description, _with_physical
from .timeline_state import (
    _active,
    _cur_task,
    _mark_track_write,
    _matches_track,
    _replace_task,
    _selection,
    _set_selection,
)
from .timeline_view import _frame_hint


_CARD_FIELDS = {"task_id", "track_id", "idx", "start", "end", "n", "tags", "scores", "desc"}
_SCENE_FIELDS = (_CARD_FIELDS - {"scores"}) | {"grades"}
_SRC_LABEL = {"preprocess": "预切片", "ai": "AI", "manual": "手动", "scene": "场景高光"}
_DIM_LABELS = {"event": "事件", "emotion": "情绪", "visual": "画面", "completeness": "完整性"}


def _tag_choices(scene):
    # ST.visible_fields 无场景时默认展开通用分支；信息卡必须等用户明确选择。
    fields = (ST.SCENE_TYPE, *ST.COMMON_FIELDS, *ST.SCENE_FIELDS.get(scene, ()))
    return {key: options.split() for key, _, options in fields}


def _clip_tags(clip):
    tags, _ = ST.clean_tags(clip.get("tags"))
    return {k: tags[k] for k in _tag_choices(tags.get("scene_type")) if k in tags}


def _with_custom_tags(clip, tags):
    return {**{k: v for k, v in (clip.get("tags") or {}).items() if k not in ST.LABELS}, **tags}


def _score_values(clip):
    raw = clip.get("scores")
    values = dict.fromkeys(DIMENSIONS, 0)
    if isinstance(raw, dict):
        for key in DIMENSIONS:
            value = raw.get(key)
            if type(value) in (int, float) and value in range(1, 11):
                values[key] = int(value)
    return values


def _score_total(scores):
    return round(sum(scores.values()) / 4, 1) if all(scores.values()) else None


def _scene_card(ui, clip):
    return (scene_ui.annotated(clip) or (ui.SCENE_LAB and not clip.get("seg_ids")
                                        and not any(_score_values(clip).values())))


def _probe_manual(ui, text, state):
    """独立读任务：不占时间轴写队列，不从页面接收文件、标签或实际剪点。"""
    skip = (gr.skip(), gr.skip())
    if not ui.SCENE_LAB or not state or not text:
        return skip
    task = _cur_task(state)
    source = state.get('_source') or {}
    if not task or source.get('expired') or state.get('active_task') != task['id']:
        return skip
    try:
        request = json.loads(text)
        if (not isinstance(request, dict) or request.keys() != {'task_id', 'track_id', 'bounds', 'n'}
                or not _matches_track(task, request) or type(request['n']) is not int):
            return skip
        # 先按真实轨道核对身份与精确剪点。媒体或时间映射失效时快照可能无法生成。
        track = _active(task)
        if (track['kind'] != 'edit' or track['id'] != task.get('active_track')
                or not isinstance(track['clips'], list) or not track['clips']
                or request['bounds'] != [[c['start'], c['end']] for c in track['clips']]
                or any(type(t) not in (int, float) for pair in request['bounds'] for t in pair)):
            return skip
    except Exception:
        return skip

    class Retired:
        def is_set(self):
            return bool(source.get('expired'))

    try:
        snapshot = scene_ui.selected_snapshot(task, track)
        if snapshot and request['bounds'] != [[c['start'], c['end']] for c in snapshot['clips']]:
            return skip
        result = scene_ui.measure_manual(snapshot, cancel_event=Retired()) if snapshot else None
    except Exception:
        # 换源、文件失效或无帧时不写假标签；主动运行会重试并显示失败原因。
        result = None
    if source.get('expired'):
        return skip
    if not result:
        # 仅向已核对的请求回执。失败不替换暂存结果，也不能用回执匹配成功的 UUID。
        return gr.skip(), json.dumps(dict(task_id=task['id'], track_id=request['track_id'],
                                          n=request['n'], failed=True))
    token = uuid.uuid4().hex
    return (token, result), token


def _commit_manual(ui, token, staged, state):
    """只在短写队列中按最新状态合入标签，不动输入中的表单、选区、监视器或撤销栈。"""
    skip = (gr.skip(), gr.skip())
    if (not ui.SCENE_LAB or not token or not isinstance(staged, (tuple, list))
            or len(staged) != 2 or staged[0] != token):
        return skip
    prepared = staged[1]
    with ui._job_lock:
        task = _cur_task(state)
        if (not task or state.get('active_task') != task['id'] or ui._busy(task)
                or state.get('_source', {}).get('expired')):
            return skip
        track = _active(task)
        if not scene_ui.matches(task, track, prepared):
            return skip
        tagged = [_with_physical(clip, row['physical'])
                  for clip, row in zip(track['clips'], prepared['clips'], strict=True)]
        if tagged == track['clips']:
            return skip
        after = dict(task, tracks=[dict(t, clips=tagged) if t is track else t for t in task['tracks']])
        rendered = ui._render_task(after, state)[0]
        return _replace_task(ui._edit_state(state), after), rendered


def _manual_clip(ui, clip, data):
    """整张卡先校验后提交。旧桥只发标签/描述或单项评分，不带剪点。"""
    full = "start" in data or "end" in data or {"scores", "tags"} <= data.keys()
    if ui._scene_card(clip):
        if (data.keys() != _SCENE_FIELDS or not isinstance(data["grades"], dict)
                or data["grades"].keys() != set(scene_ui.GRADES) or not isinstance(data["tags"], dict)
                or data["tags"].keys() != {"scene_type"} or not isinstance(data["desc"], str)
                or any(type(data[k]) not in (float, int) or data[k] != clip[k] for k in ("start", "end"))):
            raise ValueError
        selected = scene_ui.check_grades(data["grades"])
        grades = dict(clip.get("grades") or {})
        for key in scene_ui.GRADES:
            if key in selected:
                grades[key] = selected[key]
            elif grades.get(key):
                del grades[key]
        scene = data["tags"]["scene_type"]
        if scene not in ("", *scene_ui.SCENES):
            raise ValueError
        out = dict(clip)
        previous = _clip_tags(clip)
        if scene != previous.get("scene_type", ""):
            allowed = _tag_choices(scene)
            kept = {k: v for k, v in previous.items() if k != "scene_type" and v in allowed.get(k, ())}
            if scene:
                kept["scene_type"] = scene
            out["tags"] = _with_custom_tags(clip, kept)
        if grades != (clip.get("grades") or {}):
            out["grades"] = grades
        if data["desc"] != _merged_desc(clip):
            out = _replace_description(out, data["desc"])
            if out.get('physical') and (out.get('source') == 'manual' or '【固定属性】' in _merged_desc(clip)):
                out = _with_physical(out, out['physical'])
        return out, False
    if "grades" in data or (full and (data.keys() != _CARD_FIELDS or any(
            type(data[k]) not in (int, float) or not math.isfinite(data[k]) or data[k] != clip[k]
            for k in ("start", "end")))):
        raise ValueError
    out = dict(clip)
    changed_scene = False
    if "tags" in data:
        tags = data["tags"]
        previous = _clip_tags(clip)
        scene = previous.get("scene_type")
        options = _tag_choices(scene)
        if not isinstance(tags, dict) or (full and tags.keys() != options.keys()):
            raise ValueError
        edited = dict(previous)
        for key, value in tags.items():
            if not full and not scene and value == "" and key in ST.visible_fields({})[4:]:
                continue
            if not isinstance(value, str) or key not in options:
                raise ValueError
            if not value:
                edited.pop(key, None)
            elif value in options[key]:
                edited[key] = value
            elif not full:
                edited[key] = ST.canonical_tag(key, value, " ".join(options[key]))
            else:
                raise ValueError
        changed_scene = edited.get("scene_type") != scene
        if changed_scene:
            allowed = _tag_choices(edited.get("scene_type"))
            edited = {k: v for k, v in edited.items() if v in allowed.get(k, ())}
        if edited != previous:
            out["tags"] = _with_custom_tags(clip, edited)
    if "scores" in data:
        scores = data["scores"]
        if (not isinstance(scores, dict) or not scores.keys() <= set(DIMENSIONS)
                or (full and set(scores) != set(DIMENSIONS))
                or any(type(v) is not int or not 0 <= v <= 10 for v in scores.values())):
            raise ValueError
        current = _score_values(clip)
        updated = {**current, **scores}
        if updated != current:
            out["scores"] = {**(clip.get("scores") or {}), **updated}
            out["scores"].pop("total", None)
            out["score"] = _score_total(updated)
    if "desc" in data:
        if not isinstance(data["desc"], str):
            raise ValueError
        if data["desc"] != _merged_desc(clip):
            out = _replace_description(out, data["desc"])
    return out, changed_scene


def _clip_update(ui, task, track, idx, replacement):
    """手编和 AI 共用整片替换及历史快照；不动剪点、素材、选区和既有成片。"""
    clips = track["clips"]
    updated = dict(track, clips=clips[:idx] + [replacement] + clips[idx + 1:])
    if len(clips) > max(500, track.get("history_limit", 0)):
        updated["history_limit"] = len(clips)
    after = dict(task, tracks=[updated if t is track else t for t in task["tracks"]])
    return after, {"undo_push": ui._edl_undo_msg(task, clips, track)}


def on_clip_edit(ui, text, state, assess_cursor=None):
    """只更新命中的切片，每次实际修改一次历史；普通编辑不替换焦点所在的卡片。"""
    noop = {"tl_state": gr.skip(), "clip_info": gr.skip()}
    task = _cur_task(state)
    if not task or ui._busy(task) or state.get("_source", {}).get("expired"):
        return noop
    track = _active(task)
    try:
        data = json.loads(text)
        idx = data["idx"]
        if (not data.keys() <= (_CARD_FIELDS | _SCENE_FIELDS) or type(idx) is not int or track["kind"] != "edit"
                or not 0 <= idx < len(track["clips"]) or task.get("active_track") != track["id"]
                or state.get("active_task") != task["id"] or not _matches_track(task, data, assess_cursor)
                or ("n" in data and (type(data["n"]) is not int or not 0 < data["n"] < 2**53))
                or ("track_id" in data and idx != _selection(track))):
            return noop
        clip = track["clips"][idx]
        replacement, refresh = ui._manual_clip(clip, data)
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
        return noop
    if replacement != clip:
        after, out = ui._clip_update(task, track, idx, replacement)
        if refresh and "track_id" not in data:
            _set_selection(_active(after), {"sel": idx})
        out["tl_html"] = ui._render_task(after, state)[0]
        out["clip_info"] = ui._selected_info(after) if refresh else gr.skip()
    with ui._job_lock:
        if (_cur_task(state) is not task or ui._busy(task) or state.get("_source", {}).get("expired")
                or _active(task) is not track or not _matches_track(task, data, assess_cursor)):
            return noop
        _mark_track_write(data, assess_cursor)
        if replacement == clip:
            return noop
        out["tl_state"] = _replace_task(ui._edit_state(state), after)
        return out


def _select_rows(fields, values, *, score=False):
    kind, attr, labels = ("dim", "dim", _DIM_LABELS) if score else ("tag", "field", ST.LABELS)
    cell_class = "ci-v" if score else "ci-v ci-tagrow"
    cells = []
    for key, choices in fields.items():
        value = values.get(key) or ""
        options = "".join(
            f"<option value='{v}'" + (" selected='selected'" if v == value else "") + f">{v or '—'}</option>"
            for v in ("", *choices))
        span = " colspan='3'" if len(fields) % 2 and len(cells) + 1 == len(fields) else ""
        cells.append(
            f"<th class='ci-k'>{labels[key]}</th><td class='{cell_class}'{span}>"
            f"<select class='ci-in ci-{kind}' data-{attr}='{key}' aria-label='{labels[key]}'>"
            f"{options}</select></td>")
    return "".join("<tr>" + "".join(cells[i:i + 2]) + "</tr>" for i in range(0, len(cells), 2))


def _clip_info_html(ui, c, sel=-1, task_id="", track_id="", task=None):
    """按片段元数据选用场景五档或旧四维表；只舍入显示时间，不改原始剪点。"""
    from html import escape
    src = _SRC_LABEL.get(c.get("source"), c.get("source") or "—")
    head = f"#{sel + 1}" if sel >= 0 else str(c.get("title", "片段"))
    start, end = c["start"], c["end"]
    tags = _clip_tags(c)
    clock = ui._scene_card(c)
    header = scene_ui.header(c, head, str(src), clock=clock)
    bounds = frame_tools.clip_bounds(task, [c])
    if bounds is not None:
        pair = bounds[0]
        fmt = scene_ui._time if clock else lambda t: f"{round(t, 3)}s"
        text = f"{fmt(pair[0])} – {fmt(pair[1])}" if pair else "片内无帧"
        header = re.sub(r"<span class='ci-v'>[^<]*</span>",
                        f"<span class='ci-v' title='{escape(_frame_hint(c, pair))}'>{text}</span>",
                        header, count=1)
    identity = (f"data-task-id='{escape(task_id)}' data-track-id='{escape(track_id)}' "
                f"data-idx='{sel}' data-start='{start}' data-end='{end}'")
    description = ("<div class='ci-desc'><label class='ci-desc-label' for='ci_desc'>描述</label>"
                   f"<textarea class='ci-in' id='ci_desc' rows='2'>{escape(_merged_desc(c))}"
                   "</textarea></div>")
    if clock:
        return (header + f"<table class='ci-tbl' data-ratings='grades' {identity}>"
                + scene_ui.card_rows(c, tags.get("scene_type")) + "</table>" + description)
    tag_rows = _select_rows(_tag_choices(tags.get("scene_type")), tags)
    scores = _score_values(c)
    score_rows = _select_rows(dict.fromkeys(DIMENSIONS, range(1, 11)), scores, score=True)
    total = _score_total(scores)
    total_text = "—" if total is None else f"{total:.1f}"
    return (header + f"<table class='ci-tbl' {identity}>"
            f"<tbody>{tag_rows}<tr class='ci-group'><th colspan='4'>四维评分"
            f"<span class='ci-assess-total'>总分 {total_text}</span></th></tr></tbody>"
            f"<tbody class='ci-assess-scores'>{score_rows}</tbody></table>" + description)
