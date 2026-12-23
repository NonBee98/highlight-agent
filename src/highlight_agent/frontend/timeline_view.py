from hashlib import sha256
import json
import os
import re
import time
import gradio as gr
from . import frame_tools
from ..agent import tools as T
from .timeline_state import _active, _cur_task, _local_stamp, _scene_basis, _selection


_TL_COLORS = ["#f5a623", "#f7784f", "#4fc98e", "#c96ef2",
              "#f2c94c", "#5fd4d4", "#ef6a9e", "#9b8cf2"]
_EMPTY_CLIP_INFO = ("<div class='ci-title'>片段信息</div>"
                    "<div style='color:#666;font-size:12px'>未选中切片</div>")


def _tl_toolbar(ui):
    return ("<div class='tl-toolbar'>"
            "<button class='tl-btn' data-act='undo' title='撤销' aria-label='撤销'>"
            + ui._svg("undo") + "</button>"
            "<button class='tl-btn' data-act='redo' title='重做' aria-label='重做'>"
            + ui._svg("redo") + "</button>" + frame_tools.buttons()
            + "<button class='tl-btn' data-act='add' title='在播放头添加切片' aria-label='添加切片'>"
            + ui._svg("square-plus") + "</button>"
            "<button class='tl-btn' type='button' data-act='select-all' title='全选切片' "
            "aria-label='全选切片' disabled>"
            "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
            "stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
            "<rect x='3' y='3' width='18' height='18' rx='2' stroke-dasharray='3 3'/>"
            "<path d='M7 12l3.5 3.5L17 9'/></svg></button>"
            "<button class='tl-btn' data-act='del' title='删除所选切片' aria-label='删除切片'>"
            + ui._svg("trash") + "</button>"
            "<button class='tl-btn tl-speed' data-act='speed' "
            "title='播放速度 1×' aria-label='播放速度 1×'>1×</button>"
            "<button class='tl-btn' data-act='zoom-out' title='缩小时间轴' aria-label='缩小时间轴'>"
            + ui._svg("zoom-out") + "</button>"
            "<button class='tl-btn' data-act='zoom-in' title='放大时间轴' aria-label='放大时间轴'>"
            + ui._svg("zoom-in") + "</button>"
            "<button class='tl-btn' data-act='zoom-reset' title='恢复时间轴缩放' aria-label='恢复时间轴缩放'"
            " style='display:none'>"
            + ui._svg("reset") + "</button>"
            "</div>")


def _ensure_thumb_strip(src, run_dir, n=24):
    if not src or not run_dir:
        return []
    out_dir = os.path.join(run_dir, "thumbs")
    try:
        duration = T.probe_video(src)["duration"]
        if os.path.isdir(out_dir) and os.listdir(out_dir):
            files = sorted(f for f in os.listdir(out_dir) if f.endswith(".jpg"))
        else:
            os.makedirs(out_dir, exist_ok=True)
            r = T._run(["ffmpeg", "-y", "-i", src,
                        "-vf", f"fps={n / max(duration, 1)},scale=160:-1",
                        "-q:v", "5", os.path.join(out_dir, "t_%03d.jpg")])
            files = sorted(f for f in os.listdir(out_dir) if f.endswith(".jpg")) \
                if r.returncode == 0 else []
        step = duration / max(len(files), 1)
        return [(round((i + 0.5) * step, 3), os.path.join(out_dir, f))
                for i, f in enumerate(files)]
    except Exception:
        return []


def _frame_hint(c, pair):
    start, end = c['start'], c['end']
    frames = f"首帧 {pair[0]:.6f}s · 尾帧 {pair[1]:.6f}s" if pair else "片内无帧"
    return f"{frames} · [{start}, {end}) 秒 · {end - start:.3f} 秒"


def _timeline_html(edl, duration, fps=25.0, preview=True, kept_pts=None,
                   track="edit", thumbs=None, reset_undo=False,
                   task_id="", track_id="", sel=-1, sel_set=(), pins=(), track_ids=None, task=None,
                   sync_input=False):
    import html as _html
    kept_pts = kept_pts or []
    thumbs = thumbs or []
    data = _html.escape(json.dumps(edl or [], ensure_ascii=False), quote=False)
    kfdata = _html.escape(json.dumps([float(p) for p in kept_pts]),
                          quote=False)
    tdata = _html.escape(json.dumps(thumbs), quote=True)
    summary = (task or {}).get('global_description') or ''
    summary_key = sha256(summary.encode()).hexdigest() if summary else ''
    head = (f"<div class='tl-wrap' data-render='{time.monotonic_ns()}' data-duration='{duration}' data-fps='{fps}'"
            f" data-preview='{1 if preview else 0}' data-track='{track}'"
            f" data-task-id='{_html.escape(task_id)}' data-track-id='{_html.escape(track_id)}'"
            f" data-sel='{sel}' data-sel-set='{json.dumps(sel_set)}'"
            f" data-track-ids='{_html.escape(json.dumps(track_ids or {}), quote=True)}'"
            f" data-reset-undo='{1 if reset_undo else 0}' data-sync-input='{int(sync_input)}'"
            f" data-summary-key='{summary_key}' data-media-key='{_media_key(task)}' data-thumbs='{tdata}'>"
            f"<div class='tl-data' style='display:none'>{data}</div>"
            f"<div class='tl-kfdata' style='display:none'>{kfdata}</div>")
    ticks = "<div class='tl-tick' style='left:0%'><span>0s</span></div>"
    if track == "src":
        body = (f"<div class='tl-ruler'>{ticks}</div>"
                f"<div class='tl-track tl-src'>"
                # 整条源视频条（只读，不可修剪/删除/加点）
                f"<div class='tl-srcbar'></div>"
                f"<div class='tl-playhead'></div></div>")
    else:
        if not edl or duration <= 0:
            body = (f"<div class='tl-ruler'>{ticks}</div>"
                    "<div class='tl-track tl-edit'><div class='tl-empty'>"
                    "时间轴为空</div><div class='tl-playhead'></div></div>")
        else:
            bounds = frame_tools.clip_bounds(task, edl)
            blocks = []
            for i, c in enumerate(edl):
                attrs = ""
                label = f"{c['start']}s - {c['end']}s"
                if bounds is not None:
                    pair = bounds[i]
                    attrs = (f"data-first-pts='{pair[0]}' data-last-pts='{pair[1]}' "
                             if pair else "data-no-frame='1' ")
                    label = _frame_hint(c, pair)
                blocks.append(
                    f"<div class='tl-clip' data-idx='{i}' data-start='{c['start']}' "
                    f"data-end='{c['end']}' {attrs}"
                    f"style='left:{c['start'] / duration * 100:.3f}%;"
                    f"width:{max((c['end'] - c['start']) / duration * 100, 0.8):.3f}%;"
                    f"background:{_TL_COLORS[i % len(_TL_COLORS)]}' "
                    f"title=\"{_html.escape(str(c.get('title', '')))} {label}\">"
                    f"<div class='tl-handle tl-l'></div>"
                    f"<span class='tl-label'>#{i + 1}</span>"
                    f"<button type='button' class='tl-clip-remove' title='删除此切片' "
                    f"aria-label='删除此切片'></button>"
                    f"<div class='tl-handle tl-r'></div></div>")
            body = (f"<div class='tl-ruler'>{ticks}</div>"
                    f"<div class='tl-track tl-edit'>{''.join(blocks)}"
                    f"<div class='tl-playhead'></div></div>")
    if pins and duration > 0:
        body = body.replace("<div class='tl-playhead'>", frame_tools.markers(pins, duration)
                            + "<div class='tl-playhead'>", 1)
    return (head + f"<div class='tl-vp'>{body}</div>"
            f"<div class='tl-status'><span class='nle-tc2'>00:00:00:00</span>"
            f"<span class='tl-progress-text' role='status' aria-live='polite'></span></div></div>")


def _task_tabs_html(ui, state):
    import html as _h
    import time as _time
    nonce = int(_time.time() * 1000)
    parts = []
    for t in (state or {}).get("tasks", []):
        on = " on" if t["id"] == state.get("active_task") else ""
        nm = _h.escape(str(t['name']))
        parts.append(
            f"<span class='task-tab{on}' data-task='{t['id']}'>"
            f"{nm}<span class='task-x' data-x='{t['id']}' "
            f"data-name='{nm}' title='删除项目' aria-label='删除项目 {nm}'>{ui._svg('x')}</span></span>")
    parts.append("<span class='task-add' data-act='new-project'"
                 f" title='新建项目' aria-label='新建项目'>{ui._svg('plus')}</span>")
    return (f"<div class='task-tabs' data-nonce='{nonce}'>"
            + "".join(parts) + "</div>")


def _tracksel_upd(task):
    return gr.update(choices=[t["name"] for t in task["tracks"]],
                     value=_active(task)["name"])


def _clip_info_reset():
    """clip_info 常驻：无选中时回占位文案（不再 visible=False 隐藏）。"""
    return gr.update(value=_EMPTY_CLIP_INFO, visible=True)


def _selected_info(ui, task):
    track = _active(task)
    sel = _selection(track)
    if sel < 0:
        from html import escape
        chosen = [i for i in track.get('selSet', []) if type(i) is int and 0 <= i < len(track['clips'])]
        if len(chosen) == 1:
            sel = chosen[0]
        elif chosen:
            return gr.update(value=f"<div class='ci-title'>已选 {len(chosen)} 个切片</div>", visible=True)
        else:
            summary = task.get('global_description')
            if not summary:
                return _clip_info_reset()
            card = ("<section class='ci-global' aria-label='全局描述'><div class='ci-title'>全局描述</div>"
                    "<div class='ci-body'>" + escape(summary) + "</div></section>")
            return gr.update(value=card, visible=True)
    return gr.update(value=ui._clip_info_html(track["clips"][sel], sel,
                                          task["id"], track["id"], task=task), visible=True)


def _render_btn_upd(ui, state):
    if any(getattr(job, "rendering", False) for job in tuple(ui._TASK_JOBS.values())):
        return gr.update(value="⏳ 正在生成…", interactive=False)
    task = _cur_task(state)
    act = _active(task) if task else None
    ok = bool(act and act["kind"] == "edit" and act["clips"])
    return gr.update(value=ui._RENDER_LABEL, interactive=ok)


def _export_btn_upd(ui, state):
    task = _cur_task(state)
    act = _active(task) if task else None
    ok = bool(act and act["kind"] == "edit" and act["clips"])
    return gr.update(value=ui._EXPORT_LABEL, interactive=ok)


def _btns_upd(ui, state):
    """渲染 + 导出 EDL 按钮可用态联动更新（状态同步点共用）。"""
    u = ui._render_btn_upd(state)
    return {"render_btn": u, "export_btn": ui._export_btn_upd(state)}


def _monitor_path(task):
    """没有删帧时沿用首次预览的原片。分析、导出和工程仍使用净片。"""
    if task.get('_preview_original') and task.get('_scene_prep'):
        basis = _scene_basis(task)
        if basis and basis[1] is not None:
            return basis[0]
    return task.get('video_path') or None


def _presentation(task):
    path = _monitor_path(task)
    if not path or _local_stamp(path) is None:
        return None
    preview = task.get('_preview_cache')
    if preview and path == preview[0] and _local_stamp(preview[1]):
        return preview[1]
    return path


def _media_key(task):
    # 只回传 Gradio 的内容桶标识，不回传本机原片路径。
    path = _presentation(task) if task else None
    bucket = os.path.basename(os.path.dirname(path or ''))
    return bucket if re.fullmatch('[a-f0-9]{64}', bucket) else ''


def _render_task(task, state=None, reset_undo=False, *, sync_input=False):
    t = _active(task)
    d, f = task.get("duration", 0), task.get("fps", 25)
    kp, th = task.get("kept_pts"), task.get("thumbs")
    edit = t["kind"] == "edit"
    return (_timeline_html(t["clips"] if edit else [], d, f, preview=edit,
                           kept_pts=kp, track="edit" if edit else "src", thumbs=th,
                           reset_undo=reset_undo, task_id=task["id"], track_id=t["id"], sync_input=sync_input,
                           sel=_selection(t), sel_set=t.get("selSet") or [], pins=t.get('frame_pins', ()),
                           track_ids={row['name']: row['id'] for row in task['tracks']}, task=task),
            _presentation(task))