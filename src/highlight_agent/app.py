"""AI剪辑Demo Gradio UI（build39）：单页面剪辑工作台，预处理并入左栏。
左栏：视频源（文件名式）/ 预处理模块（方法+⚙参数 modal）/ 高级处理 B/C/D/E/F（下拉+⚙参数 modal）
中栏：任务标签页 + 监视器&时间轴 box + EDL；右栏：开始运行 / 确认渲染 / 思考与日志 / 预处理日志
有预处理结果时：分析（抽帧/VLM 打分）跑代理视频省 token，
EDL 经映射表换算回原始时间码后从原片渲染（保画质）。
用 generator 方式流式更新日志和 checklist。"""
import copy
import filecmp
import functools
import hashlib
import glob
import html
import ipaddress
import json
import math
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
import tomllib
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from importlib import metadata
from pathlib import Path
from urllib.parse import quote, urlsplit

import gradio as gr

from .agent import ROUTE_CLASSES, HighlightAgent
from .agent import acceleration as accel
from .agent import config, device_ui
from .agent import shot_tags as ST
from .agent import tools as T
from .agent.tools import DIMENSIONS
from .agent.config import RUNS_DIR
from .agent.local_models import LOCAL_MODELS, WEMM
from .agent.model_devices import native_ai_issue
from .agent.preprocess import DEFAULTS as PREP_DEFAULTS, ModelPreparationError, preprocess_video
from .nle_assets import NLE_JS, NLE_CSS
from .clip_gallery import GALLERY_HTML
from . import weight_ui
from . import scene_ui
from . import frame_tools
from .agent.routes import run_route_d

# Lucide 风格内联 SVG 图标库（assets/icons/）
_ICONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "assets", "icons")


def _icon(name):
    """gr.Button(icon=...) 用的图标文件路径。"""
    return os.path.join(_ICONS_DIR, f"{name}.svg")


def _svg(name):
    """HTML 工具栏用的内联 SVG 字符串（16px/stroke 1.5/currentColor）。"""
    with open(_icon(name), encoding="utf-8") as f:
        return f.read()


# 服务商下拉框：label ↔ provider key 映射
PROVIDER_LABELS = {k: v["label"] for k, v in config.PROVIDERS.items()}
PROVIDER_KEYS = {v: k for k, v in PROVIDER_LABELS.items()}

EDL_HEADERS = ["start", "end", "title", "reason", "event", "emotion",
               "visual", "completeness"]
TODO_ICON = {"pending": "⬜", "in_progress": "🔄", "done": "✅"}
_ROUTE_LABELS = {"b": "ASR 驱动", "c": "视觉打分", "d": "LLM Agent",
                 "e": "运动增强 Agent", "f": "本地小模型"}
# 只改下拉菜单的显示名，回调和已保存的设置仍使用原值。
_ROUTE_TITLES = {"b": "云端 · 按台词选片", "c": "云端 · 按画面评分",
                 "d": "云端 · 智能选片", "e": "云端 · 运动增强", "f": "本地小模型"}
_RENDER_LABEL = "生成成片"
_EXPORT_LABEL = "导出剪辑表"


def _scene_enabled(module_name):
    """直接运行默认使用场景高光；普通导入保留旧入口。显式的 0 / 1 对两者都有效。"""
    switch = os.environ.get("HIGHLIGHT_SCENE_LAB")
    return module_name == "__main__" if switch is None else switch == "1"


SCENE_LAB = _scene_enabled(__name__)
_NATIVE_DESKTOP = sys.platform in ("darwin", "win32")
_PORTABLE = config.PORTABLE or os.getenv("HIGHLIGHT_PORTABLE") == "1"
_WIN_WARM = sys.platform == "win32" and os.environ.get("HIGHLIGHT_WIN_WARM") == "1"
if _WIN_WARM:
    # 物理测量已在帧间并行。OpenCV 的线程数是进程设置，只在 UI 启动时配置。
    from .agent import motion
    motion.configure_ui_threads()

_LOCAL_CHOICES = (WEMM,) if SCENE_LAB or _NATIVE_DESKTOP else LOCAL_MODELS
# 场景 D/E 共用云端选片及切片运动测量。沿用 D 的表单值；非场景 E 仍走 MotionAgent。
_SCENE_CLOUD = "云端"
ROUTE_CHOICES = ([("本地小模型", _ROUTE_LABELS["f"]), (_SCENE_CLOUD, _ROUTE_LABELS["d"])]
                 if SCENE_LAB else [(_ROUTE_TITLES[key], label) for key, label in _ROUTE_LABELS.items()])
ROUTE_KEY = {alias: key for key, label in _ROUTE_LABELS.items()
             for alias in (label, _ROUTE_TITLES[key], key.upper(), key)}  # 兼容旧显示名/内部键
ROUTE_KEY.update({'云端 · ' + label: key for key, label in _ROUTE_LABELS.items() if key != 'f'})
ROUTE_KEY["本地小模型 WeMM 2B"] = "f"
if SCENE_LAB:
    ROUTE_KEY[_SCENE_CLOUD] = "d"
_INVALID_LOCAL_MODEL = "本地模型无效，请在高级处理设置中重新选择。"


# ---------------------------------------------------------------- NLE 前端（JS 经 launch(head=...) 持久注入）

# NLE_JS/NLE_CSS 已抽离到 nle_assets.py（build70 重构，纯字符串搬家）

# 注入用走带按钮内容（不含外层 .nle-tc-bar 容器：容器由 injectTc 创建，
# 若再带一层会嵌套成双条）。
# build51 精简：只剩 [上一帧][下一帧]——播放/时间栏用 gradio 原生控制条的，
# loop 按钮删除（NLE.loop 状态与 data-act='loop' 分支保留，不影响逻辑）
TRANSPORT_HTML = (
    "<button class='tl-btn' data-act='prev' title='上一秒' aria-label='上一秒'>"
    + _svg("skip-back") + "</button>"
    "<button class='tl-btn' data-act='next' title='下一秒' aria-label='下一秒'>"
    + _svg("skip-forward") + "</button>"
    # build76：可编辑播放时间（原生 .time 只读且被 gradio 每帧覆写，
    # 换成自己的 input；输入秒数/mm:ss/hh:mm:ss/hh:mm:ss:ff，回车或
    # 失焦跳转，超出范围自动钳制到 [0, 总时长]）
    "<span class='nle-tc'><input class='nle-tc-in' type='text'"
    " value='00:00:00:00' title='秒数或时间码，回车跳转' aria-label='播放位置'"
    " spellcheck='false'><span class='nle-tc-sep'> / </span>"
    "<span class='nle-tc-dur'>00:00:00:00</span></span>")

_TL_COLORS = ["#f5a623", "#f7784f", "#4fc98e", "#c96ef2",
              "#f2c94c", "#5fd4d4", "#ef6a9e", "#9b8cf2"]


def _tl_toolbar():
    """工具栏纯图标按钮：↩↪ ✂ 🗑 🔍−🔍＋ 均布（build63 起不分组、
    无 .tl-sep 竖条，统一 6px 间隙——用户要求）。"""
    return ("<div class='tl-toolbar'>"
            "<button class='tl-btn' data-act='undo' title='撤销' aria-label='撤销'>"
            + _svg("undo") + "</button>"
            "<button class='tl-btn' data-act='redo' title='重做' aria-label='重做'>"
            + _svg("redo") + "</button>" + frame_tools.buttons()
            + "<button class='tl-btn' data-act='add' title='在播放头添加切片' aria-label='添加切片'>"
            + _svg("square-plus") + "</button>"
            "<button class='tl-btn' type='button' data-act='select-all' title='全选切片（Ctrl+A）' "
            "aria-label='全选切片' disabled>"
            "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
            "stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
            "<rect x='3' y='3' width='18' height='18' rx='2' stroke-dasharray='3 3'/>"
            "<path d='M7 12l3.5 3.5L17 9'/></svg></button>"
            "<button class='tl-btn' data-act='del' title='删除所选切片' aria-label='删除切片'>"
            + _svg("trash") + "</button>"
            # build83：1×/2×/3× 循环，初始倍率与按钮文案一致
            "<button class='tl-btn tl-speed' data-act='speed' "
            "title='播放速度 1×' aria-label='播放速度 1×'>1×</button>"
            "<button class='tl-btn' data-act='zoom-out' title='缩小时间轴' aria-label='缩小时间轴'>"
            + _svg("zoom-out") + "</button>"
            "<button class='tl-btn' data-act='zoom-in' title='放大时间轴' aria-label='放大时间轴'>"
            + _svg("zoom-in") + "</button>"
            # 重置时间轴：zoom≠1 时出现（JS 轮询控制显隐），点击恢复 1
            "<button class='tl-btn' data-act='zoom-reset' title='恢复时间轴缩放' aria-label='恢复时间轴缩放'"
            " style='display:none'>"
            + _svg("reset") + "</button>"
            "</div>")

# 走带条按钮 HTML 随 <head> 脚本下发，由前端注入 gradio 视频组件控制条
NLE_HEAD = (f"<script>window.NLE_TC_HTML={json.dumps(TRANSPORT_HTML)};"
            f"window.NLE_PLAY_SVG={json.dumps(_svg('play'))};"
            f"window.NLE_PAUSE_SVG={json.dumps(_svg('pause'))};"
            f"{NLE_JS}</script>")


def _ensure_thumb_strip(src, run_dir, n=24):
    """无预处理时的悬浮缩略图兜底：从源视频均匀抽 n 张低分辨率图，
    缓存到 run_dir/thumbs/（已存在则复用）。返回 [(t, path)]。"""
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
                   task_id="", track_id="", sel=-1, sel_set=(), pins=(), track_ids=None, task=None):
    """DaVinci 风格时间轴：按 track 渲染一条轨道——
    "src"=剪辑前（源视频条 + 关键帧高亮 tick，可点选/删除），
    "edit"=剪辑后（EDL 片段块，可拖/删/加）。工具栏纯图标按钮（↩↪ 撤销重做
    │ ✂🗑 切片编辑 │ 🔍 缩放）。
    EDL/关键帧 JSON 放隐藏 div（非 script，避免 gradio 的 script 警告），
    交互逻辑在 NLE_JS（launch head 注入）。
    preview=True 时前端启用「跳过被删区间」的剪辑实时预览逻辑。"""
    import html as _html
    kept_pts = kept_pts or []
    thumbs = thumbs or []
    data = _html.escape(json.dumps(edl or [], ensure_ascii=False), quote=False)
    kfdata = _html.escape(json.dumps([float(p) for p in kept_pts]),
                          quote=False)
    tdata = _html.escape(json.dumps(thumbs), quote=False)
    head = (f"<div class='tl-wrap' data-duration='{duration}' data-fps='{fps}'"
            f" data-preview='{1 if preview else 0}' data-track='{track}'"
            f" data-task-id='{_html.escape(task_id)}' data-track-id='{_html.escape(track_id)}'"
            f" data-sel='{sel}' data-sel-set='{json.dumps(sel_set)}'"
            f" data-track-ids='{_html.escape(json.dumps(track_ids or {}), quote=True)}'"
            f" data-reset-undo='{1 if reset_undo else 0}'"
            f" data-thumbs='{tdata}'>"
            f"<div class='tl-data' style='display:none'>{data}</div>"
            f"<div class='tl-kfdata' style='display:none'>{kfdata}</div>")
            # 工具栏已挪出 tl-wrap：独立 gr.HTML 横跨轨道列+时间轴全宽
            #（用户要求图标左对齐到轨道选项列，而不是时间轴左缘）
    # 可视宽度只能在浏览器确定。首帧保留原点，不在右边界外预排文字。
    ticks = "<div class='tl-tick' style='left:0%'><span>0s</span></div>"
    if track == "src":
        # 剪辑前轨道（只读参考）：整条源视频条（build52 起不再渲染红色
        # 关键帧 tick 竖线——进度线只有一根=播放头）
        body = (f"<div class='tl-ruler'>{ticks}</div>"
                f"<div class='tl-track tl-src'>"
                # 整条源视频条（只读，不可修剪/删除/加点）
                f"<div class='tl-srcbar'></div>"
                f"<div class='tl-playhead'></div></div>")
    else:
        # 剪辑后轨道：EDL 片段块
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
                    # 标注一律 #数字（按 EDL 顺序）：加点/修剪后 python 重渲染
                    # 与缩放后前端换标路径一致，长标题只在 tooltip 里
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


def _sanitize_user_edl(text, duration, prev=None):
    """时间轴桥接 JSON → 合法 EDL。非法输入返回 None（调用方忽略本次编辑）。
    手动片校验时间范围和长度；已有切片按精确边界保留。"""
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
        # 合并片段仍以显式 null 清空评分；新建或改变剪点后不沿用旧评估。
        scores = None if item.get("scores", {}) is None else {d: 0 for d in DIMENSIONS}
        if SCENE_LAB and prev:
            # 改边、拆分、合并只继承范围内的文字，不继承旧范围的测量。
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
            # 新片尾部舍入可能越过原剪点；只截新片，不移动原片。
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


# ---------------------------------------------------------------- 数据模型
# 工作流：(1) 预处理粗剪加切片 → (2) AI 合并相似片段并打分（无预处理则自动
# 分段）→ (3) 用户删/留/合并 → (4) 渲染（渲染 = 在成片上开新标签页任务）。
# tl_state = {"tasks": [Task.to_dict()...], "active_task": id}
@dataclass
class Clip:
    """一个保留切片。预切片的评分和描述可留空，物理标签独立保存；
    reason/scores 为兼容旧四维分字段（评分卡展示四维）。"""
    start: float
    end: float
    title: str = ""
    score: "float | None" = None
    description: "str | None" = None
    source: str = "manual"          # 'preprocess' | 'ai' | 'manual'
    reason: str = ""
    scores: dict = field(default_factory=dict)
    # 三层结构化镜头标签 + 来源分段编号，
    # 片段信息表/编辑桥读写；非运动管线为空 dict/list
    tags: dict = field(default_factory=dict)
    seg_ids: list = field(default_factory=list)
    physical: dict | None = None
    grades: dict | None = None
    views: int | None = None
    auto_lines: list | None = None  # 仅记录模型原文各行的指纹，重跑时保留用户改过的行

    def to_dict(self):
        data = asdict(self)
        for k in ("physical", "grades", "views", "auto_lines"):
            if data[k] is None:
                del data[k]  # 旧切片和历史不新增空字段
        return data

    @staticmethod
    def from_dict(d):
        d = dict(d or {})
        scores = d.get("scores") if isinstance(d.get("scores"), dict) else {}
        sc = d.get("score", scores.get("total") if scores else None)
        return Clip(start=float(d.get("start", 0)), end=float(d.get("end", 0)),
                    title=str(d.get("title", "")),
                    score=sc,
                    # 描述默认 ""；AI 产出切片 reason → description（算法
                    # 自动生成保留），用户可经信息卡 clip_edit 桥改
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
    kind: str                        # 'source' | 'edit'
    clips: list = field(default_factory=list)   # list[Clip]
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
    name: str                        # 标签页名
    video_path: str
    tracks: list = field(default_factory=list)  # list[Track]
    active_track: str = "source"
    track_seq: int = 0  # 历史最大编号，不随删除或撤销回退
    duration: float = 0.0
    fps: float = 25.0
    kept_pts: list = field(default_factory=list)
    thumbs: list = field(default_factory=list)
    compilation: "str | None" = None  # 最近成片路径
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


def _norm_clips(clips, default_source=None):
    """Clip 归一化：补齐 score/description/source；缺 source 时按调用方场景填
    （preprocess/ai/manual），已有 source 的保留。"""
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
    # 旧状态没有序号时从已有 ID 起步；删除/恢复前也要记下最大值。
    numbers = (int(m[1]) for row in rows
               if (m := re.fullmatch(prefix + r"(\d+)", str(row.get("id", "")))))
    return max(saved, max(numbers, default=0))


# job 注册表跨 Gradio 会话共享，新上传项目也不能复用别的会话的 task1。
_task_seq = 0
_task_seq_lock = threading.Lock()


def _new_task_id(state):
    global _task_seq
    with _task_seq_lock:
        previous = _high_water(state.get("tasks", []), "task", state.get("task_seq", 0))
        _task_seq = max(_task_seq, previous) + 1
        state["task_seq"] = _task_seq
        return f"task{_task_seq}"


def _new_edit_track(task, clips):
    tracks = task["tracks"]
    n = _high_water(tracks, "t", task.get("track_seq", 0)) + 1
    task["track_seq"] = n
    return Track(id=f"t{n}", name=_unique_track_name(tracks), kind="edit",
                 clips=clips).to_dict()


def _unique_track_name(tracks):
    """轨道名唯一（build76 用户要求不能同名）：取首个未被占用的
    「剪辑N」——删除中间轨道后新增不会再撞上既有名字。"""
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


def _edit_state(state):
    # 运行中的生成器持有原 gr.State；另一个项目若只替换顶层 dict，处理
    # 完成时就会用旧树抹掉期间的切换和编辑。共用外壳，仍然复制被编辑的轨道。
    if state.get("_source", {}).get("uploading") or any(_busy(t) for t in state.get("tasks", [])):
        return state
    return dict(state)


def _replace_task(state, task):
    state["tasks"] = [task if t["id"] == task["id"] else t
                      for t in state["tasks"]]
    return state


def _task_tabs_html(state):
    """项目标签栏：每个 Task 一个标签（激活高亮 + ✕ 关闭按钮，
    data-task/data-x 供 JS 桥接点击）。
    data-nonce：内容前后完全相同时 gradio 前端会跳过「无变化」更新，
    而运行期间组件被加载态清空过——nonce 强制重渲染（实测坑）。"""
    import html as _h
    import time as _time
    nonce = int(_time.time() * 1000)
    if not state or not state.get("tasks"):
        # 空态不渲染占位标签（bar 高度由 .task-tabs-bar min-height 36px 保留）
        return f"<div class='task-tabs' data-nonce='{nonce}'></div>"
    parts = []
    for t in state["tasks"]:
        on = " on" if t["id"] == state.get("active_task") else ""
        nm = _h.escape(str(t['name']))
        parts.append(
            f"<span class='task-tab{on}' data-task='{t['id']}'>"
            f"{nm}<span class='task-x' data-x='{t['id']}' "
            f"data-name='{nm}' title='删除项目' aria-label='删除项目 {nm}'>{_svg('x')}</span></span>")
    # 「+」新增项目按钮：与标签同行左对齐排最后
    parts.append("<span class='task-add' data-act='new-project'"
                 f" title='新建项目' aria-label='新建项目'>{_svg('plus')}</span>")
    return (f"<div class='task-tabs' data-nonce='{nonce}'>"
            + "".join(parts) + "</div>")


def _tracksel_upd(task):
    return gr.update(choices=[t["name"] for t in task["tracks"]],
                     value=_active(task)["name"])


_EMPTY_CLIP_INFO = ("<div class='ci-title'>片段信息</div>"
                    "<div style='color:#666;font-size:12px'>未选中切片</div>")


def _clip_info_reset():
    """clip_info 常驻：无选中时回占位文案（不再 visible=False 隐藏）。"""
    return gr.update(value=_EMPTY_CLIP_INFO, visible=True)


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


def _selected_info(task):
    track = _active(task)
    sel = _selection(track)
    if sel < 0:
        return _clip_info_reset()
    return gr.update(value=_clip_info_html(track["clips"][sel], sel,
                                          task["id"], track["id"], task=task), visible=True)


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


def _render_btn_upd(state):
    """渲染按钮可用态：仅当激活轨道是剪辑轨且有 ≥1 个切片时可点。
    value 每次都带上：带 icon 的 Button 被 partial update 打中时
    文字会被 gradio 前端吞掉（实测预处理后按钮只剩图标）。"""
    task = _cur_task(state)
    act = _active(task) if task else None
    ok = bool(act and act["kind"] == "edit" and act["clips"])
    return gr.update(value=_RENDER_LABEL, interactive=ok)


def _export_btn_upd(state):
    """导出 EDL 按钮可用态：同渲染按钮（选中非默认轨道且有切片时启用），
    但文案是自己的（partial update 吞字同理见 _render_btn_upd）。"""
    task = _cur_task(state)
    act = _active(task) if task else None
    ok = bool(act and act["kind"] == "edit" and act["clips"])
    return gr.update(value=_EXPORT_LABEL, interactive=ok)


def _btns_upd(state):
    """渲染 + 导出 EDL 按钮可用态联动更新（状态同步点共用）。"""
    u = _render_btn_upd(state)
    return {"render_btn": u, "export_btn": _export_btn_upd(state)}



def _monitor_path(task):
    """没有删帧时沿用首次预览的原片。分析、导出和工程仍使用净片。"""
    if task.get('_preview_original') and task.get('_scene_prep'):
        basis = _scene_basis(task)
        if basis and basis[1] is not None:
            return basis[0]
    return task.get('video_path')


def _render_task(task, state=None, reset_undo=False):
    """按 Task 激活轨道渲染 tl_html + 计算监视器源。
    （state 参数保留兼容；任务标签页是 .tl-panel 正上方的独立组件，
    不再随时间轴渲染。reset_undo=True 时 tl-wrap 带一次性撤销栈
    复位标记，JS 消费后删除。）
    源视频轨 → 自由播放源视频；剪辑轨 → 源视频 + 跳过被删区间预览。
    监视器只用该 Task 自己的预览源：渲染成片只出现在新开的
    「渲染」标签页，源标签的视频源渲染后绝不被换掉（用户硬性要求：
    一个标签对应一个视频源）。"""
    t = _active(task)
    d, f = task.get("duration", 0), task.get("fps", 25)
    kp, th = task.get("kept_pts"), task.get("thumbs")
    edit = t["kind"] == "edit"
    return (_timeline_html(t["clips"] if edit else [], d, f, preview=edit,
                           kept_pts=kp, track="edit" if edit else "src", thumbs=th,
                           reset_undo=reset_undo, task_id=task["id"], track_id=t["id"],
                           sel=_selection(t), sel_set=t.get("selSet") or [], pins=task.get('frame_pins', ()),
                           track_ids={row['name']: row['id'] for row in task['tracks']}, task=task),
            _monitor_path(task))


def _tl_update(edl, clips, src, run_dir=None, kept_pts=None,
               compilation=None, frames_dir=None, state=None,
               default_source="ai", target_task_id=None, target_track_id=None,
               strict_target=False, scene_prep=None, overwrite_track=False):
    """Task 模型一次性更新（探测源视频拿 fps/时长，失败回退）。
    - state=None（新视频进来）：新建 Task「项目1」（源视频轨）；edl 非空
      （算法/预处理产出）再自动新增剪辑轨装入并激活；edl 空 → 留在源视频轨
      （上传后不再自动切轨，黑屏根治点）。
    - 场景高光默认新增结果轨，只有显式勾选时才覆盖发起轨。
    - 旧版 AI 跑分写回：激活轨是剪辑轨 → 结果写回该轨（不新建）；
      激活轨是源视频轨 → 自动新增一条剪辑轨装入。
    default_source：切片缺 source 字段时的填充（'ai'/'preprocess'）。
    返回 {"tl_html", "tl_state", "track_sel", "task_tabs"} ⊆ outputs。"""
    thumbs = []
    if scene_prep is not None:
        # 净片从预处理至高级处理未改变，复用原时间基和缩略图，避免再次探测和取整。
        target = next(t for t in state["tasks"] if t["id"] == target_task_id)
        duration, fps = target["duration"], target["fps"]
        thumbs = target.get("thumbs") or []
        kept_pts = target.get("kept_pts")
    else:
        try:
            p = T.probe_video(src)
            duration, fps = p["duration"], p["fps"] or 25.0
        except Exception:
            duration = max([c["end"] for c in edl], default=0.0)
            fps = 25.0
    kept_pts = list(kept_pts or [])
    if kept_pts and frames_dir:
        thumbs = [(round(t, 3), os.path.join(frames_dir, f"f_{i + 1:05d}.jpg"))
                  for i, t in enumerate(kept_pts)
                  if os.path.exists(os.path.join(frames_dir,
                                                 f"f_{i + 1:05d}.jpg"))]
    if not thumbs and scene_prep is None:
        thumbs = _ensure_thumb_strip(src, run_dir)
    edl = _norm_clips(edl, default_source=default_source)
    history = {}
    if strict_target or (state and state.get("tasks")):
        state = dict(state or {})
        # target_task_id（异步落点锁）：结果写进指定标签，不改激活态，
        # tl_html/tracksel 仍按【当前激活标签】渲染（用户视图不动）
        task = None
        if target_task_id:
            task = next((t for t in state.get("tasks", [])
                         if t.get("id") == target_task_id), None)
        # 探测和缩略图都可能耗时。严格落点在最后一次耗时操作后检查，不回退到当前轨。
        if strict_target and (not task or not any(
                t["id"] == target_track_id for t in task["tracks"])):
            raise RuntimeError("原项目或轨道已失效，未写入处理结果")
        if scene_prep is not None and (not task or task["active_track"] != target_track_id
                                       or not scene_ui.matches(task, _active(task), scene_prep)):
            raise ValueError(scene_ui.PREP_REQUIRED)
        task = dict(task or _cur_task(state))
        tracks = [dict(t) for t in task["tracks"]]
        if target_track_id in [t.get("id") for t in tracks]:
            task["active_track"] = target_track_id
        act = _active({**task, "tracks": tracks})  # 必须取拷贝轨道的引用
        if edl and scene_prep is not None and overwrite_track is not True:
            # 即使剪点和上轮完全相同，新增结果轨也是一次独立的可撤销操作。
            before = dict(task)
            result_track = _new_edit_track(task, edl)
            _set_selection(result_track, {"sel": 0, "selSet": [0]})
            result_track["history_limit"] = len(edl)
            tracks.append(result_track)
            task.update(tracks=tracks, active_track=result_track["id"], compilation=None)
            history["undo_push"] = _tracks_undo_msg(before, task)
        elif edl:
            # 只在结果落轨时存一次。使用发起轨的旧内容，不从当前可见项目取历史。
            previous = act
            if act["kind"] == "source":
                act = _new_edit_track(task, edl)
                tracks.append(act)
            else:
                act = dict(act, clips=edl)
                _set_selection(act, {"sel": 0} if scene_prep and edl else {})
                tracks = [act if t["id"] == act["id"] else t for t in tracks]
            task["active_track"] = act["id"]
            if previous["clips"] != edl or (task.get("kept_pts") or []) != kept_pts:
                history["undo_push"] = _edl_undo_msg(task, previous["clips"], previous)
                act["history_limit"] = max(previous.get("history_limit", 0), len(previous["clips"]), len(edl))
                task["compilation"] = None
        task.update({"tracks": tracks, "duration": duration, "fps": fps,
                     "kept_pts": kept_pts, "thumbs": thumbs,
                     "video_path": src})
        if compilation:
            task["compilation"] = compilation
        if clips is not None:
            task["clips"] = clips
        state = _replace_task(state, task)
    else:
        state = dict(state or {})
        task = Task(id=_new_task_id(state), name="项目1", video_path=src,
                    tracks=[_source_track()], duration=duration, fps=fps,
                    kept_pts=kept_pts, thumbs=thumbs, compilation=compilation,
                    run_dir=run_dir, clips=clips or []).to_dict()
        if edl:
            act = _new_edit_track(task, edl)
            task["tracks"].append(act)
            task["active_track"] = act["id"]
        state.update(tasks=[task], active_task=task["id"])
    task = _cur_task(state)
    tl_html, _mon = _render_task(task, state)
    return {**history, "tl_html": tl_html, "tl_state": state, "clip_info": _selected_info(task),
            "track_sel": _tracksel_upd(task),
            "task_tabs": _task_tabs_html(state)}


def _thumb_cache_dir(src):
    """上传即生成的稀疏缩略图缓存目录（按文件名+大小区分同名片）。
    缓存命中时 _ensure_thumb_strip 直接复用，不重复跑 ffmpeg。"""
    base = os.path.splitext(os.path.basename(src))[0]
    try:
        tag = f"{base}_{os.path.getsize(src)}"
    except OSError:
        tag = base
    return os.path.join(RUNS_DIR, "thumb_cache", tag)


def _proxy_echo(v, prep):
    if isinstance(v, dict):
        v = v.get("path") or v.get("name")
    proxy = (prep or {}).get("proxy")
    if not v or not proxy:
        return False
    try:
        # Gradio 可能将 proxy 复制到缓存；用户另传的同名 cleaned.mp4 不一定是回声。
        return os.path.samefile(proxy, v) or (
            os.path.basename(v) == os.path.basename(proxy) and filecmp.cmp(proxy, v, shallow=False))
    except (OSError, TypeError, ValueError):
        return False


def _warm_enabled():
    return SCENE_LAB and (not _NATIVE_DESKTOP or _WIN_WARM)


def _discard_wemm():
    """只清预读和闲置实例；正在分析的任务仍由自己的取消事件管理。"""
    if _warm_enabled():
        try:
            from .agent.wemm_runtime import discard_wemm
            discard_wemm()
        except Exception:
            pass  # 可选加速不可阻塞换源、设备设置或退出。


def _prefetch_wemm(label, model, path):
    # 只读本页控件，不用别的页面刚保存的设置。预读接口不接收素材或任务。
    if _warm_enabled() and ROUTE_KEY.get(label) == "f" and model == WEMM and path:
        try:
            from . import bootstrap, model_fetch, runtime_setup
            phase, _ = runtime_setup.snapshot()
            if phase in ('running', 'failed') or not os.path.isfile(path):
                return
            if _WIN_WARM and (accel.preference() == "cpu" or native_ai_issue("wemm")):
                return
            # ai_state 非阻塞探测跨进程安装锁和 .installing；不能只看解释器和权重。
            # 未启用启动器的旧入口仍由原有池检查候选，旧环境不强求新版校验标记。
            state = bootstrap.ai_state()
            if (state in ('busy', 'incomplete') or (state == 'missing' and phase != 'idle')
                    or (phase == 'ready' and state != 'ready')):
                return
            from .agent.wemm_runtime import prefetch_wemm
            # 核对文件期间可能刚开始安装。与设置页登记同锁，只投递异步预读，不等待。
            if not model_fetch.guard.acquire(blocking=False):
                return
            try:
                if None not in model_fetch.active.values() and runtime_setup.snapshot()[0] == phase:
                    prefetch_wemm()
            finally:
                model_fetch.guard.release()
        except Exception:
            pass  # 预读失败不影响导入；正式运行再按任务快照加载。


def _warm_route(label, model, state):
    if ROUTE_KEY.get(label) != "f" or model != WEMM:
        _discard_wemm()
    elif state and not state.get("_source", {}).get("expired"):
        _prefetch_wemm(label, model, (_cur_task(state) or {}).get("video_path"))


def on_video_change(v, prep_st=None, previous=None, route_label=None, model=None):
    """剪辑页「视频源」上传/更换/✕清除的统一回调（键 ⊆ 事件 outputs）。
    上传/更换：只加载到「源视频」默认轨道（不可修改），监视器播源视频，
    不自动切轨；时间轴显示整条源视频，可右键创建切片。
    上传完成后独立补图，避免长视频抽图阻塞下一次换源或清空。
    ✕清除（上传组件右上角 Clear）：监视器释放、tl_state 全量重置、
    时间轴/EDL 复位，并合并原 ⌫ 语义清空预处理 State。
    预处理 proxy 回声不换源。真换源先作废当前会话持有的旧树，再探测新视频。"""
    if isinstance(v, dict):   # 归一化：FileData dict → 路径字符串
        v = v.get("path") or v.get("name")
    if isinstance(v, str):
        v = str(v)  # Gradio NamedString 不能作为项目中的运行时对象保留。
    source = (previous or {}).get("_source", {})
    if v and source.get("restore_echo") == v:
        # 打开工程后，File 输出触发的 change 不能再当成一次用户上传。
        source.pop("restore_echo", None)
        _warm_route(route_label, model, previous)
        yield {tl_html: gr.skip()}
        return
    if _proxy_echo(v, prep_st):
        yield {tl_html: gr.skip()}
        return
    _retire_source(previous)
    reset = {p_run: gr.update(value="开始预处理", interactive=True),
             start_btn: gr.update(value="开始运行", interactive=True),
             assess_cfg_btn: gr.update(value=_ASSESS_LABEL, interactive=True),
             agent_state: None, agent_prog: "", prep_state: None}
    if v:
        _prefetch_wemm(route_label, model, v)  # 与探测视频、生成缩略图并行。
        tl = _tl_update([], [], v)
        st = tl["tl_state"]
        st["_source"] = {"video": v, "thumb_target": st["active_task"]}
        yield {**reset, monitor: v, tl_state: st, tl_html: tl["tl_html"],
               track_sel: tl["track_sel"], task_tabs: tl["task_tabs"],
               clip_info: _clip_info_reset(), render_btn: _render_btn_upd(st),
               export_btn: _export_btn_upd(st)}
        return
    _discard_wemm()
    yield {**reset, monitor: None,
           tl_state: None, tl_html: _timeline_html([], 0),
           track_sel: gr.update(choices=["默认"], value="默认"),
           task_tabs: _task_tabs_html(None),
           clip_info: _clip_info_reset(),
           render_btn: _render_btn_upd(None),
           export_btn: _export_btn_upd(None),
           vid_acc: gr.Accordion(label="视频源", open=True)}


def _upload_thumbnails(state):
    """只补原项目缺失的缩略图，不用上传首帧的旧快照覆盖整个 gr.State。"""
    source = (state or {}).get("_source", {})
    target = source.pop("thumb_target", None)
    if not target or source.get("expired"):
        return gr.skip()
    v = source["video"]
    source["uploading"] = True
    try:
        thumbs = _ensure_thumb_strip(v, _thumb_cache_dir(v), n=30)
        task = next((t for t in state["tasks"] if t["id"] == target), None)
        if (thumbs and not source.get("expired") and task
                and task["video_path"] == v and not task.get("thumbs")):
            task["thumbs"] = thumbs
            if state["active_task"] == target:
                html = _render_task(task, state)[0]
                if not source.get("expired") and _cur_task(state) is task:
                    return html
        return gr.skip()
    finally:
        source.pop("uploading", None)


def _tracks_undo_msg(before_task, after_task):
    """轨道增删的撤销快照（走 undo_push 信箱）：before/after 双快照，
    JS ↩ 应用 before、↪ 应用 after，经 tl_tracks_sync 桥写回。"""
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
    return json.dumps({"nonce": time.time_ns(), "snap": snap}, ensure_ascii=False)


def _edl_undo_msg(task, clips, previous=None, *, kept_pts=None):
    previous = previous or {}
    snap = {"task_id": task["id"], "track_id": task["active_track"],
            "edl": clips, "kf": (task.get("kept_pts") or []) if kept_pts is None else kept_pts,
            "sel": _selection(previous) if previous else -1, "selSet": previous.get("selSet") or []}
    return json.dumps({"nonce": time.time_ns(), "snap": snap}, ensure_ascii=False)


def _reject_track_change(task, requested=None):
    # Radio 的浏览器勾选先于 .change。仅忽略写入会让前端一直显示错轨；
    # 回填权威选项，但相同值的回声不能再次写回，也不打断监视器播放。
    corrected = (_tracksel_upd(task) if requested != _active(task)["name"]
                 else gr.update())
    return {"tl_state": gr.update(), "tl_html": gr.update(), "track_sel": corrected}


def on_add_track(state):
    """「＋新轨道」：当前 Task 内手动新增一条空剪辑轨并激活，做全新剪辑。
    返回键 ⊆ outputs [tl_state, tl_html, track_sel, monitor, render_btn]。"""
    task = _cur_task(state)
    if _busy(task):
        return _reject_track_change(task)
    if not task:
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "track_sel": gr.update(), "clip_info": gr.update(),
                "monitor": gr.update(), "render_btn": gr.update()}
    state = _edit_state(state)
    task = dict(task)
    before = dict(task)                    # 撤销快照：新增前
    tracks = [dict(t) for t in task["tracks"]]
    new_tr = _new_edit_track(task, [])
    tracks.append(new_tr)
    task.update({"tracks": tracks, "active_track": tracks[-1]["id"]})
    state = _replace_task(state, task)
    tl_html, mon = _render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "track_sel": _tracksel_upd(task),
            "monitor": mon, "clip_info": _clip_info_reset(),
            "undo_push": _tracks_undo_msg(before, task),
            **_btns_upd(state)}   # 新空轨 → 禁用


def on_task_switch(task_id, state):
    """标签页切换：恢复该 Task 的全部状态（轨道列表/选中轨/监视器源/时间轴）。
    返回键 ⊆ outputs [tl_state, tl_html, monitor, track_sel, task_tabs,
    clip_info, render_btn]。"""
    if not state or not state.get("tasks"):
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "monitor": gr.update(), "track_sel": gr.update(),
                "task_tabs": gr.update(),
                "clip_info": gr.update(), "render_btn": gr.update()}
    state = _edit_state(state)
    for t in state["tasks"]:
        if t["id"] == str(task_id):
            state["active_task"] = t["id"]
            break
    task = _cur_task(state)
    tl_html, mon = _render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "monitor": mon,
            "track_sel": _tracksel_upd(task),
            "task_tabs": _task_tabs_html(state),
            "clip_info": _selected_info(task),
            **_btns_upd(state)}


def on_track_sel(sel, state):
    """轨道选择器切换：按轨道名定位 → active_track，timeline/监视器联动。
    源视频轨 → 自由播放源视频；剪辑轨 → 有成片播成片，否则源视频+跳过预览。
    返回键 ⊆ outputs [tl_state, tl_html, monitor, track_sel, clip_info,
    render_btn]。"""
    task = _cur_task(state)
    if _busy(task):
        return _reject_track_change(task, sel)
    if not task:
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "monitor": gr.update(), "clip_info": gr.update(),
                "track_sel": gr.update(), "render_btn": gr.update()}
    state = _edit_state(state)
    task = dict(task)
    for t in task["tracks"]:
        if t["name"] == str(sel):
            task["active_track"] = t["id"]
            break
    state = _replace_task(state, task)
    tl_html, mon = _render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "monitor": mon, "clip_info": _selected_info(task),
            "track_sel": _tracksel_upd(task),
            **_btns_upd(state)}


def _range_clip(start, end, previous=None):
    # 不使用会按毫秒舍入、丢弃小于 1/24 秒片段的旧拖拽入口。
    return Clip(start=start, end=end, title=(previous or {}).get('title') or '图钉切片',
                description=_manual_note(previous) if previous else '',
                tags=copy.deepcopy(previous.get('tags') or {}) if previous else {}).to_dict()


def on_frame_edit(text, state, assess_cursor=None):
    """图钉、逐帧定位与复制轨道共用短写队列；原片、标注、待覆盖范围都由服务端校验。"""
    sequence = None

    def reply(**data):
        return {'frame_reply': json.dumps(dict(n=sequence, **data), ensure_ascii=False)}

    def unique_fields(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError
        return data

    def current():
        # 帧索引可能耗时，定位后及提交前都要重新核对发起轨与写入水位。
        return (bool(task and task.get('video_path')) and _cur_task(state) is task
                and state.get('active_task') == req['task_id']
                and task['active_track'] == req['track_id'] and _matches_track(task, req, assess_cursor)
                and not state.get('_source', {}).get('expired') and not _busy(task))

    def commit_pins(pins, result, snap=None):
        updated = dict(task, frame_pins=pins)
        result['tl_html'] = _render_task(updated, state)[0]
        if not current():
            return reply(error='操作已过期。')
        if snap is not None:
            snap.update(task_id=task['id'], track_id=act['id'])
            result['undo_push'] = json.dumps(dict(nonce=time.time_ns(), snap=snap))
        _mark_track_write(req, assess_cursor)
        result['tl_state'] = _replace_task(_edit_state(state), updated)
        return result

    try:
        req = json.loads(text, object_pairs_hook=unique_fields) if text and len(text) <= 1000000 else None
        if (not isinstance(req, dict) or type(req.get('n')) is not int
                or not 0 < req['n'] < 2**53):
            raise ValueError
        sequence = req['n']
        task = _cur_task(state)
        if not current():
            return reply(error='项目或轨道已变化，请重试。')
        act, op = _active(task), req['op']
        keys = set(req) - {'op', 'task_id', 'track_id', 'n'}
        after = dict(task)
        if op == 'copy' and keys == {'target', 'name'}:
            original, = [r for r in task['tracks'] if r['id'] == req['target']
                         and r['name'] == req['name'] and r['kind'] == 'edit']
            if len(task['tracks']) >= 256:
                return reply(error='轨道数量已达上限。')
            fresh = _new_edit_track(after, copy.deepcopy(original['clips']))
            _set_selection(fresh, copy.deepcopy(original))
            fresh['history_limit'] = max(len(fresh['clips']), original.get('history_limit', 0))
            after.update(tracks=[*task['tracks'], fresh], active_track=fresh['id'], compilation=None)
            history = _tracks_undo_msg(task, after)
        elif op == 'cut' and keys == {'pair', 'bounds'}:
            if req['bounds'] != [[c['start'], c['end']] for c in act['clips']]:
                return reply(error='剪点已变化，请重新选择图钉。')
            pieces, sel = frame_tools.cut(task, act, req['pair'], _range_clip)
            if act['kind'] == 'source':
                if len(task['tracks']) >= 256:
                    return reply(error='轨道数量已达上限。')
                fresh = _new_edit_track(after, pieces)
                after.update(active_track=fresh['id'], tracks=[*task['tracks'], fresh])
            else:
                fresh = dict(act, clips=pieces)
                after['tracks'] = [fresh if t is act else t for t in task['tracks']]
            fresh.update(sel=sel, selSet=[sel], history_limit=max(len(pieces), len(act['clips']),
                                                               act.get('history_limit', 0)))
            after['compilation'] = None
            history = _edl_undo_msg(after, act['clips'], act)
        elif op in ('move_pin', 'move_pin_history') and keys == {'from_at', 'to_at'}:
            replay = op == 'move_pin_history'
            # 起点和历史终点只能是原帧；仅首次拖动的落点允许吸附。
            start = frame_tools.locate(task, req['from_at'])
            end = frame_tools.locate(task, req['to_at'])
            if start != req['from_at'] or req['to_at'] > task['duration'] or (replay and end != req['to_at']):
                raise ValueError
            if not current():
                return reply(error='操作已过期。')
            pins = list(task.get('frame_pins', []))
            missing = start not in pins
            if missing and not replay:
                return reply(error='图钉已变化，请重新选择。')
            if missing or end in pins:
                _mark_track_write(req, assess_cursor)
                return reply(ok=True, changed=False)
            # 按当前帧找槽位，不重排颜色，也不恢复其他轨后来改过的图钉。
            pins[pins.index(start)] = end
            snap = None if replay else dict(kind='pin_move', from_at=start, to_at=end)
            return commit_pins(pins, reply(ok=True, changed=True, moved_to=end), snap)
        elif op in ('pin', 'step', 'unpin', 'pin_history'):
            replay = op == 'pin_history'
            if replay:
                if (keys != {'time', 'index', 'present'} or type(req['present']) is not bool
                        or type(req['index']) is not int or not 0 <= req['index'] < 4096):
                    raise ValueError
                at = frame_tools.locate(task, req['time'])
                if at != req['time']:  # 历史只能命中原帧，不能吸附到邻帧。
                    raise ValueError
                present = req['present']
            else:
                if keys != {'time', 'offset'} or (op != 'step' and req['offset'] != 0):
                    raise ValueError
                at = frame_tools.locate(task, req['time'], req['offset'])
                present = op == 'pin'
            if not current():
                return reply(error='操作已过期。')
            pins = list(task.get('frame_pins', []))
            if op == 'step' or (op == 'pin' and at in pins):
                return reply(at=at)
            # 图钉项目内共享，历史按轨独立。其他轨可能已达到目标，不能再移动该图钉。
            if replay and (at in pins) == present:
                _mark_track_write(req, assess_cursor)
                return reply(ok=True, changed=False)
            if present:
                if len(pins) >= 4096:
                    return reply(error='图钉数量已达上限。')
                index = req['index'] if replay else len(pins)
                pins.insert(min(index, len(pins)), at)
            else:
                index = pins.index(at)
                pins.pop(index)
            result = reply(ok=True, changed=True) if replay else reply(at=at)
            snap = None if replay else dict(kind='pin', at=at, index=index, added=present)
            return commit_pins(pins, result, snap)
        else:
            raise ValueError
        if _busy(task) or state.get('_source', {}).get('expired'):
            return reply(error='操作已过期。')
        _mark_track_write(req, assess_cursor)
        latest = _replace_task(_edit_state(state), after)
        return dict(reply(ok=True), tl_state=latest, tl_html=_render_task(after, latest)[0],
                    track_sel=_tracksel_upd(after), clip_info=_selected_info(after),
                    undo_push=history, **_btns_upd(latest))
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, RecursionError):
        return reply(error='帧位置或目标轨道不可用，请重新选择。')


def on_del_track(name, state):
    """轨道选项 × / 右键「删除轨道」（「默认」轨不删）：从当前 Task 删除
    该轨（含其 clips）；删的是激活轨 → 切回「默认」。
    build71：增删轨道进撤销链——before/after 双快照经 undo_push 下发，
    ↩ 恢复删除前整组轨道、↪ 再删。
    返回键 ⊆ outputs [tl_state, tl_html, track_sel, monitor, render_btn,
    clip_info, undo_push]。"""
    name = str(name).split("|")[0]   # 剥 JS 防去重时间戳尾缀
    noop = {k: gr.update() for k in ("tl_state", "tl_html", "track_sel",
                                     "monitor", "render_btn", "clip_info")}
    task = _cur_task(state)
    name = str(name or "").strip()
    if _busy(task):
        return _reject_track_change(task)
    if not task or not name or name == "默认":
        return noop
    state = _edit_state(state)
    task = dict(task)
    before = dict(task)                        # 撤销快照：删除前
    tracks = [t for t in task["tracks"] if t["name"] != name]
    if len(tracks) == len(task["tracks"]):
        return noop                                   # 没找到同名轨
    task["track_seq"] = _high_water(task["tracks"], "t", task.get("track_seq", 0))
    task["tracks"] = tracks
    if task.get("active_track") not in [t["id"] for t in tracks]:
        task["active_track"] = "source"
    state = _replace_task(state, task)
    task = _cur_task(state)
    tl_html, mon = _render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "track_sel": _tracksel_upd(task),
            "monitor": mon,
            "undo_push": _tracks_undo_msg(before, task),
            **_btns_upd(state),
            "clip_info": _selected_info(task)}


def on_tl_tracks_sync(text, state):
    """增删撤销只恢复变更的那条轨，其他轨可能已在自己的历史中继续编辑。"""
    noop = {"tl_state": gr.update(), "tl_html": gr.update()}
    task = _cur_task(state)
    if _busy(task):
        return _reject_track_change(task)
    if not task:
        return noop
    try:
        d = json.loads(text)
        tracks = d["tracks"]
        if not isinstance(tracks, list) or not tracks or not _matches_track(task, d):
            return noop
        ids = [t["id"] for t in tracks]
        for row in tracks:
            if not isinstance(row["clips"], list) or not all(isinstance(c, dict) for c in row["clips"]):
                return noop
            if any(scene_ui.annotated(c) or "views" in c for c in row["clips"]):
                _history_clips(row["clips"], task["duration"], len(row["clips"]))
        if len(set(ids)) != len(ids) or d["active_track"] not in ids:
            return noop
    except (KeyError, TypeError, ValueError):
        return noop
    task = dict(task)
    current = list(task["tracks"])
    high = _high_water(current, "t", task.get("track_seq", 0))
    changed = d.get("changed_id")
    if changed:
        if changed == "source":
            return noop
        present = any(t["id"] == changed for t in current)
        if present == (changed in ids):
            return noop  # 过期或重复的增删快照
        if present:
            current = [t for t in current if t["id"] != changed]
        else:
            pos = ids.index(changed)
            restored = dict(tracks[pos])
            if any(t["name"] == restored["name"] for t in current):
                restored["name"] = _unique_track_name(current)
            current.insert(pos, restored)
        tracks = current
    if not any(t["id"] == d["active_track"] for t in tracks):
        return noop
    task.update(tracks=tracks, active_track=d["active_track"],
                track_seq=_high_water(tracks, "t", high))
    state = _replace_task(_edit_state(state), task)
    tl_html, mon = _render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "track_sel": _tracksel_upd(task), "clip_info": _selected_info(task),
            "monitor": mon, **_btns_upd(state)}


def on_del_task(task_id, state):
    """删除项目（✕ 确认后）：task 从 tl_state["tasks"] 移除（含轨道/切片）。
    所有项目删光 → 自动新建干净的「项目1」（只有默认轨、无切片、
    无 compilation、日志清空、渲染禁用），等价于视频刚上传的初始状态。
    返回键 ⊆ outputs [tl_state, tl_html, task_tabs, track_sel, monitor,
    render_btn, export_btn, clip_info, log]。"""
    # JS 桥防去重带时间戳尾缀（id|1699999999999）——剥掉
    task_id = str(task_id).split("|")[0]
    noop = {k: gr.update() for k in ("tl_state", "tl_html", "task_tabs",
                                     "track_sel", "monitor", "render_btn",
                                     "export_btn", "clip_info", "log")}
    if not state or not state.get("tasks"):
        return noop
    # 项目关闭 → 杀掉它的后台处理（build69：预处理/Agent 注册过
    # 取消事件的线程在下一个进度点/步骤边界自行终止，不再占资源）
    reset = {}
    with _job_lock:
        tasks = [t for t in state["tasks"] if t["id"] != task_id]
        if len(tasks) == len(state["tasks"]) or state.get("_source", {}).get("expired"):
            return noop
        state = _edit_state(state)
        ev = _TASK_JOBS.get(task_id)
        if ev is not None and (ev.source is None or ev.source is state.get("_source")):
            job_cancel(task_id)
        if getattr(ev, "assessing", False) and ev.source is state.get("_source"):
            _job_finish(task_id)
            reset[assess_cfg_btn] = gr.update(value=_ASSESS_LABEL, interactive=True)
        state["task_seq"] = _high_water(state["tasks"], "task", state.get("task_seq", 0))
        state["tasks"] = tasks
    if not tasks:
        # 全删光（含默认项目）→ 回到「未上传视频」初始状态：
        # **不再自动重建项目1**（用户：此时应该没有项目标签）——
        # tasks 空表、标签栏空、监视器/视频源清空、预处理 State 作废
        if _WIN_WARM:
            _discard_wemm()  # 不依赖浏览器随后是否回送 video.change(None)。
        state["active_task"] = None
        return {**reset, "tl_state": state,
                "tl_html": _timeline_html([], 0, 25.0, preview=False,
                                          track="src"),
                "task_tabs": _task_tabs_html(None),
                "track_sel": gr.update(choices=["默认"], value="默认"),
                "monitor": None,
                "video": None,
                "vid_acc": gr.Accordion(label="视频源", open=False),
                "prep_state": None,
                **_btns_upd(None),
                "clip_info": _clip_info_reset(),
                "log": ""}
    if state.get("active_task") == str(task_id):
        state["active_task"] = tasks[0]["id"]
    task = _cur_task(state)
    tl_html, mon = _render_task(task, state)
    return {**reset, "tl_state": state, "tl_html": tl_html,
            "task_tabs": _task_tabs_html(state),
            "track_sel": _tracksel_upd(task),
            "monitor": mon,
            "clip_info": _selected_info(task),
            **_btns_upd(state)}


def add_project(_, state, video):
    """项目栏「+」新增项目：用当前上传的视频源新建一个空项目并切换过去。
    无视频 → 日志提示不建。返回键 ⊆ outputs [tl_state, task_tabs, tl_html,
    track_sel, monitor, render_btn, export_btn, clip_info, log]。"""
    noop = {k: gr.update() for k in ("tl_state", "task_tabs", "tl_html",
                                     "track_sel", "monitor", "render_btn",
                                     "export_btn", "clip_info")}
    if isinstance(video, dict):   # 归一化：FileData dict → 路径字符串
        video = video.get("path") or video.get("name")
    if isinstance(video, str):
        video = str(video)
    if not video:
        return {**noop, "log": "⚠️ 请先导入视频"}
    state = _edit_state(state or {"tasks": [], "active_task": None})
    tasks = state.get("tasks") or []
    import re as _re
    nums = [int(m.group(1)) for t in tasks
            if (m := _re.search(r"^项目(\d+)$", str(t.get("name", ""))))]
    nid = _new_task_id(state)
    n = max(nums or [0]) + 1
    try:
        p = T.probe_video(video)
        dur2, fps2 = p["duration"], p["fps"] or 25.0
    except Exception:
        dur2, fps2 = 0.0, 25.0
    try:
        thumbs = _ensure_thumb_strip(video, _thumb_cache_dir(video), n=30)
    except Exception:
        thumbs = []
    new_task = Task(id=nid, name=f"项目{n}", video_path=video,
                    tracks=[_source_track()], active_track="source",
                    duration=dur2, fps=fps2, kept_pts=[],
                    thumbs=thumbs, compilation=None, run_dir=None,
                    clips=[]).to_dict()
    state["tasks"] = tasks + [new_task]
    state["active_task"] = new_task["id"]
    task = _cur_task(state)
    tl_html, mon = _render_task(task, state)
    return {"tl_state": state, "task_tabs": _task_tabs_html(state),
            "tl_html": tl_html,
            "track_sel": _tracksel_upd(task),
            "monitor": mon,
            **_btns_upd(None),
            "clip_info": _clip_info_reset(),
            "log": f"✅ 已新建项目{n}"}


def on_task_rename(text, state):
    """项目标签右键「重命名」：更新 task.name。
    返回键 ⊆ outputs [tl_state, task_tabs]。"""
    noop = {k: gr.update() for k in ("tl_state", "task_tabs")}
    try:
        payload = json.loads(text)
        tid = str(payload["id"])
        name = str(payload["name"]).strip()
    except (TypeError, json.JSONDecodeError, KeyError):
        return noop
    if not name or not state or not state.get("tasks"):
        return noop
    state = _edit_state(state)
    for t in state["tasks"]:
        if t["id"] == tid:
            t["name"] = name[:20]
    return {"tl_state": state, "task_tabs": _task_tabs_html(state)}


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
    # 旧手编分数曾写为浮点，保留整数值；不把非法值钳制成有效评分。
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


_CARD_FIELDS = {"task_id", "track_id", "idx", "start", "end", "n", "tags", "scores", "desc"}
_SCENE_FIELDS = (_CARD_FIELDS - {"scores"}) | {"grades"}


def _scene_card(clip):
    # 已有旧四维评估的工程仍用原表；新元数据在关闭实验开关后也能读写。
    return (scene_ui.annotated(clip) or (SCENE_LAB and not clip.get("seg_ids")
                                        and not any(_score_values(clip).values())))


def _physical_line(values):
    return '【固定属性】' + ' · '.join(f'{label}：{values[k]}' for k, label in scene_ui.PHYSICAL.items())


def _without_fixed_line(text, physical):
    if not physical or '【固定属性】' not in text:
        return text
    line = _physical_line(physical)
    return '\n'.join(part for part in text.split('\n') if part.strip() != line)


def _manual_note(clip):
    """只剥离本片实际生成的属性行，用户原话不作为模型输入。"""
    return _without_fixed_line(_merged_desc(clip), clip.get('physical')).strip()


def _line_id(line):
    return hashlib.sha256(line.strip().encode('utf-8')).hexdigest()


def _user_note(clip):
    auto = set(clip.get('auto_lines') or [])
    return '\n'.join(s for s in _manual_note(clip).split('\n') if _line_id(s) not in auto).strip()


def _with_physical(clip, values):
    if clip.get('source') == 'preprocess':
        # 预切片只更新独立物理列。旧工程按更新前的值精确去掉自动行，保留原字段和手写格式。
        updated = dict(clip, physical=dict(values))
        for key in ('description', 'reason'):
            if clip.get(key):
                updated[key] = _without_fixed_line(clip[key], clip.get('physical'))
        return updated
    note = _manual_note(clip)
    line = _physical_line(values)
    return dict(clip, physical=dict(values), description=f'{note}\n{line}' if note else line, reason='')


def _probe_manual(text, state):
    """独立读任务：不占时间轴写队列，不从页面接收文件、标签或实际剪点。"""
    skip = (gr.skip(), gr.skip())
    if not SCENE_LAB or not state or not text:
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


def _commit_manual(token, staged, state):
    """只在短写队列中按最新状态合入标签，不动输入中的表单、选区、监视器或撤销栈。"""
    skip = (gr.skip(), gr.skip())
    if (not SCENE_LAB or not token or not isinstance(staged, (tuple, list))
            or len(staged) != 2 or staged[0] != token):
        return skip
    prepared = staged[1]
    with _job_lock:
        task = _cur_task(state)
        if (not task or state.get('active_task') != task['id'] or _busy(task)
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
        rendered = _render_task(after, state)[0]
        return _replace_task(_edit_state(state), after), rendered


def _manual_clip(clip, data):
    """整张卡先校验后提交。旧桥只发标签/描述或单项评分，不带剪点。"""
    full = "start" in data or "end" in data or {"scores", "tags"} <= data.keys()
    if _scene_card(clip):
        if (data.keys() != _SCENE_FIELDS or not isinstance(data["grades"], dict)
                or data["grades"].keys() != set(scene_ui.GRADES) or not isinstance(data["tags"], dict)
                or data["tags"].keys() != {"scene_type"} or not isinstance(data["desc"], str)
                or any(type(data[k]) not in (float, int) or data[k] != clip[k] for k in ("start", "end"))):
            raise ValueError
        selected = scene_ui.check_grades(data["grades"])
        # 只改卡片上的字段；旧档位和未改动的显式空档按原样保留，不作语义迁移。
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
            out.update(description=data["desc"], reason="")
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
        # 切换瞬间浏览器仍展示旧分支；只接受其中合法值，随后按新分支取交集。
        edited = dict(previous)
        for key, value in tags.items():
            if not full and not scene and value == "" and key in ST.visible_fields({})[4:]:
                continue  # 旧版空卡会带上通用分支的三个空占位，但不应选择这个分支。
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
            out.update(description=data["desc"], reason="")
    return out, changed_scene


def _clip_update(task, track, idx, replacement):
    """手编和 AI 共用整片替换及历史快照；不动剪点、素材、选区和既有成片。"""
    clips = track["clips"]
    updated = dict(track, clips=clips[:idx] + [replacement] + clips[idx + 1:])
    if len(clips) > max(500, track.get("history_limit", 0)):
        updated["history_limit"] = len(clips)
    after = dict(task, tracks=[updated if t is track else t for t in task["tracks"]])
    return after, {"undo_push": _edl_undo_msg(task, clips, track)}


def on_clip_edit(text, state, assess_cursor=None):
    """只更新命中的切片，每次实际修改一次历史；普通编辑不替换焦点所在的卡片。"""
    noop = {"tl_state": gr.skip(), "clip_info": gr.skip()}
    task = _cur_task(state)
    if not task or _busy(task) or state.get("_source", {}).get("expired"):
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
        replacement, refresh = _manual_clip(clip, data)
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
        return noop
    if replacement != clip:
        after, out = _clip_update(task, track, idx, replacement)
        if refresh and "track_id" not in data:  # 旧桥不带选中态
            _set_selection(_active(after), {"sel": idx})
        out["tl_html"] = _render_task(after, state)[0]
        out["clip_info"] = _selected_info(after) if refresh else gr.skip()
    with _job_lock:
        if (_cur_task(state) is not task or _busy(task) or state.get("_source", {}).get("expired")
                or _active(task) is not track or not _matches_track(task, data, assess_cursor)):
            return noop
        _mark_track_write(data, assess_cursor)
        if replacement == clip:
            return noop
        out["tl_state"] = _replace_task(_edit_state(state), after)
        return out


def _file_notice(message):
    return json.dumps({'n': uuid.uuid4().hex, 'message': ' '.join(message.splitlines())}, ensure_ascii=False)


def on_export_edl(state):
    """导出 EDL：把当前选中轨道（剪辑轨且有切片）的切片列表导成 JSON
    写入 edl_out 桥 → 前端弹系统保存对话框。
    返回键 ⊆ outputs [edl_out, file_notice]。"""
    task = _cur_task(state)
    act = _active(task) if task else None
    if not act or act["kind"] != "edit" or not act["clips"]:
        return {"edl_out": gr.update(),
                "file_notice": _file_notice(scene_ui.PREP_REQUIRED)}
    clips = []
    for i, c in enumerate(act["clips"]):
        clips.append({"index": i + 1, "start": c["start"], "end": c["end"],
                      "duration": round(c["end"] - c["start"], 3),
                      "score": c.get("score") or 0,
                      # build73：导出与信息卡编辑框同源（理由+描述合并文本）
                      "description": _merged_desc(c),
                      "scores": c.get("scores") or {},
                      "tags": _clip_tags(c),
                      "source": c.get("source") or "manual"})
        if _scene_card(c):
            clips[-1].pop("score")
            clips[-1].pop("scores")
            clips[-1].update({k: c[k] for k in ("seg_ids", "views", "physical", "grades") if k in c})
    video_base = os.path.basename(task.get("video_path") or "")
    payload = {"track": act["name"], "video": video_base, "clips": clips}
    # 防 gradio 同值去重：连续两次导出同一轨道内容时，payload 完全相同的
    # 话 edl_out 不触发前端写入（第二次导出被静默吞掉）——加 nonce 尾缀
    import time as _time
    payload["_nonce"] = int(_time.time() * 1000)
    fname = os.path.splitext(video_base)[0] + ".json"
    return {"edl_out": json.dumps(payload, ensure_ascii=False),
            "file_notice": _file_notice(f"剪辑表已生成：{fname}（不含视频）")}


def _download_snapshot(text, state):
    """只接受时间轴坐标作校验，渲染源及所有剪点都取自服务端当前轨。"""
    data = json.loads(text)
    task = _cur_task(state)
    track = _active(task) if task else None
    if (not isinstance(data, dict) or set(data) != {"task_id", "track_id", "bounds", "n"}
            or type(data["n"]) is not int or not 0 < data["n"] < 2**53
            or not task or state.get("active_task") != task["id"] or not _matches_track(task, data)
            or task.get("active_track") != track["id"] or track["kind"] != "edit" or not track["clips"]
            or not task.get("video_path") or not os.path.isfile(task["video_path"])):
        raise ValueError("轨道无效")
    clips = [{"start": c["start"], "end": c["end"]} for c in track["clips"]]
    if [[c["start"], c["end"]] for c in clips] != data["bounds"]:
        raise ValueError("剪点已变化")
    last = 0
    for c in clips:
        if not last <= c["start"] < c["end"] <= task["duration"] + .001:
            raise ValueError("剪点越界")
        last = c["end"]
    # 客户端仍只校验剪点。仅净片原尾点可携带服务器轨道的最小来源信息。
    if task.get("_scene_timing") is not None:
        from .agent.project_state import scene_timing
        from .agent.track_video import scene_tail_candidate
        tail = track["clips"][-1]
        if (scene_tail_candidate(tail)
                and last == scene_timing(task["_scene_timing"], task["duration"])["end"]):
            clips[-1].update(source=tail["source"], seg_ids=copy.deepcopy(tail["seg_ids"]))
    return task["id"], task["video_path"], clips, data["n"]


def _render_track(video, clips, output, cancel):
    """只给本次导出提供交卡工厂；探测、选卡和 CPU 编码均不取锁。"""
    from .agent.track_video import render_track
    if not (_WIN_WARM and SCENE_LAB) or accel.selected(cancel) == "cpu":
        return render_track(video, clips, output, cancel)
    cancel.before_encode = _encode_handoff
    try:
        return render_track(video, clips, output, cancel)
    finally:
        del cancel.before_encode


@contextmanager
def _encode_handoff(cancel):
    # 互斥量可能先于进程退出可用。先确认旧进程已回收，再申请硬编锁。
    from .agent.wemm_windows_pool import pool
    with pool.gpu_handoff(cancel), _encode_mutex(cancel):
        yield


@contextmanager
def _encode_mutex(cancel):
    from ctypes import wintypes as wt
    from .agent.native_runtime import _win_api

    # 与 native_runtime.acquire_gpu 同名。FFmpeg 不会自行取锁；在本线程同步等到它退出。
    create = _win_api("CreateMutexW", wt.HANDLE, wt.LPVOID, wt.BOOL, wt.LPCWSTR)
    wait = _win_api("WaitForSingleObject", wt.DWORD, wt.HANDLE, wt.DWORD)
    release = _win_api("ReleaseMutex", wt.BOOL, wt.HANDLE)
    close = _win_api("CloseHandle", wt.BOOL, wt.HANDLE)
    handle = create(None, False, r"Local\HighlightAgent_NativeAI_GPU_v1")
    if not handle:
        raise accel.DeviceError("无法建立本地显卡锁。")
    try:
        deadline = time.monotonic() + 600
        while not cancel.is_set():
            status = wait(handle, 100)
            if status in (0, 0x80):  # 包括持锁的模型进程已经退出。
                try:
                    yield
                    return
                finally:
                    release(handle)
            if status != 0x102 or time.monotonic() >= deadline:
                raise accel.DeviceError("等待本地显卡失败。")
        raise InterruptedError("视频导出已取消")
    finally:
        close(handle)


def download_track(text, state):
    """只交付所选轨的合并视频。不打开新项目，不重用上一次渲染产物。"""
    try:
        tid, video, clips, seq = _download_snapshot(text, state)
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        yield {track_out: None, file_notice: _file_notice("轨道已变化或没有切片，请重新选择后下载。"), agent_prog: ""}
        return
    try:
        cancel = _job_register(tid, state.setdefault("_source", {}))
    except accel.DeviceError:
        yield {track_out: None, file_notice: _file_notice(device_ui.NOT_READY), agent_prog: ""}
        return
    if cancel is None:
        yield {track_out: None, file_notice: _file_notice("该项目正在处理，请稍后再下载。")}
        return
    start = f"正在合成 MP4 · {len(clips)} 段"
    try:
        yield {track_out: None, file_notice: _file_notice(start), agent_prog: _prog_html(None, start)}
        with tempfile.TemporaryDirectory(prefix="track-export-", dir=RUNS_DIR) as folder:
            output = os.path.join(folder, f"track-{seq}.mp4")
            _render_track(video, clips, output, cancel)
            if not cancel.is_set() and not cancel.source.get("expired"):
                # Gradio 在取得下一帧前将文件移入缓存，最后一帧不重复交付。
                yield {track_out: output, file_notice: _file_notice("所选轨道视频已生成，等待下载。" + device_ui.usage(cancel)),
                       agent_prog: _prog_html(1, "视频已生成")}
    except Exception as exc:
        if not cancel.is_set():
            message = device_ui.device_message(exc) or "视频生成失败，请检查视频和切片范围。"
            yield {track_out: None, file_notice: _file_notice(message),
                   agent_prog: _prog_html(0, "视频生成失败")}
    finally:
        cancel.set()
        with _job_lock:
            if _TASK_JOBS.get(tid) is cancel:
                _job_finish(tid)
    yield {track_out: gr.skip()}


def _local_editor(request):
    """只有本机同源页面可以浏览工程或写入应用目录。不信任代理转发的地址。"""
    try:
        origin = urlsplit(request.headers.get("origin", ""))
        host = request.headers.get("host", "").lower()
        return (ipaddress.ip_address(request.client.host).is_loopback
                and origin.scheme in ("http", "https") and origin.netloc.lower() == host
                and origin.hostname in {"localhost", "127.0.0.1", "::1"})
    except (ValueError, AttributeError, TypeError):
        return False


def _editor_root():
    from .project_folder import display
    return display(os.path.abspath(config.ROOT_DIR))


def _restored_workspace(document, media):
    from .agent.project_state import unpack
    st, view = unpack(document, media, _new_task_id)
    task = _cur_task(st)
    cached = video.move_resource_to_block_cache(media["source"])
    st["_source"].update(video=cached, restore_echo=cached, restored=True)
    thumbnails = {}
    for tab in st["tasks"]:
        path = tab["video_path"]
        if path not in thumbnails:
            # 素材父目录是已校验的内容摘要，同一项目反复打开不重新抽帧。
            cache = os.path.join(RUNS_DIR, 'thumb_cache', 'saved-' + os.path.basename(os.path.dirname(path)))
            thumbnails[path] = _ensure_thumb_strip(path, cache, n=30)
        tab["thumbs"] = thumbnails[path]
    timeline, movie = _render_task(task, st)
    # 只预检活动标签的实际监视器素材。先入 Gradio 缓存，再做可能的格式转换，
    # 不在 project_media 里生成旁路文件，也不向浏览器开放项目目录。
    movie = cached if movie == media['source'] else monitor.move_resource_to_block_cache(movie)
    movie = monitor.move_resource_to_block_cache(monitor.postprocess(movie).path)
    return view, dict(state=st, timeline=timeline, movie=movie, tabs=_task_tabs_html(st),
                      selection=_tracksel_upd(task), info=_selected_info(task))


def _open_target(state, cmd):
    source = (state or {}).get('_source', {})
    if (source.get('expired') or source.get('uploading') or source.get('thumb_target')
            or any(_busy(t) for t in (state or {}).get('tasks', []))):
        return False
    task = _cur_task(state)
    if not task:
        return not (state or {}).get('active_task') and cmd['task_id'] == cmd['track_id'] == ''
    return (state['active_task'] == cmd['task_id'] == task['id']
            and task['active_track'] == cmd['track_id'] == _active(task)['id'])


def commit_project(text, state, stage, request: gr.Request):
    """唯一能替换工作区的短事件；与时间轴写入串行，不接收文件或视图。"""
    seq = None

    def reply(**data):
        return {project_committed: json.dumps(dict(n=seq, **data), ensure_ascii=False)}

    try:
        cmd = json.loads(text) if text and len(text) <= 1024 else None
        if not isinstance(cmd, dict) or type(cmd.get('n')) is not int:
            return reply(error='无效的提交请求。')
        seq = cmd['n']
        if (not _local_editor(request) or set(cmd) != {'n', 'open_n', 'ticket', 'task_id', 'track_id'}
                or type(cmd['open_n']) is not int or not 0 < cmd['open_n'] < seq < 2**53):
            return reply(error='无效的提交请求。')
        with _job_lock:
            pending = stage.get('pending')
            if seq <= stage.get('n', 0):
                return {project_committed: gr.skip()}
            if not pending or cmd['open_n'] != stage['n'] or cmd['ticket'] != pending['ticket']:
                return reply(error='打开请求已失效，请重新打开。')
            # 同一票据只尝试一次，即使校验失败也必须重新准备。
            stage.pop('pending')
            stage['n'] = seq
            if (time.monotonic() > pending['expires'] or not _open_target(state, cmd)
                    or state is not pending['origin'] or (state or {}).get('_source') is not pending['source']
                    or state != pending['snapshot']):
                return reply(error='工作区已变化或打开请求已过期，请重新打开。')
            ready = pending['ready']
            st = ready['state']
            if not all(os.path.isfile(path) for path in pending['files']):
                return reply(error='项目素材已失效，请重新打开。')
            result = {**reply(ticket=pending['ticket']), video: st['_source']['video'],
                      monitor: ready['movie'], tl_state: st, tl_html: ready['timeline'],
                      track_sel: ready['selection'], task_tabs: ready['tabs'],
                      render_btn: _render_btn_upd(st), export_btn: _export_btn_upd(st),
                      clip_info: ready['info'], agent_state: None, p_state: None,
                      prep_state: None, assess_cursor: {}, undo_push: '', agent_prog: ''}
            _retire_source(state)
            return result
    except Exception:
        return reply(error='无法提交项目，请检查素材后重试。')


def project_action(text, state, stage, request: gr.Request):
    """工程读写只经过服务端状态。桥只传名称、工作区标识和播放/撤销数据。"""
    seq = None

    def reply(**data):
        if seq is not None and seq < stage.get('n', 0):
            return {project_reply: gr.skip()}  # 迟到的列表或错误也不能覆盖下一次请求的信箱
        return {project_reply: json.dumps(dict(n=seq, **data), ensure_ascii=False, allow_nan=False)}

    try:
        if not text or len(text) > 64 * 1024 * 1024:
            return reply(error="项目数据为空或超过保存限制。")
        cmd = json.loads(text)
        if not isinstance(cmd, dict) or type(cmd.get('n')) is not int or not 0 < cmd['n'] < 2**53:
            return reply(error="无效的请求。")
        seq, action = cmd['n'], cmd.get('action')
        if not _local_editor(request):
            return reply(error="应用目录仅限本机访问，请用 localhost 打开。")
        # 此字典只属于当前 gr.State 会话。新命令使尚未完成的旧准备也失效；
        # 取消不等待大文件的校验完成，旧回包绝不能重新发布票据。
        with _job_lock:
            if seq <= stage.get('n', 0):
                return {project_reply: gr.skip()}
            chosen = stage.get('folder') if action != 'list' else None
            stage.clear()
            stage['n'] = seq
            if chosen:
                stage['folder'] = chosen
        if action == 'discard':
            return {project_stage: stage}
        from .agent import project_store as store
        from . import project_folder
        root = os.path.abspath(config.ROOT_DIR)
        if action == 'list':
            return reply(names=store.list_projects(root), root=_editor_root(), folder='')
        if action == 'browse':
            if set(cmd) != {'action', 'n'}:
                return reply(error='请从系统窗口选择文件夹。')
            location = project_folder.choose(chosen['root'] if chosen else root)
            if location is None:
                return reply(cancelled=True)
            selected = project_folder.resolve(location, location['token'], root)
            names = store.list_projects(selected)
            with _job_lock:
                if stage.get('n') != seq:
                    return {project_reply: gr.skip()}
                stage['folder'] = location
                return {**reply(names=names, root=project_folder.display(location['root']),
                                folder=location['token']), project_stage: stage}
        if any(key in cmd for key in ('root', 'path', 'directory')):
            return reply(error='请从系统窗口选择文件夹。')
        token = cmd.pop('folder', '')
        root = project_folder.resolve(chosen, token, root)
        name = cmd.get('name')
        if not isinstance(name, str) or not name.strip() or len(name) > 180:
            return reply(error="请填写有效文件名。")
        if any(_busy(t) for t in (state or {}).get('tasks', [])):
            return reply(error="还有处理任务未结束，请稍后再试。")
        if action == 'open':
            if (set(cmd) != {'n', 'action', 'name', 'task_id', 'track_id', 'edl', 'kf'}
                    or not _open_target(state, cmd)):
                return reply(error='当前项目或轨道已变化，请重新打开。')
            task = _cur_task(state)
            if (cmd['edl'] != (_active(task)['clips'] if task else [])
                    or cmd['kf'] != ((task.get('kept_pts') or []) if task else [])):
                return reply(error='最后一次剪辑仍在同步，请稍后重新打开。')
            source = (state or {}).get('_source')
            snapshot = copy.deepcopy(state)
            if name not in store.list_projects(root):
                return reply(error="未找到选中的项目。")
            document, media = store.load_project(root, name)
            if stage.get('n') != seq:
                return {project_reply: gr.skip()}
            view, ready = _restored_workspace(document, media)
            ticket = uuid.uuid4().hex
            result = reply(view=view, saved=name, ticket=ticket,
                           duration=_cur_task(ready['state'])['duration'],
                           url='/gradio_api/file=' + quote(ready['movie']))
            with _job_lock:
                if stage['n'] != seq:
                    return {project_reply: gr.skip()}
                stage['pending'] = dict(ticket=ticket, origin=state, source=source, snapshot=snapshot, ready=ready,
                                        files={*media.values(), ready['movie'], ready['state']['_source']['video']},
                                        expires=time.monotonic() + 120)
            return {**result, project_stage: stage}
        task = _cur_task(state)
        if (not task or task['id'] != state.get('active_task') or state.get('_source', {}).get('expired')
                or task['id'] != cmd.get('task_id') or task['active_track'] != cmd.get('track_id')):
            return reply(error="当前项目或轨道已变化，请重新操作。")
        if action == 'save':
            from .agent.project_state import pack
            if _active(task)['clips'] != cmd.get('edl'):
                return reply(error="最后一次剪辑仍在同步，请稍后重新保存。")
            document, sources = pack(state, cmd['view'])
            saved = store.save_project(root, name, document, sources)
        elif action in ('edl', 'video'):
            data = {k: cmd[k] for k in ('task_id', 'track_id', 'bounds', 'n')}
            tid, path, clips, _ = _download_snapshot(json.dumps(data), state)
            if action == 'edl':
                edl = json.loads(on_export_edl(state)['edl_out'])
                edl.pop('_nonce', None)
                saved = store.write_export(root, name, '.json', json.dumps(edl, ensure_ascii=False, indent=2).encode())
            else:
                cancel = _job_register(tid, state.setdefault('_source', {}))
                if cancel is None:
                    return reply(error="当前项目正在处理，请稍后重试。")
                try:
                    with tempfile.TemporaryDirectory(prefix='track-export-', dir=RUNS_DIR) as folder:
                        output = os.path.join(folder, 'track.mp4')
                        _render_track(path, clips, output, cancel)
                        if cancel.is_set():
                            return reply(error="已取消视频导出。")
                        project_folder.resolve(chosen, token, root)
                        saved = store.write_export(root, name, '.mp4', output)
                        usage = device_ui.usage(cancel)
                        if usage and seq == stage.get('n'):
                            gr.Info(usage.strip())
                finally:
                    with _job_lock:
                        if _TASK_JOBS.get(tid) is cancel:
                            _job_finish(tid)
        elif action == 'monitor':
            path = task['video_path']
            if not path.lower().endswith('.mp4'):
                return reply(error="原视频不是 MP4，请使用「另存到其他位置」。")
            saved = store.write_export(root, name, '.mp4', path)
        else:
            return reply(error="未知操作。")
        return reply(saved=saved)
    except ValueError as exc:
        message = str(exc)
        if re.fullmatch(r"[\u4e00-\u9fff，。]{2,64}", message):
            return reply(error=message)
        return reply(error="项目内容或文件名无效，请检查后重试。")
    except (KeyError, TypeError, OverflowError, RecursionError):
        return reply(error="项目或文件名无效。请检查名称、素材和轨道，再重试。")
    except Exception as exc:
        if device_ui.device_error(exc):
            return reply(error=device_ui.NOT_READY)
        return reply(error="操作失败，请检查素材是否完整、磁盘空间和目录权限。")


def _snap_edl_to_bounds(edl, bounds, dur, fps):
    """把 EDL 边界吸附到最近的合法边界点（保留帧时间点 + 片尾）。"""
    def nearest(p):
        return min(bounds, key=lambda x: abs(x - p))

    out = []
    for c in edl:
        s, e = nearest(c["start"]), nearest(c["end"])
        if e - s < 1 / fps:  # 吸附后重叠/过短 → 尝试向两侧扩
            i = bounds.index(e)
            if i + 1 < len(bounds):
                e = bounds[i + 1]
            else:
                j = bounds.index(s)
                if j > 0:
                    s = bounds[j - 1]
        if e - s < 1 / fps:
            continue
        if SCENE_LAB and (c['start'], c['end']) != (round(s, 3), round(e, 3)):
            c = _range_clip(round(s, 3), round(e, 3), c)
        else:
            c = dict(c)
        c["start"], c["end"] = round(s, 3), round(e, 3)
        out.append(c)
    return T._sanitize_edl(out, dur) if out else []


def on_kf_edit(text, state):
    """关键帧删除桥接：校验保留帧列表，重算分段边界并把 EDL 边界
    吸附到最近保留帧（保证时间码仍落在合法边界）。"""
    task = _cur_task(state)
    if not task or _busy(task):
        # 空态也要给足 4 个输出的 no-op，否则 gradio 报输出数不匹配
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "clip_info": gr.update()}
    dur = task.get("duration") or 0.0
    fps = task.get("fps") or 25.0
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            if not _matches_track(task, payload):
                return {"tl_state": gr.update(), "tl_html": gr.update()}
            payload = payload.get("kf")
        pts = [float(x) for x in payload]
    except (TypeError, json.JSONDecodeError, ValueError):
        return {"clip_info": gr.update(value="⚠️ 关键帧数据无效，已忽略",
                                       visible=True)}
    pts = sorted(p for p in {round(p, 3) for p in pts} if 0 <= p <= dur)
    if len(pts) < 2:
        return {"clip_info": gr.update(
            value="⚠️ 关键帧至少保留 2 个，已忽略本次删除", visible=True)}
    state = _edit_state(state)
    task = dict(task)
    task["kept_pts"] = pts
    # 关键帧是源视频轨的全局数据；吸附只作用于激活剪辑轨的切片
    act = _active(task)
    if act["kind"] == "edit":
        tracks = [dict(t) for t in task["tracks"]]
        for t in tracks:
            if t["id"] == act["id"]:
                t["clips"] = _snap_edl_to_bounds(t["clips"], pts + [dur],
                                                 dur, fps)
        task["tracks"] = tracks
    state = _replace_task(state, task)
    tl_html, _mon = _render_task(task, state)
    act = _active(task)
    return {"tl_state": state, "tl_html": tl_html}


def _history_clips(data, duration, limit):
    """历史来自已有时间轴，不用当前 AI 片段按序号补字段、舍入或吸附边界。"""
    if not isinstance(data, list) or len(data) > limit:
        raise ValueError("非法历史长度")
    last = 0.
    for c in data:
        if not isinstance(c, dict) or not c.keys() <= Clip.__dataclass_fields__.keys():
            raise ValueError("非法切片字段")
        a, b = c["start"], c["end"]
        if (type(a) not in (float, int) or type(b) not in (float, int)
                or not last <= a < b <= duration + .001):
            raise ValueError("非法切片边界")
        if any(c.get(k) is not None and not isinstance(c[k], str)
               for k in ("title", "description", "reason", "source")):
            raise ValueError("非法切片信息")
        if (not isinstance(c.get("tags", {}), dict) or not isinstance(c.get("seg_ids", []), list)
                or not isinstance(c.get("scores", {}) or {}, dict)):
            raise ValueError("非法切片标签")
        scene_ui.check_annotations(c)
        if 'auto_lines' in c:
            from .agent.project_state import checked_line_ids
            checked_line_ids(c['auto_lines'])
        last = b
    return data


def on_tl_sync(text, state, assess_cursor=None):
    """撤销/重做合并桥：单次事件同时更新 edl + kept_pts 并只渲染一次，
    消除 pushEdl/pushKf 两个 change 响应的竞态。"""
    task = _cur_task(state)
    if not task or _busy(task):
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "clip_info": gr.update(), "render_btn": gr.update()}
    dur = task.get("duration") or 0.0
    act = _active(task)
    try:
        payload = json.loads(text)
        if not isinstance(payload, dict) or not _matches_track(task, payload, assess_cursor):
            return {"tl_state": gr.update(), "tl_html": gr.update()}
        new_edl = _history_clips(payload["edl"], dur, max(500, act.get("history_limit", 0)))
        pts = payload.get("kf", task.get("kept_pts") or [])
        if not isinstance(pts, list) or not all(type(p) in (int, float) and math.isfinite(p)
                                               and 0 <= p <= dur + .001 for p in pts):
            raise ValueError("非法关键帧")
    except (KeyError, TypeError, ValueError, OverflowError):
        return {"tl_state": gr.skip(), "tl_html": gr.skip(),
                "clip_info": gr.update(value="⚠️ 撤销数据无效，已忽略", visible=True)}
    state = _edit_state(state)
    task = dict(task, kept_pts=pts)
    if act["kind"] == "edit":
        tracks = [dict(t) for t in task["tracks"]]
        for t in tracks:
            if t["id"] == act["id"]:
                t["clips"] = new_edl
                _set_selection(t, payload)
        task["tracks"] = tracks
        # 仅撤销/重做描述和评分不改变媒体，不能让已有成片失效。
        if task.get("compilation") and (len(new_edl) != len(act["clips"]) or any(
                (a["start"], a["end"]) != (b["start"], b["end"])
                for a, b in zip(new_edl, act["clips"]))):
            task["compilation"] = None
    _mark_track_write(payload, assess_cursor)
    state = _replace_task(state, task)
    tl_html, _mon = _render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "clip_info": _selected_info(task),
            **_btns_upd(state)}


def on_tl_edit(text, state, assess_cursor=None):
    """时间轴编辑桥接：校验 → 写入激活剪辑轨（源视频轨上首个切片
    自动新增剪辑轨并激活）→ 规范化重渲染 + 同步 EDL 表。
    同一任务内的建片、改片都不换媒体；不向 Gradio 回写监视器，否则会重建 video。"""
    task = _cur_task(state)
    if not task or _busy(task):
        return {"tl_state": gr.update(), "tl_html": gr.update(),
                "clip_info": gr.update(), "track_sel": gr.update(),
                "render_btn": gr.update(), "export_btn": gr.update()}
    dur = task.get("duration") or 0.0
    act = _active(task)
    # 新桥携带选择和目标，旧版列表格式仍经同一套 EDL 校验。
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, dict):
        if not _matches_track(task, payload, assess_cursor):
            return {"tl_state": gr.update(), "tl_html": gr.update()}
        text = json.dumps(payload.get("edl"), ensure_ascii=False)
    else:
        payload = {}
    new = _sanitize_user_edl(text, dur, act["clips"])
    if new is None:
        return {"clip_info": "⚠️ 时间轴数据无效，已忽略本次编辑",
                "tl_state": state, "render_btn": gr.update(),
                "export_btn": gr.update()}

    # 新增切片场景（新 edl 比旧的长）：sel 指向新增切片下标，
    # 重渲染即带选中态 + 右栏信息卡直接显示（不再依赖前端 pushIdx 竞态）
    sel_new = -1
    if len(new) > len(act["clips"]):
        old_keys = {(c["start"], c["end"]) for c in act["clips"]}
        for j, c in enumerate(new):
            if (c["start"], c["end"]) not in old_keys:
                sel_new = j
                break
    state = _edit_state(state)
    task = dict(task)
    tracks = [dict(t) for t in task["tracks"]]
    if act["kind"] == "source":
        # 源（默认）轨只读：空写入忽略；首个切片 → 自动新增剪辑轨（统一接口）
        if not new:
            return {"tl_state": gr.update(), "tl_html": gr.update(),
                    "clip_info": gr.update(), "track_sel": gr.update(),
                    "render_btn": gr.update(), "export_btn": gr.update()}
        new_track = _new_edit_track(task, new)
        _set_selection(new_track, {"sel": sel_new, **payload})
        tracks.append(new_track)
        task.update({"tracks": tracks,
                     "active_track": tracks[-1]["id"]})
        state = _replace_task(state, task)
        tl_html, _ = _render_task(task, state)
        return {"tl_state": state, "tl_html": tl_html,
                "track_sel": _tracksel_upd(task),
                "clip_info": _selected_info(task),
                "undo_push": _edl_undo_msg(task, []), **_btns_upd(state)}
    for t in tracks:
        if t["id"] == act["id"]:
            t["undo_stack"] = t.get("undo_stack", [])[-49:] + [
                json.dumps(t["clips"], ensure_ascii=False)]
            t["clips"] = new
            _set_selection(t, {"sel": sel_new, **payload})
    task["tracks"] = tracks
    # 用户改了剪辑轨 EDL → 旧 compilation 已过期（内容与切片不再对应），
    # 清除后 _render_task 回预览模式（build53 seek 自由修复的一部分）
    if task.get("compilation"):
        task["compilation"] = None
    _mark_track_write(payload, assess_cursor)
    state = _replace_task(state, task)
    tl_html, _ = _render_task(task, state)
    return {"tl_state": state, "tl_html": tl_html,
            "clip_info": _selected_info(task), **_btns_upd(state)}


def render_edited(state):
    """渲染入口：按下先置按钮为「渲染中…」禁连点，结束恢复文案；
    可用态由 impl 按结果状态精确给（finally 不动 interactive，防错态）。"""
    if _busy(_cur_task(state)):
        yield {"render_btn": gr.skip()}
        return
    try:
        yield from _render_edited_impl(state)
    except accel.DeviceError:
        yield {"log": "❌ " + device_ui.NOT_READY, "agent_prog": "", **_btns_upd(state)}
    yield {"render_btn": gr.update(value=_RENDER_LABEL)}


def _render_edited_impl(state):
    """🎬 渲染 = 新开并行剪辑任务（标签页机制）：
    用当前激活剪辑轨的 EDL 从源视频出片 → 旧 Task 原样保留在它的标签页，
    新 Task 的视频源 = 成片，监视器切换为成片，可切回旧标签继续剪。"""
    task = _cur_task(state)
    act = _active(task) if task else None
    if not act or act["kind"] != "edit" or not act["clips"]:
        yield {"log": "⚠️ " + scene_ui.PREP_REQUIRED, "agent_prog": ""}
        return
    edl = act["clips"]
    run_dir = task.get("run_dir") or os.path.join(
        RUNS_DIR, f"m_{datetime.now():%Y%m%d_%H%M%S}")
    cancel = _job_register(None)  # 独立渲染也在首次 yield 前冻结设备。
    yield {"render_btn": gr.update(value="⏳ 正在生成…", interactive=False)}
    yield {"log": f"正在合成视频 · {len(edl)} 段", "agent_prog": _prog_html(None, "正在生成成片…")}
    try:
        if SCENE_LAB or any(scene_ui.annotated(c) for c in edl):
            run_dir = tempfile.mkdtemp(dir=RUNS_DIR, prefix="scene-render-")
            r = {"compilation": os.path.join(run_dir, "compilation.mp4"), "clips": []}
            _render_track(task["video_path"], edl, r["compilation"], cancel)
        else:
            r = T.render_clips(task["video_path"], edl,
                               os.path.join(run_dir, "clips"), cancel_event=cancel)
        T.export_edl(edl, os.path.join(run_dir, "edl.json"))
    except InterruptedError:
        yield {"log": "已取消生成成片。", "agent_prog": "", **_btns_upd(state)}
        return
    except Exception as e:
        message = device_ui.device_message(e) or "成片生成失败，请检查视频和切片范围。"
        yield {"log": "❌ " + message, "agent_prog": _prog_html(0, "成片生成失败"),
               **_btns_upd(state)}   # 状态没变 → 恢复可用
        return
    comp = r["compilation"]
    # 旧 Task 记下成片/片段产物，原样保留在标签页
    state = _edit_state(state)
    old = dict(task)
    old["compilation"] = comp
    old["clips"] = r["clips"]
    state = _replace_task(state, old)
    # 新 Task：视频源 = 成片，源视频轨，监视器 = 成片
    try:
        p = T.probe_video(comp)
        dur2, fps2 = p["duration"], p["fps"] or 25.0
    except Exception:
        dur2, fps2 = task.get("duration", 0), task.get("fps", 25)
    new_id = _new_task_id(state)
    # 旧项目里的「渲染」标签保留原名，也计入编号。
    n_render = sum(1 for t in state["tasks"]
                   if str(t.get("name", "")).startswith(("成片", "渲染")))
    rname = "成片" if n_render == 0 else f"成片{n_render + 1}"
    new_task = Task(id=new_id, name=rname, video_path=comp,
                    tracks=[_source_track()], active_track="source",
                    duration=dur2, fps=fps2, kept_pts=[],
                    thumbs=_ensure_thumb_strip(comp, run_dir),
                    compilation=None, run_dir=run_dir, clips=[]).to_dict()
    state["tasks"].append(new_task)
    state["active_task"] = new_task["id"]
    tl_html, mon = _render_task(new_task, state)
    yield {"monitor": comp,
           "tl_state": state,
           "tl_html": tl_html,
           "track_sel": _tracksel_upd(new_task),
           "task_tabs": _task_tabs_html(state),
           **_btns_upd(state),   # 新 Task 是源轨 → 禁用
           "agent_prog": _prog_html(1, "成片已生成"),
           "log": f"成片已生成 · {len(edl)} 个切片 · {dur2:.2f} 秒 · 已打开「{rname}」" + device_ui.usage(cancel),
           "clip_info": _clip_info_reset()}


_SRC_LABEL = {"preprocess": "预切片", "ai": "AI", "manual": "手动", "scene": "场景高光"}


def _merged_desc(c):
    """理由+描述合并为一段文本（build73 用户：两者本是一回事，分开展示
    且理由只读，改不了也进不了导出 EDL）。去重：AI 切片 description 缺省
    就是 reason 原文，相同则不重复拼。"""
    reason = str(c.get("reason") or "").strip()
    desc = str(c.get("description") or "").strip()
    if c.get('source') == 'preprocess':
        # 打开旧工程或撤销后，不等后台测量就让信息卡和 EDL 使用同一份干净文本。
        reason = _without_fixed_line(reason, c.get('physical')).strip()
        desc = _without_fixed_line(desc, c.get('physical')).strip()
    if reason and desc and reason != desc:
        return reason + "\n" + desc
    return desc or reason


_DIM_LABELS = {"event": "事件", "emotion": "情绪", "visual": "画面", "completeness": "完整性"}


def _select_rows(fields, values, *, score=False):
    """每行两对键值。选项只取程序词表，不插入用户或模型原文。"""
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


def _clip_info_html(c, sel=-1, task_id="", track_id="", task=None):
    """按片段元数据选用场景五档或旧四维表；只舍入显示时间，不改原始剪点。"""
    from html import escape
    src = _SRC_LABEL.get(c.get("source"), c.get("source") or "—")
    head = f"#{sel + 1}" if sel >= 0 else str(c.get("title", "片段"))
    start, end = c["start"], c["end"]
    tags = _clip_tags(c)
    clock = _scene_card(c)
    header = scene_ui.header(c, head, str(src), clock=clock)
    bounds = frame_tools.clip_bounds(task, [c])
    if bounds is not None:
        # 只替换显示范围，片长仍按剪点计算，卡片编辑身份也保留原始剪点。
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


def on_tl_click(idx, state):
    """点击时间轴片段块：记录选中态，信息面板 + EDL 只显示选中那条；
    idx=-1（取消选中/选中关键帧）时全部隐藏。seek 由前端 JS 完成。
    注意：不要把 tl_idx 放进 outputs 复位——gradio 把 -1 写回组件会再次
    触发 change（[idx] 之后又自动发一个 [-1] 请求把显示清掉）。"""
    task = _cur_task(state)
    if not task:
        return {"tl_state": gr.update(), "clip_info": gr.update()}
    try:
        payload = json.loads(idx) if isinstance(idx, str) else idx
        if not isinstance(payload, dict):
            payload = {"idx": payload}
        i = int(payload["idx"])
    except (TypeError, ValueError, KeyError):
        return {"tl_state": gr.update(), "clip_info": gr.update()}
    if not _matches_track(task, payload):
        return {"tl_state": gr.update(), "clip_info": gr.update()}
    if i == -99:   # 前端警告桥：添加切片无空隙（不改选中态）
        return {"tl_state": gr.update(),
                "clip_info": gr.update(value="⚠️ 当前位置已被切片占满",
                                       visible=True)}
    state = _edit_state(state)
    task = dict(task)
    task["tracks"] = [dict(t) for t in task["tracks"]]
    _set_selection(_active(task), {**payload, "sel": i})
    return {"tl_state": _replace_task(state, task), "clip_info": _selected_info(task)}


# （NLE_CSS 见 nle_assets.py）


def _todo_md(todos):
    """待办压成一行（build68 用户反馈多行列表埋在长日志里看不到进度）：
    ✅ 完成 🔄 进行中 ⬜ 待做，每个 todo 事件实时刷新。"""
    return "待办：" + "  ".join(
        f"{TODO_ICON.get(t['status'], '⬜')}{t['label']}" for t in todos)


def _clip_items(clips, edl):
    """底部片段画廊项：每项加 caption（标题+时间段）。"""
    items = []
    for i, c in enumerate(clips):
        if i < len(edl):
            e = edl[i]
            items.append((c, f"{e['title']}（{e['start']}s - {e['end']}s）"))
        else:
            items.append(c)
    return items


def _prog_html(frac, text):
    """非可视信箱。时间轴重建后仍能恢复当前阶段，不从旧日志猜进度。"""
    pct = "" if frac is None else max(0, min(100, round(frac * 100)))
    return f"<span class='ag-prog-txt' data-percent='{pct}'>{html.escape(str(text))}</span>"


def _prog_text(ev):
    eta = ev.get("eta_s", 0)
    mm, ss = divmod(max(0, int(eta)), 60)
    eta_txt = f"预计剩余 {mm:02d}:{ss:02d}" if eta > 0 else "即将完成"
    return (f"{ev.get('stage', '')} {ev.get('done', 0)}/{ev.get('total', 0)}"
            f" · {eta_txt}")


def _fmt_event(ev):
    """把结构化事件转成一行日志。"""
    t = ev.get("type")
    if t == "progress":
        return _prog_text(ev)
    if t == "tool_call":
        return f"🔧 调用 {ev['tool']}({ev['args']})"
    if t == "tool_result":
        return f"   ↳ {ev['tool']} 完成（{ev['duration']}s）：{ev['result']}"
    if t == "llm":
        return f"🧠 LLM 第{ev['iter']}轮 → 工具: {ev['tool_calls'] or '无'}"
    if t == "todo":
        return None
    if t == "thought":
        return None
    if t == "status":
        return f"▶️ {ev.get('message') or ev.get('state')} (run {ev.get('run_id', '')})"
    if t == "awaiting_confirmation":
        return "⏸️ 已选片，待确认"
    if t == "done":
        return "✅ 处理完成"
    if t == "error":
        return f"❌ 错误：{ev['message']}"
    return str(ev)


def _run_simple_route(key, video, params, log_lines, progress=None,
                      kept_pts=None, frames_dir=None, tl_state=None,
                      start_task_id=None, target_track_id=None, cancel_event=None):
    """跑 A/B/C 路线：runner 放后台线程，主生成器轮询事件队列 + 进度，
    gr.Progress 按『处理片段/帧数』单调推进（不阻塞 UI 推送）。
    结果切片写回当前 Task 的激活剪辑轨（源轨激活时自动新建剪辑轨）。"""
    cancel_event = T._render_event(cancel_event)
    runner = ROUTE_CLASSES[key]()
    todos = "⬜ 等待开始"
    base = {"agent_state": None}
    state = {"frac": 0.0, "desc": ""}
    t_start = time.time()
    q = queue.Queue()
    sentinel = object()

    def cb(f, d=""):
        state["frac"], state["desc"] = f, d

    def prog_now(final=False):
        # build82：B/C 路线按已完成比例外推剩余时间（线性 ETA）
        if final:
            return _prog_html(1.0, "✅ 完成")
        frac = state["frac"] or 0.0
        if frac <= 0.01:
            return _prog_html(0, state["desc"] or "准备中…")
        eta = int((time.time() - t_start) * (1 - frac) / frac)
        mm, ss = divmod(eta, 60)
        return _prog_html(frac, f"{state['desc']} · 预计剩余 {mm:02d}:{ss:02d}")

    def work():
        try:
            for ev in runner.run(video, progress_cb=cb, cancel_event=cancel_event, **params):
                q.put(ev)
        except Exception as e:
            q.put({"type": "error", "message": str(e)})
        finally:
            q.put(sentinel)

    threading.Thread(target=work, daemon=True).start()
    yield {**base,
           "log": "\n".join(log_lines + [f"🚀 启动路线 {key.upper()}…"]),
           "todos": todos}
    while True:
        try:
            ev = q.get(timeout=0.25)
        except queue.Empty:
            if progress is not None:  # 注意：gr.Progress 空 iterables 时是 falsy，不能用 if progress:
                progress(state["frac"], state["desc"])
            # 心跳 yield：gradio 的 progress 更新要跟随 yield 才推送到浏览器，
            # 空窗期只调 progress() 不 yield 是收不到的
            yield {**base, "log": "\n".join(log_lines), "todos": todos,
                   "agent_prog": prog_now()}
            continue
        if ev is sentinel:
            break
        if progress is not None:
            progress(state["frac"], state["desc"])
        if ev["type"] == "todo":
            todos = _todo_md(ev["todos"])
        else:
            line = _fmt_event(ev)
            if line:
                log_lines.append(line)
        if ev["type"] == "done":
            edl = runner.ctx.get("edl", [])
            src = runner.ctx.get("render_video") or runner.ctx["video_path"]
            if progress is not None:
                progress(1.0, "完成")
            # AI 产出切片 → 写回剪辑轨（源轨激活时自动新建，统一接口）。
            # start_task_id=发起标签锁（build66 反劫持）：落点≠当前激活时
            # 结果照落发起标签，但不写监视器、不抢视图，日志注明去向
            landing_active = (not start_task_id or not tl_state
                              or tl_state.get("active_task") == start_task_id)
            if not landing_active:
                tname = next((t.get("name") for t in tl_state["tasks"]
                              if t.get("id") == start_task_id), None)
                if tname:
                    log_lines.append(f"切片已写入「{tname}」")
                else:
                    start_task_id = None   # 发起标签中途被删 → 落当前
                    target_track_id = None
            tl_done = _tl_update(edl, ev["clips"], src, runner.run_dir,
                                 kept_pts=kept_pts,
                                 compilation=ev["compilation"],
                                 frames_dir=frames_dir,
                                 state=tl_state,
                                 target_task_id=start_task_id,
                                 target_track_id=target_track_id)
            out_done = {**base, "log": "\n".join(log_lines), "todos": todos,
                        "agent_prog": prog_now(final=True),
                        **_btns_upd(tl_done["tl_state"]),
                        **tl_done}
            # build69：高级处理不是渲染，完成不切换监视器视频源
            # （切到合集后时间码与时间轴对不上，出现「只能点切片、
            # 时间轴其他地方点了没反应」）；合集经 task.compilation
            # 存好，渲染流程/下载另走
            yield out_done
            return
        yield {**base, "log": "\n".join(log_lines), "todos": todos,
               "agent_prog": prog_now()}


def _repeat_value(value):
    # 新增的剔除项只接受有效的数值；旧配置缺项、损坏或误填布尔值时保持关闭。
    return float(value) if type(value) in (int, float) and 0 <= value <= 1 else 0.0


_MERGE_DEFAULT = PREP_DEFAULTS["merge_threshold"]
_MERGE_ENCODERS = [("极速 · MobileNet", "mobilenet"), ("精细 · ViCLIP", "viclip")]
# 完整版四种切法共用精细合并；不改便携版和底层 Python API 的轻量默认值。
_MERGE_ENCODER_DEFAULT = PREP_DEFAULTS["merge_encoder"] if _PORTABLE else "viclip"
_MERGE_LABELS = {key: label for label, key in _MERGE_ENCODERS}


def _saved_merge_enabled(settings):
    # 旧配置把“不合并”存在模型字段；读取时拆开，不把 none 填进两项单选框。
    enabled = settings.get("merge_enabled")
    return enabled if type(enabled) is bool else settings.get("merge_encoder") != "none"


def _saved_merge_encoder(settings):
    # 只在加载旧配置时恢复默认。用户主动提交的无效模型不得静默改跑另一种。
    value = settings.get("merge_encoder")
    return value if isinstance(value, str) and value in _MERGE_LABELS else _MERGE_ENCODER_DEFAULT


def _validate_merge_encoder(value):
    if not isinstance(value, str) or (value != "none" and value not in _MERGE_LABELS):
        raise ValueError("合并模型无效，请在「预处理」中选择 MobileNet、ViCLIP 或关闭合并")
    return value


def _merge_value(value):
    # 0 是有效的余弦阈值，不代表关闭。旧设置和损坏值使用预处理的默认值。
    return float(value) if type(value) in (int, float) and 0 <= value <= 1 else _MERGE_DEFAULT


def _prep_target_value(value):
    if type(value) in (int, float) and 0 <= value <= 9999 and int(value) == value:
        return int(value)
    return None


def _saved_prep_target(settings):
    # 旧配置的 target_clips 是高级处理的片数，不能拿来控制预处理。
    value = _prep_target_value(settings.get("prep_target_clips"))
    return 0 if value is None else value


def _select_merge_enabled(enabled, encoder):
    if type(enabled) is not bool or not _valid_prep("merge_encoder", encoder):
        return gr.skip()
    # 一次写入开关与当前模型，首次开启旧配置时也会把 none 迁移为有效选择。
    _save_settings({"merge_enabled": enabled, "merge_encoder": encoder})
    # 只更新显隐和可用性，保留最短时长、数量及相似度。
    return gr.update(visible=enabled), gr.update(visible=enabled), gr.update(interactive=enabled)


def _select_prep_target(value):
    count = _prep_target_value(value)
    if count is None:  # 输入中短暂清空，不覆盖上次有效设置。
        return gr.skip()
    _save_setting("prep_target_clips", count)
    return gr.update(interactive=count == 0)


def run_preprocess(video, strategy, scene_sens, smart_th, min_clip_d, max_clip_d,
                   use_black, black_th, use_freeze, freeze_d,
                   use_blur, blur_th, use_motion, motion_sensitivity, tl_state=None,
                   repeat_strength=0.0, merge_threshold=_MERGE_DEFAULT,
                   merge_encoder=_MERGE_ENCODER_DEFAULT, target_clips=0, merge_enabled=True,
                   progress=gr.Progress(), request: gr.Request = None):
    """预处理入口：按下先置按钮为「处理中…」禁连点，结束（含失败）恢复。
    build67：预处理期间「开始运行」（高级处理）同步禁用，结束恢复。
    build68：渲染/导出同步禁用；恢复时按轨道实际状态（_btns_upd），
    避免失败路径把导出误点亮。"""
    if callable(merge_enabled) or merge_enabled is None:  # 旧调用在目标数后按位置传 progress、request
        if isinstance(progress, gr.Request):
            request = progress
        progress, merge_enabled = merge_enabled, True
    yield from _run_preprocess_impl(
        video, strategy, scene_sens, smart_th, min_clip_d, max_clip_d,
        use_black, black_th, use_freeze, freeze_d,
        use_blur, blur_th, use_motion, motion_sensitivity, tl_state,
        repeat_strength=repeat_strength, merge_threshold=merge_threshold,
        merge_encoder=merge_encoder, target_clips=target_clips, merge_enabled=merge_enabled,
        progress=progress, public=True, request=request)


def prune_runs(keep=10):
    """runs/ 自动清理（build69 用户要求）：只保留最新 keep 个 run 目录，
    其余整目录删除（视频片段/合集/抽帧都在里面）。thumb_cache（上传即
    生成的稀疏缩略图缓存，跨 run 复用）与 preprocess_latest（预处理
    固定产物目录）豁免。启动时调用一次。"""
    try:
        exempt = {"thumb_cache", "preprocess_latest"}
        dirs = [d for d in glob.glob(os.path.join(RUNS_DIR, "*"))
                if os.path.isdir(d) and os.path.basename(d) not in exempt]
        dirs.sort(key=os.path.getmtime, reverse=True)
        for d in dirs[keep:]:
            shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass


# 项目级任务注册表（build69：项目关闭时杀掉其后台处理）：
# task_id -> threading.Event（置位=取消）。预处理/Agent 开跑注册，
# 结束摘除；删项目时置位，后台在下一个进度点/步骤边界自行终止。
_TASK_JOBS = {}
_job_lock = threading.RLock()


def _retire_source(state):
    """同次上传的浅拷贝共享一个标记。仅注销本会话旧树拥有的作业。"""
    if state is None:
        return
    with _job_lock:
        source = state.setdefault("_source", {})
        source["expired"] = True
        for task in state.get("tasks", []):
            ev = _TASK_JOBS.get(task["id"])
            if ev is not None and ev.source is source:
                ev.set()
                _job_finish(task["id"])


def _job_register(task_id, source=None):
    with _job_lock:
        if task_id and (task_id in _TASK_JOBS or (source and source.get("expired"))):
            return None  # 重复请求不能替换正在运行的取消事件
        ev = threading.Event()
        accel.bind(ev)  # 锁定本次选择，后续设置仅对新任务生效。
        ev.source = source
        if task_id:
            _TASK_JOBS[task_id] = ev
        return ev


def _job_finish(task_id):
    with _job_lock:
        ev = _TASK_JOBS.pop(task_id, None)
        if ev is not None and hasattr(ev, 'ensure_model'):
            # Agent 可能留在旧入口的 State 中；授权、消息队列与工作区引用只属于本次点击。
            del ev.ensure_model, ev.model_events, ev.model_pending


def _model_session(request):
    session = getattr(request, 'session_hash', None)
    if type(session) is str and session.strip() and _local_editor(request):
        return session


def _local_stamp(path):
    if isinstance(path, str) and '://' not in path and not path.replace('\\', '/').startswith('//'):
        try:
            if os.path.isfile(path):
                return scene_ui._stamp(path)
        except OSError:
            pass
    return None


def _bind_models(cancel, session, current):
    """只向已核对的任务注入补齐能力；不把请求对象或权限存入项目。"""
    events = queue.Queue()
    pending = threading.Event()

    def ensure(key):
        if cancel.is_set() or not current():
            raise InterruptedError
        downloading = False

        def report(fraction, text, milestone):
            nonlocal downloading
            if milestone and fraction is not None and '下载' in text:
                downloading = True
            events.put(('model', (fraction, text, milestone)))

        pending.set()
        try:
            from . import model_fetch
            error = model_fetch.ensure(key, cancel, report, session=session)
        except (InterruptedError, accel.DeviceError):
            raise
        except Exception as exc:
            if device_ui.device_error(exc):
                raise accel.DeviceError from None
            name = {'wemm': 'WeMM', 'mobile': 'MobileNet', 'viclip': 'ViCLIP'}[key]
            error = f'{name} 准备失败，请在「设置 → 通用 → 本地模型」检查。'
        finally:
            # 网络线程可能在取消后的下一次读超时才回报终态。先入队，再结束等待。
            pending.clear()
        if cancel.is_set() or not current():
            raise InterruptedError
        if error:
            # 等待运行库、其他任务占用或取消都不应误导用户去下载权重。
            if (downloading or ('下载失败' in error and '运行库' not in error)) and '手动下载' not in error:
                error += ' 手动下载：设置 → 通用 → 本地模型。'
            raise ModelPreparationError(error)

    cancel.model_events = events
    cancel.model_pending = pending
    cancel.ensure_model = ensure


def _cancel_drained(cancel, events):
    """取消后仍收完正在下载的里程碑，但不再提交轨道或推进推理。"""
    pending = getattr(cancel, 'model_pending', None)
    return cancel.is_set() and (pending is None or not pending.is_set()) and events.empty()


def _model_update(value, logs, progress=None, *, log_key='log'):
    fraction, text, milestone = value
    # 下载器也会在文案末尾给出整数百分比，时间轴自己绘制，避免重复和提前显示 100%。
    label = re.sub(r'\s*·\s*\d+%$', '', text) if fraction is not None else text
    if progress is not None:
        progress(fraction, label)
    live = None if fraction is None else int(fraction * 100) / 100
    update = {'agent_prog': _prog_html(live, label)}
    if milestone and (not logs or text != logs[-1]):
        logs.append(text)
        update[log_key] = '\n'.join(logs)
    return update


def _wemm_issue(cancel):
    if ensure := getattr(cancel, 'ensure_model', None):
        try:
            ensure('wemm')
        except ModelPreparationError as exc:
            return f'{exc} 已保留原轨道，不会自动转云。'
    if cancel.is_set():
        raise InterruptedError
    return native_ai_issue('wemm')


def _job_log(stages, message):
    # 安装器会同时上报失败里程碑和相同的错误回执，终态只保留一次原因。
    if stages and stages[-1] in message:
        stages = stages[:-1]
    return '\n'.join([*stages, message])


def _legacy_wemm_issue(cancel, logs, progress):
    # 旧 Agent 在主生成器内构造，先异步完成补齐，不能阻塞页面或提前构造推理器。
    events = getattr(cancel, 'model_events', None)
    if events is None:
        return _wemm_issue(cancel)

    def check():
        try:
            issue = _wemm_issue(cancel)
        except InterruptedError:
            issue = '已取消，未修改轨道。'
        except Exception as exc:
            issue = device_ui.device_message(exc) or 'WeMM 检查失败，未修改轨道。'
        events.put(('done', issue))

    threading.Thread(target=check, daemon=True).start()
    while True:
        try:
            kind, value = events.get(timeout=.25)
        except queue.Empty:
            if _cancel_drained(cancel, events):
                return '已取消，未修改轨道。'
            yield {'log': gr.skip()}
            continue
        if kind == 'done':
            return '已取消，未修改轨道。' if cancel.is_set() else value
        yield _model_update(value, logs, progress)


def _busy(task):
    return bool(task and task["id"] in _TASK_JOBS)


_SCENE_TIME_WARNING = ("⚠️ 无法核对原片或剪点，已保留原轨道和撤销历史。"
                       "请用原片新建项目再预处理。")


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
    # 浏览器双栈不随回调上传。即使编辑轨已清空或删除，高水位仍说明可能有历史。
    prior = task.get('_scene_timing')
    # 从未加钉的源轨没有 frame_pins；删至空表时，撤销或重做仍可能引用原帧。
    if not (prior or task.get('track_seq') or task.get('kept_pts') or 'frame_pins' in task or any(
            t['kind'] != 'source' or t['clips'] or t.get('undo_stack') or t.get('history_limit')
            for t in task['tracks'])):
        return True
    if task['duration'] != media['duration'] or task['fps'] != media['fps']:
        return False
    if prior:
        return prior == timing  # 精确比较原片保留区间、接缝及尾点，不比较净片内部切点。
    return (timing['orig_duration'] == timing['clean_duration'] == timing['end'] == task['duration']
            and timing['good_intervals'] == [[0, task['duration']]])


def _job_stream(tl_state, public, button, worker, *args, progress, error_context="", request=None):
    """首个 yield 前锁定源、项目、轨道和输入；结束时只释放自己的作业。"""
    task = _cur_task(tl_state)
    track = _active(task) if task else None
    start_task_id = task["id"] if task else None
    start_track_id = track["id"] if track else None
    source = tl_state.setdefault("_source", {}) if tl_state is not None else {}
    # Gradio 排队时文件输入可能已捕获，State 却在出队时才解析到新视频。
    video = args[0]
    if isinstance(video, dict):
        video = video.get("path") or video.get("name")
    wrong_video = source.get("video") and video not in (source["video"], (task or {}).get("video_path"))
    if source.get("expired") or (public and video and (not task or wrong_video)):
        yield {button: gr.skip()}
        return
    prep = button == "p_run"
    log_key = "p_log" if prep else "log"
    session = _model_session(request) if public else None
    if (SCENE_LAB or session) and (not task or tl_state.get("active_task") != start_task_id
                                  or task.get("active_track") != start_track_id or not task.get("video_path")):
        yield {log_key: "⚠️ 请先导入视频", "agent_prog": ""}
        return
    if session:
        workspace_video = task['video_path']
        stamp = _local_stamp(workspace_video)
        if stamp is None or (video and video not in (workspace_video, source.get('video'))):
            yield {log_key: '⚠️ 当前素材不可用，请重新载入视频。', 'agent_prog': ''}
            return
    if SCENE_LAB and prep:
        basis = _scene_basis(task)
        if not basis or (session and (basis[1] is None or _local_stamp(basis[0]) != basis[1])):
            yield {log_key: _SCENE_TIME_WARNING, 'agent_prog': ''}
            return
    elif session and prep:
        input_stamp = _local_stamp(video)
        if input_stamp is None:
            yield {log_key: '⚠️ 请先载入本地视频。', 'agent_prog': ''}
            return
    try:
        cancel_ev = _job_register(start_task_id, source)
    except accel.DeviceError:
        yield {log_key: "⚠️ " + device_ui.NOT_READY}
        return
    if cancel_ev is None:
        yield {log_key: gr.skip() if source.get("expired") else "⚠️ 当前项目正在处理"}
        return
    latest = tl_state
    last_log = ''
    try:
        kwargs = dict(tl_state=tl_state, progress=progress, cancel_ev=cancel_ev,
                      start_task_id=start_task_id, start_track_id=start_track_id)
        if SCENE_LAB:
            if prep:
                # 原始上传组件跨标签共用；重跑只能用本标签的输入，不能用别的标签的净片。
                kwargs["start_video"] = task["video_path"]
                cancel_ev.scene_basis = basis
                cancel_ev.verify_clean = bool(task.get('_scene_timing') and not task.get('_scene_prep'))
                args = (basis[0], *args[1:])
            else:
                # 所选轨是唯一候选集。仅当原预处理测量逐项吻合时免重复解码。
                selected = scene_ui.selected_snapshot(task, track, note_of=_user_note)
                prepared = task.get("_scene_prep")
                if selected and scene_ui.matches(task, track, prepared):
                    prepared = copy.deepcopy(prepared)
                    prepared['clips'] = [dict(c, physical=dict(ref['physical'])) for c, ref in
                                         zip(selected['clips'], prepared['clips'], strict=True)]
                    cancel_ev.track_notes = selected['notes']
                    kwargs['scene_prep'] = prepared
                else:
                    kwargs['scene_prep'] = selected
        if not prep:
            # D/E/F 读取的片段也必须来自发起轨，不能在首次 yield 后重新找激活轨。
            kwargs["task_video"] = (task or {}).get("video_path")
            kwargs["segments"] = [
                {k: c.get(k, "") for k in ("start", "end", "title")}
                for c in (track or {}).get("clips", [])]
        if session:
            if not prep and not SCENE_LAB:
                selected = scene_ui.selected_snapshot(task, track)
            if not prep and not selected:
                yield {log_key: scene_ui.PREP_REQUIRED, 'agent_prog': ''}
                return

            def current():
                live = next((t for t in tl_state['tasks'] if t['id'] == start_task_id), None)
                if (not live or _TASK_JOBS.get(start_task_id) is not cancel_ev or source.get('expired')
                        or tl_state.get('_source') is not source or live.get('active_track') != start_track_id
                        or live.get('video_path') != workspace_video or _local_stamp(workspace_video) != stamp):
                    return False
                if prep:
                    return _scene_basis(live) == basis if SCENE_LAB else _local_stamp(video) == input_stamp
                return scene_ui.manual_current(live, _active(live), selected)

            _bind_models(cancel_ev, session, current)
        if public:
            other = "start_btn" if prep else "p_run"
            yield {button: gr.update(value="⏳ 处理中…", interactive=False),
                   other: gr.update(value="开始运行" if prep else "开始预处理", interactive=False),
                   **_btns_upd(None)}
        if not cancel_ev.is_set():
            state_key = globals()["tl_state"] if prep else "tl_state"
            for update in worker(*args, **kwargs):
                if source.get("expired"):
                    break  # 旧视频的心跳、错误和结果都不能再写回。
                if isinstance(update.get(log_key), str):
                    last_log = update[log_key]
                if state_key in update:
                    if cancel_ev.is_set():
                        break  # 项目已关闭，不能将迟到结果写到另一个项目
                    latest = update[state_key]
                    if tl_state and (source.get("uploading") or any(
                            _busy(t) and t["id"] != start_task_id for t in tl_state["tasks"])):
                        # 上传补图或另一个项目也在运行，保留它所持有的外壳。
                        tl_state.update(latest)
                        update[state_key] = latest = tl_state
                yield update
                if source.get("expired"):
                    break  # 在 yield 期间换源，不能继续推进尚未启动的 worker。
    except Exception as exc:
        if not public:
            raise
        if not source.get("expired"):
            message = '❌ 预处理失败，未修改轨道。' if SCENE_LAB and prep else f"❌ {error_context}处理失败：{exc}"
            if device_issue := device_ui.device_message(exc):
                message = "⚠️ " + device_issue
            elif isinstance(exc, InterruptedError):
                message = '🛑 已取消，未修改轨道。'
            yield {log_key: '\n'.join(filter(None, (last_log, message)))}
    finally:
        cancel_ev.set()
        with _job_lock:
            if _TASK_JOBS.get(start_task_id) is cancel_ev:
                _job_finish(start_task_id)
    # close() 也会执行 finally，不能在那里 yield，否则会吞掉 GeneratorExit。
    if public and not source.get("expired"):
        yield {"p_run": gr.update(value="开始预处理", interactive=True),
               "start_btn": gr.update(value="开始运行", interactive=True),
               **_btns_upd(latest)}
    if public and source.get("expired"):
        # Gradio 流结束会重放末帧。直接 return 可能把旧的「处理中」再次发给新视频。
        yield {log_key: gr.skip()}


def job_cancel(task_id):
    ev = _TASK_JOBS.get(task_id)
    if ev:
        ev.set()


def _assessment_request(text, state, cursor):
    """桥只传编辑器坐标。序号由同一页面单调递增，失败和忙时的重复消息也只消费一次。"""
    try:
        data = json.loads(text)
        if not isinstance(data, dict) or set(data) != {"task_id", "track_id", "idx", "start", "end", "n"}:
            return None
        n, idx, start, end = data["n"], data["idx"], data["start"], data["end"]
        if (not all(isinstance(data[k], str) and data[k] for k in ("task_id", "track_id"))
                or type(n) is not int or not 0 < n < 2**53 or type(idx) is not int
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in (start, end))):
            return None
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None
    with _job_lock:
        if n <= cursor.get("n", 0):
            return None
        cursor["n"] = n
        task = _cur_task(state)
        if (not task or state.get("active_task") != task["id"] or not _matches_track(task, data, cursor)
                or task.get("active_track") != data["track_id"]
                or any(_busy(t) for t in state["tasks"])):
            return None
        track = _active(task)
        video = task.get("video_path")
        if (track["kind"] != "edit" or not 0 <= idx < len(track["clips"])
                or not isinstance(video, str) or not video.strip() or "://" in video
                or not 0 <= start < end <= (task.get("duration") or 0) + .001):
            return None
        clip = track["clips"][idx]
        if (clip.get("start"), clip.get("end")) != (start, end):
            return None
        before = copy.deepcopy(clip)
        ev = _job_register(task["id"], state.setdefault("_source", {}))
        if ev is None:
            return None
        ev.assessing = True
        return data, video, clip, before, ev


def _assessed_clip(clip, result):
    """确认后一次替换所有已验收的视觉分类、评分、描述。静帧不提供语音证据。"""
    scores, desc = result["scores"], result["description"]
    if (not isinstance(desc, str) or not re.search(r"[\u3400-\u9fff]", desc)
            or not isinstance(scores, dict) or set(scores) != set(DIMENSIONS)
            or not all(type(v) is int and 1 <= v <= 10 for v in scores.values())):
        raise ValueError
    total = _score_total(scores)
    if type(result.get("score")) not in (int, float) or result["score"] != total:
        raise ValueError
    raw = result.get("tags")
    if not isinstance(raw, dict) or raw.get("scene_type") not in ST.SCENE_TYPE[2].split():
        raise ValueError
    tags = {}
    for key, choices in _tag_choices(raw["scene_type"]).items():
        if key == "speech_role":
            existing = _clip_tags(clip).get(key)
            if existing:
                tags[key] = existing
            continue
        value = raw.get(key)
        if value not in choices or (key == "event_activity" and value == "讲话"):
            raise ValueError
        tags[key] = value
    updated = dict(clip, tags=_with_custom_tags(clip, tags), description=desc.strip(), reason="")
    if clip.get('physical') and (clip.get('source') == 'manual' or '【固定属性】' in _merged_desc(clip)):
        updated = _with_physical(updated, clip['physical'])
    if not _scene_card(clip):  # 单片旧四维评估不能冒充三阶段的五档评级
        updated.update(scores=dict(scores), score=total)
    return updated


def _assess_worker(messages, video, clip, options, cancel):
    # 仅后端明确标为安全的错误可见；不记录异常原文、请求或模型输出。
    try:
        from .agent.clip_assessment import AssessmentError, assess_clip
        try:
            if options.get("mode") == "local":
                device_ui.check_device(cancel, model=True)
                if options['local_model'] == WEMM and (issue := _wemm_issue(cancel)):
                    raise AssessmentError(issue)
            result = assess_clip(video, clip["start"], clip["end"], **options,
                                 cancel_event=cancel, progress=lambda s: messages.put(("progress", s)))
        except InterruptedError:
            messages.put(('error', '已取消，未修改切片。'))
            return
        except (AssessmentError, accel.DeviceError) as exc:
            detail = device_ui.device_message(exc) or str(exc)
            messages.put(("error", detail))
            return
        messages.put(("done", _assessed_clip(clip, result)))
    except Exception:
        messages.put(("error", "评估失败，请在「设置」中检查模型或稍后重试。"))


def _assessment_task(state, request):
    """选择和项目名可变，视频、轨和目标切片必须与发起时完全一致。"""
    data, video, original, before, ev = request
    tid, idx = data["task_id"], data["idx"]
    task = next((t for t in state["tasks"] if t["id"] == tid), None)
    if (not task or ev.is_set() or _TASK_JOBS.get(tid) is not ev or ev.source.get("expired")
            or state.get("_source") is not ev.source or task.get("video_path") != video
            or task.get("active_track") != data["track_id"] or not _matches_track(task, data)):
        return None
    track = _active(task)
    clips = track["clips"]
    if (track["kind"] != "edit" or idx >= len(clips) or clips[idx] is not original
            or original != before):
        return None
    return task


def _commit_assessment(state, request, replacement, cursor):
    data, _, _, before, _ = request
    tid, idx = data["task_id"], data["idx"]
    task = _assessment_task(state, request)
    stale = {"log": "⚠️ 原切片已变化，未写入评估结果"}
    if not task:
        return stale
    track = _active(task)
    clips = track["clips"]
    if replacement == before:
        cursor[tid, track["id"]] = data["n"]
        return {"log": "✅ AI 评估完成，结果未变化"}
    after, out = _clip_update(task, track, idx, replacement)
    if state.get("active_task") == tid:
        out["tl_html"] = _render_task(after, state)[0]
        out["clip_info"] = _selected_info(after)
    # 构建历史和界面也可能耗时。只提交到仍然持有同一切片的最新任务，不交还旧状态树。
    with _job_lock:
        if (_assessment_task(state, request) is not task or _active(task) is not track
                or track["clips"] is not clips):
            return stale
        cursor[tid, track["id"]] = data["n"]
        out["tl_state"] = _replace_task(state, after)
        if state.get("active_task") != tid:
            return {"tl_state": state, "undo_push": out["undo_push"]}
        changed = "分类和描述，五档评分保持不变" if _scene_card(before) else "分类、评分和描述"
        out["log"] = f"✅ 切片 #{idx + 1} AI 评估完成，已更新{changed}"
        return out


def on_clip_assess(text, state, mode, local_model, provider, model, model_owner, cursor,
                   request: gr.Request = None):
    if mode == 'cloud' and request is not None and not _local_editor(request):
        yield {'log': '⚠️ 请在本机编辑器中运行云端评估。'}
        return
    session = _model_session(request) if mode == 'local' and local_model == WEMM else None
    try:
        target = _assessment_request(text, state, cursor)
    except accel.DeviceError:
        yield {"log": "⚠️ " + device_ui.NOT_READY}
        return
    if not target:
        yield {"log": gr.skip()}
        return
    data, video, _, before, ev = target
    tid = data["task_id"]

    def owns_job():
        return (_TASK_JOBS.get(tid) is ev and not ev.source.get("expired")
                and state.get("_source") is ev.source)

    out = {"log": "🛑 AI 评估已取消"}
    stages = [f"⏳ 正在评估切片 #{data['idx'] + 1}…"]
    try:
        stamp = _local_stamp(video) if session else None
        options = dict(mode=mode, local_model=local_model, provider=provider,
                       model=model.strip() if isinstance(model, str) else "")
        if mode == 'cloud':
            # options 仅交给评估线程；空值也要冻结，不能在首帧后重新读取。
            options['api_key'] = _page_api_key(provider, request)
        yield {assess_cfg_btn: gr.update(value="⏳ 评估中…", interactive=False),
               "log": stages[0], "agent_prog": ""}
        if _assessment_task(state, target) is None:
            out = {"log": "🛑 AI 评估已取消，未修改切片"}
        elif session and (stamp is None or stamp != _local_stamp(video)):
            out = {'log': '⚠️ 评估素材不可用或已变化，未修改切片。'}
        elif ((mode == "local" and local_model not in _LOCAL_CHOICES)
              or (mode == "cloud" and (provider != model_owner or provider not in PROVIDER_LABELS
                                       or not options["model"])) or mode not in ("local", "cloud")):
            out = {"log": "⚠️ 请在「设置 → 通用 → 右键切片评估」中重新选择模型"}
        else:
            if session:
                _bind_models(ev, session, lambda: _assessment_task(state, target) is not None
                             and _local_stamp(video) == stamp)
            messages = getattr(ev, 'model_events', None) or queue.Queue()
            threading.Thread(target=_assess_worker, args=(messages, video, before, options, ev),
                             daemon=True).start()
            while owns_job():
                try:
                    kind, value = messages.get(timeout=.5)
                except queue.Empty:
                    if _cancel_drained(ev, messages):
                        break
                    yield {"log": gr.skip()}
                    continue
                if not owns_job():
                    break
                if ev.is_set() and kind != 'model':
                    if _cancel_drained(ev, messages):
                        break
                    continue
                if kind == 'model':
                    update = _model_update(value, stages)
                    if state.get('active_task') == tid:
                        yield update
                elif kind == "progress":
                    if state.get("active_task") == tid:
                        stages.append(f"⏳ AI 评估：{value}")
                        yield {"log": "\n".join(stages), "agent_prog": ""}
                else:
                    out = ({"log": f"❌ AI 评估：{value}"} if kind == "error" else
                           _commit_assessment(state, target, value, cursor))
                    break
    except Exception:
        out = {"log": "❌ AI 评估失败，未修改切片"}
    finally:
        ev.set()
        with _job_lock:
            if owns_job():
                if state.get("active_task") != tid:
                    out.pop("log", None)
                else:
                    out['agent_prog'] = ''
                out[assess_cfg_btn] = gr.update(value=_ASSESS_LABEL, interactive=True)
            else:
                out = None
            if _TASK_JOBS.get(tid) is ev:
                _job_finish(tid)
    if out:
        if out.get("log"):
            out["log"] = _job_log(stages, out['log']) + device_ui.usage(ev)
        yield out
    # Gradio 流结束时重放末帧；不能重投状态、历史、日志或复位新任务的按钮。
    yield {"log": gr.skip()}


def _run_preprocess_impl(video, strategy, scene_sens, smart_th, min_clip_d,
                         max_clip_d, use_black, black_th, use_freeze, freeze_d,
                         use_blur, blur_th, use_motion, motion_sensitivity, tl_state,
                         repeat_strength=0.0, merge_threshold=_MERGE_DEFAULT,
                         merge_encoder=_MERGE_ENCODER_DEFAULT, target_clips=0,
                         progress=gr.Progress(), *, merge_enabled=True, public=False, request=None):
    if callable(repeat_strength):  # 旧调用可在 tl_state 后按位置传 progress
        progress, repeat_strength = repeat_strength, 0.0
    elif callable(merge_threshold):  # 或在 repeat_strength 后传 progress
        progress, merge_threshold = merge_threshold, _MERGE_DEFAULT
    elif callable(merge_encoder):  # 或在 merge_threshold 后传 progress
        progress, merge_encoder = merge_encoder, _MERGE_ENCODER_DEFAULT
    elif callable(target_clips):  # 或在 merge_encoder 后传 progress
        progress, target_clips = target_clips, 0
    try:
        merge_encoder = _validate_merge_encoder(merge_encoder)
        if type(merge_enabled) is not bool:
            raise ValueError("合并开关无效，请重新选择。")
        # 只针对本次任务转换为后端的 none，不能用隐藏参数或磁盘偏好覆盖点击快照。
        if not merge_enabled or merge_encoder == "none":
            merge_encoder, min_clip_d = "none", 0.0
        if _NATIVE_DESKTOP and strategy == "smart_cut" and not _SMART_CUT_AVAILABLE:
            raise ValueError("智能镜头切缺少可选依赖，请查看「预处理设置」或选「按场景变换切」。")
        target_clips = 0 if merge_encoder == "none" else _prep_target_value(target_clips)
        if target_clips is None:
            raise ValueError("目标切片数须为 0 到 9999 的整数。")
    except ValueError as exc:
        if not public:
            raise
        yield {"p_log": f"⚠️ {exc}"}
        return
    yield from _job_stream(
        tl_state, public, "p_run", _preprocess_events,
        video, strategy, scene_sens, smart_th, min_clip_d, max_clip_d,
        use_black, black_th, use_freeze, freeze_d, use_blur, blur_th,
        use_motion, motion_sensitivity, _repeat_value(repeat_strength), _merge_value(merge_threshold),
        merge_encoder, target_clips, progress=progress, request=request)


def _preprocess_events(video, strategy, scene_sens, smart_th, min_clip_d,
                       max_clip_d, use_black, black_th, use_freeze, freeze_d,
                       use_blur, blur_th, use_motion, motion_sensitivity, repeat_strength=0.0,
                       merge_threshold=_MERGE_DEFAULT, merge_encoder=_MERGE_ENCODER_DEFAULT, target_clips=0, *,
                       tl_state, progress, start_task_id, start_track_id, cancel_ev, start_video=None):
    """规则链粗剪 → stats + 自动送入剪辑（快照供撤销/恢复）。
    重活在后台线程跑，主生成器轮询进度并持续 yield——gradio 6 里
    gr.Progress 的更新要跟随 yield 才会推送到浏览器。"""
    if not video:
        yield {"p_log": "❌ 请先导入视频"}
        return
    # ⏳ 前缀触发日志呼吸灯（poll 的 busy 判定靠它），结束恢复
    yield {"p_run": gr.update(value="⏳ 预处理中…", interactive=False)}
    # 开始时清空旧输出（防止残留上次的统计/画廊）
    if progress is None:
        progress = gr.Progress()
    model_label = "不合并" if merge_encoder == "none" else _MERGE_LABELS[merge_encoder]
    if merge_encoder == "none":
        target_clips = 0
    start = f"准备切片 · 合并方式：{model_label}"
    if target_clips:
        start += f" · 目标 {target_clips} 段"
    progress(0, start)
    yield {"p_log": "", "agent_prog": _prog_html(0, start), "p_state": None}
    stages = []
    events = getattr(cancel_ev, 'model_events', None) or queue.Queue()
    state = {"stats": None, "err": None}
    target_suffix = f"（目标 {target_clips} 段）完成"

    def cb(f, d=""):
        if cancel_ev.is_set():
            raise InterruptedError("预处理已取消")
        events.put(('progress', (f, d)))

    def stage_update(f, d):
        # 时间轴保留实时进度；日志只收已完成的阶段，不收扫描位置和统计明细。
        update = {'agent_prog': _prog_html(f, d)}
        stage = d.replace(target_suffix, "完成", 1) if target_clips else d
        for label in ("黑屏检测完成", "静止检测完成", "模糊检测完成", "运动分析完成",
                      "重复画面检测完成", "初切完成", "转码完成", "视觉合并完成",
                      "片长校验完成", "模糊、运动和抖动检测完成"):
            if stage.startswith(label) and label not in stages:
                stages.append(label)
                if label in ("视觉合并完成", "片长校验完成") and "；" in d:
                    warning = '⚠️ ' + d.split('；', 1)[1]
                    if len(stages) > 1 and stages[-2] in warning:
                        stages.pop(-2)
                    stages.append(warning)
                update['p_log'] = '\n'.join(stages)
                break
        progress(f, d)
        return update

    def prep_progress(f, d=""):
        # 后端切片完成后仍须核对时间映射、测量并落轨，不能提前报成功。
        if f < 1:
            cb(f * .85 if SCENE_LAB else f, d)

    def work():
        try:
            device_ui.check_device(cancel_ev, model=strategy == "smart_cut" or merge_encoder == "viclip")
            extra = {"repeat_strength": repeat_strength} if repeat_strength else {}
            if SCENE_LAB:
                # 默认 preprocess_latest 会被另一项目下次预处理清空。
                extra["run_dir"] = tempfile.mkdtemp(dir=RUNS_DIR, prefix="scene-prep-")
                if _WIN_WARM and merge_encoder == "viclip" and accel.selected(cancel_ev) != "cpu":
                    from .agent.wemm_windows_pool import pool
                    cancel_ev.before_viclip = pool.gpu_handoff
            state["stats"] = preprocess_video(
                video, strategy=strategy,
                # UI 是「敏感度」（调大=更敏感=切得细），内部取反映射为阈值
                scene_threshold=round(1.0 - float(scene_sens), 3),
                smart_threshold=float(smart_th),
                use_black=bool(use_black), black_pix_th=float(black_th),
                use_freeze=bool(use_freeze), freeze_min_d=float(freeze_d),
                use_blur=bool(use_blur), blur_th=float(blur_th),
                use_motion=bool(use_motion),
                motion_sensitivity=float(motion_sensitivity),
                min_clip_d=float(min_clip_d), max_clip_d=float(max_clip_d),
                merge_threshold=merge_threshold, merge_encoder=merge_encoder, target_clips=target_clips,
                cancel_event=cancel_ev, progress=prep_progress, **extra)
            if cancel_ev.is_set():
                raise InterruptedError
            if SCENE_LAB:
                # 工程里的时间关系只作比对，不是来源证明。重开后须从该任务的原片
                # 重新生成同一净片；不同或无法核实则不能把历史挂到新媒体上。
                if cancel_ev.verify_clean:
                    cb(.85, "正在核对处理后的视频")
                    state['verifying'] = True
                    if not filecmp.cmp(start_video, state['stats']['proxy'], shallow=False):
                        raise ValueError(_SCENE_TIME_WARNING)
                    state['verifying'] = False
                cb(.86, "测量模糊、运动与抖动")
                started = time.monotonic()
                state["prepared"] = scene_ui.measure_final(state["stats"], cancel_ev)
                cancel_ev.scene_measurement = state["prepared"]  # 仅本作业持有的测量结果可核对净片短尾。
                state["measure_s"] = time.monotonic() - started
                cb(.99, "模糊、运动和抖动检测完成")
        except Exception as e:
            state["err"] = e
        finally:
            events.put(('done', None))

    threading.Thread(target=work, daemon=True).start()
    # 进度和结束共用一条 FIFO：快速完成的下载也不能被下一阶段覆盖。
    while True:
        try:
            kind, value = events.get(timeout=.25)
        except queue.Empty:
            if _cancel_drained(cancel_ev, events):
                break
            yield {'p_log': gr.skip()}
            continue
        if kind == 'done':
            break
        if kind == 'model':
            yield _model_update(value, stages, progress, log_key='p_log')
        else:
            yield stage_update(*value)
    if not state["err"] and not cancel_ev.is_set():
        progress(.99, "正在写入切片")
        yield {"p_log": "\n".join(stages), "agent_prog": _prog_html(.99, "正在写入切片")}
    if state["err"] or cancel_ev.is_set():
        if cancel_ev.is_set() or isinstance(state['err'], InterruptedError):
            progress(1.0, "已取消")
            yield {"p_log": "\n".join(stages + ["🛑 预处理已取消，未修改轨道。"]),
                   "agent_prog": _prog_html(0, "预处理已取消"),
                   "p_state": None}
            return
        failure = "预处理失败"
        progress(1.0, failure)
        if device_issue := device_ui.device_message(state["err"]):
            detail = "❌ " + device_issue
        elif SCENE_LAB:
            detail = _SCENE_TIME_WARNING if state.get('verifying') else f'❌ {failure}，未修改轨道。'
        else:
            detail = f"❌ {failure}：{state['err']}"
        yield {"p_log": "\n".join(stages + [detail]),
               "agent_prog": _prog_html(0, "预处理失败"),
               "p_state": None}
        return
    stats = state["stats"]
    rm = stats["removed_sec"]
    proxy_ok = stats.get("proxy") and os.path.exists(stats["proxy"])
    if proxy_ok:
        log_text = f"✅ 预处理完成 · {stats['strategy_label']}"
    else:
        # 降级：重编码失败保留原视频源（UI 不半更新）
        log_text = "⚠️ 未能生成处理后的视频，已保留原片。"
    merge = stats.get("merge")
    note = stats.get("note")
    summary, timings = [], []
    if merge:
        disabled = merge.get("disabled") or merge_encoder == "none"
        if disabled:
            mode, stage = "不合并，保留短片段", "片长校验"
        elif merge["visual"]:
            # 旧统计只有 visual；新统计记录实际参与合并的编码器。
            actual = _MERGE_LABELS.get(merge.get("encoder"), model_label)
            mode = f"{actual} 按画面相似度合并"
            stage = "视觉合并"
        elif merge.get("fallback"):
            mode = "视觉合并未完成，仅校正片长"
            stage = "合并阶段"  # 包括降级前的尝试，不全是片长校验耗时。
            if merge["fallback"] not in (note or ""):
                note = "；".join(filter(None, (note, f"未按画面合并，仅校正片长：{merge['fallback']}")))
        else:
            # 单片或没有满足条件的相邻段时，后端可跳过模型，不是降级。
            action = "无需合并" if merge["before"] <= 1 else "仅校正片长"
            mode = f"{action}，未调用 {model_label}"
            stage = "片长校验"
        target = 0 if disabled else merge.get("target_clips", target_clips)
        target_note = "" if disabled else (merge.get("target_note") or "")
        goal = f"目标 {target} 段，" if target and f"目标 {target} 段" not in target_note else ""
        summary.append(f"初切 {merge['before']} 段 → {goal}最终 {merge['after']} 段（{mode}）")
        if target_note and target_note not in (note or ""):
            summary.append(target_note)
        if "transcode_ms" in merge:
            timings.append(f"转码 {merge['transcode_ms'] / 1000:.2f} 秒")
        elapsed = merge["elapsed_ms"]
        duration = f"{elapsed / 1000:.2f} 秒" if elapsed >= 1000 else f"{elapsed:g} ms"
        timings.append(f"{stage} {duration}")
    else:
        summary.append(f"预切 {stats['n_segments']} 段，合并选项：{model_label}")
    if "measure_s" in state:
        timings.append(f"检测模糊、运动和抖动 {state['measure_s']:.2f} 秒")
    if timings:
        summary.append("耗时：" + " ｜ ".join(timings))
    if note and '⚠️ ' + note not in stages:
        log_text += f"\n⚠️ {note}"
    if stats.get("motion_path") and not SCENE_LAB:
        summary.append(f"运动采样 {stats['motion_samples']} 条")
    summary.extend([f"原始 {stats['orig_duration']}s → 保留 {stats['clean_duration']}s，"
                    f"平均段长 {stats['avg_clip_len']}s",
                    f"共剔除 {stats['removed_total']:.2f}s（不重复计时）",
                    f"黑屏 {rm['black']:.1f}s ｜ 静止 {rm['freeze']:.1f}s ｜ "
                    f"模糊 {rm['blur']:.1f}s ｜ 乱移 {rm.get('motion', 0):.1f}s"])
    if repeat_strength:
        result = f"剔除 {rm['repeat']:.2f}s" if "repeat" in rm else "未返回剔除时长"
        summary.append(f"画面去重：强度 {repeat_strength:g}，{result}")
    else:
        summary.append("画面去重：关闭")
    p_state = {"proxy": stats["proxy"], "orig": video,
               "mapping_path": stats["mapping_path"],
               "segments_path": stats["segments_path"],
               "clips_path": stats["clips_path"], "stats": stats}
    if SCENE_LAB:
        p_state["prepared"] = state["prepared"]
        p_state["start_video"] = start_video
    log_text = '\n'.join([*stages, log_text])
    out = {"p_log": log_text, "p_stats": "\n".join(summary) + device_ui.usage(cancel_ev), "p_state": p_state}
    send = send_to_editing(p_state, video, tl_state,
                           target_task_id=start_task_id,
                           target_track_id=start_track_id)
    # 缩略图可能耗时数秒，落点和当前视图必须在最后一次耗时操作后判断。
    committed = send.get(globals()["tl_state"])
    if start_task_id and not committed:
        progress(1.0, "未写入预处理结果")
        if SCENE_LAB and log_all in send:
            yield {'p_log': '\n'.join([*stages, send[log_all]]), 'agent_prog': _prog_html(0, '未写入预处理结果')}
            return
        yield {"p_log": '\n'.join([*stages, '🛑 原项目或轨道已失效，未写入预处理结果']), "p_state": None,
               "agent_prog": _prog_html(0, "未写入预处理结果")}
        return
    progress(1.0, "预处理完成")
    if start_task_id and committed.get("active_task") != start_task_id:
        name = next(t["name"] for t in committed["tasks"] if t["id"] == start_task_id)
        out["p_log"] = f"切片已写入「{name}」\n" + log_text
    out["agent_prog"] = _prog_html(1, f"预处理完成 · {stats['n_segments']} 段")
    out.update(send)
    out.update(_btns_upd(committed))
    yield out
    # （build69 起不再回写 video File → 无重渲染清空问题，
    #  旧的「延迟 0.6s 补发 task_tabs」两阶段写回已移除）


_SETTINGS_FILE = os.path.join(RUNS_DIR, ".ui_settings.json")
_SETTINGS_LOCK = threading.Lock()


def _read_settings():
    """仅文件不存在表示首次使用；损坏或暂时不可读的文件不能当空配置覆盖。"""
    try:
        with open(_SETTINGS_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError('设置文件格式不正确')
    return data


def _load_settings():
    """读取失败时只在界面用默认值，保留原文件。"""
    try:
        # Windows 上刷新时短暂持有的读句柄也可能阻止另一页的原子替换。
        with _SETTINGS_LOCK:
            return _read_settings()
    except (OSError, ValueError, RecursionError):
        return {}


def _save_settings(changes):
    # 不同控件的回调会并发执行。锁覆盖读改写，刷新时只会读到完整文件。
    with _SETTINGS_LOCK:
        tmp = f"{_SETTINGS_FILE}.{uuid.uuid4().hex}.tmp"
        created = False
        try:
            data = _read_settings()
            if all(k in data and type(data[k]) is type(v) and data[k] == v for k, v in changes.items()):
                return True  # 滑杆 input/release 或回车后失焦不必重写相同值。
            data.update(changes)
            os.makedirs(os.path.dirname(_SETTINGS_FILE), exist_ok=True)
            with open(tmp, "x", encoding="utf-8") as f:
                created = True
                json.dump(data, f, ensure_ascii=False, allow_nan=False)
            os.replace(tmp, _SETTINGS_FILE)
            created = False
            return True
        except (ValueError, TypeError, RecursionError):
            gr.Warning("原设置文件格式有误，已保留原文件。请检查 .ui_settings.json。", title="设置未保存")
            return False
        except OSError:
            gr.Warning("请检查目录写入权限和磁盘空间。", title="设置未保存")
            return False
        finally:
            if created:
                try:
                    os.remove(tmp)
                except OSError:
                    pass


def _save_setting(key, value):
    if key in ('auto_clips', 'auto_duration', 'overwrite_track', 'wemm_batch') and type(value) is not bool:
        return
    _save_settings({key: value})


def _save_wemm_batch(value):
    if type(value) is bool:
        _save_setting("wemm_batch", value)


_UI_SETTINGS = _load_settings()          # 模块级一次读盘，建组件时用


def _model_proxy_panel(app):
    if not _NATIVE_DESKTOP or config.PORTABLE:
        return
    from . import model_fetch, runtime_setup, weight_manager

    key = 'model_system_proxy'
    enabled = _load_settings().get(key) is True
    weight_manager.set_system_proxy(enabled)

    def view():
        locked = weight_manager.has_proxy_override()
        return dict(value=enabled, interactive=not locked,
                    info='已指定本机代理，无法在此修改。' if locked else '')

    def restore_model_proxy():
        # 新标签页使用本进程最后一次保存成功的值，不再应用启动时的快照。
        with model_fetch.guard:
            return gr.update(**view())

    def save_model_proxy(value, request: gr.Request):
        nonlocal enabled
        with model_fetch.guard:
            if not _local_editor(request) or type(value) is not bool:
                gr.Warning('请在本机编辑器中切换模型下载代理。')
            elif weight_manager.has_proxy_override():
                gr.Warning('已指定本机代理，无法在此修改。')
            elif model_fetch.active or runtime_setup.snapshot()[0] == 'running':
                gr.Warning('正在下载或安装，请完成后再切换代理。')
            elif value != enabled and _save_settings({key: value}):
                weight_manager.set_system_proxy(value)
                enabled = value
            return gr.update(**view())

    box = gr.Checkbox(label='模型下载使用系统代理', elem_id=key, **view())
    box.input(save_model_proxy, box, box, preprocess=False, queue=False,
              show_progress='hidden', api_visibility='private')
    app.load(restore_model_proxy, None, box, queue=False, show_progress='hidden', api_visibility='private')


def _load_device():
    return _UI_SETTINGS.get(device_ui.SETTING, device_ui.DEFAULT_DEVICE)


def _save_device(value):
    # device_ui 仅在 accel.select 成功后调用；即使保存失败，进程内选择也已生效。
    _discard_wemm()
    return _save_settings({device_ui.SETTING: value})


def _overwrite_checkbox(elem_id):
    return gr.Checkbox(label="高级处理替换当前轨全部切片", elem_id=elem_id, interactive=False,
                       value=_UI_SETTINGS.get("overwrite_track") is True)


def _save_overwrite_track(request, last_seq):
    # 两个入口共用本页的递增序号。只落盘，不用异步回包回填任一勾选框。
    try:
        seq, value = json.loads(request)
    except (TypeError, ValueError):
        return last_seq
    if type(seq) is not int or seq <= last_seq or type(value) is not bool:
        return last_seq
    _save_setting("overwrite_track", value)
    return seq


def _undo_limit_value(value):
    if type(value) in (int, float) and 1 <= value <= 100 and int(value) == value:
        return int(value)
    return None


def _restore_undo_limit(settings=None):
    if settings is None:
        settings = _load_settings()
    limit = _undo_limit_value(settings.get("undo_limit")) or 20
    return {undo_limit: gr.update(value=limit, interactive=True), undo_limit_value: str(limit),
            undo_preference: {'confirmed': limit}}


def _apply_undo_limit(value, preference=None):
    limit = _undo_limit_value(value)
    if limit is None:
        gr.Warning("请输入 1 到 100 的整数。撤销记录未更改。", title="设置未保存")
        return gr.skip()
    if preference is not None and preference.get('confirmed') == limit:
        return gr.skip()  # 只聚焦未编辑或已按回车，不能覆盖其他标签页刚保存的新值。
    # 只有原子替换成功后才允许前端裁剪历史；迟到的回包不回填数字框。
    if not _save_settings({"undo_limit": limit}):
        return gr.skip()
    if preference is not None:
        preference['confirmed'] = limit
    return str(limit)


# 范围、步长和复位值共用一份定义。Gradio 将滑杆挂载时的 value 记为复位值，
# 因此先挂载出厂值，再由页面 load 一次性回填用户选择，重启后也能正确复位。
_PREP_SLIDERS = {
    'scene_th': (.1, .9, .05, .7), 'smart_th': (.2, .8, .05, .5),
    'min_clip_d': (.5, 5, .5, 1.), 'max_clip_d': (0, 60, 5, 0.),
    'black_th': (.02, .3, .01, .10), 'freeze_d': (.5, 10, .5, 1.5),
    'blur_th': (.05, .4, .01, .15), 'motion_sensitivity': (0, 1, .05, .5),
    'repeat_strength': (0, 1, .05, 0.), 'merge_threshold': (0, 1, .01, _MERGE_DEFAULT),
}
_PREP_CHECKS = {'use_black': True, 'use_freeze': True, 'use_blur': True, 'use_motion': False}


def _prep_slider(key, label, info=None, **options):
    low, high, step, default = _PREP_SLIDERS[key]
    return gr.Slider(low, high, step=step, value=default, elem_id=key, elem_classes=['settings-slider'],
                     label=label, info=info, **options)


def _valid_prep(key, value):
    if key in _PREP_CHECKS:
        return type(value) is bool
    if key in _PREP_SLIDERS:
        low, high, _, _ = _PREP_SLIDERS[key]
        return type(value) in (int, float) and low <= value <= high
    return key == 'merge_encoder' and isinstance(value, str) and value in _MERGE_LABELS


def _save_prep(key, value):
    if _valid_prep(key, value):
        _save_setting(key, value)


def _persist(comp, key, save):
    """复位只发 release；change 还会收到 load 回填，不能用作保存事件。"""
    events = [comp.input, comp.release] if isinstance(comp, gr.Slider) else [comp.input]
    gr.on(events, functools.partial(save, key), [comp], None, preprocess=False,
          trigger_mode='always_last', concurrency_id='preference:' + key, concurrency_limit=1,
          queue=True, show_progress='hidden', api_visibility='private')


def _video_fingerprint(path):
    """轻量指纹（文件名 + 大小），用于校验送入剪辑的视频一致性。"""
    if not path or not os.path.exists(path):
        return None
    return (os.path.basename(path), os.path.getsize(path))


def _confirmed_clean_tail(job, prepared, stats, edl, duration):
    """不以项目时间映射或旧预处理状态代替当前作业的测量。"""
    if (not job or job.is_set() or getattr(job, 'scene_measurement', None) is not prepared
            or stats.get('proxy') != prepared['video'] or stats.get('n_segments') != len(edl)
            or stats.get('clean_duration') != edl[-1]['end'] or edl[-1]['seg_ids'] != [len(edl)]):
        return False
    from .agent.track_video import confirm_scene_tail
    video, stamp = prepared['video'], prepared['stamp']
    try:
        return (scene_ui._stamp(video) == stamp and confirm_scene_tail(video, edl, duration, job)
                and scene_ui._stamp(video) == stamp)
    except OSError:
        return False


def send_to_editing(p_state, cur_video, tl_state_v=None,
                    target_task_id=None, target_track_id=None):
    """「送入剪辑」：预处理删帧后，工作区视频源替换为删减后的视频
    （stats["proxy"]，好区间重编码拼接）。
    铺轨规则（build63 用户要求）：
    - 当前激活轨是剪辑轨 → **就地覆盖**该轨切片（旧切片经
      data-push-undo 带给 JS 推入撤销栈，↩ 可恢复这次覆盖）；
    - 否则新建剪辑轨追加到当前 Task 末尾并激活；
    - **绝不影响其他轨道/其他项目**（旧实现 _tl_update(state=None)
      会重建整个项目1 把别的轨道全抹掉——已修）；
    - 无现有项目（无视频/空状态）→ 回退新建项目1 老路径。
    降级：proxy 缺失/重编码失败保留原视频源（不半更新）。
    校验预处理产物的源视频与剪辑页当前视频一致（文件名+大小），
    不一致拒绝。
    target_task_id：异步流程（预处理跑中途用户切了标签）指定结果
    落点标签——结果铺进该标签但【不抢夺激活态】（用户视图不被拽走，
    服务端/UI 激活态保持一致）。None = 当前激活标签（同步调用默认）。"""
    if not p_state:
        return {prep_state: None}
    orig = p_state["orig"]
    if cur_video and _video_fingerprint(cur_video) != _video_fingerprint(orig):
        return {prep_state: None}
    from .agent.preprocess import load_mapping
    # 实验的分析/渲染都只持有净片边界，不再读取旧代理映射。
    mapping = [] if SCENE_LAB else load_mapping(p_state["mapping_path"])
    st = dict(p_state)
    st["mapping"] = mapping
    st["task_id"] = target_task_id  # 预处理 State 跨项目共享，本地任务只复用本项目的结果。
    # 删减后视频源：proxy 存在则替换，否则回退原源
    proxy = p_state.get("proxy")
    new_src = proxy if proxy and os.path.exists(proxy) else orig
    if SCENE_LAB:
        prepared = p_state.get("prepared")
        if (not prepared or not target_task_id or not target_track_id
                or new_src != proxy or new_src != prepared["video"]):
            return {prep_state: None}
        init_edl = scene_ui.prep_edl(prepared)
    else:
        try:
            pieces = []
            if p_state.get("clips_path"):
                with open(p_state["clips_path"], encoding="utf-8") as fh:
                    pieces = json.load(fh)
        except Exception:
            pieces = []
        init_edl = [{"start": round(float(g["start"]), 3),
                     "end": round(float(g["end"]), 3),
                     "title": f"片段 {i + 1}",
                     "source": "preprocess", "score": 0}
                    for i, g in enumerate(pieces)]
    upd = {prep_state: st}
    # 先准备媒体产物，期间不保留待写回的项目/轨道副本。其他项目仍可编辑。
    if target_task_id or (tl_state_v and tl_state_v.get("tasks")):
        media = {"video_path": new_src, "compilation": None, "kept_pts": []}
        try:
            p = T.probe_video(new_src)
            media.update(duration=p["duration"], fps=p["fps"] or 25.0)
        except Exception:
            pass
        try:
            cache = os.path.dirname(new_src) if SCENE_LAB else _thumb_cache_dir(new_src)
            media["thumbs"] = _ensure_thumb_strip(new_src, cache, n=30)
        except Exception:
            pass

        # 额外探测也必须在取最新任务、核对作业及源世代之前完成。
        stats = p_state.get("stats") or {}
        tail_job = None
        if SCENE_LAB and 'duration' in media:
            # probe_video 只到百分秒，轨道尾点保留更精确的原值。
            end = init_edl[-1]["end"]
            if end <= media["duration"] + .005001:
                media["duration"] = max(end, media["duration"])
            else:
                tail_job = _TASK_JOBS.get(target_task_id)
                if _confirmed_clean_tail(tail_job, prepared, stats, init_edl, media['duration']):
                    media['duration'] = end

        # 在最新 gr.State 上仅替换目标轨及其项目的媒体字段。目标失效直接放弃，
        # 绝不回退到用户此刻正在看的另一个项目或轨道。
        state = _edit_state(tl_state_v or {})
        task = (next((t for t in state.get("tasks", []) if t["id"] == target_task_id), None)
                if target_task_id else _cur_task(state))
        if not task:
            return {prep_state: gr.update()}
        track_id = target_track_id or task["active_track"]
        act = next((t for t in task["tracks"] if t["id"] == track_id), None)
        if not act:
            return {prep_state: gr.update()}
        if SCENE_LAB:
            from .agent.project_state import scene_timing
            job = _TASK_JOBS.get(target_task_id)
            if (not job or job.is_set() or job.source is not state.get("_source")
                    or (tail_job is not None and job is not tail_job)
                    or task.get("video_path") != p_state["start_video"] or task["active_track"] != track_id
                    or state.get("_source", {}).get("expired")):
                return {prep_state: gr.update()}
            basis = _scene_basis(task)
            if (not basis or basis != getattr(job, 'scene_basis', None) or orig != basis[0]
                    or 'duration' not in media):
                return {log_all: _SCENE_TIME_WARNING}
            try:
                timing = scene_timing(dict(orig_duration=stats.get('orig_duration'),
                                           clean_duration=stats.get('clean_duration'), end=end,
                                           good_intervals=stats.get('good_intervals'),
                                           seams=list(prepared['seams'])), media['duration'])
            except ValueError:
                return {log_all: _SCENE_TIME_WARNING}
            if not _scene_can_recut(task, media, timing):
                return {log_all: _SCENE_TIME_WARNING}
            media['kept_pts'] = task.get('kept_pts') or []
        previous_pts = task.get("kept_pts") or []
        # 时间线未删帧时沿用已加载的原片预览，避免重新缓冲；真实删减则切到代理视频。
        identity = (stats.get("orig_duration") is not None
                    and stats.get("good_intervals") == [[0, stats["orig_duration"]]]
                    and stats.get("clean_duration") == stats["orig_duration"])
        preview_original = bool(SCENE_LAB and identity and basis[1] is not None and new_src != orig)
        refresh_monitor = _monitor_path(task) != (orig if preview_original else new_src)
        task = {**task, **media, "active_track": track_id}
        if act["kind"] == "edit":
            updated = dict(act, clips=init_edl, sel=-1)
            updated.pop("selSet", None)
            task["tracks"] = [updated if t["id"] == track_id else t for t in task["tracks"]]
        else:
            new_track = _new_edit_track(task, init_edl)
            task["tracks"] = task["tracks"] + [new_track]
            task["active_track"] = new_track["id"]
        if SCENE_LAB:
            task['_preview_original'] = preview_original
            task["_scene_input"] = orig
            task['_scene_timing'] = timing
            task["_scene_prep"] = dict(prepared, task_id=task["id"], track_id=task["active_track"],
                                       original=basis[:2])
            if not scene_ui.matches(task, _active(task), task["_scene_prep"]):
                return {prep_state: gr.update()}
            _set_selection(_active(task), {"sel": 0})
        # 默认轨的空快照也要进入新轨的撤销栈。信箱带项目和轨道 ID。
        _active(task)["history_limit"] = max(act.get("history_limit", 0), len(act["clips"]), len(init_edl))
        upd[undo_push] = _edl_undo_msg(task, act["clips"], act, kept_pts=previous_pts)
        upd[tl_state] = _replace_task(state, task)
        if state["active_task"] != task["id"]:
            return upd  # 后台项目不重绘前台的监视器、轨道和信息卡
        upd[tl_html], _ = _render_task(task, state)
        upd[clip_info] = _selected_info(task)
        if act["kind"] == "source":
            upd[track_sel] = _tracksel_upd(task)
    else:
        refresh_monitor = True
        state = tl_state_v
        # ===== 无现有项目：老路径新建项目1 =====
        tl_upd = _tl_update(init_edl, [], new_src,
                            run_dir=_thumb_cache_dir(new_src),
                            default_source="preprocess", state=state)
        # 撤销/重做栈一次性复位标记（JS 消费后删除，不持久）
        task = _cur_task(tl_upd["tl_state"])
        tl_html_v, _ = _render_task(task, tl_upd["tl_state"], reset_undo=True)
        upd[clip_info] = _selected_info(task)
        upd[tl_html] = tl_html_v
        upd[tl_state] = tl_upd["tl_state"]
        upd[track_sel] = tl_upd["track_sel"]
        upd[task_tabs] = tl_upd["task_tabs"]
    # 不回写上传区和折叠面板，保留用户的文件、展开状态和滚动位置。
    if refresh_monitor:
        upd[monitor] = _monitor_path(task)
    return upd


def clear_prep_outputs(p_state, prep_state, cur_video=None):
    """预处理换视频：清空旧统计/画廊/预览，并作废已送入剪辑的结果。
    无旧预处理结果时不动日志（日志初始为空，上传前不写占位提示）。
    守卫：若当前视频就是预处理写回的删减版（p_state["proxy"]），
    说明这次 change 是写回自己触发的——不能把自己刚产出的结果清掉。"""
    if _proxy_echo(cur_video, p_state or prep_state):
        yield {vid_acc: gr.update()}
        return
    if not p_state and not prep_state:
        yield {"p_state": None, "prep_state": None,
               vid_acc: gr.Accordion(label="视频源", open=True)}
        return
    yield {"p_log": "已更换视频",
           "p_state": None, "prep_state": None,
           vid_acc: gr.Accordion(label="视频源", open=True)}


def run_agent(video, route, interval, target_clips, target_duration,
              auto, prep_state, tl_state=None, local_model=WEMM, progress=gr.Progress(),
              auto_clips=SCENE_LAB, auto_duration=SCENE_LAB, provider_label=None, cloud_model=None,
              overwrite_track=False, wemm_batch=True,
              request: gr.Request = None):
    """开始运行入口：按下先置按钮为「处理中…」禁连点，结束（含失败）恢复。
    build67：高级处理期间「开始预处理」同步禁用，结束恢复。
    build68：渲染/导出同步禁用；恢复时按轨道实际状态（_btns_upd）。"""
    # 旧调用在两个自动开关后直接传覆盖、批量和可选的 request。
    if type(provider_label) is bool:
        if isinstance(overwrite_track, gr.Request):
            request = overwrite_track
        overwrite_track, wemm_batch = provider_label, cloud_model is not False
        provider_label = cloud_model = None
    # auto 只供非场景旧路线使用；旧页面即使传 True，场景选片也只写轨。
    if SCENE_LAB:
        auto = False
    if ROUTE_KEY.get(route) in ("d", "e", "f"):
        if auto_clips is True:
            target_clips = None
        elif SCENE_LAB and not _valid_manual("target_clips", target_clips):
            yield {"log": "⚠️ 片段数量上限须为 1–8 的整数。"}
            return
        if auto_duration is True:
            target_duration = None
        elif SCENE_LAB and not _valid_manual("target_duration", target_duration):
            yield {"log": "⚠️ 总时长上限须为 10–60 秒的整数。"}
            return
    yield from _run_agent_impl(video, route, interval, target_clips, target_duration,
                               auto, prep_state, tl_state, progress=progress,
                               local_model=local_model, public=True, overwrite_track=overwrite_track is True,
                               wemm_batch=wemm_batch is not False, request=request,
                               provider_label=provider_label, cloud_model=cloud_model)


def _run_agent_impl(video, route, interval, target_clips, target_duration,
                    auto, prep_state, tl_state=None, progress=gr.Progress(), *,
                    local_model=WEMM, public=False, overwrite_track=False, wemm_batch=True, request=None,
                    provider_label=None, cloud_model=None):
    local = ROUTE_KEY.get(route) == "f" and local_model in LOCAL_MODELS
    worker = _agent_events
    if SCENE_LAB:
        cloud = None
        if ROUTE_KEY.get(route) in ('d', 'e'):
            from .agent.scene_backend import BoundSceneCloud

            if request is not None and not _local_editor(request):
                yield {'log': '⚠️ 请在本机编辑器中运行云端处理。'}
                return
            # 首帧前锁定本页选择和对应账号。快照只随服务端 worker 传递，不进入 State。
            owner = PROVIDER_KEYS.get(provider_label) if isinstance(provider_label, str) else None
            cloud = BoundSceneCloud(owner, cloud_model, api_key=_page_api_key(owner, request))
        worker = functools.partial(_agent_events, overwrite_track=overwrite_track, wemm_batch=wemm_batch,
                                   cloud=cloud)
    yield from _job_stream(tl_state, public, "start_btn", worker,
                           video, route, interval, target_clips, target_duration,
                           auto, prep_state, local_model, progress=progress,
                           error_context=f"{local_model} " if local else "",
                           request=request if local and local_model == WEMM else None)


def _local_events(agent, events, cancel_ev, model):
    """本地 worker 正常退出后才允许落轨，不能让提前发出的 done 掩盖后续异常。"""
    result = None
    failed = False
    for ev in events:
        if ev["type"] in ("done", "awaiting_confirmation"):
            result = ev
        else:
            failed |= ev["type"] == "error"
            yield ev
    if failed or cancel_ev.is_set():
        return
    if result is None:
        raise RuntimeError(f"{model} 未返回处理结果")
    edl = agent.ctx.get("edl") if result["type"] == "done" else result.get("edl")
    if not edl:
        raise RuntimeError(f"{model} 未生成有效切片，未写入轨道")
    yield result


def _selection_summary(edl):
    seconds = sum(float(c["end"]) - float(c["start"]) for c in edl)
    return f"已选 {len(edl)} 段，共 {seconds:.2f} 秒"


def _check_scene_anchors(result, edl, prepared):
    """在 checked_edl 核过剪点、顺序和逐片编号后，只准同事件主片单独入轨。"""
    from .agent.scene_anchor import validate_ranking

    groups = {}
    for scene in result["scenes"]:
        sid = scene["scene_id"]
        if type(sid) is not int or not 1 <= sid <= len(result["scenes"]) or sid in groups:
            raise ValueError("事件编号无效")
        groups[sid] = []
    approved = {}
    for row in result["reviews"]:
        sid, idx = row["scene_id"], row["idx"]
        if type(sid) is not int or (sid != 0 and sid not in groups):
            raise ValueError("原片所属事件无效")
        if row["decision"] == "保留":
            approved[idx] = sid
        clip = prepared["clips"][idx - 1]
        # 未匹配事件和自身跨剔除接缝的原片不参与选主片。
        if sid and not any(clip["start"] < t < clip["end"] for t in prepared["seams"]):
            groups[sid].append(idx)

    anchors = result["anchors"]
    if not isinstance(anchors, list):
        raise ValueError("主片记录无效")
    mains = {}
    for anchor in anchors:
        sid, members, main = anchor["scene_id"], anchor["members"], anchor["main"]
        if (type(sid) is not int or sid not in groups or not isinstance(members, list)
                or any(type(i) is not int for i in members) or members != sorted(groups[sid])):
            raise ValueError("主片候选与原事件不符")
        validate_ranking(anchor)
        del groups[sid]
        if main is not None:
            if type(main) is not int or main not in members:
                raise ValueError("主片不在候选组内")
            mains[sid] = main
    if groups or len(approved) != len(edl):
        raise ValueError("主片记录或最终审核不完整")
    # 标准化的 EDL 不保存事件号；提名主片也可能未通过最终审核。
    # 三方必须一致，不能从 supplements 补选或拼接。checked_edl 已确保成员不重复。
    for raw, clip in zip(result["edl"], edl, strict=True):
        sid = raw["scene_id"]
        if (type(sid) is not int or clip["seg_ids"] != [mains.get(sid)]
                or approved.get(clip["seg_ids"][0]) != sid):
            raise ValueError("高光不是本事件的唯一主片")


def _scene_events(key, local_model, prepared, state, tid, track_id, cancel, progress, *,
                  overwrite_track=False, wemm_batch=True, cloud=None, target_clips=None, target_duration=None):
    """沿用项目锁和后台队列，按点击时的设置落轨。生成成片由用户另行触发。"""
    from .agent.scene_backend import BoundSceneCloud, CloudBindingError

    manual = bool(prepared and prepared.get('manual'))
    matches = scene_ui.manual_current if manual else scene_ui.matches

    def current():
        task = next((t for t in (state or {}).get("tasks", []) if t["id"] == tid), None)
        return (task and not cancel.is_set() and _TASK_JOBS.get(tid) is cancel
                and state.get("_source") is cancel.source and not cancel.source.get("expired")
                and task.get("active_track") == track_id and matches(task, _active(task), prepared))

    def failure(message):
        return {"log": _job_log(logs, '⚠️ ' + message), "agent_state": None,
                "agent_prog": _prog_html(0, message)}

    logs = []
    if key not in ("d", "e", "f") or (key == "f" and local_model != WEMM):
        yield failure("处理方式或模型无效，请在「高级处理」中重选。")
        return
    if not current():
        yield failure(scene_ui.PREP_REQUIRED)
        return
    mode = "wemm" if key == "f" else "cloud"
    name = WEMM if key == "f" else _SCENE_CLOUD
    origin = ('手动切片' if all(s == 'manual' for s, _ in prepared.get('selected', ()))
              else '当前轨道切片') if manual else '预切片'
    logs.append(f"选片 · {name}")
    events = getattr(cancel, 'model_events', None) or queue.Queue()
    stages = {1: "识别场景", 2: "分析切片", 3: "选片与复核" if mode == "wemm" else "比较相似片段"}
    completed = set()

    def report(stage, done, total, message):
        if cancel.is_set():
            raise InterruptedError
        text = f"{stage}/3 {stages[stage]} · {done}/{total}"
        fraction = (stage - 1 + done / max(1, total)) / 3
        # 逐片计数只送时间轴；不把模型返回的过程文案当成完成记录。
        milestone = stages[stage] if done == total and total > 0 else None
        events.put(("progress", (fraction, text, milestone)))

    def work():
        error = "场景分析失败，未修改轨道。请检查模型配置和运行记录。"
        try:
            from .agent.scene_backend import analyze
            if not current():
                raise InterruptedError
            if mode == "wemm":
                device_ui.check_device(cancel, model=True)
            measured = prepared
            if manual:
                error = '切片测量失败，已保留原轨道。请检查素材或重新预处理。'
                events.put(('progress', (0., '核对当前剪辑轨', None)))
                measured = scene_ui.measure_manual(prepared, cancel_event=cancel)
                if not current():
                    raise InterruptedError
                events.put(('progress', (0., '准备场景总览', '切片物理测量')))
                error = '切片分析失败，未修改轨道。请检查画面和模型设置。'
            if mode == 'wemm':
                if issue := _wemm_issue(cancel):
                    events.put(('error', issue))
                    return
                if not current():
                    raise InterruptedError
                events.put(('progress', (0., '准备 WeMM 场景总览', None)))
            folder = tempfile.mkdtemp(dir=RUNS_DIR, prefix="scene-")
            if mode == "wemm":
                events.put(("record", f"运行记录：runs/{os.path.basename(folder)}/"))
            video = prepared["video"]
            # 手动合并形成的单个原子片即使含净片接缝也可选，但不能再向其两端自动拼片。
            barriers = set(prepared['seams'])
            if manual and barriers:
                for c in measured['clips']:
                    inner = {s for s in barriers if c['start'] < s < c['end']}
                    if inner:
                        barriers.difference_update(inner)
                        barriers.update((c['start'], c['end']))
            clips = copy.deepcopy(measured["clips"])
            options = dict(mode=mode, run_dir=folder, seams=tuple(sorted(barriers)),
                           cancel_event=cancel, progress=report)
            if mode == "wemm":
                # 冷、热启动共用点击快照；后端按实际设备和运行时能力决定是否成批。
                options["wemm_batch"] = wemm_batch
            else:
                # 未带选择的旧调用也不能退回 HighlightAgent 的全局账号。
                options['cloud'] = cloud if cloud is not None else BoundSceneCloud(None, None)
            session = None
            # 只经运行时的公共入口；Windows 使用原生池，不直接导入 Linux 快照池。
            if mode == "wemm" and _warm_enabled():
                try:
                    from .agent.wemm_runtime import warm_session
                    session = warm_session(folder, cancel_event=cancel)
                except ImportError:
                    pass  # 旧运行时或缺少延迟导入的预读模块，由 analyze 按任务冷启动。
            if session is None:
                if _WIN_WARM and mode == "wemm" and not current():
                    raise InterruptedError
                result = analyze(video, clips, **options)
            else:
                with session as runtime:
                    if not current():
                        raise InterruptedError
                    if runtime is not None or not _WIN_WARM:
                        # 注入客户端时后端允许无比较器的旧协议，GUI 不可静默改路线。
                        if "compare_pair" not in dir(runtime) or not callable(runtime.compare_pair):
                            raise RuntimeError("WeMM 运行时缺少片对比较能力")
                        options["runtime"] = runtime
                    result = analyze(video, clips, **options)
            error = "选片结果与原切片不符，未修改轨道。"
            edl = scene_ui.checked_edl(result, measured)
            if manual:
                edl = [_with_physical(c, c['physical']) for c in edl]
            elif any(getattr(cancel, 'track_notes', ())):
                for c in edl:
                    notes = (cancel.track_notes[i - 1] for i in c['seg_ids'])
                    c['description'] = scene_ui._manual_description(notes, c['description'])
            # 当前模型结论替换上轮原文；手写、修改过的文字和固定属性单独保留。
            notes = measured.get('notes', getattr(cancel, 'track_notes', ()))
            for c, row in zip(edl, result['edl'], strict=True):
                user = {line.strip() for i in c['seg_ids'] if notes for line in notes[i-1].splitlines()}
                generated = [_line_id(line) for line in row['description'].splitlines()
                             if line.strip() and line.strip() not in user]
                if generated:
                    c['auto_lines'] = generated[:128]
            if mode == "wemm" and "anchors" in result:
                error = "WeMM 选片结果与原切片校验不符，未修改轨道。"
                _check_scene_anchors(result, edl, measured)
                pairs = sum(a["pairs"] for a in result["anchors"])
                possible = sum(a["possible_pairs"] for a in result["anchors"])
                events.put(("ranking", f"主片比较：{pairs}/{possible} 对（不含补片）"))
            # 空结果也保留已校验的警告。
            for warning in result['warnings']:
                events.put(('record', f'⚠️ {warning}'))
            # 先校验全部模型结果（含不会入选的片段），再按上限选取完整切片。
            from .scene_ui import limit_selection
            error = "选片上限无效，已保留原轨道。"
            edl = limit_selection(edl, target_clips=target_clips, target_duration=target_duration)
            if result['edl'] and not edl:
                reason = "时长上限内没有合适的完整片段" if target_duration is not None else "未选出合适的完整片段"
                events.put(('error', f'{reason}，已保留原轨道。'))
                return
            events.put(("result", (result, edl, folder, measured)))
        except InterruptedError:
            events.put(("error", "已取消或原轨道已变化，未写入结果。"))
        except CloudBindingError as exc:
            events.put(('error', str(exc)))
        except Exception as exc:
            # 供应商异常可能含认证信息，不把原文传给浏览器。
            events.put(("error", device_ui.device_message(exc) or error))

    threading.Thread(target=work, daemon=True).start()
    yield {"agent_state": None, "agent_prog": _prog_html(0, "准备场景总览")}
    while True:
        try:
            kind, value = events.get(timeout=.25)
        except queue.Empty:
            if _cancel_drained(cancel, events):
                break
            yield {"log": gr.skip()}
            continue
        if cancel.is_set() and kind != 'model':
            if _cancel_drained(cancel, events):
                break
            continue
        if kind == "error":
            yield failure(value)
            return
        if kind == 'model':
            yield _model_update(value, logs, progress)
            continue
        if kind in ("record", "ranking"):
            logs.append(value)
            if kind == "ranking":
                yield {"log": "\n".join(logs)}
            continue
        if kind == "progress":
            fraction, text, milestone = value
            if progress is not None:
                progress(fraction, text)
            update = {"agent_prog": _prog_html(fraction, text)}
            if milestone and milestone not in completed:
                completed.add(milestone)
                logs.append(f"{milestone}已完成")
                update['log'] = '\n'.join(logs)
            yield update
            continue
        result, edl, folder, measured = value
        if not current():
            yield failure("原项目或轨道已变化，未写入结果。")
            return
        if not edl and manual:
            yield failure(f"未选出精彩片段，已保留{origin}。")
            return
        if mode == "wemm" and "anchors" in result and not edl:
            yield failure("WeMM 未选出合适的片段，已保留原轨道。")
            return
        if not edl:
            yield failure("未选出精彩片段，已保留原轨道。")
            return
        updated = _tl_update(edl, [], prepared["video"], folder,
                             state=state, target_task_id=tid, target_track_id=track_id,
                             strict_target=True, scene_prep=measured, overwrite_track=overwrite_track)
        latest = updated["tl_state"]
        if not current():
            yield failure("原项目或轨道已变化，未写入结果。")
            return
        if latest["active_task"] != tid:
            # 后台任务只交付工作区与撤销记录，不重绘前台或改变播放位置。
            updated = {k: updated[k] for k in ("tl_state", "undo_push") if k in updated}
            logs.append("结果已写回发起项目的剪辑轨。")
        status = "等待检查"
        summary = f"{status} · {_selection_summary(edl)}"
        logs.extend(("", "── 高级处理统计 ──",
                     f"{len(prepared['clips'])} 个{origin} · 识别 {len(result['scenes'])} 个场景",
                     summary, f"场景概述：{result['summary']}"))
        if mode == "wemm" and "anchors" in result:
            selected = "、".join(f"#{c['seg_ids'][0]}" for c in edl)
            logs.append(f"入选：{selected}")
        if progress is not None:
            progress(1., status)
        yield {**updated, **_btns_upd(latest), "log": "\n".join(logs) + device_ui.usage(cancel),
               "agent_prog": _prog_html(1, summary)}
        return
    yield failure("场景高光已取消。")


def _agent_events(video, route, interval, target_clips, target_duration, auto,
                  prep_state, local_model=WEMM, *, tl_state, progress, start_task_id, start_track_id,
                  cancel_ev, segments, task_video=None, scene_prep=None, overwrite_track=False, wemm_batch=True,
                  cloud=None):
    """点击「开始运行」：按所选路线（B/C/D/E/F）流式更新 UI。"""
    key = ROUTE_KEY.get(route)
    if SCENE_LAB:
        yield from _scene_events(key, local_model, scene_prep, tl_state,
                                 start_task_id, start_track_id, cancel_ev, progress,
                                 target_clips=target_clips, target_duration=target_duration,
                                 overwrite_track=overwrite_track, wemm_batch=wemm_batch, cloud=cloud)
        return
    if not key:
        yield {"log": "❌ 请重新选择高级处理方式"}
        return
    if task_video and (tl_state or {}).get('_source', {}).get('restored'):
        # 恢复时原上传、净片、成片可以不同，分析和剪点必须使用当前标签页的时间基。
        video = task_video
        if prep_state and prep_state.get('task_id') != start_task_id:
            prep_state = None
    if key == "f":
        if local_model not in _LOCAL_CHOICES:
            yield {"log": f"❌ {_INVALID_LOCAL_MODEL}", "agent_state": None,
                   "agent_prog": _prog_html(0, "请选择本地模型")}
            return
        if not start_task_id or not (task_video or video):
            yield {"log": "❌ 请先导入视频"}
            return
        if prep_state and prep_state.get("task_id") not in (None, start_task_id):
            prep_state = None
        if not prep_state:
            video = task_video or video
        # 不传人工标题、标签或上一路线的抽帧参数，只交给本地管线真实切片边界。
        segments = [{"start": s["start"], "end": s["end"]} for s in segments]
        interval = 0
    prep_kwargs = {}
    prep_note = ""
    if prep_state and key != "b":
        # 工作区视频源已是删减后视频（cleaned.mp4）：分析/渲染都基于它，
        # mapping 为恒等表
        if key in ("d", "e", "f"):
            # 路线 D/E/F 用预切段（clips.json，cleaned 时间码）
            prep_kwargs = {"render_video": prep_state["proxy"],
                           "segments_path": prep_state["stats"].get(
                               "segments_path")}
            if key in ("e", "f") and prep_state["stats"].get("motion_path"):
                prep_kwargs["motion_path"] = prep_state["stats"]["motion_path"]
        else:
            prep_kwargs = {"analysis_video": prep_state["proxy"],
                           "render_video": prep_state["proxy"],
                           "mapping": prep_state["mapping"]}
        prep_note = "📦 已应用预处理：工作区为删减后视频源\n"
    elif prep_state and key == "b":
        prep_note = "📦 路线 B 使用原片音频\n"
    if key in ("b", "c"):
        params = {"target_clips": int(target_clips)}
        if key == "b":
            # 预处理导出的原片音轨直接用于 ASR，不再从原片重复提取
            audio = (prep_state or {}).get("stats", {}).get("audio")
            if audio and os.path.exists(audio):
                params["asr_audio"] = audio
        elif key == "c":
            params.update(interval=float(interval or 0))
        params.update(prep_kwargs)
        log_lines = [prep_note] if prep_note else []
        kept_pts = (prep_state or {}).get("stats", {}).get("kept_pts")
        frames_dir = (prep_state or {}).get("stats", {}).get("frames_dir")
        yield from _run_simple_route(key, video, params, log_lines,
                                     progress=progress, kept_pts=kept_pts,
                                     frames_dir=frames_dir,
                                     tl_state=tl_state,
                                     start_task_id=start_task_id,
                                     target_track_id=start_track_id, cancel_event=cancel_ev)
        return
    # ---- 路线 D/E/F：共用输入快照、队列和落轨逻辑 ----
    if auto:
        # 隐藏的手动值留在本页，不能成为模型的隐含配额。B/C 已在上面独立分发。
        interval, target_clips, target_duration = 0, None, None
    # 高级处理输入 = 轨道已有切片（build67 用户定义）：激活剪辑轨上有
    # 切片（预处理铺的或手动切的）→ 作为 LLM 分析分段，优先于预处理
    # segments/均匀分段；时间基与工作区视频一致（渲染路径不变）
    if segments:
        # 多个本地项目可以在同一毫秒提交，不能共享快照文件。
        suffix = uuid.uuid4().hex if key == "f" else int(time.time() * 1000)
        sp = os.path.join(RUNS_DIR, f"track_segments_{suffix}.json")
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump(segments, fh, ensure_ascii=False)
        prep_kwargs = dict(prep_kwargs)
        prep_kwargs["segments_path"] = sp
        prep_note += f"📌 高级处理输入：当前轨道已有 {len(segments)} 个切片\n"
    log_lines = [prep_note] if prep_note else []
    todos = "⬜ 等待开始"
    tl_upd = {}
    thoughts = []
    if key == "f":
        device_ui.check_device(cancel_ev, model=True)
        if local_model == WEMM:
            issue = yield from _legacy_wemm_issue(cancel_ev, log_lines, progress)
            if issue:
                yield {"log": _job_log(log_lines, '⚠️ ' + issue), "agent_state": None, "agent_prog": ""}
                return
        try:
            if local_model == WEMM:
                from .agent.pipeline_wemm import WeMMAgent
                agent = WeMMAgent(auto=auto, cancel_event=cancel_ev)
            else:
                from .agent.pipeline_local import LocalVisualAgent
                agent = LocalVisualAgent(model=local_model, auto=auto, cancel_event=cancel_ev)
        except Exception as exc:
            detail = device_ui.device_message(exc) or f"本地小模型 {local_model} 加载失败：{exc}"
            yield {"log": '\n'.join([*log_lines, '❌ ' + detail]),
                   "agent_state": None, "agent_prog": _prog_html(0, "加载失败")}
            return
        log_lines.append(f"本地小模型 {local_model} · 离线处理")
        prep_note = '\n'.join(log_lines) + '\n'
    elif key == "e":
        from .agent.pipeline_motion import MotionAgent
        agent = MotionAgent(auto=auto, cancel_event=cancel_ev)
        prep_note += ("📈 已载入预处理运动采样\n" if prep_kwargs.get(
            "motion_path") else "📈 无预处理运动数据，将现场做运动分析\n")
    elif key == "d":
        agent = HighlightAgent(auto=auto, cancel_event=cancel_ev)
    base = {"agent_state": agent}
    prog_val = ""
    q = queue.Queue()
    sentinel = object()

    def work():
        try:
            events = agent.run(video, interval=interval or 0,
                               target_clips=target_clips, target_duration=target_duration,
                               auto=auto, **prep_kwargs)
            if key == "f":
                events = _local_events(agent, events, cancel_ev, local_model)
            for ev in events:
                q.put(ev)
        except Exception as e:
            message = device_ui.device_message(e) or str(e)
            q.put({"type": "error", "message": message})
        finally:
            q.put(sentinel)

    threading.Thread(target=work, daemon=True).start()
    yield {**base, "log": (prep_note + f"🚀 启动路线 {key.upper()}…"),
           "todos": todos, "agent_prog": _prog_html(0, "排队准备中…")}
    while True:
        try:
            ev = q.get(timeout=0.25)
        except queue.Empty:
            yield {**base, "log": "\n".join(log_lines), "todos": todos,
                   "agent_prog": prog_val,
                   "thoughts": "\n\n".join(thoughts)}
            continue
        if ev is sentinel or (key == "f" and cancel_ev.is_set()):
            break
        if ev["type"] == "progress":
            prog_val = _prog_html(ev["frac"], _prog_text(ev))
        elif key == "f" and ev["type"] == "error":
            prog_val = _prog_html(0, f"{local_model} 处理失败")
        if ev["type"] == "todo":
            todos = _todo_md(ev["todos"])
        elif ev["type"] == "thought":
            thoughts.append(f"### {ev['role']}\n{ev['text']}")
        elif ev["type"] == "awaiting_confirmation":
            summary = _selection_summary(ev["edl"])
            log_lines.append(f"⏸️ {summary} · 待确认")
            prog_val = _prog_html(1, f"等待检查 · {summary}")
        elif ev["type"] == "done":
            summary = _selection_summary(agent.ctx.get("edl", []))
            log_lines.append(f"🎉 完成 · {summary}")
        else:
            line = _fmt_event(ev)
            if line:
                log_lines.append(line)
        if ev["type"] in ("done", "awaiting_confirmation") and (usage := device_ui.usage(cancel_ev)):
            log_lines.append(usage.strip())
        kept_pts = (prep_state or {}).get("stats", {}).get("kept_pts")
        frames_dir = (prep_state or {}).get("stats", {}).get("frames_dir")
        # 落点是否=当前激活（发起标签锁，build66 反劫持）
        landing_active = (not start_task_id or not tl_state
                          or tl_state.get("active_task") == start_task_id)
        if ev["type"] == "awaiting_confirmation":
            src = agent.ctx.get("render_video") or video
            # AI 产出切片 → 写回剪辑轨（源轨激活时自动新建，统一接口）
            tl_upd = {**_tl_update(
                ev["edl"], [p["path"] for p in ev.get("previews", [])],
                src, agent.run_dir, kept_pts=kept_pts,
                frames_dir=frames_dir, state=tl_state,
                target_task_id=start_task_id,
                target_track_id=start_track_id, strict_target=key == "f")}
            if key == "f":
                landing_active = tl_upd["tl_state"].get("active_task") == start_task_id
            if landing_active:
                tl_upd["monitor"] = src
            tl_upd.update(_btns_upd(tl_upd["tl_state"]))
        if ev["type"] == "done":
            src = agent.ctx.get("render_video") or video
            if not landing_active:
                tname = next((t.get("name") for t in tl_state["tasks"]
                              if t.get("id") == start_task_id), None)
                if tname:
                    log_lines.append(f"切片已写入「{tname}」")
                elif key != "f":
                    start_task_id = None   # 发起标签中途被删 → 落当前
                    start_track_id = None
            tl_done = _tl_update(agent.ctx.get("edl", []), ev["clips"],
                                 src, agent.run_dir,
                                 kept_pts=kept_pts,
                                 compilation=ev["compilation"],
                                 frames_dir=frames_dir,
                                 state=tl_state,
                                 target_task_id=start_task_id,
                                 target_track_id=start_track_id,
                                 strict_target=key == "f")
            out_done = {**base, "log": "\n".join(log_lines),
                        "todos": todos,
                        "agent_prog": _prog_html(1.0, f"✅ 完成 · {summary}"),
                        **tl_done,
                        **_btns_upd(tl_done["tl_state"]),
                        "thoughts": "\n\n".join(thoughts)}
            # build69：完成不切监视器（同 _run_simple_route 注释）
            yield out_done
            return
        upd = {**base, "log": "\n".join(log_lines), "todos": todos,
               "agent_prog": prog_val,
               "thoughts": "\n\n".join(thoughts)}
        if ev["type"] == "awaiting_confirmation":
            upd.update(tl_upd)  # 未渲染前先按 EDL 画时间轴块
        yield upd


def run_compare(video, noise_db, min_clip_len,
                interval, target_clips, target_duration, prep_state=None):
    """四路线对比模式：依次跑 A→B→C→D，合集并排展示。
    有预处理结果时 A/C/D 吃代理视频（B 仍用原片）。"""
    cancel = _job_register(None)
    log_lines = ["🚀 四路线对比模式：依次运行 A → B → C → D"]
    prep_kwargs = {}
    d_kwargs = {}
    if prep_state:
        prep_kwargs = {"analysis_video": prep_state["proxy"],
                       "render_video": prep_state["proxy"],
                       "mapping": prep_state["mapping"]}
        d_kwargs = {"render_video": prep_state["proxy"],
                    "segments_path": prep_state["stats"].get("segments_path")}
        log_lines.append("📦 已应用预处理：工作区为删减后视频源，"
                         "B 用原片音频")
    comps = {"a": None, "b": None, "c": None, "d": None}
    empty = {"agent_state": None, "compare_row": gr.update(visible=True)}

    def pack():
        return {**empty, "log": "\n".join(log_lines),
                "cmp_a": comps["a"], "cmp_b": comps["b"],
                "cmp_c": comps["c"], "cmp_d": comps["d"]}

    yield pack()
    params_map = {
        "a": {"noise_db": float(noise_db), "min_clip_len": float(min_clip_len),
              "target_clips": int(target_clips), **prep_kwargs},
        "b": {"target_clips": int(target_clips)},
        "c": {"interval": float(interval or 0),
              "target_clips": int(target_clips), **prep_kwargs},
    }
    for key in ["a", "b", "c"]:
        log_lines.append(f"\n===== 路线 {key.upper()} =====")
        yield pack()
        for upd in _run_simple_route(key, video, params_map[key], log_lines, cancel_event=cancel):
            if "compilation" in upd:
                comps[key] = upd["compilation"]
            merged = {**pack(), **{k: v for k, v in upd.items()
                                   if k in ("todos",)}}
            yield merged
    # 路线 D（对比模式强制自动）
    log_lines.append("\n===== 路线 D =====")
    yield pack()
    todos = ""
    for ev in run_route_d(video, interval=0, target_clips=None,
                          target_duration=None, auto=True, cancel_event=cancel,
                          **d_kwargs):
        if ev["type"] == "todo":
            todos = _todo_md(ev["todos"])
        else:
            line = _fmt_event(ev)
            if line:
                log_lines.append(line)
        if ev["type"] == "done":
            comps["d"] = ev["compilation"]
        yield {**pack(), "todos": todos}
    log_lines.append("\n✅ 四条路线已完成")
    yield pack()


def confirm_render(agent_state, tl_state):
    """确认渲染（确认按钮已删，函数保留未绑定，供需要时重新接线）：
    用激活剪辑轨（可能被用户修剪/增删过的）EDL 出片。"""
    yield from _confirm_render_impl(agent_state, tl_state)


def _confirm_render_impl(agent_state, tl_state):
    """✔ 确认渲染：用激活剪辑轨（可能被用户修剪/增删过的）EDL 出片。"""
    log_lines = ["▶️ 已确认切片，正在生成成片…"]
    _task = _cur_task(tl_state)
    act = _active(_task) if _task else None
    edl = act["clips"] if act and act["kind"] == "edit" else None
    todos = _todo_md(agent_state.todos)
    for ev in agent_state.confirm_render(edl or None):
        if ev["type"] == "todo":
            todos = _todo_md(ev["todos"])
        else:
            line = _fmt_event(ev)
            if line:
                log_lines.append(line)
        if ev["type"] == "done":
            src = agent_state.ctx.get("render_video") or \
                agent_state.ctx["video_path"]
            yield {"log": "\n".join(log_lines), "todos": todos,
                   "monitor": ev["compilation"],
                   **_tl_update(agent_state.ctx.get("edl", []),
                                ev["clips"], src, agent_state.run_dir,
                                kept_pts=(_cur_task(tl_state) or {})
                                .get("kept_pts"),
                                compilation=ev["compilation"],
                                state=tl_state)}
            return
        yield {"log": "\n".join(log_lines), "todos": todos}


def _write_env(env_name, value):
    """只保存服务商和模型偏好；密钥提交不经过此路径。"""
    env_path = os.path.join(config.ROOT_DIR, ".env")
    lines, done = [], False
    if os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip().startswith(env_name + "="):
                    lines.append(f"{env_name}={value}\n")
                    done = True
                else:
                    lines.append(ln)
    if not done:
        lines.append(f"{env_name}={value}\n")
    with open(env_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def _cloud_route(route, shown=True):
    # 页面刷新或切走路线后，旧请求里仍可能带着云端路线的标签。
    return shown and ROUTE_KEY.get(route) in ("b", "c", "d", "e")


def _key_box(elem_id, visible):
    return gr.Textbox(label="API Key · 回车确认，仅本页有效", elem_id=elem_id,
                      value="", type="password", lines=1, visible=visible, interactive=True,
                      html_attributes=gr.InputHTMLAttributes(autocomplete="off", spellcheck=False,
                                                             autocapitalize="off", autocorrect="off"))


# 两个面板只共享同页同厂商的提交值。按提交顺序过期；不依赖下一次访问来清理。
_PAGE_KEYS = {}
_PAGE_KEY_LIMIT = 128
_PAGE_KEY_TTL = 30 * 60
_page_key_lock = threading.Lock()
_page_key_timer = None


def _expire_page_keys(now):
    while _PAGE_KEYS:
        slot = next(iter(_PAGE_KEYS))
        if _PAGE_KEYS[slot][0] > now:
            break
        del _PAGE_KEYS[slot]


def _schedule_key_cleanup(now):
    global _page_key_timer
    if _PAGE_KEYS and _page_key_timer is None:
        delay = next(iter(_PAGE_KEYS.values()))[0] - now
        _page_key_timer = threading.Timer(delay, _sweep_page_keys)
        _page_key_timer.daemon = True
        _page_key_timer.start()


def _sweep_page_keys():
    global _page_key_timer
    with _page_key_lock:
        _page_key_timer = None
        now = time.monotonic()
        _expire_page_keys(now)
        _schedule_key_cleanup(now)


def _discard_page_keys(request: gr.Request):
    session = _model_session(request)
    if session:
        with _page_key_lock:
            for slot in tuple(_PAGE_KEYS):
                if slot[0] == session:
                    del _PAGE_KEYS[slot]


def _page_api_key(provider, request):
    from .agent.clip_assessment import _provider_key

    if not isinstance(provider, str) or provider not in PROVIDER_LABELS:
        return ''
    session = _model_session(request)
    if session:
        with _page_key_lock:
            _expire_page_keys(time.monotonic())
            entry = _PAGE_KEYS.get((session, provider))
            if entry:
                return entry[1]
    elif request is not None and not _local_editor(request):
        return ''
    return _provider_key(provider)


def _submit_provider_key(text, key, request):
    # 无论成功或拒绝，都清空输入。只给本机同源页面回送固定提示，绝不回送口令或异常。
    session = _model_session(request)
    if not session or len(session) > 256:
        return gr.update(value="", placeholder="请在本机编辑器中输入")
    if not isinstance(key, str) or key not in PROVIDER_LABELS:
        return gr.update(value="", placeholder="请先选择服务商")
    value = text.strip() if isinstance(text, str) else ""
    if not value or len(value) > 4096 or not value.isascii() or not value.isprintable() or ' ' in value:
        return gr.update(value="", placeholder="请输入有效的 API Key")
    with _page_key_lock:
        now = time.monotonic()
        _expire_page_keys(now)
        slot = (session, key)
        _PAGE_KEYS.pop(slot, None)
        if len(_PAGE_KEYS) >= _PAGE_KEY_LIMIT:
            del _PAGE_KEYS[next(iter(_PAGE_KEYS))]
        _PAGE_KEYS[slot] = (now + _PAGE_KEY_TTL, value)
        _schedule_key_cleanup(now)
    return gr.update(value="", placeholder="已设置 · 30 分钟 · 未验证")


def update_api_key(text, label, route, shown, request: gr.Request):
    key = PROVIDER_KEYS.get(label) if _cloud_route(route, shown) else None
    return _submit_provider_key(text, key, request)


def _submit_assess_key(text, key, mode, owner, request: gr.Request):
    return _submit_provider_key(text, key if mode == "cloud" and key == owner else None, request)


# 各服务商模型列表缓存（fetch_models 填充；🔄 强制刷新）
_MODEL_CACHE = {}


def _provider_model(owner):
    if not SCENE_LAB and owner == config.current_provider():
        return config.get_model()
    return os.environ.get(f"{owner.upper()}_MODEL") or config.PROVIDERS[owner]['model']


def fetch_models(label, route, shown, request: gr.Request):
    """仅本机用户主动点击「刷新」时查询所选服务商。"""
    pkey = PROVIDER_KEYS.get(label)
    if not pkey or not _cloud_route(route, shown) or not _local_editor(request):
        return gr.skip()
    p = config.PROVIDERS[pkey]
    models = []
    try:
        import httpx
        from .agent.clip_assessment import _cloud_settings, _valid_cloud_model

        url, key = _cloud_settings(pkey, p['model'], api_key=_page_api_key(pkey, request))
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=10.) as client:
            resp = client.get(url.rstrip('/') + '/models', headers={'Authorization': 'Bearer ' + key})
            resp.raise_for_status()
            data = resp.json()
        models = sorted(m["id"] for m in data.get("data", [])
                        if isinstance(m, dict) and _valid_cloud_model(m.get('id')) and key not in m['id'])
    except Exception:
        pass
    if not models:
        models = [p["model"]]
    _MODEL_CACHE[pkey] = models
    cur = _provider_model(pkey)
    if cur not in models:
        models = [cur] + list(models)
    return gr.Dropdown(choices=models, value=cur)


def select_model(model_name, provider_label, route="d", shown=True):
    """模型下拉选择：运行时生效 + 持久化 <NAME>_MODEL 到 .env。
    每家服务商独立记忆，切回去自动恢复上次选的模型。"""
    if not _cloud_route(route, shown):
        return {"log": gr.skip()}
    from .agent.clip_assessment import _valid_cloud_model

    pkey = PROVIDER_KEYS.get(provider_label)
    if not pkey or not _valid_cloud_model(model_name):
        return {"log": "⚠️ 请选择有效的服务商和模型"}
    env_name = f"{pkey.upper()}_MODEL"
    os.environ[env_name] = model_name
    _write_env(env_name, model_name)
    return {"log": f"已选模型：{model_name}"}


def switch_provider(label, route, shown, request: gr.Request):
    """高级处理切换服务商只用已有配置与缓存，不请求模型列表。"""
    key = PROVIDER_KEYS.get(label)
    blank = gr.update(value="", placeholder="")
    if not key or not _cloud_route(route, shown) or not _local_editor(request):
        return blank, gr.skip(), gr.skip()
    config.set_provider(key)
    _write_env("VLM_PROVIDER", key)
    return blank, _model_choices(key), f"已选服务商：{PROVIDER_LABELS[key]}"


def _model_choices(owner):
    model = _provider_model(owner)
    return gr.update(value=model, choices=list(dict.fromkeys([model, *_MODEL_CACHE.get(owner, [])])))


def _smart_cut_available():
    """只探测顶层模块，不在界面启动时加载推理库。"""
    from importlib.util import find_spec
    from highlight_agent.bootstrap import transnet_python

    try:
        return transnet_python() is not None or all(
            find_spec(name) is not None for name in ("torch", "transnetv2_pytorch"))
    except (ImportError, ValueError):
        return False


def _smart_cut_hint():
    import sys
    from highlight_agent.bootstrap import can_install_ai

    where = ("在「通用 → 本地模型」安装 AI 组件后重启。"
             if sys.platform == "linux" and can_install_ai()
             else "安装后重启编辑器。")
    return "智能镜头切缺少 `torch` 或 `transnetv2_pytorch`。" + where + "也可选「按场景变换切」。"


_SMART_CUT_AVAILABLE = _smart_cut_available()
_SMART_CUT_HINT = "" if _SMART_CUT_AVAILABLE else _smart_cut_hint()

_PREP_METHODS = ("smart_cut", "scene_cut", "keyframe_cut", "motion_cut")


def _prep_initial_state(strategy):
    if not isinstance(strategy, str) or strategy not in _PREP_METHODS:
        strategy = "smart_cut" if _SMART_CUT_AVAILABLE else "scene_cut"
    notice = "重跑会替换当前剪辑轨的全部切片。"
    if strategy == "smart_cut" and _SMART_CUT_HINT:
        notice = _SMART_CUT_HINT + "\n\n" + notice
    return {"strategy": strategy,
            "description": notice,
            "scene_visible": strategy == "scene_cut",
            "smart_visible": strategy == "smart_cut"}


_INITIAL_PREP = _prep_initial_state(_UI_SETTINGS.get("p_strategy"))
_INITIAL_MERGE_ENABLED = _saved_merge_enabled(_UI_SETTINGS)

# 只在对应的云端入口提示传输内容；本地模式不占提示行。
_CLOUD_FRAMES = "向云端发送部分画面，可能收费。"
_CLOUD_SELECTION = "向云端发送部分画面和文字，可能收费。"
_ROUTE_NOTICES = {"b": "向云端发送音频和转写文字，可能收费。", "c": _CLOUD_FRAMES,
                  "d": _CLOUD_SELECTION, "e": _CLOUD_SELECTION, "f": ""}


def _route_state(route, automatic=True):
    """读盘和切换共用同一套显示规则；本地模型不占用云端模型的值。"""
    if not isinstance(route, str):
        route = None
    key = ROUTE_KEY.get(route)
    has_targets = key in ("d", "e", "f")
    invalid = "请重新选择处理方式。"
    if SCENE_LAB:
        if key == "e":
            key = "d"  # 只迁移本页选择，回填不改旧设置或供应商。
        return {"label": _ROUTE_LABELS[key] if has_targets else None,
                "summary": _ROUTE_NOTICES[key] if has_targets else invalid,
                "supports_auto": False, "automatic": False,
                "interval": False, "targets": has_targets, "asr": False,
                "local": key == "f", "cloud": key == "d"}
    return {"label": _ROUTE_LABELS.get(key),
            "description": _ROUTE_NOTICES.get(key, invalid),
            "supports_auto": has_targets, "automatic": automatic,
            "interval": key == "c" or (key in ("d", "e") and not automatic),
            "targets": has_targets and not automatic,
            "asr": key == "b", "local": key == "f",
            "cloud": _cloud_route(route)}


def _saved_route(settings):
    automatic = False if SCENE_LAB else settings.get("auto", True)
    default = _ROUTE_LABELS["f" if not _PORTABLE or SCENE_LAB or _NATIVE_DESKTOP else "d"]
    return _route_state(settings.get("route", default), automatic if isinstance(automatic, bool) else True)


# 滑杆即使被隐藏，Gradio 在点击运行时仍会先校验它们。旧配置中的空值、
# 非数字和越界值只在显示时回退，不把默认值或自动选片结果写回手动偏好。
_MANUAL_FIELDS = {"target_clips": (1 if SCENE_LAB else 2, 8, 4), "target_duration": (10, 60, 30),
                  "interval": (-math.inf, math.inf, 0)}


def _valid_manual(key, value):
    lo, hi, _ = _MANUAL_FIELDS[key]
    return (type(value) in (int, float) and 0 <= value < math.inf and lo <= value <= hi
            and (key == 'interval' or int(value) == value))


def _saved_manual(settings):
    return {key: settings[key] if _valid_manual(key, settings.get(key)) else default
            for key, (_, _, default) in _MANUAL_FIELDS.items()}


def _target_auto(settings, key):
    value = settings.get(key)
    return value if type(value) is bool else SCENE_LAB


def _select_target_auto(key, value):
    if type(value) is not bool:
        return gr.skip()
    _save_setting(key, value)
    # 只更新对应滑杆的可用性，保持页面最后一次输入，不从磁盘回填旧值。
    return gr.update(interactive=not value)


def _save_manual(key, value):
    # 数字框输入中会短暂为空或越界，等待下一次有效输入。
    if _valid_manual(key, value):
        _save_setting(key, value)


def _saved_local_model(settings):
    # 仅旧配置缺字段时默认 WeMM；显式保存的空值或未知模型必须让用户重选。
    model = settings.get("local_model", WEMM)
    if model not in _LOCAL_CHOICES:
        return {"value": None, "info": _INVALID_LOCAL_MODEL}
    return {"value": model, "info": ""}


_INITIAL_ROUTE = _saved_route(_UI_SETTINGS)
_INITIAL_MANUAL = _saved_manual(_UI_SETTINGS)


def _route_visibility(view):
    cloud = view["cloud"]
    if SCENE_LAB:
        options = {wemm_batch: gr.update(visible=view["local"]),
                   route_details: gr.update(visible=view["local"]),
                   route_summary: gr.update(value=view["summary"], visible=bool(view["summary"]))}
    else:
        options = {route_desc: gr.update(value=view["description"], visible=bool(view["description"])),
                   auto: gr.update(visible=view["supports_auto"])}
    # 切路线不读取或提交云端设置，进入本地时清空页面上的口令。
    key_update = gr.update(visible=cloud, value="", placeholder="")
    return {route_mode: (view["label"], view["automatic"]),
            b_box: gr.update(visible=view["asr"]),
            cd_box: gr.update(visible=view["interval"],
                              elem_classes=["manual-only"] if view["supports_auto"] else []),
            d_box: gr.update(visible=view["targets"]),
            local_model: gr.update(visible=view["local"]),
            provider: gr.update(visible=cloud), api_key_in: key_update,
            model_row: gr.update(visible=cloud), cloud_shown: cloud, **options}


def _select_route(label, automatic, previous):
    # 快切可能合并中间事件。只保存相对本页快照改变的字段，旧版另存自动开关。
    view = _route_state(label, automatic)
    old_label, old_auto = previous
    changes = {}
    if view["label"] and view["label"] != old_label:
        changes["route"] = view["label"]
    if not SCENE_LAB and type(automatic) is bool and automatic != old_auto:
        changes["auto"] = automatic
    if changes:
        _save_settings(changes)
    updates = _route_visibility(view)
    if view["cloud"] and view["label"] == old_label:
        # 只切全自动开关时，不打断用户输入。
        updates[api_key_in] = gr.update(visible=True)
    return updates


def _scene_callbacks(select, start):
    """场景页面不创建也不提交旧自动开关；保留旧入口的参数顺序和 Gradio 事件名。"""
    def _select_route(label, previous):
        return select(label, False, previous)

    def run_agent(video, route, interval, target_clips, target_duration, prep_state, tl_state, local_model,
                  auto_clips, auto_duration, provider_label, cloud_model, overwrite_track, wemm_batch,
                  progress=gr.Progress(), request: gr.Request = None):
        yield from start(video, route, interval, target_clips, target_duration, False, prep_state, tl_state,
                         local_model, progress=progress, auto_clips=auto_clips, auto_duration=auto_duration,
                         provider_label=provider_label, cloud_model=cloud_model, overwrite_track=overwrite_track,
                         wemm_batch=wemm_batch, request=request)

    return _select_route, run_agent


def _select_local_model(model):
    if model not in _LOCAL_CHOICES:
        return gr.update(info=_INVALID_LOCAL_MODEL)
    _save_setting("local_model", model)
    return gr.update(info="")


def _restore_route():
    """页面加载只读一份偏好快照；回填不触发保存、切换服务商或联网。"""
    settings = _load_settings()
    view = _saved_route(settings)
    updates = _route_visibility(view)
    updates[route] = gr.update(value=view["label"], interactive=True)
    updates[route_cfg_btn] = gr.update(value=route_cfg_btn.value, interactive=True)
    if SCENE_LAB:
        updates[advanced_mode] = gr.update(value=view["label"], interactive=True)
        updates[wemm_batch].update(value=settings.get("wemm_batch") is not False, interactive=True)
    else:
        updates[auto]["value"] = view["automatic"]
    for control in overwrite_controls:
        updates[control] = gr.update(value=settings.get("overwrite_track") is True, interactive=True)
    manual = _saved_manual(settings)
    for comp, key in manual_inputs:
        updates[comp] = gr.update(value=manual[key])
    for switch, name, slider in target_switches:
        automatic = _target_auto(settings, name)
        updates[switch] = gr.update(value=automatic)
        updates[slider].update(interactive=not automatic)
    updates[local_model].update(_saved_local_model(settings))
    # 仅显示本进程已选择的服务商和模型；不读取密钥，不请求模型列表。
    owner = config.current_provider()
    updates[provider]['value'] = PROVIDER_LABELS[owner]
    updates[model_sel] = _model_choices(owner)
    strategy = _prep_initial_state(settings.get('p_strategy'))['strategy']
    updates[p_strategy] = gr.update(value=strategy, interactive=True)
    updates[prep_cfg_btn] = gr.update(value=prep_cfg_btn.value, interactive=True)
    updates.update(_prep_visibility(strategy))
    for comp in prep_inputs:
        key = comp.elem_id
        value = settings.get(key)
        if not _valid_prep(key, value):
            value = _PREP_CHECKS[key] if key in _PREP_CHECKS else _PREP_SLIDERS[key][-1]
        updates[comp] = gr.update(value=value)
    enabled = _saved_merge_enabled(settings)
    updates[merge_enabled] = gr.update(value=enabled)
    updates[merge_encoder] = gr.update(value=_saved_merge_encoder(settings))
    updates[merge_options] = gr.update(visible=enabled)
    updates[merge_minimum] = gr.update(visible=enabled)
    updates[min_clip_d]['interactive'] = enabled
    count = _saved_prep_target(settings)
    updates[prep_target_clips] = gr.update(value=count)
    updates[merge_threshold]['interactive'] = count == 0
    updates.update(_restore_undo_limit(settings))
    updates.update(_restore_assessment(settings))
    return updates


# 单片评估只共用已有厂商配置和内存中的模型清单，不切换全局厂商、不拉 /models。
_ASSESS_MODES = [("本地小模型", "local"), ("云端模型", "cloud")]
_ASSESS_LABEL = "设置"


def _assess_models(key, settings):
    if key not in PROVIDER_LABELS:
        return {"choices": [], "value": None}
    default = config.PROVIDERS[key]["model"]
    configured = os.environ.get(f"{key.upper()}_MODEL") or default
    model = settings.get(f"assess_model_{key}", configured)
    model = model.strip() if isinstance(model, str) else ""
    choices = [model, configured, default, *_MODEL_CACHE.get(key, [])]
    return {"choices": list(dict.fromkeys(m for m in choices if isinstance(m, str) and m)),
            "value": model or None}


def _saved_assessment(settings):
    mode = settings.get("assess_mode", "local")
    local = settings.get("assess_local", WEMM)
    key = settings.get("assess_provider", config.current_provider())
    if not isinstance(key, str) or key not in PROVIDER_LABELS:
        key = None
    return {"mode": mode if mode in ("local", "cloud") else None,
            "local": local if local in _LOCAL_CHOICES else None,
            "provider": key, "model": _assess_models(key, settings)}


_INITIAL_ASSESS = _saved_assessment(_UI_SETTINGS)


def _assess_visibility(mode):
    return {assess_local: gr.update(visible=mode == "local"),
            assess_provider: gr.update(visible=mode == "cloud"),
            assess_api_key: gr.update(visible=mode == "cloud", value="", placeholder=""),
            assess_model: gr.update(visible=mode == "cloud")}


def _restore_assessment(settings=None):
    view = _saved_assessment(_load_settings() if settings is None else settings)
    out = _assess_visibility(view["mode"])
    out[assess_mode] = gr.update(value=view["mode"])
    out[assess_local].update(value=view["local"])
    out[assess_provider].update(value=view["provider"])
    out[assess_model].update(view["model"])
    out[assess_model_owner] = view["provider"]
    out[assess_cfg_btn] = gr.update(value=_ASSESS_LABEL, interactive=True)
    return out


def _select_assess_mode(mode):
    if mode not in ("local", "cloud"):
        return gr.skip()
    _save_setting("assess_mode", mode)
    return _assess_visibility(mode)


def _select_assess_provider(key):
    blank = gr.update(value="", placeholder="")
    if not isinstance(key, str) or key not in PROVIDER_LABELS:
        return gr.skip(), None, blank
    _save_setting("assess_provider", key)
    return gr.update(**_assess_models(key, _load_settings())), key, blank


def _select_assess_model(model, key, owner):
    if (isinstance(key, str) and key == owner and key in PROVIDER_LABELS
            and isinstance(model, str) and model.strip() and '\n' not in model and '\r' not in model):
        _save_setting(f"assess_model_{key}", model.strip())


def _select_prep_strategy(strategy):
    if not isinstance(strategy, str) or strategy not in _PREP_METHODS:
        return gr.skip()
    _save_setting('p_strategy', strategy)
    return _prep_visibility(strategy)


def _prep_visibility(strategy):
    """切换参数组，同时清除上一种切法的依赖提示。"""
    return {prep_desc: gr.update(
                value=_prep_initial_state(strategy)["description"]),
            prep_scene_group: gr.update(visible=strategy == "scene_cut"),
            prep_smart_group: gr.update(visible=strategy == "smart_cut"),
            prep_len_group: gr.update(visible=True)}


def _running_version():
    """只认当前代码所在的源码树或安装目录，不从 sys.path 上的其他副本取版本。"""
    try:
        root = Path(__file__).resolve().parent.parent
        project = root.parent / 'pyproject.toml'
        if root.name == 'src' and project.is_file():
            with project.open('rb') as stream:
                info = tomllib.load(stream)['project']
            name, version = info['name'], info['version']
        else:
            dist, = metadata.distributions(name='highlight-agent', path=[str(root)])
            if Path(dist.locate_file('highlight_agent/app.py')).resolve() != Path(__file__).resolve():
                return '版本未知'
            name, version = dist.name, dist.version
        if (re.sub(r'[-_.]+', '-', name.lower()) == 'highlight-agent'
                and isinstance(version, str) and re.fullmatch(r'[vV]?[0-9][0-9a-zA-Z.!+_-]{0,127}', version)):
            return 'v' + version.lstrip('vV')
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass  # 缺失、冲突或损坏的元数据不应妨碍打开设置。
    return '版本未知'


_SETTINGS_VERSION = _running_version()


@contextmanager
def _settings_panel(elem_id):
    # 标题栏独立于滚动区。其余确认弹窗继续使用原有布局。
    with gr.Group(elem_id=elem_id, elem_classes=["pop-wrap", "pop-hidden", "settings-panel"]):
        with gr.Column(min_width=0, elem_classes=["modal-card"]):
            with gr.Row(elem_classes=["modal-head"]):
                page = elem_id.removesuffix('_pop_wrap')
                gr.HTML(f'<div class="settings-heading"><h2>设置</h2>'
                        f'<span class="settings-version" id="settings_version_{page}" '
                        f'title="当前版本">{html.escape(_SETTINGS_VERSION)}</span></div>',
                        elem_classes=["panel-title"])
                gr.Button("关闭", icon=_icon("x"), elem_classes=["pop-close"],
                          scale=0, min_width=34)
            # 每一类只挂一份 Gradio 表单，左栏齿轮和设置分类访问完全相同的控件。
            tabs = [("general", "通用"), ("prep", "预处理"), ("route", "高级处理")]
            links = "".join(
                f'<button type="button" data-settings="{key}" '
                f'aria-pressed="{str(elem_id == key + "_pop_wrap").lower()}">{label}</button>'
                for key, label in tabs)
            gr.HTML(f'<nav class="settings-nav" aria-label="设置分类">{links}</nav>',
                    elem_classes=["settings-nav-wrap"])
            with gr.Column(min_width=0, elem_classes=["modal-body"]):
                yield


with gr.Blocks(title="AI剪辑Demo", analytics_enabled=False) as app:
    agent_state = gr.State()
    cloud_shown = gr.State(_INITIAL_ROUTE["cloud"])
    route_mode = gr.State((_INITIAL_ROUTE["label"], _INITIAL_ROUTE["automatic"]))
    prep_state = gr.State(None)   # 送入剪辑的预处理结果 {proxy, orig, mapping, stats}
    p_state = gr.State(None)      # 预处理 Tab 最近一次的结果
    tl_state = gr.State(None)     # 时间轴数据 {edl, clips, duration}
    project_stage = gr.State({})  # 本会话的命令水位和一次性打开票据，不进入工作区或项目文件
    assess_cursor = gr.State({})  # 本页桥序号；独立于可撤销的项目状态
    undo_preference = gr.State({})  # 本页面已确认的撤销上限，与项目历史分开。

    # ============ 单页面：预处理并入剪辑页左栏（顶部双 Tab 已删） ============
    with gr.Column(elem_id="nle-tab"):
        # ---------- 主区一行三列（等高） ----------
        with gr.Row(elem_id="main_row"):
            # 左边栏：高级处理 + 参数 + 操作（内部滚动）
            with gr.Column(scale=0, min_width=300,
                           elem_classes=["nle-side"]):
                with gr.Accordion("视频源", open=True,
                                  elem_id="vid_acc") as vid_acc:
                    # 轻量形态：上传 + 只显示文件名（非播放器），
                    # 右上角自带 Clear（有视频才出现，点击全复位）
                    video = gr.File(label="导入视频", show_label=False,
                                    file_types=["video"],
                                    elem_id="video_src")
                # ---------- 预处理模块（box：标题 + 方法下拉&⚙ 一行 + 全宽开始） ----------
                with gr.Group(elem_classes=["side-box"]):
                    gr.Markdown("**预处理**")
                    with gr.Row(elem_id="prep_row"):
                        # 切法与设置面板中的对应参数组同步。
                        p_strategy = gr.Dropdown(
                            [("智能镜头切" if _SMART_CUT_AVAILABLE else "智能镜头切（缺依赖）", "smart_cut"),
                             ("按场景变换切", "scene_cut"),
                             ("按关键帧切", "keyframe_cut"),
                             ("运动分析切", "motion_cut")],
                            value=_INITIAL_PREP["strategy"], elem_id="p_strategy", interactive=False,
                            label="预处理", show_label=False, scale=1, min_width=0)
                        prep_cfg_btn = gr.Button("预处理设置", scale=0, min_width=38,
                                                 icon=_icon("settings"), interactive=False,
                                                 elem_id="prep_cfg_btn")
                    p_run = gr.Button("开始预处理", variant="primary", elem_id="prep_start",
                                      icon=_icon("play"),
                                      elem_classes=["btn-run"])
                # ---------- 高级处理（box：下拉+⚙ 一行，开始运行全宽） ----------
                with gr.Group(elem_classes=["side-box"]):
                    gr.Markdown("**高级处理**")
                    with gr.Row(elem_id="route_row"):
                        # 等本页 load 读完最新配置再允许操作，避免迟到的旧快照盖掉新输入。
                        route = gr.Dropdown(
                            ROUTE_CHOICES,
                            value=_INITIAL_ROUTE["label"], interactive=False,
                            label="高级处理", scale=1, min_width=0, show_label=False)
                        route_cfg_btn = gr.Button(
                            "高级处理设置", scale=0, min_width=38, interactive=False,
                            icon=_icon("settings"),
                            elem_id="route_cfg_btn")
                    start_btn = gr.Button("开始运行", variant="primary", elem_id="advanced_start",
                                          icon=_icon("play"),
                                          elem_classes=["btn-run"])
                gr.HTML(GALLERY_HTML, elem_id="clip_gallery", min_width=0)
                agent_prog = gr.HTML(value="", elem_id="agent_prog", visible="hidden")
                # 渲染按钮：左栏底部（导出 EDL 上方，位置与导出 EDL 对调——
                # 用户要求），灰描边第三层级，仅剪辑轨有切片时可点
                # 前端用 render_btn 识别启动点击，不依赖按钮文字。
                render_btn = gr.Button(_RENDER_LABEL,
                                       variant="secondary",
                                       interactive=False,
                                       icon=_icon("clapperboard"),
                                       elem_id="render_btn", elem_classes=["btn-gray-ghost"])
                with gr.Row(elem_id="output_row"):
                    export_btn = gr.Button(_EXPORT_LABEL, variant="secondary", min_width=0,
                                           interactive=False, icon=_icon("download"),
                                           elem_id="export_btn", elem_classes=["btn-gray-ghost"])
                    gr.HTML('<button type="button" id="download_track" disabled '
                            'title="当前轨全部切片（MP4）">'
                            + _svg("download") + '下载视频</button>', min_width=0,
                            elem_classes=["download-slot"])
                gr.HTML('<div class="project-actions">'
                        '<button id="save_project" type="button" disabled title="保存工作区（Ctrl+S）">保存项目</button>'
                        '<button id="open_project" type="button" title="替换当前工作区">打开项目</button></div>',
                        elem_id="project_row", min_width=0)
                assess_cfg_btn = gr.Button(
                    _ASSESS_LABEL, elem_id="assess_cfg_btn", interactive=False,
                    icon=_icon("settings"), elem_classes=["btn-gray-ghost"])
            # 中间列：监视器&时间轴 box（项目标签页在面板正上方横跨全宽，
            # 监视器顶边与左右两栏顶边对齐）
            with gr.Column(scale=1, elem_classes=["nle-center"]):
                with gr.Group(elem_id="monitor_tl_box"):
                    with gr.Column(elem_id="monitor_wrap"):
                        monitor = gr.Video(show_label=False,
                                           interactive=False,
                                           elem_id="nle_monitor")
                # 剪辑集群一体化容器（build63 用户要求）：项目标签+工具栏+
                # 轨道栏+刻度+时间轴+时间码同属一个容器，在中栏剩余空间里
                # 横向占满、纵向居中（margin auto）
                with gr.Group(elem_id="tl_container"):
                    # 项目标签页栏（浏览器标签样式，横跨轨道列+时间轴全宽）
                    task_tabs = gr.HTML(_task_tabs_html(None),
                                        elem_classes=["task-tabs-bar"])
                    # 工具栏独立成行：横跨轨道列+时间轴全宽，图标左缘与
                    # 轨道选项列左缘对齐（不再困在 tl-wrap 里与时间轴左对齐）
                    tl_toolbar_html = gr.HTML(_tl_toolbar(),
                                              elem_classes=["tl-toolbar-bar"])
                    with gr.Row(elem_classes=["tl-panel"]):
                        with gr.Column(scale=0, min_width=100,
                                       elem_classes=["tl-tracksel-box"]):
                            track_sel = gr.Radio(
                                ["默认"], value="默认",
                                label="轨道",
                                elem_classes=["tl-tracksel"])
                            add_track_btn = gr.Button(
                                "新轨道", size="sm", elem_id="new_edit_track",
                                icon=_icon("plus"),
                                variant="secondary")
                        # 中栏去多余包裹列：scale=1 直接挂在 HTML 组件上
                        tl_html = gr.HTML(_timeline_html([], 0), scale=1)
            # 右边栏：切片信息卡 + 分数/描述编辑 + 日志（内部滚动）
            with gr.Column(scale=0, min_width=300,
                           elem_classes=["nle-side"]):
                clip_info = gr.HTML(_EMPTY_CLIP_INFO, visible=True,
                                    elem_id="clip_info", elem_classes=["gr-panel"])
                with gr.Accordion("日志", open=True, elem_id="log_acc"):
                    # 三合一：思考流 / Trace / 预处理日志统一写入（段落分隔头区分）
                    log_all = gr.Textbox(lines=1,
                                         autoscroll=True,
                                         interactive=False,
                                         label="日志", placeholder="暂无记录",
                                         elem_id="trace_log",
                                         show_label=False, container=False)

        # ---------- 设置面板：标题固定，内容独立滚动 ----------
        with _settings_panel("general_pop_wrap"):
            gr.Markdown("**右键切片评估**",
                        elem_classes=["modal-desc"], elem_id="assess_heading")
            assess_mode = gr.Radio(
                _ASSESS_MODES, label="右键切片评估", show_label=False, elem_id="assess_mode",
                elem_classes=["settings-choice"], interactive=True, value=_INITIAL_ASSESS["mode"])
            assess_local = gr.Dropdown(
                _LOCAL_CHOICES, label="评估模型", elem_id="assess_local",
                value=_INITIAL_ASSESS["local"], visible=_INITIAL_ASSESS["mode"] == "local",
                interactive=True, allow_custom_value=False, filterable=False)
            with gr.Row(elem_classes=["cloud-pair"]):
                assess_provider = gr.Dropdown(
                    [(label, key) for key, label in PROVIDER_LABELS.items()],
                    label="云端服务商", elem_id="assess_provider", interactive=True,
                    value=_INITIAL_ASSESS["provider"], visible=_INITIAL_ASSESS["mode"] == "cloud",
                    filterable=False, min_width=190)
                assess_api_key = _key_box("assess_api_key", _INITIAL_ASSESS["mode"] == "cloud")
            assess_model = gr.Dropdown(
                label="视觉模型", elem_id="assess_model", info=_CLOUD_FRAMES,
                visible=_INITIAL_ASSESS["mode"] == "cloud", interactive=True,
                allow_custom_value=True, **_INITIAL_ASSESS["model"])
            # 与模型列表同一回包，防止切换中的旧模型被保存或发往另一家。
            assess_model_owner = gr.Textbox(value=_INITIAL_ASSESS["provider"], visible=False)
            if SCENE_LAB:
                general_overwrite_track = _overwrite_checkbox("general_overwrite_track")
            with gr.Row(elem_id="undo_limit_row", elem_classes=["settings-pair"]):
                undo_limit = gr.Number(
                    elem_id="undo_limit", label="每轨撤销步数（1–100）", interactive=False,
                    value=_undo_limit_value(_UI_SETTINGS.get("undo_limit")) or 20,
                    minimum=1, maximum=100, step=1, precision=0,
                    info="调低会清除较早记录。")
            accel_device, accel_status, accel_refresh = device_ui.panel(
                app, _local_editor, _load_device(), _save_device, portable=config.PORTABLE or _NATIVE_DESKTOP)
            weight_ui.panel(_local_editor)
            _model_proxy_panel(app)

        with _settings_panel("prep_pop_wrap"):
            prep_desc = gr.Markdown(_INITIAL_PREP["description"], elem_classes=["modal-desc"])
            with gr.Group(visible=_INITIAL_PREP["scene_visible"]) as prep_scene_group:
                scene_th = _prep_slider('scene_th', '画面变化敏感度')
            with gr.Group(visible=_INITIAL_PREP["smart_visible"]) as prep_smart_group:
                smart_th = _prep_slider('smart_th', '镜头切分要求')
            with gr.Column(min_width=0, elem_classes=["settings-stack"]) as prep_len_group:
                max_clip_d = _prep_slider('max_clip_d', '每段最长（秒）· 0 不限')
                merge_enabled = gr.Checkbox(value=_INITIAL_MERGE_ENABLED, elem_id="merge_enabled",
                                            label="合并相邻切片", interactive=True)
            with gr.Column(min_width=0, elem_classes=["settings-stack"], visible=_INITIAL_MERGE_ENABLED) as merge_options:
                with gr.Column(min_width=0, visible=_INITIAL_MERGE_ENABLED) as merge_minimum:
                    min_clip_d = _prep_slider('min_clip_d', '每段最短（秒）', interactive=_INITIAL_MERGE_ENABLED)
                merge_encoder = gr.Radio(
                    _MERGE_ENCODERS, label="合并模型", elem_id="merge_encoder",
                    elem_classes=["settings-choice"], interactive=True,
                    value=_saved_merge_encoder(_UI_SETTINGS))
                with gr.Row(elem_classes=["settings-pair"]):
                    with gr.Column(min_width=220):
                        prep_target_clips = gr.Number(
                            label="目标切片数", elem_id="target_clips", interactive=True,
                            minimum=0, maximum=9999, step=1, precision=0,
                            value=_saved_prep_target(_UI_SETTINGS),
                            info="0 按相似度合并")
                    with gr.Column(min_width=220):
                        merge_threshold = _prep_slider('merge_threshold', '合并相似度', '0 最宽松',
                                                       interactive=_saved_prep_target(_UI_SETTINGS) == 0)
            with gr.Accordion("质量筛选", open=False, elem_classes=["quality-filters"]):
                use_black = gr.Checkbox(value=_PREP_CHECKS['use_black'], elem_id='use_black', label='去掉黑屏')
                black_th = _prep_slider('black_th', '黑屏识别范围')
                use_freeze = gr.Checkbox(value=_PREP_CHECKS['use_freeze'], elem_id='use_freeze', label='去掉静止画面')
                freeze_d = _prep_slider('freeze_d', '静止时长（秒）')
                use_blur = gr.Checkbox(value=_PREP_CHECKS['use_blur'], elem_id='use_blur', label='去掉模糊画面')
                blur_th = _prep_slider('blur_th', '模糊识别范围')
                use_motion = gr.Checkbox(value=_PREP_CHECKS['use_motion'], elem_id='use_motion', label='去掉剧烈晃动')
                motion_sensitivity = _prep_slider('motion_sensitivity', '晃动敏感度', '0 仍筛选')
                repeat_strength = _prep_slider('repeat_strength', '画面去重强度', '0 关闭')

        with _settings_panel("route_pop_wrap"):
            if SCENE_LAB:
                advanced_mode = gr.Radio(
                    ROUTE_CHOICES, label="处理方式", elem_id="advanced_mode",
                    elem_classes=["settings-choice"], interactive=False, value=_INITIAL_ROUTE["label"])
                route_summary = gr.Markdown(_INITIAL_ROUTE["summary"], visible=bool(_INITIAL_ROUTE["summary"]),
                                            elem_classes=["modal-desc"])
            else:
                route_desc = gr.Markdown(_INITIAL_ROUTE["description"], visible=bool(_INITIAL_ROUTE["description"]),
                                         elem_classes=["modal-desc"])
            with gr.Group(visible=_INITIAL_ROUTE["asr"]) as b_box:
                asr_model = gr.Textbox(value=config.get_asr_model(), interactive=False, label="语音识别模型")
            with gr.Column(min_width=0, elem_classes=["settings-stack"]):
                local_model = gr.Dropdown(
                    label="本地模型", elem_id="local_model", choices=_LOCAL_CHOICES,
                    interactive=True, allow_custom_value=False, filterable=False,
                    visible=_INITIAL_ROUTE["local"], **_saved_local_model(_UI_SETTINGS))
                with gr.Row(elem_classes=["cloud-pair"]):
                    initial_owner = config.current_provider()
                    initial_model = _provider_model(initial_owner)
                    provider = gr.Dropdown(
                        label="云端服务商", visible=_INITIAL_ROUTE["cloud"], elem_id="advanced_provider",
                        interactive=True, filterable=False, min_width=190,
                        choices=list(PROVIDER_LABELS.values()), value=PROVIDER_LABELS[initial_owner])
                    api_key_in = _key_box("advanced_api_key", _INITIAL_ROUTE["cloud"])
                with gr.Row(visible=_INITIAL_ROUTE["cloud"], elem_classes=["model-row"]) as model_row:
                    model_sel = gr.Dropdown(
                        label="模型", choices=[initial_model], value=initial_model,
                        min_width=0, interactive=True, allow_custom_value=True)
                    model_refresh = gr.Button("刷新", icon=_icon("reset"), scale=0, min_width=78,
                                              elem_id="model_refresh")
            if SCENE_LAB:
                advanced_overwrite_track = _overwrite_checkbox("advanced_overwrite_track")
            else:
                auto = gr.Checkbox(label="自动选片并生成成片", elem_id="advanced_auto", interactive=True,
                                   visible=_INITIAL_ROUTE["supports_auto"], value=_INITIAL_ROUTE["automatic"])
            with gr.Group(visible=_INITIAL_ROUTE["interval"],
                          elem_classes=["manual-only"] if _INITIAL_ROUTE["supports_auto"] else []) as cd_box:
                interval = gr.Number(label="取样间隔（秒）", interactive=True, value=_INITIAL_MANUAL["interval"],
                                     info="0 自动")
            with gr.Row(visible=_INITIAL_ROUTE["targets"],
                        elem_classes=["settings-pair"] if SCENE_LAB else ["manual-only", "settings-pair"]) as d_box:
                with gr.Column(min_width=220, elem_classes=["target-option"]):
                    auto_clips = gr.Checkbox(label="自动", elem_id="auto_clips", interactive=True,
                                             value=_target_auto(_UI_SETTINGS, "auto_clips"))
                    target_clips = gr.Slider(
                        *_MANUAL_FIELDS["target_clips"][:2], step=1, elem_id="clip_count",
                        elem_classes=["settings-slider"], interactive=not auto_clips.value,
                        value=_INITIAL_MANUAL["target_clips"], label="片段数量上限" if SCENE_LAB else "目标片段数")
                with gr.Column(min_width=220, elem_classes=["target-option"]):
                    auto_duration = gr.Checkbox(label="自动", elem_id="auto_duration", interactive=True,
                                                value=_target_auto(_UI_SETTINGS, "auto_duration"))
                    target_duration = gr.Slider(
                        *_MANUAL_FIELDS["target_duration"][:2], step=1 if SCENE_LAB else 5, elem_id="clip_duration",
                        elem_classes=["settings-slider"], interactive=not auto_duration.value,
                        value=_INITIAL_MANUAL["target_duration"], label="总时长上限（秒）" if SCENE_LAB else "目标总时长（秒）")
            if SCENE_LAB:
                with gr.Accordion("性能", open=False, visible=_INITIAL_ROUTE["local"],
                                  elem_classes=["quality-filters"]) as route_details:
                    wemm_batch = gr.Checkbox(label="批量生成", elem_id="wemm_batch",
                                             visible=_INITIAL_ROUTE["local"], interactive=False,
                                             value=_UI_SETTINGS.get("wemm_batch") is not False)

        # 项目删除确认（标签 ✕ → 确认框；复用 pop-wrap/modal-card 机制）
        with gr.Group(elem_id="task_del_pop_wrap",
                      elem_classes=["pop-wrap", "pop-hidden"]):
            with gr.Group(elem_classes=["modal-card"]):
                with gr.Row(elem_classes=["modal-head"]):
                    gr.Markdown("**删除项目**")
                    gr.Button("关闭", icon=_icon("x"), elem_classes=["pop-close"],
                              size="sm", scale=0, min_width=30)
                with gr.Column(elem_classes=["modal-body"]):
                    gr.HTML("<div id='task_del_msg' class='task-del-msg'>"
                            "轨道和切片将一并删除，未保存的修改会丢失。</div>")
                    with gr.Row():
                        task_del_cancel = gr.Button(
                            "取消", elem_id="task_del_cancel",
                            elem_classes=["btn-confirm"])
                        task_del_ok = gr.Button(
                            "删除", elem_id="task_del_ok",
                            elem_classes=["btn-amber-ghost"])

        # 项目重命名（标签右键 → 输入新名 + 确认/取消）
        with gr.Group(elem_id="task_rename_pop_wrap",
                      elem_classes=["pop-wrap", "pop-hidden"]):
            with gr.Group(elem_classes=["modal-card"]):
                with gr.Row(elem_classes=["modal-head"]):
                    gr.Markdown("**重命名项目**")
                    gr.Button("关闭", icon=_icon("x"), elem_classes=["pop-close"],
                              size="sm", scale=0, min_width=30)
                with gr.Column(elem_classes=["modal-body"]):
                    task_rename_input = gr.Textbox(
                        label="新名称", lines=1,
                        elem_id="task_rename_input")
                    with gr.Row():
                        task_rename_cancel = gr.Button(
                            "取消", elem_id="task_rename_cancel",
                            elem_classes=["btn-confirm"])
                        task_rename_ok = gr.Button(
                            "确认", elem_id="task_rename_ok",
                            elem_classes=["btn-amber-ghost"])

        # 隐藏桥接组件
        tl_idx = gr.Textbox(elem_id="tl_idx", lines=1,
                           elem_classes=["tl-hidden"],
                           container=False, label="tl_idx",
                           show_label=False)
        tl_edit = gr.Textbox(elem_id="tl_edit",
                             elem_classes=["tl-hidden"],
                             container=False, label="tl_edit",
                             show_label=False, lines=1)
        if SCENE_LAB:
            manual_probe = gr.Textbox(elem_id='manual_probe', elem_classes=['tl-hidden'],
                                      show_label=False, container=False, lines=1)
            manual_ready = gr.Textbox(elem_id='manual_ready', elem_classes=['tl-hidden'],
                                      show_label=False, container=False, lines=1, interactive=False)
            manual_stage = gr.State(None)
        kf_edit = gr.Textbox(elem_id="kf_edit",
                             elem_classes=["tl-hidden"],
                             container=False, label="kf_edit",
                             show_label=False, lines=1)
        tl_sync = gr.Textbox(elem_id="tl_sync",
                             elem_classes=["tl-hidden"],
                             container=False, label="tl_sync",
                             show_label=False, lines=1)
        task_idx = gr.Textbox(elem_id="task_idx",
                              elem_classes=["tl-hidden"],
                              container=False, label="task_idx",
                              show_label=False, lines=1)
        frame_request = gr.Textbox(elem_id='frame_request', elem_classes=['tl-hidden'],
                                   container=False, show_label=False, lines=1)
        frame_reply = gr.Textbox(elem_id='frame_reply', elem_classes=['tl-hidden'],
                                 container=False, show_label=False, lines=1, interactive=False)
        # 只发布本页 load 恢复值或保存成功的值，不用服务启动时的旧值裁剪历史。
        undo_limit_value = gr.Textbox(elem_id="undo_limit_value", elem_classes=["tl-hidden"],
                                      container=False, show_label=False, lines=1, interactive=False)
        # 轨道右键删除桥（轨道名列 → on_del_track）
        track_del = gr.Textbox(elem_id="track_del",
                               elem_classes=["tl-hidden"],
                               container=False, label="track_del",
                               show_label=False, lines=1)
        # 项目删除桥（✕ 确认后 task id → on_del_task）
        task_del = gr.Textbox(elem_id="task_del",
                              elem_classes=["tl-hidden"],
                              container=False, label="task_del",
                              show_label=False, lines=1)
        # 项目重命名桥（{id, name} → on_task_rename）
        task_rename = gr.Textbox(elem_id="task_rename",
                                 elem_classes=["tl-hidden"],
                                 container=False, label="task_rename",
                                 show_label=False, lines=1)
        # 服务端→JS 单向信箱：预处理覆盖剪辑轨时把旧切片快照放这里，
        # JS poll 读取推入撤销栈（带 nonce 防重复消费）。
        # 不走 tl_html 偷渡——实测 gradio 前端会把 div 吃掉不渲染
        undo_push = gr.Textbox(elem_id="undo_push",
                               elem_classes=["tl-hidden"],
                               container=False, label="undo_push",
                               show_label=False, lines=1)
        # 项目栏「+」新增项目桥（→ add_project）
        task_add = gr.Textbox(elem_id="task_add",
                              elem_classes=["tl-hidden"],
                              container=False, label="task_add",
                              show_label=False, lines=1)
        # 片段信息表：精确剪点、分类、四维评分与描述一次提交。
        clip_edit = gr.Textbox(elem_id="clip_edit",
                               elem_classes=["tl-hidden"],
                               container=False, label="clip_edit",
                               show_label=False, lines=1)
        clip_assess = gr.Textbox(elem_id="clip_assess", elem_classes=["tl-hidden"],
                                 container=False, label="clip_assess", show_label=False, lines=1)
        # EDL 导出桥（后端写 JSON → 前端弹系统保存对话框）
        track_request = gr.Textbox(elem_id="track_request", elem_classes=["tl-hidden"],
                                   container=False, show_label=False, lines=1)
        track_out = gr.File(visible="hidden", interactive=False, elem_id="track_out")
        project_command = gr.Textbox(elem_id="project_command", elem_classes=["tl-hidden"],
                                     show_label=False, container=False, lines=1)
        project_reply = gr.Textbox(elem_id="project_reply", elem_classes=["tl-hidden"],
                                   show_label=False, container=False, lines=1, interactive=False)
        project_commit = gr.Textbox(elem_id="project_commit", elem_classes=["tl-hidden"],
                                    show_label=False, container=False, lines=1)
        project_committed = gr.Textbox(elem_id="project_committed", elem_classes=["tl-hidden"],
                                       show_label=False, container=False, lines=1, interactive=False)
        edl_out = gr.Textbox(elem_id="edl_out",
                             elem_classes=["tl-hidden"],
                             container=False, label="edl_out",
                             show_label=False, lines=1)
        file_notice = gr.Textbox(elem_id="file_notice", elem_classes=["tl-hidden"],
                                 show_label=False, container=False, lines=1, interactive=False)
        # 轨道整组写回桥（轨道增删撤销/重做 → on_tl_tracks_sync）
        tl_tracks_sync = gr.Textbox(elem_id="tl_tracks_sync",
                                    elem_classes=["tl-hidden"],
                                    container=False, label="tl_tracks_sync",
                                    show_label=False, lines=1)

    outs = {"frame_reply": frame_reply, "log": log_all, "todos": log_all,        # 日志三合一
            "start_btn": start_btn,
            "p_run": p_run,                 # 高级处理期间交叉禁用预处理
            "render_btn": render_btn,
            "agent_state": agent_state,
            "agent_prog": agent_prog,       # build82 进度条
            "monitor": monitor,
            "clip_info": clip_info, "thoughts": log_all,
            "tl_html": tl_html, "tl_state": tl_state,
            "track_sel": track_sel, "task_tabs": task_tabs,
            "edl_out": edl_out,
            "undo_push": undo_push,
            "video": video, "vid_acc": vid_acc,
            "prep_state": prep_state,
            "export_btn": export_btn}
    p_outs = {"p_log": log_all, "p_stats": log_all, "agent_prog": agent_prog,
              "p_state": p_state, "p_run": p_run,
              "start_btn": start_btn,       # 预处理期间交叉禁用高级处理
              "prep_state": prep_state,
              "render_btn": render_btn, "export_btn": export_btn,
              # 去重写回：视频源/监视器/视频源卡片标题（send_to_editing 产出）
              "video": video, "monitor": monitor, "vid_acc": vid_acc,
              # 时间轴全家桶（tl_state/tl_html/track_sel/task_tabs）
              "tl_state": tl_state, "tl_html": tl_html,
              "track_sel": track_sel, "task_tabs": task_tabs,
              "undo_push": undo_push,
              "clip_info": clip_info}

    def wrap(fn, mapping=None):
        """把函数产出的字符串键 dict 映射为组件对象键；组件键原样透传。
        防御：非 dict 的产出（如误返回字符串）跳过不炸。
        多个键映射到同一组件（日志三合一）时：字符串值按段落分隔头拼接。
        注意必须 functools.wraps 保留原签名——否则 gradio 的 special_args
        看不到 progress=gr.Progress() 参数，自定义进度条消息发不出来。"""
        m = mapping or outs
        head = {"todos": "── 待办 ──",
                "p_log": "── 预处理 ──", "p_stats": "── 预处理统计 ──"}

        @functools.wraps(fn)
        def inner(*args):
            result = fn(*args)
            if isinstance(result, dict):
                # Gradio 流结束会重发最后一帧。手编历史只能投递一次，不能再覆盖新卡片。
                result = (result, {"tl_state": gr.skip()}) if fn is on_clip_edit else (result,)
            for upd in result:
                if not isinstance(upd, dict):
                    continue
                out = {}
                for k, v in upd.items():
                    # build69 用户：思考段不进日志（噪音），直接丢弃
                    if k == "thoughts":
                        continue
                    comp = m.get(k, k)
                    if isinstance(comp, str):
                        print(f"[dbg] UNMAPPED str key '{comp}' in "
                              f"{fn.__name__}", flush=True)
                    if comp in out and isinstance(out[comp], str) \
                            and isinstance(v, str):
                        # 日志合并：同一次产出里多个段落键 → 分隔头拼接
                        out[comp] = out[comp] + "\n\n" + \
                            head.get(k, "") + "\n" + v
                    else:
                        out[comp] = v
                try:
                    yield out
                except GeneratorExit:
                    # for 不像 yield from 会传递 close；心跳的异常帧还能持有后台任务。
                    if fn in (run_preprocess, start_handler, on_clip_assess):
                        result.close()
                    raise
        return inner

    # 预处理（输入 = 左栏「视频源」已上传的视频；完成后自动送入剪辑）
    p_run.click(wrap(run_preprocess, p_outs),
                [video, p_strategy, scene_th, smart_th, min_clip_d, max_clip_d,
                 use_black, black_th, use_freeze, freeze_d,
                 use_blur, blur_th, use_motion, motion_sensitivity, tl_state,
                 repeat_strength, merge_threshold, merge_encoder, prep_target_clips, merge_enabled],
                [log_all, p_state, p_run, start_btn, prep_state, agent_prog,
                 monitor, tl_html, tl_state, track_sel, task_tabs,
                 render_btn, export_btn, clip_info, undo_push],
                js="""(...args) => {
                    // Gradio 会在 Python 回调前校验隐藏的 Number。只改此次请求，不写回表单。
                    if (args[19] === false || args[17] === 'none') args[18] = 0;
                    return args;
                }""",
                show_progress="hidden")   # 进度浮层不覆盖监视器/时间轴
    # 换视频即清空预处理旧结果（含已送入剪辑的 State）；无旧结果不动日志
    video.change(wrap(clear_prep_outputs, p_outs), [p_state, prep_state, video],
                 [log_all, p_state, prep_state, vid_acc])
    # 剪辑页
    # 不监听 input/change：输入 100 时不能拿中间的 1 或 10 去裁剪历史。
    # 关闭、切换面板时 showPopup 先让数字框失焦。跳过 Number 的四舍五入，按原值校验。
    gr.on([undo_limit.submit, undo_limit.blur], _apply_undo_limit, [undo_limit, undo_preference], [undo_limit_value],
          preprocess=False, queue=True, trigger_mode="always_last", concurrency_id='undo_limit',
          concurrency_limit=1, show_progress="hidden", api_visibility="private")
    # 只保存用户输入；load 回填和 visible 更新不能回写启动时的旧值。
    manual_inputs = [(interval, "interval"), (target_clips, "target_clips"),
                     (target_duration, "target_duration")]
    target_switches = [(auto_clips, "auto_clips", target_clips), (auto_duration, "auto_duration", target_duration)]
    overwrite_controls = [general_overwrite_track, advanced_overwrite_track] if SCENE_LAB else []
    if SCENE_LAB:
        overwrite_request = gr.Textbox(visible="hidden", interactive=False, container=False)
        overwrite_seq = gr.State(0)
        # 浏览器内立即镜像，只监听用户 input；load 和对侧赋值都不会再触发。
        for control, peer in zip(overwrite_controls, reversed(overwrite_controls)):
            control.input(fn=None, inputs=[control], outputs=[peer, overwrite_request],
                          js="""value => {
                              const seq = globalThis.__nleOverwriteSeq = (globalThis.__nleOverwriteSeq ?? 0) + 1;
                              return [value, JSON.stringify([seq, value])];
                          }""", queue=False, trigger_mode="multiple", show_progress="hidden")
        overwrite_request.change(_save_overwrite_track, [overwrite_request, overwrite_seq], [overwrite_seq],
                                 trigger_mode="multiple", concurrency_limit=1, show_progress="hidden",
                                 api_visibility="private")
    for control, name, slider in target_switches:
        control.input(functools.partial(_select_target_auto, name), [control], [slider],
                      trigger_mode="always_last", concurrency_id=name, concurrency_limit=1,
                      show_progress="hidden", api_visibility="private")
    legacy_controls = [] if SCENE_LAB else [auto]
    route_outputs = [route_mode, b_box, cd_box, d_box, *legacy_controls,
                     route_details if SCENE_LAB else route_desc, local_model, provider, api_key_in, model_row, cloud_shown]
    if SCENE_LAB:
        route_outputs.extend([route_summary, wemm_batch])
        wemm_batch.input(_save_wemm_batch, [wemm_batch], None, trigger_mode="always_last",
                         concurrency_id="wemm_batch", concurrency_limit=1, show_progress="hidden",
                         api_visibility="private")
        route_handler, start_handler = _scene_callbacks(_select_route, run_agent)
        route_inputs = [route, route_mode]
        route_triggers = [route.input, advanced_mode.input]
    else:
        route_handler, start_handler = _select_route, run_agent
        route_inputs = [route, auto, route_mode]
        route_triggers = [route.input, auto.input]
    prep_inputs = (scene_th, smart_th, min_clip_d, max_clip_d, use_black, black_th, use_freeze,
                   freeze_d, use_blur, blur_th, use_motion, motion_sensitivity, repeat_strength, merge_threshold)
    prep_groups = [prep_desc, prep_scene_group, prep_smart_group, prep_len_group]
    # 评估请求只取模型标识。密钥只允许自己的 submit 读取。
    assess_fields = [assess_local, assess_provider, assess_model]
    app.load(_restore_route, None, [route, route_cfg_btn, *([advanced_mode] if SCENE_LAB else []),
                                   *route_outputs, model_sel,
                                   *(comp for comp, _ in manual_inputs), auto_clips, auto_duration,
                                   *overwrite_controls, undo_limit, undo_limit_value, undo_preference,
                                   p_strategy, prep_cfg_btn, *prep_groups, *prep_inputs,
                                   merge_enabled, merge_encoder, merge_options, merge_minimum, prep_target_clips,
                                   assess_cfg_btn, assess_mode, *assess_fields, assess_model_owner, assess_api_key],
             queue=False, show_progress="hidden", api_visibility="private")
    assess_save = dict(trigger_mode="always_last", show_progress="hidden", api_visibility="private",
                       concurrency_id="assessment_settings", concurrency_limit=1)
    clear_assess = "value => { globalThis.NLE?.clearKey?.('assess_api_key'); return [value]; }"
    assess_mode.input(_select_assess_mode, [assess_mode], [*assess_fields, assess_api_key], js=clear_assess, **assess_save)
    assess_local.input(lambda m: _save_setting("assess_local", m) if m in _LOCAL_CHOICES else None,
                       [assess_local], None, **assess_save)
    assess_provider.input(_select_assess_provider, [assess_provider],
                          [assess_model, assess_model_owner, assess_api_key], js=clear_assess, **assess_save)
    assess_model.input(_select_assess_model, [assess_model, assess_provider, assess_model_owner],
                       None, **assess_save)
    if SCENE_LAB:
        # 只镜像用户输入，不让迟到的显隐回包写回两个选择器。即便中间的本地
        # 选择被合并，也要在本页清空口令；不把口令作为事件输入。
        for control, peer in ((route, advanced_mode), (advanced_mode, route)):
            control.input(fn=None, inputs=[control], outputs=[peer, api_key_in],
                          js="""label => {
                              globalThis.NLE?.clearKey?.('advanced_api_key');
                              const q = globalThis.__nleRouteMode ??= {};
                              q.picked = label;
                              return [label, label === '本地小模型' ? '' : {__type__: 'update'}];
                          }""", queue=False, trigger_mode="multiple", show_progress="hidden",
                          api_visibility="private")
    # 同一轮点击可能在 always_last 登记请求前一起触发；服务端只能按到达顺序排队。
    # 本页上次回包后才发下一条。只缓存路线输入，不接收 Gradio 附带的输出控件值。
    route_change = gr.on(
        route_triggers, route_handler, route_inputs, route_outputs,
        queue=True, concurrency_id="route_mode", concurrency_limit=1,
        trigger_mode="always_last", show_progress="hidden",
        js="""async (...args) => {
            const q = globalThis.__nleRouteMode ??= {};
            q.latest = args.slice(0, %d);
            const pending = q.tail;
            let release;
            q.tail = new Promise(resolve => { release = resolve; });
            await pending;
            q.release = release;
            return ['picked' in q ? q.picked : q.latest[0], ...q.latest.slice(1)];
        }""" % len(route_inputs))
    # then 在成功和失败后都执行；仅在前端放行，不占用长任务队列。
    route_change.then(fn=None, js="() => { globalThis.__nleRouteMode?.release?.(); }", queue=False)
    for _c, _k in manual_inputs:
        _persist(_c, _k, _save_manual)
    for _c in prep_inputs:
        _persist(_c, _c.elem_id, _save_prep)
    preference_event = dict(queue=True, trigger_mode='always_last', concurrency_limit=1,
                            show_progress='hidden', api_visibility='private')
    local_model.input(_select_local_model, [local_model], [local_model], **preference_event)
    _persist(merge_encoder, 'merge_encoder', _save_prep)
    merge_enabled.input(_select_merge_enabled, [merge_enabled, merge_encoder],
                        [merge_options, merge_minimum, min_clip_d],
                        concurrency_id='preference:merge_encoder', **preference_event)
    prep_target_clips.input(_select_prep_target, [prep_target_clips], [merge_threshold],
                            preprocess=False, **preference_event)
    p_strategy.input(_select_prep_strategy, [p_strategy], prep_groups, **preference_event)
    # 口令提交不走通用日志/生成器，不排入长任务队列。切换服务商只清空和更新本地选项。
    cloud_inputs = [provider, route, cloud_shown]
    key_submit = dict(queue=False, show_progress="hidden", api_visibility="private")
    app.unload(_discard_page_keys)
    api_key_in.submit(update_api_key, [api_key_in, *cloud_inputs], [api_key_in], **key_submit)
    assess_api_key.submit(_submit_assess_key, [assess_api_key, assess_provider, assess_mode, assess_model_owner],
                          [assess_api_key], **key_submit)
    provider.input(switch_provider, cloud_inputs, [api_key_in, model_sel, log_all],
                   js="(p, r, shown) => { globalThis.NLE?.clearKey?.('advanced_api_key'); return [p, r, shown]; }",
                   **preference_event)
    model_refresh.click(fetch_models, cloud_inputs, [model_sel], api_visibility="private")
    model_sel.input(wrap(select_model), [model_sel, *cloud_inputs], [log_all])
    # 开始运行取点击当下的选择，不等偏好保存，也不依赖下拉框已完成镜像。
    start_btn.click(wrap(start_handler),
                    [video, route, interval, target_clips, target_duration,
                     *legacy_controls, prep_state, tl_state, local_model, auto_clips, auto_duration,
                     *([provider, model_sel, advanced_overwrite_track, wemm_batch] if SCENE_LAB else [])],
                    list(dict.fromkeys(outs.values())),
                    js="""(...args) => {
                        const q = globalThis.__nleRouteMode;
                        if (q && 'picked' in q) args[1] = q.picked;
                        return args;
                    }""" if SCENE_LAB else None,
                    show_progress="hidden")   # build68：黄进度框不盖时间轴
    render_btn.click(wrap(render_edited), [tl_state],
                     [clip_info, monitor, tl_state, tl_html,
                      track_sel, task_tabs, render_btn, export_btn, log_all, agent_prog],
                     show_progress="hidden")   # 渲染时不在时间轴上弹黄色进度框
    # 选片与写轨按到达顺序处理，防止两份旧 State 分别覆盖选区、历史或新评分。
    timeline_queue = dict(concurrency_id="timeline_write", concurrency_limit=1)
    if SCENE_LAB:
        # 与换源串行，避免上传尚未提交时切到本地读到空工作区。只响应用户输入，
        # 不响应页面加载或设置面板的可见性更新。
        gr.on([route.input, local_model.input], _warm_route, [route, local_model, tl_state],
              None, trigger_mode="always_last", show_progress="hidden", api_visibility="private",
              **timeline_queue)
        advanced_mode.input(lambda label, model, state: _warm_route(label, model, state),
                            [advanced_mode, local_model, tl_state], None, trigger_mode="always_last",
                            show_progress="hidden", api_visibility="private", **timeline_queue)
        app.unload(_discard_wemm)
        manual_probe.change(_probe_manual, [manual_probe, tl_state], [manual_stage, manual_ready],
                            trigger_mode='always_last', concurrency_limit=2, show_progress='hidden',
                            api_visibility='private')
        manual_ready.change(_commit_manual, [manual_ready, manual_stage, tl_state], [tl_state, tl_html],
                            trigger_mode='always_last', show_progress='hidden', api_visibility='private',
                            **timeline_queue)
    # 慢请求不登记任何工作区输出，也不占用用户取消后继续编辑的写队列。
    project_command.change(project_action, [project_command, tl_state, project_stage],
                           [project_reply, project_stage], trigger_mode="multiple", concurrency_limit=2,
                           show_progress="hidden", api_visibility="private")
    project_commit.change(commit_project, [project_commit, tl_state, project_stage],
                          [project_committed, video, monitor, tl_state, tl_html, track_sel, task_tabs,
                           clip_info, render_btn, export_btn, agent_state, p_state, prep_state,
                           assess_cursor, undo_push, agent_prog],
                          trigger_mode="once", show_progress="hidden", api_visibility="private", **timeline_queue)
    tl_idx.change(wrap(on_tl_click), [tl_idx, tl_state],
                  [tl_state, clip_info], show_progress="hidden", **timeline_queue)
    tl_edit.change(wrap(on_tl_edit), [tl_edit, tl_state, assess_cursor],
                   [tl_state, tl_html, clip_info,
                    track_sel, render_btn, export_btn, undo_push], **timeline_queue)
    kf_edit.change(wrap(on_kf_edit), [kf_edit, tl_state],
                   [tl_state, tl_html, clip_info], **timeline_queue)
    tl_sync.change(wrap(on_tl_sync), [tl_sync, tl_state, assess_cursor],
                   [tl_state, tl_html, clip_info, render_btn, export_btn], **timeline_queue)
    track_sel.input(wrap(on_track_sel), [track_sel, tl_state],
                     [tl_state, tl_html, monitor, track_sel, clip_info,
                     render_btn, export_btn], show_progress="hidden", **timeline_queue)
    # 帧桥只有一次写入，回执必须和本次事件结束一起到达；否则连续撤销会抢在流结束前再次提交。
    @functools.wraps(on_frame_edit)
    def frame_result(*args):
        return {outs[k]: v for k, v in on_frame_edit(*args).items()}

    frame_request.change(frame_result, [frame_request, tl_state, assess_cursor],
                         [frame_reply, tl_state, tl_html, track_sel, render_btn, export_btn, clip_info, undo_push],
                         trigger_mode='multiple', api_visibility='private', show_progress='hidden', **timeline_queue)
    track_del.change(wrap(on_del_track), [track_del, tl_state],
                     [tl_state, tl_html, track_sel, monitor, render_btn,
                      export_btn, clip_info, undo_push], show_progress="hidden", **timeline_queue)
    task_del.change(wrap(on_del_task), [task_del, tl_state],
                    [tl_state, tl_html, task_tabs, track_sel, monitor,
                     render_btn, export_btn, clip_info, log_all,
                     video, vid_acc, prep_state, assess_cfg_btn],
                    show_progress="hidden", **timeline_queue)
    task_rename.change(wrap(on_task_rename), [task_rename, tl_state],
                       [tl_state, task_tabs], show_progress="hidden", **timeline_queue)
    task_add.change(wrap(add_project), [task_add, tl_state, video],
                    [tl_state, task_tabs, tl_html, track_sel, monitor,
                     render_btn, export_btn, clip_info, log_all],
                    show_progress="hidden", **timeline_queue)
    clip_edit.change(wrap(on_clip_edit), [clip_edit, tl_state, assess_cursor],
                     [tl_state, tl_html, clip_info, undo_push], trigger_mode="multiple",
                     show_progress="hidden", **timeline_queue)
    # NLE push 合成的 DOM 事件在 Gradio 6.32 只触发 change。重复请求交给项目锁立即拒绝。
    clip_assess.change(wrap(on_clip_assess),
                       [clip_assess, tl_state, assess_mode, *assess_fields, assess_model_owner, assess_cursor],
                       [assess_cfg_btn, log_all, tl_state, tl_html, clip_info, undo_push, agent_prog],
                       trigger_mode="multiple", concurrency_limit=None, show_progress="hidden")
    export_btn.click(wrap(on_export_edl, {"edl_out": edl_out, "file_notice": file_notice}),
                     [tl_state], [edl_out, file_notice])
    track_request.change(download_track, [track_request, tl_state], [track_out, file_notice, agent_prog],
                         show_progress="hidden", concurrency_limit=1).then(
        fn=None, inputs=[track_out, track_request], queue=False,
        js="(file, request) => window.NLE.receiveVideo(file, request)")
    add_track_btn.click(wrap(on_add_track), [tl_state],
                        [tl_state, tl_html, track_sel, monitor, clip_info,
                         render_btn, export_btn, undo_push], **timeline_queue)
    tl_tracks_sync.change(wrap(on_tl_tracks_sync), [tl_tracks_sync, tl_state],
                          [tl_state, tl_html, track_sel, monitor,
                           render_btn, export_btn, clip_info], show_progress="hidden", **timeline_queue)
    task_idx.change(wrap(on_task_switch), [task_idx, tl_state],
                    [tl_state, tl_html, monitor, track_sel,
                     task_tabs, clip_info, render_btn, export_btn],
                    show_progress="hidden", **timeline_queue)
    # 上传/更换视频只加载到「源视频」默认轨；点上传组件自带 ✕ 时
    # 监视器/时间轴全复位 + 预处理 State 清空（合并原 ⌫ 按钮语义）
    upload = video.change(on_video_change, [video, prep_state, tl_state,
                                            *([route, local_model] if SCENE_LAB else [])],
                          [monitor, tl_state, tl_html, track_sel, task_tabs,
                           clip_info, prep_state, vid_acc, render_btn, export_btn,
                           p_run, start_btn, agent_state, agent_prog, assess_cfg_btn], **timeline_queue)
    upload.then(_upload_thumbnails, [tl_state], [tl_html],
                trigger_mode="always_last", show_progress="hidden")

import fastapi
import uvicorn

_fast = fastapi.FastAPI()
# Gradio 6.34 在挂载后也校验 /config 里的按钮图标。只放行实际使用的 SVG 文件，
# 不开放 icons 目录、其他资源或包源码；内联工具栏不需要文件访问权限。
_BUTTON_ICONS = [_icon(name) for name in ("settings", "clapperboard", "play", "download", "plus", "x", "reset")]
_fast = gr.mount_gradio_app(_fast, app, path="/", css=NLE_CSS + device_ui.CSS,
                            head=NLE_HEAD, allowed_paths=[RUNS_DIR, *_BUTTON_ICONS])

if __name__ == "__main__":
    # 启动或升级不自动清理已有工程的运行记录。
    try:
        uvicorn.run(_fast, host="127.0.0.1", port=globals().get('_LISTEN_PORT', 7860),
                    proxy_headers=False, access_log=False)
    finally:
        _discard_wemm()
