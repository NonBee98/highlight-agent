import fastapi
import functools
import html
import json
import math
import os
import re
import sys
import threading
import time
import tomllib
from .update_service import Updates
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from types import MethodType
import gradio as gr
from .advanced import agent_actions, scene_actions, scene_ui
from .frontend import (
    clip_details,
    clip_review,
    editor_events,
    editor_layout,
    editor_preferences,
    export_actions,
    frame_actions,
    frame_tools,
    project_actions,
    provider_settings,
    source_actions,
    timeline_state,
    timeline_updates,
    timeline_view,
    weight_ui,
)
from .preprocessing import prep_actions
from . import processing_jobs, upload_cache, workspace_sessions
from .agent import (
    HighlightAgent,
    ROUTE_CLASSES,
    acceleration as accel,
    config,
    device_ui,
    tools as T,
)
from .advanced import shot_tags as ST
from .agent.config import RUNS_DIR
from .agent.local_models import LOCAL_MODELS, WEMM
from .agent.model_devices import native_ai_issue
from .preprocessing.preprocess import (
    DEFAULTS as PREP_DEFAULTS,
    ModelPreparationError,
    preprocess_video,
)
from .agent.routes import run_route_d
from .agent.tools import DIMENSIONS
from .advanced.agent_actions import _local_events
from .frontend.clip_details import (
    _CARD_FIELDS,
    _DIM_LABELS,
    _SCENE_FIELDS,
    _SRC_LABEL,
    _clip_tags,
    _score_total,
    _score_values,
    _select_rows,
    _tag_choices,
    _with_custom_tags,
)
from .clip_notes import (
    _line_id,
    _manual_note,
    _merged_desc,
    _physical_line,
    _user_note,
    _with_physical,
    _without_fixed_line,
)
from .frontend.editor_preferences import (
    _merge_value,
    _persist,
    _prep_slider,
    _prep_target_value,
    _repeat_value,
    _saved_merge_enabled,
    _saved_prep_target,
    _scene_callbacks,
    _undo_limit_value,
    _valid_prep,
    _validate_merge_encoder,
)
from .frontend.editor_sessions import _local_editor, _model_session
from .frontend.export_actions import _download_snapshot, _file_notice
from .frontend.clip_gallery import GALLERY_HTML
from .frontend.nle_assets import NLE_CSS, NLE_JS
from .frontend.nle_processing import PROCESSING_CSS
from .preprocessing.prep_actions import _confirmed_clean_tail, _video_fingerprint
from .preprocessing.prep_defaults import (
    _MERGE_DEFAULT,
    _MERGE_ENCODERS,
    _MERGE_LABELS,
    _PREP_CHECKS,
    _PREP_SLIDERS,
)
from .processing_jobs import (
    TODO_ICON,
    _SCENE_TIME_WARNING,
    _bind_models,
    _cancel_drained,
    _clip_items,
    _fmt_event,
    _job_log,
    _model_update,
    _prog_html,
    _prog_text,
    _todo_md,
)
from .frontend.project_actions import _editor_root
from .frontend.provider_settings import _key_box, _write_env
from .advanced.scene_actions import _check_scene_anchors, _selection_summary
from .frontend.source_actions import _proxy_echo, _reject_track_change
from .frontend.timeline_state import (
    Clip,
    Task,
    Track,
    _active,
    _cur_task,
    _high_water,
    _local_stamp,
    _mark_track_write,
    _matches_track,
    _new_edit_track,
    _norm_clips,
    _range_clip,
    _replace_task,
    _scene_basis,
    _scene_can_recut,
    _selection,
    _set_selection,
    _source_track,
    _unique_track_name,
)
from .frontend.timeline_updates import _history_clips
from .frontend.timeline_view import (
    _EMPTY_CLIP_INFO,
    _TL_COLORS,
    _clip_info_reset,
    _ensure_thumb_strip,
    _frame_hint,
    _monitor_path,
    _render_task,
    _timeline_html,
    _tracksel_upd,
)


_editor = sys.modules[__name__]


def _bind(handler):
    """Bind one editor's controls without changing the callback signature Gradio inspects."""
    return MethodType(handler, _editor)


_run_simple_route = _bind(agent_actions._run_simple_route)
_run_agent_impl = _bind(agent_actions._run_agent_impl)
_agent_events = _bind(agent_actions._agent_events)
run_compare = _bind(agent_actions.run_compare)

_scene_card = _bind(clip_details._scene_card)
_probe_manual = _bind(clip_details._probe_manual)
_commit_manual = _bind(clip_details._commit_manual)
_manual_clip = _bind(clip_details._manual_clip)
_clip_update = _bind(clip_details._clip_update)
on_clip_edit = _bind(clip_details.on_clip_edit)
_clip_info_html = _bind(clip_details._clip_info_html)

_assessment_request = _bind(clip_review._assessment_request)
_assessed_clip = _bind(clip_review._assessed_clip)
_assess_worker = _bind(clip_review._assess_worker)
_assessment_task = _bind(clip_review._assessment_task)
_commit_assessment = _bind(clip_review._commit_assessment)
on_clip_assess = _bind(clip_review.on_clip_assess)

_select_merge_enabled = _bind(editor_preferences._select_merge_enabled)
_select_merge_encoder = _bind(editor_preferences._select_merge_encoder)
_save_merge_threshold = _bind(editor_preferences._save_merge_threshold)
_select_prep_target = _bind(editor_preferences._select_prep_target)
_read_settings = _bind(editor_preferences._read_settings)
_load_settings = _bind(editor_preferences._load_settings)
_save_settings = _bind(editor_preferences._save_settings)
_save_setting = _bind(editor_preferences._save_setting)
_save_wemm_batch = _bind(editor_preferences._save_wemm_batch)
_save_wemm_selection = _bind(editor_preferences._save_wemm_selection)
_model_proxy_panel = _bind(editor_preferences._model_proxy_panel)
_load_device = _bind(editor_preferences._load_device)
_save_device = _bind(editor_preferences._save_device)
_overwrite_checkbox = _bind(editor_preferences._overwrite_checkbox)
_save_overwrite_track = _bind(editor_preferences._save_overwrite_track)
_restore_undo_limit = _bind(editor_preferences._restore_undo_limit)
_apply_undo_limit = _bind(editor_preferences._apply_undo_limit)
_save_prep = _bind(editor_preferences._save_prep)
_route_state = _bind(editor_preferences._route_state)
_saved_route = _bind(editor_preferences._saved_route)
_valid_manual = _bind(editor_preferences._valid_manual)
_saved_manual = _bind(editor_preferences._saved_manual)
_target_auto = _bind(editor_preferences._target_auto)
_select_target_auto = _bind(editor_preferences._select_target_auto)
_save_manual = _bind(editor_preferences._save_manual)
_saved_local_model = _bind(editor_preferences._saved_local_model)
_route_visibility = _bind(editor_preferences._route_visibility)
_select_route = _bind(editor_preferences._select_route)
_select_local_model = _bind(editor_preferences._select_local_model)
_restore_route = _bind(editor_preferences._restore_route)
_assess_models = _bind(editor_preferences._assess_models)
_saved_assessment = _bind(editor_preferences._saved_assessment)
_assess_visibility = _bind(editor_preferences._assess_visibility)
_restore_assessment = _bind(editor_preferences._restore_assessment)
_select_assess_mode = _bind(editor_preferences._select_assess_mode)
_select_assess_provider = _bind(editor_preferences._select_assess_provider)
_select_assess_model = _bind(editor_preferences._select_assess_model)
_select_prep_strategy = _bind(editor_preferences._select_prep_strategy)
_prep_visibility = _bind(editor_preferences._prep_visibility)

on_export_edl = _bind(export_actions.on_export_edl)
_render_track = _bind(export_actions._render_track)
_encode_handoff = _bind(export_actions._encode_handoff)
_encode_mutex = _bind(export_actions._encode_mutex)
download_track = _bind(export_actions.download_track)
render_edited = _bind(export_actions.render_edited)
_render_edited_impl = _bind(export_actions._render_edited_impl)
confirm_render = _bind(export_actions.confirm_render)
_confirm_render_impl = _bind(export_actions._confirm_render_impl)

on_frame_edit = _bind(frame_actions.on_frame_edit)

_saved_merge_encoder = _bind(editor_preferences._saved_merge_encoder)
_run_preprocess_impl = _bind(prep_actions._run_preprocess_impl)
_preprocess_events = _bind(prep_actions._preprocess_events)
send_to_editing = _bind(prep_actions.send_to_editing)
clear_prep_outputs = _bind(prep_actions.clear_prep_outputs)

_retire_source = _bind(processing_jobs._retire_source)
_job_register = _bind(processing_jobs._job_register)
_job_finish = _bind(processing_jobs._job_finish)
_wemm_issue = _bind(processing_jobs._wemm_issue)
_legacy_wemm_issue = _bind(processing_jobs._legacy_wemm_issue)
_busy = _bind(processing_jobs._busy)
_job_stream = _bind(processing_jobs._job_stream)
job_cancel = _bind(processing_jobs.job_cancel)
on_job_cancel = _bind(processing_jobs.on_job_cancel)

_restored_workspace = _bind(project_actions._restored_workspace)
_open_target = _bind(project_actions._open_target)
commit_project = _bind(project_actions.commit_project)
project_action = _bind(project_actions.project_action)

_cloud_route = _bind(provider_settings._cloud_route)
_expire_page_keys = _bind(provider_settings._expire_page_keys)
_schedule_key_cleanup = _bind(provider_settings._schedule_key_cleanup)
_sweep_page_keys = _bind(provider_settings._sweep_page_keys)
_discard_page_keys = _bind(provider_settings._discard_page_keys)
_page_api_key = _bind(provider_settings._page_api_key)
_submit_provider_key = _bind(provider_settings._submit_provider_key)
update_api_key = _bind(provider_settings.update_api_key)
_submit_assess_key = _bind(provider_settings._submit_assess_key)
_provider_model = _bind(provider_settings._provider_model)
fetch_models = _bind(provider_settings.fetch_models)
select_model = _bind(provider_settings.select_model)
switch_provider = _bind(provider_settings.switch_provider)
_model_choices = _bind(provider_settings._model_choices)

_scene_events = _bind(scene_actions._scene_events)

_thumb_cache_dir = _bind(source_actions._thumb_cache_dir)
_warm_enabled = _bind(source_actions._warm_enabled)
_discard_wemm = _bind(source_actions._discard_wemm)
_prefetch_wemm = _bind(source_actions._prefetch_wemm)
_warm_route = _bind(source_actions._warm_route)
on_video_change = _bind(source_actions.on_video_change)
_upload_thumbnails = _bind(source_actions._upload_thumbnails)
on_add_track = _bind(source_actions.on_add_track)
on_task_switch = _bind(source_actions.on_task_switch)
on_track_sel = _bind(source_actions.on_track_sel)
on_del_track = _bind(source_actions.on_del_track)
on_tl_tracks_sync = _bind(source_actions.on_tl_tracks_sync)
on_del_task = _bind(source_actions.on_del_task)
add_project = _bind(source_actions.add_project)
on_task_rename = _bind(source_actions.on_task_rename)

_sanitize_user_edl = _bind(timeline_state._sanitize_user_edl)
_new_task_id = _bind(timeline_state._new_task_id)
_edit_state = _bind(timeline_state._edit_state)
_tracks_undo_msg = _bind(timeline_state._tracks_undo_msg)
_edl_undo_msg = _bind(timeline_state._edl_undo_msg)
_snap_edl_to_bounds = _bind(timeline_state._snap_edl_to_bounds)

_tl_update = _bind(timeline_updates._tl_update)
on_kf_edit = _bind(timeline_updates.on_kf_edit)
on_tl_sync = _bind(timeline_updates.on_tl_sync)
on_tl_edit = _bind(timeline_updates.on_tl_edit)
on_tl_click = _bind(timeline_updates.on_tl_click)

_tl_toolbar = _bind(timeline_view._tl_toolbar)
_task_tabs_html = _bind(timeline_view._task_tabs_html)
_selected_info = _bind(timeline_view._selected_info)
_render_btn_upd = _bind(timeline_view._render_btn_upd)
_export_btn_upd = _bind(timeline_view._export_btn_upd)
_btns_upd = _bind(timeline_view._btns_upd)

_ICONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "assets", "icons")


def _icon(name):
    return os.path.join(_ICONS_DIR, f"{name}.svg")


def _svg(name):
    with open(_icon(name), encoding="utf-8") as f:
        return f.read()


PROVIDER_LABELS = {k: v["label"] for k, v in config.PROVIDERS.items()}
PROVIDER_KEYS = {v: k for k, v in PROVIDER_LABELS.items()}
EDL_HEADERS = ["start", "end", "title", "reason", "event", "emotion",
               "visual", "completeness"]
_ROUTE_LABELS = {"b": "ASR 驱动", "c": "视觉打分", "d": "LLM Agent",
                 "e": "运动增强 Agent", "f": "本地小模型"}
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
_MERGE_ENCODER_DEFAULT = PREP_DEFAULTS["merge_encoder"] if _PORTABLE else "viclip"
_WIN_WARM = sys.platform == "win32" and os.environ.get("HIGHLIGHT_WIN_WARM") == "1"
if _WIN_WARM:
    from .preprocessing import motion
    motion.configure_ui_threads()
_LOCAL_CHOICES = (WEMM,) if SCENE_LAB or _NATIVE_DESKTOP else LOCAL_MODELS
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
TRANSPORT_HTML = (
    "<button class='tl-btn' data-act='prev' title='上一秒' aria-label='上一秒'>"
    + _svg("skip-back") + "</button>"
    "<button class='tl-btn' data-act='next' title='下一秒' aria-label='下一秒'>"
    + _svg("skip-forward") + "</button>"
    "<span class='nle-tc'><input class='nle-tc-in' type='text'"
    " value='00:00:00:00' title='秒数或时间码，回车跳转' aria-label='播放位置'"
    " spellcheck='false'><span class='nle-tc-sep'> / </span>"
    "<span class='nle-tc-dur'>00:00:00:00</span></span>")
NLE_HEAD = (f"<script>window.NLE_TC_HTML={json.dumps(TRANSPORT_HTML)};"
            f"window.NLE_PLAY_SVG={json.dumps(_svg('play'))};"
            f"window.NLE_PAUSE_SVG={json.dumps(_svg('pause'))};"
            f"{NLE_JS}</script>")
_task_seq = 0
_task_seq_lock = threading.Lock()
_TASK_JOBS = {}
_job_lock = threading.RLock()
_SETTINGS_FILE = os.path.join(config.ROOT_DIR, ".ui_settings.json")
editor_preferences.migrate_settings(RUNS_DIR, _SETTINGS_FILE)
_SETTINGS_LOCK = threading.Lock()
_UI_SETTINGS = _load_settings()


def run_preprocess(video, strategy, scene_sens, smart_th, min_clip_d, max_clip_d,
                   use_black, black_th, use_freeze, freeze_d,
                   use_blur, blur_th, use_motion, motion_sensitivity, tl_state=None,
                   repeat_strength=0.0, merge_threshold=None,
                   merge_encoder=_MERGE_ENCODER_DEFAULT, target_clips=0, merge_enabled=True,
                   progress=gr.Progress(), request: gr.Request = None):
    if callable(merge_enabled) or merge_enabled is None:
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


def run_agent(video, route, interval, target_clips, target_duration,
              auto, prep_state, tl_state=None, local_model=WEMM, progress=gr.Progress(),
              auto_clips=SCENE_LAB, auto_duration=SCENE_LAB, provider_label=None, cloud_model=None,
              overwrite_track=False, wemm_batch=True,
              request: gr.Request = None, *, wemm_selection="original"):
    # 旧调用在两个自动开关后直接传覆盖、批量和可选的 request。
    if type(provider_label) is bool:
        if isinstance(overwrite_track, gr.Request):
            request = overwrite_track
        overwrite_track, wemm_batch = provider_label, cloud_model is not False
        provider_label = cloud_model = None
    if SCENE_LAB:
        auto = False
        if ROUTE_KEY.get(route) == "f" and wemm_selection not in ("original", "extended"):
            yield {"log": "⚠️ 请选择 WeMM 选片版本。"}
            return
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
                               wemm_batch=wemm_batch is not False, request=request, wemm_selection=wemm_selection,
                               provider_label=provider_label, cloud_model=cloud_model)


_PAGE_KEYS = {}
_PAGE_KEY_LIMIT = 128
_PAGE_KEY_TTL = 30 * 60
_page_key_lock = threading.Lock()
_page_key_timer = None
_MODEL_CACHE = {}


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
_CLOUD_FRAMES = "向云端发送部分画面，可能收费。"
_CLOUD_SELECTION = "向云端发送部分画面和文字，可能收费。"
_ROUTE_NOTICES = {"b": "向云端发送音频和转写文字，可能收费。", "c": _CLOUD_FRAMES,
                  "d": _CLOUD_SELECTION, "e": _CLOUD_SELECTION, "f": ""}
_MANUAL_FIELDS = {"target_clips": (1 if SCENE_LAB else 2, 8, 4), "target_duration": (10, 60, 30),
                  "interval": (-math.inf, math.inf, 0)}
_INITIAL_ROUTE = _saved_route(_UI_SETTINGS)
_INITIAL_MANUAL = _saved_manual(_UI_SETTINGS)
_ASSESS_MODES = [("本地小模型", "local"), ("云端模型", "cloud")]
_ASSESS_LABEL = "设置"
_INITIAL_ASSESS = _saved_assessment(_UI_SETTINGS)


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
        pass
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
            tabs = [("general", "通用"), ("prep", "预处理"), ("route", "高级处理")]
            links = "".join(
                f'<button type="button" data-settings="{key}" '
                f'aria-pressed="{str(elem_id == key + "_pop_wrap").lower()}">{label}</button>'
                for key, label in tabs)
            gr.HTML(f'<nav class="settings-nav" aria-label="设置分类">{links}</nav>',
                    elem_classes=["settings-nav-wrap"])
            with gr.Column(min_width=0, elem_classes=["modal-body"]):
                yield


def _strategy_dropdown():
    p_strategy = gr.Dropdown(
        [("智能镜头切" if _SMART_CUT_AVAILABLE else "智能镜头切（缺依赖）", "smart_cut"),
         ("按场景变换切", "scene_cut"),
         ("按关键帧切", "keyframe_cut"),
         ("运动分析切", "motion_cut")],
        value=_INITIAL_PREP["strategy"], elem_id="p_strategy", interactive=False,
        label="预处理", show_label=False, scale=1, min_width=0)
    return p_strategy


def wrap(fn, mapping=None):
    m = mapping or _editor.outs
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
                if k == "thoughts":
                    continue
                comp = m.get(k, k)
                if isinstance(comp, str):
                    print(f"[dbg] UNMAPPED str key '{comp}' in "
                          f"{fn.__name__}", flush=True)
                if comp in out and isinstance(out[comp], str) \
                        and isinstance(v, str):
                    out[comp] = out[comp] + "\n\n" + \
                        head.get(k, "") + "\n" + v
                else:
                    out[comp] = v
            try:
                yield out
            except GeneratorExit:
                if fn in (run_preprocess, _editor.start_handler, on_clip_assess):
                    result.close()
                raise
    return inner


def build_editor(ui):
    with workspace_sessions.EditorBlocks(title="AI剪辑Demo", analytics_enabled=False) as editor:
        ui.app = editor
        editor.workspace_pages = workspace_sessions.Pages(ui)
        lease = gr.Textbox(elem_id="workspace_page", elem_classes=["tl-hidden"],
                           show_label=False, container=False, interactive=False)
        editor.load(editor.workspace_pages.register, None, lease, queue=False, show_progress="hidden", api_visibility="private")
        editor_layout.build_session_state(ui)
        with gr.Column(elem_id="nle-tab"):
            with gr.Row(elem_id="main_row"):
                editor_layout.build_left_sidebar(ui)
                editor_layout.build_monitor_and_timeline(ui)
                editor_layout.build_inspector(ui)
            editor_layout.build_general_settings(ui)
            editor_layout.build_prep_settings(ui)
            editor_layout.build_advanced_settings(ui)
            editor_layout.build_project_dialogs(ui)
            editor_layout.build_timeline_bridges(ui)
            editor_layout.build_project_bridges(ui)
        for component in (ui.video, ui.monitor, ui.track_out):
            component.GRADIO_CACHE = upload_cache.PageCache(component.GRADIO_CACHE)
        editor_events.map_component_outputs(ui)
        editor_events.connect_preprocessing(ui)
        editor_events.connect_preferences(ui)
        editor_events.connect_route_selection(ui)
        editor_events.connect_advanced_processing(ui)
        editor_events.connect_measurements(ui)
        editor_events.connect_project_and_timeline(ui)
        editor_events.connect_exports_and_uploads(ui)
    return editor


app = build_editor(_editor)
_fast = fastapi.FastAPI(lifespan=app.workspace_pages.lifespan)
_fast.add_middleware(workspace_sessions.EditorIndex)
_updates = Updates(app.workspace_pages, _SETTINGS_VERSION, globals().get('_LISTEN_PORT', 7860),
                   globals().get('_UPDATE_LEASE') if not _PORTABLE else None)
_updates.mount(_fast)
_fast.add_api_route('/editor/page', app.workspace_pages.receive, methods=['POST'], include_in_schema=False)
_fast.add_api_route('/editor/upload', app.workspace_pages.upload, methods=['POST'], include_in_schema=False)
_fast.add_api_route('/gradio_api/upload', upload_cache.unscoped, methods=['POST'], include_in_schema=False)
# 不开放 icons 目录、其他资源或包源码；内联工具栏不需要文件访问权限。
_BUTTON_ICONS = [_icon(name) for name in ("settings", "clapperboard", "play", "download", "plus", "x", "reset")]
_fast = gr.mount_gradio_app(_fast, app, path="/", css=NLE_CSS + PROCESSING_CSS + device_ui.CSS,
                            head=NLE_HEAD, allowed_paths=[RUNS_DIR, *_BUTTON_ICONS],
                            blocked_paths=[_SETTINGS_FILE, os.path.join(RUNS_DIR, '.ui_settings.json'),
                                           os.path.join(config.ROOT_DIR, '.editor-work')])

if __name__ == "__main__":
    try:
        _updates.serve(_fast)
    finally:
        _discard_wemm()