import gradio as gr
from . import lora_ui, update_ui, weight_ui
from ..agent import config, device_ui
from .clip_gallery import GALLERY_HTML
from .editor_preferences import (
    _prep_slider,
    _saved_merge_thresholds,
    _saved_prep_target,
    _saved_wemm_selection,
    _undo_limit_value,
)
from .editor_sessions import _local_editor
from .nle_shortcuts import shortcut_panel
from ..preprocessing.prep_defaults import _MERGE_ENCODERS, _PREP_CHECKS
from .provider_settings import _key_box
from .timeline_view import _EMPTY_CLIP_INFO, _timeline_html


def build_session_state(ui):
    ui.agent_state = gr.State()
    ui.cloud_shown = gr.State(ui._INITIAL_ROUTE["cloud"])
    ui.route_mode = gr.State((ui._INITIAL_ROUTE["label"], ui._INITIAL_ROUTE["automatic"]))
    ui.prep_state = gr.State(None)
    ui.p_state = gr.State(None)
    ui.tl_state = gr.State(None)
    ui.project_stage = gr.State({})  # 本会话的命令水位和一次性打开票据，不进入工作区或项目文件
    ui.assess_cursor = gr.State({})
    ui.undo_preference = gr.State({})  # 本页面已确认的撤销上限，与项目历史分开。


def build_left_sidebar(ui):
    with gr.Column(scale=0, min_width=300,
                   elem_classes=["nle-side"]):
        with gr.Accordion("视频源", open=True,
                          elem_id="vid_acc") as ui.vid_acc:
            ui.video = gr.File(label="导入视频", show_label=False,
                            file_types=["video"], interactive=True,
                            elem_id="video_src")
        with gr.Group(elem_classes=["side-box"]):
            gr.Markdown("**预处理**")
            with gr.Row(elem_id="prep_row"):
                ui.p_strategy = ui._strategy_dropdown()
                ui.prep_cfg_btn = gr.Button("预处理设置", scale=0, min_width=38,
                                         icon=ui._icon("settings"), interactive=False,
                                         elem_id="prep_cfg_btn")
            ui.p_run = gr.Button("开始预处理", variant="primary", elem_id="prep_start",
                              icon=ui._icon("play"),
                              elem_classes=["btn-run"])
        with gr.Group(elem_classes=["side-box"]):
            gr.Markdown("**高级处理**")
            with gr.Row(elem_id="route_row"):
                # 等本页 load 读完最新配置再允许操作，避免迟到的旧快照盖掉新输入。
                ui.route = gr.Dropdown(
                    ui.ROUTE_CHOICES,
                    value=ui._INITIAL_ROUTE["label"], interactive=False,
                    label="高级处理", scale=1, min_width=0, show_label=False)
                ui.route_cfg_btn = gr.Button(
                    "高级处理设置", scale=0, min_width=38, interactive=False,
                    icon=ui._icon("settings"),
                    elem_id="route_cfg_btn")
            ui.start_btn = gr.Button("开始高级处理", variant="primary", elem_id="advanced_start",
                                  icon=ui._icon("play"),
                                  elem_classes=["btn-run"])
        gr.HTML(GALLERY_HTML, elem_id="clip_gallery", min_width=0)
        ui.agent_prog = gr.HTML(value="", elem_id="agent_prog", visible="hidden")
        ui.render_btn = gr.Button(ui._RENDER_LABEL,
                               variant="secondary",
                               interactive=False,
                               icon=ui._icon("clapperboard"),
                               elem_id="render_btn", elem_classes=["btn-gray-ghost"])
        with gr.Row(elem_id="output_row"):
            ui.export_btn = gr.Button(ui._EXPORT_LABEL, variant="secondary", min_width=0,
                                   interactive=False, icon=ui._icon("download"),
                                   elem_id="export_btn", elem_classes=["btn-gray-ghost"])
            gr.HTML('<button type="button" id="download_track" disabled '
                    'title="当前轨全部切片（MP4）">'
                    + ui._svg("download") + '下载视频</button>', min_width=0,
                    elem_classes=["download-slot"])
        gr.HTML('<div class="project-actions">'
                '<button id="save_project" type="button" disabled title="保存工作区">保存项目</button>'
                '<button id="open_project" type="button" title="替换当前工作区">打开项目</button></div>',
                elem_id="project_row", min_width=0)
        ui.assess_cfg_btn = gr.Button(
            ui._ASSESS_LABEL, elem_id="assess_cfg_btn", interactive=False,
            icon=ui._icon("settings"), elem_classes=["btn-gray-ghost"])


def build_monitor_and_timeline(ui):
    with gr.Column(scale=1, elem_classes=["nle-center"]):
        with gr.Group(elem_id="monitor_tl_box"):
            with gr.Column(elem_id="monitor_wrap"):
                ui.monitor = gr.Video(show_label=False,
                                   interactive=False,
                                   elem_id="nle_monitor")
        with gr.Group(elem_id="tl_container"):
            ui.task_tabs = gr.HTML(ui._task_tabs_html(None),
                                elem_classes=["task-tabs-bar"])
            ui.tl_toolbar_html = gr.HTML(ui._tl_toolbar(),
                                      elem_classes=["tl-toolbar-bar"])
            with gr.Row(elem_classes=["tl-panel"]):
                with gr.Column(scale=0, min_width=100,
                               elem_classes=["tl-tracksel-box"]):
                    ui.track_sel = gr.Radio(
                        ["默认"], value="默认",
                        label="轨道",
                        elem_classes=["tl-tracksel"])
                    ui.add_track_btn = gr.Button(
                        "新轨道", size="sm", elem_id="new_edit_track",
                        icon=ui._icon("plus"),
                        variant="secondary")
                ui.tl_html = gr.HTML(_timeline_html([], 0), scale=1)


def build_inspector(ui):
    with gr.Column(scale=0, min_width=300,
                   elem_classes=["nle-side"]):
        ui.clip_info = gr.HTML(_EMPTY_CLIP_INFO, visible=True,
                            elem_id="clip_info", elem_classes=["gr-panel"])
        with gr.Accordion("日志", open=True, elem_id="log_acc"):
            ui.log_all = gr.Textbox(lines=1,
                                 autoscroll=True,
                                 interactive=False,
                                 label="日志", placeholder="暂无记录",
                                 elem_id="trace_log",
                                 show_label=False, container=False)


def build_general_settings(ui):
    with ui._settings_panel("general_pop_wrap"):
        with gr.Column(min_width=0, elem_classes=["detail-card", "detail-scan"]):
            gr.Markdown("**右键切片评估**",
                        elem_classes=["modal-desc"], elem_id="assess_heading")
            ui.assess_mode = gr.Radio(
                ui._ASSESS_MODES, label="右键切片评估", show_label=False, elem_id="assess_mode",
                elem_classes=["settings-choice"], interactive=True, value=ui._INITIAL_ASSESS["mode"])
            ui.assess_local = gr.Dropdown(
                ui._LOCAL_CHOICES, label="评估模型", elem_id="assess_local",
                value=ui._INITIAL_ASSESS["local"], visible=ui._INITIAL_ASSESS["mode"] == "local",
                interactive=True, allow_custom_value=False, filterable=False)
            with gr.Row(elem_classes=["cloud-pair"]):
                ui.assess_provider = gr.Dropdown(
                    [(label, key) for key, label in ui.PROVIDER_LABELS.items()],
                    label="云端服务商", elem_id="assess_provider", interactive=True,
                    value=ui._INITIAL_ASSESS["provider"], visible=ui._INITIAL_ASSESS["mode"] == "cloud",
                    filterable=False, min_width=190)
                ui.assess_api_key = _key_box("assess_api_key", ui._INITIAL_ASSESS["mode"] == "cloud")
            ui.assess_model = gr.Dropdown(
                label="视觉模型", elem_id="assess_model", info=ui._CLOUD_FRAMES,
                visible=ui._INITIAL_ASSESS["mode"] == "cloud", interactive=True,
                allow_custom_value=True, **ui._INITIAL_ASSESS["model"])
            ui.assess_model_owner = gr.Textbox(value=ui._INITIAL_ASSESS["provider"], visible=False)
        with gr.Column(min_width=0, elem_classes=["detail-card", "detail-chip"]):
            gr.HTML('<h3>编辑与加速</h3>', elem_classes=["detail-heading"])
            if ui.SCENE_LAB:
                ui.general_overwrite_track = ui._overwrite_checkbox("general_overwrite_track")
            with gr.Row(elem_id="undo_limit_row", elem_classes=["settings-pair"]):
                ui.undo_limit = gr.Number(
                    elem_id="undo_limit", label="每轨撤销步数（1–100）", interactive=False,
                    value=_undo_limit_value(ui._UI_SETTINGS.get("undo_limit")) or 20,
                    minimum=1, maximum=100, step=1, precision=0,
                    info="调低会清除较早记录。")
            ui.accel_device, ui.accel_status, ui.accel_refresh = device_ui.panel(
                ui.app, _local_editor, ui._load_device(), ui._save_device, portable=config.PORTABLE or ui._NATIVE_DESKTOP)
        with gr.Accordion("快捷键", open=False, elem_classes=["detail-card", "detail-keyboard"]):
            gr.HTML(shortcut_panel(), min_width=0)
        with gr.Column(min_width=0, elem_classes=["detail-card", "detail-download"]):
            weight_ui.panel(_local_editor)
            ui._model_proxy_panel(ui.app)
        if not config.PORTABLE:
            lora_ui.panel(ui)
        with gr.Column(min_width=0, elem_classes=["detail-card", "detail-download"]):
            gr.HTML(update_ui.PANEL, elem_id="editor_update", min_width=0)


def build_prep_settings(ui):
    with ui._settings_panel("prep_pop_wrap"):
        with gr.Column(min_width=0, elem_classes=["detail-card", "detail-cut"]):
            gr.HTML('<h3>切分与片长</h3>', elem_classes=["detail-heading"])
            ui.prep_desc = gr.Markdown(ui._INITIAL_PREP["description"], elem_classes=["modal-desc"])
            with gr.Group(visible=ui._INITIAL_PREP["scene_visible"]) as ui.prep_scene_group:
                ui.scene_th = _prep_slider('scene_th', '画面变化敏感度')
            with gr.Group(visible=ui._INITIAL_PREP["smart_visible"]) as ui.prep_smart_group:
                ui.smart_th = _prep_slider('smart_th', '镜头切分要求')
            with gr.Column(min_width=0, elem_classes=["settings-stack"]) as ui.prep_len_group:
                ui.max_clip_d = _prep_slider('max_clip_d', '每段最长（秒）· 0 不限')
        with gr.Column(min_width=0, elem_classes=["detail-card", "detail-merge"]):
            ui.merge_enabled = gr.Checkbox(value=ui._INITIAL_MERGE_ENABLED, elem_id="merge_enabled",
                                        label="合并相邻切片", interactive=True)
            with gr.Column(min_width=0, elem_classes=["settings-stack"], visible=ui._INITIAL_MERGE_ENABLED) as ui.merge_options:
                with gr.Column(min_width=0, visible=ui._INITIAL_MERGE_ENABLED) as ui.merge_minimum:
                    ui.min_clip_d = _prep_slider('min_clip_d', '每段最短（秒）', interactive=ui._INITIAL_MERGE_ENABLED)
                encoder = ui._saved_merge_encoder(ui._UI_SETTINGS)
                threshold = _saved_merge_thresholds(ui, ui._UI_SETTINGS)[encoder]
                ui.merge_encoder = gr.Radio(
                    _MERGE_ENCODERS, label="合并模型", elem_id="merge_encoder",
                    elem_classes=["settings-choice"], interactive=True,
                    value=encoder)
                target = _saved_prep_target(ui._UI_SETTINGS)
                with gr.Row(elem_classes=["settings-pair"]):
                    with gr.Column(min_width=220):
                        ui.prep_target_clips = gr.Number(
                            label="目标切片数", elem_id="target_clips", interactive=True,
                            minimum=0, maximum=9999, step=1, precision=0,
                            value=target,
                            info="0 按相似度合并")
                    with gr.Column(min_width=220):
                        ui.merge_threshold = _prep_slider(
                            'merge_threshold', '合并相似度', '0 最宽松', value=threshold,
                            interactive=target == 0)
                ui.merge_continuity = gr.Checkbox(
                    label="复核运动剪点", elem_id="merge_continuity", interactive=target == 0,
                    value=ui._UI_SETTINGS.get("merge_continuity") is True)
        with gr.Accordion("质量筛选", open=False, elem_classes=["quality-filters", "detail-card", "detail-filter"]):
            ui.use_black = gr.Checkbox(value=_PREP_CHECKS['use_black'], elem_id='use_black', label='去掉黑屏')
            ui.black_th = _prep_slider('black_th', '黑屏识别范围')
            ui.use_freeze = gr.Checkbox(value=_PREP_CHECKS['use_freeze'], elem_id='use_freeze', label='去掉静止画面')
            ui.freeze_d = _prep_slider('freeze_d', '静止时长（秒）')
            ui.use_blur = gr.Checkbox(value=_PREP_CHECKS['use_blur'], elem_id='use_blur', label='去掉模糊画面')
            ui.blur_th = _prep_slider('blur_th', '模糊识别范围')
            ui.use_motion = gr.Checkbox(value=_PREP_CHECKS['use_motion'], elem_id='use_motion', label='去掉剧烈晃动')
            ui.motion_sensitivity = _prep_slider('motion_sensitivity', '晃动敏感度', '0 仍筛选')
            ui.repeat_strength = _prep_slider('repeat_strength', '画面去重强度', '0 关闭')


def build_advanced_settings(ui):
    with ui._settings_panel("route_pop_wrap"):
        with gr.Column(min_width=0, elem_classes=["detail-card", "detail-layers"]):
            if ui.SCENE_LAB:
                ui.advanced_mode = gr.Radio(
                    ui.ROUTE_CHOICES, label="处理方式", elem_id="advanced_mode",
                    elem_classes=["settings-choice"], interactive=False, value=ui._INITIAL_ROUTE["label"])
                ui.route_summary = gr.Markdown(ui._INITIAL_ROUTE["summary"], visible=bool(ui._INITIAL_ROUTE["summary"]),
                                            elem_classes=["modal-desc"])
            else:
                ui.route_desc = gr.Markdown(ui._INITIAL_ROUTE["description"], visible=bool(ui._INITIAL_ROUTE["description"]),
                                         elem_classes=["modal-desc"])
            with gr.Group(visible=ui._INITIAL_ROUTE["asr"]) as ui.b_box:
                ui.asr_model = gr.Textbox(value=config.get_asr_model(), interactive=False, label="语音识别模型")
            with gr.Column(min_width=0, elem_classes=["settings-stack"]):
                ui.local_model = gr.Dropdown(
                    label="本地模型", elem_id="local_model", choices=ui._LOCAL_CHOICES,
                    interactive=True, allow_custom_value=False, filterable=False,
                    visible=ui._INITIAL_ROUTE["local"], **ui._saved_local_model(ui._UI_SETTINGS))
                if ui.SCENE_LAB:
                    ui.wemm_selection = gr.Radio(
                        [("原版", "original"), ("扩展版", "extended")],
                        label="WeMM 选片", info="扩展版可补入主片前后各一段。", elem_id="wemm_selection",
                        elem_classes=["settings-choice"], interactive=False, visible=ui._INITIAL_ROUTE["local"],
                        value=_saved_wemm_selection(ui._UI_SETTINGS))
                with gr.Row(elem_classes=["cloud-pair"]):
                    ui.initial_owner = config.current_provider()
                    ui.initial_model = ui._provider_model(ui.initial_owner)
                    ui.provider = gr.Dropdown(
                        label="云端服务商", visible=ui._INITIAL_ROUTE["cloud"], elem_id="advanced_provider",
                        interactive=True, filterable=False, min_width=190,
                        choices=list(ui.PROVIDER_LABELS.values()), value=ui.PROVIDER_LABELS[ui.initial_owner])
                    ui.api_key_in = _key_box("advanced_api_key", ui._INITIAL_ROUTE["cloud"])
                with gr.Row(visible=ui._INITIAL_ROUTE["cloud"], elem_classes=["model-row"]) as ui.model_row:
                    ui.model_sel = gr.Dropdown(
                        label="模型", choices=[ui.initial_model], value=ui.initial_model,
                        min_width=0, interactive=True, allow_custom_value=True)
                    ui.model_refresh = gr.Button("刷新", icon=ui._icon("reset"), scale=0, min_width=78,
                                              elem_id="model_refresh")
        with gr.Column(min_width=0, elem_classes=["detail-card", "detail-limits"]):
            gr.HTML('<h3>选片与轨道</h3>', elem_classes=["detail-heading"])
            if ui.SCENE_LAB:
                ui.advanced_overwrite_track = ui._overwrite_checkbox("advanced_overwrite_track")
            else:
                ui.auto = gr.Checkbox(label="自动选片并生成成片", elem_id="advanced_auto", interactive=True,
                                   visible=ui._INITIAL_ROUTE["supports_auto"], value=ui._INITIAL_ROUTE["automatic"])
            with gr.Group(visible=ui._INITIAL_ROUTE["interval"],
                          elem_classes=["manual-only"] if ui._INITIAL_ROUTE["supports_auto"] else []) as ui.cd_box:
                ui.interval = gr.Number(label="取样间隔（秒）", interactive=True, value=ui._INITIAL_MANUAL["interval"],
                                     info="0 自动")
            with gr.Row(visible=ui._INITIAL_ROUTE["targets"],
                        elem_classes=["settings-pair"] if ui.SCENE_LAB else ["manual-only", "settings-pair"]) as ui.d_box:
                with gr.Column(min_width=220, elem_classes=["target-option"]):
                    ui.auto_clips = gr.Checkbox(label="自动", elem_id="auto_clips", interactive=True,
                                             value=ui._target_auto(ui._UI_SETTINGS, "auto_clips"))
                    ui.target_clips = gr.Slider(
                        *ui._MANUAL_FIELDS["target_clips"][:2], step=1, elem_id="clip_count",
                        elem_classes=["settings-slider"], interactive=not ui.auto_clips.value,
                        value=ui._INITIAL_MANUAL["target_clips"], label="片段数量上限" if ui.SCENE_LAB else "目标片段数")
                with gr.Column(min_width=220, elem_classes=["target-option"]):
                    ui.auto_duration = gr.Checkbox(label="自动", elem_id="auto_duration", interactive=True,
                                                value=ui._target_auto(ui._UI_SETTINGS, "auto_duration"))
                    ui.target_duration = gr.Slider(
                        *ui._MANUAL_FIELDS["target_duration"][:2], step=1 if ui.SCENE_LAB else 5, elem_id="clip_duration",
                        elem_classes=["settings-slider"], interactive=not ui.auto_duration.value,
                        value=ui._INITIAL_MANUAL["target_duration"], label="总时长上限（秒）" if ui.SCENE_LAB else "目标总时长（秒）")
        if ui.SCENE_LAB:
            with gr.Accordion("性能", open=False, visible=ui._INITIAL_ROUTE["local"],
                              elem_classes=["quality-filters", "detail-card", "detail-speed"]) as ui.route_details:
                ui.wemm_batch = gr.Checkbox(label="批量生成", elem_id="wemm_batch",
                                         visible=ui._INITIAL_ROUTE["local"], interactive=False,
                                         value=ui._UI_SETTINGS.get("wemm_batch") is not False)


def build_project_dialogs(ui):
    with gr.Group(elem_id="task_del_pop_wrap",
                  elem_classes=["pop-wrap", "pop-hidden"]):
        with gr.Group(elem_classes=["modal-card"]):
            with gr.Row(elem_classes=["modal-head"]):
                gr.Markdown("**删除项目**")
                gr.Button("关闭", icon=ui._icon("x"), elem_classes=["pop-close"],
                          size="sm", scale=0, min_width=30)
            with gr.Column(elem_classes=["modal-body"]):
                gr.HTML("<div id='task_del_msg' class='task-del-msg'>"
                        "轨道和切片将一并删除，未保存的修改会丢失。</div>")
                with gr.Row():
                    ui.task_del_cancel = gr.Button(
                        "取消", elem_id="task_del_cancel",
                        elem_classes=["btn-confirm"])
                    ui.task_del_ok = gr.Button(
                        "删除", elem_id="task_del_ok",
                        elem_classes=["btn-amber-ghost"])

    # 项目重命名（标签右键 → 输入新名 + 确认/取消）
    with gr.Group(elem_id="task_rename_pop_wrap",
                  elem_classes=["pop-wrap", "pop-hidden"]):
        with gr.Group(elem_classes=["modal-card"]):
            with gr.Row(elem_classes=["modal-head"]):
                gr.Markdown("**重命名项目**")
                gr.Button("关闭", icon=ui._icon("x"), elem_classes=["pop-close"],
                          size="sm", scale=0, min_width=30)
            with gr.Column(elem_classes=["modal-body"]):
                ui.task_rename_input = gr.Textbox(
                    label="新名称", lines=1,
                    elem_id="task_rename_input")
                with gr.Row():
                    ui.task_rename_cancel = gr.Button(
                        "取消", elem_id="task_rename_cancel",
                        elem_classes=["btn-confirm"])
                    ui.task_rename_ok = gr.Button(
                        "确认", elem_id="task_rename_ok",
                        elem_classes=["btn-amber-ghost"])


def build_timeline_bridges(ui):
    ui.job_ticket = gr.Textbox(elem_id="job_ticket", elem_classes=["tl-hidden"],
                               container=False, show_label=False, interactive=False)
    ui.job_cancel_request = gr.Textbox(elem_id="job_cancel_request", elem_classes=["tl-hidden"],
                                       container=False, show_label=False, interactive=True)
    ui.tl_idx = gr.Textbox(elem_id="tl_idx", lines=1,
                       elem_classes=["tl-hidden"],
                       container=False, label="tl_idx",
                       show_label=False)
    ui.tl_edit = gr.Textbox(elem_id="tl_edit",
                         elem_classes=["tl-hidden"],
                         container=False, label="tl_edit",
                         show_label=False, lines=1)
    if ui.SCENE_LAB:
        ui.manual_probe = gr.Textbox(elem_id='manual_probe', elem_classes=['tl-hidden'],
                                  show_label=False, container=False, lines=1)
        ui.manual_ready = gr.Textbox(elem_id='manual_ready', elem_classes=['tl-hidden'],
                                  show_label=False, container=False, lines=1, interactive=False)
        ui.manual_stage = gr.State(None)
    ui.kf_edit = gr.Textbox(elem_id="kf_edit",
                         elem_classes=["tl-hidden"],
                         container=False, label="kf_edit",
                         show_label=False, lines=1)
    ui.tl_sync = gr.Textbox(elem_id="tl_sync",
                         elem_classes=["tl-hidden"],
                         container=False, label="tl_sync",
                         show_label=False, lines=1)
    ui.task_idx = gr.Textbox(elem_id="task_idx",
                          elem_classes=["tl-hidden"],
                          container=False, label="task_idx",
                          show_label=False, lines=1)
    ui.frame_request = gr.Textbox(elem_id='frame_request', elem_classes=['tl-hidden'],
                               container=False, show_label=False, lines=1)
    ui.frame_reply = gr.Textbox(elem_id='frame_reply', elem_classes=['tl-hidden'],
                             container=False, show_label=False, lines=1, interactive=False)
    ui.undo_limit_value = gr.Textbox(elem_id="undo_limit_value", elem_classes=["tl-hidden"],
                                  container=False, show_label=False, lines=1, interactive=False)
    ui.shortcut_seq = gr.State(0)
    ui.shortcut_request = gr.Textbox(elem_id="shortcut_request", elem_classes=["tl-hidden"],
                                     container=False, show_label=False, lines=1, interactive=True)
    ui.shortcut_value = gr.Textbox(elem_id="shortcut_value", elem_classes=["tl-hidden"],
                                   container=False, show_label=False, lines=1, interactive=False)
    ui.track_del = gr.Textbox(elem_id="track_del",
                           elem_classes=["tl-hidden"],
                           container=False, label="track_del",
                           show_label=False, lines=1)
    # 项目删除桥（✕ 确认后 task id → on_del_task）
    ui.task_del = gr.Textbox(elem_id="task_del",
                          elem_classes=["tl-hidden"],
                          container=False, label="task_del",
                          show_label=False, lines=1)
    ui.task_rename = gr.Textbox(elem_id="task_rename",
                             elem_classes=["tl-hidden"],
                             container=False, label="task_rename",
                             show_label=False, lines=1)


def build_project_bridges(ui):
    ui.upload_ticket = gr.Textbox(elem_id="upload_ticket", elem_classes=["tl-hidden"],
                                  container=False, show_label=False, interactive=True, lines=1)
    ui.undo_push = gr.Textbox(elem_id="undo_push",
                           elem_classes=["tl-hidden"],
                           container=False, label="undo_push",
                           show_label=False, lines=1)
    ui.task_add = gr.Textbox(elem_id="task_add",
                          elem_classes=["tl-hidden"],
                          container=False, label="task_add",
                          show_label=False, lines=1)
    ui.clip_edit = gr.Textbox(elem_id="clip_edit",
                           elem_classes=["tl-hidden"],
                           container=False, label="clip_edit",
                           show_label=False, lines=1)
    ui.clip_assess = gr.Textbox(elem_id="clip_assess", elem_classes=["tl-hidden"],
                             container=False, label="clip_assess", show_label=False, lines=1)
    ui.track_request = gr.Textbox(elem_id="track_request", elem_classes=["tl-hidden"],
                               container=False, show_label=False, lines=1)
    ui.track_out = gr.File(visible="hidden", interactive=False, elem_id="track_out")
    ui.project_command = gr.Textbox(elem_id="project_command", elem_classes=["tl-hidden"],
                                 show_label=False, container=False, lines=1)
    ui.project_reply = gr.Textbox(elem_id="project_reply", elem_classes=["tl-hidden"],
                               show_label=False, container=False, lines=1, interactive=False)
    ui.project_commit = gr.Textbox(elem_id="project_commit", elem_classes=["tl-hidden"],
                                show_label=False, container=False, lines=1)
    ui.project_committed = gr.Textbox(elem_id="project_committed", elem_classes=["tl-hidden"],
                                   show_label=False, container=False, lines=1, interactive=False)
    ui.edl_out = gr.Textbox(elem_id="edl_out",
                         elem_classes=["tl-hidden"],
                         container=False, label="edl_out",
                         show_label=False, lines=1)
    ui.file_notice = gr.Textbox(elem_id="file_notice", elem_classes=["tl-hidden"],
                             show_label=False, container=False, lines=1, interactive=False)
    # 轨道整组写回桥（轨道增删撤销/重做 → on_tl_tracks_sync）
    ui.tl_tracks_sync = gr.Textbox(elem_id="tl_tracks_sync",
                                elem_classes=["tl-hidden"],
                                container=False, label="tl_tracks_sync",
                                show_label=False, lines=1)
