import functools
import json
import math
import os
import uuid
import gradio as gr
from ..agent import config, device_ui
from ..agent.local_models import WEMM
from .editor_sessions import _local_editor
from .nle_shortcuts import restore_shortcuts
from ..preprocessing.prep_defaults import (
    MERGE_THRESHOLDS,
    _MERGE_LABELS,
    _PREP_CHECKS,
    _PREP_SLIDERS,
)


def _repeat_value(value):
    return float(value) if type(value) in (int, float) and 0 <= value <= 1 else 0.0


def _saved_merge_enabled(settings):
    enabled = settings.get("merge_enabled")
    return enabled if type(enabled) is bool else settings.get("merge_encoder") != "none"


def _saved_merge_encoder(ui, settings):
    # 只在加载旧配置时恢复默认。用户主动提交的无效模型不得静默改跑另一种。
    value = settings.get("merge_encoder")
    return value if isinstance(value, str) and value in _MERGE_LABELS else ui._MERGE_ENCODER_DEFAULT


def _validate_merge_encoder(value):
    if not isinstance(value, str) or (value != "none" and value not in _MERGE_LABELS):
        raise ValueError("合并模型无效，请在「预处理」中选择极速、精细或关闭合并")
    return value


def _merge_value(value, encoder="viclip"):
    if type(value) in (int, float) and 0 <= value <= 1:
        return float(value)
    return MERGE_THRESHOLDS[encoder]


def _saved_merge_thresholds(ui, settings):
    saved = settings.get("merge_thresholds")
    if not isinstance(saved, dict):
        # 旧版只有一个共用值。0.93 是旧出厂值，其他手调值只归给当时的模型。
        legacy = settings.get("merge_threshold")
        saved = {} if legacy == 0.93 else {_saved_merge_encoder(ui, settings): legacy}
    return {key: _merge_value(saved.get(key), key) for key in _MERGE_LABELS}


def _merge_changes(ui, settings, changes):
    # 在同一次加锁读改写中保留另一模型的值，并同步旧版单值键。
    thresholds = _saved_merge_thresholds(ui, settings)
    encoder = _saved_merge_encoder(ui, {**settings, **changes})
    thresholds.update(changes.get("merge_thresholds", {}))
    if "merge_threshold" in changes:
        thresholds[encoder] = changes["merge_threshold"]
    return dict(changes, merge_thresholds=thresholds, merge_threshold=thresholds[encoder])


def _select_merge_encoder(ui, encoder):
    if not _valid_prep("merge_encoder", encoder):
        return gr.skip()
    ui._save_setting("merge_encoder", encoder)
    return gr.update(value=_saved_merge_thresholds(ui, ui._load_settings())[encoder])


def _save_merge_threshold(ui, encoder, value):
    if _valid_prep("merge_encoder", encoder) and _valid_prep("merge_threshold", value):
        # 按事件快照归属，迟到的拖动不能改回已切换的模型。
        ui._save_settings({"merge_thresholds": {encoder: value}})


def _prep_target_value(value):
    if type(value) in (int, float) and 0 <= value <= 9999 and int(value) == value:
        return int(value)
    return None


def _saved_prep_target(settings):
    # 旧配置的 target_clips 是高级处理的片数，不能拿来控制预处理。
    value = _prep_target_value(settings.get("prep_target_clips"))
    return 0 if value is None else value


def _select_merge_enabled(ui, enabled, encoder):
    if type(enabled) is not bool or not _valid_prep("merge_encoder", encoder):
        return gr.skip()
    ui._save_settings({"merge_enabled": enabled, "merge_encoder": encoder})
    return gr.update(visible=enabled), gr.update(visible=enabled), gr.update(interactive=enabled)


def _select_prep_target(ui, value):
    count = _prep_target_value(value)
    if count is None:  # 输入中短暂清空，不覆盖上次有效设置。
        return gr.skip()
    ui._save_setting("prep_target_clips", count)
    return gr.update(interactive=count == 0)


def migrate_settings(runs, destination):
    """One-way, no-clobber copy. Never alter old runs or follow links into other folders."""
    from ..agent import project_store as store
    name = os.path.basename(destination)
    try:
        with store._directory(os.path.dirname(destination), 'write') as root:
            if name in os.listdir(root):
                return
            with store._directory(runs) as old, store._reader(old, name, links=1) as (stream, size):
                if size > 1024 * 1024:
                    return
                data = stream.read(size + 1)
                if len(data) != size or not isinstance(json.loads(data.decode('utf-8')), dict):
                    return
            with store._staged(root, lambda out: out.write(data)) as install:
                install(root, name)
    except (OSError, ValueError, RecursionError):
        pass


def _read_settings(ui):
    """仅文件不存在表示首次使用；损坏或暂时不可读的文件不能当空配置覆盖。"""
    try:
        from ..agent import project_store as store
        parent, name = os.path.split(ui._SETTINGS_FILE)
        with store._directory(parent) as root, store._reader(root, name, links=1) as (stream, size):
            if size > 1024 * 1024:
                raise ValueError('设置文件过大')
            data = json.loads(stream.read(size + 1).decode('utf-8'))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError('设置文件格式不正确')
    return data


def _load_settings(ui):
    """读取失败时只在界面用默认值，保留原文件。"""
    try:
        # Windows 上刷新时短暂持有的读句柄也可能阻止另一页的原子替换。
        with ui._SETTINGS_LOCK:
            return ui._read_settings()
    except (OSError, ValueError, RecursionError):
        return {}


def _save_settings(ui, changes):
    # 不同控件的回调会并发执行。锁覆盖读改写，刷新时只会读到完整文件。
    with ui._SETTINGS_LOCK:
        tmp = f"{ui._SETTINGS_FILE}.{uuid.uuid4().hex}.tmp"
        created = False
        try:
            data = ui._read_settings()
            if changes.keys() & {"merge_encoder", "merge_threshold", "merge_thresholds"}:
                changes = _merge_changes(ui, data, changes)
            if all(k in data and type(data[k]) is type(v) and data[k] == v for k, v in changes.items()):
                return True
            data.update(changes)
            os.makedirs(os.path.dirname(ui._SETTINGS_FILE), exist_ok=True)
            with open(tmp, "x", encoding="utf-8") as f:
                created = True
                json.dump(data, f, ensure_ascii=False, allow_nan=False)
            os.replace(tmp, ui._SETTINGS_FILE)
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


def _save_setting(ui, key, value):
    if key in ('auto_clips', 'auto_duration', 'overwrite_track', 'wemm_batch') and type(value) is not bool:
        return
    ui._save_settings({key: value})


def _saved_wemm_selection(settings):
    return "extended" if settings.get("wemm_selection") == "extended" else "original"


def _save_wemm_selection(ui, value):
    if type(value) is str and value in ("original", "extended"):
        ui._save_setting("wemm_selection", value)


def _save_wemm_batch(ui, value):
    if type(value) is bool:
        ui._save_setting("wemm_batch", value)


def _model_proxy_panel(ui, app):
    if not ui._NATIVE_DESKTOP or config.PORTABLE:
        return
    from .. import model_fetch, runtime_setup, weight_manager

    key = 'model_system_proxy'
    enabled = ui._load_settings().get(key) is True
    weight_manager.set_system_proxy(enabled)

    def view():
        locked = weight_manager.has_proxy_override()
        return dict(value=enabled, interactive=not locked,
                    info='已指定本机代理，无法在此修改。' if locked else '')

    def restore_model_proxy():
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
            elif value != enabled and ui._save_settings({key: value}):
                weight_manager.set_system_proxy(value)
                enabled = value
            return gr.update(**view())

    box = gr.Checkbox(label='模型下载使用系统代理', elem_id=key, **view())
    box.input(save_model_proxy, box, box, preprocess=False, queue=False,
              show_progress='hidden', api_visibility='private')
    app.load(restore_model_proxy, None, box, queue=False, show_progress='hidden', api_visibility='private')


def _load_device(ui):
    return ui._UI_SETTINGS.get(device_ui.SETTING, device_ui.DEFAULT_DEVICE)


def _save_device(ui, value):
    # device_ui 仅在 accel.select 成功后调用；即使保存失败，进程内选择也已生效。
    ui._discard_wemm()
    return ui._save_settings({device_ui.SETTING: value})


def _overwrite_checkbox(ui, elem_id):
    return gr.Checkbox(label="高级处理替换当前轨全部切片", elem_id=elem_id, interactive=False,
                       value=ui._UI_SETTINGS.get("overwrite_track") is True)


def _save_overwrite_track(ui, request, last_seq):
    try:
        seq, value = json.loads(request)
    except (TypeError, ValueError):
        return last_seq
    if type(seq) is not int or seq <= last_seq or type(value) is not bool:
        return last_seq
    ui._save_setting("overwrite_track", value)
    return seq


def _undo_limit_value(value):
    if type(value) in (int, float) and 1 <= value <= 100 and int(value) == value:
        return int(value)
    return None


def _restore_undo_limit(ui, settings=None):
    if settings is None:
        settings = ui._load_settings()
    limit = _undo_limit_value(settings.get("undo_limit")) or 20
    return {ui.undo_limit: gr.update(value=limit, interactive=True), ui.undo_limit_value: str(limit),
            ui.undo_preference: {'confirmed': limit}}


def _apply_undo_limit(ui, value, preference=None):
    limit = _undo_limit_value(value)
    if limit is None:
        gr.Warning("请输入 1 到 100 的整数。撤销记录未更改。", title="设置未保存")
        return gr.skip()
    if preference is not None and preference.get('confirmed') == limit:
        return gr.skip()  # 只聚焦未编辑或已按回车，不能覆盖其他标签页刚保存的新值。
    # 只有原子替换成功后才允许前端裁剪历史；迟到的回包不回填数字框。
    if not ui._save_settings({"undo_limit": limit}):
        return gr.skip()
    if preference is not None:
        preference['confirmed'] = limit
    return str(limit)


def _prep_slider(key, label, info=None, **options):
    low, high, step, default = _PREP_SLIDERS[key]
    return gr.Slider(low, high, step=step, value=options.pop("value", default), elem_id=key, elem_classes=['settings-slider'],
                     label=label, info=info, **options)


def _valid_prep(key, value):
    if key in _PREP_CHECKS:
        return type(value) is bool
    if key in _PREP_SLIDERS:
        low, high, _, _ = _PREP_SLIDERS[key]
        return type(value) in (int, float) and low <= value <= high
    return key == 'merge_encoder' and isinstance(value, str) and value in _MERGE_LABELS


def _save_prep(ui, key, value):
    if _valid_prep(key, value):
        ui._save_setting(key, value)


def _persist(comp, key, save):
    """复位只发 release；change 还会收到 load 回填，不能用作保存事件。"""
    events = [comp.input, comp.release] if isinstance(comp, gr.Slider) else [comp.input]
    gr.on(events, functools.partial(save, key), [comp], None, preprocess=False,
          trigger_mode='always_last', concurrency_id='preference:' + key, concurrency_limit=1,
          queue=True, show_progress='hidden', api_visibility='private')


def _route_state(ui, route, automatic=True):
    """读盘和切换共用同一套显示规则；本地模型不占用云端模型的值。"""
    if not isinstance(route, str):
        route = None
    key = ui.ROUTE_KEY.get(route)
    has_targets = key in ("d", "e", "f")
    invalid = "请重新选择处理方式。"
    if ui.SCENE_LAB:
        if key == "e":
            key = "d"  # 只迁移本页选择，回填不改旧设置或供应商。
        return {"label": ui._ROUTE_LABELS[key] if has_targets else None,
                "summary": ui._ROUTE_NOTICES[key] if has_targets else invalid,
                "supports_auto": False, "automatic": False,
                "interval": False, "targets": has_targets, "asr": False,
                "local": key == "f", "cloud": key == "d"}
    return {"label": ui._ROUTE_LABELS.get(key),
            "description": ui._ROUTE_NOTICES.get(key, invalid),
            "supports_auto": has_targets, "automatic": automatic,
            "interval": key == "c" or (key in ("d", "e") and not automatic),
            "targets": has_targets and not automatic,
            "asr": key == "b", "local": key == "f",
            "cloud": ui._cloud_route(route)}


def _saved_route(ui, settings):
    automatic = False if ui.SCENE_LAB else settings.get("auto", True)
    default = ui._ROUTE_LABELS["f" if not ui._PORTABLE or ui.SCENE_LAB or ui._NATIVE_DESKTOP else "d"]
    return ui._route_state(settings.get("route", default), automatic if isinstance(automatic, bool) else True)


def _valid_manual(ui, key, value):
    lo, hi, _ = ui._MANUAL_FIELDS[key]
    return (type(value) in (int, float) and 0 <= value < math.inf and lo <= value <= hi
            and (key == 'interval' or int(value) == value))


def _saved_manual(ui, settings):
    return {key: settings[key] if ui._valid_manual(key, settings.get(key)) else default
            for key, (_, _, default) in ui._MANUAL_FIELDS.items()}


def _target_auto(ui, settings, key):
    value = settings.get(key)
    return value if type(value) is bool else ui.SCENE_LAB


def _select_target_auto(ui, key, value):
    if type(value) is not bool:
        return gr.skip()
    ui._save_setting(key, value)
    return gr.update(interactive=not value)


def _save_manual(ui, key, value):
    if ui._valid_manual(key, value):
        ui._save_setting(key, value)


def _saved_local_model(ui, settings):
    # 仅旧配置缺字段时默认 WeMM；显式保存的空值或未知模型必须让用户重选。
    model = settings.get("local_model", WEMM)
    if model not in ui._LOCAL_CHOICES:
        return {"value": None, "info": ui._INVALID_LOCAL_MODEL}
    return {"value": model, "info": ""}


def _route_visibility(ui, view):
    cloud = view["cloud"]
    if ui.SCENE_LAB:
        options = {ui.wemm_batch: gr.update(visible=view["local"]),
                   ui.wemm_selection: gr.update(visible=view["local"]),
                   ui.route_details: gr.update(visible=view["local"]),
                   ui.route_summary: gr.update(value=view["summary"], visible=bool(view["summary"]))}
    else:
        options = {ui.route_desc: gr.update(value=view["description"], visible=bool(view["description"])),
                   ui.auto: gr.update(visible=view["supports_auto"])}
    key_update = gr.update(visible=cloud, value="", placeholder="")
    return {ui.route_mode: (view["label"], view["automatic"]),
            ui.b_box: gr.update(visible=view["asr"]),
            ui.cd_box: gr.update(visible=view["interval"],
                              elem_classes=["manual-only"] if view["supports_auto"] else []),
            ui.d_box: gr.update(visible=view["targets"]),
            ui.local_model: gr.update(visible=view["local"]),
            ui.provider: gr.update(visible=cloud), ui.api_key_in: key_update,
            ui.model_row: gr.update(visible=cloud), ui.cloud_shown: cloud, **options}


def _select_route(ui, label, automatic, previous):
    view = ui._route_state(label, automatic)
    old_label, old_auto = previous
    changes = {}
    if view["label"] and view["label"] != old_label:
        changes["route"] = view["label"]
    if not ui.SCENE_LAB and type(automatic) is bool and automatic != old_auto:
        changes["auto"] = automatic
    if changes:
        ui._save_settings(changes)
    updates = ui._route_visibility(view)
    if view["cloud"] and view["label"] == old_label:
        updates[ui.api_key_in] = gr.update(visible=True)
    return updates


def _scene_callbacks(select, start):
    """场景页面不创建也不提交旧自动开关；保留旧入口的参数顺序和 Gradio 事件名。"""
    def _select_route(label, previous):
        return select(label, False, previous)

    def run_agent(video, route, interval, target_clips, target_duration, prep_state, tl_state, local_model,
                  auto_clips, auto_duration, provider_label, cloud_model, overwrite_track, wemm_batch,
                  wemm_selection="original", progress=gr.Progress(), request: gr.Request = None):
        yield from start(video, route, interval, target_clips, target_duration, False, prep_state, tl_state,
                         local_model, progress=progress, auto_clips=auto_clips, auto_duration=auto_duration,
                         provider_label=provider_label, cloud_model=cloud_model, overwrite_track=overwrite_track,
                         wemm_batch=wemm_batch, wemm_selection=wemm_selection, request=request)

    return _select_route, run_agent


def _select_local_model(ui, model):
    if model not in ui._LOCAL_CHOICES:
        return gr.update(info=ui._INVALID_LOCAL_MODEL)
    ui._save_setting("local_model", model)
    return gr.update(info="")


def _restore_route(ui):
    """页面加载只读一份偏好快照；回填不触发保存、切换服务商或联网。"""
    settings = ui._load_settings()
    view = ui._saved_route(settings)
    updates = ui._route_visibility(view)
    updates[ui.route] = gr.update(value=view["label"], interactive=True)
    updates[ui.route_cfg_btn] = gr.update(value=ui.route_cfg_btn.value, interactive=True)
    if ui.SCENE_LAB:
        updates[ui.advanced_mode] = gr.update(value=view["label"], interactive=True)
        updates[ui.wemm_batch].update(value=settings.get("wemm_batch") is not False, interactive=True)
        updates[ui.wemm_selection].update(value=_saved_wemm_selection(settings), interactive=True)
    else:
        updates[ui.auto]["value"] = view["automatic"]
    for control in ui.overwrite_controls:
        updates[control] = gr.update(value=settings.get("overwrite_track") is True, interactive=True)
    manual = ui._saved_manual(settings)
    for comp, key in ui.manual_inputs:
        updates[comp] = gr.update(value=manual[key])
    for switch, name, slider in ui.target_switches:
        automatic = ui._target_auto(settings, name)
        updates[switch] = gr.update(value=automatic)
        updates[slider].update(interactive=not automatic)
    updates[ui.local_model].update(ui._saved_local_model(settings))
    owner = config.current_provider()
    updates[ui.provider]['value'] = ui.PROVIDER_LABELS[owner]
    updates[ui.model_sel] = ui._model_choices(owner)
    strategy = ui._prep_initial_state(settings.get('p_strategy'))['strategy']
    updates[ui.p_strategy] = gr.update(value=strategy, interactive=True)
    updates[ui.prep_cfg_btn] = gr.update(value=ui.prep_cfg_btn.value, interactive=True)
    updates.update(ui._prep_visibility(strategy))
    for comp in ui.prep_inputs:
        key = comp.elem_id
        value = settings.get(key)
        if not _valid_prep(key, value):
            value = _PREP_CHECKS[key] if key in _PREP_CHECKS else _PREP_SLIDERS[key][-1]
        updates[comp] = gr.update(value=value)
    enabled = _saved_merge_enabled(settings)
    updates[ui.merge_enabled] = gr.update(value=enabled)
    encoder = ui._saved_merge_encoder(settings)
    updates[ui.merge_encoder] = gr.update(value=encoder)
    updates[ui.merge_options] = gr.update(visible=enabled)
    updates[ui.merge_minimum] = gr.update(visible=enabled)
    updates[ui.min_clip_d]['interactive'] = enabled
    count = _saved_prep_target(settings)
    updates[ui.prep_target_clips] = gr.update(value=count)
    updates[ui.merge_threshold] = gr.update(value=_saved_merge_thresholds(ui, settings)[encoder], interactive=count == 0)
    updates[ui.merge_continuity]['interactive'] = count == 0
    updates[ui.shortcut_value] = restore_shortcuts(settings)
    updates.update(ui._restore_undo_limit(settings))
    updates.update(ui._restore_assessment(settings))
    return updates


def _assess_models(ui, key, settings):
    if key not in ui.PROVIDER_LABELS:
        return {"choices": [], "value": None}
    default = config.PROVIDERS[key]["model"]
    configured = os.environ.get(f"{key.upper()}_MODEL") or default
    model = settings.get(f"assess_model_{key}", configured)
    model = model.strip() if isinstance(model, str) else ""
    choices = [model, configured, default, *ui._MODEL_CACHE.get(key, [])]
    return {"choices": list(dict.fromkeys(m for m in choices if isinstance(m, str) and m)),
            "value": model or None}


def _saved_assessment(ui, settings):
    mode = settings.get("assess_mode", "local")
    local = settings.get("assess_local", WEMM)
    key = settings.get("assess_provider", config.current_provider())
    if not isinstance(key, str) or key not in ui.PROVIDER_LABELS:
        key = None
    return {"mode": mode if mode in ("local", "cloud") else None,
            "local": local if local in ui._LOCAL_CHOICES else None,
            "provider": key, "model": ui._assess_models(key, settings)}


def _assess_visibility(ui, mode):
    return {ui.assess_local: gr.update(visible=mode == "local"),
            ui.assess_provider: gr.update(visible=mode == "cloud"),
            ui.assess_api_key: gr.update(visible=mode == "cloud", value="", placeholder=""),
            ui.assess_model: gr.update(visible=mode == "cloud")}


def _restore_assessment(ui, settings=None):
    view = ui._saved_assessment(ui._load_settings() if settings is None else settings)
    out = ui._assess_visibility(view["mode"])
    out[ui.assess_mode] = gr.update(value=view["mode"])
    out[ui.assess_local].update(value=view["local"])
    out[ui.assess_provider].update(value=view["provider"])
    out[ui.assess_model].update(view["model"])
    out[ui.assess_model_owner] = view["provider"]
    out[ui.assess_cfg_btn] = gr.update(value=ui._ASSESS_LABEL, interactive=True)
    return out


def _select_assess_mode(ui, mode):
    if mode not in ("local", "cloud"):
        return gr.skip()
    ui._save_setting("assess_mode", mode)
    return ui._assess_visibility(mode)


def _select_assess_provider(ui, key):
    blank = gr.update(value="", placeholder="")
    if not isinstance(key, str) or key not in ui.PROVIDER_LABELS:
        return gr.skip(), None, blank
    ui._save_setting("assess_provider", key)
    return gr.update(**ui._assess_models(key, ui._load_settings())), key, blank


def _select_assess_model(ui, model, key, owner):
    if (isinstance(key, str) and key == owner and key in ui.PROVIDER_LABELS
            and isinstance(model, str) and model.strip() and '\n' not in model and '\r' not in model):
        ui._save_setting(f"assess_model_{key}", model.strip())


def _select_prep_strategy(ui, strategy):
    if not isinstance(strategy, str) or strategy not in ui._PREP_METHODS:
        return gr.skip()
    ui._save_setting('p_strategy', strategy)
    return ui._prep_visibility(strategy)


def _prep_visibility(ui, strategy):
    """切换参数组，同时清除上一种切法的依赖提示。"""
    return {ui.prep_desc: gr.update(
                value=ui._prep_initial_state(strategy)["description"]),
            ui.prep_scene_group: gr.update(visible=strategy == "scene_cut"),
            ui.prep_smart_group: gr.update(visible=strategy == "smart_cut"),
            ui.prep_len_group: gr.update(visible=True)}
