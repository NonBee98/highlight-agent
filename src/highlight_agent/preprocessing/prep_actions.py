import filecmp
import json
import os
import queue
import sys
from contextlib import nullcontext
import gradio as gr
from ..advanced import scene_ui
from ..agent import acceleration as accel, device_ui, tools as T
from .preprocess_merge import _continuity_options
from ..frontend.editor_preferences import (
    _merge_value,
    _prep_target_value,
    _repeat_value,
    _validate_merge_encoder,
)
from ..job_cancellation import job_folder, start_worker
from .prep_defaults import _MERGE_LABELS
from ..processing_jobs import _SCENE_TIME_WARNING, _cancel_drained, _model_update, _prog_html
from ..frontend.source_actions import _proxy_echo
from ..frontend.timeline_state import (
    _active,
    _cur_task,
    _local_stamp,
    _new_edit_track,
    _park_media,
    _recut_undo_msg,
    _replace_task,
    _scene_basis,
    _scene_can_recut,
    _set_selection,
)
from ..frontend.timeline_view import _monitor_path, _tracksel_upd


_DEFAULT_ENCODER = object()


def _run_preprocess_impl(ui, video, strategy, scene_sens, smart_th, min_clip_d,
                         max_clip_d, use_black, black_th, use_freeze, freeze_d,
                         use_blur, blur_th, use_motion, motion_sensitivity, tl_state,
                         repeat_strength=0.0, merge_threshold=None,
                         merge_encoder=_DEFAULT_ENCODER, target_clips=0,
                         progress=gr.Progress(), *, merge_enabled=True, public=False, request=None):
    if merge_encoder is _DEFAULT_ENCODER:
        merge_encoder = ui._MERGE_ENCODER_DEFAULT
    if callable(repeat_strength):
        progress, repeat_strength = repeat_strength, 0.0
    elif callable(merge_threshold):
        progress, merge_threshold = merge_threshold, None
    elif callable(merge_encoder):
        progress, merge_encoder = merge_encoder, ui._MERGE_ENCODER_DEFAULT
    elif callable(target_clips):
        progress, target_clips = target_clips, 0
    try:
        merge_encoder = _validate_merge_encoder(merge_encoder)
        if type(merge_enabled) is not bool:
            raise ValueError("合并开关无效，请重新选择。")
        # 只针对本次任务转换为后端的 none，不能用隐藏参数或磁盘偏好覆盖点击快照。
        if not merge_enabled or merge_encoder == "none":
            merge_encoder, min_clip_d = "none", 0.0
        if ui._NATIVE_DESKTOP and strategy == "smart_cut" and not ui._SMART_CUT_AVAILABLE:
            raise ValueError("智能镜头切缺少可选依赖，请查看「预处理设置」或选「按场景变换切」。")
        target_clips = 0 if merge_encoder == "none" else _prep_target_value(target_clips)
        if target_clips is None:
            raise ValueError("目标切片数须为 0 到 9999 的整数。")
    except ValueError as exc:
        if not public:
            raise
        yield {"p_log": f"⚠️ {exc}"}
        return
    yield from ui._job_stream(
        tl_state, public, "p_run", ui._preprocess_events,
        video, strategy, scene_sens, smart_th, min_clip_d, max_clip_d,
        use_black, black_th, use_freeze, freeze_d, use_blur, blur_th,
        use_motion, motion_sensitivity, _repeat_value(repeat_strength), _merge_value(merge_threshold, merge_encoder),
        merge_encoder, target_clips, progress=progress, request=request)


def _preprocess_events(ui, video, strategy, scene_sens, smart_th, min_clip_d,
                       max_clip_d, use_black, black_th, use_freeze, freeze_d,
                       use_blur, blur_th, use_motion, motion_sensitivity, repeat_strength=0.0,
                       merge_threshold=None, merge_encoder=_DEFAULT_ENCODER, target_clips=0, *,
                       tl_state, progress, start_task_id, start_track_id, cancel_ev, start_video=None):
    if not video:
        yield {"p_log": "❌ 请先导入视频"}
        return
    if progress is None:
        progress = gr.Progress()
    if merge_encoder is _DEFAULT_ENCODER:
        merge_encoder = ui._MERGE_ENCODER_DEFAULT
    merge_threshold = _merge_value(merge_threshold, merge_encoder)
    model_label = "不合并" if merge_encoder == "none" else _MERGE_LABELS[merge_encoder]
    if merge_encoder == "none":
        target_clips = 0
    start = f"准备切片 · 合并方式：{model_label}"
    if target_clips:
        start += f" · 目标 {target_clips} 段"
    progress(0, start)
    yield {"p_log": "", "agent_prog": _prog_html(0, start)}
    stages = []
    events = getattr(cancel_ev, 'model_events', None) or queue.Queue()
    state = {"stats": None, "err": None}
    target_suffix = f"（目标 {target_clips} 段）完成"

    def report_progress(f, d=""):
        if cancel_ev.is_set():
            raise InterruptedError("预处理已取消")
        events.put(('progress', (f, d)))


    def prep_progress(f, d=""):
        # 后端切片完成后仍须核对时间映射、测量并落轨，不能提前报成功。
        if f < 1:
            report_progress(f * .85 if ui.SCENE_LAB else f, d)

    def preprocess_and_measure():
        try:
            device_ui.check_device(cancel_ev, model=strategy == "smart_cut" or merge_encoder == "viclip")
            extra = {"repeat_strength": repeat_strength} if repeat_strength else {}
            extra.update(_continuity_options(getattr(cancel_ev, "merge_continuity", False),
                                             merge_encoder, target_clips, merge_threshold))
            if ui.SCENE_LAB:
                extra["scene_only"] = True
            if ui.SCENE_LAB or hasattr(cancel_ev, 'runs_dir'):
                root = getattr(cancel_ev, 'runs_dir', ui.RUNS_DIR)
                extra["run_dir"] = job_folder(cancel_ev, root, 'scene-prep-')
            with _prep_handoff(ui, strategy, merge_encoder, cancel_ev):
                state["stats"] = ui.preprocess_video(
                    video, strategy=strategy,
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
            if ui.SCENE_LAB:
                _verify_and_measure(ui, state, cancel_ev, start_video, report_progress)
        except Exception as e:
            state["err"] = e
        finally:
            events.put(('done', None))

    start_worker(cancel_ev, preprocess_and_measure)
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
        elif not cancel_ev.is_set():
            yield _report_prep_stage(*value, stages, progress, target_clips, target_suffix)
    if not state["err"] and not cancel_ev.is_set():
        progress(.99, "正在写入切片")
        yield {"p_log": "\n".join(stages), "agent_prog": _prog_html(.99, "正在写入切片")}
    if state["err"] or cancel_ev.is_set():
        yield from _prep_failure(ui, state, cancel_ev, progress, stages)
        return
    log_text, summary = _prep_summary(ui, state, stages, model_label, merge_encoder, target_clips, repeat_strength)
    yield from _publish_prep_result(ui,
        state, stages, video, start_video, start_task_id, start_track_id, tl_state, progress, cancel_ev, log_text, summary)


def _prep_handoff(ui, strategy, merge_encoder, cancel):
    mac_warm = sys.platform == 'darwin' and os.environ.get('HIGHLIGHT_MAC_WARM') == '1'
    if (not ui.SCENE_LAB or not (ui._WIN_WARM or mac_warm) or accel.selected(cancel) == 'cpu'
            or (merge_encoder != 'viclip' and not (mac_warm and strategy == 'smart_cut'))):
        return nullcontext()
    from ..agent.wemm_windows_pool import pool
    if merge_encoder == 'viclip':
        cancel.before_viclip = pool.gpu_handoff
    # TransNet 在预处理内部启动。先等旧 MPS 进程退出，并防止切换项目重新占槽。
    if mac_warm and strategy == 'smart_cut':
        return pool.gpu_handoff(cancel)
    return nullcontext()


def _report_prep_stage(f, d, stages, progress, target_clips, target_suffix):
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


def _prep_failure(ui, state, cancel_ev, progress, stages):
    if cancel_ev.is_set() or isinstance(state['err'], InterruptedError):
        progress(1.0, "已取消")
        yield {"p_log": "\n".join(stages + ["🛑 预处理已取消，未修改轨道。"]),
               "agent_prog": _prog_html(0, "预处理已取消")}
        return
    failure = "预处理失败"
    progress(1.0, failure)
    if device_issue := device_ui.device_message(state["err"]):
        detail = "❌ " + device_issue
    elif ui.SCENE_LAB:
        detail = _SCENE_TIME_WARNING if state.get('verifying') else f'❌ {failure}，未修改轨道。'
    else:
        detail = f"❌ {failure}：{state['err']}"
    yield {"p_log": "\n".join(stages + [detail]),
           "agent_prog": _prog_html(0, "预处理失败"),
           "p_state": None}
    return


def _prep_summary(ui, state, stages, model_label, merge_encoder, target_clips, repeat_strength):
    stats = state["stats"]
    rm = stats["removed_sec"]
    proxy_ok = stats.get("proxy") and os.path.exists(stats["proxy"])
    if proxy_ok:
        log_text = f"✅ 预处理完成 · {stats['strategy_label']}"
    else:
        log_text = "⚠️ 未能生成处理后的视频，已保留原片。"
    merge = stats.get("merge")
    note = stats.get("note")
    summary, timings = [], []
    if merge:
        disabled = merge.get("disabled") or merge_encoder == "none"
        if disabled:
            mode, stage = "不合并，保留短片段", "片长校验"
        elif merge["visual"]:
            actual = _MERGE_LABELS.get(merge.get("encoder"), model_label)
            mode = f"{actual} 按画面相似度合并"
            stage = "视觉合并"
        elif merge.get("fallback"):
            mode = "视觉合并未完成，仅校正片长"
            stage = "合并阶段"
            if merge["fallback"] not in (note or ""):
                note = "；".join(filter(None, (note, f"未按画面合并，仅校正片长：{merge['fallback']}")))
        elif merge.get("prefilter") == "cpubone_nano" and merge_encoder == "viclip":
            mode = "CPUBone-Nano 预筛后无需调用 ViCLIP"
            stage = "画面预筛"
        else:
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
    if stats.get("motion_path") and not ui.SCENE_LAB:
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
    return log_text, summary


def _publish_prep_result(ui, state, stages, video, start_video, start_task_id, start_track_id, tl_state, progress, cancel_ev, log_text, summary):
    stats = state["stats"]
    p_state = {"proxy": stats["proxy"], "orig": video,
               "mapping_path": stats["mapping_path"],
               "segments_path": stats["segments_path"],
               "clips_path": stats["clips_path"], "stats": stats}
    if ui.SCENE_LAB:
        p_state["prepared"] = state["prepared"]
        p_state["start_video"] = start_video
        p_state["same_clean"] = state.get("same_clean", True)
    log_text = '\n'.join([*stages, log_text])
    out = {"p_log": log_text, "p_stats": "\n".join(summary) + device_ui.usage(cancel_ev), "p_state": p_state}
    send = ui.send_to_editing(p_state, video, tl_state,
                           target_task_id=start_task_id,
                           target_track_id=start_track_id)
    # 缩略图可能耗时数秒，落点和当前视图必须在最后一次耗时操作后判断。
    if cancel_ev.is_set():
        yield from _prep_failure(ui, state, cancel_ev, progress, stages)
        return
    committed = send.get(ui.tl_state)
    if start_task_id and not committed:
        progress(1.0, "未写入预处理结果")
        if ui.SCENE_LAB and ui.log_all in send:
            yield {'p_log': '\n'.join([*stages, send[ui.log_all]]), 'agent_prog': _prog_html(0, '未写入预处理结果')}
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
    out.update(ui._btns_upd(committed))
    yield out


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
    from ..agent.track_video import confirm_scene_tail
    video, stamp = prepared['video'], prepared['stamp']
    try:
        return (scene_ui._stamp(video) == stamp and confirm_scene_tail(video, edl, duration, job)
                and scene_ui._stamp(video) == stamp)
    except OSError:
        return False


def send_to_editing(ui, p_state, cur_video, tl_state_v=None,
                    target_task_id=None, target_track_id=None):
    if not p_state:
        return {ui.prep_state: None}
    orig = p_state["orig"]
    if cur_video and _video_fingerprint(cur_video) != _video_fingerprint(orig):
        return {ui.prep_state: None}
    from .preprocess import load_mapping
    mapping = [] if ui.SCENE_LAB else load_mapping(p_state["mapping_path"])
    st = dict(p_state)
    st["mapping"] = mapping
    st["task_id"] = target_task_id  # 预处理 State 跨项目共享，本地任务只复用本项目的结果。
    proxy = p_state.get("proxy")
    new_src = proxy if proxy and os.path.exists(proxy) else orig
    prepared = None
    if ui.SCENE_LAB:
        prepared = p_state.get("prepared")
        if (not prepared or not target_task_id or not target_track_id
                or new_src != proxy or new_src != prepared["video"]):
            return {ui.prep_state: None}
        init_edl = scene_ui.prep_edl(prepared)
    else:
        init_edl = _read_prepared_clips(p_state)
    upd = {ui.prep_state: st}
    # 先准备媒体产物，期间不保留待写回的项目/轨道副本。其他项目仍可编辑。
    if target_task_id or (tl_state_v and tl_state_v.get("tasks")):
        stats = p_state.get("stats") or {}
        media, tail_job = _probe_prepared_media(ui, new_src, init_edl, target_task_id, prepared, stats)
        # 此处仅构建候选；最终核实取消票之前不能原地改写 Gradio 持有的轨道。
        state = dict(tl_state_v or {})
        task = (next((t for t in state.get("tasks", []) if t["id"] == target_task_id), None)
                if target_task_id else _cur_task(state))
        if not task:
            return {ui.prep_state: gr.update()}
        track_id = target_track_id or task["active_track"]
        act = next((t for t in task["tracks"] if t["id"] == track_id), None)
        if not act:
            return {ui.prep_state: gr.update()}
        if ui.SCENE_LAB:
            verified = _check_prepared_timing(ui, task, state, track_id, target_task_id, tail_job, p_state, media, init_edl)
            if isinstance(verified, dict):
                return verified
            basis, timing = verified
        before = task
        rebased = ui.SCENE_LAB and (not p_state.get("same_clean", True) or not _scene_can_recut(task, media, timing))
        if ui.SCENE_LAB and not rebased:
            media["kept_pts"] = task.get("kept_pts") or []
        previous_pts = task.get("kept_pts") or []
        # 时间线未删帧时沿用已加载的原片预览，避免重新缓冲；真实删减则切到代理视频。
        identity = (stats.get("orig_duration") is not None
                    and stats.get("good_intervals") == [[0, stats["orig_duration"]]]
                    and stats.get("clean_duration") == stats["orig_duration"])
        preview_original = bool(ui.SCENE_LAB and identity and basis[1] is not None and new_src != orig)
        refresh_monitor = _monitor_path(task) != (orig if preview_original else new_src)
        task = {**task, **media, "active_track": track_id}
        if ui.SCENE_LAB:
            task['thumbs'] = media.get('thumbs', [])
            task.pop('global_description', None)
            task.pop('_preview_cache', None)
            task['clips'] = []
        if act["kind"] == "edit":
            if not init_edl:
                return {ui.prep_state: gr.update()}
            updated = dict(act, clips=init_edl, sel=-1)
            updated.pop("selSet", None)
            if rebased:
                updated.pop('frame_pins', None)
            task["tracks"] = [updated if t["id"] == track_id else t for t in task["tracks"]]
        else:
            new_track = _new_edit_track(task, init_edl)
            task["tracks"] = task["tracks"] + [new_track]
            task["active_track"] = new_track["id"]
        if ui.SCENE_LAB:
            task['_preview_original'] = preview_original
            task["_scene_input"] = orig
            task['_scene_timing'] = timing
            _park_media(before, task)
            task["_scene_prep"] = dict(prepared, task_id=task["id"], track_id=task["active_track"],
                                       original=basis[:2])
            if not scene_ui.matches(task, _active(task), task["_scene_prep"]):
                return {ui.prep_state: gr.update()}
            _set_selection(_active(task), {"sel": 0})
        # 默认轨的空快照也要进入新轨的撤销栈。信箱带项目和轨道 ID。
        _active(task)["history_limit"] = max(act.get("history_limit", 0), len(act["clips"]), len(init_edl))
        if ui.SCENE_LAB and act['kind'] == 'edit':
            upd[ui.undo_push] = _recut_undo_msg(ui, before, task)
        else:
            upd[ui.undo_push] = ui._edl_undo_msg(task, act["clips"], act,
                                                  kept_pts=[] if act['kind']=='source' else previous_pts)
        upd[ui.tl_state] = _replace_task(state, task)
        if state["active_task"] != task["id"]:
            return upd  # 后台项目不重绘前台的监视器、轨道和信息卡
        upd[ui.tl_html], _ = ui._render_task(task, state)
        upd[ui.clip_info] = ui._selected_info(task)
        if act["kind"] == "source":
            upd[ui.track_sel] = _tracksel_upd(task)
    else:
        refresh_monitor = True
        task = _create_prepared_project(ui, tl_state_v, init_edl, new_src, upd)
    # 不回写上传区和折叠面板，保留用户的文件、展开状态和滚动位置。
    if refresh_monitor:
        upd[ui.monitor] = _monitor_path(task)
    return upd


def _read_prepared_clips(p_state):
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
    return init_edl


def _probe_prepared_media(ui, new_src, init_edl, target_task_id, prepared, stats):
    media = {"video_path": new_src, "compilation": None, "kept_pts": []}
    try:
        p = T.probe_video(new_src)
        media.update(duration=p["duration"], fps=p["fps"] or 25.0)
    except Exception:
        pass
    try:
        cache = os.path.dirname(new_src) if ui.SCENE_LAB else ui._thumb_cache_dir(new_src)
        media["thumbs"] = ui._ensure_thumb_strip(new_src, cache, n=30)
    except Exception:
        pass

    # 额外探测也必须在取最新任务、核对作业及源世代之前完成。

    tail_job = None
    if ui.SCENE_LAB and 'duration' in media:
        end = init_edl[-1]["end"]
        if end <= media["duration"] + .005001:
            media["duration"] = max(end, media["duration"])
        else:
            tail_job = ui._TASK_JOBS.get(target_task_id)
            if _confirmed_clean_tail(tail_job, prepared, stats, init_edl, media['duration']):
                media['duration'] = end
    return media, tail_job


def _check_prepared_timing(ui, task, state, track_id, target_task_id, tail_job, p_state, media, init_edl):
    stats = p_state["stats"]
    prepared, orig = p_state["prepared"], p_state["orig"]
    end = init_edl[-1]["end"]
    from ..agent.project_state import scene_timing
    job = ui._TASK_JOBS.get(target_task_id)
    if (not job or job.is_set() or job.source is not state.get("_source")
            or (tail_job is not None and job is not tail_job)
            or task.get("video_path") != p_state["start_video"] or task["active_track"] != track_id
            or state.get("_source", {}).get("expired")):
        return {ui.prep_state: gr.update()}
    basis = _scene_basis(task)
    if (not basis or basis != getattr(job, 'scene_basis', None) or orig != basis[0]
            or 'duration' not in media):
        return {ui.log_all: _SCENE_TIME_WARNING}
    try:
        timing = scene_timing(dict(orig_duration=stats.get('orig_duration'),
                                   clean_duration=stats.get('clean_duration'), end=end,
                                   good_intervals=stats.get('good_intervals'),
                                   seams=list(prepared['seams'])), media['duration'])
    except ValueError:
        return {ui.log_all: _SCENE_TIME_WARNING}
    if (getattr(job, 'scene_measurement', None) is not prepared or prepared['video'] != media['video_path']
            or not prepared.get('stamp') or _local_stamp(media['video_path']) != prepared['stamp']):
        return {ui.log_all: _SCENE_TIME_WARNING}
    return basis, timing


def _create_prepared_project(ui, tl_state_v, init_edl, new_src, upd):
    state = tl_state_v
    tl_upd = ui._tl_update(init_edl, [], new_src,
                        run_dir=ui._thumb_cache_dir(new_src),
                        default_source="preprocess", state=state)
    task = _cur_task(tl_upd["tl_state"])
    tl_html_v, _ = ui._render_task(task, tl_upd["tl_state"], reset_undo=True)
    upd[ui.clip_info] = ui._selected_info(task)
    upd[ui.tl_html] = tl_html_v
    upd[ui.tl_state] = tl_upd["tl_state"]
    upd[ui.track_sel] = tl_upd["track_sel"]
    upd[ui.task_tabs] = tl_upd["task_tabs"]
    return task


def clear_prep_outputs(ui, p_state, prep_state, cur_video=None):
    if _proxy_echo(cur_video, p_state or prep_state):
        yield {ui.vid_acc: gr.update()}
        return
    if not p_state and not prep_state:
        yield {"p_state": None, "prep_state": None,
               ui.vid_acc: gr.Accordion(label="视频源", open=True)}
        return
    yield {"p_log": "已更换视频",
           "p_state": None, "prep_state": None,
           ui.vid_acc: gr.Accordion(label="视频源", open=True)}


def _verify_and_measure(ui, state, cancel_ev, start_video, report):
    # 对比重开的净片；内容变化时改用新时间基，旧媒体随本次撤销记录保留。
    if cancel_ev.verify_clean:
        report(.85, "正在核对处理后的视频")
        state['verifying'] = True
        state['same_clean'] = filecmp.cmp(start_video, state['stats']['proxy'], shallow=False)
        state['verifying'] = False
    report(.86, "测量模糊、运动与抖动")
    started = ui.time.monotonic()
    state["prepared"] = scene_ui.measure_final(state["stats"], cancel_ev)
    cancel_ev.scene_measurement = state["prepared"]
    state["measure_s"] = ui.time.monotonic() - started
    report(.99, "模糊、运动和抖动检测完成")
