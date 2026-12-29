import copy
import json
import os
import queue
import gradio as gr
from . import scene_ui
from ..agent import device_ui
from ..agent.local_models import WEMM
from ..agent.trace import diagnostics_enabled
from ..clip_notes import _line_id, _with_observation, _with_physical
from ..job_cancellation import job_folder, start_worker
from ..processing_jobs import _cancel_drained, _job_log, _model_update, _prog_html
from ..frontend.timeline_state import _active, _park_media, _replace_task


def _selection_summary(edl):
    seconds = sum(float(c["end"]) - float(c["start"]) for c in edl)
    return f"已选 {len(edl)} 段，共 {seconds:.2f} 秒"


def _scene_seams(measured, manual):
    # 分析、限额前校验和最终提交共用同一套“手动原子片不可再拆”边界。
    barriers = set(measured['seams'])
    if manual and barriers:
        for clip in measured['clips']:
            inner = {s for s in barriers if clip['start'] < s < clip['end']}
            if inner:
                barriers.difference_update(inner)
                barriers.update((clip['start'], clip['end']))
    return tuple(sorted(barriers))


def _check_scene_anchors(result, edl, prepared, *, submitted=None, wemm_selection='original'):
    from .scene_anchor import validate_selection

    bounds = {c['idx']: (c['start'], c['end']) for c in prepared['clips']}
    seams = _scene_seams(prepared, prepared.get('manual') is True)
    validate_selection(result, bounds, seams, checked=edl, submitted=submitted, wemm_selection=wemm_selection)


def _selection_input(result, measured, folder):
    from .scene_anchor import fingerprint
    clips = [(c['idx'], c['start'], c['end'], c['physical']) for c in measured['clips']]
    return fingerprint((result, str(folder), measured['task_id'], measured['track_id'],
                        str(measured['video']), measured['stamp'], clips, sorted(measured['seams']),
                        measured.get('manual'), measured.get('selected'), measured.get('notes')))


def _check_submission(value, binding):
    from .scene_anchor import fingerprint
    result, submitted, folder, measured = value
    if type(submitted) is not list or binding is None:
        raise ValueError('没有本轮提交回执')
    original, full, limits, approved = binding
    if _selection_input(result, measured, folder) != original or fingerprint(submitted) != approved:
        raise ValueError('审核结果或待写轨片段已改变')
    # 从入队之前的独立快照按同一上限重算，仅执行原有纯筛选，不调用模型。
    expected = scene_ui.limit_selection(json.loads(full), target_clips=limits[0], target_duration=limits[1])
    if fingerprint(expected) != approved:
        raise ValueError('片数、顺序或片段内容与本轮上限不符')
    return limits


def _scene_events(ui, key, local_model, prepared, state, tid, track_id, cancel, progress, *,
                  overwrite_track=False, wemm_batch=True, cloud=None, target_clips=None, target_duration=None,
                  wemm_selection='original'):
    from .scene_backend import CloudBindingError

    manual = bool(prepared and prepared.get('manual'))
    matches = scene_ui.manual_current if manual else scene_ui.matches

    def current():
        task = next((t for t in (state or {}).get("tasks", []) if t["id"] == tid), None)
        return (task and not cancel.is_set() and ui._TASK_JOBS.get(tid) is cancel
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
    name = WEMM if key == "f" else ui._SCENE_CLOUD
    origin = ('手动切片' if all(s == 'manual' for s, _ in prepared.get('selected', ()))
              else '当前轨道切片') if manual else '预切片'
    logs.append(f"选片 · {name}" + (" · 扩展版" if mode == "wemm" and wemm_selection == "extended" else ""))
    events = getattr(cancel, 'model_events', None) or queue.Queue()
    if mode == 'wemm':
        cancel.wemm_events = events
    stages = {1: "识别场景", 2: "分析切片", 3: "选片与复核" if mode == "wemm" else "比较相似片段"}
    completed = set()

    def report(stage, done, total, message):
        if cancel.is_set():
            raise InterruptedError
        text = f"{stage}/3 {stages[stage]} · {done}/{total}"
        fraction = (stage - 1 + done / max(1, total)) / 3
        milestone = stages[stage] if done == total and total > 0 else None
        events.put(("progress", (fraction, text, milestone)))

    binding = None  # 私有回执不进入可变消息载荷。

    def analyze_scene_selection():
        nonlocal binding
        error = "场景分析失败，未修改轨道。请检查素材和模型配置。"
        try:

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
                if issue := ui._wemm_issue(cancel):
                    events.put(('error', issue))
                    return
                if not current():
                    raise InterruptedError
                events.put(('progress', (0., '准备 WeMM 场景总览', None)))
            folder = job_folder(cancel, getattr(cancel, 'runs_dir', ui.RUNS_DIR), "scene-")
            if mode == "wemm" and diagnostics_enabled():
                events.put(("record", f"运行记录：runs/{os.path.basename(folder)}/"))
            receipts = []
            result = _analyze_scene_clips(ui, mode, folder, prepared, measured, manual, cancel, report,
                                          current, wemm_batch, cloud, on_verified=receipts.append,
                                          wemm_selection=wemm_selection)
            if mode == 'wemm':
                from .scene_anchor import require_receipt
                error = 'WeMM 选片结果与原切片校验不符，未修改轨道。'
                require_receipt(receipts, result, measured['clips'], _scene_seams(measured, manual))
            if not current():
                raise InterruptedError
            error = "选片结果与原切片不符，未修改轨道。"
            edl = _annotate_selected_clips(result, measured, manual, cancel)
            if mode == "wemm":
                error = "WeMM 选片结果与原切片校验不符，未修改轨道。"
            _record_scene_evidence(mode, result, edl, measured, events, wemm_selection=wemm_selection)
            # 先校验全部模型结果（含不会入选的片段），再按上限选取完整切片。
            from .scene_ui import limit_selection
            error = "选片上限无效，已保留原轨道。"
            from .scene_anchor import fingerprint
            original = _selection_input(result, measured, folder)
            full = json.dumps(edl, ensure_ascii=False, allow_nan=False)
            limits = (target_clips, target_duration)
            edl = limit_selection(edl, target_clips=target_clips, target_duration=target_duration)
            binding = (original, full, limits, fingerprint(edl))
            events.put(("result", (result, edl, folder, measured)))
        except InterruptedError:
            events.put(("error", "已取消或原轨道已变化，未写入结果。"))
        except CloudBindingError as exc:
            events.put(('error', str(exc)))
        except Exception as exc:
            events.put(("error", device_ui.device_message(exc) or error))

    start_worker(cancel, analyze_scene_selection)
    initial = {"agent_state": None, "agent_prog": _prog_html(0, "准备场景总览")}
    if mode == 'cloud':
        initial['log'] = '\n'.join(logs)
    yield initial
    value = yield from _drain_scene_progress(events, cancel, logs, progress, completed, failure)
    if value is not None:
        yield from _commit_scene_selection(ui, value, current, failure, mode, manual, origin, prepared, state,
                                           tid, track_id, overwrite_track, logs, progress, cancel, binding=binding,
                                           wemm_selection=wemm_selection)
        return


def _analyze_scene_clips(ui, mode, folder, prepared, measured, manual, cancel, report, current, wemm_batch, cloud,
                         *, on_verified=None, wemm_selection='original'):
    from .scene_backend import BoundSceneCloud, analyze

    video = prepared["video"]
    barriers = _scene_seams(measured, manual)
    clips = copy.deepcopy(measured["clips"])
    options = dict(mode=mode, run_dir=folder, seams=barriers,
                   cancel_event=cancel, progress=report)
    if mode == "wemm":
        options["wemm_batch"] = wemm_batch
        options["wemm_selection"] = wemm_selection
        if on_verified is not None:
            options["on_verified"] = on_verified
    else:
        # 未带选择的旧调用也不能退回 HighlightAgent 的全局账号。
        options['cloud'] = cloud if cloud is not None else BoundSceneCloud(None, None)
    session = None
    if mode == "wemm" and ui._warm_enabled():
        try:
            from ..agent.wemm_runtime import warm_session
            session = warm_session(folder, cancel_event=cancel)
        except ImportError:
            pass
    if session is None:
        if not current():
            raise InterruptedError
        result = analyze(video, clips, **options)
    else:
        with session as runtime:
            if not current():
                raise InterruptedError
            if runtime is not None or not ui._WIN_WARM:
                # 注入客户端时后端允许无比较器的旧协议，GUI 不可静默改路线。
                if "compare_pair" not in dir(runtime) or not callable(runtime.compare_pair):
                    raise RuntimeError("WeMM 运行时缺少片对比较能力")
                options["runtime"] = runtime
            result = analyze(video, clips, **options)
    return result


def _annotate_selected_clips(result, measured, manual, cancel):
    edl = scene_ui.checked_edl(result, measured)
    if manual:
        edl = [_with_physical(c, c['physical']) for c in edl]
    elif any(getattr(cancel, 'track_notes', ())):
        for c in edl:
            notes = (cancel.track_notes[i - 1] for i in c['seg_ids'])
            c['description'] = scene_ui._manual_description(notes, c['description'])
    notes = measured.get('notes', getattr(cancel, 'track_notes', ()))
    for c, row in zip(edl, result['edl'], strict=True):
        user = {line.strip() for i in c['seg_ids'] if notes for line in notes[i-1].splitlines()}
        generated = [_line_id(line) for line in row['description'].splitlines()
                     if line.strip() and line.strip() not in user]
        if generated:
            c['auto_lines'] = generated[:128]
    return edl


def _drain_scene_progress(events, cancel, logs, progress, completed, failure):
    last_device = None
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
            return None
        if kind == 'model':
            yield _model_update(value, logs, progress)
            continue
        if kind == 'wemm_device':
            identity, line = value
            if identity != last_device:
                if last_device is None and (choice := device_ui.wemm_choice(cancel)):
                    logs.append(f'本轮设备选择：{choice}')
                last_device = identity
                logs.append(line)
                yield {'log': '\n'.join(logs)}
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
        return value
    yield failure("高级处理已取消，未修改轨道。")


def _stage_observations(ui, state, tid, track_id, measured, reviews):
    """构造私有中间态；不能提前发布，也不能修改作业锁核对的原轨。"""
    task, = [t for t in state['tasks'] if t['id'] == tid]
    track = _active(task)
    if track['id'] != track_id or not scene_ui.matches(task, track, measured):
        raise ValueError(scene_ui.PREP_REQUIRED)
    if not any('description' in row for row in reviews):
        return state, None
    by_id = {row['idx']: row for row in reviews}
    clips = []
    for clip, ref in zip(track['clips'], measured['clips'], strict=True):
        row = by_id[ref['idx']]
        if 'physical' in row and row['physical'] != ref['physical']:
            raise ValueError('逐片观察与切片测量不符')
        clips.append(_with_observation(clip, row['description']))
    if clips == track['clips']:
        return state, None
    annotated = dict(track, clips=clips)
    if len(clips) > max(500, track.get('history_limit', 0)):
        annotated['history_limit'] = len(clips)
    target = dict(task, tracks=[annotated if t is track else t for t in task['tracks']])
    return _replace_task(dict(state), target), ui._edl_undo_msg(task, track['clips'], track)


def _include_observation_history(updated, prior):
    if not prior:
        return
    if 'undo_push' not in updated:
        updated['undo_push'] = prior
        return
    # 两个普通历史步骤共用一次原子提交和信箱去重；工程双栈格式不变。
    message = json.loads(updated['undo_push'])
    message['prior'] = json.loads(prior)['snap']
    updated['undo_push'] = json.dumps(message, ensure_ascii=False, separators=(',', ':'))


def _commit_scene_selection(ui, value, current, failure, mode, manual, origin, prepared, state, tid, track_id,
                            overwrite_track, logs, progress, cancel, *, binding, wemm_selection='original'):
    result, edl, folder, measured = value
    if not current():
        yield failure("原项目或轨道已变化，未写入结果。")
        return
    try:
        _, duration_limit = _check_submission(value, binding)
        if mode == "wemm":
            _check_scene_anchors(result, None, measured, submitted=edl, wemm_selection=wemm_selection)
        staged, prior = _stage_observations(ui, state, tid, track_id, measured, result['reviews'])
    except (ValueError, TypeError, KeyError, OverflowError):
        yield failure("选片结果与本轮审核或上限校验不符，未修改轨道。")
        return
    if not edl:
        message = "未选出精彩片段，已保留原轨道。"
        if manual:
            message = f"未选出精彩片段，已保留{origin}。"
        elif mode == "wemm":
            message = "WeMM 未选出合适的片段，已保留原轨道。"
        if result['edl']:
            reason = '时长上限内没有合适的完整片段' if duration_limit is not None else '未选出合适的完整片段'
            message = f'{reason}，已保留原轨道。'
        if prior:
            message += '逐片观察已写入原轨。'
        update = failure(message)
        # 已完成观察但零入选：只提交观察与概述，不建轨、不替换剪点或选区。
        if result['summary'] or prior:
            task = next(t for t in staged['tasks'] if t['id'] == tid)
            target = dict(task)
            if result['summary']:
                target['global_description'] = result['summary']
                _park_media(task, target)
            update['tl_state'] = _replace_task(dict(staged), target)
            _include_observation_history(update, prior)
            if state['active_task'] == tid:
                update['clip_info'] = ui._selected_info(target)
                update['tl_html'] = ui._render_task(target, update['tl_state'])[0]
            if not current():
                yield failure("原项目或轨道已变化，未写入结果。")
                return
        yield update
        return
    updated = ui._tl_update(edl, [], prepared["video"], folder,
                         state=staged, target_task_id=tid, target_track_id=track_id,
                         strict_target=True, scene_prep=measured, overwrite_track=overwrite_track,
                         global_description=result["summary"])
    _include_observation_history(updated, prior)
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
    if mode == "wemm":
        if wemm_selection == 'extended':
            selected = '、'.join('+'.join(f"#{i}（主片）" if i == c['main_id'] else f'#{i}'
                                         for i in c['seg_ids']) for c in edl)
        else:
            selected = "、".join(f"#{c['seg_ids'][0]}" for c in edl)
        logs.append(f"入选：{selected}")
    if progress is not None:
        progress(1., status)
    yield {**updated, **ui._btns_upd(latest), "log": "\n".join(logs) + device_ui.usage(cancel, omit_wemm=True),
           "agent_prog": _prog_html(1, summary)}
    return


def _record_scene_evidence(mode, result, edl, measured, events, *, wemm_selection='original'):
    if mode == "wemm":
        _check_scene_anchors(result, edl, measured, wemm_selection=wemm_selection)
        pairs = sum(a["pairs"] for a in result["anchors"])
        possible = sum(a["possible_pairs"] for a in result["anchors"])
        events.put(("ranking", f"主片比较：{pairs}/{possible} 对（不含补片）"))
    for warning in result['warnings']:
        events.put(('record', f'⚠️ {warning}'))
