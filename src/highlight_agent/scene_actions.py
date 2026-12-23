import copy
import os
import queue
import gradio as gr
from . import scene_ui
from .agent import device_ui
from .agent.local_models import WEMM
from .clip_notes import _line_id, _with_physical
from .job_cancellation import job_folder, start_worker
from .processing_jobs import _cancel_drained, _job_log, _model_update, _prog_html
from .timeline_state import _active, _park_media, _replace_task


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
    # 三方必须一致，不能从 supplements 补选或拼接。checked_edl 已确保成员不重复。
    for raw, clip in zip(result["edl"], edl, strict=True):
        sid = raw["scene_id"]
        if (type(sid) is not int or clip["seg_ids"] != [mains.get(sid)]
                or approved.get(clip["seg_ids"][0]) != sid):
            raise ValueError("高光不是本事件的唯一主片")


def _scene_events(ui, key, local_model, prepared, state, tid, track_id, cancel, progress, *,
                  overwrite_track=False, wemm_batch=True, cloud=None, target_clips=None, target_duration=None):
    from .agent.scene_backend import CloudBindingError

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
    logs.append(f"选片 · {name}")
    events = getattr(cancel, 'model_events', None) or queue.Queue()
    stages = {1: "识别场景", 2: "分析切片", 3: "选片与复核" if mode == "wemm" else "比较相似片段"}
    completed = set()

    def report(stage, done, total, message):
        if cancel.is_set():
            raise InterruptedError
        text = f"{stage}/3 {stages[stage]} · {done}/{total}"
        fraction = (stage - 1 + done / max(1, total)) / 3
        milestone = stages[stage] if done == total and total > 0 else None
        events.put(("progress", (fraction, text, milestone)))

    def analyze_scene_selection():
        error = "场景分析失败，未修改轨道。请检查模型配置和运行记录。"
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
            if mode == "wemm":
                events.put(("record", f"运行记录：runs/{os.path.basename(folder)}/"))
            result = _analyze_scene_clips(ui, mode, folder, prepared, measured, manual, cancel, report,
                                          current, wemm_batch, cloud)
            if not current():
                raise InterruptedError
            error = "选片结果与原切片不符，未修改轨道。"
            edl = _annotate_selected_clips(result, measured, manual, cancel)
            if mode == "wemm" and "anchors" in result:
                error = "WeMM 选片结果与原切片校验不符，未修改轨道。"
            _record_scene_evidence(mode, result, edl, measured, events)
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
            events.put(("error", device_ui.device_message(exc) or error))

    start_worker(cancel, analyze_scene_selection)
    yield {"agent_state": None, "agent_prog": _prog_html(0, "准备场景总览")}
    value = yield from _drain_scene_progress(events, cancel, logs, progress, completed, failure)
    if value is not None:
        yield from _commit_scene_selection(ui, value, current, failure, mode, manual, origin, prepared, state,
                                           tid, track_id, overwrite_track, logs, progress, cancel)
        return


def _analyze_scene_clips(ui, mode, folder, prepared, measured, manual, cancel, report, current, wemm_batch, cloud):
    from .agent.scene_backend import BoundSceneCloud, analyze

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
        options["wemm_batch"] = wemm_batch
    else:
        # 未带选择的旧调用也不能退回 HighlightAgent 的全局账号。
        options['cloud'] = cloud if cloud is not None else BoundSceneCloud(None, None)
    session = None
    if mode == "wemm" and ui._warm_enabled():
        try:
            from .agent.wemm_runtime import warm_session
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


def _commit_scene_selection(ui, value, current, failure, mode, manual, origin, prepared, state, tid, track_id,
                            overwrite_track, logs, progress, cancel):
    result, edl, folder, measured = value
    if not current():
        yield failure("原项目或轨道已变化，未写入结果。")
        return
    if not edl:
        message = "未选出精彩片段，已保留原轨道。"
        if manual:
            message = f"未选出精彩片段，已保留{origin}。"
        elif mode == "wemm" and "anchors" in result:
            message = "WeMM 未选出合适的片段，已保留原轨道。"
        update = failure(message)
        # 仅已通过原版逐片校验的空结果能更新概述；不改变剪点、选区和操作栈。
        if result['summary']:
            task = next(t for t in state['tasks'] if t['id'] == tid)
            target = dict(task, global_description=result['summary'])
            _park_media(task, target)
            update['tl_state'] = _replace_task(dict(state), target)
            if state['active_task'] == tid:
                update['clip_info'] = ui._selected_info(target)
                update['tl_html'] = ui._render_task(target, update['tl_state'])[0]
            if not current():
                yield failure("原项目或轨道已变化，未写入结果。")
                return
        yield update
        return
    updated = ui._tl_update(edl, [], prepared["video"], folder,
                         state=state, target_task_id=tid, target_track_id=track_id,
                         strict_target=True, scene_prep=measured, overwrite_track=overwrite_track,
                         global_description=result["summary"])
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
    yield {**updated, **ui._btns_upd(latest), "log": "\n".join(logs) + device_ui.usage(cancel),
           "agent_prog": _prog_html(1, summary)}
    return


def _record_scene_evidence(mode, result, edl, measured, events):
    if mode == "wemm" and "anchors" in result:
        _check_scene_anchors(result, edl, measured)
        pairs = sum(a["pairs"] for a in result["anchors"])
        possible = sum(a["possible_pairs"] for a in result["anchors"])
        events.put(("ranking", f"主片比较：{pairs}/{possible} 对（不含补片）"))
    for warning in result['warnings']:
        events.put(('record', f'⚠️ {warning}'))
