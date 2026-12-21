import copy
import json
import math
import queue
import re
import threading
import gradio as gr
from .agent import acceleration as accel, device_ui, shot_tags as ST
from .agent.local_models import WEMM
from .agent.tools import DIMENSIONS
from .clip_details import _clip_tags, _score_total, _tag_choices, _with_custom_tags
from .clip_notes import _merged_desc, _with_physical
from .editor_sessions import _local_editor, _model_session
from .processing_jobs import _bind_models, _cancel_drained, _job_log, _model_update
from .timeline_state import (
    _active,
    _cur_task,
    _local_stamp,
    _matches_track,
    _replace_task,
)


def _assessment_request(ui, text, state, cursor):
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
    with ui._job_lock:
        if n <= cursor.get("n", 0):
            return None
        cursor["n"] = n
        task = _cur_task(state)
        if (not task or state.get("active_task") != task["id"] or not _matches_track(task, data, cursor)
                or task.get("active_track") != data["track_id"]
                or any(ui._busy(t) for t in state["tasks"])):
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
        ev = ui._job_register(task["id"], state.setdefault("_source", {}))
        if ev is None:
            return None
        ev.assessing = True
        return data, video, clip, before, ev


def _assessed_clip(ui, clip, result):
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
    if not ui._scene_card(clip):  # 单片旧四维评估不能冒充三阶段的五档评级
        updated.update(scores=dict(scores), score=total)
    return updated


def _assess_worker(ui, messages, video, clip, options, cancel):
    # 仅后端明确标为安全的错误可见；不记录异常原文、请求或模型输出。
    try:
        from .agent.clip_assessment import AssessmentError, assess_clip
        try:
            if options.get("mode") == "local":
                device_ui.check_device(cancel, model=True)
                if options['local_model'] == WEMM and (issue := ui._wemm_issue(cancel)):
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
        messages.put(("done", ui._assessed_clip(clip, result)))
    except Exception:
        messages.put(("error", "评估失败，请在「设置」中检查模型或稍后重试。"))


def _assessment_task(ui, state, request):
    """选择和项目名可变，视频、轨和目标切片必须与发起时完全一致。"""
    data, video, original, before, ev = request
    tid, idx = data["task_id"], data["idx"]
    task = next((t for t in state["tasks"] if t["id"] == tid), None)
    if (not task or ev.is_set() or ui._TASK_JOBS.get(tid) is not ev or ev.source.get("expired")
            or state.get("_source") is not ev.source or task.get("video_path") != video
            or task.get("active_track") != data["track_id"] or not _matches_track(task, data)):
        return None
    track = _active(task)
    clips = track["clips"]
    if (track["kind"] != "edit" or idx >= len(clips) or clips[idx] is not original
            or original != before):
        return None
    return task


def _commit_assessment(ui, state, request, replacement, cursor):
    data, _, _, before, _ = request
    tid, idx = data["task_id"], data["idx"]
    task = ui._assessment_task(state, request)
    stale = {"log": "⚠️ 原切片已变化，未写入评估结果"}
    if not task:
        return stale
    track = _active(task)
    clips = track["clips"]
    if replacement == before:
        cursor[tid, track["id"]] = data["n"]
        return {"log": "✅ AI 评估完成，结果未变化"}
    after, out = ui._clip_update(task, track, idx, replacement)
    if state.get("active_task") == tid:
        out["tl_html"] = ui._render_task(after, state)[0]
        out["clip_info"] = ui._selected_info(after)
    with ui._job_lock:
        if (ui._assessment_task(state, request) is not task or _active(task) is not track
                or track["clips"] is not clips):
            return stale
        cursor[tid, track["id"]] = data["n"]
        out["tl_state"] = _replace_task(state, after)
        if state.get("active_task") != tid:
            return {"tl_state": state, "undo_push": out["undo_push"]}
        changed = "分类和描述，五档评分保持不变" if ui._scene_card(before) else "分类、评分和描述"
        out["log"] = f"✅ 切片 #{idx + 1} AI 评估完成，已更新{changed}"
        return out


def on_clip_assess(ui, text, state, mode, local_model, provider, model, model_owner, cursor,
                   request: gr.Request = None):
    if mode == 'cloud' and request is not None and not _local_editor(request):
        yield {'log': '⚠️ 请在本机编辑器中运行云端评估。'}
        return
    session = _model_session(request) if mode == 'local' and local_model == WEMM else None
    try:
        target = ui._assessment_request(text, state, cursor)
    except accel.DeviceError:
        yield {"log": "⚠️ " + device_ui.NOT_READY}
        return
    if not target:
        yield {"log": gr.skip()}
        return
    data, video, _, before, ev = target
    tid = data["task_id"]

    def owns_job():
        return (ui._TASK_JOBS.get(tid) is ev and not ev.source.get("expired")
                and state.get("_source") is ev.source)

    out = {"log": "🛑 AI 评估已取消"}
    stages = [f"⏳ 正在评估切片 #{data['idx'] + 1}…"]
    try:
        stamp = _local_stamp(video) if session else None
        options = dict(mode=mode, local_model=local_model, provider=provider,
                       model=model.strip() if isinstance(model, str) else "")
        if mode == 'cloud':
            # options 仅交给评估线程；空值也要冻结，不能在首帧后重新读取。
            options['api_key'] = ui._page_api_key(provider, request)
        yield {ui.assess_cfg_btn: gr.update(value="⏳ 评估中…", interactive=False),
               "log": stages[0], "agent_prog": ""}
        if ui._assessment_task(state, target) is None:
            out = {"log": "🛑 AI 评估已取消，未修改切片"}
        elif session and (stamp is None or stamp != _local_stamp(video)):
            out = {'log': '⚠️ 评估素材不可用或已变化，未修改切片。'}
        elif ((mode == "local" and local_model not in ui._LOCAL_CHOICES)
              or (mode == "cloud" and (provider != model_owner or provider not in ui.PROVIDER_LABELS
                                       or not options["model"])) or mode not in ("local", "cloud")):
            out = {"log": "⚠️ 请在「设置 → 通用 → 右键切片评估」中重新选择模型"}
        else:
            if session:
                _bind_models(ev, session, lambda: ui._assessment_task(state, target) is not None
                             and _local_stamp(video) == stamp)
            messages = getattr(ev, 'model_events', None) or queue.Queue()
            threading.Thread(target=ui._assess_worker, args=(messages, video, before, options, ev),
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
                           ui._commit_assessment(state, target, value, cursor))
                    break
    except Exception:
        out = {"log": "❌ AI 评估失败，未修改切片"}
    finally:
        ev.set()
        with ui._job_lock:
            if owns_job():
                if state.get("active_task") != tid:
                    out.pop("log", None)
                else:
                    out['agent_prog'] = ''
                out[ui.assess_cfg_btn] = gr.update(value=ui._ASSESS_LABEL, interactive=True)
            else:
                out = None
            if ui._TASK_JOBS.get(tid) is ev:
                ui._job_finish(tid)
    if out:
        if out.get("log"):
            out["log"] = _job_log(stages, out['log']) + device_ui.usage(ev)
        yield out
    # Gradio 流结束时重放末帧；不能重投状态、历史、日志或复位新任务的按钮。
    yield {"log": gr.skip()}
