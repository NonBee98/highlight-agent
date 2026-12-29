from contextlib import closing
import functools
import json
import uuid
import gradio as gr
from .editor_preferences import _persist, _scene_callbacks
from .nle_shortcuts import save_shortcuts


def map_component_outputs(ui):
    ui.outs = {"frame_reply": ui.frame_reply, "log": ui.log_all, "todos": ui.log_all,
            "assess_cfg_btn": ui.assess_cfg_btn,
            "start_btn": ui.start_btn,
            "p_run": ui.p_run,
            "render_btn": ui.render_btn,
            "agent_state": ui.agent_state,
            "agent_prog": ui.agent_prog,
            "monitor": ui.monitor,
            "clip_info": ui.clip_info, "thoughts": ui.log_all,
            "tl_html": ui.tl_html, "tl_state": ui.tl_state,
            "track_sel": ui.track_sel, "task_tabs": ui.task_tabs,
            "edl_out": ui.edl_out,
            "undo_push": ui.undo_push,
            "video": ui.video, "vid_acc": ui.vid_acc,
            "prep_state": ui.prep_state, "p_state": ui.p_state,
            "export_btn": ui.export_btn}
    ui.p_outs = {"p_log": ui.log_all, "p_stats": ui.log_all, "agent_prog": ui.agent_prog,
              "p_state": ui.p_state, "p_run": ui.p_run,
              "start_btn": ui.start_btn,
              "prep_state": ui.prep_state,
              "render_btn": ui.render_btn, "export_btn": ui.export_btn,
              # 去重写回：视频源/监视器/视频源卡片标题（send_to_editing 产出）
              "video": ui.video, "monitor": ui.monitor, "vid_acc": ui.vid_acc,
              "tl_state": ui.tl_state, "tl_html": ui.tl_html,
              "track_sel": ui.track_sel, "task_tabs": ui.task_tabs,
              "undo_push": ui.undo_push,
              "clip_info": ui.clip_info}


def connect_preprocessing(ui):
    # 桥接框由脚本写入。Gradio 的 input 仅响应用户输入，浏览器取消要监听 change。
    ui.job_cancel_request.change(ui.on_job_cancel, [ui.job_cancel_request, ui.tl_state], [],
                                queue=False, trigger_mode="multiple", show_progress="hidden",
                                api_visibility="private")
    ui.p_run.click(ui.wrap(ui.run_preprocess, ui.p_outs),
                [ui.video, ui.p_strategy, ui.scene_th, ui.smart_th, ui.min_clip_d, ui.max_clip_d,
                 ui.use_black, ui.black_th, ui.use_freeze, ui.freeze_d,
                 ui.use_blur, ui.blur_th, ui.use_motion, ui.motion_sensitivity, ui.tl_state,
                 ui.repeat_strength, ui.merge_threshold, ui.merge_encoder, ui.prep_target_clips, ui.merge_enabled],
                [ui.log_all, ui.p_state, ui.p_run, ui.start_btn, ui.prep_state, ui.agent_prog,
                 ui.monitor, ui.tl_html, ui.tl_state, ui.track_sel, ui.task_tabs,
                 ui.render_btn, ui.export_btn, ui.clip_info, ui.undo_push, ui.job_ticket],
                concurrency_limit=None,
                js="""(...args) => {
                    // Gradio 会在 Python 回调前校验隐藏的 Number。只改此次请求，不写回表单。
                    if (args[19] === false || args[17] === 'none') args[18] = 0;
                    return args;
                }""",
                show_progress="hidden").then(fn=None, queue=False, js="() => globalThis.NLE?.finishLaunch?.()")
    ui.video.change(ui.wrap(ui.clear_prep_outputs, ui.p_outs), [ui.p_state, ui.prep_state, ui.video],
                 [ui.log_all, ui.p_state, ui.prep_state, ui.vid_acc])
    # 不监听 input/change：输入 100 时不能拿中间的 1 或 10 去裁剪历史。
    gr.on([ui.undo_limit.submit, ui.undo_limit.blur], ui._apply_undo_limit, [ui.undo_limit, ui.undo_preference], [ui.undo_limit_value],
          preprocess=False, queue=True, trigger_mode="always_last", concurrency_id='undo_limit',
          concurrency_limit=1, show_progress="hidden", api_visibility="private")


def connect_preferences(ui):
    ui.shortcut_request.change(functools.partial(save_shortcuts, ui), [ui.shortcut_request, ui.shortcut_seq],
                               [ui.shortcut_value, ui.shortcut_seq], trigger_mode="always_last",
                               concurrency_id="shortcuts", concurrency_limit=1, show_progress="hidden",
                               api_visibility="private")
    ui.manual_inputs = [(ui.interval, "interval"), (ui.target_clips, "target_clips"),
                     (ui.target_duration, "target_duration")]
    ui.target_switches = [(ui.auto_clips, "auto_clips", ui.target_clips), (ui.auto_duration, "auto_duration", ui.target_duration)]
    ui.overwrite_controls = [ui.general_overwrite_track, ui.advanced_overwrite_track] if ui.SCENE_LAB else []
    if ui.SCENE_LAB:
        ui.overwrite_request = gr.Textbox(visible="hidden", interactive=False, container=False)
        ui.overwrite_seq = gr.State(0)
        # 浏览器内立即镜像，只监听用户 input；load 和对侧赋值都不会再触发。
        for control, peer in zip(ui.overwrite_controls, reversed(ui.overwrite_controls)):
            control.input(fn=None, inputs=[control], outputs=[peer, ui.overwrite_request],
                          js="""value => {
                              const seq = globalThis.__nleOverwriteSeq = (globalThis.__nleOverwriteSeq ?? 0) + 1;
                              return [value, JSON.stringify([seq, value])];
                          }""", queue=False, trigger_mode="multiple", show_progress="hidden")
        ui.overwrite_request.change(ui._save_overwrite_track, [ui.overwrite_request, ui.overwrite_seq], [ui.overwrite_seq],
                                 trigger_mode="multiple", concurrency_limit=1, show_progress="hidden",
                                 api_visibility="private")
    for control, name, slider in ui.target_switches:
        control.input(functools.partial(ui._select_target_auto, name), [control], [slider],
                      trigger_mode="always_last", concurrency_id=name, concurrency_limit=1,
                      show_progress="hidden", api_visibility="private")
    ui.legacy_controls = [] if ui.SCENE_LAB else [ui.auto]
    ui.route_outputs = [ui.route_mode, ui.b_box, ui.cd_box, ui.d_box, *ui.legacy_controls,
                     ui.route_details if ui.SCENE_LAB else ui.route_desc, ui.local_model, ui.provider, ui.api_key_in, ui.model_row, ui.cloud_shown]
    if ui.SCENE_LAB:
        ui.route_outputs.extend([ui.route_summary, ui.wemm_batch, ui.wemm_selection])
        ui.wemm_selection.input(ui._save_wemm_selection, [ui.wemm_selection], None, trigger_mode="always_last",
                                concurrency_id="wemm_selection", concurrency_limit=1, show_progress="hidden",
                                api_visibility="private")
        ui.wemm_batch.input(ui._save_wemm_batch, [ui.wemm_batch], None, trigger_mode="always_last",
                         concurrency_id="wemm_batch", concurrency_limit=1, show_progress="hidden",
                         api_visibility="private")
        ui.route_handler, ui.start_handler = _scene_callbacks(ui._select_route, ui.run_agent)
        ui.route_inputs = [ui.route, ui.route_mode]
        ui.route_triggers = [ui.route.input, ui.advanced_mode.input]
    else:
        ui.route_handler, ui.start_handler = ui._select_route, ui.run_agent
        ui.route_inputs = [ui.route, ui.auto, ui.route_mode]
        ui.route_triggers = [ui.route.input, ui.auto.input]
    ui.prep_inputs = (ui.scene_th, ui.smart_th, ui.min_clip_d, ui.max_clip_d, ui.use_black, ui.black_th, ui.use_freeze,
                   ui.freeze_d, ui.use_blur, ui.blur_th, ui.use_motion, ui.motion_sensitivity, ui.repeat_strength,
                   ui.merge_continuity)
    ui.prep_groups = [ui.prep_desc, ui.prep_scene_group, ui.prep_smart_group, ui.prep_len_group]
    ui.assess_fields = [ui.assess_local, ui.assess_provider, ui.assess_model]
    ui.app.load(ui._restore_route, None, [ui.route, ui.route_cfg_btn, *([ui.advanced_mode] if ui.SCENE_LAB else []),
                                   *ui.route_outputs, ui.model_sel,
                                   *(comp for comp, _ in ui.manual_inputs), ui.auto_clips, ui.auto_duration,
                                   *ui.overwrite_controls, ui.undo_limit, ui.undo_limit_value, ui.undo_preference,
                                   ui.shortcut_value, ui.p_strategy, ui.prep_cfg_btn, *ui.prep_groups, *ui.prep_inputs,
                                   ui.merge_enabled, ui.merge_encoder, ui.merge_options, ui.merge_minimum, ui.prep_target_clips, ui.merge_threshold,
                                   ui.assess_cfg_btn, ui.assess_mode, *ui.assess_fields, ui.assess_model_owner, ui.assess_api_key],
             queue=False, show_progress="hidden", api_visibility="private")
    ui.assess_save = dict(trigger_mode="always_last", show_progress="hidden", api_visibility="private",
                       concurrency_id="assessment_settings", concurrency_limit=1)
    ui.clear_assess = "value => { globalThis.NLE?.clearKey?.('assess_api_key'); return [value]; }"
    ui.assess_mode.input(ui._select_assess_mode, [ui.assess_mode], [*ui.assess_fields, ui.assess_api_key], js=ui.clear_assess, **ui.assess_save)
    ui.assess_local.input(lambda m: ui._save_setting("assess_local", m) if m in ui._LOCAL_CHOICES else None,
                       [ui.assess_local], None, **ui.assess_save)
    ui.assess_provider.input(ui._select_assess_provider, [ui.assess_provider],
                          [ui.assess_model, ui.assess_model_owner, ui.assess_api_key], js=ui.clear_assess, **ui.assess_save)
    ui.assess_model.input(ui._select_assess_model, [ui.assess_model, ui.assess_provider, ui.assess_model_owner],
                       None, **ui.assess_save)


def connect_route_selection(ui):
    if ui.SCENE_LAB:
        # 只镜像用户输入，不让迟到的显隐回包写回两个选择器。即便中间的本地
        for control, peer in ((ui.route, ui.advanced_mode), (ui.advanced_mode, ui.route)):
            control.input(fn=None, inputs=[control], outputs=[peer, ui.api_key_in],
                          js="""label => {
                              globalThis.NLE?.clearKey?.('advanced_api_key');
                              const q = globalThis.__nleRouteMode ??= {};
                              q.picked = label;
                              return [label, label === '本地小模型' ? '' : {__type__: 'update'}];
                          }""", queue=False, trigger_mode="multiple", show_progress="hidden",
                          api_visibility="private")
    ui.route_change = gr.on(
        ui.route_triggers, ui.route_handler, ui.route_inputs, ui.route_outputs,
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
        }""" % len(ui.route_inputs))
    # then 在成功和失败后都执行；仅在前端放行，不占用长任务队列。
    ui.route_change.then(fn=None, js="() => { globalThis.__nleRouteMode?.release?.(); }", queue=False)
    for _c, _k in ui.manual_inputs:
        _persist(_c, _k, ui._save_manual)
    for _c in ui.prep_inputs:
        _persist(_c, _c.elem_id, ui._save_prep)
    ui.preference_event = dict(queue=True, trigger_mode='always_last', concurrency_limit=1,
                            show_progress='hidden', api_visibility='private')
    ui.local_model.input(ui._select_local_model, [ui.local_model], [ui.local_model], **ui.preference_event)
    ui.merge_encoder.input(ui._select_merge_encoder, [ui.merge_encoder], [ui.merge_threshold],
                           concurrency_id='preference:merge_encoder', **ui.preference_event)
    gr.on([ui.merge_threshold.input, ui.merge_threshold.release], ui._save_merge_threshold,
          [ui.merge_encoder, ui.merge_threshold], None, preprocess=False,
          concurrency_id='preference:merge_encoder', **ui.preference_event)
    ui.merge_enabled.input(ui._select_merge_enabled, [ui.merge_enabled, ui.merge_encoder],
                        [ui.merge_options, ui.merge_minimum, ui.min_clip_d],
                        concurrency_id='preference:merge_encoder', **ui.preference_event)
    target = ui.prep_target_clips.input(ui._select_prep_target, [ui.prep_target_clips], [ui.merge_threshold],
                                        preprocess=False, concurrency_id='preference:merge_encoder', **ui.preference_event)
    target.then(lambda count: gr.update(interactive=ui._prep_target_value(count) == 0),
                [ui.prep_target_clips], [ui.merge_continuity], preprocess=False, **ui.preference_event)
    ui.p_strategy.input(ui._select_prep_strategy, [ui.p_strategy], ui.prep_groups, **ui.preference_event)


def _watch_background_summary(ui, handler, state_index, revision):
    # 后台空结果不重绘前台，也不入撤销栈。仅在已提交的概述确实改变时通知暂存。
    @functools.wraps(handler)
    def stream(*args):
        state = args[state_index] or {}
        owner = state.get('active_task')

        def summary(workspace):
            return next((t.get('global_description') for t in workspace.get('tasks', []) if t['id'] == owner), None)

        previous = summary(state)
        with closing(handler(*args)) as updates:
            for update in updates:
                latest = update.get(ui.tl_state)
                if (isinstance(latest, dict) and owner and latest.get('active_task') != owner
                        and ui.undo_push not in update and ui.tl_html not in update):
                    current = summary(latest)
                    if current and current != previous:
                        update[revision] = uuid.uuid4().hex
                        previous = current
                yield update
    return stream


def connect_advanced_processing(ui):
    ui.cloud_inputs = [ui.provider, ui.route, ui.cloud_shown]
    ui.key_submit = dict(queue=False, show_progress="hidden", api_visibility="private")
    ui.app.unload(ui._discard_page_keys)
    ui.api_key_in.submit(ui.update_api_key, [ui.api_key_in, *ui.cloud_inputs], [ui.api_key_in], **ui.key_submit)
    ui.assess_api_key.submit(ui._submit_assess_key, [ui.assess_api_key, ui.assess_provider, ui.assess_mode, ui.assess_model_owner],
                          [ui.assess_api_key], **ui.key_submit)
    ui.provider.input(ui.switch_provider, ui.cloud_inputs, [ui.api_key_in, ui.model_sel, ui.log_all],
                   js="(p, r, shown) => { globalThis.NLE?.clearKey?.('advanced_api_key'); return [p, r, shown]; }",
                   **ui.preference_event)
    ui.model_refresh.click(ui.fetch_models, ui.cloud_inputs, [ui.model_sel], api_visibility="private")
    ui.model_sel.input(ui.wrap(ui.select_model), [ui.model_sel, *ui.cloud_inputs], [ui.log_all])
    inputs = [ui.video, ui.route, ui.interval, ui.target_clips, ui.target_duration,
              *ui.legacy_controls, ui.prep_state, ui.tl_state, ui.local_model, ui.auto_clips, ui.auto_duration]
    outputs = [*dict.fromkeys(ui.outs.values()), ui.job_ticket]
    handler = ui.wrap(ui.start_handler)
    if ui.SCENE_LAB:
        inputs.extend([ui.provider, ui.model_sel, ui.advanced_overwrite_track, ui.wemm_batch, ui.wemm_selection])
        revision = gr.Textbox(elem_id='workspace_revision', elem_classes=['tl-hidden'],
                              container=False, show_label=False, interactive=False)
        outputs.append(revision)
        handler = _watch_background_summary(ui, handler, inputs.index(ui.tl_state), revision)
    ui.start_btn.click(handler, inputs, outputs,
                    concurrency_limit=None,
                    js="""(...args) => {
                        const q = globalThis.__nleRouteMode;
                        if (q && 'picked' in q) args[1] = q.picked;
                        return args;
                    }""" if ui.SCENE_LAB else None,
                    show_progress="hidden").then(fn=None, queue=False, js="() => globalThis.NLE?.finishLaunch?.()")
    ui.render_btn.click(ui.wrap(ui.render_edited), [ui.tl_state],
                     [ui.clip_info, ui.monitor, ui.tl_state, ui.tl_html,
                      ui.track_sel, ui.task_tabs, ui.render_btn, ui.export_btn, ui.log_all, ui.agent_prog],
                     show_progress="hidden")


def _timeline_write(ui, fn):
    # 非流式短写只返回一次；使用与帧命令共用的单调序号确认提交，前端收到后才移栈。
    @functools.wraps(fn)
    def submit(text, *args):
        result = fn(text, *args)
        try:
            data = json.loads(text)
        except (TypeError, ValueError, RecursionError):
            data = None
        if isinstance(data, dict) and type(data.get('n')) is int and 0 < data['n'] < 2**53:
            ok = isinstance(result.get('tl_html'), str) and 'tasks' in (result.get('tl_state') or {})
            result['frame_reply'] = json.dumps(dict(history=True, n=data['n'], ok=ok))
        return {ui.outs[k]: v for k, v in result.items()}

    return submit


def connect_measurements(ui):
    ui.timeline_queue = dict(concurrency_id="timeline_write", concurrency_limit=1)
    if ui.SCENE_LAB:
        # 与换源串行，避免上传尚未提交时切到本地读到空工作区。只响应用户输入，
        gr.on([ui.route.input, ui.local_model.input], ui._warm_route, [ui.route, ui.local_model, ui.tl_state],
              None, trigger_mode="always_last", show_progress="hidden", api_visibility="private",
              **ui.timeline_queue)
        ui.advanced_mode.input(lambda label, model, state: ui._warm_route(label, model, state),
                            [ui.advanced_mode, ui.local_model, ui.tl_state], None, trigger_mode="always_last",
                            show_progress="hidden", api_visibility="private", **ui.timeline_queue)
        ui.app.unload(ui._discard_wemm)
        ui.manual_probe.change(ui._probe_manual, [ui.manual_probe, ui.tl_state], [ui.manual_stage, ui.manual_ready],
                            trigger_mode='always_last', concurrency_limit=2, show_progress='hidden',
                            api_visibility='private')
        ui.manual_ready.change(ui._commit_manual, [ui.manual_ready, ui.manual_stage, ui.tl_state], [ui.tl_state, ui.tl_html],
                            trigger_mode='always_last', show_progress='hidden', api_visibility='private',
                            **ui.timeline_queue)


def connect_project_and_timeline(ui):
    ui.project_command.change(ui.project_action, [ui.project_command, ui.tl_state, ui.project_stage],
                           [ui.project_reply, ui.project_stage], trigger_mode="multiple", concurrency_limit=2,
                           show_progress="hidden", api_visibility="private")
    ui.project_commit.change(ui.commit_project, [ui.project_commit, ui.tl_state, ui.project_stage],
                          [ui.project_committed, ui.video, ui.monitor, ui.tl_state, ui.tl_html, ui.track_sel, ui.task_tabs,
                           ui.clip_info, ui.render_btn, ui.export_btn, ui.agent_state, ui.p_state, ui.prep_state,
                           ui.assess_cursor, ui.undo_push, ui.agent_prog],
                          trigger_mode="once", show_progress="hidden", api_visibility="private", **ui.timeline_queue)
    ui.tl_idx.change(ui.wrap(ui.on_tl_click), [ui.tl_idx, ui.tl_state],
                  [ui.tl_state, ui.clip_info], show_progress="hidden", **ui.timeline_queue)
    ui.tl_edit.change(_timeline_write(ui, ui.on_tl_edit), [ui.tl_edit, ui.tl_state, ui.assess_cursor],
                   [ui.tl_state, ui.tl_html, ui.clip_info,
                    ui.track_sel, ui.render_btn, ui.export_btn, ui.undo_push, ui.frame_reply], **ui.timeline_queue)
    ui.kf_edit.change(_timeline_write(ui, ui.on_kf_edit), [ui.kf_edit, ui.tl_state, ui.assess_cursor],
                   [ui.tl_state, ui.tl_html, ui.clip_info, ui.frame_reply], **ui.timeline_queue)
    ui.tl_sync.change(_timeline_write(ui, ui.on_tl_sync), [ui.tl_sync, ui.tl_state, ui.assess_cursor],
                   [ui.tl_state, ui.tl_html, ui.clip_info, ui.render_btn, ui.export_btn, ui.frame_reply, ui.monitor], **ui.timeline_queue)
    # 单选框的轨名跨项目重复；任务号随点击提交，不到回调执行时才决定删哪一页的轨。
    ui.scope_track = "(...args) => { args[args.length - 1] = document.querySelector('.tl-wrap')?.dataset.taskId || ''; return args; }"
    ui.track_sel.input(ui.wrap(ui.on_track_sel), [ui.track_sel, ui.tl_state, ui.task_idx],
                     [ui.tl_state, ui.tl_html, ui.monitor, ui.track_sel, ui.clip_info,
                     ui.render_btn, ui.export_btn], js=ui.scope_track, trigger_mode="multiple",
                     show_progress="hidden", **ui.timeline_queue)
    # 帧桥只有一次写入，回执必须和本次事件结束一起到达；否则连续撤销会抢在流结束前再次提交。
    @functools.wraps(ui.on_frame_edit)
    def frame_result(*args):
        return {ui.outs[k]: v for k, v in ui.on_frame_edit(*args).items()}

    ui.frame_request.change(frame_result, [ui.frame_request, ui.tl_state, ui.assess_cursor],
                         [ui.frame_reply, ui.tl_state, ui.tl_html, ui.track_sel, ui.render_btn, ui.export_btn, ui.clip_info, ui.undo_push, ui.monitor],
                         trigger_mode='multiple', api_visibility='private', show_progress='hidden', **ui.timeline_queue)
    ui.track_del.change(ui.wrap(ui.on_del_track), [ui.track_del, ui.tl_state, ui.task_idx],
                     [ui.tl_state, ui.tl_html, ui.track_sel, ui.monitor, ui.render_btn,
                      ui.export_btn, ui.clip_info, ui.undo_push], js=ui.scope_track,
                     show_progress="hidden", **ui.timeline_queue)
    ui.tab_outputs = [ui.tl_state, ui.tl_html, ui.task_tabs, ui.track_sel, ui.monitor,
                      ui.render_btn, ui.export_btn, ui.clip_info, ui.log_all, ui.video,
                      ui.vid_acc, ui.prep_state, ui.p_state, ui.agent_state,
                      ui.p_run, ui.start_btn, ui.assess_cfg_btn]
    ui.task_del.change(ui.wrap(ui.on_del_task), [ui.task_del, ui.tl_state], ui.tab_outputs,
                    show_progress="hidden", **ui.timeline_queue)
    ui.task_rename.change(ui.wrap(ui.on_task_rename), [ui.task_rename, ui.tl_state],
                       [ui.tl_state, ui.task_tabs], show_progress="hidden", **ui.timeline_queue)
    ui.task_add.change(ui.wrap(ui.add_project), [ui.task_add, ui.tl_state], ui.tab_outputs,
                    show_progress="hidden", **ui.timeline_queue)
    ui.clip_edit.change(ui.wrap(ui.on_clip_edit), [ui.clip_edit, ui.tl_state, ui.assess_cursor],
                     [ui.tl_state, ui.tl_html, ui.clip_info, ui.undo_push], trigger_mode="multiple",
                     show_progress="hidden", **ui.timeline_queue)
    ui.clip_assess.change(ui.wrap(ui.on_clip_assess),
                       [ui.clip_assess, ui.tl_state, ui.assess_mode, *ui.assess_fields, ui.assess_model_owner, ui.assess_cursor],
                       [ui.assess_cfg_btn, ui.log_all, ui.tl_state, ui.tl_html, ui.clip_info, ui.undo_push, ui.agent_prog],
                       trigger_mode="multiple", concurrency_limit=None, show_progress="hidden")


def connect_exports_and_uploads(ui):
    ui.export_btn.click(ui.wrap(ui.on_export_edl, {"edl_out": ui.edl_out, "file_notice": ui.file_notice}),
                     [ui.tl_state], [ui.edl_out, ui.file_notice])
    ui.track_request.change(ui.download_track, [ui.track_request, ui.tl_state], [ui.track_out, ui.file_notice, ui.agent_prog],
                         show_progress="hidden", concurrency_limit=1).then(
        fn=None, inputs=[ui.track_out, ui.track_request], queue=False,
        js="(file, request) => window.NLE.receiveVideo(file, request)")
    ui.add_track_btn.click(ui.wrap(ui.on_add_track), [ui.tl_state, ui.task_idx],
                        [ui.tl_state, ui.tl_html, ui.track_sel, ui.monitor, ui.clip_info,
                         ui.render_btn, ui.export_btn, ui.undo_push], js=ui.scope_track, **ui.timeline_queue)
    ui.tl_tracks_sync.change(_timeline_write(ui, ui.on_tl_tracks_sync),
                          [ui.tl_tracks_sync, ui.tl_state, ui.assess_cursor],
                          [ui.tl_state, ui.tl_html, ui.track_sel, ui.monitor,
                           ui.render_btn, ui.export_btn, ui.clip_info, ui.frame_reply],
                          show_progress="hidden", **ui.timeline_queue)
    ui.task_idx.change(ui.wrap(ui.on_task_switch), [ui.task_idx, ui.tl_state], ui.tab_outputs,
                       show_progress="hidden", **ui.timeline_queue)
    # File.change 也会收到服务端回填；只有用户的上传、清除可以替换项目媒体。
    def clear_source(task_id, state, request: gr.Request = None):
        return ui.source_actions.clear_source(ui, task_id, state, request)

    ui.video.clear(clear_source, [ui.task_idx, ui.tl_state], ui.tab_outputs,
                   js="() => [window.NLE?.clearTarget?.() || '', null]",
                   show_progress="hidden", api_visibility="private", **ui.timeline_queue)
    # Only a one-use receipt crosses the queue. EditorBlocks validates the File
    # slot before Gradio's usual preprocessing can interpret it as a path.
    ui.upload = ui.upload_ticket.change(ui.on_video_change,
                      [ui.video, ui.prep_state, ui.tl_state, *([ui.route, ui.local_model] if ui.SCENE_LAB else [])],
                      ui.tab_outputs, trigger_mode="multiple", show_progress="hidden",
                      api_visibility="private",
                      js="(...args) => { args[0] = window.NLE?.acceptUpload?.() || ''; return args; }",
                      **ui.timeline_queue)
    ui.upload.then(ui._upload_thumbnails, [ui.tl_state], [ui.tl_html],
                   trigger_mode="multiple", concurrency_limit=1, show_progress="hidden")