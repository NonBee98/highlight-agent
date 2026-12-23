import copy
import json
import os
import re
import tempfile
import uuid
from urllib.parse import quote
import gradio as gr
from ..workspace_sessions import current_page, runs_dir
from ..workspace_store import check_user_folder
from ..workspace_drafts import content_stamp, save_with_baseline
from ..agent import config, device_ui
from .editor_sessions import _local_editor
from .export_actions import _download_snapshot
from .timeline_state import _active, _cur_task, _local_stamp, _scene_basis
from .timeline_view import _tracksel_upd


def _editor_root():
    from ..project_folder import display
    return display(os.path.abspath(config.ROOT_DIR))


def _workspace_media(task):
    from ..agent.project_state import _revisions
    yield task
    yield from task.get('_track_media', {}).values()
    for _, revision in _revisions(task):
        yield revision['media']


def _restored_workspace(ui, document, media):
    from ..agent.project_state import unpack
    st, view = unpack(document, media, ui._new_task_id)
    task = _cur_task(st)
    st["_source"]["restored"] = True
    thumbnails, cache = {}, {}
    for tab in (entry for task_row in st['tasks'] for entry in _workspace_media(task_row)):
        path = tab["video_path"]
        if not path:
            continue
        if path not in thumbnails:
            # 素材父目录是校验过的内容摘要。同名但不同内容不能复用缩略图。
            folder = os.path.join(runs_dir(ui), 'thumb_cache', 'saved-' + os.path.basename(os.path.dirname(path)))
            thumbnails[path] = ui._ensure_thumb_strip(path, folder, n=30)
        tab["thumbs"] = thumbnails[path]
        for key in ("input_path", "video_path", "_scene_input"):
            original = tab.get(key)
            if not original:
                continue
            if original not in cache:
                cache[original] = ui.video.move_resource_to_block_cache(original)
                if not _local_stamp(cache[original]):
                    raise ValueError("项目素材缺失")
            tab[key] = cache[original]
        if "input_path" in tab:
            tab["_input_stamp"] = _local_stamp(tab["input_path"])
    from ..agent.project_state import _revisions
    for row in st['tasks']:
        for _, revision in _revisions(row):
            revision['basis'] = _scene_basis(dict(revision['media'], input_path=row['input_path']))
            if not revision['basis']:
                raise ValueError('项目重切素材无效')
    movie = task["video_path"]
    if movie:
        movie = ui.monitor.move_resource_to_block_cache(ui.monitor.postprocess(movie).path)
        task['_preview_cache'] = (task['video_path'], movie)
    timeline, _ = ui._render_task(task, st)
    return view, dict(state=st, timeline=timeline, movie=movie, tabs=ui._task_tabs_html(st),
                      selection=_tracksel_upd(task), info=ui._selected_info(task))


def _open_target(ui, state, cmd):
    source = (state or {}).get('_source', {})
    if (source.get('expired') or source.get('uploading') or source.get('thumb_target')
            or any(ui._busy(t) for t in (state or {}).get('tasks', []))):
        return False
    task = _cur_task(state)
    if not task:
        return not (state or {}).get('active_task') and cmd['task_id'] == cmd['track_id'] == ''
    return (state['active_task'] == cmd['task_id'] == task['id']
            and task['active_track'] == cmd['track_id'] == _active(task)['id'])


def commit_project(ui, text, state, stage, request: gr.Request):
    """唯一能替换工作区的短事件；与时间轴写入串行，不接收文件或视图。"""
    seq = None

    def reply(**data):
        return {ui.project_committed: json.dumps(dict(n=seq, **data), ensure_ascii=False)}

    try:
        cmd = json.loads(text) if text and len(text) <= 1024 else None
        if not isinstance(cmd, dict) or type(cmd.get('n')) is not int:
            return reply(error='无效的提交请求。')
        seq = cmd['n']
        if (not _local_editor(request) or set(cmd) != {'n', 'open_n', 'ticket', 'task_id', 'track_id'}
                or type(cmd['open_n']) is not int or not 0 < cmd['open_n'] < seq < 2**53):
            return reply(error='无效的提交请求。')
        with ui._job_lock:
            pending = stage.get('pending')
            if seq <= stage.get('n', 0):
                return {ui.project_committed: gr.skip()}
            if not pending or cmd['open_n'] != stage['n'] or cmd['ticket'] != pending['ticket']:
                return reply(error='打开请求已失效，请重新打开。')
            # 同一票据只尝试一次，即使校验失败也必须重新准备。
            stage.pop('pending')
            stage['n'] = seq
            if (ui.time.monotonic() > pending['expires'] or not ui._open_target(state, cmd)
                    or state is not pending['origin'] or (state or {}).get('_source') is not pending['source']
                    or state != pending['snapshot']):
                return reply(error='工作区已变化或打开请求已过期，请重新打开。')
            ready = pending['ready']
            st = ready['state']
            if not all(stamp and _local_stamp(path) == stamp for path, stamp in pending['files'].items()):
                return reply(error='项目素材已失效，请重新打开。')
            result = {**reply(ticket=pending['ticket']), ui.video: _cur_task(st)['input_path'],
                      ui.monitor: ready['movie'], ui.tl_state: st, ui.tl_html: ready['timeline'],
                      ui.track_sel: ready['selection'], ui.task_tabs: ready['tabs'],
                      ui.render_btn: ui._render_btn_upd(st), ui.export_btn: ui._export_btn_upd(st),
                      ui.clip_info: ready['info'], ui.agent_state: None, ui.p_state: None,
                      ui.prep_state: None, ui.assess_cursor: {}, ui.undo_push: '', ui.agent_prog: ''}
            page = current_page()
            if page and page.closing:
                return reply(error='页面已关闭。')
            if pending.get('recovery'):
                if not page or not page.draft or not page.draft.valid(pending['recovery']):
                    return reply(error='临时项目已失效，请重新打开。')
                page.draft.commit(pending['recovery'], seq)
            ui._retire_source(state)
        if not pending.get('recovery'):
            _clear_snapshot(seq, pending.get('baseline'))
        return result
    except Exception:
        return reply(error='无法提交项目，请检查素材后重试。')


def project_action(ui, text, state, stage, request: gr.Request):
    """工程读写只经过服务端状态。桥只传名称、工作区标识和播放/撤销数据。"""
    seq = None

    def reply(**data):
        if seq is not None and seq < stage.get('n', 0):
            return {ui.project_reply: gr.skip()}  # 迟到的列表或错误也不能覆盖下一次请求的信箱
        return {ui.project_reply: json.dumps(dict(n=seq, **data), ensure_ascii=False, allow_nan=False)}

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
        with ui._job_lock:
            if seq <= stage.get('n', 0):
                return {ui.project_reply: gr.skip()}
            chosen = stage.get('folder') if action != 'list' else None
            stage.clear()
            stage['n'] = seq
            if chosen:
                stage['folder'] = chosen
        if action == 'discard':
            return {ui.project_stage: stage}
        from ..agent import project_store as store
        from .. import project_folder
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
            check_user_folder(root, selected)
            names = store.list_projects(selected)
            with ui._job_lock:
                if stage.get('n') != seq:
                    return {ui.project_reply: gr.skip()}
                stage['folder'] = location
                return {**reply(names=names, root=project_folder.display(location['root']),
                                folder=location['token']), ui.project_stage: stage}
        if any(key in cmd for key in ('root', 'path', 'directory')):
            return reply(error='请从系统窗口选择文件夹。')
        token = cmd.pop('folder', '')
        # Recovery uses only the page ticket. A preceding picker grant neither
        # authorizes it nor requires the picker directory to still exist.
        root = project_folder.resolve(None if action == 'recover' else chosen, token, root)
        check_user_folder(config.ROOT_DIR, root)
        name = cmd.get('name')
        if not isinstance(name, str) or not name.strip() or len(name) > 180:
            return reply(error="请填写有效文件名。")
        if any(ui._busy(t) for t in (state or {}).get('tasks', [])):
            return reply(error="还有处理任务未结束，请稍后再试。")
        if action == 'recover':
            page = current_page()
            ticket = cmd.pop('recovery', None)
            if (token or name != '临时项目' or not page or not page.draft or not page.draft.valid(ticket)):
                return reply(error='临时项目已失效，请重新打开。')
            return _prepare_project_open(ui, cmd, state, stage, root, name, seq, reply, ticket)
        if action == 'open':
            return _prepare_project_open(ui, cmd, state, stage, root, name, seq, reply)
        return _save_project_or_export(ui, cmd, state, stage, root, name, chosen, token, reply)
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


def _prepare_project_open(ui, cmd, state, stage, root, name, seq, reply, recovery=None):
    from ..agent import project_store as store

    if (set(cmd) != {'n', 'action', 'name', 'task_id', 'track_id', 'edl', 'kf'}
            or not ui._open_target(state, cmd)):
        return reply(error='当前项目或轨道已变化，请重新打开。')
    task = _cur_task(state)
    if (cmd['edl'] != (_active(task)['clips'] if task else [])
            or cmd['kf'] != ((task.get('kept_pts') or []) if task else [])):
        return reply(error='最后一次剪辑仍在同步，请稍后重新打开。')
    source = (state or {}).get('_source')
    snapshot = copy.deepcopy(state)
    if recovery:
        document, media = current_page().draft.load(recovery)
    else:
        if name not in store.list_projects(root):
            return reply(error="未找到选中的项目。")
        document, media = store.load_project(root, name)
    if stage.get('n') != seq:
        return {ui.project_reply: gr.skip()}
    view, ready = ui._restored_workspace(document, media)
    baseline = None
    if current_page() and not recovery:
        from ..agent.project_state import pack
        baseline = content_stamp(*pack(ready['state'], view))
    ticket = uuid.uuid4().hex
    result = reply(view=view, saved=name, ticket=ticket,
                   duration=_cur_task(ready['state'])['duration'],
                   url='/gradio_api/file=' + quote(ready['movie']) if ready['movie'] else '')
    files = set(media.values())
    for tab in ready['state']['tasks']:
        if tab['video_path']:
            files.update((tab['input_path'], tab['video_path']))
            files.update(entry['video_path'] for entry in _workspace_media(tab))
    if ready['movie']:
        files.add(ready['movie'])
    with ui._job_lock:
        if stage['n'] != seq:
            return {ui.project_reply: gr.skip()}
        if recovery:
            stage.pop('folder', None)
        stage['pending'] = dict(ticket=ticket, recovery=recovery, baseline=baseline, origin=state, source=source,
                                snapshot=snapshot, ready=ready,
                                files={path: _local_stamp(path) for path in files},
                                expires=ui.time.monotonic() + 120)
    return {**result, ui.project_stage: stage}


def _clear_snapshot(seq, baseline):
    page = current_page()
    if page and page.draft:
        try:
            page.draft.clear(seq, baseline=baseline)
        except (OSError, ValueError):
            # Publishing succeeded. Do not report a failed save or retry the export.
            gr.Warning('项目已保存或打开，但临时副本清理失败。')


def _save_project_or_export(ui, cmd, state, stage, root, name, chosen, token, reply):
    from ..agent import project_store as store
    from .. import project_folder

    seq, action = cmd['n'], cmd['action']
    task = _cur_task(state)
    if (not task or task['id'] != state.get('active_task') or state.get('_source', {}).get('expired')
            or task['id'] != cmd.get('task_id') or task['active_track'] != cmd.get('track_id')):
        return reply(error="当前项目或轨道已变化，请重新操作。")
    if action == 'save':
        from ..agent.project_state import pack
        if _active(task)['clips'] != cmd.get('edl'):
            return reply(error="最后一次剪辑仍在同步，请稍后重新保存。")
        document, sources = pack(state, cmd['view'])
        saved, baseline = save_with_baseline(root, name, document, sources)
        if baseline is not None:
            _clear_snapshot(seq, baseline)
        else:
            gr.Warning('项目已保存，但素材发生变化，已保留临时副本。')
    elif action in ('edl', 'video'):
        data = {k: cmd[k] for k in ('task_id', 'track_id', 'bounds', 'n')}
        tid, path, clips, _ = _download_snapshot(json.dumps(data), state)
        if action == 'edl':
            edl = json.loads(ui.on_export_edl(state)['edl_out'])
            edl.pop('_nonce', None)
            saved = store.write_export(root, name, '.json', json.dumps(edl, ensure_ascii=False, indent=2).encode())
        else:
            cancel = ui._job_register(tid, state.setdefault('_source', {}))
            if cancel is None:
                return reply(error="当前项目正在处理，请稍后重试。")
            try:
                with tempfile.TemporaryDirectory(prefix='track-export-', dir=runs_dir(ui)) as folder:
                    output = os.path.join(folder, 'track.mp4')
                    ui._render_track(path, clips, output, cancel)
                    if cancel.is_set():
                        return reply(error="已取消视频导出。")
                    project_folder.resolve(chosen, token, root)
                    saved = store.write_export(root, name, '.mp4', output)
                    usage = device_ui.usage(cancel)
                    if usage and seq == stage.get('n'):
                        gr.Info(usage.strip())
            finally:
                with ui._job_lock:
                    if ui._TASK_JOBS.get(tid) is cancel:
                        ui._job_finish(tid)
    elif action == 'monitor':
        path = task['video_path']
        if not path or not path.lower().endswith('.mp4'):
            return reply(error="原视频不是 MP4，请使用「另存到其他位置」。")
        saved = store.write_export(root, name, '.mp4', path)
    else:
        return reply(error="未知操作。")
    return reply(saved=saved)