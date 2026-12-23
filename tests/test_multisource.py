"""多源项目真实 Gradio 绑定、工程落盘和 CPU 视频回读。不启服务，不调用模型。"""
import asyncio
import copy
from importlib import util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from highlight_agent.agent import project_state, project_store


@unittest.skipUnless(shutil.which('node') and util.find_spec('gradio'), 'requires node and gradio for event order')
class LeaveEditor(unittest.TestCase):
    def test_cancel_leave_keeps_gradio_streams_open_for_tasks_and_uploads(self):
        from highlight_agent.frontend.project_ui import PROJECT_JS
        from highlight_agent.workspace_sessions import EARLY_LEAVE
        early = EARLY_LEAVE.decode().removeprefix('<script>').removesuffix('</script>')
        listeners = PROJECT_JS.split('function noteFile', 1)[0]
        script = r"""
const assert = require('node:assert/strict');
let task = '', pendingUploads = [], closed = 0;
const currentTaskId = () => task, q = () => null;
const phases = [];
const window = {NLE: {}, addEventListener(name, fn, capture) {
  if (name === 'beforeunload') phases.push(fn);
}};
""" + early + r"""
window.addEventListener('beforeunload', () => closed++);
""" + listeners + r"""
function attempt() {
  const ev = {preventDefault(){this.prompt = true}, stopImmediatePropagation(){this.stop = true}};
  for (const fn of phases) { fn(ev); if (ev.stop) break; }
  return !!ev.prompt;
}
task = '1'; assert(attempt()); assert(attempt());
task = ''; pendingUploads.push({}); assert(attempt()); pendingUploads.pop();
window.NLE.busy = true; assert(attempt()); assert.equal(closed, 0);
window.NLE.busy = false; assert(!attempt()); assert.equal(closed, 1);
"""
        subprocess.run(['node', '-'], input=script, text=True, check=True, timeout=12)


def view_for(state, *, mem=None):
    page = next(task for task in state['tasks'] if task['id'] == state['active_task'])
    track = next(row for row in page['tracks'] if row['id'] == page['active_track'])
    return dict(task_id=page['id'], track_id=track['id'], sel=track['sel'], selSet=track.get('selSet', []),
                kfSel=-1, t=0, zoom=1, scroll=0, rate=1, loop=False, mem=mem or {})


def synthetic_video(root, color):
    path = root / color / '同名.mp4'
    path.parent.mkdir()
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
                    f'color=c={color}:s=160x96:r=12:d=2', '-an', '-c:v', 'libx264',
                    '-threads', '1', '-pix_fmt', 'yuv420p', str(path)], check=True, timeout=30)
    return str(path)


def video_color(path):
    import av
    with av.open(path, options={'protocol_whitelist': 'file'}) as movie:
        rgb = next(movie.decode(video=0)).to_ndarray(format='rgb24')
        return ('red', 'green', 'blue')[rgb[0, 0].argmax()]


@unittest.skipUnless(util.find_spec('gradio') and util.find_spec('av')
                     and shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires editor and FFmpeg')
class MultiSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enter = cls.enterClassContext
        root = Path(enter(tempfile.TemporaryDirectory()))
        enter(patch.dict(os.environ, HIGHLIGHT_HOME=str(root), HIGHLIGHT_RUNTIME_ROOT=str(root),
                         GRADIO_TEMP_DIR=str(root / 'gradio'), HIGHLIGHT_SCENE_LAB='1', HIGHLIGHT_WIN_WARM='0',
                         HIGHLIGHT_OFFLINE='1', GRADIO_ANALYTICS_ENABLED='False', HF_HUB_OFFLINE='1'))
        from highlight_agent.agent import config, acceleration
        enter(patch.object(config, 'RUNS_DIR', str(root)))
        enter(patch.object(config, 'get_api_key', side_effect=AssertionError('禁止查密钥')))
        enter(patch.object(acceleration, 'inventory', side_effect=AssertionError('禁止探测设备')))
        enter(patch('gradio.mount_gradio_app'))
        enter(patch('gradio.queueing.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_lock', asyncio.Lock))
        enter(patch('gradio.utils.safe_get_stop_event', asyncio.Event))
        enter(patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3))
        enter(patch('highlight_agent.frontend.weight_ui.panel'))
        spec = util.spec_from_file_location('highlight_agent._multi_test', util.find_spec('highlight_agent.app').origin)
        cls.ui = util.module_from_spec(spec)
        sys.modules[spec.name] = cls.ui
        cls.addClassCleanup(sys.modules.pop, spec.name)
        spec.loader.exec_module(cls.ui)
        cls.events = {fn.name: fn for fn in cls.ui.app.fns.values()}
        cls.red, cls.blue = synthetic_video(root, 'red'), synthetic_video(root, 'blue')

    def setUp(self):
        enter, ui = self.enterContext, self.ui
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        self.cache = self.root / 'gradio'
        self.cache.mkdir()
        for component in (ui.video, ui.monitor):
            enter(patch.object(component, 'GRADIO_CACHE', ui.upload_cache.PageCache(str(self.cache))))
        enter(patch.object(ui, 'RUNS_DIR', str(self.root)))
        enter(patch.object(ui.config, 'ROOT_DIR', str(self.root)))
        enter(patch.object(ui.accel, '_default', 'cpu'))
        self.prefetch = enter(patch.object(ui, '_prefetch_wemm'))
        self.discard = enter(patch.object(ui, '_discard_wemm'))
        self.request = ui.gr.Request(client={'host': '127.0.0.1'}, headers={'host': 'localhost', 'origin': 'http://localhost'})

    def event(self, name, *args):
        fn = self.events[name]
        result = fn.fn(*args)
        if not isinstance(result, dict):
            result, = result
        self.assertLessEqual(result.keys(), set(fn.outputs), name)
        return result

    def upload(self, path, state=None, *, thumbs=False):
        ui = self.ui
        change = self.event('on_video_change', path, None, state, '本地小模型', ui.WEMM)
        state = change[ui.tl_state]
        if thumbs:
            ui._upload_thumbnails(state)
        return state

    def cut(self, state, start=0, end=1):
        ui = self.ui
        page = ui._cur_task(state)
        payload = dict(task_id=page['id'], track_id=page['active_track'],
                       edl=[dict(start=start, end=end)], sel=0, selSet=[0], n=1)
        result = self.event('on_tl_edit', json.dumps(payload), state, {})
        self.assertEqual(ui._active(ui._cur_task(result[ui.tl_state]))['clips'][0]['start'], start)
        return result[ui.tl_state]

    def test_tab_identity_independent_edits_clear_replace_and_late_events(self):
        ui = self.ui
        self.assertIn('task-add', ui._task_tabs_html(None))
        self.assertNotIn(ui.video, self.events['add_project'].inputs)
        self.assertEqual(self.events['on_video_change'].targets, [(ui.upload_ticket._id, 'change')])
        self.assertEqual(self.events['clear_source'].targets, [(ui.video._id, 'clear')])
        first = self.event('add_project', '1', None)
        self.assertIsNone(first[ui.video])
        self.assertIsNone(first[ui.monitor])
        self.prefetch.assert_not_called()
        state = self.cut(self.upload(self.red, first[ui.tl_state]))
        owner = state['_source']
        a = ui._cur_task(state)
        a.update(kept_pts=[0, .5], frame_pins=[.5])
        old = copy.deepcopy(a)
        blank = self.event('add_project', '2', state)
        self.assertIs(blank[ui.tl_state]['_source'], owner)
        self.assertIsNone(blank[ui.video])
        self.assertIsNone(blank[ui.monitor])
        self.assertEqual(ui._cur_task(state)['duration'], 0)
        self.assertFalse(ui._cur_task(state)['kept_pts'])
        self.assertEqual(self.prefetch.call_count, 1)
        state = self.cut(self.upload(self.blue, state), 1, 2)
        b = ui._cur_task(state)
        self.assertNotEqual(a['id'], b['id'])
        self.assertEqual(state['tasks'][0], old)
        self.assertEqual(b['input_path'], self.blue)
        self.assertEqual(self.event('on_task_switch', a['id'], state)[ui.video], self.red)
        self.assertEqual(ui._cur_task(state), old)
        back = self.event('on_task_switch', b['id'], state)
        self.assertEqual(back[ui.monitor], self.blue)
        self.assertEqual(ui._active(ui._cur_task(state))['selSet'], [0])
        self.assertEqual(self.prefetch.call_count, 2)
        self.discard.assert_not_called()
        self.event('on_video_change', self.blue, None, state, '本地小模型', ui.WEMM)
        self.assertEqual(self.prefetch.call_count, 2)
        self.event('on_del_track', '剪辑1|3', state, a['id'])
        self.event('clear_source', a['id'], state)
        self.assertIs(ui._cur_task(state), b)
        self.assertEqual(self.event('on_video_change', None, None, state, 'f', ui.WEMM, self.request)[ui.video], self.blue)
        self.assertIs(ui._cur_task(state), b)
        invalid = self.event('on_video_change', str(self.root / 'missing.mp4'), None, state)
        self.assertEqual(invalid[ui.video], self.blue)
        self.assertEqual(self.event('clear_source', b['id'], state)[ui.monitor], None)
        self.assertIsNone(ui._cur_task(state)['video_path'])
        state = self.upload(self.red, state)
        self.assertNotEqual(ui._cur_task(state)['id'], b['id'])
        self.assertIs(state['_source'], owner)
        self.assertEqual(state['tasks'][0], old)
        self.assertEqual(len(state['tasks']), 2)
        self.assertEqual(len(ui._cur_task(state)['tracks']), 1)
        self.event('on_tl_edit', json.dumps(dict(task_id=b['id'], track_id='source', edl=[dict(start=0, end=1)])), state, {})
        self.assertEqual(len(ui._cur_task(state)['tracks']), 1)
        replaced = self.upload(self.blue, state)
        self.assertEqual([t['input_path'] for t in replaced['tasks']], [self.red, self.blue])
        closed = self.event('on_del_task', replaced['active_task'], replaced)
        self.assertEqual(closed[ui.video], self.red)
        self.assertEqual(ui._cur_task(closed[ui.tl_state]), old)

    def test_thumbnail_identity_and_delayed_commit(self):
        ui = self.ui
        red, blue = Path(self.red), Path(self.blue)
        equal_size = max(red.stat().st_size, blue.stat().st_size)
        values = []
        for src in (red, blue):
            path = self.root / src.parent.name / src.name
            path.parent.mkdir()
            path.write_bytes(src.read_bytes().ljust(equal_size, b'\0'))
            values.append(str(path))
        self.assertNotEqual(ui._thumb_cache_dir(values[0]), ui._thumb_cache_dir(values[1]))
        state = self.upload(values[0])
        a = ui._cur_task(state)
        self.event('add_project', 'new', state)
        self.assertEqual(ui._upload_thumbnails(state), ui.gr.skip())
        self.assertTrue(a['thumbs'])
        self.assertFalse(ui._cur_task(state)['thumbs'])
        state = self.upload(values[1], state, thumbs=True)
        b = ui._cur_task(state)
        self.assertTrue(b['thumbs'])
        self.assertNotEqual(b['thumbs'], a['thumbs'])
        Path(values[0]).unlink()
        missing = self.event('on_task_switch', a['id'], state)
        self.assertIsNone(missing[ui.video])
        self.assertIsNone(missing[ui.monitor])
        self.assertIn('缺失', missing[ui.log_all])
        self.assertIs(ui._cur_task(state), a)

    def test_resource_held_until_render_drains_and_never_released_by_another_page(self):
        ui = self.ui
        state = self.cut(self.upload(self.red))
        a = state['active_task']
        stream = self.events['render_edited'].fn(state)
        self.addCleanup(stream.close)
        next(stream)
        ev = ui._TASK_JOBS[a]
        self.assertIs(ev.source, state['_source'])
        self.assertEqual(self.event('on_video_change', self.blue, None, state)[ui.video], self.red)
        self.event('add_project', 'new', state)
        state = self.cut(self.upload(self.blue, state))
        b = state['active_task']
        self.assertIsNone(ui._job_register(b, state['_source']))
        self.assertTrue(any('正在处理' in str(item) for item in ui.render_edited(state)))
        self.event('on_del_task', a, state)
        self.assertTrue(ev.is_set())
        self.assertIs(ui._TASK_JOBS[a], ev)
        self.assertIsNone(ui._job_register(b, state['_source']))
        list(stream)
        self.assertFalse(ui._TASK_JOBS)
        self.assertEqual([t['id'] for t in state['tasks']], [b])
        stream = self.events['render_edited'].fn(state)
        next(stream)
        stream.close()
        self.assertFalse(ui._TASK_JOBS)
        with patch.object(ui, '_render_track', side_effect=ValueError('encode failed')):
            self.assertIn('失败', str(list(ui.render_edited(state))))
        self.assertFalse(ui._TASK_JOBS)

    def test_background_render_uses_frozen_source_without_stealing_other_page(self):
        ui = self.ui
        state = self.cut(self.upload(self.red))
        stream = self.events['render_edited'].fn(state)
        self.addCleanup(stream.close)
        next(stream)
        self.event('add_project', 'new', state)
        state = self.cut(self.upload(self.blue, state), 1, 2)
        b = copy.deepcopy(ui._cur_task(state))
        results = list(stream)
        self.assertFalse(ui._TASK_JOBS)
        self.assertTrue(all(ui.monitor not in item and ui.tl_html not in item for item in results))
        latest = results[-2][ui.tl_state]
        self.assertEqual(ui._cur_task(latest), b)
        self.assertEqual(len(latest['tasks']), 3)
        rendered = latest['tasks'][-1]
        self.assertEqual(video_color(rendered['input_path']), 'red')
        self.assertEqual(rendered['input_path'], rendered['video_path'])
        self.assertEqual(rendered['duration'], 1)
        self.assertEqual(len(rendered['tracks']), 1)
        self.assertNotIn(ui.video, self.event('on_task_switch', 'sync|' + rendered['id'], latest))

    def test_real_render_and_mixed_workspace_save_open(self):
        ui = self.ui
        state = self.cut(self.upload(self.red, thumbs=True))
        old_a = state['active_task']
        render = self.events['render_edited']
        frames = list(render.fn(state))
        self.assertTrue(all(set(item) <= set(render.outputs) for item in frames))
        self.assertFalse(ui._TASK_JOBS)
        page = frames[-2]
        self.assertIn("data-sync-input='1'", page[ui.tl_html])
        state = page[ui.tl_state]
        rendered = ui._cur_task(state)
        self.assertEqual(video_color(rendered['video_path']), 'red')
        self.assertEqual(self.event('on_task_switch', 'sync|' + rendered['id'], state)[ui.video], rendered['input_path'])
        self.event('add_project', 'new', state)
        state = self.cut(self.upload(self.blue, state, thumbs=True), 1, 2)
        old_b = state['active_task']
        self.event('add_project', 'empty', state)
        memory = {}
        for tid in (old_a, old_b):
            snap = dict(task_id=tid, track_id='t1', edl=[], kf=[], sel=-1, selSet=[])
            memory[tid + '|t1'] = dict(undo=[json.dumps(snap)], redo=[], t=.5)
        view = view_for(state, mem=memory)
        cmd = dict(task_id=view['task_id'], track_id=view['track_id'], name='多源', edl=[])
        save = dict(cmd, action='save', n=1, view=view)
        reply = self.event('project_action', json.dumps(save), state, {}, self.request)
        saved = json.loads(reply[ui.project_reply])['saved']
        doc, media = project_store.load_project(str(self.root), saved)
        self.assertEqual(set(media), {old_a, old_b, rendered['id']})
        self.assertNotIn(self.red, json.dumps(doc, ensure_ascii=False))
        self.assertEqual(video_color(media[old_a]), 'red')
        self.assertEqual(video_color(media[old_b]), 'blue')
        stage = {}
        command = dict(cmd, action='open', n=2, name=saved, kf=[])
        pre = self.event('project_action', json.dumps(command), state, stage, self.request)
        result = json.loads(pre[ui.project_reply])
        self.assertEqual(result['url'], '')
        self.assertEqual(result['duration'], 0)
        commit = dict(n=3, open_n=2, ticket=result['ticket'], task_id=cmd['task_id'], track_id='source')
        opened = self.event('commit_project', json.dumps(commit), state, stage, self.request)
        self.assertTrue(state['_source']['expired'])
        self.assertIsNone(opened[ui.video])
        self.assertIsNone(opened[ui.monitor])
        restored = opened[ui.tl_state]
        a, movie, b, empty = restored['tasks']
        self.assertEqual(restored['active_task'], empty['id'])
        self.assertEqual(video_color(movie['input_path']), 'red')
        for page, color, start in ((a, 'red', 0), (b, 'blue', 1)):
            item = self.event('on_task_switch', page['id'], restored)
            self.assertEqual(video_color(item[ui.video]), color)
            self.assertEqual(video_color(item[ui.monitor]), color)
            self.assertEqual(ui._active(page)['clips'][0]['start'], start)
            self.assertEqual(ui._active(page)['selSet'], [0])
            history = result['view']['mem'][page['id'] + '|t1']
            self.assertEqual(json.loads(history['undo'][0])['task_id'], page['id'])
        Path(media[old_a]).unlink()
        with self.assertRaises(ValueError):
            project_store.load_project(str(self.root), saved)

    def test_clean_original_binding_and_legacy_version_validation(self):
        ui = self.ui
        state = self.upload(self.red)
        a = ui._cur_task(state)
        a.update(video_path=self.blue, _scene_input=self.red,
                 _scene_timing=dict(orig_duration=2, clean_duration=2, end=2, seams=[], good_intervals=[[0, 2]]))
        self.event('add_project', 'new', state)
        state = self.upload(self.blue, state)
        doc, media = project_state.pack(state, view_for(state))
        with self.assertRaises(ValueError):
            project_state.unpack(doc, dict(media, source=self.red), ui._new_task_id)
        missing = dict(media)
        del missing['original_' + a['id']]
        with self.assertRaises(ValueError):
            project_state.unpack(doc, missing, ui._new_task_id)
        for version in (2, 1):
            if version == 1:
                for row in doc['tasks']:
                    row.pop('media_kind')
                media['source'] = self.red
                doc['version'] = 1
            restored, view = project_state.unpack(doc, media, ui._new_task_id)
            cleaned, independent = restored['tasks']
            self.assertEqual(cleaned['input_path'], self.red)
            self.assertEqual(cleaned['video_path'], self.blue)
            self.assertEqual(cleaned['_scene_input'], self.red)
            self.assertNotIn('_scene_prep', cleaned)
            self.assertEqual(independent['input_path'], self.blue)
            if version == 1:
                self.assertIsNone(ui._scene_basis(independent))
                upgraded, files = project_state.pack(restored, view)
                again, _ = project_state.unpack(upgraded, files, ui._new_task_id)
                self.assertIsNone(ui._scene_basis(again['tasks'][1]))
        a['input_path'] = self.blue
        with self.assertRaises(ValueError):
            project_state.pack(state, view_for(state))

    @unittest.skipUnless(shutil.which('node'), 'requires node for browser callbacks')
    def test_browser_rejects_stale_upload_and_same_name_wrong_preview(self):
        from highlight_agent.frontend.nle_files import FILES_JS
        from highlight_agent.frontend.clip_gallery import GALLERY_JS
        from highlight_agent.frontend.nle_assets import NLE_JS
        handlers = """
        const assert = require('node:assert/strict'), window = {NLE:{}};
        let current = '', choose;
        const currentTaskId = () => current;
        const document = {addEventListener:(event, cb)=>{ if (event === 'change') choose = cb; }};
        """
        checks = r"""
        const q = () => ({value:'1'.repeat(64)});
        const select = () => {
          readyUpload = {task:current, page:uploadPage(), serial:++uploadSerial, receipt:'a'.repeat(64)};
        };
        const accept = window.NLE.acceptUpload;
        select(); assert(accept()); assert(!accept());
        current='task1'; select(); current='task2'; assert(!accept());
        select(); uploadSerial++; assert(!accept());
        select(); assert.deepEqual(JSON.parse(window.NLE.clearTarget()),['task2',uploadSerial]);
        assert(!accept());
        const page = {dataset:{mediaKey:'a'.repeat(64)}};
        const url = key => 'http://localhost/gradio_api/file=E%3A%5Ccache%5C'+key.repeat(64)+'%5Csame.mp4';
        assert(window.NLE.matchesMedia(page,url('a')));
        assert(!window.NLE.matchesMedia(page,url('b')));
        """
        for args, script in ((['--check'], NLE_JS), ([], handlers + FILES_JS + GALLERY_JS + checks)):
            result = subprocess.run(['node', *args, '-'], input=script, text=True, encoding='utf-8',
                                    capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_delayed_thumbnails_and_invalid_source_are_page_scoped(self):
        ui = self.ui
        state = self.upload(self.red)
        a = ui._cur_task(state)
        self.event('add_project', 'new', state)
        state = self.upload(self.blue, state)
        b = ui._cur_task(state)
        self.assertEqual(ui._upload_thumbnails(state), ui.gr.skip())
        self.assertTrue(a['thumbs'])
        self.assertFalse(b['thumbs'])
        self.assertIn(b['id'], ui._upload_thumbnails(state))
        self.assertTrue(b['thumbs'])
        before = copy.deepcopy(state)
        with self.assertRaises(RuntimeError):
            ui._tl_update([dict(start=0, end=1)], [], self.blue, state=state, target_task_id=a['id'],
                          target_track_id='source', strict_target=True)
        self.assertEqual(state, before)
        invalid = self.root / 'bad.mp4'
        invalid.write_bytes(b'not a playable movie')
        failed = self.event('on_video_change', str(invalid), None, state)
        self.assertEqual(failed[ui.video], self.blue)
        self.assertEqual(state, before)

    def test_gradio_session_upload_switch_and_clear(self):
        from gradio.state_holder import SessionState
        ui = self.ui
        session = SessionState(ui.app)
        self.enterContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.cache)))

        async def invoke(name, values):
            event = self.events[name]
            args = [None if c.stateful else values.get(c, c.value) for c in event.inputs]
            opts = dict(state=session, request=self.request, session_hash='multi-page')
            first = frame = await ui.app.process_api(event, args, **opts)
            while frame['is_generating']:
                frame = await ui.app.process_api(event, args, iterator=frame['iterator'], **opts)
            return dict(zip(event.outputs, first['data'], strict=True))

        import httpx
        from fastapi import FastAPI
        pages = ui.workspace_sessions.Pages(ui)
        self.enterContext(patch.object(ui.app, 'workspace_pages', pages))
        self.request.session_hash = 'multi-page'
        api = FastAPI()
        api.add_api_route('/editor/upload', pages.upload, methods=['POST'])
        with pages.using(self.request.session_hash, session) as page:
            token = pages.register(self.request)
        self.addCleanup(pages.collect)
        self.addCleanup(pages.action, dict(action='close', page=token))

        async def send(path, n):
            state = session[ui.tl_state._id]
            transport = httpx.ASGITransport(app=api)
            async with httpx.AsyncClient(transport=transport, base_url='http://localhost') as client:
                headers = {'origin':'http://localhost', 'content-type':'application/octet-stream',
                           'x-editor-task':(state or {}).get('active_task', ''), 'x-editor-page':token,
                           'x-editor-name':'same.mp4', 'x-editor-serial':str(n)}
                response = await client.post('/editor/upload', headers=headers, content=Path(path).read_bytes())
                response.raise_for_status()
                return response.json()['receipt']

        async def upload(path, n):
            receipt = await send(path, n)
            cached = page.transfer.path
            result = await invoke('on_video_change', {ui.video: receipt})
            self.assertEqual(result[ui.monitor]['path'], cached)
            self.assertEqual(result[ui.video]['path'], cached)
            self.assertIn(Path(cached).parent.name, result[ui.tl_html])
            self.assertTrue(Path(cached).is_relative_to(page.runs.path))
            return cached

        async def submit():
            red = await upload(self.red, 1)
            state = session[ui.tl_state._id]
            owner, a = state['_source'], state['active_task']
            empty = await invoke('add_project', {ui.task_add: '1'})
            self.assertIsNone(empty[ui.video])
            self.assertIsNone(empty[ui.monitor])
            b = session[ui.tl_state._id]['active_task']
            blue = await upload(self.blue, 2)
            self.assertNotEqual(blue, red)
            for tid, path in ((a, red), (b, blue)):
                shown = await invoke('on_task_switch', {ui.task_idx: tid})
                self.assertEqual(shown[ui.video]['path'], path)
                self.assertEqual(shown[ui.monitor]['path'], path)
                self.assertIs(session[ui.tl_state._id]['_source'], owner)
            # Hold after client acceptance and switch before the Python callback.
            receipt = await send(self.red, 3)
            await invoke('on_task_switch', {ui.task_idx: a})
            before = copy.deepcopy(state)
            await invoke('on_video_change', {ui.video: receipt})
            self.assertEqual(session[ui.tl_state._id], before)
            await invoke('on_task_switch', {ui.task_idx: b})
            await invoke('on_video_change', {ui.video: receipt})
            await invoke('clear_source', {ui.task_idx: json.dumps([a, 4])})
            self.assertEqual(ui._cur_task(session[ui.tl_state._id])['input_path'], blue)
            cleared = await invoke('clear_source', {ui.task_idx: json.dumps([b, 5])})
            self.assertIsNone(cleared[ui.monitor])
            self.assertIsNone(ui._cur_task(session[ui.tl_state._id])['input_path'])
            self.assertEqual(session[ui.tl_state._id]['tasks'][0]['input_path'], red)

            self.assertFalse(list(self.cache.rglob('*.mp4')))

        asyncio.run(submit())

    def test_active_original_and_proxy_reopen_and_late_replacement_rejected(self):
        ui = self.ui
        state = self.upload(self.red, thumbs=True)
        task = ui._cur_task(state)
        task.update(video_path=self.blue, _scene_input=self.red,
                    _scene_timing=dict(orig_duration=2, clean_duration=2, end=2, seams=[], good_intervals=[[0, 2]]))
        state = self.cut(state)
        doc, media = project_state.pack(state, view_for(state))
        saved = project_store.save_project(str(self.root), '独立原片', doc, media)
        stage = {}
        command = dict(n=1, action='open', name=saved, task_id='', track_id='', edl=[], kf=[])
        response = self.event('project_action', json.dumps(command), None, stage, self.request)
        pre = json.loads(response[ui.project_reply])
        self.assertTrue(pre['url'].startswith('/gradio_api/file='))
        commit = dict(n=2, open_n=1, ticket=pre['ticket'], task_id='', track_id='')
        result = self.event('commit_project', json.dumps(commit), None, stage, self.request)
        self.assertEqual(video_color(result[ui.video]), 'red')
        self.assertEqual(video_color(result[ui.monitor]), 'blue')
        restored = ui._cur_task(result[ui.tl_state])
        self.assertEqual(ui._scene_basis(restored)[0], result[ui.video])
        self.assertNotIn('_scene_prep', restored)
        command.update(n=3)
        response = self.event('project_action', json.dumps(command), None, stage, self.request)
        pre = json.loads(response[ui.project_reply])
        commit.update(n=4, open_n=3, ticket=pre['ticket'])
        Path(stage['pending']['ready']['movie']).unlink()
        failure = self.event('commit_project', json.dumps(commit), None, stage, self.request)
        self.assertIn('error', json.loads(failure[ui.project_committed]))
        self.assertNotIn(ui.tl_state, failure)

    def test_empty_projects_require_no_media_and_cannot_smuggle_edits(self):
        ui = self.ui
        state = self.event('add_project', '1', None)[ui.tl_state]
        doc, media = project_state.pack(state, view_for(state))
        self.assertFalse(media)
        saved = project_store.save_project(str(self.root), '空白', doc, media)
        loaded = project_store.load_project(str(self.root), saved)
        restored, _ = project_state.unpack(*loaded, ui._new_task_id)
        self.assertIsNone(ui._cur_task(restored)['video_path'])
        with self.assertRaises(ValueError):
            project_state.unpack(doc, {state['active_task']: self.red}, ui._new_task_id)
        doc['tasks'][0]['kept_pts'] = [0]
        with self.assertRaises(ValueError):
            project_state.unpack(doc, {}, ui._new_task_id)