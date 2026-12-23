"""Background summary-only commits must wake autosave without touching the active tab."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from highlight_agent.frontend.workspace_ui import WORKSPACE_JS


DOM = r"""
const w = {dataset:{taskId:'task2',trackId:'t1',mediaKey:'B',summaryKey:'unchanged'}};
const tabs = ['task1','task2'].map(task=>({dataset:{task},textContent:task}));
const revisions = {value:''}, events = {}, sent = [];
let tick, projectOp, restorePending, editorDialog, drag, framePending, historyPending;
let bridgeSeq=0, recentEdit=0, now=5000;
Date.now = ()=>now;
const q = s => s.startsWith('#workspace_page') ? {value:'a'.repeat(64)} :
    s.startsWith('#workspace_revision') ? revisions : s==='.tl-wrap' ? w : null;
const qa = s => s==='.task-tab' ? tabs : [];
const currentTaskId=()=>w.dataset.taskId, edlOf=()=>input.edl, kfOf=()=>[], takeView=()=>input.view;
const document={addEventListener(){}}, setInterval=fn=>{tick=fn;}, noteFile=()=>{};
const sessionStorage={getItem:()=> 'b'.repeat(64),setItem(){}};
const navigator={locks:null,sendBeacon:(url,body)=>{sent.push(JSON.parse(body));return true;}};
const fetch=async(url,opts)=>{
  const cmd=JSON.parse(opts.body);
  if(cmd.action==='save') sent.push(cmd);
  return {ok:true,json:async()=>({offer:null,saved:true,expires:999999})};
};
const window={addEventListener:(k,f)=>{events[k]=f;},fetch,NLE:{mounted:w,mem:input.view.mem}};
"""
SCENARIO = r"""
(async()=>{
  async function step(){now+=1200;await tick();await new Promise(resolve=>setImmediate(resolve));}
  await step(); await step(); await step();
  const before=sent.length;
  if(input.revision) revisions.value=input.revision;
  if(!input.immediate) {await step();await step();await step();}
  events.pagehide();
  console.log(JSON.stringify({before,sent}));
})().catch(e=>{console.error(e);process.exitCode=1;});
"""


@unittest.skipUnless(shutil.which('node'), 'requires Node.js')
class BackgroundSummary(unittest.TestCase):
    def check_summary(self, *, changed=True, stale=False, immediate=False):
        from highlight_agent.frontend import editor_events
        from highlight_agent import processing_jobs, workspace_drafts
        from highlight_agent.advanced import scene_actions
        from highlight_agent.agent import project_state, project_store

        home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        tasks = []
        for i in (1, 2):
            movie = home / f'media{i}.mp4'
            movie.write_bytes(b'\x00\x00\x00\x18ftypisom' + bytes([i]) * 128)
            tasks.append(dict(id=f'task{i}', name=f'项目{i}', duration=5, fps=25, kept_pts=[],
                              video_path=str(movie), input_path=str(movie), active_track='t1', track_seq=1,
                              global_description=f'原概述{i}', tracks=[
                                  dict(id='source', kind='source', name='默认', clips=[]),
                                  dict(id='t1', kind='edit', name='剪辑1', frame_pins=[2.],
                                       clips=[dict(start=0, end=i, description=f'手写{i}')])]))
        state = dict(active_task='task1', tasks=tasks, _source={'workspace': True})
        view = dict(task_id='task2', track_id='t1', sel=-1, selSet=[], kfSel=-1, t=1,
                    zoom=1, scroll=0, rate=1, loop=False, mem={})
        for row in tasks:
            snap = json.dumps(dict(task_id=row['id'], track_id='t1', edl=[], kf=[]), separators=(',', ':'))
            view['mem'][row['id']+'|t1'] = dict(undo=[snap], redo=[snap])
        ui = Mock(SCENE_LAB=True, legacy_controls=[], preference_event={}, _job_lock=threading.RLock())
        ev = threading.Event()
        ev.source = state['_source']
        ui._TASK_JOBS = {'task1': ev}
        old = copy.deepcopy(tasks)
        original = (tasks[0]['input_path'], tasks[0]['video_path'], 't1', old[0]['tracks'][1]['clips'])
        summary = '后台湖面有船' if changed else tasks[0]['global_description']

        def run(*args):
            yield {ui.job_ticket: 'started'}
            from highlight_agent.advanced import scene_ui
            from highlight_agent.advanced import scene_anchor as anchor
            measured = scene_ui.selected_snapshot(tasks[0], tasks[0]['tracks'][1])
            measured['clips'][0]['physical'] = dict(blur='低', motion='低', shake='低')
            measured['_measurement'] = scene_ui._measurement(measured)
            anchors, _ = anchor.compare_groups(Mock(), Mock(), [(1, [])], Mock(), 0,
                                                targets={1: '湖面'}, facts={1: '手写1'})
            result = dict(summary=summary, edl=[], scene_count=1, anchors=anchors,
                          scenes=[dict(scene_id=1, description='湖面')],
                          reviews=[dict(idx=1, scene_id=0, description='手写1', decision='未入选')])
            binding = (scene_actions._selection_input(result, measured, None),
                       '[]', (None, None), anchor.fingerprint([]))
            update, = scene_actions._commit_scene_selection(
                ui, (result, [], None, measured), lambda: not stale, lambda msg: {'log': msg},
                'wemm', True, '', measured, state, 'task1', 't1', False, [], None, ev, binding=binding)
            if 'tl_state' in update:
                processing_jobs._commit_job(ui, state, update, 'tl_state', ev, 'task1', original)
            yield {ui.outs[k]: v for k, v in update.items()}
            yield {ui.job_ticket: ''}

        ui.wrap.side_effect = lambda fn: fn
        ui.start_handler = run
        editor_events.map_component_outputs(ui)
        with patch.object(editor_events.gr, 'Textbox') as textbox:
            editor_events.connect_advanced_processing(ui)
        callback, inputs, outputs = ui.start_btn.click.call_args.args
        stream = callback(*(state if c is ui.tl_state else None for c in inputs))
        next(stream)
        state['active_task'] = 'task2'
        prior = copy.deepcopy(state)
        update, reset = stream
        self.assertEqual(reset[ui.job_ticket], '')
        self.assertFalse({ui.undo_push, ui.tl_html, ui.clip_info, ui.monitor, ui.task_tabs} & update.keys())
        self.assertEqual(state['active_task'], 'task2')
        self.assertEqual(state['tasks'][1], old[1])
        self.assertEqual(state['tasks'][0]['tracks'], old[0]['tracks'])
        expected = old[0]['global_description'] if stale else summary
        self.assertEqual(state['tasks'][0]['global_description'], expected)
        revision = update.get(textbox.return_value, '')
        if revision:
            self.assertIn(textbox.return_value, outputs)
            self.assertEqual(textbox.call_args.kwargs['elem_id'], 'workspace_revision')
            self.assertRegex(revision, '^[0-9a-f]{32}$')
        data = dict(revision=revision, view=view, edl=tasks[1]['tracks'][1]['clips'], immediate=immediate)
        script = 'const input=' + json.dumps(data) + ';\n' + DOM + WORKSPACE_JS + SCENARIO
        result = subprocess.run(['node', '--jitless', '--single-threaded', '--max-old-space-size=64', '-'],
                                input=script, capture_output=True, encoding='utf-8', timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        events = json.loads(result.stdout)
        self.assertEqual(events['before'], 1)
        self.assertNotIn(summary, json.dumps(events, ensure_ascii=False))
        drafts = [e['snapshot'] for e in events['sent'] if 'snapshot' in e]
        draft = workspace_drafts.Draft(home, 'draft-' + 'a'*32)
        try:
            self.assertTrue(draft.snapshot(ui, prior, drafts[0]))
            with patch.object(project_store, '_digest', side_effect=AssertionError('rehashing unchanged media')):
                for command in drafts[1:]:
                    self.assertEqual(command['view'], view)
                    self.assertTrue(draft.snapshot(ui, state, command))
        finally:
            draft.close()
        restored = workspace_drafts.Draft(home, 'draft-' + 'a'*32)
        try:
            document, media = restored.load(restored.offer()['ticket'])
            ids = iter(['task3', 'task4'])
            live, restored_view = project_state.unpack(document, media, lambda _: next(ids))
            self.assertEqual(live['active_task'], 'task4')
            self.assertEqual(live['tasks'][1]['global_description'], old[1]['global_description'])
            self.assertEqual(live['tasks'][0]['global_description'], expected,
                             f'foreground B stable, {len(drafts)} snapshots including initial')
            self.assertEqual(len(drafts), 1 + int(changed and not stale))
            self.assertEqual([event['action'] for event in events['sent']],
                             ['save'] * (1 + int(changed and not stale and not immediate)) + ['close'])
            for i, row in enumerate(live['tasks']):
                self.assertEqual(row['tracks'][1]['clips'], old[i]['tracks'][1]['clips'])
                self.assertEqual(row['tracks'][1]['frame_pins'], [2.])
                for stack in ('undo', 'redo'):
                    self.assertEqual(len(restored_view['mem'][row['id']+'|t1'][stack]), 1)
        finally:
            restored.close()

    def test_foreground_history_and_stream_close_are_unchanged(self):
        from highlight_agent.frontend import editor_events

        ui = Mock(SCENE_LAB=True, legacy_controls=[], preference_event={})
        ui.wrap.side_effect = lambda fn: fn
        state = dict(active_task='task1', tasks=[dict(id='task1')])
        closed = []

        def run(*args):
            try:
                yield {ui.job_ticket: 'issued'}
                state['tasks'][0]['global_description'] = '前台摘要'
                yield {ui.tl_state: state, ui.tl_html: 'foreground'}
                state['active_task'] = 'task2'
                yield {ui.tl_state: state, ui.undo_push: 'history'}
            finally:
                closed.append(True)

        ui.start_handler = run
        editor_events.map_component_outputs(ui)
        with patch.object(editor_events.gr, 'Textbox'):
            editor_events.connect_advanced_processing(ui)
        callback, inputs, _ = ui.start_btn.click.call_args.args
        stream = callback(*(state if c is ui.tl_state else None for c in inputs))
        self.assertEqual(next(stream), {ui.job_ticket: 'issued'})
        self.assertEqual(next(stream), {ui.tl_state: state, ui.tl_html: 'foreground'})
        self.assertEqual(next(stream), {ui.tl_state: state, ui.undo_push: 'history'})
        stream.close()
        self.assertEqual(closed, [True])

    def test_background_zero_after_prior_autosave(self):
        self.check_summary()

    def test_pagehide_before_next_autosave(self):
        self.check_summary(immediate=True)

    def test_no_extra_snapshot_for_same_summary(self):
        self.check_summary(changed=False)

    def test_no_extra_snapshot_for_stale_result(self):
        self.check_summary(stale=True)
