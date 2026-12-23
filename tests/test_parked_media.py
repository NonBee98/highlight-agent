"""Only export parked tracks retained by the project or a reachable history."""
import copy
from functools import partial
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest

from highlight_agent.frontend import source_actions as actions, timeline_state as tl
from highlight_agent import workspace_drafts
from highlight_agent.agent import project_state as state, project_store as store


class ParkedMedia(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.original = self.video('original')
        self.clean = self.video('short')
        self.note = '删除轨专属摘要'
        base = tl.Task('task1', '工程', self.original, input_path=self.original, duration=10.,
                       tracks=[tl._source_track()]).to_dict()
        task = dict(base, duration=4., video_path=self.clean, global_description=self.note,
                    _scene_input=self.original, _scene_timing=dict(orig_duration=10., clean_duration=4.,
                        end=4., good_intervals=[[0., 2.], [8., 10.]], seams=[2.]))
        row = tl._new_edit_track(task, [dict(start=0., end=2.)])
        row['frame_pins'] = [1.]
        task.update(active_track='t1', tracks=base['tracks'] + [row])
        tl._park_media(base, task)
        self.base = base
        self.live = dict(tasks=[task], active_task='task1', _source={'workspace': True})
        self.ui = SimpleNamespace(time=time, _job_lock=threading.RLock(), _busy=lambda t: False,
                                  _render_task=lambda t, s: ('html', t['video_path']),
                                  _selected_info=lambda t: t.get('global_description'), _btns_upd=lambda s: {})
        self.ui._edit_state = partial(tl._edit_state, self.ui)
        self.ui._tracks_undo_msg = partial(tl._tracks_undo_msg, self.ui)
        self.mem = {}

    def video(self, name):
        path = self.home / (name + '.mp4')
        path.write_bytes(b'\0\0\0\x18ftypisom' + name.encode() * 64)
        return str(path)

    @property
    def task(self):
        return self.live['tasks'][0]

    def view(self):
        return dict(task_id=self.task['id'], track_id=self.task['active_track'], t=0, zoom=1,
                    scroll=0, rate=1, loop=False, sel=-1, selSet=[], kfSel=-1, mem=self.mem)

    def delete(self, track='t1'):
        name = next(row['name'] for row in self.task['tracks'] if row['id'] == track)
        result = actions.on_del_track(self.ui, f'{name}|1|{track}', self.live)
        return json.loads(result['undo_push'])['snap']

    def add_second(self, video):
        before = self.task
        after = dict(before, global_description='另一条轨道', video_path=video)
        row = tl._new_edit_track(after, [dict(start=2., end=4.)])
        after.update(active_track=row['id'], tracks=before['tracks'] + [row])
        tl._park_media(before, after)
        tl._replace_task(self.live, after)

    def history(self, owner, undo=(), redo=(), clock=0.):
        self.mem[f'task1|{owner}'] = dict(undo=list(map(json.dumps, undo)),
                                           redo=list(map(json.dumps, redo)), t=clock)

    def save(self):
        folder = self.home / 'fresh'
        folder.mkdir()
        before = copy.deepcopy((self.live, self.mem))
        doc, media = state.pack(self.live, self.view())
        self.assertEqual(before, (self.live, self.mem))
        name = store.save_project(str(folder), '轨道', doc, media)
        return store.load_project(str(folder), name)

    def reopen(self, doc, files):
        self.live, view = state.unpack(doc, files, lambda _: 'task2')
        self.mem = view['mem']

    def replay(self, owner, stack='undo'):
        snap = json.loads(self.mem[f'task2|{owner}'][stack][-1])
        side = 'before' if stack == 'undo' else 'after'
        reply = actions.on_tl_tracks_sync(self.ui, json.dumps(dict(snap[side], n=1)), self.live)
        self.assertIn('tasks', reply['tl_state'])

    def test_eviction_omits_media_note_and_orphan_clock_without_touching_inputs(self):
        self.delete()
        self.history('t1', clock=3.)
        self.history('source', [dict(kind='pin', task_id='task1', track_id='source',
                                     at=1., index=0, added=True)])
        doc, media = self.save()
        self.assertEqual(set(media), {'task1'})
        self.assertNotIn(self.note, json.dumps(doc, ensure_ascii=False))
        self.assertNotIn('task1|t1', doc['view']['mem'])
        self.assertIn('task1|source', doc['view']['mem'])
        self.assertTrue(Path(self.clean).is_file())
        self.assertIn('t1', self.task['_track_media'])
        self.reopen(doc, media)
        self.assertNotIn('_track_media', self.task)
        self.assertEqual(self.task['track_seq'], 1)
        self.assertEqual(tl._new_edit_track(self.task, [])['id'], 't2')

    def test_undo_of_deletion_restores_exact_media_and_summary(self):
        self.history('source', [self.delete()])
        self.reopen(*self.save())
        self.replay('source')
        self.assertEqual(self.task['global_description'], self.note)
        self.assertEqual(Path(self.task['video_path']).read_bytes(), Path(self.clean).read_bytes())
        self.assertEqual(tl._active(self.task)['frame_pins'], [1.])

    def test_redo_creation_after_cold_open(self):
        creation = json.loads(self.ui._tracks_undo_msg(self.base, self.task))['snap']
        payload = dict(creation['before'], n=1, removed=creation['after']['tracks'][-1], destination='source')
        result = actions.on_tl_tracks_sync(self.ui, json.dumps(payload), self.live)
        self.assertIn('tasks', result['tl_state'])
        self.history('source', redo=[creation])
        self.reopen(*self.save())
        self.replay('source', 'redo')
        self.assertEqual(self.task['global_description'], self.note)
        self.assertEqual(self.task['duration'], 4.)

    def _placeholder(self):
        tl._active(self.task)['clips'][0]['description'] = '仅删除轨可见的手写内容'
        self.history('t1', [dict(task_id='task1', track_id='t1', edl=[], kf=[])])
        actions.on_track_sel(self.ui, '默认', self.live)
        added = actions.on_add_track(self.ui, self.live)
        step = json.loads(added['undo_push'])['snap']
        for side in ('before', 'after'):
            self.assertEqual(step[side]['changed_id'], 't2')
            self.assertIn('t1', [t['id'] for t in step[side]['tracks']])
        self.history('t2', [step])
        actions.on_track_sel(self.ui, '剪辑1', self.live)
        self.history('source', [self.delete('t1')])

    def test_creation_placeholder_does_not_restore_deleted_sibling_or_export_its_media(self):
        self._placeholder()
        draft = workspace_drafts.Draft(self.home, 'draft-' + secrets.token_hex(16))
        self.addCleanup(draft.close)
        for n in (1, 2):
            if n == 2:
                # At limit one, a source pin replaces the only undo of the deletion.
                tl._active(self.task)['frame_pins'] = [1.]
                self.history('source', [dict(kind='pin', task_id='task1', track_id='source',
                                             at=1., index=0, added=True)])
            cmd = dict(n=n, view=self.view(), edl=[], kf=[])
            self.assertTrue(draft.snapshot(self.ui, self.live, cmd))
            name, _ = draft.tree.latest()
            doc, media = store.load_project(draft.tree.path, name)
            self.assertEqual('track_task1_t1' in media, n == 1)
        saved, files = self.save()
        self.assertEqual((doc, set(media)), (saved, set(files)))
        self.assertNotIn(self.note, json.dumps(saved, ensure_ascii=False))
        self.assertNotIn('t1', saved['tasks'][0]['timelines'])
        self.assertNotIn('task1|t1', saved['view']['mem'])
        self.assertNotIn('仅删除轨可见的手写内容', json.dumps(saved, ensure_ascii=False))
        self.reopen(saved, files)
        actions.on_track_sel(self.ui, '剪辑2', self.live)
        step = json.loads(self.mem['task2|t2']['undo'][0])
        self.assertEqual([t['id'] for t in step['before']['tracks']], ['source', 't1'])
        for side in ('before', 'after'):
            self.assertFalse(step[side]['tracks'][1]['clips'])
            self.assertNotIn('frame_pins', step[side]['tracks'][1])
        undo = dict(step['before'], removed=step['after']['tracks'][-1], destination='source', n=1)
        reply = actions.on_tl_tracks_sync(self.ui, json.dumps(undo), self.live)
        self.assertIn('tasks', reply['tl_state'])
        self.assertEqual([t['id'] for t in self.task['tracks']], ['source'])
        self.mem = {'task2|source': dict(undo=[], redo=[json.dumps(step)])}
        doc, media = state.pack(self.live, self.view())
        self.assertNotIn('t1', doc['tasks'][0]['timelines'])
        self.assertIn('t2', doc['tasks'][0]['timelines'])
        reply = actions.on_tl_tracks_sync(self.ui, json.dumps(dict(step['after'], n=2)), self.live)
        self.assertIn('tasks', reply['tl_state'])
        self.assertEqual([t['id'] for t in self.task['tracks']], ['source', 't2'])
        self.assertNotIn('t1', self.task['_track_media'])

    def test_creation_placeholder_with_real_source_undo_keeps_deleted_sibling(self):
        self._placeholder()
        self.reopen(*self.save())
        self.replay('source')
        self.assertEqual([t['id'] for t in self.task['tracks']], ['source', 't1', 't2'])
        self.assertEqual(tl._active(self.task)['clips'][0]['description'], '仅删除轨可见的手写内容')
        self.assertIn('task2|t1', self.mem)
        self.assertEqual(self.task['global_description'], self.note)
        self.assertEqual(Path(self.task['video_path']).read_bytes(), Path(self.clean).read_bytes())

    def test_undo_deletion_then_redo_child_creation_keeps_both_parked_timelines(self):
        added = actions.on_add_track(self.ui, self.live)
        step = json.loads(added['undo_push'])['snap']
        undo = dict(step['before'], removed=step['after']['tracks'][-1], destination='t1', n=1)
        reply = actions.on_tl_tracks_sync(self.ui, json.dumps(undo), self.live)
        self.assertIn('tasks', reply['tl_state'])
        self.history('t1', redo=[step])
        self.history('source', [self.delete('t1')])
        doc, media = self.save()
        self.assertEqual(set(media), {'task1', 'track_task1_t1', 'track_task1_t2'})
        self.reopen(doc, media)
        self.replay('source')
        self.assertEqual(self.task['active_track'], 't1')
        self.replay('t1', 'redo')
        self.assertEqual(self.task['active_track'], 't2')
        self.assertEqual(self.task['duration'], 4.)
        self.assertEqual(Path(self.task['video_path']).read_bytes(), Path(self.clean).read_bytes())

    def test_nested_undo_through_another_deleted_owner(self):
        self.add_second(self.video('second'))
        self.history('t2', [self.delete('t1')])
        self.history('source', [self.delete('t2')])
        self.reopen(*self.save())
        self.replay('source')
        self.assertEqual(self.task['active_track'], 't2')
        self.replay('t2')
        actions.on_track_sel(self.ui, '剪辑1', self.live)
        self.assertEqual(self.task['global_description'], self.note)
        self.assertEqual(Path(self.task['video_path']).read_bytes(), Path(self.clean).read_bytes())

    def test_live_shared_media_stays_but_not_the_deleted_tracks_summary(self):
        self.add_second(self.clean)
        self.delete('t1')
        doc, media = self.save()
        self.assertNotIn(self.note, json.dumps(doc, ensure_ascii=False))
        self.assertEqual(Path(media['task1']).read_bytes(), Path(self.clean).read_bytes())
        self.reopen(doc, media)
        self.assertEqual(self.task['global_description'], '另一条轨道')
        self.assertEqual(self.task['active_track'], 't2')

    def test_unreachable_recut_cannot_keep_its_own_track_alive(self):
        after = dict(self.task, video_path=self.video('new'), global_description='重切后摘要')
        step = json.loads(tl._recut_undo_msg(self.ui, self.task, after))['snap']
        tl._replace_task(self.live, after)
        self.history('t1', [step])
        deletion = self.delete()
        self.history('source', [deletion])
        doc, files = state.pack(self.live, self.view())
        self.assertTrue(any(key.startswith('recut_') for key in files))
        self.assertIn(self.note, json.dumps(doc, ensure_ascii=False))
        self.history('source')
        doc, files = self.save()
        self.assertEqual(set(files), {'task1'})
        self.assertNotIn('task1|t1', doc['view']['mem'])
        self.assertNotIn('重切后摘要', json.dumps(doc, ensure_ascii=False))
        self.reopen(doc, files)
        self.assertNotIn('_recuts', self.task)

    def test_legacy_shared_clean_v1_and_v2_survive_switching(self):
        self.task.pop('_track_media')
        for version in (1, 2):
            doc, media = state.pack(self.live, self.view())
            if version == 1:
                doc['version'] = 1
                doc['tasks'][0].pop('media_kind')
                media['source'] = self.original
            opened, view = state.unpack(doc, media, lambda _: 'task2')
            actions.on_track_sel(self.ui, '默认', opened)
            view.update(track_id='source')
            again, files = state.pack(opened, view)
            self.assertEqual(files['track_task2_t1'], self.clean)
            self.assertEqual(again['tasks'][0]['timelines']['t1']['global_description'], self.note)

    def test_unrelated_project_with_same_track_id_does_not_leak_or_lose_media(self):
        other = copy.deepcopy(self.task)
        other.update(id='task2', video_path=self.video('other'), global_description='另一个工程')
        self.live['tasks'].append(other)
        self.delete()
        self.history('t1', clock=2.)
        doc, files = self.save()
        self.assertEqual(set(files), {'task1', 'task2', 'original_task2'})
        self.assertNotIn(self.note, json.dumps(doc, ensure_ascii=False))
        ids = iter(('task3', 'task4'))
        opened, _ = state.unpack(doc, files, lambda _: next(ids))
        self.assertEqual(opened['tasks'][1]['global_description'], '另一个工程')
        self.assertEqual(Path(opened['tasks'][1]['video_path']).read_bytes(), Path(other['video_path']).read_bytes())

    def test_invalid_hidden_stack_is_still_rejected_before_pruning(self):
        self.delete()
        self.history('t1', [dict(kind='pin', task_id='task1', track_id='t1', at=9., index=0, added=True)])
        with self.assertRaises(ValueError):
            state.pack(self.live, self.view())

    def test_cold_undo_deletion_then_recut_keeps_both_media_and_notes(self):
        after = dict(self.task, video_path=self.video('latest'), global_description='新切摘要')
        step = json.loads(tl._recut_undo_msg(self.ui, self.task, after))['snap']
        tl._replace_task(self.live, after)
        self.history('t1', [step])
        self.history('source', [self.delete()])
        self.reopen(*self.save())
        self.replay('source')
        self.assertEqual(self.task['global_description'], '新切摘要')
        step = json.loads(self.mem['task2|t1']['undo'][0])
        restored = tl._replay_recut(self.task, dict(step, n=2, undo=True, base=[[0., 2.]]))
        self.assertEqual(restored['global_description'], self.note)
        self.assertEqual(Path(restored['video_path']).read_bytes(), Path(self.clean).read_bytes())

    def test_draft_agrees_with_save_after_last_restore_action_expires(self):
        draft = workspace_drafts.Draft(self.home, 'draft-' + secrets.token_hex(16))
        self.addCleanup(draft.close)
        self.history('source', [self.delete()])
        for n in (1, 2):
            if n == 2:
                self.history('source')
            cmd = dict(n=n, view=self.view(), edl=[], kf=[])
            self.assertTrue(draft.snapshot(self.ui, self.live, cmd))
            name, _ = draft.tree.latest()
            doc, files = store.load_project(draft.tree.path, name)
            self.assertEqual('track_task1_t1' in files, n == 1)
        saved, media = self.save()
        self.assertEqual(saved, doc)
        self.assertEqual(set(files), set(media))
        self.assertTrue(Path(self.clean).exists())
