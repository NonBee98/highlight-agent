"""Draft equality includes bytes at each logical media slot, not their paths."""
import copy
import json
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from highlight_agent.frontend import timeline_state as tl
from highlight_agent import workspace_drafts as drafts
from highlight_agent.agent import project_state as projects, project_store as store


class DraftMedia(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.original = self.movie('original', b'0')
        self.a, self.b = self.movie('A', b'A'), self.movie('B', b'B')
        source = tl._source_track()
        edit = tl.Track('t1', '剪辑1', 'edit', clips=[dict(start=0., end=2.)], frame_pins=[1.]).to_dict()
        task = tl.Task('task1', '项目', self.original, input_path=self.original, duration=10., fps=25.,
                       tracks=[source, edit], active_track='t1', track_seq=1).to_dict()
        current = dict(task, duration=4., video_path=self.a, _scene_input=self.original,
                       _scene_timing=dict(orig_duration=10., clean_duration=4., end=4.,
                                          good_intervals=[[0., 2.], [8., 10.]], seams=[2.]))
        tl._park_media(task, current)
        self.state = dict(active_task='task1', tasks=[current], _source={'workspace': True})
        self.view = dict(task_id='task1', track_id='t1', t=0, zoom=1, rate=1, scroll=0,
                         loop=False, sel=-1, selSet=[], kfSel=-1, mem={})
        self.ui = SimpleNamespace(_job_lock=threading.RLock(), time=time)
        self.name = 'draft-' + secrets.token_hex(16)
        self.draft = drafts.Draft(self.home, self.name)
        self.addCleanup(self.draft.close)
        self.seq = 0

    @property
    def task(self):
        return self.state['tasks'][0]

    def movie(self, name, byte):
        path = self.home / (name + '.mp4')
        path.write_bytes(b'\0\0\0\x18ftypisom' + byte * 256)
        return str(path)

    def switch(self, owner):
        target = dict(self.task, active_track=owner)
        tl._switch_media(self.task, target)
        tl._replace_task(self.state, target)
        self.view.update(track_id=owner, sel=-1, selSet=[])

    def save(self):
        from highlight_agent.frontend import project_actions
        self.seq += 1
        command = dict(n=self.seq, task_id=self.task['id'], track_id=self.task['active_track'],
                       edl=tl._active(self.task)['clips'], view=self.view, action='save')
        with patch.object(project_actions, 'current_page', return_value=SimpleNamespace(draft=self.draft)):
            result = project_actions._save_project_or_export(
                self.ui, command, self.state, {}, str(self.home), '工程', None, None, lambda **kw: kw)
        self.assertIn('saved', result)
        self.assertIsNotNone(self.draft.baseline)
        return store.load_project(str(self.home), result['saved'])

    def snapshot(self):
        self.seq += 1
        cmd = dict(n=self.seq, view=self.view, edl=tl._active(self.task)['clips'], kf=self.task['kept_pts'])
        self.assertTrue(self.draft.snapshot(self.ui, self.state, copy.deepcopy(cmd)))
        return bool(self.draft.expires)

    def cold(self):
        self.draft.close()
        reopened = drafts.Draft(self.home, self.name)
        self.addCleanup(reopened.close)
        offer = reopened.offer()
        if offer:
            return reopened.load(offer['ticket'])

    def history(self, *snaps):
        self.view['mem']['task1|t1'] = dict(undo=[json.dumps(s) for s in snaps], redo=[])

    def recut(self):
        target = dict(self.task, video_path=self.b, tracks=copy.deepcopy(self.task['tracks']))
        tl._active(target).pop('frame_pins')
        step = json.loads(tl._recut_undo_msg(self.ui, self.task, target))['snap']
        tl._replace_task(self.state, target)
        self.history(step)
        return step

    def check_limit(self, limit):
        pin = dict(task_id='task1', track_id='t1', kind='pin', index=0, at=1., added=True)
        self.history(pin)
        self.save()
        original_doc, _ = projects.pack(self.state, self.view)
        step = self.recut()
        self.assertTrue(self.snapshot())
        name, _ = self.draft.tree.latest()
        _, first = store.load_project(self.draft.tree.path, name)
        self.assertEqual(Path(first['task1']).read_bytes(), Path(self.b).read_bytes())
        tl._active(self.task)['frame_pins'] = [1.]
        self.history(*[step, pin][-limit:])
        self.assertEqual(original_doc == projects.pack(self.state, self.view)[0], limit == 1)
        self.switch('source')
        self.assertTrue(self.snapshot())
        saved = self.cold()
        self.assertIsNotNone(saved)
        restored, view = projects.unpack(*saved, lambda _: 'task2')
        row = restored['tasks'][0]
        self.assertEqual(Path(row['_track_media']['t1']['video_path']).read_bytes(), Path(self.b).read_bytes())
        self.assertEqual(row['tracks'][1]['frame_pins'], [1.])
        self.assertEqual(len(view['mem']['task2|t1']['undo']), limit)

    def test_limit_one_same_pin_after_recut(self):
        self.check_limit(1)

    def test_limit_two_still_has_the_prior_revision(self):
        self.check_limit(2)

    def test_unsaved_focus_and_repeat_snapshots_reuse_the_verified_media(self):
        self.assertTrue(self.snapshot())
        with patch.object(store, '_digest', side_effect=AssertionError('media re-read')):
            for owner in ('source', 't1', 'source'):
                self.switch(owner)
                self.assertTrue(self.snapshot())
        doc, paths = self.cold()
        self.assertEqual(doc['tasks'][0]['active_track'], 'source')
        self.assertEqual(Path(paths['task1']).read_bytes(), Path(self.original).read_bytes())
        self.assertEqual(Path(paths['track_task1_t1']).read_bytes(), Path(self.a).read_bytes())

    def test_equal_bytes_after_relocation_and_after_reverting_media_are_clean(self):
        self.save()
        self.task['video_path'] = self.b
        self.assertTrue(self.snapshot())
        self.task['video_path'] = self.movie('cache-copy', b'A')
        self.switch('source')
        self.assertFalse(self.snapshot())
        with patch.object(store, '_digest', side_effect=AssertionError('media re-read')):
            self.switch('t1')
            self.assertFalse(self.snapshot())
        self.assertIsNone(self.cold())

    def test_unavailable_media_cannot_clear_previous_draft(self):
        self.save()
        self.task['video_path'] = self.b
        tl._active(self.task)['clips'][0]['description'] = '上一笔'
        self.assertTrue(self.snapshot())
        del tl._active(self.task)['clips'][0]['description']
        self.task['video_path'] = str(self.home / 'gone.mp4')
        with self.assertRaises((OSError, ValueError)):
            self.snapshot()
        doc, paths = self.cold()
        self.assertEqual(doc['tasks'][0]['tracks'][1]['clips'][0]['description'], '上一笔')
        self.assertEqual(Path(paths['task1']).read_bytes(), Path(self.b).read_bytes())

    def test_failed_content_check_cannot_erase_persisted_snapshot(self):
        self.save()
        self.task['video_path'] = self.b
        self.assertTrue(self.snapshot())
        self.task['video_path'] = self.movie('unverified', b'A')
        with patch.object(store, '_digest', side_effect=OSError('disk fault')), self.assertRaises((OSError, ValueError)):
            self.snapshot()
        _, files = self.cold()
        self.assertEqual(Path(files['task1']).read_bytes(), Path(self.b).read_bytes())

    def test_history_only_media_change_survives_even_with_identical_document(self):
        self.recut()
        self.save()
        old, _ = projects.pack(self.state, self.view)
        self.task['_recuts']['t1']['undo'][0]['media']['video_path'] = self.movie('C', b'C')
        self.assertEqual(projects.pack(self.state, self.view)[0], old)
        self.assertTrue(self.snapshot())
        doc, files = self.cold()
        state, view = projects.unpack(doc, files, lambda _: 'task2')
        step = json.loads(view['mem']['task2|t1']['undo'][0])
        restored = tl._replay_recut(state['tasks'][0], dict(step, undo=True, n=1, base=[[0., 2.]]))
        self.assertTrue(Path(restored['video_path']).read_bytes().endswith(b'C' * 256))

    def test_rewrite_same_path_size_and_mtime_is_not_the_saved_file(self):
        self.save()
        prior = os.stat(self.a)
        time.sleep(.02)
        Path(self.a).write_bytes(Path(self.b).read_bytes())
        os.utime(self.a, ns=(prior.st_atime_ns, prior.st_mtime_ns))
        self.assertTrue(self.snapshot())
        _, paths = self.cold()
        self.assertEqual(Path(paths['task1']).read_bytes(), Path(self.b).read_bytes())

    def test_same_set_of_media_swapped_between_tracks_is_not_clean(self):
        self.task['_track_media']['source'] = dict(
            video_path=self.b, duration=4., fps=25., kept_pts=[], _scene_input=self.original,
            _scene_timing=copy.deepcopy(self.task['_scene_timing']))
        self.save()
        before, _ = projects.pack(self.state, self.view)
        self.task['video_path'] = self.b
        self.task['_track_media']['source']['video_path'] = self.a
        self.assertEqual(before, projects.pack(self.state, self.view)[0])
        self.assertTrue(self.snapshot())
        self.switch('source')
        with patch.object(store, '_digest', side_effect=AssertionError('media re-read')):
            self.assertTrue(self.snapshot())
        _, files = self.cold()
        self.assertEqual(Path(files['task1']).read_bytes(), Path(self.a).read_bytes())
        self.assertEqual(Path(files['track_task1_t1']).read_bytes(), Path(self.b).read_bytes())

    def test_changed_original_only_survives_switching_to_source(self):
        self.save()
        replacement = self.movie('replacement', b'R')
        self.task.update(input_path=replacement, _scene_input=replacement)
        self.task['_track_media']['source']['video_path'] = replacement
        self.switch('source')
        self.assertTrue(self.snapshot())
        _, media = self.cold()
        self.assertEqual(Path(media['task1']).read_bytes(), Path(replacement).read_bytes())

    def test_saved_focus_does_not_hash_unchanged_video_again(self):
        self.save()
        with patch.object(store, '_digest', side_effect=AssertionError('media re-read')):
            for owner in ('source', 't1', 'source'):
                self.switch(owner)
                self.assertFalse(self.snapshot())
        self.assertIsNone(self.cold())

    def test_unverified_document_alone_must_not_authorize_draft_deletion(self):
        document, _ = projects.pack(self.state, self.view)
        self.seq += 1
        self.assertTrue(self.draft.clear(self.seq, baseline=drafts.content_stamp(document)))
        self.assertTrue(self.snapshot())
        self.assertIsNotNone(self.cold())

    def test_arriving_during_media_check_cannot_clear_prior_recovery(self):
        self.save()
        self.task['video_path'] = self.b
        self.assertTrue(self.snapshot())
        copy_a = self.movie('cache', b'A')
        self.task['video_path'] = copy_a
        stamp = drafts._media_stamp
        calls = 0

        def replace_between_checks(sources):
            nonlocal calls
            calls += 1
            if calls == 2:
                Path(copy_a).write_bytes(b'changed during check')
            return stamp(sources)

        with patch.object(drafts, '_media_stamp', side_effect=replace_between_checks), self.assertRaises(ValueError):
            self.snapshot()
        _, paths = self.cold()
        self.assertEqual(Path(paths['task1']).read_bytes(), Path(self.b).read_bytes())

    def old_clean(self, version):
        self.task.pop('_track_media')
        doc, paths = projects.pack(self.state, self.view)
        if version == 1:
            doc['version'] = 1
            doc['tasks'][0].pop('media_kind')
            paths['source'] = self.original
        self.state, self.view = projects.unpack(doc, paths, lambda _: 'task2')
        self.save()
        self.switch('source')
        self.assertFalse(self.snapshot())
        self.switch('t1')
        self.assertFalse(self.snapshot())
        self.task['global_description'] = '确实修改了说明'
        self.switch('source')
        self.assertTrue(self.snapshot())
        doc, _ = self.cold()
        self.assertEqual(doc['tasks'][0]['timelines']['t1']['global_description'], '确实修改了说明')

    def test_v1_implicit_shared_clean_focus_and_edit(self):
        self.old_clean(1)

    def test_v2_implicit_shared_clean_focus_and_edit(self):
        self.old_clean(2)
