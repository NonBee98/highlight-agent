"""Track actions must fit the same raw and re-encoded history budgets as 1.5.3."""
import json
import shutil
import subprocess
import time
from types import SimpleNamespace
import unittest

from highlight_agent.frontend import timeline_state as timeline
from highlight_agent.agent import project_state as projects


def encode(action):
    return json.dumps(action, separators=(',', ':'), ensure_ascii=False)


def copy_step(count):
    clips = [dict(start=i / 25, end=(i + 1) / 25, title=f'预处理片段{i + 1}', score=None,
                  description='', source='preprocess', reason='', tags={}, scores={}, seg_ids=[i + 1])
             for i in range(count)]
    original = dict(id='t1', kind='edit', name='剪辑1', clips=clips, sel=-1,
                    history_limit=count, undo_stack=['old server stack'])
    before = dict(id='task1', name='项目', tracks=[timeline._source_track(), original],
                  active_track='t1', fps=25, duration=count / 25, video_path='clip.mp4', track_seq=1)
    duplicate = dict(original, id='t2', name='剪辑2', undo_stack=[])
    after = dict(before, active_track='t2', track_seq=2, tracks=[*before['tracks'], duplicate])
    step = json.loads(timeline._tracks_undo_msg(SimpleNamespace(time=time), before, after))['snap']
    state = dict(tasks=[after], active_task=after['id'])
    view = dict(task_id='task1', track_id='t2', sel=-1, selSet=[], kfSel=-1,
                t=0, zoom=1, scroll=0, rate=1, loop=False, mem={'task1|t2': dict(undo=[], redo=[])})
    return state, view, step


class HistoryLimits(unittest.TestCase):
    def test_copy_step_compact_on_bridge_and_in_workspace(self):
        state, view, step = copy_step(13_500)
        text = encode(step)
        cap = 8 * 1024 * 1024
        self.assertLess(len(text.encode()), cap)
        self.assertNotIn('"removed":', text)
        self.assertNotIn('"undo_stack":', text)
        self.assertGreater(len(text.encode()) + len(encode(step['after']['tracks'][-1]).encode()), cap)
        view['mem']['task1|t2']['undo'].append(text)
        document, _ = projects.pack(state, view)
        self.assertEqual(len(document['view']['mem']['task1|t2']['undo']), 1)

    def test_legacy_pair_fits_on_import_and_resave(self):
        state, view, step = copy_step(13_500)
        # 1.5.3 stored a pair of tables, never a third copy of the changed row.
        step['before'].pop('removed', None)
        view['mem']['task1|t2']['undo'].append(encode(step))
        doc, media = projects.pack(state, view)
        reopened, restored = projects.unpack(doc, media, lambda _: 'task1234')
        text, = restored['mem']['task1234|t2']['undo']
        self.assertNotIn('"removed":', text)
        action = json.loads(text)
        for part in (action, action['before'], action['after']):
            self.assertEqual(part['task_id'], 'task1234')
        self.assertEqual(action['after']['tracks'][-1]['clips'], state['tasks'][0]['tracks'][-1]['clips'])
        saved, _ = projects.pack(reopened, restored)
        self.assertEqual(saved['view']['mem'], restored['mem'])

    def test_keep_byte_and_total_limits_before_canonicalization(self):
        state, view, step = copy_step(1)
        text = encode(step)
        limit = 8 * 1024 * 1024
        self.assertEqual((projects._MAX_SNAP, projects._MAX_HISTORY), (limit, 4 * limit))
        stack = view['mem']['task1|t2']['undo']
        stack[:] = [text.ljust(limit)]  # character count fits, UTF-8 bytes do not
        with self.assertRaisesRegex(ValueError, '单次操作历史过大'):
            projects.pack(state, view)
        stack[:] = [text + ' ' * (limit - len(text.encode()))] * 4 + [text]
        with self.assertRaisesRegex(ValueError, '项目操作历史过大'):
            projects.pack(state, view)

    def test_validate_redundant_old_bridge_precondition_without_storing_it(self):
        state, view, step = copy_step(2)
        step['before']['removed'] = step['after']['tracks'][-1].copy()
        stack = view['mem']['task1|t2']['undo']
        stack.append(encode(step))
        doc, media = projects.pack(state, view)
        disk = doc['view']['mem']['task1|t2']['undo']
        self.assertNotIn('"removed":', disk[0])
        disk[0] = stack[0]
        with self.assertRaises(ValueError):
            projects.unpack(doc, media, lambda _: 'task2')
        step['before']['removed']['clips'] = []
        stack[0] = encode(step)
        with self.assertRaises(ValueError):
            projects.pack(state, view)

    def test_mispaired_redirects_and_cross_task_rejected(self):
        for side, key, value in [('before', 'active_track', 'source'), ('after', 'track_id', 'source'),
                                 ('before', 'task_id', 'task2'), ('after', 'changed_id', 't1')]:
            with self.subTest(side=side, key=key):
                state, view, step = copy_step(2)
                step[side][key] = value
                view['mem']['task1|t2']['undo'].append(encode(step))
                with self.assertRaises(ValueError):
                    projects.pack(state, view)

    @unittest.skipUnless(shutil.which('node'), 'Node.js required for history bridge')
    def test_large_step_js_delivery_and_orphan_redirect(self):
        from highlight_agent.frontend.nle_state import STATE_JS
        _, _, step = copy_step(13_500)
        program = r'''
        const box = {value:require('node:fs').readFileSync(0,'utf8')};
        const document = {addEventListener(){},querySelector:s=>s==='#undo_push textarea'?box:null};
        const window = {NLE:{mem:{}},addEventListener(){}}, framePending = null;
        ''' + STATE_JS + r'''
        receiveHistory();
        receiveHistory();
        const mem = window.NLE.mem['task1|t2'], top = mem.undo[0], action = JSON.parse(top);
        const w = {dataset:{trackIds:JSON.stringify({'默认':'source','剪辑2':'t2','剪辑3':'t3'})}};
        const replay = trackReplay(w, action, true, top), reverse = JSON.parse(replay.reverse);
        const redo = trackReplay(w, reverse, false, replay.reverse);
        console.log(JSON.stringify({steps:mem.undo.length, retained:mem.undo[0]===top,
          sizes:[top,replay.reverse].map(x=>Buffer.byteLength(x)),
          storedGuard:[action, reverse].some(s=>'removed' in s.before || 'removed' in s.after),
          expected:replay.payload.removed.clips.length, noGuardOnRestore:!('removed' in redo.payload),
          owners:[action.before.active_track, replay.dest, replay.payload.destination,
                  reverse.before.active_track, reverse.after.track_id, redo.dest]}));
        '''
        result = subprocess.run(['node', '-e', program], input=encode(dict(nonce=1, snap=step)),
                                capture_output=True, encoding='utf-8', timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr[:1000])
        output = json.loads(result.stdout)
        self.assertLess(max(output.pop('sizes')), 8 * 1024 * 1024)
        self.assertEqual(output, dict(steps=1, retained=True, storedGuard=False, expected=13_500,
                                      noGuardOnRestore=True, owners=['t1', 'source', 'source',
                                                                    'source', 'source', 't2']))
