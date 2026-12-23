"""WeMM 主片比选的 GUI 边界；不启动服务、模型或设备探测。"""
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch


class SparseUITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        home = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.enterClassContext(patch.dict(os.environ, {
            'HIGHLIGHT_HOME': home, 'HIGHLIGHT_SCENE_LAB': '1',
            'GRADIO_TEMP_DIR': os.path.join(home, 'gradio'),
            'GRADIO_ANALYTICS_ENABLED': 'False', 'HF_HUB_OFFLINE': '1',
        }))
        with patch('highlight_agent.agent.device_ui.panel', return_value=(None,) * 3), \
                patch('gradio.mount_gradio_app'):
            from highlight_agent import app
        cls.ui = app

    def setUp(self):
        from highlight_agent.advanced.scene_anchor import compare_groups

        def compare(top, bottom, prompt, phase):
            if phase == 'rank':
                return float(bottom - top)
            return 1.0 if '方案A：加上另一段' in prompt else -1.0

        physical = dict(blur='低', motion='高', shake='中')
        clips = [dict(idx=i, start=i-1, end=i, physical=physical) for i in range(1, 7)]
        self.prepared = dict(clips=clips, seams=(), task_id='task1', track_id='t2')
        groups = [(1, [1, 2, 4, 5]), (2, [3, 6])]
        anchors, _ = compare_groups(Mock(), compare, groups, lambda a, b: b == a + 1, remaining=8,
                                    targets={sid: '事件' for sid, _ in groups},
                                    facts={idx: '画面' for _, group in groups for idx in group})
        reviews = [dict(idx=i, scene_id=2 if i in (3, 6) else 1,
                        description='画面', physical=dict(physical), grades={'完整性': '良好', '综合': '良好'},
                        decision='保留' if i == 1 else '待复核') for i in range(1, 7)]
        edl = [dict(start=0, end=1, seg_ids=[1], scene_id=1, source='scene', views=1,
                    grades={'完整性': '良好', '综合': '良好'}, tags={'scene_type': '运动'},
                    physical=physical, description='起跳')]
        self.result = dict(scenes=[dict(scene_id=i, description='事件') for i in (1, 2)],
                           scene_count=2, reviews=reviews,
                           anchors=anchors, edl=edl, summary='测试', warnings=[])

    def check(self):
        edl = self.ui.scene_ui.checked_edl(self.result, self.prepared)
        self.ui._check_scene_anchors(self.result, edl, self.prepared)

    def test_all_candidates_required_even_when_skipping_pairs(self):
        self.check()
        self.assertEqual(self.result['anchors'][0]['pairs'], 3)
        self.result['anchors'][0]['members'].remove(5)
        with self.assertRaisesRegex(ValueError, '主片候选'):
            self.check()

    def test_seam_and_clip_bounds(self):
        self.prepared['seams'] = (4.5,)
        with self.assertRaisesRegex(ValueError, '主片候选'):
            self.check()
        self.prepared['seams'] = ()
        self.result['edl'][0]['end'] = .9
        with self.assertRaisesRegex(ValueError, '剪点'):
            self.check()

    def test_no_unapproved_wrong_event_or_supplement_in_edl(self):
        reviews, row = self.result['reviews'], self.result['edl'][0]
        self.assertEqual(self.result['anchors'][0]['supplements'][0]['choice'], 'add')
        reviews[0]['decision'] = '待复核'
        with self.assertRaisesRegex(ValueError, '最终审核'):
            self.check()
        reviews[0]['decision'] = '保留'
        row['scene_id'] = 2
        with self.assertRaisesRegex(ValueError, '唯一主片'):
            self.check()
        row.update(scene_id=1, seg_ids=[1, 2], end=2)
        with self.assertRaisesRegex(ValueError, '唯一主片'):
            self.check()
        reviews[0]['decision'], reviews[1]['decision'] = '待复核', '保留'
        row.update(seg_ids=[2], start=1)
        with self.assertRaisesRegex(ValueError, '唯一主片'):
            self.check()

    def events(self):
        from highlight_agent.advanced import scene_backend
        from highlight_agent.frontend.timeline_state import Task, Track, _source_track

        ui = self.ui
        root = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(root, 'source.mp4')
        path.touch()
        self.prepared.update(video=str(path), stamp=ui.scene_ui._stamp(path))
        track = Track('t2', '剪辑2', 'edit', clips=ui.scene_ui.prep_edl(self.prepared))
        task = Task('task1', '项目1', str(path), tracks=[_source_track(), track],
                    duration=6, active_track='t2', track_seq=2).to_dict()
        task['_scene_prep'] = self.prepared
        state = dict(tasks=[task], active_task='task1', _source={'video': str(path)})
        cancel = threading.Event()
        cancel.source = state['_source']
        self.enterContext(patch.dict(ui._TASK_JOBS, task1=cancel))
        self.enterContext(patch.object(ui, 'RUNS_DIR', root))
        self.enterContext(patch.object(ui.device_ui, 'check_device'))
        # 本组只测给定主片票的校验和提交，不需要在临时用户目录里安装权重。
        self.enterContext(patch.object(ui, 'native_ai_issue', return_value=None))
        self.enterContext(patch.object(ui.device_ui, 'usage', return_value=''))
        self.enterContext(patch.object(ui, '_btns_upd', return_value={}))
        self.update = self.enterContext(patch.object(ui, '_tl_update', return_value={'tl_state': state}))
        worker = Mock()
        worker.warm_session.return_value = None
        self.enterContext(patch.dict('sys.modules', {'highlight_agent.agent.wemm_runtime': worker}))

        def analyze(*args, **kwargs):
            kwargs['progress'](3, 1, 1, '不采信模型自报对数')
            from highlight_agent.advanced.scene_anchor import receipt_for
            kwargs['on_verified'](receipt_for(self.result, args[1], kwargs['seams']))
            return self.result

        with patch.object(scene_backend, 'analyze', side_effect=analyze):
            return list(ui._scene_events('f', ui.WEMM, self.prepared, state,
                                         'task1', 't2', cancel, None))

    def test_log_counts_only_rank_pairs(self):
        events = self.events()
        self.update.assert_called_once()
        self.assertEqual(self.update.call_args.args[0][0]['seg_ids'], [1])
        text = '主片比较：4/7 对（不含补片）'
        self.assertIn(text, events[-1]['log'])
        self.assertTrue(any(text in e.get('log', '') for e in events[:-1]))
        self.assertNotIn('模型自报', events[-1]['log'])
        self.assertIn('入选：#1', events[-1]['log'])
        self.assertNotRegex(events[-1]['log'], '检查切片后|补充建议|点「下载视频」')

    def test_bad_ranking_cannot_log_counts_or_commit(self):
        self.result['anchors'][1]['duels'].clear()
        events = self.events()
        self.update.assert_not_called()
        self.assertIn('校验不符', events[-1]['log'])
        self.assertNotIn('主片比较', events[-1]['log'])

    def test_tied_winner_below_completeness_bar_keeps_track(self):
        from highlight_agent.advanced.scene_anchor import compare_groups
        from highlight_agent.advanced.scene_highlight import _anchor_pick

        session = Mock(warnings=[])
        session.query.return_value = 'A'
        groups = [(a['scene_id'], a['members']) for a in self.result['anchors']]
        anchors, _ = compare_groups(session, Mock(return_value=0.0), groups,
                                    lambda a, b: b == a + 1, remaining=8,
                                    targets={sid: '事件' for sid, _ in groups},
                                    facts={idx: '画面' for _, group in groups for idx in group})
        for scene, anchor in zip(self.result['scenes'], anchors, strict=True):
            rows = [r for r in self.result['reviews'] if r['scene_id'] == scene['scene_id']]
            self.assertIn(anchor['main'], anchor['tied'])
            for r in rows:
                r['grades']['完整性'] = '中等'
            self.assertIsNone(_anchor_pick(session, scene, anchor, rows, {}, ()))
            self.assertEqual(next(r for r in rows if r['idx'] == anchor['main'])['decision'], '待复核')
            self.assertFalse(any(r['decision'] == '保留' for r in rows))
        self.result.update(anchors=anchors, edl=[], warnings=session.warnings)
        events = self.events()
        self.update.assert_not_called()
        self.assertIn('主片比较：7/7 对（不含补片）', events[-1]['log'])
        self.assertIn('内容完整性未达到良好', events[-1]['log'])
        self.assertIn('已保留原轨道', events[-1]['log'])
        task, = events[-1]['tl_state']['tasks']
        self.assertEqual(task['active_track'], 't2')
        import json
        from highlight_agent.clip_notes import _with_observation
        original = self.ui.scene_ui.prep_edl(self.prepared)
        self.assertEqual(task['tracks'][1]['clips'], [_with_observation(c, '画面') for c in original])
        self.assertEqual(task['global_description'], self.result['summary'])
        self.assertIn('全局描述', events[-1]['clip_info']['value'])
        undo = json.loads(events[-1]['undo_push'])
        self.assertEqual(undo['snap']['edl'], original)
        self.assertNotIn('prior', undo)

    def test_no_ranking_tutorial_in_route_settings(self):
        with patch.object(self.ui, 'SCENE_LAB', True):
            for native in (False, True):
                with self.subTest(native=native), patch.object(self.ui, '_NATIVE_DESKTOP', native):
                    view = self.ui._route_state('f')
                    self.assertEqual(view['summary'], '')
                    self.assertNotIn('description', view)
                    self.assertNotRegex(str(view), '双向比选|补比|跳过|补片|审核通过|后台预读')
            for key in ('d', 'e'):
                view = self.ui._route_state(key)
                self.assertNotIn('description', view)
                self.assertEqual(view['summary'], '向云端发送部分画面和文字，可能收费。')
