"""Gradio 会话与场景分析的预读边界；不启动服务、解码、加载模型或检测设备。"""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import MagicMock, Mock, call, patch


class WarmUITest(unittest.TestCase):
    """非原生桌面预读；Windows 设备和真实绑定另见 test_win_warm_ui。"""
    @classmethod
    def setUpClass(cls):
        home = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.enterClassContext(patch.dict(os.environ, {
            "HIGHLIGHT_HOME": home, "HIGHLIGHT_SCENE_LAB": "1",
            "GRADIO_TEMP_DIR": os.path.join(home, "gradio"),
            "GRADIO_ANALYTICS_ENABLED": "False", "HF_HUB_OFFLINE": "1",
        }))
        with patch("highlight_agent.agent.device_ui.panel", return_value=(None,) * 3), \
                patch("gradio.mount_gradio_app"):
            from highlight_agent import app as ui
        cls.enterClassContext(patch.object(ui, '_NATIVE_DESKTOP', False))
        cls.enterClassContext(patch.object(ui, '_WIN_WARM', False))
        cls.enterClassContext(patch.object(ui, 'native_ai_issue', return_value=None))
        cls.ui = ui
        cls.events = {f.name: f for f in ui.app.fns.values()}

    def setUp(self):
        from highlight_agent.advanced import scene_backend
        ui = self.ui
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.video = str(self.root / "source.mp4")
        Path(self.video).touch()
        self.enterContext(patch.object(ui, "RUNS_DIR", str(self.root)))
        self.enterContext(patch.object(ui, "_load_settings", return_value={"route": "d"}))
        self.save = self.enterContext(patch.object(ui, "_save_settings", return_value=True))
        self.probe = self.enterContext(patch.object(ui.T, "probe_video", return_value={"duration": 2, "fps": 25}))
        self.worker = ModuleType("highlight_agent.agent.wemm_runtime")
        self.worker.prefetch_wemm = Mock()
        self.worker.discard_wemm = Mock()
        self.worker.warm_session = Mock()
        self.enterContext(patch.dict(sys.modules, {self.worker.__name__: self.worker}))
        self.enterContext(patch.object(ui.accel, "_default", "cpu"))
        self.enterContext(patch.object(ui.accel, "inventory", side_effect=AssertionError("禁止检测设备")))
        self.real_analyze = scene_backend.analyze
        self.analyze = self.enterContext(patch.object(scene_backend, "analyze",
                                                      return_value={"edl": [], "warnings": []}))

    def test_upload_before_probe_and_user_inputs_only(self):
        ui = self.ui
        upload, switch = self.events["on_video_change"], self.events["_warm_route"]
        self.assertEqual(upload.inputs, [ui.video, ui.prep_state, ui.tl_state, ui.route, ui.local_model])
        self.assertEqual(switch.targets, [(ui.route._id, "input"), (ui.local_model._id, "input")])
        self.assertEqual(switch.inputs, [ui.route, ui.local_model, ui.tl_state])
        self.assertEqual(switch.concurrency_id, upload.concurrency_id)
        self.assertEqual(self.events["_select_route"].inputs, [ui.route, ui.route_mode])
        ui._restore_route()
        for state in (None, {}, {"tasks": []}, {"_source": {"expired": True}}):
            switch.fn("f", ui.WEMM, state)
        self.worker.prefetch_wemm.assert_not_called()
        order = Mock()
        order.attach_mock(self.worker.prefetch_wemm, "prefetch")
        order.attach_mock(self.probe, "probe")
        update, = upload.fn({"path": self.video}, None, None, "本地小模型", ui.WEMM)
        self.assertEqual(order.mock_calls, [call.prefetch(), call.probe(self.video)])
        state = update[ui.tl_state]
        self.worker.prefetch_wemm.reset_mock()
        for label, model in (("d", ui.WEMM), ("e", ui.WEMM), ("f", None), ("f", "其他")):
            switch.fn(label, model, state)
        self.assertEqual(self.worker.discard_wemm.call_count, 4)
        self.worker.prefetch_wemm.assert_not_called()
        switch.fn("F", ui.WEMM, state)
        self.worker.prefetch_wemm.assert_called_once_with()
        self.save.assert_not_called()
        self.worker.warm_session.assert_not_called()
        self.analyze.assert_not_called()

    def test_nonlocal_legacy_and_proxy_echo_do_not_prefetch(self):
        ui = self.ui
        with patch.object(ui, "_load_settings", return_value={"route": "f"}):
            for args in ((), ("d", ui.WEMM), ("f", None)):
                list(ui.on_video_change(self.video, None, None, *args))
        with patch.object(ui, "SCENE_LAB", False):
            list(ui.on_video_change(self.video, None, None, "f", ui.WEMM))
        list(ui.on_video_change(self.video, {"proxy": self.video}, None, "f", ui.WEMM))
        self.worker.prefetch_wemm.assert_not_called()

    def test_unavailable_prefetch_does_not_break_upload_clear_or_device_save(self):
        ui = self.ui
        self.worker.prefetch_wemm.side_effect = OSError
        self.worker.discard_wemm.side_effect = RuntimeError
        update, = ui.on_video_change(self.video, None, None, "f", ui.WEMM)
        self.assertEqual(update[ui.monitor], self.video)
        self.worker.prefetch_wemm.assert_called_once_with()
        reset, = ui.on_video_change(None, None, update[ui.tl_state], "f", ui.WEMM)
        self.assertIsNone(reset[ui.tl_state])
        self.assertTrue(ui._save_device("cpu"))
        self.save.assert_called_once_with({ui.device_ui.SETTING: "cpu"})
        unload = self.events["_discard_wemm"]
        self.assertIn((None, "unload"), unload.targets)
        unload.fn()
        self.assertEqual(self.worker.discard_wemm.call_args_list, [call(), call(), call()])

    def workspace(self):
        ui = self.ui
        clip = dict(idx=1, start=0, end=2, physical=dict(blur='低', motion='中', shake='低'))
        prepared = dict(video=self.video, stamp=ui.scene_ui._stamp(self.video),
                        task_id='task1', track_id='t2', seams=(), clips=[clip])
        track = ui.Track('t2', '剪辑', 'edit', ui.scene_ui.prep_edl(prepared)).to_dict()
        task = ui.Task('task1', '项目1', self.video, tracks=[ui._source_track(), track],
                       duration=2, fps=25, active_track='t2').to_dict()
        task['_scene_prep'] = prepared
        return dict(active_task="task1", tasks=[task], _source={"video": self.video})

    def run_click(self, state, label="f"):
        return self.ui.run_agent(self.video, label, 1, 3, 6, False, None, state,
                                 self.ui.WEMM, progress=None)

    @patch.dict(os.environ, HIGHLIGHT_DIAGNOSTICS='1')
    def test_consecutive_clicks_use_one_injected_client_but_distinct_jobs(self):
        ui = self.ui
        state = self.workspace()
        client = Mock(spec=["ask", "compare_pair"])
        leases = []

        @contextmanager
        def session(folder, cancel_event):
            leases.append((folder, cancel_event, ui.accel.selected(cancel_event)))
            try:
                yield client
            finally:
                leases.append("released")

        self.worker.warm_session.side_effect = session
        # 实际进入 scene_backend，确认注入后仍有两两比较，不另启冷实例。
        self.analyze.side_effect = self.real_analyze
        from itertools import cycle
        from highlight_agent.advanced import scene_highlight
        # 只替换媒体问答；由真实选片器产生、密封并复核零入选回执。
        replies = cycle(['{"概要":"湖面","事件":[["风景","白鹭起飞"]]}',
                         '{"开头":"湖面","后面":"水波"}',
                         '{"类别":"风景","事件号":0,"画面数":1,"主体可辨度":"良好","信息价值":"无","画面表现":"良好"}',
                         '{"1":["中等","良好"]}'])
        self.enterContext(patch('highlight_agent.advanced.scene_backend._invoke', side_effect=replies))
        with patch.object(scene_highlight, 'run_scene', wraps=scene_highlight.run_scene) as engine:
            for i in range(2):
                stream = self.run_click(state)
                next(stream)  # 本次点击已冻结路线、设备和发起轨。
                if not i:
                    ui.accel.select("auto")
                    ui._save_device("auto")
                    ui._warm_route("d", ui.WEMM, state)
                updates = list(stream)
                self.assertTrue(any("已保留原轨道" in u.get("log", "") for u in updates))
                self.assertIs(engine.call_args.kwargs["compare"].client, client)
                self.assertEqual(leases[-1], "released")
                folder, cancel, key = leases[-2]
                self.assertEqual(key, ("cpu", "auto")[i])
                self.assertTrue(cancel.is_set())
                kwargs = self.analyze.call_args.kwargs
                self.assertEqual(kwargs["run_dir"], folder)
                self.assertIs(kwargs["cancel_event"], cancel)
                self.assertIs(kwargs["runtime"], client)
                self.assertEqual(kwargs["mode"], "wemm")
                self.assertTrue((Path(folder) / "result.json").exists())
        self.assertNotEqual(leases[0][0], leases[2][0])
        self.assertIsNot(leases[0][1], leases[2][1])
        self.assertEqual(self.worker.warm_session.call_count, 2)
        self.assertEqual(engine.call_count, 2)

    def test_cloud_never_enters_session_and_old_runtime_still_works(self):
        for label in ("d", "e"):
            list(self.run_click(self.workspace(), label))
            self.assertEqual(self.analyze.call_args.kwargs["mode"], "cloud")
            self.assertNotIn("runtime", self.analyze.call_args.kwargs)
        self.worker.warm_session.assert_not_called()
        self.worker.warm_session.side_effect = ModuleNotFoundError("wemm_pool")
        list(self.run_click(self.workspace()))
        self.assertNotIn("runtime", self.analyze.call_args.kwargs)
        del self.worker.warm_session
        list(self.run_click(self.workspace()))
        self.assertEqual(self.analyze.call_args.kwargs["mode"], "wemm")
        self.assertNotIn("runtime", self.analyze.call_args.kwargs)
        self.assertEqual(self.analyze.call_count, 4)

    def test_no_analysis_if_track_changes_while_waiting_for_session(self):
        state = self.workspace()
        context = self.worker.warm_session.return_value = MagicMock()

        def enter():
            state["tasks"][0]["active_track"] = "t3"
            return Mock(spec=["compare_pair"])

        context.__enter__.side_effect = enter
        updates = list(self.run_click(state))
        self.analyze.assert_not_called()
        context.__exit__.assert_called_once()
        self.assertTrue(any("原轨道已变化" in u.get("log", "") for u in updates))

    def test_analysis_failure_releases_without_replay(self):
        context = self.worker.warm_session.return_value = MagicMock()
        context.__enter__.return_value = Mock(spec=["compare_pair"])
        self.analyze.side_effect = RuntimeError("no retry")
        updates = list(self.run_click(self.workspace()))
        self.analyze.assert_called_once()
        context.__exit__.assert_called_once()
        self.assertIs(context.__exit__.call_args.args[0], RuntimeError)
        self.assertTrue(any("分析失败" in u.get("log", "") for u in updates))


if __name__ == "__main__":
    unittest.main()
