"""用真实 Gradio 组件和回调测试预处理目标；不挂服务、不检测设备、不跑视频。"""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch


class TargetSettingsTest(unittest.TestCase):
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
        cls.ui = ui
        cls.events = {f.name: f for f in ui.app.fns.values()}

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(self.ui, "_SETTINGS_FILE", self.root / "settings.json"))
        self.enterContext(patch.object(self.ui, "RUNS_DIR", str(self.root)))

    def test_control_and_bindings(self):
        ui = self.ui
        count = ui.prep_target_clips
        self.assertEqual((count.elem_id, count.label), ("target_clips", "目标切片数"))
        self.assertEqual((count.value, count.minimum, count.maximum, count.step, count.precision),
                         (0, 0, 9999, 1, 0))
        self.assertTrue(ui.merge_threshold.interactive)
        self.assertIn(count, self.events["_restore_route"].outputs)
        change = self.events["_select_prep_target"]
        self.assertEqual(change.targets, [(count._id, "input")])
        self.assertEqual(change.outputs, [ui.merge_threshold])
        prep = self.events["run_preprocess"].inputs
        advanced = self.events["run_agent"].inputs
        self.assertEqual(prep[-4:], [ui.merge_threshold, ui.merge_encoder, count, ui.merge_enabled])
        self.assertNotIn(ui.merge_enabled, advanced)
        self.assertNotIn(count, advanced)
        for component in (ui.target_clips, ui.auto_clips):
            self.assertNotIn(component, prep)
            self.assertIn(component, advanced)

    def test_save_restore_and_switch_back_to_threshold(self):
        ui = self.ui
        old = {"target_clips": 6, "auto_clips": True, "merge_threshold": 0}
        self.assertTrue(ui._save_settings(old))
        old['merge_thresholds'] = {'viclip': 0, 'mobilenet': .991}
        self.assertEqual(ui._restore_route()[ui.prep_target_clips]["value"], 0)
        self.assertEqual(ui._load_settings(), old)
        for value in (1, 9999, 17.0, 0):
            with self.subTest(value=value):
                update = self.events["_select_prep_target"].fn(value)
                self.assertEqual(update["interactive"], value == 0)
                self.assertNotIn("value", update)
                ui._select_prep_target(None)  # 输入时短暂清空
                saved = ui._load_settings()
                self.assertEqual(saved, dict(old, prep_target_clips=value))
                self.assertIs(type(saved["prep_target_clips"]), int)
                view = self.events["_restore_route"].fn()
                self.assertEqual(view[ui.prep_target_clips]["value"], value)
                self.assertEqual(view[ui.merge_threshold]["interactive"], value == 0)
                self.assertEqual(view[ui.merge_threshold]["value"], 0)
                self.assertEqual(view[ui.target_clips]["value"], 6)
                self.assertIs(view[ui.auto_clips]["value"], True)

    def test_advanced_goals_restore_and_toggle_independently(self):
        ui = self.ui
        self.assertTrue(ui.d_box.visible)
        self.assertNotIn("manual-only", ui.d_box.elem_classes)
        self.assertEqual((ui.target_clips.minimum, ui.target_clips.maximum, ui.target_clips.step), (1, 8, 1))
        self.assertEqual((ui.target_duration.minimum, ui.target_duration.maximum, ui.target_duration.step), (10, 60, 1))
        self.assertTrue(ui.auto_clips.value and ui.auto_duration.value)
        self.assertFalse(ui.target_clips.interactive or ui.target_duration.interactive)
        saved = dict(prep_target_clips=28, target_clips=1, target_duration=17, auto=False, route="E")
        self.assertTrue(ui._save_settings(saved))
        for checkbox, slider, name in ((ui.auto_clips, ui.target_clips, "target_clips"),
                                       (ui.auto_duration, ui.target_duration, "target_duration")):
            listener, = [f for f in ui.app.fns.values() if (checkbox._id, "input") in f.targets]
            self.assertEqual((listener.inputs, listener.outputs), ([checkbox], [slider]))
            self.assertEqual(listener.api_visibility, "private")
            for value in (False, True, False):
                update = listener.fn(value)
                self.assertEqual(update["interactive"], not value)
                self.assertNotIn("value", update)
                saved[checkbox.elem_id] = value
                view = ui._restore_route()
                self.assertIs(view[checkbox]["value"], value)
                self.assertIs(view[slider]["interactive"], not value)
                self.assertEqual(view[slider]["value"], saved[name])
                self.assertEqual(ui._load_settings(), saved)
                self.assertTrue(view[ui.d_box]["visible"])
                for automatic in (True, False):
                    changed = ui._select_route("LLM Agent", automatic, ("LLM Agent", not automatic))
                    self.assertTrue(changed[ui.d_box]["visible"])
                    self.assertTrue(set((ui.target_clips, ui.target_duration, ui.auto_clips,
                                         ui.auto_duration)).isdisjoint(changed))
                self.assertEqual(ui._load_settings(), saved)

    def test_invalid_goals_do_not_destroy_last_manual_values(self):
        ui = self.ui
        saved = dict(target_clips=1, target_duration=53, auto_clips="false", auto_duration=0)
        self.assertTrue(ui._save_settings(saved))
        for name, bad in (("target_clips", [True, 0, 9, None, 1.2]),
                          ("target_duration", [False, 9, 61, None, 10.5])):
            for value in bad:
                ui._save_manual(name, value)
        self.assertEqual(ui._load_settings(), saved)
        view = ui._restore_route()
        self.assertTrue(view[ui.auto_clips]["value"] and view[ui.auto_duration]["value"])
        self.assertEqual(view[ui.target_clips]["value"], 1)
        self.assertEqual(view[ui.target_duration]["value"], 53)

    def test_damaged_preferences_and_invalid_submission(self):
        ui = self.ui
        for value in (None, True, False, -1, 10000, 1.5, "9", [], {}, float("nan"), float("inf")):
            with self.subTest(value=value):
                self.assertEqual(ui._saved_prep_target({"prep_target_clips": value}), 0)
                with patch.object(ui, "_job_stream") as stream:
                    result = list(ui.run_preprocess(*([None] * 14), target_clips=value))
                    self.assertIn("目标切片数", result[0]["p_log"])
                    stream.assert_not_called()

    def test_legacy_positional_progress(self):
        ui = self.ui
        extras = [0.25, 0.8, "viclip"]
        for i in range(len(extras) + 1):
            with self.subTest(i=i), patch.object(ui, "_job_stream", return_value=()) as stream:
                progress = Mock()
                list(ui.run_preprocess(*([None] * 15), *extras[:i], progress))
                self.assertIs(stream.call_args.kwargs["progress"], progress)
                self.assertEqual(stream.call_args.args[-1], 0)

        # 旧版还能在目标数之后传 progress、request，不能误作开关。
        with patch.object(ui, "_job_stream", return_value=()) as stream:
            progress, request = Mock(), ui.gr.Request(session_hash="page")
            list(ui.run_preprocess(*([None] * 15), *extras, 8, progress, request))
            self.assertIs(stream.call_args.kwargs["progress"], progress)
            self.assertIs(stream.call_args.kwargs["request"], request)
            self.assertEqual(stream.call_args.args[-2:], ("viclip", 8))

    def test_switch_at_click_and_legacy_none(self):
        ui = self.ui
        with patch.object(ui, "_job_stream", return_value=()) as stream:
            for encoder, enabled, expected in [("none", True, "none"), ("viclip", False, "none"),
                                               ("mobilenet", False, "none"), ("mobilenet", True, "mobilenet")]:
                with self.subTest(encoder=encoder, enabled=enabled):
                    stream.reset_mock()
                    args = [None] * 15
                    args[4:6] = [3., 10.]
                    list(ui.run_preprocess(*args, merge_enabled=enabled, merge_encoder=encoder,
                                           target_clips=9, merge_threshold=.81))
                    stream.assert_called_once()
                    snapshot = stream.call_args.args[4:]
                    self.assertEqual(snapshot[4:6], (0. if expected == "none" else 3., 10.))
                    self.assertEqual(snapshot[-3:], (.81, expected, 0 if expected == "none" else 9))
            stream.reset_mock()
            for invalid in ("bad", []):
                error, = ui.run_preprocess(*([None] * 14), merge_enabled=True, merge_encoder=invalid)
                self.assertIn("合并模型无效", error["p_log"])
            stream.assert_not_called()

    def test_click_to_backend_and_log(self):
        ui = self.ui
        # 所有策略共享同一参数测试；没有 TransNet 的原生平台另验拒绝路径。
        self.enterContext(patch.object(ui, "_SMART_CUT_AVAILABLE", True))
        click = self.events["run_preprocess"]
        video = str(self.root / "video.mp4")
        task = {"id": "task", "video_path": video, "active_track": 1,
                "tracks": [{"id": 1, "kind": "source", "clips": []}]}
        state = {"active_task": "task", "tasks": [task]}
        self.enterContext(patch.object(ui.accel, "bind"))
        self.enterContext(patch.object(ui.device_ui, "check_device"))
        self.enterContext(patch.object(ui.device_ui, "usage", return_value=""))
        self.enterContext(patch.object(ui.scene_ui, "measure_final", return_value={}))
        self.enterContext(patch.object(ui, "send_to_editing", return_value={ui.tl_state: state}))
        for strategy, count, actual, reason in [
            ("scene_cut", 0, 4, ""), ("keyframe_cut", 3, 3, ""),
            ("smart_cut", 1, 2, "受删减接缝和片长限制"), ("motion_cut", 9999, 6, "可用切片不足"),
        ]:
            merge = dict(before=6, after=actual, visual=actual < 6, elapsed_ms=1)
            if count:  # 兼容没有目标字段的旧统计
                merge.update(target_clips=count, target_note=reason)
            stats = dict(merge=merge, n_segments=actual, strategy_label=strategy, proxy=str(self.root),
                         removed_sec=dict(black=0, freeze=0, blur=0), removed_total=0,
                         orig_duration=12, clean_duration=12, avg_clip_len=12 / actual,
                         mapping_path=None, segments_path=None, clips_path=None)
            if strategy == "smart_cut":  # 同一原因还出现在总警告里时不重复打印。
                stats["note"] = merge["target_note"] = f"目标 {count} 段，实际 {actual} 段：{reason}"

            def backend(video, **kwargs):
                stage = "视觉合并" if merge["visual"] else "片长校验"
                if count and not reason:
                    stage += f"（目标 {count} 段）"
                kwargs["progress"](.95, f"{stage}完成：6 → {actual} 段")
                return stats

            overrides = {ui.video: video, ui.tl_state: state, ui.p_strategy: strategy,
                         ui.merge_threshold: 0.87, ui.merge_encoder: "viclip", ui.prep_target_clips: count}
            args = [overrides.get(c, c.value) for c in click.inputs]
            with self.subTest(strategy=strategy), patch.object(ui, "preprocess_video", side_effect=backend) as prep:
                progress = Mock()
                updates = list(click.fn(*args, progress))
                prep.assert_called_once()
                kwargs = prep.call_args.kwargs
                self.assertEqual(kwargs["strategy"], strategy)
                self.assertEqual(kwargs["target_clips"], count)
                self.assertEqual(kwargs["merge_threshold"], 0.87)
                self.assertEqual(kwargs["merge_encoder"], "viclip")
                progress.assert_called_with(1.0, "预处理完成")
                stage = "视觉合并完成" if merge["visual"] else "片长校验完成"
                self.assertTrue(any(stage in u.get(ui.log_all, "") for u in updates))
                log = next(u[ui.log_all] for u in updates if u.get(ui.p_state))
                self.assertIn(f"最终 {actual} 段", log)
                if count:
                    self.assertEqual(log.count(f"目标 {count} 段"), 1)
                else:
                    self.assertNotIn("目标", log)
                if reason:
                    self.assertEqual(log.count(reason), 1)

    def test_native_missing_smart_cut_does_not_change_strategy(self):
        ui = self.ui
        with patch.object(ui, "_SMART_CUT_AVAILABLE", False), patch.object(ui, "_NATIVE_DESKTOP", True), \
                patch.object(ui, "preprocess_video") as preprocess:
            updates = list(ui.run_preprocess("fixture.mp4", "smart_cut", .7, .5, 1., 0.,
                                             True, .1, True, 1.5, True, .15, False, .5,
                                             target_clips=5, progress=None))
            self.assertIn("缺少可选依赖", updates[0]["p_log"])
            preprocess.assert_not_called()


if __name__ == "__main__":
    unittest.main()
