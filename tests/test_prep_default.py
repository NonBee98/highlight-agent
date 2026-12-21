"""预处理首屏回归：不构建 Gradio 页面，不读写真实设置或加载模型。"""
import ast
from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


def _prep_source():
    # app 导入时会构建整页。只取安装包中的初始化代码和实际下拉框声明。
    package = find_spec("highlight_agent")
    if package is None or not package.submodule_search_locations:
        raise ImportError("请先安装 highlight_agent")
    app = Path(package.submodule_search_locations[0]) / "app.py"
    tree = ast.parse(app.read_text(encoding="utf-8"))
    start = next(i for i, node in enumerate(tree.body)
                 if isinstance(node, ast.FunctionDef) and node.name == "_smart_cut_available")
    end = next(i for i, node in enumerate(tree.body)
               if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "_INITIAL_PREP")
    dropdown = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                    and ast.unparse(node.targets[0]) == "p_strategy")
    return "\n".join(ast.unparse(node) for node in [*tree.body[start:end + 1], dropdown])


class PrepDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = _prep_source()

    def initial(self, installed, **settings):
        gr = Mock()
        scope = {"_UI_SETTINGS": settings, "gr": gr}
        with patch("importlib.util.find_spec", side_effect=lambda name: object() if name in installed else None):
            exec(self.source, scope)
        state = scope["_INITIAL_PREP"]
        args, kwargs = gr.Dropdown.call_args
        labels = {value: label for label, value in args[0]}
        self.assertEqual(args[0], [("智能镜头切" if set(installed) == {"torch", "transnetv2_pytorch"}
                                    else "智能镜头切（缺依赖）", "smart_cut"),
                                   ("按场景变换切", "scene_cut"), ("按关键帧切", "keyframe_cut"),
                                   ("运动分析切", "motion_cut")])
        self.assertEqual(kwargs["value"], state["strategy"])
        self.assertEqual(state["scene_visible"], state["strategy"] == "scene_cut")
        self.assertEqual(state["smart_visible"], state["strategy"] == "smart_cut")
        return state, labels

    def test_missing_or_invalid_preference(self):
        for installed, expected in [((), "scene_cut"), (("torch",), "scene_cut"),
                                    (("transnetv2_pytorch",), "scene_cut"),
                                    (("torch", "transnetv2_pytorch"), "smart_cut")]:
            for settings in [{}] + [{"p_strategy": v} for v in (None, "", "unknown", [], {}, 1)]:
                with self.subTest(installed=installed, settings=settings):
                    state, _ = self.initial(installed, **settings)
                    self.assertEqual(state["strategy"], expected)
                    self.assertEqual(state["description"], "重跑会替换当前剪辑轨的全部切片。")

    def test_saved_preference_takes_priority(self):
        for installed in ((), ("torch", "transnetv2_pytorch")):
            for strategy in ("smart_cut", "scene_cut", "keyframe_cut", "motion_cut"):
                with self.subTest(installed=installed, strategy=strategy):
                    state, labels = self.initial(installed, p_strategy=strategy)
                    self.assertEqual(state["strategy"], strategy)
                    if not installed and strategy == "smart_cut":
                        self.assertIn("缺依赖", labels[strategy])
                        self.assertIn("缺少", state["description"])
                        self.assertIn("重跑会替换当前剪辑轨的全部切片。", state["description"])
                        for hint in ("torch", "transnetv2_pytorch", "重启", "按场景变换切"):
                            self.assertIn(hint, state["description"])
                    else:
                        self.assertNotIn("缺依赖", labels[strategy])
                        self.assertEqual(state["description"], "重跑会替换当前剪辑轨的全部切片。")


if __name__ == "__main__":
    unittest.main()
