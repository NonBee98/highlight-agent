"""单片段视觉评估的传输边界。分数和描述的语义由调用方验证。"""
import io
import re
import threading


def check_clip_input(png, prompt):
    """在排队、启动模型之前拒绝路径、过大输入和损坏的拼图。"""
    check_clip_prompt(prompt)
    _check_png(png)


def check_clip_prompt(prompt):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096:
        raise ValueError('切片评估提示词为空或过长')


def check_clip_session(png, evaluate):
    if not callable(evaluate):
        raise ValueError('切片评估需要有效的评估函数')
    _check_png(png)


def _check_png(png):
    if (not isinstance(png, bytes) or len(png) > 8 << 20
            or not png.endswith(b'\0\0\0\0IEND\xaeB`\x82')):
        raise ValueError('切片评估只接受小型 PNG 拼图')
    from PIL import Image
    try:
        with Image.open(io.BytesIO(png), formats=['PNG']) as image:
            if image.width * image.height > 4 << 20 or image.is_animated:
                raise ValueError
            image.verify()
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError):
        raise ValueError('切片评估需要一张有效的小型 PNG 拼图') from None


def clip_text(text) -> str:
    if not isinstance(text, str) or not text.strip() or len(text) > 16384:
        raise RuntimeError('本地模型未返回有效的切片评估文本')
    return text


def evaluate_clip(evaluate, generate, check):
    """只在当前同步回调中开放问答；每次生成独立校验，不积累对话历史。"""
    owner = threading.current_thread()
    remaining = 12

    def ask(prompt, *, choices=None) -> str:
        nonlocal remaining
        if owner is not threading.current_thread():
            raise RuntimeError('切片评估只能在当前会话中串行提问')
        check()
        if not remaining:
            raise RuntimeError('切片评估最多提问 12 次')
        check_clip_prompt(prompt)
        if choices is not None and type(choices) is not tuple:
            raise ValueError('切片评估选项应为元组')
        if choices and (not 2 <= len(choices) <= 10
                        or any(type(w) is not str or not re.fullmatch(r'[\u4e00-\u9fff]{1,16}', w) for w in choices)
                        or len(set(choices)) != len(choices)):
            raise ValueError('切片评估需要不重复的中文选项')
        remaining -= 1
        text = generate(prompt, choices)
        check()
        if choices and text not in choices:
            raise RuntimeError('切片评估未返回指定选项')
        return text

    try:
        check()
        result = evaluate(ask)
        check()
        return result
    finally:
        # 即使调用方保留了 ask，也不能跨片复用或继续持有传输对象。
        owner = generate = check = None
