"""InternVL3.5 2B：双帧图只取 A/B logits，显式的切片评估请求才生成文本。"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import runpy
import sys
import time

_LOCK = Path('/mnt/e/cache/highlight_wemm/runtime/gpu.lock')
_MODEL = Path('/mnt/e/cache/highlight_roughcut/weights/internvl')
# OpenGVLab/InternVL3_5-2B-HF。只校验并暴露这些原生配置和唯一的权重文件。
_FILES = ('config.json', 'merges.txt', 'preprocessor_config.json', 'tokenizer.json',
          'tokenizer_config.json', 'video_preprocessor_config.json', 'vocab.json',
          'chat_template.jinja', 'generation_config.json', 'added_tokens.json',
          'processor_config.json', 'special_tokens_map.json')
_METADATA_SHA = '02df9d415be61ba8c19cf65768bf2f95778a08f09dbb702da355619865cab008'
_WEIGHTS_SHA = '9e09cca4a2aab6cb95f42c5c57f9f6907298851adec0c68a60519e03bf89ee40'
_WEIGHTS_SIZE = 4696790328
_LOCAL = dict(trust_remote_code=False, local_files_only=True, token=False)
_BLOCKED = ('triton', 'fla', 'causal_conv1d', 'kernels', 'flash_attn')
_CLIP_TOKENS = 320
_check_visible = runpy.run_path(str(Path(__file__).with_name('model_devices.py')))['check_visible']


def _isolate(parent):
    # -I 下不加项目或模型路径到 sys.path，也不导入 agent 的应用入口。
    _check_visible()
    shared = runpy.run_path(str(Path(__file__).with_name('wemm_worker.py')))
    shared['_isolate'](parent)
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise RuntimeError('必须以 -IBu 启动独立进程')
    for name in _BLOCKED:
        sys.modules[name] = None
    return shared['_Budget']


def _check_lease(fd):
    if not os.path.samestat(os.fstat(fd), _LOCK.stat()):
        raise RuntimeError('显卡锁文件不匹配')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _metadata(dest):
    if _MODEL.resolve(strict=True) != _MODEL:
        raise RuntimeError('模型目录不允许重定向')
    dest.mkdir()
    digest = hashlib.sha256()
    for name in sorted(_FILES):
        path = _MODEL / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 << 20:
            raise RuntimeError(f'模型配置文件无效：{name}')
        data = path.read_bytes()
        digest.update(name.encode() + b'\0' + hashlib.sha256(data).digest())
        (dest / name).write_bytes(data)
    if digest.hexdigest() != _METADATA_SHA:
        raise RuntimeError('模型配置或分词器 SHA256 校验失败')


def _stage_weights(dest, stack):
    path = _MODEL / 'model.safetensors'
    if path.is_symlink() or not path.is_file() or path.stat().st_size != _WEIGHTS_SIZE:
        raise RuntimeError('缺少或损坏 model.safetensors')
    # HF 仅从已封存且校验通过的同一份 RAM 快照读取，不再打开磁盘上的源权重。
    fd = os.memfd_create('internvl', os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    snapshot = stack.enter_context(os.fdopen(fd, 'wb'))
    digest = hashlib.sha256()
    with path.open('rb') as source:
        while block := source.read(4 << 20):
            digest.update(block)
            snapshot.write(block)
    snapshot.flush()
    if digest.hexdigest() != _WEIGHTS_SHA:
        raise RuntimeError('model.safetensors SHA256 校验失败')
    fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW |
                fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
    (dest / path.name).symlink_to(f'/proc/self/fd/{fd}')


def _label_ids(tokenizer):
    ids = []
    for label in ('A', 'B'):
        tokens = tokenizer.encode(label, add_special_tokens=False)
        if (len(tokens) != 1 or type(tokens[0]) is not int or not 0 <= tokens[0] < len(tokenizer)
                or tokens[0] in tokenizer.all_special_ids or tokens[0] in ids
                or tokenizer.decode(tokens, clean_up_tokenization_spaces=False) != label):
            raise RuntimeError('A/B 必须是两个不同且有效的单 token')
        ids.append(tokens[0])
    return ids


def _processor(dest):
    from transformers import AutoProcessor, InternVLProcessor
    processor = AutoProcessor.from_pretrained(str(dest), **_LOCAL)
    if type(processor) is not InternVLProcessor:
        raise RuntimeError('不是原生 InternVL 处理器')
    return processor, _label_ids(processor.tokenizer)


def _load(budget_cls):
    dest = Path.cwd() / 'native'
    _metadata(dest)
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as pool:
        staged = pool.submit(_stage_weights, dest, stack)
        import torch
        _check_visible(torch.cuda)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError('需要可用的 CUDA 和原生 BF16 支持')
        from transformers import InternVLForConditionalGeneration
        processor, labels = _processor(dest)
        staged.result()
        # 唯一 BF16 权重文件约 4.37 GiB，另留单图工作区，不沿用 WeMM 的模型下限。
        budget = budget_cls(torch.cuda, minimum=5 << 30)
        budget.begin()
        model = InternVLForConditionalGeneration.from_pretrained(
            str(dest), **_LOCAL, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
            attn_implementation='sdpa', use_safetensors=True,
        ).eval()
        if (type(model) is not InternVLForConditionalGeneration or model.config.model_type != 'internvl'
                or model.dtype != torch.bfloat16 or model.device.type != 'cuda'
                or model.config._attn_implementation != 'sdpa'):
            raise RuntimeError('必须使用原生 InternVL CUDA BF16 SDPA 模型')
        torch.cuda.synchronize(0)
    return torch, processor, model, labels, budget


def _inputs(processor, png, prompt):
    from PIL import Image
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32768:
        raise ValueError('评分提示词无效')
    with Image.open(io.BytesIO(png), formats=['PNG']) as im:
        if im.width * im.height > 16_777_216 or im.is_animated:
            raise ValueError('只接受单张 PNG 图')
        image = im.convert('RGB')
    messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image},
                                             {'type': 'text', 'text': prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    inputs = processor(images=[image], text=text, return_tensors='pt')
    if ('pixel_values' not in inputs or not inputs.pixel_values.numel() or inputs.input_ids.shape[0] != 1
            or not 0 < inputs.input_ids.shape[1] <= 16384
            or any(k in inputs for k in ('pixel_values_videos', 'video_grid_thw', 'audio_feature'))):
        raise RuntimeError('图片处理结果无效')
    return inputs


def _score(loaded, request):
    if not isinstance(request, dict) or set(request) != {'png', 'prompt'}:
        raise ValueError('请求只允许 PNG 和提示词')
    torch, processor, model, labels, budget = loaded
    with torch.inference_mode():
        inputs = _inputs(processor, base64.b64decode(request['png'], validate=True), request['prompt'])
        budget.begin()
        inputs = inputs.to(device=model.device, dtype=model.dtype)
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
        a, b = logits[0, -1, labels].float().tolist()
        score = a - b
        if not math.isfinite(score):
            raise RuntimeError('模型返回非有限分数')
    return {'score': score, 'stats': budget.stats()}


def _choice_tokens(tokenizer, choices, length):
    """按完整的生成前缀约束下一 token；一个词也可能是另一词的前缀。"""
    eos = tokenizer.eos_token_id
    special = set(tokenizer.all_special_ids)
    if type(eos) is not int or not 0 <= eos < len(tokenizer) or eos not in special:
        raise RuntimeError('切片评估结束标记无效')
    paths, following = {}, {}
    for word in choices:
        ids = tokenizer.encode(word, add_special_tokens=False)
        if (not 0 < len(ids) < _CLIP_TOKENS
                or any(type(i) is not int or not 0 <= i < len(tokenizer) or i in special for i in ids)
                or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != word):
            raise RuntimeError('切片评估选项分词无效')
        path = (*ids, eos)
        if path in paths:
            raise RuntimeError('切片评估选项分词冲突')
        paths[path] = word
        for pos, token in enumerate(path):
            following.setdefault(path[:pos], set()).add(token)

    def allowed(batch_id, sequence):
        prefix = tuple(sequence[length:].tolist())
        if batch_id != 0 or len(sequence) < length or prefix not in following:
            raise RuntimeError('切片评估生成前缀无效')
        return sorted(following[prefix])

    return dict(prefix_allowed_tokens_fn=allowed, eos_token_id=eos, max_new_tokens=max(map(len, paths))), paths


def _describe_clip(loaded, request):
    if (not isinstance(request, dict) or set(request) - {'choices'} != {'op', 'png', 'prompt'}
            or request['op'] != 'describe_clip' or not isinstance(request['png'], str)
            or len(request['png']) > 12 << 20 or not isinstance(request['prompt'], str)
            or len(request['prompt']) > 4096):
        raise ValueError('切片评估请求无效')
    choices = request.get('choices')
    if 'choices' in request and (not isinstance(choices, list) or not 2 <= len(choices) <= 10
            or any(type(w) is not str or not re.fullmatch(r'[\u4e00-\u9fff]{1,16}', w) for w in choices)
            or len(set(choices)) != len(choices)):
        raise ValueError('切片评估选项无效')
    torch, processor, model, _, budget = loaded
    with torch.inference_mode():
        inputs = _inputs(processor, base64.b64decode(request['png'], validate=True), request['prompt'])
        length = inputs.input_ids.shape[1]
        if length + _CLIP_TOKENS > 16384:
            raise ValueError('切片评估上下文过长')
        params = dict(max_new_tokens=_CLIP_TOKENS)
        if choices:
            params, paths = _choice_tokens(processor.tokenizer, choices, length)
        budget.begin()
        inputs = inputs.to(device=model.device, dtype=model.dtype)
        output = model.generate(**inputs, **params, do_sample=False, use_cache=True, disable_compile=True)
        ids = output[0, length:]
        if not 0 < len(ids) <= params['max_new_tokens']:
            raise RuntimeError('切片评估输出长度无效')
        text = processor.tokenizer.decode(ids, skip_special_tokens=True)
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError('未生成切片评估文本')
        if choices and paths.get(tuple(ids.tolist())) != text:
            raise RuntimeError('切片评估未生成完整的指定选项')
    return {'text': text, 'stats': budget.stats()}


def _main():
    pipe = os.fdopen(os.dup(1), 'w', encoding='utf-8', buffering=1)
    os.dup2(2, 1)

    def send(payload):
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False), file=pipe, flush=True)

    stage = '加载模型'
    try:
        started = time.monotonic()
        parent, lease = sys.argv[1:]
        budget_cls = _isolate(int(parent))
        _check_lease(int(lease))  # 锁验证之前不导入 torch、不创建线程、不接触权重。
        loaded = _load(budget_cls)
        torch, _, model, labels, budget = loaded
        send({'ready': dict(pid=os.getpid(), gpu=torch.cuda.get_device_name(0), dtype=str(model.dtype),
                            attention=model.config._attn_implementation, label_ids=labels,
                            load_s=round(time.monotonic() - started, 3), **budget.stats())})
        for line in sys.stdin:
            stage = '评分'
            request = json.loads(line)
            if isinstance(request, dict) and request.get('op') == 'describe_clip':
                stage = '切片评估'
                send(_describe_clip(loaded, request))
            else:
                send(_score(loaded, request))
    except Exception as exc:
        # 生成接口的异常可能带有原文或解码内容，不将其传回应用。
        error = f'本地 InternVL3.5 2B {stage}失败：{type(exc).__name__}'
        if stage != '切片评估':
            # 共享隔离和显存保护的异常中含有原模型名，不向本任务传递。
            error += '：' + str(exc).replace('本地 WeMM ', '').replace('WeMM ', '')[:500]
        send({'error': error})
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(_main())
