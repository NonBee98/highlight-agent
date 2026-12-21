"""WeMM 逐片双问的两行 CUDA BF16 内核。由独立 worker 加载，不导入应用包。"""
from __future__ import annotations

import math
from pathlib import Path
import runpy
import sys
import time

if __package__:
    from .wemm_inputs import check_audio_budget, evidence_prompt
else:
    _inputs = runpy.run_path(str(Path(__file__).with_name('wemm_inputs.py')))
    check_audio_budget = _inputs['check_audio_budget']
    evidence_prompt = _inputs['evidence_prompt']


_FIELDS = frozenset('prompt video start end audio audio_only max_frames max_new_tokens peak_t'.split())


class _Invalid(RuntimeError):
    """只允许固定错误文案，不带请求、路径、处理器输出或生成内容。"""


def _eligible(rows):
    if type(rows) is not list or len(rows) != 2:
        raise _Invalid('本地 WeMM 批量请求必须为两条')
    for row in rows:
        if (type(row) is not dict or set(row) != _FIELDS or type(row['prompt']) is not str
                or not row['prompt'].strip() or len(row['prompt']) > 200000
                or type(row['audio']) is not bool or type(row['audio_only']) is not bool
                or type(row['max_frames']) is not int or not 1 <= row['max_frames'] <= 24
                or type(row['max_new_tokens']) is not int or not 1 <= row['max_new_tokens'] <= 2048):
            raise _Invalid('本地 WeMM 批量请求格式或长度无效')
        if (row['video'] is None or row['audio'] is not True or row['audio_only'] is not False
                or row['peak_t'] is not None or row['max_frames'] != 16 or row['max_new_tokens'] not in (192, 256)):
            return False
        if (type(row['video']) is not str or '://' in row['video'] or not Path(row['video']).is_absolute()
                or any(type(t) is not float or not math.isfinite(t) for t in (row['start'], row['end']))
                or not 0 <= row['start'] < row['end']):
            raise _Invalid('本地 WeMM 批量视频或时间范围无效')
    a, b = rows
    return (a['video'] == b['video'] and (a['start'], a['end']) != (b['start'], b['end'])
            and a['max_new_tokens'] == b['max_new_tokens'])


def _row(processor, cfg, req, media, slot):
    stats = {}
    started = time.monotonic()
    item = media(req, stats, cache=slot)
    stats.update(media_s=round(time.monotonic() - started, 6), mode=item['type'])
    audio = stats['has_audio']
    samples = stats.setdefault('decoded_samples', 0)
    pts = stats['pts']
    if (type(audio) is not bool or item['type'] != ('video_audio' if audio else 'video')
            or 'video' not in item or ('audio' in item) != audio
            or type(samples) is not int or samples < 0 or bool(samples) != audio
            or 'skip_reason' in stats or not 4 <= len(pts) <= req['max_frames'] or pts != sorted(set(pts))
            or not all(type(t) in (int, float) and req['start'] <= t < req['end'] for t in pts)):
        raise _Invalid('本地 WeMM 批量音视频或帧时间戳无效')

    # 每行独立展开时间戳和音视频占位；ZIP 解码值为 0..255，只做一次缩放。
    content = [item, {'type': 'text', 'text': evidence_prompt(req['prompt'], stats)}]
    inputs = processor.apply_chat_template(
        [{'role': 'user', 'content': content}], tokenize=True, return_dict=True,
        return_tensors='pt', add_generation_prompt=True, enable_thinking=False,
        videos_kwargs={'do_rescale': True, 'rescale_factor': 1 / 255.0},
    )
    expected = {'input_ids', 'attention_mask', 'pixel_values_videos', 'video_grid_thw'}
    if audio:
        expected.add('audio_feature')
    if set(inputs) != expected or len(inputs.media_metadata) != 1:
        raise _Invalid('本地 WeMM 批量输入模态无效')
    ids, mask = inputs['input_ids'], inputs['attention_mask']
    if len(ids.shape) != 2 or ids.shape[0] != 1 or not ids.shape[1] or mask.shape != ids.shape:
        raise _Invalid('本地 WeMM 批量输入形状无效')
    length = ids.shape[1]
    if length + req['max_new_tokens'] > min(16384, cfg.text_config.max_position_embeddings):
        raise _Invalid('本地 WeMM 单次上下文过长，请缩短提示词或预切片')
    active = mask[0].tolist()
    if active[-1] != 1 or not all(x in (0, 1) for x in active) or active != sorted(active):
        raise _Invalid('本地 WeMM 批量输入只允许左侧填充')

    meta = inputs.media_metadata[0]
    grid = meta['grid']
    t, h, w = grid
    merge = cfg.vision_config.spatial_merge_size
    pixels = inputs['pixel_values_videos']
    if (meta['sampled_frames'] != len(pts) or inputs['video_grid_thw'].tolist() != [grid]
            or not all(type(n) is int and n > 0 for n in grid) or h % merge or w % merge
            or pixels.shape[0] != math.prod(grid) or not pixels.numel()):
        raise _Invalid('本地 WeMM 批量视频帧数或网格无效')
    audio_tokens = meta['audio_tokens']
    if (type(audio_tokens) is not int or audio_tokens < 0 or bool(audio_tokens) != audio
            or audio and (not inputs['audio_feature'].numel() or inputs['audio_feature'].shape[0] != meta['segments'])):
        raise _Invalid('本地 WeMM 批量音频特征无效，拒绝静默降级')
    check_audio_budget(inputs, meta)

    # masked_scatter 只核对全批总数。逐行核对有效区和每个时间戳，防止跨行抵消。
    tokens = ids[0].tolist()
    video = cfg.video_token_id
    per_frame = (h // merge) * (w // merge)
    first = active.index(1)
    starts = [i for i in range(first, length - 1)
              if tokens[i] == cfg.vision_start_token_id and tokens[i + 1] == video]
    if (cfg.image_token_id in tokens or tokens.count(video) != t * per_frame
            or tokens.count(cfg.audio_token_id) != audio_tokens
            or any(x in (video, cfg.audio_token_id, cfg.vision_start_token_id) for x in tokens[:first])
            or len(starts) != t or any(tokens[i+1:i+1+per_frame] != [video] * per_frame for i in starts)):
        raise _Invalid('本地 WeMM 逐行音视频占位与特征不匹配')
    pixel_range = [pixels.min().item(), pixels.max().item()]
    if not all(math.isfinite(v) for v in pixel_range):
        raise _Invalid('本地 WeMM 批量视频像素无效')
    stats.update(input_tokens=length, audio_tokens=audio_tokens, grid=grid, pixel_range=pixel_range)
    return inputs, stats


def _collate(torch, rows, pad):
    width = max(row['input_ids'].shape[1] for row in rows)
    data = {}
    for key, fill in (('input_ids', pad), ('attention_mask', 0)):
        values = []
        for row in rows:
            value = row[key]
            gap = width - value.shape[1]
            if gap:
                value = torch.cat([value.new_full((1, gap), fill), value], dim=1)
            values.append(value)
        data[key] = torch.cat(values, dim=0)
    for key in ('pixel_values_videos', 'video_grid_thw', 'audio_feature'):
        parts = [row[key] for row in rows if key in row]
        if parts:
            data[key] = torch.cat(parts, dim=0)
    # 沿用原生 BatchFeature.to，整数 ID、mask、网格不转 BF16。
    return type(rows[0])(data=data)


def _workspace_bytes(cfg, batch, maximum):
    """按填充后宽度估算前向工作区；不能替代 worker 的逐字节分配器硬限。"""
    b, width = batch['input_ids'].shape
    c = cfg.text_config
    full = c.layer_types.count('full_attention')
    linear = c.layer_types.count('linear_attention')
    heads, k, v = c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
    # BF16 全注意力 KV（含一次拼接）、FP32 递归状态和分块 delta-rule 临时量。
    kv = 4 * b * (width + maximum) * (full + 1) * c.num_key_value_heads * c.head_dim
    state = 4 * b * linear * heads * k * v
    padded = b * ((width + 63) // 64) * 64
    delta = padded * heads * (4 * (4*k + 4*v + 4*64) + 2 * (2*k + 2*v))
    mlp = 2 * b * width * (3*c.intermediate_size + 4*c.hidden_size)
    sdpa = 0
    if sys.platform == 'win32' and full:
        # Windows 不能假定命中融合内核。预填充按 math SDPA 估算，逐层复用工作区；
        # 解码每步只有一个 query，增长的 KV 已在上面计入。
        q_heads = c.num_attention_heads
        scores = 4 * b * q_heads * width * width  # FP32 分数与 softmax 输出同时存活
        mask = 4 * b * width * width              # 跨头广播的加性遮罩
        # GQA 展开到查询头数后的 FP32 Q/K/V 和输出，另留 BF16 查询、门控和原始 K/V。
        qkvo = 4 * b * width * q_heads * c.head_dim * 4
        projections = 2 * b * width * (2 * q_heads + 2 * c.num_key_value_heads) * c.head_dim
        sdpa = 2 * scores + mask + qkvo + projections
    vision = 2 * batch['pixel_values_videos'].shape[0] * cfg.vision_config.hidden_size * 12
    audio = 0
    if 'audio_feature' in batch:
        a = cfg.audio_config
        audio = 2 * min(16, batch['audio_feature'].shape[0]) * a.max_source_positions * a.d_model * 12
    transfer = sum(x.numel() * x.element_size() for x in batch.values())
    return (128 << 20) + transfer + kv + state + max(delta, mlp, sdpa, vision, audio)


def _fits(budget, need):
    cuda = budget.cuda
    if sys.platform == 'win32':
        need += 64 << 20  # Windows 另留池分块取整及碎片余量。
    for attempt in range(2):
        limit = budget.limit
        if type(limit) is not int or type(budget.total) is not int or not 0 < limit < budget.total:
            raise _Invalid('本地 WeMM 批量显存预算无效')
        reserved, allocated = cuda.memory_reserved(0), cuda.memory_allocated(0)
        if type(reserved) is not int or type(allocated) is not int or not 0 <= allocated <= reserved <= limit:
            raise _Invalid('本地 WeMM 批量显存保留量无效')
        if need + reserved <= limit:
            return True
        if attempt or need + allocated > limit:
            return False
        # 不假定所有闲置块均可回收，释放后须按当时的整卡空闲量重新收紧预算。
        cuda.empty_cache()
        budget.begin()


def _generate(processor, model, batch, maximum, ends):
    batch = batch.to(device=model.device, dtype=model.dtype)
    width = batch['input_ids'].shape[1]
    # 原生 generate 建立本次动态 KV 和四轴位置，不跨请求传入任何生成状态。
    output = model.generate(**batch, max_new_tokens=maximum, do_sample=False, use_cache=True,
                            disable_compile=True, logits_to_keep=1)
    if output.ndim != 2 or output.shape[0] != 2 or not 0 < output.shape[1] - width <= maximum:
        raise _Invalid('本地 WeMM 批量生成长度或行数无效')
    results = []
    for row in output:
        ids = row[width:]
        # 与逐条生成一致，计入首个 EOS，不计等待另一行结束的尾部填充。
        n = next((i + 1 for i, token in enumerate(ids.tolist()) if token in ends), len(ids))
        text = processor.tokenizer.decode(ids[:n], skip_special_tokens=True)
        if type(text) is not str:
            raise _Invalid('本地 WeMM 批量解码结果无效')
        results.append((text, n))
    return results


def generate_two(torch, processor, model, budget, rows, media, cache):
    """两条独立的观察或匹配。仅不适用或传输前余量不足返回 None；所有故障终止任务。"""
    if str(model.device) != 'cuda:0' or model.dtype != torch.bfloat16:
        return None
    started = time.monotonic()
    stage = '准入'
    try:
        model.model.rope_deltas = None
        gen, cfg = model.generation_config, model.config
        if not _eligible(rows) or model.training or gen.num_beams not in (None, 1):
            return None
        pad = processor.tokenizer.pad_token_id
        if pad is None:
            pad = gen.pad_token_id
        eos = gen.eos_token_id
        ends = set(eos if isinstance(eos, (tuple, list)) else [eos])
        if (type(pad) is not int or pad < 0 or not ends or any(type(x) is not int or x < 0 for x in ends)
                or pad in (cfg.image_token_id, cfg.video_token_id, cfg.audio_token_id, cfg.vision_start_token_id)):
            return None

        # 与逐条 _media 共用任务字典。每槽仍由 _media 核对文件身份、区间和容量；
        # 单条请求的缓存键是元组，切回单条时按原逻辑失配并清空。任务结束由 worker 清空。
        if set(cache) != {0, 1}:
            cache.clear()
            cache.update({0: {}, 1: {}})
        maximum = rows[0]['max_new_tokens']
        with torch.inference_mode():
            stage = '媒体预处理'
            features, stats = zip(*(_row(processor, cfg, req, media, cache[i]) for i, req in enumerate(rows)))
            batch = _collate(torch, features, pad)
            del features
            stage = '显存预算核验'
            budget.begin()
            try:
                if not _fits(budget, _workspace_bytes(cfg, batch, maximum)):
                    return None
                stage = '生成或解码'
                answers = _generate(processor, model, batch, maximum, ends)
            finally:
                try:
                    metrics = budget.stats()
                except Exception:
                    raise _Invalid('本地 WeMM 批量显存峰值核验失败') from None
        # 两份审计记录均摊一次 worker 墙钟，不重复计算批耗时。
        elapsed = round((time.monotonic() - started) / 2, 6)
        result = []
        for i, (text, count) in enumerate(answers):
            stats[i].update(device=str(model.device), dtype=str(model.dtype), elapsed_s=elapsed,
                            output_tokens=count, batch_size=2, batch_index=i, **metrics)
            result.append({'text': text, 'stats': stats[i]})
        return result
    except _Invalid:
        raise
    except Exception as exc:
        if isinstance(exc, MemoryError) or any(s in str(exc).lower() for s in ('out of memory', 'allowed memory')):
            raise RuntimeError('本地 WeMM 批量内存或显存不足') from None
        raise RuntimeError(f'本地 WeMM 批量{stage}失败') from None
    finally:
        model.model.rope_deltas = None
