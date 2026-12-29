"""A pinned local PEFT adapter. Only the isolated worker imports PyTorch."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import time
from typing import NamedTuple


class LoRAError(RuntimeError):
    """Only constant, user-safe error messages are allowed across the worker boundary."""


class Selection(NamedTuple):
    path: str
    sha256: str


_CONFIG = 'adapter_config.json'
_LIMIT = 256 * 1024 * 1024
_MAX_CONFIG = 64 * 1024
_FILES = ('wemm-lora.json', 'wemm-lora.safetensors')
_ENV = 'HIGHLIGHT_WEMM_LORA_SHA256'
_CHANGED = 'LoRA 文件已移动或内容已更改，请重新选择或卸载。'
_INVALID = 'LoRA 权重无效，请检查 safetensors 文件和配套配置。'
_UNSUPPORTED = '请选择适用于 WeMM-Video-2B 的标准线性 LoRA。'
_FAILED = 'WeMM 无法合并 LoRA，请检查文件或卸载后重试。'
_PREFIX = 'base_model.model.'
_ATTENTION = r'self_attn\.[qkvo]_proj|linear_attn\.(?:in_proj_qkv|out_proj)'
_MLP = r'mlp\.(?:up_proj|down_proj|gate_proj)'
_Z = r'linear_attn\.in_proj_z'
_MERGER = r'model\.visual\.merger\.linear_fc[12]'


def _linear_shapes():
    """Unshared projections in the pinned WeMM-Video-2B architecture, (out, in)."""
    shapes = {'model.visual.merger.linear_fc1': (4096, 4096),
              'model.visual.merger.linear_fc2': (2048, 4096), 'model.audio.audio_proj': (2048, 4104)}
    for i in range(24):
        layer = f'model.language_model.layers.{i}.'
        for proj in ('gate_proj', 'up_proj', 'down_proj'):
            shapes[layer + 'mlp.' + proj] = (2048, 6144) if proj == 'down_proj' else (6144, 2048)
        if (i + 1) % 4:
            for key, size in (('in_proj_qkv', 6144), ('in_proj_z', 2048), ('out_proj', 2048),
                              ('in_proj_a', 16), ('in_proj_b', 16)):
                shapes[layer + 'linear_attn.' + key] = (size, 2048)
        else:
            for key, size in zip('qkvo', (4096, 512, 512, 2048)):
                shapes[layer + 'self_attn.' + key + '_proj'] = (size, 2048)
        block = f'model.visual.blocks.{i}.'
        shapes[block + 'attn.qkv'] = (3072, 1024)
        shapes[block + 'attn.proj'] = (1024, 1024)
        shapes[block + 'mlp.linear_fc1'] = (4096, 1024)
        shapes[block + 'mlp.linear_fc2'] = (1024, 4096)
    for i in range(32):
        layer = f'model.audio.layers.{i}.'
        shapes[layer + 'fc1'] = (5120, 1280)
        shapes[layer + 'fc2'] = (1280, 5120)
        for key in ('q_proj', 'k_proj', 'v_proj', 'out_proj'):
            shapes[layer + 'self_attn.' + key] = (1280, 1280)
    return shapes


_SHAPES = _linear_shapes()


def _unique(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise LoRAError(_INVALID)
    return result


def _object(raw):
    obj = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique,
                     parse_constant=lambda _: _bad_number())
    if not isinstance(obj, dict):
        raise LoRAError(_INVALID)
    return obj


def _bad_number():
    raise LoRAError(_INVALID)


def _suffix(name, key):
    return name == key or name.endswith('.' + key)


def _literal(key):
    return type(key) is str and len(key) <= 256 and re.fullmatch(r'[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*', key)


def _targets(config, names):
    requested = config.get('target_modules')
    if isinstance(requested, list) and 0 < len(requested) <= len(_SHAPES) and all(map(_literal, requested)):
        # A PEFT list is suffix based. A user may have trained just selected layers.
        if (all(any(_suffix(n, k) for k in requested) for n in names)
                and all(any(_suffix(n, k) for n in names) for k in requested)):
            return
    elif type(requested) is str:
        # Never evaluate regular expressions supplied by a file. Only match our fixed export layouts.
        for parts in ((_ATTENTION,), (_MLP,), (_ATTENTION, _MLP), (_ATTENTION, _Z),
                      (_ATTENTION, _MLP, _Z)):
            language = r'model\.language_model\.layers\.\d+\.(?:' + '|'.join(parts) + ')'
            for known in (language, language + '|' + _MERGER):
                if requested == known and names == {n for n in _SHAPES if re.fullmatch(known, n)}:
                    return
        if _literal(requested) and names == {requested}:
            return
    raise LoRAError(_UNSUPPORTED)


def _check_config(config):
    base = config.get('base_model_name_or_path')
    if (type(base) is not str or base.replace('\\', '/').rstrip('/').split('/')[-1].lower() != 'wemm-video-2b'
            or config.get('peft_type') != 'LORA' or config.get('bias', 'none') != 'none'
            or type(config.get('use_rslora', False)) is not bool
            or config.get('revision') not in (None, 'main', 'f569414674a7452f60352c2981ee68f7c548e7f8')
            or config.get('init_lora_weights', True) not in (True, False, 'gaussian')
            or any(config.get(k) for k in (
                'fan_in_fan_out', 'lora_bias', 'use_dora', 'use_qalora', 'modules_to_save', 'layer_replication',
                'alora_invocation_tokens', 'target_parameters', 'trainable_token_indices', 'megatron_config',
                'arrow_config', 'corda_config', 'loftq_config', 'ensure_weight_tying', 'use_bdlora'))):
        raise LoRAError(_UNSUPPORTED)
    for option in ('rank_pattern', 'alpha_pattern'):
        patterns = config.get(option, {})
        if not isinstance(patterns, dict) or len(patterns) > len(_SHAPES) or not all(map(_literal, patterns)):
            raise LoRAError(_UNSUPPORTED)


def _value(config, option, default, name):
    matches = [v for k, v in config.get(option, {}).items() if _suffix(name, k)]
    if len(matches) > 1:
        raise LoRAError(_UNSUPPORTED)
    return matches[0] if matches else config.get(default)


def _matrices(config, header):
    pairs = {}
    for key in header:
        prefix, sep, suffix = key.rpartition('.lora_')
        module = prefix.removeprefix(_PREFIX)
        if not sep or suffix not in ('A.weight', 'B.weight') or module not in _SHAPES:
            raise LoRAError(_UNSUPPORTED)
        pair = pairs.setdefault(module, {})
        if suffix[0] in pair:
            raise LoRAError(_INVALID)
        pair[suffix[0]] = key
    _targets(config, set(pairs))
    for option in ('rank_pattern', 'alpha_pattern'):
        if any(not any(_suffix(n, k) for n in pairs) for k in config.get(option, {})):
            raise LoRAError(_UNSUPPORTED)
    plan = []
    for module, pair in pairs.items():
        rank = _value(config, 'rank_pattern', 'r', module)
        alpha = _value(config, 'alpha_pattern', 'lora_alpha', module)
        if (type(rank) is not int or not 1 <= rank <= 512 or type(alpha) not in (int, float)
                or not 0 < alpha <= 65536 or set(pair) != {'A', 'B'}):
            raise LoRAError(_INVALID)
        out_size, in_size = _SHAPES[module]
        left, right = header[pair['A']], header[pair['B']]
        if (left['shape'] != [rank, in_size] or right['shape'] != [out_size, rank]
                or left['dtype'] != right['dtype'] or pair['A'][:-8] != pair['B'][:-8]):
            raise LoRAError('LoRA 矩阵与 WeMM 或配套配置不匹配。')
        scale = alpha / (math.sqrt(rank) if config.get('use_rslora') else rank)
        plan.append((module, pair['A'], pair['B'], scale))
    return plan


def _header(raw):
    import numpy as np

    size = int.from_bytes(raw[:8], 'little')
    if not 0 < size <= 1024 * 1024 or size % 8 or raw[8:9] != b'{':
        raise LoRAError(_INVALID)
    header = _object(raw[8:8 + size])
    meta = header.pop('__metadata__', {})
    if (not isinstance(meta, dict) or not all(type(v) is str for v in meta.values())
            or not 0 < len(header) <= 2 * len(_SHAPES)):
        raise LoRAError(_INVALID)
    end = 8 + size
    intervals = []
    for value in header.values():
        if type(value) is not dict or set(value) != {'dtype', 'shape', 'data_offsets'}:
            raise LoRAError(_INVALID)
        dtype, shape, offsets = value['dtype'], value['shape'], value['data_offsets']
        if (dtype not in ('F32', 'F16', 'BF16') or type(shape) is not list or type(offsets) is not list
                or len(shape) != 2 or len(offsets) != 2 or any(type(n) is not int for n in shape + offsets)
                or not 0 < min(shape) <= max(shape) <= 6144):
            raise LoRAError(_INVALID)
        lo, hi = offsets
        width = 4 if dtype == 'F32' else 2
        if not 0 <= lo < hi <= len(raw) - end or hi - lo != math.prod(shape) * width:
            raise LoRAError(_INVALID)
        intervals.append((lo, hi, width, dtype))
    position = 0
    for lo, hi, width, dtype in sorted(intervals):
        if lo != position:
            raise LoRAError(_INVALID)
        values = np.frombuffer(raw, dtype='<u4' if width == 4 else '<u2', count=(hi - lo) // width, offset=end + lo)
        # Bound individual values so even the largest supported update is representable in BF16.
        signless, maximum = {'F32': (0x7fffffff, 0x50800000), 'F16': (0x7fff, 0x7bff),
                             'BF16': (0x7fff, 0x5080)}[dtype]
        if (values & signless).max() > maximum:
            raise LoRAError('LoRA 含有非有限或超出范围的权重。')
        position = hi
    if end + position != len(raw):
        raise LoRAError(_INVALID)
    return header


def validate(config_bytes, raw):
    try:
        if not 0 < len(config_bytes) <= _MAX_CONFIG or not 0 < len(raw) <= _LIMIT:
            raise LoRAError(_INVALID)
        config = _object(config_bytes)
        _check_config(config)
        return _matrices(config, _header(raw))
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError, UnicodeError):
        raise LoRAError(_INVALID) from None


def _pin(config, weights):
    return hashlib.sha256(hashlib.sha256(config).digest() + hashlib.sha256(weights).digest()).hexdigest()


def _path(path):
    if (not isinstance(path, str) or len(path) > 32767 or '://' in path or path.replace('\\', '/').startswith('//')
            or re.search(r'[\0-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]', path)):
        raise LoRAError('请选择本机磁盘上的 LoRA 文件。')
    file = Path(path)
    if (not file.is_absolute() or '..' in file.parts or file.suffix.lower() != '.safetensors'
            or (os.name == 'nt' and (len(file.drive) != 2 or any(':' in s for s in file.parts[1:])))):
        raise LoRAError('请选择本机磁盘上的 .safetensors 文件。')
    return file


def restore(value):
    if value is None:
        return None
    if (not isinstance(value, dict) or type(value.get('sha256')) is not str
            or not re.fullmatch('[0-9a-f]{64}', value['sha256'])):
        raise LoRAError(_CHANGED)
    return Selection(str(_path(value.get('path'))), value['sha256'])


def selected(event):
    value = getattr(event, '__dict__', {}).get('_highlight_lora')
    if value is not None and not isinstance(value, Selection):
        raise LoRAError(_CHANGED)
    return value


def _read(path):
    from . import project_store as store

    file = _path(path)
    try:
        with store._directory(str(file.parent)) as parent:
            def read(name, limit):
                with store._reader(parent, name, links=1) as (stream, size):
                    if not 0 < size <= limit:
                        raise LoRAError('LoRA 文件为空或过大，权重上限 256 MiB，配置上限 64 KiB。')
                    data = stream.read(size + 1)
                    if len(data) != size:
                        raise LoRAError(_CHANGED)
                    return data
            return read(_CONFIG, _MAX_CONFIG), read(file.name, _LIMIT)
    except (OSError, ValueError):
        raise LoRAError('请检查 LoRA 文件和同目录的 adapter_config.json，不能使用链接。') from None


def select(path):
    path = str(_path(os.fspath(path)))
    config, weights = _read(path)
    validate(config, weights)
    return Selection(path, _pin(config, weights))


def verified(selection):
    if not isinstance(selection, Selection):
        raise LoRAError(_CHANGED)
    config, weights = _read(selection.path)
    if _pin(config, weights) != selection.sha256:
        raise LoRAError(_CHANGED)
    return config, weights


def stage(selection, folder, env):
    # Never put user files or a Transformers-recognised config in the verified base snapshot.
    for name, data in zip(_FILES, verified(selection)):
        with (Path(folder) / name).open('xb') as out:
            out.write(data)
    env[_ENV] = selection.sha256


def _private_bytes(path, limit):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= limit
            or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise LoRAError(_FAILED)
    with path.open('rb') as file:
        if not os.path.samestat(info, os.fstat(file.fileno())):
            raise LoRAError(_FAILED)
        return file.read(info.st_size + 1)


def merge(torch, model, config, weights):
    """Called only on a fresh, private BF16 base; discard the entire worker on failure."""
    from safetensors.torch import load

    if model.training or getattr(model, '_highlight_fused', False):
        raise LoRAError(_FAILED)
    plan = validate(config, weights)
    state = load(weights)
    if set(state) != {key for _, left, right, _ in plan for key in (left, right)}:
        raise LoRAError(_FAILED)
    modules = dict(model.named_modules())
    for name, _, _, _ in plan:
        target = modules.get(name)
        if (not isinstance(target, torch.nn.Linear) or target.weight.dtype != torch.bfloat16
                or tuple(target.weight.shape) != _SHAPES[name] or target.weight.is_meta):
            raise LoRAError(_FAILED)
    model._highlight_fused = True
    with torch.no_grad():
        for name, left, right, scale in plan:
            target = modules[name]
            weight = target.weight
            # CPU FP32, one projection at a time. No edit to a possibly mapped checkpoint storage.
            value = torch.addmm(weight.detach().to(device='cpu', dtype=torch.float32),
                                state.pop(right).float(), state.pop(left).float(), alpha=scale)
            fused = value.to(dtype=weight.dtype)
            if not torch.isfinite(fused).all().item():
                raise LoRAError(_FAILED)
            target.weight = torch.nn.Parameter(fused.to(weight.device), requires_grad=False)
            del fused, value, weight
    return len(plan)


def merge_staged(torch, model, pin):
    started = time.monotonic()
    try:
        config, weights = (_private_bytes(Path.cwd() / name, limit)
                           for name, limit in zip(_FILES, (_MAX_CONFIG, _LIMIT)))
        if _pin(config, weights) != pin:
            raise LoRAError(_CHANGED)
        count = merge(torch, model, config, weights)
    except Exception:
        raise LoRAError(_FAILED) from None
    return dict(lora_sha256=pin, lora_layers=count, lora_merge_s=round(time.monotonic() - started, 3))


def confirm(selection, ready):
    fields = {'lora_sha256', 'lora_layers', 'lora_merge_s'}
    if selection is None:
        if fields.intersection(ready):
            raise LoRAError(_FAILED)
        return
    elapsed = ready.get('lora_merge_s')
    if (not isinstance(selection, Selection) or ready.get('lora_sha256') != selection.sha256
            or type(ready.get('lora_layers')) is not int or not 0 < ready['lora_layers'] <= len(_SHAPES)
            or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0):
        raise LoRAError(_FAILED)