"""WeMM BF16 离线子进程。由 wemm_runtime 以独立解释器、空白工作目录启动。"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import ctypes
import errno
from functools import cache
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import runpy
import signal
import sys
import time
import traceback

# tencent/WeMM-Video-2B @ f569414674a7452f60352c2981ee68f7c548e7f8
_ROOT = os.environ.get('HIGHLIGHT_RUNTIME_ROOT')
if _ROOT is not None and (not Path(_ROOT).is_absolute() or '..' in Path(_ROOT).parts):
    raise ValueError('HIGHLIGHT_RUNTIME_ROOT 必须是绝对路径，且不能包含 ..')
_MODEL = (Path(_ROOT) if _ROOT is not None else Path('/mnt/e')) / 'models/WeMM-Video-2B'
_MANIFEST = 'af4bcbd6e1de34f54fbaf76c24f406e0c556424c082b8c34ea253d0156eba6a6'


# -IB 脚本不扩充 sys.path，也不导入应用包。同目录模块在加载运行库前只依赖标准库。
if __package__:
    from . import wemm_devices as _devices
    from . import wemm_inputs as _inputs
    from . import wemm_snapshot as _snapshots
else:
    from types import SimpleNamespace

    _devices = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('wemm_devices.py'))))
    _inputs = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('wemm_inputs.py'))))
    _snapshots = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('wemm_snapshot.py'))))

# Only a real, isolated model launcher receives a one-use digest, never a user path.
_LORA_PIN = os.environ.pop('HIGHLIGHT_WEMM_LORA_SHA256', None) if __name__ == '__main__' else None

# 客户端、独立自检和其他模型进程共用此入口的预算与校验接口。
_GIB = _devices._GIB
_MIB = _devices._MIB
_WEMM_MIN_BYTES = _devices._WEMM_MIN_BYTES
_CudaUnavailable = _devices._CudaUnavailable
_CpuBudget = _devices._CpuBudget
_Budget = _devices._Budget
_cuda_capacity = _devices._cuda_capacity
_probe_mps = _devices._probe_mps
_parameter_aliases = _devices._parameter_aliases
_stage_mps = _devices._stage_mps
_copy_shard = _snapshots._copy_shard
_check_template = _snapshots._check_template
_RATE = _inputs._RATE
_PAIR_PNG_LIMIT = _inputs._PAIR_PNG_LIMIT
_times = _inputs._times
_jpeg = _inputs._jpeg
_frames = _inputs._frames
_wave = _inputs._wave
_decode_media = _inputs._decode_media
_check_batch_rows = _inputs._check_batch_rows
_pair_image = _inputs._pair_image
_label_ids = _inputs._label_ids
_valid_pair_grid = _inputs._valid_pair_grid

_MEDIA_CACHE_BYTES = 32 * _MIB  # 每槽仅存 CPU JPEG 包和波形；不保留模型输入、输出或 GPU 对象。
_NATIVE = sys.platform in ('darwin', 'win32')
_native = runpy.run_path(str(Path(__file__).with_name('wemm_native.py'))) if _NATIVE else None
_shared = _native_lease = None
_win_guard = None


def _parent_death(parent):
    # fork 不继承 PDEATHSIG；快照进程和每个一次性推理进程都须独立绑定。
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        raise RuntimeError('无法绑定本地 WeMM 父进程')


def _isolate(parent):
    global _shared
    if _NATIVE:
        _shared = _native['isolate'](_ROOT, parent)
        return
    _parent_death(parent)
    # 仅进程内推理：包括本地 libav 在内不得新建网络连接，亦不允许启动编译器等子程序。
    sec = runpy.run_path(str(Path(__file__).with_name('seccomp_loader.py')))['load_seccomp']()
    sec.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(sec.seccomp_init(0x7fff0000))  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError('无法建立 WeMM 离线隔离')
    try:
        for name in (b'socket', b'execve', b'execveat'):
            nr = sec.seccomp_syscall_resolve_name(name)
            if nr < 0 or sec.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0):
                raise RuntimeError('无法设置 WeMM 离线隔离规则')
        if sec.seccomp_load(ctx):
            raise RuntimeError('无法启用 WeMM 离线隔离')
    finally:
        sec.seccomp_release(ctx)


def _verified_snapshot(destination, stack, *, image=None, stamps=None):
    """只向 HF 暴露清单中校验过的代码、配置、分词器和 safetensors，忽略文档。"""
    if _NATIVE:
        def record(source, target):
            # 来自实际通过 SHA 校验的同一只读句柄，而非先查路径再另行打开。
            digest = _copy_shard(source, target)
            stamps[Path(target.name).name] = _win_file_id(source)
            return digest

        elapsed = _native['verified_snapshot'](_MODEL, _MANIFEST, destination,
                                              record if stamps is not None else _copy_shard)
        if stamps is not None:
            for name, source_id in stamps.items():
                with _native['open_local'](destination / name) as fp:
                    stamps[name] = source_id, _win_file_id(fp)
        return elapsed
    return _snapshots.linux_snapshot(_MODEL, _MANIFEST, destination, stack, image=image,
                                     stamps=stamps, stamp=_stamp, copy_shard=_copy_shard)


def _valid_mask(mask):
    return isinstance(mask, str) and re.fullmatch(
        r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', mask) is not None


def _win_warm():
    if sys.platform == 'win32' and sys.argv[2:] == ['cuda']:
        return os.environ.get('HIGHLIGHT_WIN_WARM') == '1'
    # 该标志仅由原生单槽传入。普通 CLI、评估和内存恢复 worker 仍为单次任务。
    return (os.environ.get('HIGHLIGHT_LOCAL_REUSE') == '1'
            and ((sys.platform == 'darwin' and sys.argv[2:] in (['mps'], ['cpu']))
                 or (sys.platform == 'win32' and sys.argv[2:] == ['cpu'])))


def _win_file_id(fp):
    stat = os.fstat(fp.fileno())
    return (*_stamp(stat), stat.st_ctime_ns)


def _win_check_sources(stamps):
    with _native['open_local'](_MODEL / 'SHA256SUMS') as fp:
        if not stamps or hashlib.sha256(fp.read(65536)).hexdigest() != _MANIFEST:
            raise RuntimeError('本地 WeMM 预读清单已变化')
    for name, identities in stamps.items():
        for folder, identity in zip((_MODEL, Path.cwd() / 'wemm_verified'), identities, strict=True):
            with _native['open_local'](folder / name) as fp:
                if _win_file_id(fp) != identity:
                    raise RuntimeError('本地 WeMM 预读后文件已变化，须重新校验')


def _yield_when_contended(lease):
    return _devices.yield_when_contended(lease, _shared['available_ram'])


def _launch_device(lock_dir=None):
    global _native_lease, _win_guard
    # -IBu 独立脚本，不能导入应用包。先验证租约再导入任何可能初始化 GPU 的库。
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise RuntimeError('必须以 -IBu 启动独立进程')
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if _NATIVE:
        if not _shared or lock_dir is not None:
            raise RuntimeError('本地 WeMM 原生进程未隔离或请求了预读')
        if sys.argv[2:] == ['cpu'] and mask == ('-1' if sys.platform == 'win32' else ''):
            return 'cpu'
        if (sys.platform == 'darwin' and sys.argv[2:] == ['mps'] and mask == ''
                and platform.machine().lower() == 'arm64' and os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') == '0'):
            # 和 ViCLIP 等使用同一个运行根。仅由操作系统在进程退出时释放描述符。
            try:
                _native_lease = _shared['acquire_mps'](Path(_ROOT), int(sys.argv[1]), timeout=600)
            except TimeoutError as exc:
                raise _shared['MpsUnavailable']('等待 MPS 设备超时') from exc
            if type(_native_lease) is not int or _native_lease < 0:
                raise RuntimeError('本地 WeMM MPS 租约无效')
            return 'mps:0'
        if sys.platform != 'win32' or sys.argv[2:] != ['cuda'] or not _valid_mask(mask):
            raise RuntimeError('本地 WeMM 原生设备绑定无效')
        if _win_warm():
            _native_lease = _shared['acquire_gpu'](Path(_ROOT), int(sys.argv[1]), timeout=.1)
            _win_guard = _yield_when_contended(_native_lease)
        else:
            _native_lease = _shared['acquire_gpu'](Path(_ROOT), int(sys.argv[1]))
        return 'cuda:0'
    if sys.argv[2:] == ['cpu'] and mask == '':
        return 'cpu'
    if len(sys.argv) != 4 or sys.argv[2] != 'cuda' or not _valid_mask(mask):
        raise RuntimeError('本地 WeMM 设备绑定无效')
    import fcntl
    fd = int(sys.argv[3])
    if lock_dir is None:
        lock_dir = Path.cwd().parent
    if _ROOT is not None and not os.path.samefile(lock_dir, Path(_ROOT) / 'runtime'):
        raise RuntimeError('本地 WeMM 显卡锁目录不匹配')
    if not os.path.samestat(os.fstat(fd), (lock_dir / 'gpu.lock').stat()):
        raise RuntimeError('本地 WeMM 显卡锁文件不匹配')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return 'cuda:0'


class _MpsBudget:
    def __init__(self, torch):
        self.torch = torch
        _shared['configure_mps'](torch, wemm=True)
        try:
            # 共享检查要求有活跃的设备分配。保留一个探测张量直到权重加载前的准入复核。
            self._probe = _probe_mps(torch)
            self.gpu = torch.backends.mps.get_name()
        except (RuntimeError, TypeError, AttributeError) as exc:
            raise _shared['MpsUnavailable']('MPS 无法运行 WeMM BF16 算子或确认设备') from exc
        if not isinstance(self.gpu, str) or not self.gpu.strip():
            raise _shared['MpsUnavailable']('无法确认 MPS 设备')

    def begin(self):
        # 固定 BF16 权重约 6.56 GB，预算过低时不要尝试加载再等分配失败。
        if self.stats()['mps_limit_bytes'] < 7_000_000_000:
            raise _shared['MpsMemoryError']('WeMM 的 MPS 统一内存预算不足')
        self._probe = None

    def stats(self):
        # 这是即时分配量与驱动用量，不是 CUDA 的专用显存或峰值。
        with _model_ops('mps:0'):  # 同步也可能在此处报告异步算子故障。
            return _shared['check_mps'](self.torch)


@contextmanager
def _model_ops(device):
    # 仅在张量传输与模型调用范围内识别驱动/算子错误，不能把媒体、快照或协议错误当作回退依据。
    try:
        yield
    except (RuntimeError, TypeError) as exc:
        if (str(device) == 'mps:0' and not isinstance(exc, _shared['MpsUnavailable'])
                and _shared['is_mps_error'](exc)):
            raise _shared['MpsUnavailable']('MPS 无法完成 WeMM 推理，请检查统一内存和算子支持') from exc
        raise


def _cuda_budget(torch):
    if torch.version.cuda is None:
        raise _CudaUnavailable('当前 PyTorch 不含 CUDA 支持，请安装对应环境或选择 CPU')
    try:
        cuda = torch.cuda
        if not cuda.is_available() or cuda.device_count() != 1:
            raise _CudaUnavailable('所选显卡不可用，请检查 NVIDIA 驱动或选择 CPU')
        if sys.platform == 'win32':
            # 部分 Windows wheel 没有暴露 properties.uuid，仍核实驱动的完整 UUID。
            runpy.run_path(str(Path(__file__).with_name('model_devices.py')))['check_visible'](cuda)
        else:
            actual = str(cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
            if actual != os.environ['CUDA_VISIBLE_DEVICES'][4:].lower():
                raise _CudaUnavailable('CUDA 设备与所选显卡不匹配，已拒绝加载')
        if not cuda.is_bf16_supported(including_emulation=False):
            raise _CudaUnavailable('所选显卡不支持原生 BF16，请选择其他显卡或 CPU')
    except _CudaUnavailable:
        raise
    except (RuntimeError, AssertionError, AttributeError) as exc:
        raise _CudaUnavailable('无法初始化或核对所选 CUDA 显卡') from exc
    return _Budget(cuda)


class _MergeFailure(RuntimeError):
    pass


def _merge_lora(torch, model, timings):
    if timings is None:
        raise _MergeFailure
    try:
        merge = runpy.run_path(str(Path(__file__).with_name('wemm_lora.py')))['merge_staged']
        timings.update(merge(torch, model, _LORA_PIN))
    except Exception:
        raise _MergeFailure from None


def _load_model(torch, factory, path, device, budget, local, *, timings=None):
    try:
        budget.begin()
    except RuntimeError as exc:
        if device != 'cuda:0':
            raise
        reason = str(exc) if str(exc).startswith('可用显存不足') else '所选显卡无法建立显存预算'
        raise _CudaUnavailable(reason) from exc
    # 音频塔的 Q-Former 和投影要求 BF16，不能额外创建一套 FP32 权重。
    try:
        with _model_ops(device):
            model = factory.from_pretrained(
                str(path), **local, dtype=torch.bfloat16, device_map={'': 'cpu' if device == 'mps:0' else device},
                attn_implementation='sdpa', use_safetensors=True,
            ).eval()
            if _LORA_PIN is not None:
                _merge_lora(torch, model, timings)
            if device == 'mps:0':
                _stage_mps(torch, model)
    except RuntimeError as exc:
        if device == 'cuda:0' and ('CUDA out of memory' in str(exc) or 'CUDA error:' in str(exc)):
            raise _CudaUnavailable('所选显卡加载失败，请检查可用显存与驱动') from exc
        raise
    if (model.device != torch.device(device) or model.dtype != torch.bfloat16
            or (device != 'mps:0' and any(p.device != model.device for p in model.parameters()))):
        raise RuntimeError('本地 WeMM 实际模型设备或精度不匹配')
    return model


def _load(*, timings=None, snapshot=None, stamps=None):
    device = _launch_device() if snapshot is None else _launch_device(snapshot.parents[2])
    # WSL 挂载盘读取开销较大；与预编译库导入并行，验证通过前不执行模型代码。
    path = Path.cwd() / 'wemm_verified' if snapshot is None else snapshot
    started = time.monotonic()
    import torch
    if device == 'cpu':
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        torch.set_num_interop_threads(1)
        budget = _native['CpuBudget'](_shared['available_ram']) if _NATIVE else _CpuBudget()
    elif device == 'mps:0':
        budget = _MpsBudget(torch)
    else:
        budget = _cuda_budget(torch)
    setup = time.monotonic()
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as pool:
        checked = pool.submit(_verified_snapshot, path, stack, stamps=stamps) if snapshot is None else None
        import av  # noqa: F401  启动时就报告缺失的解码依赖
        from transformers import AutoModelForImageTextToText, AutoProcessor
        imported = time.monotonic()
        snapshot_s = checked.result() if checked is not None else 0.
        verified = time.monotonic()
        # 快照与导入重叠；只有实际等待部分进入串行耗时，不能直接相加。
        if timings is not None:
            timings.update(torch_setup_s=round(setup - started, 3), av_transformers_s=round(imported - setup, 3),
                           snapshot_s=round(snapshot_s, 3), snapshot_wait_s=round(verified - imported, 3))
        local = dict(trust_remote_code=True, local_files_only=True, token=False)
        processor = AutoProcessor.from_pretrained(str(path), **local)
        processor_ready = time.monotonic()
        model = _load_model(torch, AutoModelForImageTextToText, path, device, budget, local, timings=timings)
        if timings is not None:
            timings.update(processor_s=round(processor_ready - verified, 3),
                           model_setup_s=round(time.monotonic() - processor_ready, 3))
    return torch, processor, model, budget


def _stamp(st):
    # 与 scene_pairs 对净片的身份校验一致；不仅比较路径、长度或取整后的秒数。
    if sys.platform == 'win32':
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_birthtime_ns
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _media(req, stats, *, cache=None):
    path = Path(req['video'])
    if not path.is_absolute() or (not _NATIVE and not path.is_file()):
        raise ValueError('只允许本地视频文件')
    with (_native['open_local'](path) if _NATIVE else path.open('rb')) as fp:
        if cache is None:
            return _decode_media(fp, req, stats)
        if req.get('audio_only') or req.get('audio') is not True:
            cache.clear()  # 不留总览预览片或纯音频；无音轨的逐片请求仍可复用画面。
            return _decode_media(fp, req, stats)

        initial = os.fstat(fp.fileno())
        stamp = _stamp(initial)
        key = (path, stamp, initial.st_ctime_ns, req['start'], req['end'], req['max_frames'], req['peak_t'])
        # 合批预检拒绝后，逐条 A/B 只读原来两槽。未命中则清空整组，恢复单槽。
        if cache.keys() == {0, 1}:
            cached = cache[0].get(key) or cache[1].get(key)
        else:
            cached = cache.get(key)
        hit = cached is not None
        if hit:
            item, evidence = cached
        else:
            cache.clear()
            evidence = {}
            item = _decode_media(fp, req, evidence)
        final = os.fstat(fp.fileno())
        if initial.st_ctime_ns != final.st_ctime_ns or stamp != _stamp(final) or stamp != _stamp(path.stat()):
            cache.clear()
            raise RuntimeError('本地 WeMM 取证期间视频文件已变化')

        # 每次照常生成新问题、调用处理器和模型。仅共享不可变的 ZIP 字节；
        # 处理器和本轮统计可以修改自己的波形、字典和 PTS，不能污染下次输入。
        stats.update(deepcopy(evidence), media_reused=hit)
        size = len(item['video']) + (item['audio'][0].nbytes if 'audio' in item else 0)
        if size > _MEDIA_CACHE_BYTES:
            return item
        if not hit:
            cache[key] = item, evidence
        result = item.copy()
        if 'audio' in item:
            wave, rate = item['audio']
            result['audio'] = wave.copy(), rate
        return result


def _listen(torch, processor, model, budget, req, media_cache):
    """连续听写逐窗独立生成，绝不用语义抽样代替整段。只合并有限的答复正文。"""
    import io
    started = time.monotonic()
    if media_cache is not None:
        media_cache.clear()
    path = Path(req['video'])
    if not path.is_absolute() or (not _NATIVE and not path.is_file()):
        raise ValueError('只允许本地视频文件')
    with (_native['open_local'](path) if _NATIVE else path.open('rb')) as source:
        stamp = _win_file_id(source)
        start, end = _inputs.audio_bounds(source, req)
        width = _inputs._AUDIO_SECONDS
        totals = dict(mode='audio', start=start, end=end, audio_window_seconds=width, window_count=0,
                      inferred_windows=0, has_audio=False, max_window_samples=0, max_window_audio_tokens=0)
        text = io.StringIO()
        left = start
        while left < end:
            if left != start:
                _check_request_budget(str(model.device), torch, budget)
            right = min(left + width, end)
            source.seek(0)
            reply = _ask_one(torch, processor, model, budget, dict(req, start=left, end=right), source=source)
            if _win_file_id(source) != stamp or _stamp(path.stat()) != stamp[:-1]:
                raise RuntimeError('本地 WeMM 听写期间视频文件已变化')
            stats = reply['stats']
            if start == left and right == end:
                return reply
            if stats.get('skip_reason') == 'no_audio_stream':
                stats.update(start=start, end=end)
                return reply
            totals['window_count'] += 1
            totals['has_audio'] |= stats['has_audio']
            totals['max_window_samples'] = max(totals['max_window_samples'], stats.get('audio_samples', 0))
            totals['max_window_audio_tokens'] = max(totals['max_window_audio_tokens'], stats['audio_tokens'])
            for key in ('audio_samples', 'decoded_samples', 'audio_tokens', 'effective_audio_tokens',
                        'padding_audio_tokens', 'input_tokens', 'output_tokens', 'media_s'):
                totals[key] = totals.get(key, 0) + stats.get(key, 0)
            if 'skip_reason' not in stats:
                if totals['inferred_windows']:
                    text.write('\n')
                text.write(reply['text'])
                if text.tell() > 128000:  # JSON 转义后仍应能通过 1 MiB 回执管道。
                    raise ValueError('听写结果超过单次回执容量，请分次听写，未返回截断结果')
                totals['inferred_windows'] += 1
            left = right
    if not totals['inferred_windows']:
        totals['skip_reason'] = 'digital_silence' if totals['has_audio'] else 'outside_audio_stream'
    totals.update(elapsed_s=round(time.monotonic() - started, 3), **budget.stats())
    return dict(text=text.getvalue(), stats=totals)


def _ask(torch, processor, model, budget, req, *, media_cache=None):
    if not 1 <= req['max_frames'] <= 24 or not 1 <= req['max_new_tokens'] <= 2048:
        raise ValueError('本地 WeMM 单段帧数或生成长度越限')
    if req.get('audio_only'):
        if req['video'] is None or req['audio'] is not True:
            raise ValueError('纯音频模式需要本地视频且 audio=True')
        if req['end'] is None or req['end'] - (req['start'] or 0.) > _inputs._AUDIO_SECONDS:
            return _listen(torch, processor, model, budget, req, media_cache)
    return _ask_one(torch, processor, model, budget, req, media_cache=media_cache)


def _ask_one(torch, processor, model, budget, req, *, media_cache=None, source=None):
    started = time.monotonic()
    stats = {'mode': 'text'}
    content = []
    audio_only = req.get('audio_only', False)
    if req['video'] is not None:
        if source is not None:
            item = _decode_media(source, req, stats)
        else:
            item = _media(req, stats) if media_cache is None else _media(req, stats, cache=media_cache)
        stats['media_s'] = round(time.monotonic() - started, 6)
        if audio_only:
            if item is None and stats.get('skip_reason'):
                stats.update(mode='audio', audio_tokens=0, effective_audio_tokens=0,
                             input_tokens=0, output_tokens=0, elapsed_s=round(time.monotonic() - started, 3))
                return {'text': '', 'stats': stats}
            if not item or item.get('type') != 'audio' or set(item) != {'type', 'audio'}:
                raise RuntimeError('纯音频模式只允许传入当前音频波形')
        stats['mode'] = item['type']
        content.append(item)
    content.append({'type': 'text', 'text': _inputs.evidence_prompt(req['prompt'], stats)})
    with torch.inference_mode():
        inputs = _inputs.prepare_inputs(processor, req, content, stats, audio_only)
        length = inputs.input_ids.shape[1]
        if length + req['max_new_tokens'] > 16384:
            raise ValueError('本地 WeMM 单次上下文过长，请缩短提示词或预切片')
        budget.begin()
        with _model_ops(model.device):
            inputs = inputs.to(device=model.device, dtype=model.dtype)
            output = model.generate(**inputs, max_new_tokens=req['max_new_tokens'], do_sample=False,
                                    use_cache=True, disable_compile=True)
            ids = output[0, length:]
            if str(model.device) == 'mps:0':
                if output.device != model.device:
                    raise RuntimeError('本地 WeMM 生成结果设备不匹配')
                ids = ids.cpu()  # 显式完成 GPU 计算后才交给 CPU tokenizer。
        text = processor.tokenizer.decode(ids, skip_special_tokens=True)
    stats.update(input_tokens=length, output_tokens=len(ids), elapsed_s=round(time.monotonic() - started, 3),
                 **budget.stats())
    return {'text': text, 'stats': stats}


@cache
def _batch_generator():
    return runpy.run_path(str(Path(__file__).with_name('wemm_batch.py')))['generate_two']


def _batch_answer(torch, processor, model, budget, req, media_cache):
    if (set(req) != {'op', 'rows'} or str(model.device) != 'cuda:0' or str(model.dtype) != 'torch.bfloat16'):
        raise ValueError('本地 WeMM 批量生成仅支持 CUDA BF16 逐片任务')
    _check_batch_rows(req['rows'])
    rows = _batch_generator()(torch, processor, model, budget, req['rows'], _media, media_cache)
    if rows is None:
        return {'rows': []}  # 只有生成前明确拒绝才允许调用方按原流程逐条提问。
    if type(rows) is not list or len(rows) != 2:
        raise RuntimeError('本地 WeMM 批量生成结果数量无效')
    return {'rows': rows}


@contextmanager
def _reuse_pair_features(torch, model, data, grid):
    """Cache one exact processed image on MPS, never the prompt, logits or language state."""
    if str(model.device) != 'mps:0':
        yield False
        return
    from types import SimpleNamespace

    core = model.model
    previous = vars(core).pop('_pair_pool', None)
    if (model.training or not torch.is_inference_mode_enabled() or 'get_image_features' in vars(core)
            or 'pixel_values' not in data or 'image_grid_thw' not in data):
        yield False
        return
    value = data['pixel_values']
    if value.device.type != 'cpu' or value.numel() > 3_000_000:
        yield False
        return
    signature = (tuple(tuple(row) for row in grid), tuple(value.shape), value.dtype, model.dtype, model.device)
    match = previous is not None and previous[0] == signature and torch.equal(previous[1], value)
    if not match:
        previous = None
    reference = None if match else value.contiguous().clone()
    original = core.get_image_features
    called = False

    def once(pixels, positions, **kwargs):
        nonlocal called
        if (called or kwargs != {'return_dict': True} or str(pixels.device) != 'mps:0'
                or pixels.dtype != model.dtype or tuple(pixels.shape) != signature[1]):
            raise RuntimeError('unexpected invocation of pair-vision feature hook')
        called = True
        if match:
            core._pair_pool = previous
            return SimpleNamespace(pooler_output=previous[2])
        obj = original(pixels, positions, **kwargs)
        pooled = obj.pooler_output
        if (type(pooled) is tuple and len(pooled) == 1 and pooled[0].numel() <= 2_000_000
                and pooled[0].device == model.device and pooled[0].dtype == model.dtype):
            core._pair_pool = (signature, reference, (pooled[0].detach().clone(),))
        return obj

    core.get_image_features = once
    try:
        yield match
        if not called:
            raise RuntimeError('unexpected image path')
    except BaseException:
        core._pair_pool = None
        raise
    finally:
        del core.get_image_features


def _compare_pair(torch, processor, model, budget, req):
    started = time.monotonic()
    if (not isinstance(req, dict) or set(req) != {'op', 'png', 'prompt'} or req['op'] != 'compare_pair'
            or type(req['png']) is not str or len(req['png']) > 4 * ((_PAIR_PNG_LIMIT + 2) // 3)):
        raise ValueError('本地 WeMM 图片比较请求无效')
    image = _pair_image(base64.b64decode(req['png'], validate=True), req['prompt'])
    labels = _label_ids(processor.tokenizer)
    content = [{'type': 'image', 'image': image}, {'type': 'text', 'text': req['prompt']}]
    with torch.inference_mode():
        inputs = processor.apply_chat_template(
            [{'role': 'user', 'content': content}], tokenize=True, return_dict=True,
            return_tensors='pt', add_generation_prompt=True, enable_thinking=False,
        )
        if (not {'input_ids', 'pixel_values', 'image_grid_thw'}.issubset(inputs)
                or any(k in inputs for k in ('pixel_values_videos', 'video_grid_thw', 'audio_feature'))):
            raise RuntimeError('本地 WeMM 图片比较输入模态无效')
        shape = inputs['input_ids'].shape
        size = inputs['pixel_values'].numel()
        grid = inputs['image_grid_thw'].tolist()
        if (len(shape) != 2 or any(type(n) is not int for n in shape) or shape[0] != 1
                or not 0 < shape[1] < 4096 or type(size) is not int or size <= 0 or not _valid_pair_grid(grid)):
            raise RuntimeError('本地 WeMM 图片比较上下文或图片网格无效')
        budget.begin()
        with _model_ops(model.device):
            with _reuse_pair_features(torch, model, inputs, grid) as reused_features:
                inputs = inputs.to(device=model.device, dtype=model.dtype)
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
            if str(model.device) == 'mps:0' and logits.device != model.device:
                raise RuntimeError('本地 WeMM 比较结果设备不匹配')
            a, b = logits[0, -1, labels].float().tolist()
        if type(a) is not float or type(b) is not float or not math.isfinite(a - b):
            raise RuntimeError('本地 WeMM 图片比较返回非有限或无效分数')
    stats = dict(mode='image_pair', input_tokens=shape[1], grid=grid,
                 elapsed_s=round(time.monotonic() - started, 3), **budget.stats())
    if str(model.device) == 'mps:0':
        stats['vision_hit'] = reused_features
    return {'score': a - b, 'stats': stats}


def _standby(control, image, send, stamps, snapshot_s, generation):
    # 在一次性子进程而非快照持有者里导入原生库。空掩码，不能在租约前探测 CUDA；
    # transformers 的自动类可能探测设备，因此延后到 _load。绝不从 torch 进程 fork。
    import socket
    started = time.monotonic()
    home = str(Path.cwd())
    os.environ.update(HOME=home, TMPDIR=home, HF_HOME=home + '/hf', HF_MODULES_CACHE=home + '/modules')
    snapshot = _snapshots.restore_snapshot(image)
    import av  # noqa: F401
    import torch
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized()
            or torch.cuda._is_in_bad_fork() or getattr(torch.cuda, '_cached_device_count', None) is not None):
        raise RuntimeError('预读阶段不允许 CUDA 上下文')
    imported = time.monotonic() - started
    send({'ready': {'phase': 'standby', 'pid': os.getpid(), 'generation': generation}})
    packet, fds, flags, _ = socket.recv_fds(control, 64, 2)
    control.close()
    mask = packet.decode('ascii')
    if flags or len(fds) != 2 or not _valid_mask(mask):
        raise RuntimeError('预读激活协议无效')
    lease, log = fds
    os.dup2(log, 1)
    os.dup2(log, 2)
    os.close(log)
    _CpuBudget._require_ram(2)
    if any(_stamp(path.lstat()) != stamp for path, stamp in stamps.items()):
        raise RuntimeError('本地 WeMM 预读后文件已变化，须重新校验')
    sys.argv[2:] = ['cuda', str(lease)]
    os.environ['CUDA_VISIBLE_DEVICES'] = mask
    # cache_hit 仅指跨任务复用已校验权重；依赖和模型实例均属于本轮子进程。
    return _serve(send, snapshot=snapshot, timings=dict(
        prefetch_snapshot_s=round(snapshot_s, 3), prefetch_import_s=round(imported, 3),
        cache_hit=generation > 1, warm_generation=generation, snapshot_pid=os.getppid()))


def _snapshot_server(send):
    """只保留校验后的只读快照。主进程不导入 torch，不读取 stdin，也不持有任务租约。"""
    import socket
    import tempfile
    if (not sys.flags.isolated or not sys.flags.dont_write_bytecode or len(sys.argv) != 4
            or os.environ.get('CUDA_VISIBLE_DEVICES') != ''):
        raise RuntimeError('本地 WeMM 预读启动参数无效')
    _CpuBudget._require_ram(10)
    owner = os.getpid()
    image, stamps = {}, {}
    with socket.socket(fileno=int(sys.argv[3])) as control, ExitStack() as stack:
        snapshot_s = _verified_snapshot(Path.cwd() / 'verified', stack, image=image, stamps=stamps)
        generation = 0
        while True:
            _CpuBudget._require_ram(2)
            generation += 1
            with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix='task-') as home:
                _check_template()  # 所有快照读写线程必须已退出；禁止由推理进程派生。
                child = os.fork()
                if child == 0:
                    status = 1
                    try:
                        _parent_death(owner)
                        os.chdir(home)
                        status = _standby(control, image, send, stamps, snapshot_s, generation)
                    finally:
                        os._exit(status)
                status = _snapshots.reap(child)
            if status:
                return 1
            send({'ready': {'phase': 'reaped', 'pid': child}})
            if control.recv(16) != b'next':
                return 0


def _main():
    # 依赖的 stdout（包括原生库）也归入日志，独立保留协议管道。
    pipe = os.fdopen(os.dup(1), 'w', encoding='utf-8', buffering=1)
    os.dup2(2, 1)

    def send(payload):
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False), file=pipe, flush=True)

    if _NATIVE:
        gpu = 'mps' if sys.platform == 'darwin' else 'cuda'
        if sys.argv[2:] not in (['cpu'], [gpu]):
            raise RuntimeError('原生 WeMM 不使用 fork 预读')
        if sys.platform == 'win32':
            # 只有父进程取得真实解释器终止句柄后才允许占用模型或显卡。
            send({'ready': {'phase': 'started', 'pid': os.getpid()}})
            if sys.stdin.buffer.read(1) != b'1':
                return 1
        return _serve(send)
    if sys.argv[2:3] == ['prefetch']:
        _isolate(int(sys.argv[1]))
        return _snapshot_server(send)
    return _serve(send)


def _win_reset(torch, model):
    import gc

    # 本模型的多模态位置偏移保存在内层 model。generate 的动态 KV 是调用局部量；
    # 若运行库还保留了静态缓存，不能只 reset 长度而留下上一轮的张量。
    model.model.rope_deltas = None
    for module in model.modules():
        for name in ('_cache', 'past_key_values', '_past_key_values', 'rope_deltas'):
            if vars(module).get(name) is not None:
                if name == '_cache':
                    delattr(module, name)
                else:
                    setattr(module, name, None)
    gc.collect()
    device = str(model.device)
    if device == 'cuda:0':
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    elif device == 'mps:0':
        torch.mps.synchronize()
        torch.mps.empty_cache()


def _diagnostic(data):
    print(json.dumps(_devices.diagnostic_fields(data), ensure_ascii=False, allow_nan=False), file=sys.stderr)


def _announce(send, torch, model, budget, snapshot, timings, started, warm):
    device = str(model.device)
    gpu = torch.cuda.get_device_name(0) if device == 'cuda:0' else budget.gpu if device == 'mps:0' else ''
    ready = dict(pid=os.getpid(), gpu=gpu,
                 device=device, dtype=str(model.dtype), manifest_sha256=_MANIFEST,
                 prefetched=snapshot is not None, model_cache_hit=False, dependencies_pid=os.getpid(),
                 dependencies_cache_hit=False,
                 torch=torch.__version__, attention=model.config._attn_implementation,
                 offline=_native['_POLICIES'][sys.platform] if _NATIVE else 'seccomp:socket,execve,execveat',
                 load_s=round(time.monotonic() - started, 3),
                 **timings, **budget.stats())
    if warm:
        if _win_guard is not None:
            _win_guard.budget = budget
        ready['task_protocol'] = 'win-cuda-v1' if device == 'cuda:0' else 'native-local-v1'
    _diagnostic(ready)
    send({'ready': ready})
    return device


def _win_begin_task(torch, budget, processor, media_cache, stamps):
    if _win_guard is not None:
        _win_guard.active.acquire()
        if not _win_guard.exclusive():
            raise RuntimeError('本地 WeMM 显卡租约不可用')
        runpy.run_path(str(Path(__file__).with_name('model_devices.py')))['check_visible'](torch.cuda)
    elif sys.argv[2:] not in (['cpu'], ['mps']):
        raise RuntimeError('缺少 CUDA 租约')
    if media_cache or _shared['available_ram']() < 2 * _GIB:
        raise RuntimeError('本地 WeMM 预读资源不可用')
    _win_check_sources(stamps)
    budget.begin()  # 复用原预算，只能继续收紧。
    if processor is None:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(str(Path.cwd() / 'wemm_verified'),
                                                  trust_remote_code=True, local_files_only=True,
                                                  token=False)
    return processor


def _check_request_budget(device, torch, budget):
    if device == 'mps:0':
        # 上一个问题的生成栈已经退出。只在问题边界释放可回收缓存，
        # 不在逐 token 解码中同步，也不清理 CPU 上的可复用媒体。
        with _model_ops(device):
            torch.mps.synchronize()
            torch.mps.empty_cache()
    if _NATIVE and device in ('cpu', 'mps:0'):
        budget.begin()  # 在解码和处理器分配工作区前也复核物理内存。


def _report_error(send, stage, exc):
    # 图片解码器和处理器的异常可能包含请求原文，不回传或写入任务日志。
    if isinstance(exc, _MergeFailure):
        send({'error': 'wemm_lora'})
        return 1
    if stage == '批量生成':
        send({'error': f'本地 WeMM 批量生成失败：{type(exc).__name__}'})
        return 1
    if (_NATIVE and sys.argv[2:] == ['mps'] and _shared
            and isinstance(exc, _shared['MpsUnavailable'])):
        # 仅对已经归类的设备故障细分原因，不把普通输入异常升级为可重试错误。
        memory = _shared['is_mps_memory_error']
        reason = 'mps_memory' if memory(exc) or memory(exc.__cause__) else 'mps_unavailable'
        send({'error': reason, 'device_error': 'mps'})
        return 1
    if isinstance(exc, _CudaUnavailable):
        send({'error': str(exc), 'device_error': 'cuda'})
        return 1
    if stage == '图片比较' or sys.argv[2:] == ['mps']:
        detail = type(exc).__name__
    else:
        traceback.print_exc()
        detail = str(exc)[:500]
    if isinstance(exc, ImportError):
        stage = '缺少依赖或依赖版本不匹配，请检查 .venv-wemm'
    elif isinstance(exc, FileNotFoundError) and stage == '加载模型':
        stage = ('缺少本地模型或运行文件' if sys.argv[2:] == ['mps']
                 else f'缺少本地模型或运行文件，请检查 {_MODEL}')
    elif sys.argv[2:] == ['cpu'] and (isinstance(exc, MemoryError) or any(
            s in str(exc).lower() for s in ('out of memory', 'allocate memory', 'not enough memory'))):
        stage = 'CPU 内存不足，已停止本地任务，请释放内存或减少抽帧后再试'
    elif 'out of memory' in str(exc).lower() or 'allowed memory' in str(exc).lower():
        stage = '显存预算不足，已停止本地任务，请释放显存或减少抽帧后再试'
    send({'error': f'本地 WeMM {stage}失败：{detail}'})
    return 1


def _serve(send, *, snapshot=None, timings=None):
    stage = '加载模型'
    try:
        started = time.monotonic()
        warm = _win_warm()
        stamps = {} if warm else None
        if snapshot is None:
            _isolate(int(sys.argv[1]))
            timings = dict(cache_hit=False)
            torch, processor, model, budget = _load(timings=timings, stamps=stamps)
        else:
            torch, processor, model, budget = _load(timings=timings, snapshot=snapshot)
        device = _announce(send, torch, model, budget, snapshot, timings, started, warm)
        generation, active = 0, False
        media_cache = {}  # 仅同一任务内复用单片或当前双片的媒体证据。
        for line in sys.stdin:
            stage = '推理'
            req = json.loads(line)
            if device == 'mps:0' and (not isinstance(req, dict) or req.get('op') != 'compare_pair'):
                model.model._pair_pool = None
            if warm and (not active or isinstance(req, dict) and req.get('op') == 'end_task'):
                op = 'end_task' if active else 'begin_task'
                if not active:
                    generation += 1
                if req != dict(op=op, generation=generation) or type(req['generation']) is not int:
                    raise RuntimeError('本地 WeMM 任务边界无效')
                if active:
                    media_cache.clear()
                    response = processor = req = line = None
                    _win_reset(torch, model)
                else:
                    processor = _win_begin_task(torch, budget, processor, media_cache, stamps)
                active = not active
                send(dict(text=op, stats=dict(pid=os.getpid(), generation=generation, cache_size=len(media_cache),
                                              device=str(model.device), dtype=str(model.dtype), **budget.stats())))
                if not active and _win_guard is not None:
                    _win_guard.active.release()
                continue
            _check_request_budget(device, torch, budget)
            if snapshot is not None and req == {'op': 'end'}:
                return 0  # os._exit；只有父进程 waitpid 后才会发 reaped。
            if isinstance(req, dict) and req.get('op') == 'ask_batch':
                stage = '批量生成'
                # 顶层没有 video，必须在单条协议清空缓存之前分发；不另存请求或回答。
                send(_batch_answer(torch, processor, model, budget, req, media_cache))
                req = line = response = None
                continue
            if not isinstance(req, dict) or req.get('video') is None:
                media_cache.clear()
            if isinstance(req, dict) and ('op' in req or 'png' in req):
                stage = '图片比较'
                response = _compare_pair(torch, processor, model, budget, req)
            else:
                response = _ask(torch, processor, model, budget, req, media_cache=media_cache)
            if 'skip_reason' in response['stats']:
                response['stats'].update(budget.stats())  # 短路不做前向，仍核对在驻模型设备。
            response['stats'].update(device=str(model.device), dtype=str(model.dtype))
            _diagnostic(response['stats'])
            send(response)
    except Exception as exc:
        return _report_error(send, stage, exc)
    return 0


if __name__ == '__main__':
    sys.exit(_main())
