"""WeMM BF16 离线子进程。由 wemm_runtime 以独立解释器、空白工作目录启动。"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import runpy
import signal
import sys
import time
import traceback
import zipfile

# tencent/WeMM-Video-2B @ f569414674a7452f60352c2981ee68f7c548e7f8
_ROOT = os.environ.get('HIGHLIGHT_RUNTIME_ROOT')
if _ROOT is not None and (not Path(_ROOT).is_absolute() or '..' in Path(_ROOT).parts):
    raise ValueError('HIGHLIGHT_RUNTIME_ROOT 必须是绝对路径，且不能包含 ..')
_MODEL = (Path(_ROOT) if _ROOT is not None else Path('/mnt/e')) / 'models/WeMM-Video-2B'
_MANIFEST = 'af4bcbd6e1de34f54fbaf76c24f406e0c556424c082b8c34ea253d0156eba6a6'
_RATE = 16000
_PAIR_PNG_LIMIT = 2 << 20
_GIB = 1 << 30
_MIB = 1 << 20
_MEDIA_CACHE_BYTES = 32 * _MIB  # 仅上一片的 CPU JPEG 包和波形；不保留模型输入、输出或 GPU 对象。
# 项目峰值按十进制 10 GB 计，留 2 GB 给 CUDA 上下文、池外分配、暂存和本项目其他进程。
_MAX_ALLOCATOR_BYTES = 8_000_000_000


class _CudaUnavailable(RuntimeError):
    """只在 CUDA 探测、预算准入或加载权重到显卡失败时使用。"""


class _CpuBudget:
    """CPU 独立进程。限制地址空间增长，不把常驻内存计作显存。"""

    def __init__(self):
        import resource
        # 原始 BF16 分片约 6.12 GiB；封存的 memfd 写入本身不计入地址空间。
        # 先为它和运行库留足可用内存，再限制映射、临时张量和缓存，不抬高已有上限。
        self._require_ram(8)
        base = int(Path('/proc/self/statm').read_text().split()[0]) * os.sysconf('SC_PAGE_SIZE')
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = base + 16 * _GIB
        if soft == resource.RLIM_INFINITY or soft > cap:
            resource.setrlimit(resource.RLIMIT_AS, (cap, hard))

    @staticmethod
    def _require_ram(gib):
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:') and int(line.split()[1]) * 1024 < gib * _GIB:
                raise RuntimeError(f'本地 WeMM CPU 此阶段至少需要 {gib} GiB 可用内存，请释放内存后重试')

    def begin(self):
        self._require_ram(1)  # 快照已在内存中；每次前向前复核临时张量余量。

    def stats(self):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(total_mib=0, budget_mib=0, allocator_fraction=0., free_before_mib=0, free_after_mib=0,
                    peak_allocated_mib=0, peak_reserved_mib=0, peak_rss_mib=math.ceil(rss / 1024))


class _Budget:
    """只约束当前进程的 PyTorch 分配器；驱动、桌面等占用以整卡空闲量另查。"""

    def __init__(self, cuda):
        self.cuda = cuda
        self.limit = None

    def begin(self):
        free, total = self.cuda.mem_get_info(0)
        if self.limit is None:
            limit = min(_MAX_ALLOCATOR_BYTES, total * 45 // 100, free - 6 * _GIB)
        else:
            # 已在缓存池中的显存可复用。若其他程序占用增加，预算只能继续降低。
            limit = min(self.limit, self.cuda.memory_reserved(0) + free - 6 * _GIB)
        if free <= 6 * _GIB or limit < 7 * _GIB:
            raise RuntimeError(f'可用显存不足：整卡剩余 {free // _MIB} MiB，需保留 6 GiB，'
                               '本地 WeMM 推理预算至少 7 GiB，请释放显存后再试')
        self.limit = limit
        self.cuda.set_per_process_memory_fraction(limit / total, device=0)
        self.cuda.reset_peak_memory_stats(0)
        self.free_before = free

    def stats(self):
        # 预算和空闲量向下取整，峰值向上取整；是否超限必须在转成 MiB 前按字节判断。
        reserved = self.cuda.max_memory_reserved(0)
        if reserved > self.limit:
            raise RuntimeError(f'本地推理分配器峰值 {reserved} 字节超过显存预算 {self.limit} 字节')
        free, total = self.cuda.mem_get_info(0)
        return dict(total_mib=total // _MIB, budget_mib=self.limit // _MIB,
                    allocator_fraction=self.cuda.get_per_process_memory_fraction(0),
                    free_before_mib=self.free_before // _MIB, free_after_mib=free // _MIB,
                    peak_allocated_mib=math.ceil(self.cuda.max_memory_allocated(0) / _MIB),
                    peak_reserved_mib=math.ceil(reserved / _MIB))


def _parent_death(parent):
    # fork 不继承 PDEATHSIG；快照进程和每个一次性推理进程都须独立绑定。
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        raise RuntimeError('无法绑定本地 WeMM 父进程')


def _isolate(parent):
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


def _copy_shard(source, shard):
    """单次顺序读；读下一块时校验并暂存上一块。最多两块在途，按原顺序写入。"""
    sha = hashlib.sha256()

    def store(block):
        sha.update(block)
        if shard.write(block) != len(block):
            raise OSError('本地 WeMM 权重快照写入不完整')

    with ThreadPoolExecutor(max_workers=1) as writer:
        pending = None
        while block := source.read(4 * _MIB):
            if pending is not None:
                pending.result()
            pending = writer.submit(store, block)
        if pending is not None:
            pending.result()
    shard.flush()
    return sha.hexdigest()


def _verified_snapshot(destination, stack, *, image=None, stamps=None):
    """只向 HF 暴露清单中校验过的代码、配置、分词器和 safetensors，忽略文档。"""
    import fcntl
    started = time.monotonic()
    manifest_path = _MODEL / 'SHA256SUMS'
    if stamps is not None:
        stamps[manifest_path] = _stamp(manifest_path.lstat())
    manifest = manifest_path.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != _MANIFEST:
        raise RuntimeError('本地 WeMM 模型清单校验失败，拒绝加载')
    destination.mkdir()
    for line in manifest.decode('ascii').splitlines():
        digest, name = line.split()
        if not name.endswith(('.py', '.json', '.jinja', '.safetensors')):
            continue
        source, target = _MODEL / name, destination / name
        if stamps is not None:
            stamps[source] = _stamp(source.lstat())
        if source.is_symlink() or not source.is_file():
            raise RuntimeError(f'本地 WeMM 缺少受信模型文件：{name}')
        if name.endswith('.safetensors'):
            # 在校验的同一次顺序读取中暂存到匿名 RAM，避免 WSL 对挂载盘逐页 mmap，
            # 同时封住校验后源文件被替换的窗口。冷启动加载后关闭，预读时仅快照进程保留。
            fd = os.memfd_create(name, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
            shard = stack.enter_context(os.fdopen(fd, 'wb'))
            with source.open('rb') as fp:
                actual = _copy_shard(fp, shard)
            if actual == digest:
                fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK)
                target.symlink_to(f'/proc/self/fd/{fd}')
                if image is not None:
                    image[name] = fd
        else:
            data = source.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
            if actual == digest:
                target.write_bytes(data)
                if image is not None:
                    image[name] = data
        if actual != digest:
            raise RuntimeError(f'本地 WeMM 文件校验失败，拒绝加载：{name}')
    return time.monotonic() - started


def _valid_mask(mask):
    return isinstance(mask, str) and re.fullmatch(
        r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', mask) is not None


def _launch_device(lock_dir=None):
    # -IBu 独立脚本，不能导入应用包。先验证租约再导入任何可能初始化 CUDA 的库。
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise RuntimeError('必须以 -IBu 启动独立进程')
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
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


def _cuda_budget(torch):
    if torch.version.cuda is None:
        raise _CudaUnavailable('当前 PyTorch 不含 CUDA 支持，请安装对应环境或选择 CPU')
    try:
        cuda = torch.cuda
        if not cuda.is_available() or cuda.device_count() != 1:
            raise _CudaUnavailable('所选显卡不可用，请检查 NVIDIA 驱动或选择 CPU')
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


def _load(*, timings=None, snapshot=None):
    device = _launch_device() if snapshot is None else _launch_device(snapshot.parents[2])
    # WSL 挂载盘读取开销较大；与预编译库导入并行，验证通过前不执行模型代码。
    path = Path.cwd() / 'wemm_verified' if snapshot is None else snapshot
    started = time.monotonic()
    import torch
    if device == 'cpu':
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        torch.set_num_interop_threads(1)
        budget = _CpuBudget()
    else:
        budget = _cuda_budget(torch)
    setup = time.monotonic()
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as pool:
        checked = pool.submit(_verified_snapshot, path, stack) if snapshot is None else None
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
        try:
            budget.begin()
        except RuntimeError as exc:
            if device == 'cpu':
                raise
            reason = str(exc) if str(exc).startswith('可用显存不足') else '所选显卡无法建立显存预算'
            raise _CudaUnavailable(reason) from exc
        # 原生音频塔的 Q-Former 和投影显式使用 BF16。CPU 版 torch 2.10 也支持
        # BF16 卷积、unfold 和 SDPA；不创建第二份 FP32 权重或混用两种精度。
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                str(path), **local, dtype=torch.bfloat16, device_map={'': device},
                attn_implementation='sdpa', use_safetensors=True,
            ).eval()
        except RuntimeError as exc:
            if device == 'cuda:0' and ('CUDA out of memory' in str(exc) or 'CUDA error:' in str(exc)):
                raise _CudaUnavailable('所选显卡加载失败，请检查可用显存与驱动') from exc
            raise
        if (model.device != torch.device(device) or model.dtype != torch.bfloat16
                or any(p.device != model.device for p in model.parameters())):
            raise RuntimeError('本地 WeMM 实际模型设备或精度不匹配')
        if timings is not None:
            timings.update(processor_s=round(processor_ready - verified, 3),
                           model_setup_s=round(time.monotonic() - processor_ready, 3))
    return torch, processor, model, budget


def _times(start, end, max_frames, peak_t):
    # 约 2 fps，优先组成时间对。把离运动峰最近的一个采样点移到峰上。
    count = min(max_frames, max(4, 2 * math.ceil(end - start)))
    if count > 1:
        count -= count % 2
    step = (end - start) / count
    points = [start + (i + .5) * step for i in range(count)]
    if peak_t is not None and start <= peak_t < end:
        points[min(range(count), key=lambda i: abs(points[i] - peak_t))] = peak_t
    return points


def _jpeg(frame):
    scale = min(1, 1024 / max(frame.width, frame.height))
    image = frame.to_image(width=max(1, round(frame.width * scale)),
                           height=max(1, round(frame.height * scale)))
    if frame.rotation:
        image = image.rotate(frame.rotation, expand=True)
    buf = io.BytesIO()
    image.save(buf, 'JPEG', quality=93)
    return buf.getvalue()


def _frames(container, stream, origin, start, end, points):
    """从前一个关键帧解码，依真实显示时间戳取 [start, end) 内最近帧；兼容变帧率。"""
    if start > 0:
        container.seek(int((origin + start) / stream.time_base), stream=stream, backward=True)
    buf, stamps = io.BytesIO(), []
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED) as zf:
        def emit(stamp, frame):
            if not stamps or stamp > stamps[-1]:
                zf.writestr(f'{len(stamps):05d}.jpg', _jpeg(frame))
                stamps.append(stamp)

        prev, index = None, 0
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            t = frame.time - origin
            if t < start:
                continue
            if t >= end:
                break
            while index < len(points) and points[index] <= t:
                point = points[index]
                if prev is not None and point - prev[0] <= t - point:
                    emit(*prev)
                else:
                    emit(t, frame)
                index += 1
            prev = (t, frame)
            if index == len(points):
                break
        if prev is not None and index < len(points):
            emit(*prev)
    if not stamps:
        raise ValueError('指定时间范围内没有可解码的视频帧')
    return buf.getvalue(), stamps


def _wave(container, stream, origin, start, end):
    """按同一容器时间轴对齐，裁掉 seek 的前滚并保留音轨自身的起始延迟和空隙。"""
    import av
    import numpy as np
    if end - start > 1800:
        raise ValueError('单段音频超过 30 分钟，请先预切片')
    container.seek(int((origin + max(0, start - .5)) / stream.time_base), stream=stream, backward=True)
    resampler = av.AudioResampler(format='flt', layout='mono', rate=_RATE)
    wave = np.zeros(max(1, round((end - start) * _RATE)), dtype=np.float32)
    copied = 0

    def put(chunk):
        nonlocal copied
        if chunk.time is None:
            raise ValueError('音轨缺少时间戳，无法与画面对齐')
        pos = round((chunk.time - origin - start) * _RATE)
        lo, hi = max(0, pos), min(len(wave), pos + chunk.samples)
        if hi > lo:
            wave[lo:hi] = chunk.to_ndarray()[0, lo - pos:hi - pos]
            copied += hi - lo

    for frame in container.decode(stream):
        if frame.time is not None and frame.time - origin >= end:
            break
        for chunk in resampler.resample(frame):
            put(chunk)
    for chunk in resampler.resample(None):
        put(chunk)
    if not copied or not np.isfinite(wave).all():
        raise ValueError('有音轨但未能提取该段的有效音频，未降级为纯视频')
    return wave, copied


def _stamp(st):
    # 与 scene_pairs 对净片的身份校验一致；不仅比较路径、长度或取整后的秒数。
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _media(req, stats, *, cache=None):
    path = Path(req['video'])
    if not path.is_absolute() or not path.is_file():
        raise ValueError('只允许本地视频文件')
    with path.open('rb') as fp:
        if cache is None:
            return _decode_media(fp, req, stats)
        if req.get('audio_only') or req.get('audio') is not True:
            cache.clear()  # 不留总览预览片或纯音频；无音轨的逐片请求仍可复用画面。
            return _decode_media(fp, req, stats)

        stamp = _stamp(os.fstat(fp.fileno()))
        key = (path, stamp, req['start'], req['end'], req['max_frames'], req['peak_t'])
        hit = key in cache
        if hit:
            item, evidence = cache[key]
        else:
            cache.clear()
            evidence = {}
            item = _decode_media(fp, req, evidence)
        if stamp != _stamp(os.fstat(fp.fileno())) or stamp != _stamp(path.stat()):
            cache.clear()
            raise RuntimeError('本地 WeMM 取证期间视频文件已变化')

        # 每次照常生成新问题、调用处理器和模型。仅共享不可变的 ZIP 字节；
        # 处理器和本轮统计可以修改自己的波形、字典和 PTS，不能污染下次输入。
        stats.update(evidence, pts=list(evidence['pts']), media_reused=hit)
        size = len(item['video']) + (item['audio'][0].nbytes if 'audio' in item else 0)
        if size > _MEDIA_CACHE_BYTES:
            return item
        cache[key] = item, evidence
        result = item.copy()
        if 'audio' in item:
            wave, rate = item['audio']
            result['audio'] = wave.copy(), rate
        return result


def _decode_media(fp, req, stats):
    import av
    import numpy as np
    # 只交给解码器已打开的文件，禁用嵌套协议（如播放列表中的外部资源）。
    with av.open(fp, options={'protocol_whitelist': 'none'}) as container:
        if not container.streams.video:
            raise ValueError('文件中没有视频轨道')
        stream = container.streams.video[0]
        origin = (container.start_time or 0) / av.time_base
        start, end = req['start'] or 0., req['end']
        duration = (container.duration or 0) / av.time_base
        if not duration and stream.duration:
            duration = float(stream.duration * stream.time_base)
        if duration:
            end = duration if end is None else min(duration, end)
        if end is None or end <= start:
            raise ValueError('片段超出视频时间范围或无法确定时长')
        stats.update(start=start, end=end, has_audio=bool(container.streams.audio))
        audio_only = req.get('audio_only', False)
        if audio_only and not container.streams.audio:
            stats['skip_reason'] = 'no_audio_stream'
            return None
        if not audio_only:
            points = _times(start, end, req['max_frames'], req['peak_t'])
            data, stamps = _frames(container, stream, origin, start, end, points)
            count = len(stamps)
            item = dict(type='video', video=data, fps=count / (end - start),
                        min_frames=2, max_frames=max(2, count), num_frames=count,
                        max_pixels=262144, total_pixels=2097152)
            stats['pts'] = stamps
        elif not req['audio']:
            raise ValueError('纯音频模式需要 audio=True')
        if req['audio'] and container.streams.audio:
            track = container.streams.audio[0]
            if audio_only and track.start_time is not None:
                first = float(track.start_time * track.time_base) - origin
                if end <= first or (track.duration and start >= first + float(track.duration * track.time_base)):
                    stats['skip_reason'] = 'outside_audio_stream'
                    return None
            wave, copied = _wave(container, track, origin, start, end)
            stats.update(audio_samples=len(wave), decoded_samples=copied,
                         audio_rms=float(np.sqrt(np.mean(np.square(wave)))))
            audio = (wave, _RATE)
            if audio_only:
                if not np.any(wave):
                    stats['skip_reason'] = 'digital_silence'
                    return None
                # 原生 audio 只接收采样数组，既不抽帧也不传容器/路径/字幕等信息。
                return {'type': 'audio', 'audio': audio}
            item.update(type='video_audio', audio=audio)
        return item


def _ask(torch, processor, model, budget, req, *, media_cache=None):
    started = time.monotonic()
    if not 1 <= req['max_frames'] <= 24 or not 1 <= req['max_new_tokens'] <= 2048:
        raise ValueError('本地 WeMM 单段帧数或生成长度越限')
    stats = {'mode': 'text'}
    content = []
    audio_only = req.get('audio_only', False)
    if audio_only and (req['video'] is None or req['audio'] is not True):
        raise ValueError('纯音频模式需要本地视频且 audio=True')
    if req['video'] is not None:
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
    content.append({'type': 'text', 'text': req['prompt']})
    with torch.inference_mode():
        # 官方 ZIP 解码器实际给出 0..255 的 float，交给处理器只缩放一次。
        options = {}
        if stats['mode'] in ('video', 'video_audio'):
            options['videos_kwargs'] = {'do_rescale': True, 'rescale_factor': 1 / 255.0}
        inputs = processor.apply_chat_template(
            [{'role': 'user', 'content': content}], tokenize=True, return_dict=True,
            return_tensors='pt', add_generation_prompt=True, enable_thinking=False, **options,
        )
        if req['video'] is not None:
            meta = inputs.media_metadata[0]
            if stats['mode'] in ('audio', 'video_audio') and (
                    type(meta.get('audio_tokens')) is not int or meta['audio_tokens'] <= 0
                    or 'audio_feature' not in inputs or not inputs['audio_feature'].numel()):
                raise RuntimeError('本地 WeMM 未生成音频特征，拒绝静默降级')
            stats['audio_tokens'] = meta['audio_tokens']
            if audio_only:
                if (len(inputs.media_metadata) != 1 or meta.get('type') != 'audio'
                        or not 0 < meta.get('effective_audio_tokens', 0) <= meta['audio_tokens']
                        or set(inputs) != {'input_ids', 'attention_mask', 'audio_feature'}):
                    raise RuntimeError('纯音频模式的有效音频 token 或输入模态不正确')
                stats.update(audio_duration=meta['duration'], effective_audio_tokens=meta['effective_audio_tokens'],
                             padding_audio_tokens=meta['padding_audio_tokens'])
            else:
                if meta['sampled_frames'] != len(stats['pts']):
                    raise RuntimeError('本地 WeMM 视频帧数不匹配')
                pixels = inputs['pixel_values_videos']
                stats.update(grid=meta['grid'], pixel_range=[pixels.min().item(), pixels.max().item()])
        length = inputs.input_ids.shape[1]
        if length + req['max_new_tokens'] > 16384:
            raise ValueError('本地 WeMM 单次上下文过长，请缩短提示词或预切片')
        budget.begin()
        inputs = inputs.to(device=model.device, dtype=model.dtype)
        output = model.generate(**inputs, max_new_tokens=req['max_new_tokens'], do_sample=False,
                                use_cache=True, disable_compile=True)
        ids = output[0, length:]
        text = processor.tokenizer.decode(ids, skip_special_tokens=True)
    stats.update(input_tokens=length, output_tokens=len(ids), elapsed_s=round(time.monotonic() - started, 3),
                 **budget.stats())
    return {'text': text, 'stats': stats}


def _pair_image(png, prompt):
    """管道两端共用；先核对尺寸、帧数和 CRC，再实际解码像素。"""
    if type(prompt) is not str or len(prompt) > 4096 or not prompt.strip():
        raise ValueError('本地 WeMM 图片比较提示词为空或过长')
    if (type(png) is not bytes or len(png) > _PAIR_PNG_LIMIT
            or not png.endswith(b'\0\0\0\0IEND\xaeB`\x82')):
        raise ValueError('本地 WeMM 图片比较只接受小型 PNG 字节')
    from PIL import Image
    try:
        stream = io.BytesIO(png)
        with Image.open(stream, formats=['PNG']) as image:
            if image.size != (672, 544) or image.n_frames != 1 or image.is_animated:
                raise ValueError
            image.verify()
            # Pillow 校验到 IEND 后至多剩下该块的 CRC，不接收串接图片。
            if stream.read(5) not in (b'', b'\xaeB`\x82'):
                raise ValueError
        with Image.open(io.BytesIO(png), formats=['PNG']) as image:
            return image.convert('RGB')
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError):
        raise ValueError('本地 WeMM 图片比较需要一张有效的 672×544 单帧 PNG') from None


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


def _valid_pair_grid(grid):
    return (isinstance(grid, list) and len(grid) == 1 and isinstance(grid[0], list) and len(grid[0]) == 3
            and all(type(n) is int and n > 0 for n in grid[0]) and grid[0][0] == 1)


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
        inputs = inputs.to(device=model.device, dtype=model.dtype)
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
        a, b = logits[0, -1, labels].float().tolist()
        if type(a) is not float or type(b) is not float or not math.isfinite(a - b):
            raise RuntimeError('本地 WeMM 图片比较返回非有限或无效分数')
    stats = dict(mode='image_pair', input_tokens=shape[1], grid=grid,
                 elapsed_s=round(time.monotonic() - started, 3), **budget.stats())
    return {'score': a - b, 'stats': stats}


def _check_template():
    # CUDA 版 torch 即使不枚举设备，也可能在加载 cuBLASLt 等依赖时映射驱动。
    # 模板只用标准库；既不依赖空掩码来隔离驱动，也不改写任何 CUDA 探测函数。
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or 'torch' in sys.modules or 'transformers' in sys.modules
            or re.search(rb'/(?:libcuda|libnvidia-ml|libdxcore|libtorch_cuda|libcudart)\.so\b',
                         Path('/proc/self/maps').read_bytes())):
        raise RuntimeError('本地 WeMM 预读进程检测到显卡状态或推理依赖')
    if os.listdir('/proc/self/task') != [str(os.getpid())]:
        raise RuntimeError('本地 WeMM 预读线程未退出')


def _standby(control, image, send, stamps, snapshot_s, generation):
    # 在一次性子进程而非快照持有者里导入原生库。空掩码，不能在租约前探测 CUDA；
    # transformers 的自动类可能探测设备，因此延后到 _load。绝不从 torch 进程 fork。
    import socket
    started = time.monotonic()
    home = str(Path.cwd())
    os.environ.update(HOME=home, TMPDIR=home, HF_HOME=home + '/hf', HF_MODULES_CACHE=home + '/modules')
    snapshot = Path.cwd() / 'wemm_verified'
    snapshot.mkdir()
    for name, item in image.items():
        if type(item) is int:
            (snapshot / name).symlink_to(f'/proc/self/fd/{item}')
        else:
            (snapshot / name).write_bytes(item)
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
                # 不让 SIGTERM 留下推理孙进程。先 WNOWAIT 防止信号窗口内 PID 被复用。
                def stop(*_):
                    raise SystemExit(1)

                signal.signal(signal.SIGTERM, stop)
                try:
                    os.waitid(os.P_PID, child, os.WEXITED | os.WNOWAIT)
                except BaseException:
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                    os.kill(child, signal.SIGKILL)
                    os.waitpid(child, 0)
                    raise
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                _, status = os.waitpid(child, 0)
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

    if sys.argv[2:3] == ['prefetch']:
        _isolate(int(sys.argv[1]))
        return _snapshot_server(send)
    return _serve(send)


def _serve(send, *, snapshot=None, timings=None):
    stage = '加载模型'
    try:
        started = time.monotonic()
        if snapshot is None:
            _isolate(int(sys.argv[1]))
            timings = dict(cache_hit=False)
            torch, processor, model, budget = _load(timings=timings)
        else:
            torch, processor, model, budget = _load(timings=timings, snapshot=snapshot)
        device = str(model.device)
        ready = dict(pid=os.getpid(), gpu=torch.cuda.get_device_name(0) if device == 'cuda:0' else '',
                     device=device, dtype=str(model.dtype), manifest_sha256=_MANIFEST,
                     prefetched=snapshot is not None, model_cache_hit=False, dependencies_pid=os.getpid(),
                     dependencies_cache_hit=False,
                     torch=torch.__version__, attention=model.config._attn_implementation,
                     offline='seccomp:socket,execve,execveat', load_s=round(time.monotonic() - started, 3),
                     **timings, **budget.stats())
        print(json.dumps(ready, ensure_ascii=False), file=sys.stderr)
        send({'ready': ready})
        media_cache = {}  # 一个任务一个串行子进程；仅连续的同片问题可以复用。
        for line in sys.stdin:
            stage = '推理'
            req = json.loads(line)
            if snapshot is not None and req == {'op': 'end'}:
                return 0  # os._exit；只有父进程 waitpid 后才会发 reaped。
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
            print(json.dumps(response['stats'], ensure_ascii=False), file=sys.stderr)
            send(response)
    except Exception as exc:
        # 图片解码器和处理器的异常可能包含请求原文，不回传或写入任务日志。
        if isinstance(exc, _CudaUnavailable):
            send({'error': str(exc), 'device_error': 'cuda'})
            return 1
        if stage == '图片比较':
            detail = type(exc).__name__
        else:
            traceback.print_exc()
            detail = str(exc)[:500]
        if isinstance(exc, ImportError):
            stage = '缺少依赖或依赖版本不匹配，请检查 .venv-wemm'
        elif isinstance(exc, FileNotFoundError) and stage == '加载模型':
            stage = f'缺少本地模型或运行文件，请检查 {_MODEL}'
        elif sys.argv[2:] == ['cpu'] and (isinstance(exc, MemoryError) or any(
                s in str(exc).lower() for s in ('out of memory', 'allocate memory', 'not enough memory'))):
            stage = 'CPU 内存不足，已停止本地任务，请释放内存或减少抽帧后再试'
        elif 'out of memory' in str(exc).lower() or 'allowed memory' in str(exc).lower():
            stage = '显存预算不足，已停止本地任务，请释放显存或减少抽帧后再试'
        send({'error': f'本地 WeMM {stage}失败：{detail}'})
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(_main())
