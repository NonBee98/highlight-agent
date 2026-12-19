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
import signal
import sys
import time
import traceback
import zipfile

# tencent/WeMM-Video-2B @ f569414674a7452f60352c2981ee68f7c548e7f8
_MODEL = Path('/mnt/e/models/WeMM-Video-2B')
_MANIFEST = 'af4bcbd6e1de34f54fbaf76c24f406e0c556424c082b8c34ea253d0156eba6a6'
_RATE = 16000
_PAIR_PNG_LIMIT = 2 << 20
_GIB = 1 << 30
_MIB = 1 << 20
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


def _isolate(parent):
    # Linux/WSL：父进程意外退出也不能留下 GPU 任务。先设信号再检查启动竞态。
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        raise RuntimeError('无法绑定本地 WeMM 父进程')
    # 仅进程内推理：包括本地 libav 在内不得新建网络连接，亦不允许启动编译器等子程序。
    sec = ctypes.CDLL('libseccomp.so.2')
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


def _verified_snapshot(destination, stack):
    """只向 HF 暴露清单中校验过的代码、配置、分词器和 safetensors，忽略文档。"""
    import fcntl
    manifest = (_MODEL / 'SHA256SUMS').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != _MANIFEST:
        raise RuntimeError('本地 WeMM 模型清单校验失败，拒绝加载')
    destination.mkdir()
    for line in manifest.decode('ascii').splitlines():
        digest, name = line.split()
        if not name.endswith(('.py', '.json', '.jinja', '.safetensors')):
            continue
        source, target = _MODEL / name, destination / name
        if source.is_symlink() or not source.is_file():
            raise RuntimeError(f'本地 WeMM 缺少受信模型文件：{name}')
        if name.endswith('.safetensors'):
            # 在校验的同一次顺序读取中暂存到匿名 RAM，避免 WSL 对挂载盘逐页 mmap，
            # 同时封住校验后源文件被替换的窗口。完成 GPU 加载立即关闭，不留磁盘副本。
            fd = os.memfd_create(name, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
            shard = stack.enter_context(os.fdopen(fd, 'wb'))
            sha = hashlib.sha256()
            with source.open('rb') as fp:
                while block := fp.read(4 * 1024 * 1024):
                    sha.update(block)
                    shard.write(block)
            shard.flush()
            actual = sha.hexdigest()
            if actual == digest:
                fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK)
                target.symlink_to(f'/proc/self/fd/{fd}')
        else:
            data = source.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
            if actual == digest:
                target.write_bytes(data)
        if actual != digest:
            raise RuntimeError(f'本地 WeMM 文件校验失败，拒绝加载：{name}')


def _valid_mask(mask):
    return isinstance(mask, str) and re.fullmatch(
        r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', mask) is not None


def _launch_device():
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
    if not os.path.samestat(os.fstat(fd), (Path.cwd().parent / 'gpu.lock').stat()):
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


def _load():
    device = _launch_device()
    # WSL 挂载盘读取开销较大；与预编译库导入并行，验证通过前不执行模型代码。
    path = Path.cwd() / 'wemm_verified'
    import torch
    if device == 'cpu':
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        torch.set_num_interop_threads(1)
        budget = _CpuBudget()
    else:
        budget = _cuda_budget(torch)
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as pool:
        checked = pool.submit(_verified_snapshot, path, stack)
        import av  # noqa: F401  启动时就报告缺失的解码依赖
        from transformers import AutoModelForImageTextToText, AutoProcessor
        checked.result()
        local = dict(trust_remote_code=True, local_files_only=True, token=False)
        processor = AutoProcessor.from_pretrained(str(path), **local)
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


def _media(req, stats):
    import av
    import numpy as np
    path = Path(req['video'])
    if not path.is_absolute() or not path.is_file():
        raise ValueError('只允许本地视频文件')
    # 只交给解码器已打开的文件，禁用嵌套协议（如播放列表中的外部资源）。
    with path.open('rb') as fp, av.open(fp, options={'protocol_whitelist': 'none'}) as container:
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


def _ask(torch, processor, model, budget, req):
    started = time.monotonic()
    if not 1 <= req['max_frames'] <= 24 or not 1 <= req['max_new_tokens'] <= 2048:
        raise ValueError('本地 WeMM 单段帧数或生成长度越限')
    stats = {'mode': 'text'}
    content = []
    audio_only = req.get('audio_only', False)
    if audio_only and (req['video'] is None or req['audio'] is not True):
        raise ValueError('纯音频模式需要本地视频且 audio=True')
    if req['video'] is not None:
        item = _media(req, stats)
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


def _main():
    # 依赖的 stdout（包括原生库）也归入日志，独立保留协议管道。
    pipe = os.fdopen(os.dup(1), 'w', encoding='utf-8', buffering=1)
    os.dup2(2, 1)

    def send(payload):
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False), file=pipe, flush=True)

    stage = '加载模型'
    try:
        started = time.monotonic()
        _isolate(int(sys.argv[1]))
        torch, processor, model, budget = _load()
        device = str(model.device)
        ready = dict(pid=os.getpid(), gpu=torch.cuda.get_device_name(0) if device == 'cuda:0' else '',
                     device=device, dtype=str(model.dtype),
                     torch=torch.__version__, attention=model.config._attn_implementation,
                     offline='seccomp:socket,execve,execveat', load_s=round(time.monotonic() - started, 3),
                     **budget.stats())
        print(json.dumps(ready, ensure_ascii=False), file=sys.stderr)
        send({'ready': ready})
        for line in sys.stdin:
            stage = '推理'
            req = json.loads(line)
            if isinstance(req, dict) and ('op' in req or 'png' in req):
                stage = '图片比较'
                response = _compare_pair(torch, processor, model, budget, req)
            else:
                response = _ask(torch, processor, model, budget, req)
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
