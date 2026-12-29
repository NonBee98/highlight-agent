"""WeMM 设备预算与分层驻留。独立 worker 取得设备租约之前只能依赖标准库。"""
import ctypes
import math
import os
import re
from pathlib import Path
import time

_GIB = 1 << 30
_MIB = 1 << 20
# WeMM BF16 权重约 6.12 GiB，另需单条推理工作区。这是模型准入下限，不是分配器上限。
_WEMM_MIN_BYTES = 7 * _GIB


class _CudaUnavailable(RuntimeError):
    """只在 CUDA 探测、预算准入或加载权重到显卡失败时使用。"""


class _CpuBudget:
    """CPU 独立进程。限制地址空间增长，不把常驻内存计作显存。"""

    def __init__(self):
        import resource
        # 原始 BF16 分片约 6.12 GiB；封存的 memfd 写入本身不计入地址空间。
        # 先为它和运行库留足可用内存，再限制映射、临时张量和缓存，不抬高已有上限。
        free = self._require_ram(8)
        base = int(Path('/proc/self/statm').read_text().split()[0]) * os.sysconf('SC_PAGE_SIZE')
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        # RLIMIT_AS 包括权重映射和线程栈；不要把地址空间当成 RSS。
        # 按当前可用量和映射开销收紧，保留外部更严格的资源限制。
        cap = base + free - max(_GIB, free // 8) + 7 * _GIB
        if soft == resource.RLIM_INFINITY or soft > cap:
            resource.setrlimit(resource.RLIMIT_AS, (cap, hard))

    @staticmethod
    def _require_ram(gib):
        info = Path('/proc/meminfo').read_text().splitlines()
        free = next((int(line.split()[1]) * 1024 for line in info if line.startswith('MemAvailable:')), 0)
        # 容器中 /proc/meminfo 可能显示宿主数据；只读本进程所属层级的上限。
        root = Path('/sys/fs/cgroup')
        try:
            entry = next((s[3:] for s in Path('/proc/self/cgroup').read_text().splitlines()
                          if s.startswith('0::/')), '/')
            folder = root if '..' in Path(entry).parts else root / entry.lstrip('/')
            while folder.is_relative_to(root):
                try:
                    limit = (folder / 'memory.max').read_text().strip()
                    if limit != 'max':
                        used = int((folder / 'memory.current').read_text())
                        free = min(free, max(0, int(limit) - used))
                except FileNotFoundError:
                    pass
                folder = folder.parent
        except (OSError, ValueError) as exc:
            raise RuntimeError('无法核对容器内存预算') from exc
        if free < gib * _GIB:
            raise RuntimeError(f'本地 WeMM CPU 此阶段至少需要 {gib} GiB 可用内存，请释放内存后重试')
        return free

    def begin(self):
        self._require_ram(1)  # 快照已在内存中；每次前向前复核临时张量余量。

    def stats(self):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(total_mib=0, budget_mib=0, allocator_fraction=0., free_before_mib=0, free_after_mib=0,
                    peak_allocated_mib=0, peak_reserved_mib=0, peak_rss_mib=math.ceil(rss / 1024))


def _cuda_capacity(total, free, reserved=0):
    """字节。只加回本进程已占的池，不把其他进程的占用当作可回收空间。"""
    if (any(type(n) is not int or n < 0 for n in (total, free, reserved))
            or not 0 < total < 1 << 64 or free + reserved > total):
        raise RuntimeError('CUDA 显存采样无效')
    available = free + reserved
    # 留给驱动、桌面和池外工作区；大卡繁忙时按可支配量而非整卡留余。
    margin = max(256 * _MIB, min(total // 16, available // 8))
    return available - margin


class _Budget:
    """只约束当前进程的 PyTorch 分配器；驱动、桌面等占用以整卡空闲量另查。"""

    def __init__(self, cuda, minimum=_WEMM_MIN_BYTES):
        self.cuda = cuda
        self.minimum = minimum
        self.total = self.limit = None

    def _sample(self):
        free, total = self.cuda.mem_get_info(0)
        reserved = self.cuda.memory_reserved(0)
        capacity = _cuda_capacity(total, free, reserved)
        if self.total is not None and self.total != total:
            raise RuntimeError('CUDA 显存总量发生变化')
        if capacity < max(self.minimum, reserved):
            raise _CudaUnavailable(f'可用显存不足：整卡剩余 {free // _MIB} MiB，请释放显存后再试')
        return total, free, reserved, capacity

    def _fraction(self):
        fraction = self.cuda.get_per_process_memory_fraction(0)
        if (type(fraction) not in (int, float) or not 0 < fraction < 1
                or abs(fraction * self.total - self.limit) > 1.01):
            raise RuntimeError('CUDA 分配器显存预算未生效')
        return fraction

    def begin(self, *, reset_peaks=True):
        total, free, reserved, capacity = self._sample()
        # 同一进程在预读、借用和每次前向之间都只收紧，不因其他程序退出而放宽。
        limit = capacity if self.limit is None else min(self.limit, capacity)
        if reserved > limit:
            raise RuntimeError('CUDA 已预留显存超过预算')
        self.total, self.limit = total, limit
        self.free_before, self.reserved_before = free, reserved
        self.cuda.set_per_process_memory_fraction(limit / total, device=0)
        self._fraction()
        if reset_peaks:
            self.cuda.reset_peak_memory_stats(0)

    def audit(self):
        _, free, current, _ = self._sample()
        allocated, reserved = self.cuda.max_memory_allocated(0), self.cuda.max_memory_reserved(0)
        if (type(allocated) is not int or type(reserved) is not int
                or not 0 < allocated <= reserved <= self.limit or max(current, self.reserved_before) > reserved):
            raise RuntimeError('本地推理分配器峰值异常或超过显存预算')
        return allocated, reserved, free, self._fraction()

    def stats(self):
        # 预算和空闲量向下取整，峰值向上取整；是否超限必须在转成 MiB 前按字节判断。
        allocated, reserved, free, fraction = self.audit()
        return dict(total_mib=self.total // _MIB, budget_mib=self.limit // _MIB,
                    allocator_fraction=fraction, reserved_before_mib=self.reserved_before // _MIB,
                    free_before_mib=self.free_before // _MIB, free_after_mib=free // _MIB,
                    peak_allocated_mib=math.ceil(allocated / _MIB), peak_reserved_mib=math.ceil(reserved / _MIB))


def yield_when_contended(lease, available_ram):
    """额外的让路机制，绝不代替 acquire_gpu。只查本进程持有的互斥量。"""
    import threading
    from ctypes import wintypes as wt

    query = ctypes.WinDLL('ntdll.dll', winmode=0x800).NtQueryObject
    query.argtypes = wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.ULONG, wt.LPVOID
    query.restype = wt.LONG
    # PUBLIC_OBJECT_BASIC_INFORMATION: Attributes, GrantedAccess, HandleCount, ...
    data = (wt.ULONG * 14)()

    def exclusive():
        return query(lease, 0, ctypes.byref(data), ctypes.sizeof(data), None) == 0 and data[2] == 1

    if not exclusive() or available_ram() < 2 * _GIB:
        raise RuntimeError('显卡锁不可用或可用内存不足，放弃预读')
    from types import SimpleNamespace
    guard = SimpleNamespace(active=threading.Lock(), exclusive=exclusive, budget=None)

    def monitor():
        # 其他进程的 ViCLIP/单次推理也会在等待前打开同一个内核对象。加载中或
        # 空闲时直接退出，不能先解锁再清 CUDA；已经进入的任务优先正常完成。
        check_memory = time.monotonic() + 1
        while True:
            time.sleep(.1)
            if guard.active.acquire(blocking=False):
                try:
                    if not exclusive():
                        os._exit(0)
                    if time.monotonic() >= check_memory:
                        if available_ram() < 2 * _GIB:
                            os._exit(0)
                        if guard.budget is not None:
                            # 只在主线程已完成上卡且没有借用者时复核，不在线程里初始化 CUDA。
                            guard.budget.audit()
                        check_memory = time.monotonic() + 1
                except _CudaUnavailable:
                    os._exit(0)
                except BaseException:
                    os._exit(1)
                finally:
                    guard.active.release()

    threading.Thread(target=monitor, name='wemm-yield', daemon=True).start()
    return guard


def _probe_mps(torch):
    # WeMM 原生音频投影固定 BF16；只测 FP32 加法无法覆盖音频、视频和语言塔。
    # 不改模型源码，不以 FP16 假冒 BF16，也不允许框架自动把缺失的算子发到 CPU。
    ops = torch.nn.functional
    device = torch.device('mps:0')

    def ones(*shape):
        return torch.ones(shape, dtype=torch.bfloat16, device=device)

    with torch.inference_mode():
        q = ones(1, 1, 4, 64)
        outputs = (ops.conv3d(ones(1, 3, 2, 4, 4), ones(4, 3, 2, 2, 2), stride=2),
                   ops.conv1d(ones(1, 4, 8), ones(4, 1, 4), groups=4),
                   ops.unfold(ones(1, 4, 1, 8), (1, 2)),
                   ops.scaled_dot_product_attention(q, q, q, is_causal=True))
        torch.mps.synchronize()
        if any(x.device != device or x.dtype != torch.bfloat16 or not torch.isfinite(x).all().item()
               for x in outputs):
            raise RuntimeError('MPS BF16 算子输出无效')
        return q


def _parameter_aliases(model):
    """只记录共享参数所在模块和属性名，不让原始 CPU 大张量延寿。"""
    owners, aliases = {}, []
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            if id(p) in owners:
                aliases.append((module, name, *owners[id(p)]))
            else:
                owners[id(p)] = module, name
    return aliases


def _move_resident(model, device, layers, ancestors):
    def move(module):
        if module in layers:
            return
        if module not in ancestors:
            module.to(device)
            return
        # 祖先的直属参数和缓冲区也要迁移，但不能递归搬入已跳过的子层。
        for child in module.children():
            move(child)
        module._apply(lambda x: x.to(device), recurse=False)

    # 跨设备转换可能替换 Parameter。暂时摘下共享引用，避免词嵌入和输出头
    # 各分配一份大词表，搬完后按原拥有者恢复引用并重绑模型权重。
    aliases = _parameter_aliases(model)
    for module, name, _, _ in aliases:
        setattr(module, name, None)
    try:
        move(model)
    finally:
        for module, name, owner, attr in aliases:
            setattr(module, name, getattr(owner, attr))
    model.tie_weights()
    if any(getattr(m, name) is not getattr(owner, attr) for m, name, owner, attr in aliases):
        raise RuntimeError('本地 WeMM 共享权重绑定不匹配')


def _stage_mps(torch, model):
    """CPU 只停放权重。语言塔常驻，音视频各层只在自身前向期间占用 MPS。"""
    cpu, device = torch.device('cpu'), torch.device('mps:0')

    def check(module, target, parked=()):
        for p in module.parameters():
            if p.device != (cpu if id(p) in parked else target) or p.dtype != torch.bfloat16:
                raise RuntimeError('本地 WeMM 参数设备或精度不匹配')

    check(model, cpu)
    core = model.model
    audio = core.audio
    encoder = audio.qformer.bert.encoder
    layers = [*audio.layers, *encoder.layer, *core.visual.blocks]
    parked = {id(p) for layer in layers for p in layer.parameters()}
    ancestors = {model, core, core.visual, core.visual.blocks, audio, audio.layers,
                 audio.qformer, audio.qformer.bert, encoder, encoder.layer}
    _move_resident(model, device, layers, ancestors)

    def flush(*_):
        torch.mps.synchronize()
        torch.mps.empty_cache()

    flush()
    check(model, device, parked)

    def activate(layer, args):
        layer.to(device)
        check(layer, device)

    def park(layer, *_):
        layer.to(cpu)
        check(layer, cpu)

    for layer in layers:
        park(layer)
        layer.register_forward_pre_hook(activate)
        layer.register_forward_hook(park, always_call=True)
    flush()
    audio.register_forward_pre_hook(flush)
    core.visual.register_forward_pre_hook(flush)
    audio.register_forward_hook(flush)

    # 仅长序列预填充逐层归还临时工作区，单 token 解码不逐层同步。
    def prefill(module, args, kwargs=None):
        x = kwargs.get('inputs_embeds') if kwargs else None
        if x is None and args:
            x = args[0]
        if x is not None and x.shape[1] > 1:
            flush()

    core.language_model.register_forward_pre_hook(prefill, with_kwargs=True)
    for layer in core.language_model.layers:
        layer.register_forward_pre_hook(prefill)

# 同一投影供独立 worker、热槽和 UI 使用，不改握手或推理协议中的原始字段。
_PUBLIC_NAME = re.compile(r'[A-Za-z0-9 .()+®™-]{1,128}')
_PRIVATE_NAME = re.compile(
    r'GPU-|MIG-|[0-9a-f]{8}-[0-9a-f]{4}-|[0-9a-f]{16}|'
    r'\b(?:uuid|serial|token|secret|api[- ]?key|password|bearer)\b|\bsk-', re.I)
_DIAGNOSTIC_TAGS = {
    'device': ('cpu', 'cuda:0', 'mps:0'),
    'dtype': ('torch.bfloat16', 'torch.float16', 'torch.float32'),
    'mode': ('text', 'video', 'video_audio', 'image_pair', 'audio', 'images'),
    'skip_reason': ('no_audio_stream', 'outside_audio_stream', 'digital_silence'),
    'attention': ('sdpa',),
    'task_protocol': ('win-cuda-v1', 'native-local-v1'),
    'offline': ('seccomp:socket,execve,execveat', 'seatbelt:network,exec,fork+python-audit',
                'win32:no-child+python-audit:socket,exec'),
}
_DIAGNOSTIC_METRICS = frozenset('''pid dependencies_pid snapshot_pid generation warm_generation
    calls cache_size cache_hit model_cache_hit dependencies_cache_hit prefetched load_s queue_s
    prefetch_wait_s activation_s torch_setup_s av_transformers_s processor_s model_setup_s snapshot_s
    snapshot_wait_s prefetch_snapshot_s prefetch_import_s load_peak_reserved_mib total_mib budget_mib
    free_before_mib free_after_mib peak_allocated_mib peak_reserved_mib reserved_before_mib peak_rss_mib
    rss_limit_mib allocator_fraction mps_allocated_bytes mps_driver_bytes mps_limit_bytes start end
    has_audio source_has_audio outside_audio_stream sampled_windows evidence_seconds media_s elapsed_s
    audio_samples decoded_samples audio_rms audio_tokens audio_duration effective_audio_tokens
    padding_audio_tokens audio_window_seconds window_count inferred_windows max_window_samples
    max_window_audio_tokens input_tokens output_tokens batch_index batch_size media_reused
    lora_layers lora_merge_s vision_hit'''.split())
_DIAGNOSTIC_ARRAYS = ('grid', 'pts', 'pixel_range', 'media_windows', 'audio_window_samples',
                      'audio_ranges', 'audio_valid_bits')


def safe_model_name(value):
    if type(value) is not str or not _PUBLIC_NAME.fullmatch(value) or _PRIVATE_NAME.search(value):
        return ''
    name = ' '.join(value.split())
    # 先认枚举型号前缀，只接受末尾的产品类别 GPU，不让标点或空格拆开编号声明。
    if not name.startswith(('NVIDIA ', 'GeForce ', 'Quadro ', 'Tesla ', 'Apple ')):
        return ''
    compact = ''.join(c for c in name.removesuffix(' GPU').casefold() if c.isalnum())
    return '' if any(tag in compact for tag in ('gpu', 'uuid', 'cuda', 'mig')) else name


def _metric(value):
    return type(value) in (bool, int) or (type(value) is float and math.isfinite(value))


def _metric_array(value, depth=2):
    return (depth > 0 and type(value) in (list, tuple)
            and all(_metric(item) or _metric_array(item, depth - 1) for item in value))


def diagnostic_fields(data):
    """只允许已知标量、数字数组及枚举。未知的嵌套字段不能透传到任务日志。"""
    out = {}
    for key, choices in _DIAGNOSTIC_TAGS.items():
        value = data.get(key)
        if type(value) is str and value in choices:
            out[key] = value
    # 独立进程没有应用侧枚举记录。只保留结构化后端、精度和统计；不从自由文本还原型号。
    for key in _DIAGNOSTIC_METRICS:
        if _metric(value := data.get(key)):
            out[key] = value
    for key in _DIAGNOSTIC_ARRAYS:
        if _metric_array(value := data.get(key)):
            out[key] = value
    return out
