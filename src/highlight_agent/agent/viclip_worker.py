"""ViCLIP 离线视觉塔。仅由 viclip_runtime 通过独立 Python -IB 启动。"""
from contextlib import nullcontext
import ctypes
import errno
from functools import cache
import hashlib
import os
from pathlib import Path
import platform
import runpy
import signal
import stat
import struct
import sys
import zipfile


_ROOT = os.environ.get('HIGHLIGHT_RUNTIME_ROOT')
if _ROOT is not None and (not Path(_ROOT).is_absolute() or '..' in Path(_ROOT).parts):
    raise ValueError('HIGHLIGHT_RUNTIME_ROOT 必须是绝对路径，且不能包含 ..')
_MODEL = Path(_ROOT) / 'viclip' if _ROOT is not None else Path('/mnt/e/cache/highlight_viclip_runtime')
_LOCK = Path(_ROOT) / 'runtime/gpu.lock' if _ROOT is not None else Path('/mnt/e/cache/highlight_wemm/runtime/gpu.lock')
# OpenGVLab/ViCLIP-B-16-hf @ 8484a9cb5b1b86e43c3ded53abe7485f52d8b789
_WEIGHTS_SHA = 'af9cfba8b30a4d62fec6bf7a033f748514ae86d04bd53b3a47f17dd4c7af2741'
_WEIGHTS_SIZE = 598_452_684
_VISION_SHA = 'd4098f7dce2b572cdab8c02feb4e325e5e1f0891a4243dff5f5ea109c8ff04fd'
# viclip_vision.py + einops 0.8.1 / timm 1.0.22 的全部 .py，按相对路径排序。
_SOURCE_SHA = '5074eb19dcb6aca03c73395ab16752a9d117cf9780d59400e4bb4f7df7c08b3c'
_MIN_CUDA = 1 << 30  # FP32 视觉塔、BF16 副本及首批工作区的准入下限。
_check_visible = runpy.run_path(str(Path(__file__).with_name('model_devices.py')))['check_visible']


def _isolate(parent, lock):
    if sys.platform != 'linux':
        raise RuntimeError('ViCLIP 非 Linux 进程不能使用描述符隔离')
    import fcntl
    import resource
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        raise RuntimeError
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise RuntimeError
    if lock < -1:
        raise RuntimeError
    _check_visible(cpu=lock == -1)
    if lock >= 0:
        if _LOCK.resolve(strict=True) != _LOCK or not os.path.samestat(os.fstat(lock), _LOCK.stat()):
            raise RuntimeError
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # 连原生库也不能连网、开服务或运行编译器。隔离规则安装失败则拒绝启动。
    sec = runpy.run_path(str(Path(__file__).with_name('seccomp_loader.py')))['load_seccomp']()
    sec.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(sec.seccomp_init(0x7fff0000))
    if not ctx:
        raise RuntimeError
    try:
        for name in (b'socket', b'execve', b'execveat'):
            nr = sec.seccomp_syscall_resolve_name(name)
            if nr < 0 or sec.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0):
                raise RuntimeError
        if sec.seccomp_load(ctx):
            raise RuntimeError
    finally:
        sec.seccomp_release(ctx)


def _seal(file):
    import fcntl
    file.flush()
    fcntl.fcntl(file, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SHRINK |
                fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL)
    return f'/proc/self/fd/{file.fileno()}'


def _snapshot(code, weights):
    # 实际导入和推理只读取同一次校验的匿名快照。不向 sys.path 暴露模型根目录、
    # 可替换的 .pyc、其它厂商包或任何未经校验的文件。
    files = [_MODEL / 'viclip_vision.py']
    for package in ('einops', 'timm'):
        files.extend((_MODEL / 'vendor' / package).rglob('*.py'))
    digest = hashlib.sha256()
    with zipfile.ZipFile(code, 'w') as archive:
        for path in sorted(files):
            if path.resolve(strict=True) != path or not path.is_file():
                raise ValueError
            name = path.relative_to(_MODEL).as_posix()
            data = path.read_bytes()
            sha = hashlib.sha256(data)
            if name == 'viclip_vision.py' and sha.hexdigest() != _VISION_SHA:
                raise ValueError
            digest.update(name.encode() + b'\0' + sha.digest())
            archive.writestr(name.removeprefix('vendor/'), data)
    if digest.hexdigest() != _SOURCE_SHA:
        raise ValueError
    path = _MODEL / 'viclip.safetensors'
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size != _WEIGHTS_SIZE:
        raise ValueError
    digest = hashlib.sha256()
    with path.open('rb') as src:
        while block := src.read(4 << 20):
            digest.update(block)
            weights.write(block)
    if digest.hexdigest() != _WEIGHTS_SHA:
        raise ValueError
    return _seal(code), _seal(weights)


def _native_snapshot():
    # 原生平台没有封印 memfd。一次读取为不可变 bytes，验证和反序列化使用
    # 同一对象，绝不按原路径重开、映射可变权重或执行模型目录里的代码。
    path = _MODEL / 'viclip.safetensors'
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError
    with path.open('rb') as src:
        info = os.fstat(src.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != _WEIGHTS_SIZE:
            raise ValueError
        data = src.read(_WEIGHTS_SIZE)
        if len(data) != _WEIGHTS_SIZE or src.read(1) or hashlib.sha256(data).hexdigest() != _WEIGHTS_SHA:
            raise ValueError
    return data


def _vision_tower():
    """固定为上述快照的 clip_joint_b16.eval()，不引入训练、注册和文本依赖。"""
    from collections import OrderedDict
    import torch
    from torch import nn

    width = 768

    # 仅用于严格加载完整快照的评估塔。保留各层本来的形状和前向，省去
    # 即将被全部覆盖的大矩阵随机初始化；不改全局 torch 初始化函数。
    class CheckpointLinear(nn.Linear):
        def reset_parameters(self):
            pass

    class CheckpointAttention(nn.MultiheadAttention):
        def _reset_parameters(self):
            pass

    class QuickGELU(nn.Module):
        def forward(self, x):
            return x * torch.sigmoid(1.702 * x)

    class ResidualAttentionBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = CheckpointAttention(width, 12)
            self.ln_1 = nn.LayerNorm(width)
            self.mlp = nn.Sequential(OrderedDict(
                c_fc=CheckpointLinear(width, width * 4), gelu=QuickGELU(),
                c_proj=CheckpointLinear(width * 4, width)))
            self.ln_2 = nn.LayerNorm(width)

        def forward(self, x):
            # eval 下 DropPath / Dropout 为恒等，checkpoint_num=0。
            q = self.ln_1(x)
            x = x + self.attn(q, q, q, need_weights=False)[0]
            return x + self.mlp(self.ln_2(x))

    class VisionTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            patch = (1, 16, 16)
            self.conv1 = nn.Conv3d(3, width, patch, stride=patch, bias=False)
            self.class_embedding = nn.Parameter(torch.empty(width))
            self.positional_embedding = nn.Parameter(torch.empty(197, width))
            self.ln_pre = nn.LayerNorm(width)
            self.temporal_positional_embedding = nn.Parameter(torch.empty(1, 8, width))
            blocks = nn.Sequential(*(ResidualAttentionBlock() for _ in range(12)))
            self.transformer = nn.Sequential(OrderedDict(resblocks=blocks))
            self.ln_post = nn.LayerNorm(width)
            self.proj = nn.Parameter(torch.empty(width, 512))

        def forward(self, x):
            if x.device.type == 'mps':
                # 时间核与步长均为 1。按帧使用同一份权重，不依赖 MPS 的 3D 卷积。
                b, c, t, h, w = x.shape
                frames = x.transpose(1, 2).reshape(b * t, c, h, w)
                patches = nn.functional.conv2d(frames, self.conv1.weight.squeeze(2), stride=16)
                x = patches.reshape(b, t, *patches.shape[1:]).transpose(1, 2)
            else:
                x = self.conv1(x)
            b, c, t, h, w = x.shape
            x = x.permute(0, 2, 3, 4, 1).reshape(b * t, h * w, c)
            cls = self.class_embedding.to(x.dtype) + x.new_zeros((b * t, 1, c))
            x = torch.cat((cls, x), dim=1) + self.positional_embedding.to(x.dtype)
            cls = x[:b, :1]
            # 与原塔相同：每个空间位置内按时间排列，所有帧联合做注意力。
            x = x[:, 1:].reshape(b, t, h * w, c).transpose(1, 2).reshape(b * h * w, t, c)
            temporal = self.temporal_positional_embedding
            x = x + (temporal.mean(1) if t == 1 else temporal)
            x = torch.cat((cls, x.reshape(b, h * w * t, c)), dim=1)
            x = self.transformer(self.ln_pre(x).permute(1, 0, 2))
            return self.ln_post(x)[0] @ self.proj

    return VisionTransformer()


def _load(code, weights):
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    # Linux 源码快照仍须完整校验和封印。两条路径都只执行内置视觉塔。
    with torch.device('cpu'):
        model = _vision_tower()
    prefix = 'vision_encoder.'
    if isinstance(weights, bytes):
        from safetensors.torch import load
        state = {k.removeprefix(prefix): v for k, v in load(weights).items() if k.startswith(prefix)}
    else:
        from safetensors import safe_open
        # Linux 张量继续持有已封印 memfd 映射，免去额外的整塔主存副本。
        with safe_open(weights, framework='pt', device='cpu') as tensors:
            state = {k.removeprefix(prefix): tensors.get_tensor(k)
                     for k in tensors.keys() if k.startswith(prefix)}
    if (state.keys() != model.state_dict().keys() or
            any(t.dtype != torch.float32 for t in state.values())):
        raise ValueError
    model.load_state_dict(state, strict=True, assign=True)
    if code in sys.path or (os.environ['CUDA_VISIBLE_DEVICES'] and torch.cuda.is_initialized()):
        raise RuntimeError
    return model.eval()


@cache
def _cuda_policy():
    # 独立 -IB 进程只加载同包的标准库脚本，不导入应用或初始化 CUDA。
    return runpy.run_path(str(Path(__file__).with_name('wemm_worker.py')))


def _preflight():
    """NVML 不受 CUDA_VISIBLE_DEVICES 重排影响，必须按完整 UUID 查询所选整卡。"""
    target = _check_visible().encode('ascii')
    nv = (ctypes.WinDLL('nvml.dll', winmode=0x800) if sys.platform == 'win32'
          else ctypes.CDLL('libnvidia-ml.so.1'))  # Windows 只从 System32 加载
    if nv.nvmlInit_v2():
        raise RuntimeError
    try:
        device = ctypes.c_void_p()
        identity = ctypes.create_string_buffer(96)
        memory = (ctypes.c_uint64 * 3)()  # nvmlMemory_t: total, free, used
        if (nv.nvmlDeviceGetHandleByUUID(target, ctypes.byref(device)) or
                nv.nvmlDeviceGetUUID(device, identity, len(identity)) or
                identity.value.lower() != target.lower() or
                nv.nvmlDeviceGetMemoryInfo(device, ctypes.byref(memory))):
            raise RuntimeError
        total, free, used = memory
        if (max(free, used) > total
                or _cuda_policy()['_cuda_capacity'](total, min(free, total - used)) < _MIN_CUDA):
            raise RuntimeError
    finally:
        nv.nvmlShutdown()


def _configure(cuda):
    if cuda.device_count() != 1 or not cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError
    budget = _cuda_policy()['_Budget'](cuda, minimum=_MIN_CUDA)
    budget.begin()
    return budget


class _GPUUnavailable(RuntimeError):
    pass


def _headroom(budget, *, before=False):
    try:
        if before:
            # ViCLIP 回报整个进程的累计峰值，包括加载和前面各批。
            budget.begin(reset_peaks=False)
        allocated, reserved, free, _ = budget.audit()
        return allocated, reserved, budget.limit, budget.total, budget.free_before, budget.reserved_before, free
    except (RuntimeError, OSError, AttributeError, AssertionError):
        raise _GPUUnavailable from None


def _require_mps(tensor, torch):
    if tensor.device.type != 'mps' or tensor.dtype != torch.float32:
        raise ValueError('ViCLIP MPS 设备或精度异常')


def _encode(model, pixels, device, mean, std):
    import torch
    x = torch.from_numpy(pixels).to(device).float().div_(255.).sub_(mean).div_(std)
    x = x.permute(0, 4, 1, 2, 3).contiguous()
    if device == 'mps':
        _require_mps(x, torch)
    features = model(x)
    if device == 'mps':
        _require_mps(features, torch)
    features = features.float()
    norms = torch.linalg.vector_norm(features, dim=-1, keepdim=True)
    if tuple(features.shape) != (len(pixels), 512) or not (torch.isfinite(norms) & (norms > 0)).all():
        raise FloatingPointError
    return (features / norms).cpu().numpy().astype('<f4', copy=False)


def _serve(model, fd, gpu, output, *, mps=None):
    import numpy as np
    import torch
    if mps is not None and (gpu or fd is not None):
        raise ValueError
    device = 'mps' if mps is not None else 'cuda:0' if gpu else 'cpu'
    try:
        if gpu:
            _preflight()
            _check_visible(torch.cuda)
            budget = _configure(torch.cuda)
        if mps is not None:
            mps['configure_mps'](torch)
            model.to(device=device, dtype=torch.float32)
            for tensor in (*model.parameters(), *model.buffers()):
                _require_mps(tensor, torch)
        else:
            model.to(device)
        mean = torch.tensor([.485, .456, .406], device=device)
        std = torch.tensor([.229, .224, .225], device=device)
        if mps is not None:
            _require_mps(mean, torch)
            _require_mps(std, torch)
    except (RuntimeError, OSError, AttributeError, AssertionError):
        if gpu:
            raise _GPUUnavailable from None
        raise
    precision = torch.autocast('cuda', dtype=torch.bfloat16) if gpu else nullcontext()
    sequence = 0
    with torch.inference_mode(), precision:
        while request := sys.stdin.buffer.read(1):
            n = request[0]
            if not 1 <= n <= (1 if mps is not None else 4):
                raise ValueError
            pixels = np.empty((n, 8, 224, 224, 3), np.uint8)
            if fd is None:
                if sys.stdin.buffer.readinto(pixels) != pixels.nbytes:
                    raise ValueError
            elif os.preadv(fd, [pixels], 0) != pixels.nbytes:
                raise ValueError
            if gpu:
                _headroom(budget, before=True)
            if mps is not None:
                mps['check_mps'](torch)
            try:
                vectors = _encode(model, pixels, device, mean, std)
            except RuntimeError as exc:
                if gpu and isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise _GPUUnavailable from None
                raise
            if mps is not None:
                torch.mps.synchronize()
                stats = mps['check_mps'](torch)
                sequence += 1
                # MPS 仅有同步后的采样值，绝不当作 CUDA 分配器峰值。
                usage = tuple(stats[k] for k in ('mps_allocated_bytes', 'mps_driver_bytes', 'mps_limit_bytes'))
                if any(type(value) is not int for value in usage):
                    raise ValueError
                output.write(struct.pack('<Q8sQQQQ', os.getpid(), b'MPS-F32\x01', sequence, *usage))
            else:
                receipt = struct.pack('<7Q', *_headroom(budget)) if gpu else struct.pack('<QQ', 0, 0)
                if fd is None:
                    output.write(struct.pack('<Q', os.getpid()))
                output.write(receipt)
            output.write(vectors.tobytes())
            output.flush()


def _offline(event, args):
    # 原生系统没有 Linux seccomp。额外拦截 Python 侧联网及派生进程，
    # 不将审计钩子当作原生扩展的沙箱；模型目录始终仅提供固定哈希的数据。
    if event in ('socket.__new__', 'socket.connect', 'socket.getaddrinfo', 'socket.bind',
                 'subprocess.Popen', 'os.exec', 'os.spawn', 'os.posix_spawn', 'os.system'):
        raise PermissionError


def _native_main():
    global _native_lease  # 一次性进程持有到退出；包括设备清理和异常退出路径。
    stage = 20
    try:
        parent, kind = sys.argv[1:]
        parent = int(parent)
        arm = sys.platform == 'darwin' and platform.machine().lower() == 'arm64'
        mps = kind == 'mps'
        if (_ROOT is None or not sys.flags.isolated or not sys.flags.dont_write_bytecode
                or kind not in ('cpu', 'cuda', 'mps') or (kind == 'cuda' and sys.platform != 'win32')
                or (mps and (not arm or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0'))):
            raise RuntimeError
        gpu = kind == 'cuda'
        _check_visible(cpu=not gpu)
        native = runpy.run_path(str(Path(__file__).with_name('native_runtime.py')))
        native['watch_parent'](parent)
        if arm:
            runpy.run_path(str(Path(__file__).with_name('wemm_native.py')))['_seatbelt']()
        sys.addaudithook(_offline)
        with os.fdopen(os.dup(1), 'wb') as output:
            os.dup2(2, 1)
            if gpu:
                stage = 21
                _native_lease = native['acquire_gpu'](Path(_ROOT), parent)
                if _native_lease is None:
                    raise RuntimeError
                _preflight()
            elif mps:
                try:
                    _native_lease = native['acquire_mps'](Path(_ROOT), parent, timeout=600)
                except (native['MpsUnavailable'], TimeoutError):
                    return 26
                if type(_native_lease) is not int or _native_lease < 0:
                    raise RuntimeError
            # 为不可变快照、反序列化、Torch 和四片前向预留主存。
            stage = 23
            if native['available_ram']() < 3_000_000_000:
                raise MemoryError
            stage = 22
            weights = _native_snapshot()
            stage = 23
            model = _load(None, weights)
            del weights
            stage = 24
            try:
                _serve(model, None, gpu, output, mps=native if mps else None)
            except RuntimeError as exc:
                if mps and (isinstance(exc, native['MpsUnavailable']) or native['is_mps_error'](exc)):
                    return 26
                raise
        return 0
    except _GPUUnavailable:
        return 21
    except MemoryError:
        return 25
    except Exception:
        return stage


def _main():
    if sys.platform in ('win32', 'darwin'):
        return _native_main()
    # 错误只用退出码传递，库输出和异常信息不进入应用。GPU 失败必须等进程退出，
    # 自动模式由父进程重启同一视觉塔，不能留着 CUDA 上下文继续推理。
    stage = 20
    try:
        parent, fd, lock = map(int, sys.argv[1:])
        _isolate(parent, lock)
        # 导入推理库前先拒绝显存紧张的设备。加载权重可能很慢，上卡前还要复查。
        if lock >= 0:
            stage = 21
            _preflight()
            stage = 20
        flags = os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING
        with os.fdopen(os.dup(1), 'wb') as output, \
                os.fdopen(os.memfd_create('viclip-code', flags), 'w+b') as code:
            os.dup2(2, 1)
            stage = 22
            with os.fdopen(os.memfd_create('viclip-weights', flags), 'wb') as weights:
                # 在隔离生效后让完整校验与受信任环境的 torch 导入重叠。线程继承
                # seccomp，必须取到两份已封印快照并回收线程，才允许加载模型。
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=1) as pool:
                    verified = pool.submit(_snapshot, code, weights)
                    stage = 23
                    import torch
                    if lock >= 0 and torch.cuda.is_initialized():
                        raise RuntimeError
                    stage = 22
                    source, checkpoint = verified.result()
                stage = 23
                model = _load(source, checkpoint)
            stage = 24
            try:
                _serve(model, fd, lock >= 0, output)
            except _GPUUnavailable:
                return 21
        return 0
    except Exception:
        return stage


if __name__ == '__main__':
    sys.exit(_main())