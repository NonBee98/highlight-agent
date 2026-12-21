"""视频预处理：质量过滤、初切、净片相邻片段视觉合并。

各项过滤独立开关，黑屏、静止、模糊、乱移、近重复区间取并集后求补集。
场景、智能镜头、运动切点在原片好区间内初切；编码关键帧只从拼接后的净片提取。
启用合并时，拼接好区间时旁路抽帧，之后只在净时间轴上调整切点，不增删视频内容。

产出（run_dir/preprocess/ 下）：
- cleaned.mp4    好区间顺序拼接（原 fps、原分辨率、音视频同步）
- clips.json     cleaned 时间轴上的预切段 [{"idx","start","end"}]
- mapping.json   恒等映射 [{proxy_time, orig_time}]（下游兼容用）
- stats.json     原始时长 → 各原因剔除秒数 → 干净时长 → 段数/平均段长
"""
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from bisect import bisect_left, bisect_right
from contextlib import ExitStack, contextmanager, redirect_stdout
from contextvars import ContextVar
from functools import wraps
from itertools import accumulate, pairwise
from numbers import Real
from pathlib import Path


_ROOT = os.environ.get('HIGHLIGHT_RUNTIME_ROOT')
if _ROOT is not None and (not Path(_ROOT).is_absolute() or '..' in Path(_ROOT).parts):
    raise ValueError('HIGHLIGHT_RUNTIME_ROOT 必须是绝对路径，且不能包含 ..')
_GPU_LOCK = Path(_ROOT) / 'runtime/gpu.lock' if _ROOT is not None else Path('/mnt/e/cache/highlight_wemm/runtime/gpu.lock')


def _check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("预处理已取消")


class ModelPreparationError(RuntimeError):
    """仅传递安装器可公开的提示，不包含底层请求、文件路径或异常原文。"""


def _prepare_model(cancel_event, key):
    # 只有发起作业的入口能授予下载权限；普通调用和预读始终只用本地文件。
    _check_cancel(cancel_event)
    ensure = getattr(cancel_event, 'ensure_model', None)
    if ensure is not None:
        ensure(key)
        _check_cancel(cancel_event)


class _TransNetUnavailable(Exception):
    """只有硬件准入、算子或分配故障才允许自动模式尝试下一个候选。"""


@contextmanager
def _transnet_lease(cancel_event=None):
    if sys.platform != "linux":
        raise accel.DeviceError("智能镜头切的 CUDA 推理仅支持 Linux，请使用 CPU。")
    import fcntl
    if _GPU_LOCK.resolve() != _GPU_LOCK:
        raise accel.DeviceError("智能镜头切显卡锁路径异常")
    _GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with _GPU_LOCK.open("a") as lease:
        deadline = time.monotonic() + 600
        while True:
            _check_cancel(cancel_event)
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("智能镜头切等待本地 GPU 超时")
                time.sleep(.1)
        # 父子共用同一打开文件描述；只 close，不能 LOCK_UN 提前解除另一方的锁。
        yield lease.fileno()


@contextmanager
def _transnet_device(torch, *, lease_fd=None):
    """没有继承并校验通过的单卡租约时只能用 CPU，不查询 CUDA。"""
    if lease_fd in (None, -1):
        yield "cpu"
        return

    try:
        _check_visible(torch.cuda)
        # 给 CUDA 上下文、工作区和系统留余量。预算只约束本次 TransNetV2。
        free, total = torch.cuda.mem_get_info(0)
        budget = min(4 * 1024 ** 3, free - 1024 ** 3)
        if budget < 512 * 1024 ** 2:
            raise _TransNetUnavailable
        torch.cuda.set_per_process_memory_fraction(budget / total, device=0)
    except (RuntimeError, OSError, AttributeError, AssertionError):
        raise _TransNetUnavailable from None
    try:
        yield "cuda:0"
    finally:
        torch.cuda.empty_cache()


def _transnet_frames(video, threshold, *, lease_fd=None, mps=None):
    import torch
    if sys.platform == 'darwin' and platform.machine().lower() == 'arm64':
        # TransNetV2 1.0.5 moves inputs to self.device. Calling .to() alone
        # does not update that field, and its default auto selector skips MPS.
        # 1.0.5 changes an environment flag and warning filters at import.
        # torch is already initialized with fallback disabled in this worker.
        import warnings
        previous = os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')
        try:
            with warnings.catch_warnings():
                from transnetv2_pytorch import TransNetV2
        finally:
            if previous is None:
                os.environ.pop('PYTORCH_ENABLE_MPS_FALLBACK', None)
            else:
                os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = previous
        device = 'mps' if mps else 'cpu'
        try:
            if mps:
                mps['configure_mps'](torch)
            model = TransNetV2(device=device).eval()
            if (str(model.device) not in (device, device + ':0')
                    or any(param.device.type != device for param in model.parameters())):
                raise RuntimeError('智能镜头切设备不匹配')
            if mps:
                mps['check_mps'](torch)
            with torch.no_grad():
                shots = model.detect_scenes(video, threshold=threshold)
            if mps:
                mps['check_mps'](torch)
        except RuntimeError as exc:
            if mps and mps['is_mps_error'](exc):
                raise _TransNetUnavailable from None
            raise
        return [float(s['start_frame']) for s in (shots or [])[1:] if s.get('start_frame', 0) > 0]
    with _transnet_device(torch, lease_fd=lease_fd) as device:
        from transnetv2_pytorch import TransNetV2
        model = TransNetV2()
        try:
            try:
                model = model.to(device)
            except RuntimeError:
                if device == "cuda:0":
                    raise _TransNetUnavailable from None
                raise
            model = model.eval()
            with torch.no_grad():
                shots = model.detect_scenes(video, threshold=threshold)
            return [float(s["start_frame"]) for s in (shots or [])[1:]
                    if s.get("start_frame", 0) > 0]
        except RuntimeError as exc:
            if device == "cuda:0" and isinstance(exc, torch.cuda.OutOfMemoryError):
                raise _TransNetUnavailable from None
            raise
        finally:
            del model


def _transnet_worker_init(parent, lease_fd):
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode or lease_fd < -1:
        raise RuntimeError("智能镜头切进程未隔离")
    if sys.platform == "linux":
        import ctypes
        # PR_SET_PDEATHSIG；再查父 PID，覆盖 exec 到安装信号之间的竞态。
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
            raise RuntimeError("智能镜头切父进程已退出或无法设置退出保护")
    if sys.platform != "linux" and lease_fd != -1:
        raise RuntimeError("智能镜头切的 CUDA 推理仅支持 Linux")
    _check_visible(cpu=lease_fd == -1)
    if lease_fd == -1:
        return

    import fcntl
    os.set_inheritable(lease_fd, False)  # 不传给后续启动的解码器
    if (_GPU_LOCK.resolve(strict=True) != _GPU_LOCK or
            not os.path.samestat(os.fstat(lease_fd), _GPU_LOCK.stat())):
        raise RuntimeError("智能镜头切 GPU 锁文件不匹配")
    # 在继承的同一个 FD 上确认独占，不重新 open，也不在模型返回时释放。
    fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


# 只运行独立的模型入口，不导入应用、配置或 UI。先校验租约再导入 torch。
if __name__ == "__main__":
    import runpy
    helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_devices.py")
    _check_visible = runpy.run_path(helper)["check_visible"]
    parent, fd = (os.getppid(), -1) if len(sys.argv) == 3 else map(int, sys.argv[1:3])
    if len(sys.argv) == 3:  # 原独立入口没有租约，强制只在这个子进程用 CPU。
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    mps = None
    try:
        _transnet_worker_init(parent, fd)
        if len(sys.argv) == 6 and sys.argv[3] == 'mps':
            if fd != -1 or not _ROOT:
                raise RuntimeError('智能镜头切设备未隔离')
            mps = runpy.run_path(str(Path(helper).with_name('native_runtime.py')))
            mps['watch_parent'](parent)
            # A separate flag, never a CUDA mask/descriptor. Keep until exit.
            _mps_fd = mps['acquire_mps'](Path(_ROOT), parent)
        elif len(sys.argv) not in (3, 5):
            raise RuntimeError('智能镜头切设备参数无效')
    except (RuntimeError, OSError, ValueError):
        raise SystemExit(20) from None
    try:
        with redirect_stdout(sys.stderr):
            frames = _transnet_frames(sys.argv[-2], float(sys.argv[-1]), lease_fd=fd, mps=mps)
    except _TransNetUnavailable:
        raise SystemExit(21) from None
    print(json.dumps(frames, allow_nan=False))
    raise SystemExit(0)

from . import acceleration as accel
from . import tools as T
from .config import RUNS_DIR
from .model_devices import check_visible as _check_visible, model_devices, native_ai_issue
from ..bootstrap import transnet_python

# 预切片方式
STRATEGIES = ["scene_cut", "keyframe_cut", "smart_cut", "motion_cut"]
STRATEGY_LABELS = {"scene_cut": "按场景变换切", "keyframe_cut": "按关键帧切",
                   "smart_cut": "智能镜头切（AI）", "motion_cut": "运动分析切"}


def _transnet_attempt(video, threshold, mask, cancel_event, *, mps=False):
    _check_cancel(cancel_event)
    if mps and (mask or not accel.apple_silicon() or not _ROOT):
        raise accel.DeviceError('智能镜头切 MPS 运行环境无效')
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR", "LD_LIBRARY_PATH",
                                     "OMP_NUM_THREADS",
                                     "OPENBLAS_NUM_THREADS", "SYSTEMROOT") if k in os.environ}
    if _ROOT is not None:
        env["HIGHLIGHT_RUNTIME_ROOT"] = _ROOT
    env.update(CUDA_VISIBLE_DEVICES=mask, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if mps:
        env['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
    # 先入栈租约，后入栈 Popen：包括异常回收在内，必须先 wait/reap，再关父 FD。
    with ExitStack() as stack:
        fd = -1
        if mask:
            try:
                fd = stack.enter_context(_transnet_lease(cancel_event))
            except (InterruptedError, TimeoutError):
                raise
            except OSError:
                raise accel.DeviceError("智能镜头切无法取得显卡锁") from None
        _check_cancel(cancel_event)
        # Keep the venv launcher path, not the target of its Python symlink.
        cmd = [str(transnet_python() or sys.executable), "-I", "-B", os.path.abspath(__file__),
               str(os.getpid()), str(fd), *(["mps"] if mps else []), video, str(threshold)]
        proc = stack.enter_context(subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, errors="replace", env=env, start_new_session=True,
            pass_fds=(fd,) if fd >= 0 else ()))
        try:
            while True:
                _check_cancel(cancel_event)
                try:
                    stdout, _ = proc.communicate(timeout=.2)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            # 包括解码、推理和退出过程中的取消。只回收本次新建的进程组。
            if proc.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                except ProcessLookupError:
                    pass
            proc.wait()
    _check_cancel(cancel_event)
    if proc.returncode == 20:
        raise accel.DeviceError("智能镜头切设备隔离启动失败")
    if proc.returncode == 21 and (mask or mps):
        raise _TransNetUnavailable
    if proc.returncode:
        raise RuntimeError("智能镜头切失败，请检查本地模型、依赖和视频")
    return json.loads(stdout)


def extract_transnet_cuts(video, threshold=0.5, *, cancel_event=None):
    """先取任务设备快照；沿用 detect_scenes 的起始帧 / fps。"""
    _check_cancel(cancel_event)
    if sys.platform == 'win32' or (sys.platform == 'darwin' and not accel.apple_silicon()):
        # Windows 和 Intel Mac 仍只允许智能切 CPU 路径。
        if accel.bind(cancel_event) not in ("auto", "cpu"):
            raise accel.DeviceError("智能镜头切的 CUDA 推理仅支持 Linux，请选择自动或 CPU。")
        devices = ((accel._CPU, ""),)
    else:
        devices = model_devices(cancel_event)
    fallback = ''
    for device, mask in devices:
        try:
            if device.kind == 'mps':
                frames = _transnet_attempt(video, threshold, mask, cancel_event, mps=True)
            else:
                frames = _transnet_attempt(video, threshold, mask, cancel_event)
        except _TransNetUnavailable:
            _check_cancel(cancel_event)
            if device.kind == 'mps':
                fallback = 'MPS 不可用，改用 CPU'
            continue
        cuts = []
        if frames:
            fps = T.probe_video(video).get("fps") or 25.0
            cuts = sorted(set(round(frame / fps, 3) for frame in frames))
        _check_cancel(cancel_event)
        if cancel_event is not None:
            accel.note(cancel_event, "transnet", device, fallback)
        return cuts
    raise accel.DeviceError("智能镜头切所选显卡不可用或显存不足")

# 固定产物目录（每次重跑先清空再生成，UI「送入剪辑」引用这里）
PREPROCESS_DIR = os.path.join(RUNS_DIR, "preprocess_latest")

# 规则链默认参数
DEFAULTS = {
    "scene_threshold": 0.3,  # scene_cut：场景切换分数阈值
    "use_black": True,       # 黑屏剔除开关
    "black_pix_th": 0.10,    # blackdetect pix_th：像素亮度阈值
    "black_min_d": 0.1,      # blackdetect d：最短黑屏时长（秒）
    "use_freeze": True,      # 静止剔除开关
    "freeze_min_d": 1.5,     # freezedetect d：最短静止时长（秒）
    "freeze_noise": 0.001,   # freezedetect n：噪声容差
    "use_blur": True,        # 模糊剔除开关
    "blur_th": 0.15,         # blurdetect 阈值：blur < blur_th 记为模糊
    "blur_min_d": 0.5,       # 模糊最短持续时长（秒）
    "use_motion": False,
    "motion_sensitivity": 0.5,
    "repeat_strength": 0.0,  # 光流近重复剔除，独立于乱移剔除，0 关闭
    "merge_threshold": 0.93,  # 初切后视觉合并的最低余弦相似度，0 也参与比较
    "merge_encoder": "mobilenet",  # none 保留初切；启用时头尾证据始终来自 MobileNet
    "target_clips": 0,       # 0 沿用阈值；正数改用相邻聚类，不为凑数拆片
    "min_clip_d": 1.0,       # 碎段并入相邻较长段的最小片段时长（秒）
    "max_clip_d": 0.0,
}

_RUN_LOCK = threading.Lock()
_ACTIVE_RUNS = set()
# Scope the frozen device to this synchronous pipeline, including sidecar
# retries. Never infer it from a mutable global UI preference mid-render.
_DEVICE_EVENT = ContextVar('preprocess_device', default=None)


def _media_run(cmd):
    event = _DEVICE_EVENT.get()
    if event is not None and accel.apple_silicon():
        return T._run(cmd, cancel_event=event)
    return T._run(cmd)


def _exclusive_run(func):
    """同一目录有任务写入时拒绝重入，不能等它完成后立刻清空其结果。"""
    @wraps(func)
    def guarded(video, run_dir=None, *args, **kwargs):
        _check_cancel(kwargs.get("cancel_event"))
        path = os.path.realpath(run_dir or PREPROCESS_DIR)
        with _RUN_LOCK:
            if path in _ACTIVE_RUNS:
                raise RuntimeError("该目录已有预处理任务，请等待完成后重试")
            _ACTIVE_RUNS.add(path)
        event = kwargs.get('cancel_event')
        token = _DEVICE_EVENT.set(event if event is not None else threading.Event())
        try:
            return func(video, run_dir, *args, **kwargs)
        except Exception:
            # 运动分析等旧接口可能用 RuntimeError 报告取消。
            _check_cancel(kwargs.get("cancel_event"))
            raise
        finally:
            _DEVICE_EVENT.reset(token)
            with _RUN_LOCK:
                _ACTIVE_RUNS.remove(path)
    return guarded


def prepare_preprocess_dir(run_dir=None):
    """返回预处理 run 目录。若是固定目录 PREPROCESS_DIR 则先清空再生成
    （shutil.rmtree 前严格校验路径相等，防误删）。"""
    run_dir = run_dir or PREPROCESS_DIR
    rp = os.path.abspath(run_dir)
    if rp == os.path.abspath(PREPROCESS_DIR) and os.path.isdir(rp):
        shutil.rmtree(rp)
    os.makedirs(rp, exist_ok=True)
    return rp


# ---------------------------------------------------------------- 规则检测

def _quality_pass(video, duration, *, black=None, freeze=None, blur=None):
    # 同一输入流只解码一次。每路独立 -vf/-f null，沿用单项扫描的自动选流和
    # 像素格式协商。串联时 blackdetect 会先将 RGB 转为 YUV，改变后两项结果。
    filters = []
    if black is not None:
        pix_th, min_d = black
        filters.append(f"blackdetect=d={min_d}:pix_th={pix_th}")
    if freeze is not None:
        noise, min_d = freeze
        filters.append(f"freezedetect=n={noise}:d={min_d}")
    if blur is not None:
        # 多路时只把模糊分数及其时间戳写到 stdout，隔离并行日志和其他元数据。
        output = ":key=lavfi.blur:file=-" if filters else ""
        filters.append("fps=4,blurdetect,metadata=mode=print" + output)
    cmd = ["ffmpeg", "-loglevel", "level+info", "-hwaccel", "none", "-i", video]
    for vf in filters:
        cmd.extend(["-vf", vf, "-an", "-f", "null", "-"])
    r = _media_run(cmd)
    # 解码错误（如帧校验失败）不一定导致非零退出。VFR 经空封装器舍入后的
    # DTS 重复不是输入错误：检测器在封装前已取得原始 PTS。
    error = re.search(r"^(?:\[(?!null @ )[^\]\n]+ @ [^\]\n]+\] )*"
                      r"\[(?:error|fatal|panic)\] .+", r.stderr, re.M)
    if r.returncode != 0 or error:
        raise RuntimeError(f"视频质量检测失败: {(error[0] if error else r.stderr)[-300:]}")

    black_iv = _detected_intervals(r.stderr, "black", duration) if black is not None else []
    freeze_iv = _detected_intervals(r.stderr, "freeze", duration) if freeze is not None else []
    blur_iv = []
    if blur is not None:
        metadata = r.stdout.splitlines()
        if len(filters) == 1:
            # 单项沿用原命令，兼容不能将 metadata 输出到管道的 FFmpeg。
            metadata.extend(line for line in _filter_lines(r.stderr, "metadata")
                            if line.startswith(("frame:", "lavfi.blur=")))
        if not metadata and "Output file is empty" not in r.stderr:
            raise ValueError("模糊检测未输出帧信息")
        blur_iv = _blur_intervals(metadata, *blur, duration)
    return black_iv, freeze_iv, blur_iv


def _filter_lines(log, name):
    # 只解析检测器日志，不把输入标签、文件名或其他滤镜的元数据当作区间。
    return re.findall(rf"^\[(?:Parsed_)?{name}(?:_\d+)? @ [^\]\n]+\] (?:\[info\] )?(.*)$", log, re.M)


def _detected_intervals(log, kind, duration):
    # 沿用原正则的冒号后紧跟数值规则，不能在提速时改变既有剔除范围。
    text = "\n".join(_filter_lines(log, kind + "detect"))
    starts = [float(x) for x in re.findall(rf"{kind}_start:([\d.]+)", text)]
    ends = [float(x) for x in re.findall(rf"{kind}_end:([\d.]+)", text)]
    return _pair_intervals(starts, ends, duration)


def detect_black(video, pix_th=DEFAULTS["black_pix_th"],
                 min_d=DEFAULTS["black_min_d"], duration=0.0):
    """blackdetect 黑屏区间列表 [(start, end)]。"""
    return _quality_pass(video, duration, black=(pix_th, min_d))[0]


def detect_freeze(video, noise=DEFAULTS["freeze_noise"],
                  min_d=DEFAULTS["freeze_min_d"], duration=0.0):
    """freezedetect 冻结/静止段区间列表 [(start, end)]。"""
    return _quality_pass(video, duration, freeze=(noise, min_d))[1]


def detect_blur(video, blur_th=DEFAULTS["blur_th"],
                min_d=DEFAULTS["blur_min_d"], duration=0.0):
    """blurdetect 模糊区间列表 [(start, end)]：blur < blur_th 且持续 ≥ min_d
    的连续区间。blur 越高越清晰、0=全糊。fps=4 抽帧分析提速。"""
    return _quality_pass(video, duration, blur=(blur_th, min_d))[2]


def _blur_intervals(metadata, blur_th, min_d, duration):
    # 帧头和分数必须配对；纯色帧的 ±nan 仍按旧逻辑跳过，不能算作清晰帧。
    series = []
    if len(metadata) % 2:
        raise ValueError("模糊检测帧信息不完整")
    for i in range(0, len(metadata), 2):
        header = re.fullmatch(r"frame:\s*\d+\s+pts:\s*-?\d+\s+pts_time:(\S+)\s*", metadata[i])
        score = re.fullmatch(r"lavfi\.blur=(\S+)", metadata[i + 1])
        if not header or not score:
            raise ValueError("模糊检测帧信息格式错误")
        t, b = float(header[1]), float(score[1])
        if t >= 0 and math.isfinite(t) and math.isfinite(b):
            series.append((t, b))
    iv, start = [], None
    for t, b in series:
        if b < blur_th:
            if start is None:
                start = t
        else:
            if start is not None:
                if t - start >= min_d:
                    iv.append((start, t))
                start = None
    if start is not None and duration - start >= min_d:
        iv.append((start, duration))
    return iv


def _scan_quality(video, duration, *, black, freeze, blur, cancel_event=None):
    """多项检测共享解码；联合扫描不成功则丢弃所有部分结果，逐项重试。"""
    _check_cancel(cancel_event)
    if sum(opt is not None for opt in (black, freeze, blur)) > 1:
        try:
            return _quality_pass(video, duration, black=black, freeze=freeze, blur=blur)
        except (InterruptedError, accel.DeviceError):
            raise
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError):
            _check_cancel(cancel_event)
    black_iv = detect_black(video, *black, duration) if black is not None else []
    _check_cancel(cancel_event)
    freeze_iv = detect_freeze(video, *freeze, duration) if freeze is not None else []
    _check_cancel(cancel_event)
    blur_iv = detect_blur(video, *blur, duration) if blur is not None else []
    return black_iv, freeze_iv, blur_iv


def _pair_intervals(starts, ends, duration):
    """把 start/end 日志配成区间；末尾未闭合的区间延伸到 duration。"""
    out = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else duration
        if e > s:
            out.append((s, min(e, duration)))
    return out


def _merge_intervals(ivs):
    """合并重叠/相接的区间。"""
    ivs = sorted(ivs)
    out = []
    for s, e in ivs:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _complement(bad, duration):
    """好区间 = [0, duration] 减去坏区间的补集。"""
    good, cur = [], 0.0
    for bs, be in sorted(bad):
        if bs > cur:
            good.append((cur, bs))
        cur = max(cur, be)
    if cur < duration:
        good.append((cur, duration))
    return [(s, e) for s, e in good if e - s > 0]


# ---------------------------------------------------------------- 切点提取

def _finite_time(value):
    if isinstance(value, bool):
        return None
    try:
        t = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return t if math.isfinite(t) else None


def _keyframe_pts(video):
    # nokey 仅作解码优化，部分解码器仍会输出非关键帧。时间原点与
    # ffmpeg 的 trim 一致，不能减去首个视频帧时间而消掉音视频偏移。
    r = _media_run(["ffprobe", "-v", "error", "-skip_frame", "nokey",
                "-select_streams", "v:0", "-show_entries",
                "frame=key_frame,pts_time,best_effort_timestamp_time:format=start_time",
                "-of", "json", video])
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe 关键帧探测失败: {r.stderr[-300:]}")
    data = json.loads(r.stdout)
    origin = _finite_time(data.get("format", {}).get("start_time")) or 0.0
    pts = set()
    for frame in data.get("frames", []):
        if not isinstance(frame, dict) or str(frame.get("key_frame")) != "1":
            continue
        t = _finite_time(frame.get("pts_time"))
        if t is None:
            t = _finite_time(frame.get("best_effort_timestamp_time"))
        if t is not None and t >= origin and math.isfinite(t - origin):
            pts.add(round(t - origin, 6))
    return sorted(pts)


def extract_iframes(video, out_dir, extract_jpg=True):
    """返回 (关键帧路径, 容器起点相对秒数)。只取切点时不生成图片。"""
    if not extract_jpg:
        return [], _keyframe_pts(video)
    # 抽图和取时间共用一次解码。按选中后的 n 关联文件，不能把缺图或
    # 无效时间后的图片前移。用微秒整数避免 showinfo 的 pts_time 丢精度。
    os.makedirs(out_dir, exist_ok=True)
    pattern = os.path.join(out_dir, "i_%05d.jpg")
    r = _media_run(["ffmpeg", "-y", "-hwaccel", "none", "-copyts", "-start_at_zero", "-skip_frame",
                "nokey", "-i", video, "-map", "0:v:0", "-vf",
                "select=key,settb=AVTB,showinfo", "-fps_mode", "passthrough",
                "-q:v", "3", pattern])
    if r.returncode != 0:
        raise RuntimeError(f"关键帧抽取失败: {r.stderr[-300:]}")
    images = {}
    for n, us in re.findall(r"\[Parsed_showinfo_\d+ [^\]]+\]\s+n:\s*(\d+)"
                            r"\s+pts:\s*(\d+)\s+.*?\biskey:1\b", r.stderr):
        path = os.path.join(out_dir, f"i_{int(n) + 1:05d}.jpg")
        if os.path.isfile(path):
            images.setdefault(int(us) / 1_000_000, path)
    if not images:
        raise RuntimeError("未探测到任何有效关键帧")
    pts = sorted(images)
    return [images[t] for t in pts], pts


def extract_scene_frames(video, out_dir,
                         threshold=DEFAULTS["scene_threshold"],
                         extract_jpg=True):
    """scene 场景切换：select='gt(scene,阈值)' 的切换点帧 pts。
    extract_jpg=False 时跳过解码抽帧只拿 pts（提速，切片只需要切点）。
    返回 (frame_paths, pts_list)（不含 t=0 起始帧）。"""
    if not extract_jpg:
        r = _media_run(["ffmpeg", "-hwaccel", "none", "-i", video,
                    "-vf", f"select='gt(scene,{threshold})',showinfo",
                    "-an", "-f", "null", "-"])
        pts = sorted(float(m) for m in
                     re.findall(r"pts_time:([\d.]+)", r.stderr))
        return [], pts
    os.makedirs(out_dir, exist_ok=True)
    pattern = os.path.join(out_dir, "s_%05d.jpg")
    r = _media_run(["ffmpeg", "-y", "-hwaccel", "none", "-i", video,
                "-vf", f"select='gt(scene,{threshold})',showinfo",
                "-fps_mode", "vfr", "-q:v", "4", pattern])
    if r.returncode != 0:
        # 阈值过高没有任何切换点时 image2 会报 "Nothing was written"——
        # 这不是错误，按空结果返回（交给保底逻辑处理）
        if "Nothing was written" in r.stderr:
            return [], []
        raise RuntimeError(f"场景切换帧抽取失败: {r.stderr[-300:]}")
    pts = [float(m) for m in re.findall(r"pts_time:([\d.]+)", r.stderr)]
    frames = [os.path.join(out_dir, f"s_{i + 1:05d}.jpg")
              for i in range(len(pts))]
    frames = [f for f in frames if os.path.exists(f)]
    return frames, pts[:len(frames)]


def _merge_fragments(bounds, min_clip_d):
    """仅处理一个连续好区间。连续短段攒够最短时长即在该切点结段。"""
    merged = []
    start = bounds[0]
    for i, end in enumerate(bounds[1:], 1):
        if round(end - start, 9) < min_clip_d:
            has_next = i + 1 < len(bounds)
            next_d = round(bounds[i + 1] - end, 9) if has_next else 0
            if has_next and next_d < min_clip_d:
                continue  # 下一段也短，先一起累积，不让前面长段吞掉整串
            # 孤立碎段或不足最短时长的余段，选较长邻居；等长优先前段。
            if merged and round(merged[-1][1] - merged[-1][0], 9) >= next_d:
                start = merged.pop()[0]
            elif has_next:
                continue
            # 两侧均无邻居时保留整个短区间。
        merged.append((start, end))
        start = end
    return merged


def _initial_pieces(cut_pts, duration, good, min_clip_d, max_clip_d):
    """切点和连续区间须在同一时间轴上。先等分过长段，合并碎段后再等分。"""
    bounds = sorted({0.0, round(duration, 3)} |
                    {round(p, 3) for p in cut_pts if 0 < p < duration})
    if max_clip_d > 0:
        split_bounds = set(bounds)
        for a, b in zip(bounds, bounds[1:]):
            span = round(b - a, 9)
            if span > max_clip_d:
                n = math.ceil(span / max_clip_d)
                split_bounds.update(round(a + (b - a) * i / n, 3)
                                    for i in range(1, n))
        bounds = sorted(split_bounds)
    # 直接在每个好区间内取切点；无切点也保留该区间，不跨剔除空档合并。
    merged = []
    for gs, ge in good:
        left = bisect_right(bounds, round(gs, 3))
        right = bisect_left(bounds, round(ge, 3))
        edges = [gs, *bounds[left:right], ge]
        merged.extend(_merge_fragments(edges, min_clip_d) if min_clip_d else pairwise(edges))
    if max_clip_d > 0:
        final_pieces = []
        for s, e in merged:
            n = max(1, math.ceil(round(e - s, 9) / max_clip_d))
            split_bounds = [round(s + (e - s) * i / n, 3)
                            for i in range(n + 1)]
            split_bounds[0], split_bounds[-1] = s, e
            final_pieces.extend(zip(split_bounds, split_bounds[1:]))
        merged = final_pieces
    return merged


# ---------------------------------------------------------------- 净片与相邻片段合并

_RAW_FRAME_BYTES = 160 * 96 * 3
_RAW_LIMIT = 1024 ** 3  # 单次旁路至多 1 GiB，超限不做部分视频的视觉判断


def _concat_filters(good, has_audio, prefix=""):
    filters, labels = [], []
    for i, (s, e) in enumerate(good):
        filters.append(f"[0:v]trim=start={s}:end={e},"
                       f"setpts=PTS-STARTPTS[{prefix}v{i}]")
        labels.append(f"[{prefix}v{i}]")
        if has_audio:
            filters.append(f"[0:a]atrim=start={s}:end={e},"
                           f"asetpts=PTS-STARTPTS[{prefix}a{i}]")
            labels.append(f"[{prefix}a{i}]")
    output = f"[{prefix}v]" + (f"[{prefix}a]" if has_audio else "")
    filters.append("".join(labels) +
                   f"concat=n={len(good)}:v=1:a={int(bool(has_audio))}{output}")
    return filters


def _render_cleaned(video, cleaned_path, good, has_audio, raw_path=None):
    filters = _concat_filters(good, has_audio)
    audio = ["-map", "[a]", "-c:a", "aac"] if has_audio else ["-an"]
    sidecar = []
    source = "[v]"
    if raw_path:
        # 共用一次解码；不要在主路 concat 后 split，否则 RGB 转换会丢失
        # HDR 环境光元数据。旁路沿用音视频共同计时，避免多段累积偏移。
        filters.extend(_concat_filters(good, has_audio, "sample"))
        if has_audio:
            filters.append("[samplea]anullsink")
        filters.append("[samplev]fps=4:start_time=0,"
                       "scale=160:96:force_original_aspect_ratio=decrease,"
                       "pad=160:96:(ow-iw)/2:(oh-ih)/2:color=0x7c7468,"
                       "format=rgb24[small]")
        sidecar = ["-frames:v", str(_RAW_LIMIT // _RAW_FRAME_BYTES),
                   "-map", "[small]", "-c:v", "rawvideo", "-threads:v", "1",
                   "-f", "rawvideo", raw_path]
    r = _media_run(["ffmpeg", "-y", "-hwaccel", "none", "-i", video, "-filter_complex", ";".join(filters),
                *sidecar, "-map", source, *audio, "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "20", "-pix_fmt", "yuv420p", cleaned_path])
    if r.returncode != 0 or not os.path.exists(cleaned_path):
        raise RuntimeError(f"视频转码失败: {r.stderr[-300:]}")


def _partition(clips, features, minimum, maximum, seams, *,
               merge_threshold=DEFAULTS["merge_threshold"], centers=None, candidate_centers=None):
    from .shot_merge import partition

    options = {} if centers is None else {"centers": centers}
    if candidate_centers is not None:
        options["candidate_centers"] = candidate_centers
    result = partition([dict(c) for c in clips], features, minimum, maximum,
                       seams=seams, threshold=merge_threshold, **options)
    return _checked_partition(clips, result)


def _checked_partition(clips, result, seams=()):
    # 聚类只许动剪点。拒绝净片上的空洞、重叠和首尾丢失。
    pos = 0.0
    for i, clip in enumerate(result, 1):
        if clip["idx"] != i or clip["start"] != pos or not clip["end"] > pos:
            raise ValueError("合并后的净片时间轴不连续")
        pos = clip["end"]
    if not result or pos != clips[-1]["end"]:
        raise ValueError("合并改变了净片总时长")
    if seams and not set(seams).issubset({0.0, *(c["end"] for c in result)}):
        raise ValueError("目标合并跨越了剔除接缝")
    return result


def _needs_visual_merge(clips, seams, maximum, target_clips, features=None, *, minimum=0):
    """目标模式不设余弦门槛；没有可合并的相邻对时也不必加载模型。"""
    if len(clips) <= max(1, target_clips):
        return False
    joins = set(seams)
    upper = max(1, round(maximum * 1000)) if maximum > 0 else 0
    if not target_clips:
        from .shot_merge import _VISUAL_SPAN_MS
        # 短段必须校正时，partition 还要用首尾特征判定向哪一侧合并。
        if any(round(c['end'] - c['start'], 9) < minimum for c in clips):
            return True
        upper = min(upper or _VISUAL_SPAN_MS, _VISUAL_SPAN_MS)
    for i in range(1, len(clips)):
        if clips[i]["start"] in joins:
            continue
        if upper and round(clips[i]["end"] * 1000) - round(clips[i - 1]["start"] * 1000) > upper:
            continue
        if features is None or (features[i - 1] is not None and features[i] is not None):
            return True
    return False


def _repair_target_lengths(clips, minimum, maximum, seams):
    # 原 partition 把保留接缝当作偏好。目标模式即使遇到孤立短段也不能跨缝。
    from .shot_merge import partition

    joins = set(seams)
    result = []
    start = 0
    for i, clip in enumerate(clips, 1):
        if i == len(clips) or clip["end"] in joins:
            for row in partition(clips[start:i], None, minimum, maximum):
                result.append(dict(row, idx=len(result) + 1))
            start = i
    return _checked_partition(clips, result, seams)


def _render_and_merge(video, cleaned_path, good, has_audio, clips, seams, minimum, maximum,
                      *, report, merge_threshold=DEFAULTS["merge_threshold"],
                      merge_encoder=DEFAULTS["merge_encoder"], target_clips=0, cancel_event=None):
    """clips 为 None 时等净片编码完成后按关键帧初切。只有旁路编码失败才重试主路。"""
    _check_cancel(cancel_event)
    disabled = merge_encoder == "none"
    if disabled:
        minimum, target_clips = 0.0, 0
    if clips is None:
        # 编码前还不知道有几个关键帧。除非确定只会有一段，否则同步保留旁路。
        end = round(sum(e - s for s, e in good), 3)
        sample = not disabled and (bool(seams) or end >= 2 * minimum or 0 < maximum < end)
    else:
        end = clips[-1]["end"]
        sample = not disabled and _needs_visual_merge(clips, seams, maximum, target_clips, minimum=minimum)
    features = None
    encoder = None
    fallback = ""
    stage = 'sidecar'
    reporting = False

    def notify(frac, desc):
        # 进度回调失败不应被当成模型故障降级。
        nonlocal reporting
        reporting = True
        report(frac, desc)
        reporting = False

    render_started = time.perf_counter()
    with ExitStack() as stack:
        raw_path = None
        if sample:
            out_dir = os.path.dirname(cleaned_path)
            try:
                size = math.ceil(end * 4) * _RAW_FRAME_BYTES
                if size >= min(_RAW_LIMIT, shutil.disk_usage(out_dir).free // 4):
                    raise RuntimeError("旁路抽帧超出临时空间预算")
                tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=out_dir, prefix=".shots-"))
                raw_path = os.path.join(tmp, "samples.rgb")
                _render_cleaned(video, cleaned_path, good, has_audio, raw_path)
            except (InterruptedError, accel.DeviceError):
                raise
            except Exception:
                fallback = "旁路抽帧失败，无法取出用于比较的画面。请检查剩余磁盘空间。"
                stack.close()
                raw_path = None
        _check_cancel(cancel_event)
        if raw_path is None:
            _render_cleaned(video, cleaned_path, good, has_audio)
            _check_cancel(cancel_event)

        rendered_at = time.perf_counter()
        report(.84 if clips is None else .89, f"转码完成，耗时 {rendered_at - render_started:.2f} 秒")
        started = rendered_at
        if clips is None:
            # 属于初切而非视觉合并：探测失败直接上报，不降级、不重编码。
            report(0.85, "正在查找用于分段的关键帧")
            _, pts = extract_iframes(cleaned_path, None, extract_jpg=False)
            _check_cancel(cancel_event)
            edges = [0.0, *seams, end]
            intervals = [(a, b) for a, b in zip(edges, edges[1:]) if a < b]
            pieces = _initial_pieces([*pts, *seams], end, intervals, minimum, maximum)
            clips = [{"idx": i, "start": s, "end": e} for i, (s, e) in enumerate(pieces, 1)]
            report(0.9, f"初切完成（{len(clips)} 段）")

            started = time.perf_counter()
            sample = not disabled and _needs_visual_merge(clips, seams, maximum, target_clips, minimum=minimum)
        if not sample:
            fallback = ""  # 不需要视觉合并，旁路失败也不算降级。
        elif raw_path:
            try:
                size = os.path.getsize(raw_path) if os.path.isfile(raw_path) else 0
                if not size or size % _RAW_FRAME_BYTES:
                    raise ValueError("旁路无完整样帧")
                if size // _RAW_FRAME_BYTES >= _RAW_LIMIT // _RAW_FRAME_BYTES:
                    raise ValueError("旁路抽帧达到上限")
                stage = 'mobile'
                from .shot_features import extract
                _prepare_model(cancel_event, 'mobile')
                notify(.90, "正在用 MobileNet 分析相邻切片的画面")
                features = extract(raw_path, [dict(c) for c in clips])
                if len(features) != len(clips) or sum(f is not None for f in features) < 2:
                    raise ValueError("可供比较的片段特征不足")
                if target_clips and not _needs_visual_merge(clips, seams, maximum, target_clips, features):
                    raise ValueError("可合并的相邻片段缺少视觉特征")
                if cancel_event is not None:
                    accel.note(cancel_event, "mobile", accel.Device("cpu", "CPU", "cpu", -1))
            except Exception as exc:
                if reporting or isinstance(exc, (InterruptedError, accel.DeviceError)):
                    raise
                if stage == 'sidecar':
                    fallback = "旁路抽帧失败，未取得足够的画面来比较切片。"
                elif isinstance(exc, ModelPreparationError):
                    fallback = str(exc) if str(exc).startswith('MobileNet') else f"MobileNet 准备失败：{exc}"
                elif isinstance(exc, FileNotFoundError):
                    fallback = "未找到 MobileNet 模型文件。可到「设置 → 通用 → 本地模型」重试，或按提示打开官方网页手动下载。"
                else:
                    fallback = "MobileNet 无法比较这些画面。请检查模型文件和切片长度。"
                features = None
    _check_cancel(cancel_event)

    def load_centers(indices):
        nonlocal encoder, stage
        _check_cancel(cancel_event)
        stage = 'viclip'
        from .viclip_runtime import extract_centers
        _prepare_model(cancel_event, 'viclip')
        notify(.93, "正在用 ViCLIP 仔细比较相似的切片")
        # 仍交给解码器全部原始窗口，不能因某段不参与视觉比较而漏检空段。
        subset = {} if len(indices) == len(clips) else {"indices": indices}
        centers = extract_centers(cleaned_path, [dict(c) for c in clips],
                                  cancel_event=cancel_event, **subset)
        _check_cancel(cancel_event)
        if centers is None:
            raise ValueError("ViCLIP 未返回中心特征")
        encoder = "viclip"
        stage = 'merge'
        return centers

    final = clips
    if features is not None:
        stage = 'merge'
        try:
            if merge_encoder == "mobilenet":
                notify(.92, "正在用 MobileNet 合并相似的切片")
                encoder = "mobilenet"
            if target_clips:
                from .target_merge import merge_to_target
                centers = load_centers(range(len(clips))) if merge_encoder == "viclip" else None
                final = merge_to_target([dict(c) for c in clips], features, minimum, maximum,
                                        seams=seams, target_clips=target_clips, centers=centers)
                final = _checked_partition(clips, final, seams)
            else:
                final = _partition(clips, features, minimum, maximum, seams,
                                   merge_threshold=merge_threshold,
                                   candidate_centers=load_centers if merge_encoder == "viclip" else None)
        except Exception as exc:
            if reporting or isinstance(exc, (InterruptedError, accel.DeviceError)):
                raise
            if stage == 'viclip':
                issue = str(exc) if isinstance(exc, ModelPreparationError) else native_ai_issue('viclip')
                fallback = issue if issue and issue.startswith('ViCLIP') else f"ViCLIP 比较画面失败：{issue or type(exc).__name__}"
            else:
                fallback = "未能按画面相似度合并切片。"
    _check_cancel(cancel_event)
    if fallback:
        encoder = None
    if target_clips and (fallback or features is None):
        final = _repair_target_lengths(clips, minimum, maximum, seams)
    elif fallback:
        final = _partition(clips, [None] * len(clips), minimum, maximum, seams,
                           merge_threshold=merge_threshold)
    merge = {"before": len(clips), "after": len(final),
             "target_clips": target_clips, "target_note": "",
             "visual": encoder is not None, "encoder": encoder,
             "transcode_ms": round((rendered_at - render_started) * 1000, 2),
             "elapsed_ms": 0.0 if disabled else round((time.perf_counter() - started) * 1000, 2)}
    if disabled:
        merge["disabled"] = True
        return clips, final, merge, ""
    notes = []
    if fallback:
        merge["fallback"] = fallback
        merge["fallback_stage"] = stage
        notes.append(f"未按画面合并，仅校正片长：{fallback}")
    if target_clips and (fallback or len(final) != target_clips):
        if fallback:
            if stage == 'sidecar':
                reason = "旁路抽帧失败，仅校正片长"
            elif stage == 'mobile':
                reason = "MobileNet 未能比较画面，仅校正片长"
            elif stage == 'viclip':
                reason = "ViCLIP 未能比较画面，仅校正片长"
            else:
                reason = "未按画面合并，仅校正片长"
        elif len(clips) < target_clips:
            reason = "初切片数不足，不为凑数拆分切片"
        elif len(final) < target_clips:
            reason = "最短片长校正后切片数不足"
        elif len(seams) + 1 > target_clips:
            reason = "中间有画面被去掉，接缝两侧不能合并"
        elif maximum > 0 and (features is None or all(f is not None for f in features)):
            reason = "受最长片长限制，无法继续合并"
        else:
            reason = "没有既能比较画面、又符合时长要求的相邻切片可继续合并"
        merge["target_note"] = f"目标 {target_clips} 段，实际 {len(final)} 段：{reason}"
        notes.append(merge["target_note"])
    lengths = [round(c["end"] - c["start"], 9) for c in final]
    if min(lengths) < minimum:
        notes.append(f"最短片段只有 {min(lengths):g} 秒，不足 {minimum:g} 秒，已保留这段画面")
    if maximum > 0 and max(lengths) > maximum:
        notes.append(f"最长片段 {max(lengths):g} 秒超过 {maximum:g} 秒，优先满足最短片长")
    return clips, final, merge, "；".join(notes)


# ---------------------------------------------------------------- 主流程

@_exclusive_run
def preprocess_video(video, run_dir=None, strategy="scene_cut",
                     scene_threshold=DEFAULTS["scene_threshold"],
                     smart_threshold=0.5,
                     use_black=DEFAULTS["use_black"],
                     black_pix_th=DEFAULTS["black_pix_th"],
                     use_freeze=DEFAULTS["use_freeze"],
                     freeze_min_d=DEFAULTS["freeze_min_d"],
                     use_blur=DEFAULTS["use_blur"],
                     blur_th=DEFAULTS["blur_th"],
                     use_motion=DEFAULTS["use_motion"],
                     motion_sensitivity=DEFAULTS["motion_sensitivity"],
                     min_clip_d=DEFAULTS["min_clip_d"],
                     max_clip_d=DEFAULTS["max_clip_d"],
                     progress=None, *, repeat_strength=DEFAULTS["repeat_strength"],
                     merge_threshold=DEFAULTS["merge_threshold"],
                     merge_encoder=DEFAULTS["merge_encoder"], target_clips=DEFAULTS["target_clips"],
                     cancel_event=None):
    """质量过滤 + 预切片。产物：cleaned.mp4 / clips.json / mapping.json /
    stats.json，返回 stats dict（兼容键 proxy/proxy_duration/removed 等）。"""
    if strategy not in STRATEGIES:
        raise ValueError(f"未知策略 {strategy}，可选：{STRATEGIES}")
    if not isinstance(merge_encoder, str) or merge_encoder not in ("mobilenet", "viclip", "none"):
        raise ValueError("切片合并编码器 merge_encoder 只能为 mobilenet、viclip 或 none")
    if merge_encoder == "none":
        # 在片长冲突检查和原片初切前就停用碎段合并；统计记录实际生效的值。
        min_clip_d, target_clips = 0.0, 0
    if type(target_clips) is not int or not 0 <= target_clips <= 9999:
        raise ValueError("目标切片数 target_clips 必须是 0 到 9999 之间的整数")
    if not 0 <= repeat_strength <= 1:
        raise ValueError("重复画面剔除强度必须在 0 到 1 之间")
    if (isinstance(merge_threshold, bool) or not isinstance(merge_threshold, Real)
            or not 0 <= merge_threshold <= 1):
        raise ValueError("切片合并余弦阈值 merge_threshold 必须是 0 到 1 之间的有限数")
    merge_threshold = float(merge_threshold)
    if max_clip_d > 0 and min_clip_d > max_clip_d:
        raise ValueError("参数矛盾：max_clip_d > 0 时，"
                         "min_clip_d 不能大于 max_clip_d")
    _check_cancel(cancel_event)
    device_event = _DEVICE_EVENT.get()
    accel.bind(device_event)
    run_dir = prepare_preprocess_dir(run_dir)

    def report(frac, desc):
        _check_cancel(cancel_event)
        if progress:
            progress(frac, desc)
            _check_cancel(cancel_event)

    report(0.0, "正在读取视频信息")
    out_dir = os.path.join(run_dir, "preprocess")
    os.makedirs(out_dir, exist_ok=True)
    probe = T.probe_video(video)
    _check_cancel(cancel_event)
    duration = probe["duration"]

    # ---- 阶段一：质量过滤（黑屏 ∪ 静止 ∪ 模糊 ∪ 乱移 ∪ 近重复） ----
    enabled = [(label, frac) for on, label, frac in (
        (use_black, "黑屏", .2), (use_freeze, "静止", .4), (use_blur, "模糊", .55)) if on]
    if enabled:
        report(.05, "正在检测" + "、".join(label for label, _ in enabled))
    black_iv, freeze_iv, blur_iv = _scan_quality(
        video, duration, black=(black_pix_th, DEFAULTS["black_min_d"]) if use_black else None,
        freeze=(DEFAULTS["freeze_noise"], freeze_min_d) if use_freeze else None,
        blur=(blur_th, DEFAULTS["blur_min_d"]) if use_blur else None, cancel_event=cancel_event)
    for label, frac in enabled:
        report(frac, f"{label}检测完成")
    motion_result = None
    motion_iv = []
    repeat_iv = []
    if strategy == "motion_cut" or use_motion or repeat_strength > 0:
        from . import motion as M
        motion_kwargs = {"repeat_strength": repeat_strength} if repeat_strength > 0 else {}
        if cancel_event is not None:
            motion_kwargs["cancel"] = cancel_event
        repeat_step = f"正在查找重复画面 · 强度 {repeat_strength:g}" if repeat_strength > 0 else ""
        report(.55, repeat_step or "正在分析运动")

        def motion_progress(f, d):
            report(.55 + .1 * f, f"{repeat_step} ｜ {d}" if repeat_step else d)

        motion_result = M.analyze(video, progress=motion_progress, **motion_kwargs)
        _check_cancel(cancel_event)
        if use_motion:
            motion_iv = M.unstable_intervals(
                motion_result, sensitivity=motion_sensitivity)
        if use_motion or strategy == "motion_cut":
            report(.65, "运动分析完成")
        if repeat_strength > 0:
            repeat_iv = _merge_intervals(
                (max(0.0, s), min(duration, e)) for s, e in motion_result["repeat_intervals"]
                if s < duration and e > 0 and s < e)
    bad = _merge_intervals(black_iv + freeze_iv + blur_iv + motion_iv + repeat_iv)
    good = _complement(bad, duration)
    if not good:
        reasons = "黑屏/静止/模糊/乱移" + ("/近重复" if repeat_strength > 0 else "")
        raise RuntimeError(f"筛选后没有可用画面（{reasons}）。请到「预处理 → 质量筛选」关闭部分筛选后重试。")
    if repeat_strength > 0:
        repeat_sec = round(sum(e - s for s, e in repeat_iv), 2)
        report(.65, f"重复画面检测完成 · 强度 {repeat_strength:g} · 预计去掉 {repeat_sec:.2f} 秒")

    # ---- 阶段二：原片切点先映射；编码关键帧留到净片生成后再取 ----
    # 原片时间 → cleaned 时间：累计好区间时长偏移。
    def cleaned_time(t):
        acc = 0.0
        for gs, ge in good:
            if t >= ge:
                acc += ge - gs
            elif t > gs:
                acc += t - gs
                break
            else:
                break
        return round(acc, 3)

    initial = None
    if strategy != "keyframe_cut":
        report(0.65, f"正在用「{STRATEGY_LABELS[strategy]}」分段")
        if strategy == "scene_cut":
            _, cut_pts = extract_scene_frames(
                video, os.path.join(out_dir, "frames_scene"),
                scene_threshold, extract_jpg=False)
        elif strategy == "smart_cut":
            cut_pts = extract_transnet_cuts(video, threshold=smart_threshold, cancel_event=device_event)
        elif merge_encoder == "none":
            # 运动切自带短状态合并和首尾半秒保护；关闭合并时也保留边缘的状态切换。
            cut_pts = M.motion_cuts(motion_result, min_len=0.0)
            for prev, cur in pairwise(motion_result["samples"]):
                t = round(cur.t0, 3)
                if not 0.5 < t < motion_result["duration"] - 0.5 and M.classify(prev) != M.classify(cur):
                    cut_pts.append(t)
        else:
            cut_pts = M.motion_cuts(motion_result)
        _check_cancel(cancel_event)
        pieces = _initial_pieces(cut_pts, duration, good, min_clip_d, max_clip_d)
        report(0.8, f"初切完成（{len(pieces)} 段）")
        initial = [{"idx": i + 1, "start": cleaned_time(s), "end": cleaned_time(e)}
                   for i, (s, e) in enumerate(pieces)]

    # ---- 阶段三：拼接净片，完成初切及相邻片段合并 ----
    report(.65 if initial is None else .85,
           "正在转码完整视频" if good == [(0, duration)] else "正在拼接转码保留片段")
    cleaned_path = os.path.join(out_dir, "cleaned.mp4")
    seams = [round(t, 3) for t in accumulate(e - s for s, e in good[:-1])]
    initial, clips, merge, note = _render_and_merge(
        video, cleaned_path, good, probe["has_audio"], initial, seams, min_clip_d, max_clip_d,
        report=report, merge_threshold=merge_threshold, merge_encoder=merge_encoder,
        target_clips=target_clips, cancel_event=device_event)
    _check_cancel(cancel_event)
    if merge.get("disabled"):
        message = f"不合并相邻切片，保留初切 {len(clips)} 段"
    else:
        mode = "视觉合并" if merge["visual"] else "片长校验"
        if target_clips and not merge["target_note"]:
            mode += f"（目标 {target_clips} 段）"
        message = f"{mode}完成：{len(initial)} → {len(clips)} 段，耗时 {merge['elapsed_ms']:.1f} ms"
    if note:
        message += f"；{note}"
    print(f"[preprocess] {message}", flush=True)
    report(0.95, message)

    # 原片音轨导出 16kHz 单声道 wav 供 ASR 分析（保留既有行为）
    audio_path = None
    if probe["has_audio"]:
        report(.96, "正在提取音频")
        audio_path = os.path.join(out_dir, "audio.wav")
        r = _media_run(["ffmpeg", "-y", "-hwaccel", "none", "-i", video, "-vn", "-ac", "1",
                    "-ar", "16000", audio_path])
        if r.returncode != 0:
            audio_path = None

    _check_cancel(cancel_event)
    clips_path = os.path.join(out_dir, "clips.json")
    with open(clips_path, "w", encoding="utf-8") as f:
        json.dump(clips, f, ensure_ascii=False, indent=1)

    clean_dur = round(sum(e - s for s, e in good), 2)
    # 运动采样重映射到 cleaned 时间轴（剔除区间内的采样丢弃），
    # 供「运动增强 Agent」直接载入，无需重复分析
    motion_path = None
    if motion_result is not None:
        rows = []
        for m in motion_result["samples"]:
            _check_cancel(cancel_event)
            if not any(gs <= m.mid < ge for gs, ge in good):
                continue
            row = m.to_dict()
            for k in ("t0", "t1", "mid"):
                row[k] = cleaned_time(row[k])
            rows.append(row)
        motion_path = os.path.join(out_dir, "motion.json")
        with open(motion_path, "w", encoding="utf-8") as f:
            json.dump(rows, f)
    removed_sec = {
        "black": round(sum(e - s for s, e in black_iv), 2),
        "freeze": round(sum(e - s for s, e in freeze_iv), 2),
        "blur": round(sum(e - s for s, e in blur_iv), 2),
        "motion": round(sum(e - s for s, e in motion_iv), 2),
    }
    if repeat_strength > 0:
        removed_sec["repeat"] = repeat_sec
    avg_clip_len = round(clean_dur / len(clips), 2)
    # mapping.json：恒等映射（下游 run_agent/map_time 兼容）
    mapping_path = os.path.join(out_dir, "mapping.json")
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump([{"proxy_time": 0.0, "orig_time": 0.0},
                   {"proxy_time": clean_dur, "orig_time": clean_dur}],
                  f, ensure_ascii=False, indent=1)
    stats = {
        "strategy": strategy,
        "strategy_label": STRATEGY_LABELS[strategy],
        "orig_duration": duration,
        "clean_duration": clean_dur,
        "proxy_duration": clean_dur,        # 兼容旧键
        "removed_sec": removed_sec,
        "removed": dict(removed_sec),       # 兼容旧 stats 明细键
        "removed_total": round(sum(e - s for s, e in bad), 2),
        "n_segments": len(clips),
        "avg_clip_len": avg_clip_len,
        "good_intervals": [[round(s, 3), round(e, 3)] for s, e in good],
        "pre_merge_clips": initial,
        "seams": seams,
        "merge": merge,
        "note": note,
        "has_audio": probe["has_audio"],
        "audio_exported": audio_path is not None,
        "params": {"scene_threshold": scene_threshold,
                   "use_black": use_black, "black_pix_th": black_pix_th,
                   "use_freeze": use_freeze, "freeze_min_d": freeze_min_d,
                   "use_blur": use_blur, "blur_th": blur_th,
                   "use_motion": use_motion,
                   "motion_sensitivity": motion_sensitivity,
                   "repeat_strength": repeat_strength,
                   "merge_threshold": merge_threshold,
                   "merge_encoder": merge_encoder,
                   "target_clips": target_clips,
                   "min_clip_d": min_clip_d, "max_clip_d": max_clip_d},
        # 下游兼容键
        "proxy": cleaned_path,
        "audio": audio_path,
        "mapping_path": mapping_path,
        "motion_path": motion_path,         # 运动分析切：cleaned 时间轴采样
        "motion_samples": len(rows) if motion_path else 0,
        "segments_path": clips_path,        # 兼容：路线 D 读分段
        "clips_path": clips_path,
        "stats_path": os.path.join(out_dir, "stats.json"),
        "frames_dir": None,
        "kept_pts": [],
    }
    _check_cancel(cancel_event)
    with open(stats["stats_path"], "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    report(1.0, f"预处理完成：{len(clips)} 段，平均 {avg_clip_len:g} 秒")
    return stats


# ---------------------------------------------------------------- 时间码映射

def load_mapping(path):
    """加载 mapping.json：[{proxy_time, orig_time}]，按 proxy_time 排序。"""
    m = json.load(open(path, encoding="utf-8"))
    return sorted(m, key=lambda p: p["proxy_time"])


def map_time(t, mapping):
    """代理时间 → 原始时间：相邻映射点线性插值，两端钳制。"""
    if not mapping:
        return t
    if t <= mapping[0]["proxy_time"]:
        return mapping[0]["orig_time"]
    if t >= mapping[-1]["proxy_time"]:
        return mapping[-1]["orig_time"]
    for i in range(len(mapping) - 1):
        p0, p1 = mapping[i], mapping[i + 1]
        if p0["proxy_time"] <= t <= p1["proxy_time"]:
            span = p1["proxy_time"] - p0["proxy_time"]
            ratio = (t - p0["proxy_time"]) / span if span > 1e-9 else 0.0
            return p0["orig_time"] + ratio * (p1["orig_time"] - p0["orig_time"])
    return mapping[-1]["orig_time"]


def map_edl(edl, mapping, orig_duration):
    """把 EDL（代理时间码）整体映射回原始时间码并做合法性校验。"""
    mapped = []
    for c in edl:
        s = max(0.0, min(map_time(c["start"], mapping), orig_duration))
        e = max(0.0, min(map_time(c["end"], mapping), orig_duration))
        if e - s < 0.5:
            e = min(orig_duration, s + 1.0)
        if e - s < 0.5:
            continue
        mapped.append({"start": round(s, 2), "end": round(e, 2),
                       "title": c.get("title", ""), "reason": c.get("reason", ""),
                       "scores": c.get("scores", {})})
    mapped.sort(key=lambda c: c["start"])
    return T._sanitize_edl(mapped, orig_duration)
