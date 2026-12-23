"""质量过滤、初切和相邻切片合并。作为独立脚本时只运行 TransNet。"""
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from bisect import bisect_left, bisect_right
from contextlib import ExitStack, contextmanager, redirect_stdout
from functools import wraps
from itertools import accumulate, pairwise
from numbers import Real
from pathlib import Path


_ROOT = os.environ.get('HIGHLIGHT_RUNTIME_ROOT')
if _ROOT is not None and (not Path(_ROOT).is_absolute() or '..' in Path(_ROOT).parts):
    raise ValueError('HIGHLIGHT_RUNTIME_ROOT 必须是绝对路径，且不能包含 ..')
_GPU_LOCK = Path(_ROOT) / 'runtime/gpu.lock' if _ROOT is not None else Path('/mnt/e/cache/highlight_wemm/runtime/gpu.lock')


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


def _transnet_budget(total, free):
    """按实时可用量留出驱动和工作区余量，至少留 1 GiB。返回字节数。

    >>> _transnet_budget(48 << 30, 40 << 30) >> 20
    37888
    >>> _transnet_budget(48 << 30, 12 << 30) >> 20
    10752
    >>> _transnet_budget(8 << 30, 1536 << 20) >> 20
    512
    >>> _transnet_budget(8 << 30, (1536 << 20) - 1)
    Traceback (most recent call last):
        ...
    highlight_agent.preprocessing.preprocess._TransNetUnavailable
    >>> _transnet_budget(8 << 30, 9 << 30)
    Traceback (most recent call last):
        ...
    highlight_agent.preprocessing.preprocess._TransNetUnavailable
    """
    if type(total) is not int or type(free) is not int or not 0 <= free <= total < 1 << 64:
        raise _TransNetUnavailable
    margin = max(1 << 30, min(total // 16, free // 8))
    budget = free - margin
    if budget < (512 << 20):
        raise _TransNetUnavailable
    return budget


@contextmanager
def _transnet_device(torch, *, lease_fd=None):
    """没有继承并校验通过的单卡租约时只能用 CPU，不查询 CUDA。"""
    if lease_fd in (None, -1):
        yield "cpu"
        return

    try:
        _check_visible(torch.cuda)
        free, total = torch.cuda.mem_get_info(0)
        budget = _transnet_budget(total, free)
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
        # TransNetV2 1.0.5 导入会改变回退标记和警告设置；仅 .to() 不会同步 self.device。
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
        model = TransNetV2(device="cpu") if sys.platform in ("win32", "darwin") else TransNetV2()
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
    helper = str(Path(__file__).resolve().parents[1] / 'agent' / 'model_devices.py')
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
        elif len(sys.argv) == 6 and sys.platform in ('win32', 'darwin'):
            # Only the CPU worker receives the verified sibling directory.
            site = Path(sys.argv[3])
            if (fd != -1 or site.parent != Path(sys.prefix).parent
                    or not site.name.startswith('.smart-cut-') or not site.is_dir()):
                raise RuntimeError('智能镜头切依赖路径无效')
            sys.path.insert(0, str(site))  # Never process .pth files.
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


from ..agent import acceleration as accel
from ..agent import tools as T
from ..agent.config import RUNS_DIR
from ..agent.model_devices import check_visible as _check_visible, model_devices, native_ai_issue
from ..bootstrap import transnet_python
from .preprocess_media import (
    DEFAULTS, MERGE_THRESHOLDS, _DEVICE_EVENT, _RAW_FRAME_BYTES, _check_cancel,
    _complement, _merge_fragments, _merge_intervals, _quality_pass, _render_cleaned,
    cleaned_time, extract_iframes, extract_scene_frames, save_outputs,
    load_mapping, map_edl, map_time,
    _blur_intervals, _concat_filters, _detected_intervals, _filter_lines, _finite_time,
    _keyframe_pts, _media_run, _pair_intervals,
)
from .preprocess_merge import (
    ModelPreparationError, VisualMerge, _continuity_options, _needs_visual_merge,
    _checked_partition, _partition, _prepare_model, _repair_target_lengths,
)

STRATEGIES = ["scene_cut", "keyframe_cut", "smart_cut", "motion_cut"]
STRATEGY_LABELS = {"scene_cut": "按场景变换切", "keyframe_cut": "按关键帧切",
                   "smart_cut": "智能镜头切（AI）", "motion_cut": "运动分析切"}
PREPROCESS_DIR = os.path.join(RUNS_DIR, "preprocess_latest")
_RUN_LOCK = threading.Lock()
_ACTIVE_RUNS = set()


def _wait_transnet(proc, cancel_event):
    try:
        while True:
            _check_cancel(cancel_event)
            try:
                stdout, _ = proc.communicate(timeout=.2)
                return stdout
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
        python = transnet_python()
        options = ["mps"] if mps else []
        cwd = None
        if python and (sys.platform == 'win32' or (sys.platform == 'darwin' and not accel.apple_silicon())):
            from ..native_bundle import smart_site
            options = [str(smart_site(Path(python).parents[2]))]
            env.update(TORCH_COMPILE_DISABLE='1', TORCH_DEVICE_BACKEND_AUTOLOAD='0')
            if sys.platform == 'win32':
                from ..paths import data_root
                from ..win_media import _CACHE_ID
                # ffmpeg-python launches bare names. Use the directory pinned
                # by windows_media, never the caller's working directory.
                cwd = data_root() / 'media-tools' / f'windows-amd64-{_CACHE_ID}'
                if not all((cwd / name).is_file() for name in ('ffmpeg.exe', 'ffprobe.exe')):
                    raise RuntimeError('智能镜头切缺少 FFmpeg 或 ffprobe')
                video = os.path.abspath(video)
                tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=data_root(), prefix='.smart-tmp-'))
                env.update(USERNAME='highlight', USER='highlight', HOME=tmp, USERPROFILE=tmp,
                           TEMP=tmp, TMP=tmp, TMPDIR=tmp, LOCALAPPDATA=tmp, APPDATA=tmp,
                           PATH=os.pathsep.join((str(cwd), str(Path(env['SYSTEMROOT']) / 'System32'))))
        cmd = [str(python or sys.executable), "-I", "-B", os.path.abspath(__file__),
               str(os.getpid()), str(fd), *options, video, str(threshold)]
        proc = stack.enter_context(subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, errors="replace", env=env, cwd=cwd, start_new_session=True,
            pass_fds=(fd,) if fd >= 0 else ()))
        stdout = _wait_transnet(proc, cancel_event)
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


def _render_samples(stack, video, cleaned_path, good, has_audio, end):
    out_dir = os.path.dirname(cleaned_path)
    size = math.ceil(end * 4) * _RAW_FRAME_BYTES
    if size >= shutil.disk_usage(out_dir).free // 4:
        raise RuntimeError("旁路抽帧超出临时空间预算")
    tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=out_dir, prefix=".shots-"))
    raw_path = os.path.join(tmp, "samples.rgb")
    _render_cleaned(video, cleaned_path, good, has_audio, raw_path)
    return raw_path


def _keyframe_clips(cleaned_path, seams, end, minimum, maximum, report, cancel_event):
    report(0.85, "正在查找用于分段的关键帧")
    _, pts = extract_iframes(cleaned_path, None, extract_jpg=False)
    _check_cancel(cancel_event)
    edges = [0.0, *seams, end]
    intervals = [(a, b) for a, b in zip(edges, edges[1:]) if a < b]
    pieces = _initial_pieces([*pts, *seams], end, intervals, minimum, maximum)
    clips = [{"idx": i, "start": s, "end": e} for i, (s, e) in enumerate(pieces, 1)]
    report(0.9, f"初切完成（{len(clips)} 段）")
    return clips


def _render_and_merge(video, cleaned_path, good, has_audio, clips, seams, minimum, maximum,
                      *, report, merge_threshold=None,
                      merge_encoder=DEFAULTS["merge_encoder"], target_clips=0, cancel_event=None,
                      merge_continuity=False):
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
    if merge_threshold is None:
        merge_threshold = MERGE_THRESHOLDS[merge_encoder]
    review = _continuity_options(merge_continuity, merge_encoder, target_clips, merge_threshold)
    merge = VisualMerge(cleaned_path, seams, minimum, maximum, merge_threshold=merge_threshold,
                        merge_encoder=merge_encoder, target_clips=target_clips, report=report,
                        cancel_event=cancel_event, **review)
    render_started = time.perf_counter()
    with ExitStack() as stack:
        raw_path = None
        if sample:
            try:
                raw_path = _render_samples(stack, video, cleaned_path, good, has_audio, end)
            except (InterruptedError, accel.DeviceError):
                raise
            except Exception:
                merge.fallback = "旁路抽帧失败，无法取出用于比较的画面。请检查剩余磁盘空间。"
                stack.close()
        _check_cancel(cancel_event)
        if raw_path is None:
            _render_cleaned(video, cleaned_path, good, has_audio)
            _check_cancel(cancel_event)

        rendered_at = time.perf_counter()
        report(.84 if clips is None else .89, f"转码完成，耗时 {rendered_at - render_started:.2f} 秒")
        started = rendered_at
        if clips is None:
            # 属于初切而非视觉合并：探测失败直接上报，不降级、不重编码。
            clips = _keyframe_clips(cleaned_path, seams, end, minimum, maximum, report, cancel_event)
            started = time.perf_counter()
            sample = not disabled and _needs_visual_merge(clips, seams, maximum, target_clips, minimum=minimum)
        if not sample:
            merge.fallback = ""
        elif raw_path:
            features = merge.features(clips, raw_path, _needs_visual_merge)
    final = merge.apply(clips, features, native_ai_issue)
    return merge.result(clips, final, features, rendered_at - render_started, started)


def _validate_options(strategy, merge_encoder, target_clips, repeat_strength, merge_threshold,
                      min_clip_d, max_clip_d):
    if strategy not in STRATEGIES:
        raise ValueError(f"未知策略 {strategy}，可选：{STRATEGIES}")
    if not isinstance(merge_encoder, str) or merge_encoder not in MERGE_THRESHOLDS:
        raise ValueError("切片合并编码器 merge_encoder 只能为 mobilenet、viclip 或 none")
    if merge_encoder == "none":
        # 在片长冲突检查和原片初切前就停用碎段合并；统计记录实际生效的值。
        min_clip_d, target_clips = 0.0, 0
    if type(target_clips) is not int or not 0 <= target_clips <= 9999:
        raise ValueError("目标切片数 target_clips 必须是 0 到 9999 之间的整数")
    if not 0 <= repeat_strength <= 1:
        raise ValueError("重复画面剔除强度必须在 0 到 1 之间")
    if merge_threshold is None:
        merge_threshold = MERGE_THRESHOLDS[merge_encoder]
    if (isinstance(merge_threshold, bool) or not isinstance(merge_threshold, Real)
            or not 0 <= merge_threshold <= 1):
        raise ValueError("切片合并余弦阈值 merge_threshold 必须是 0 到 1 之间的有限数")
    merge_threshold = float(merge_threshold)
    if max_clip_d > 0 and min_clip_d > max_clip_d:
        raise ValueError("参数矛盾：max_clip_d > 0 时，"
                         "min_clip_d 不能大于 max_clip_d")
    return min_clip_d, target_clips, merge_threshold


def _motion_intervals(video, duration, strategy, use_motion, motion_sensitivity, repeat_strength,
                      report, cancel_event, storage=None):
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

        if storage is not None:
            motion_kwargs['_samples'] = M._SampleLog(storage)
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
    return motion_result, motion_iv, repeat_iv


def _filter_intervals(video, duration, strategy, report, cancel_event, *, use_black, black_pix_th,
                      use_freeze, freeze_min_d, use_blur, blur_th, use_motion, motion_sensitivity,
                      repeat_strength, storage=None):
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
    motion_result, motion_iv, repeat_iv = _motion_intervals(
        video, duration, strategy, use_motion, motion_sensitivity, repeat_strength, report, cancel_event, storage)
    bad = _merge_intervals(black_iv + freeze_iv + blur_iv + motion_iv + repeat_iv)
    good = _complement(bad, duration)
    if not good:
        reasons = "黑屏/静止/模糊/乱移" + ("/近重复" if repeat_strength > 0 else "")
        raise RuntimeError(f"筛选后没有可用画面（{reasons}）。请到「预处理 → 质量筛选」关闭部分筛选后重试。")
    if repeat_strength > 0:
        repeat_sec = round(sum(e - s for s, e in repeat_iv), 2)
        report(.65, f"重复画面检测完成 · 强度 {repeat_strength:g} · 预计去掉 {repeat_sec:.2f} 秒")
    removed_sec = {
        "black": round(sum(e - s for s, e in black_iv), 2),
        "freeze": round(sum(e - s for s, e in freeze_iv), 2),
        "blur": round(sum(e - s for s, e in blur_iv), 2),
        "motion": round(sum(e - s for s, e in motion_iv), 2),
    }
    if repeat_strength > 0:
        removed_sec["repeat"] = repeat_sec
    return bad, good, motion_result, removed_sec


def _motion_cuts(motion_result, merge_encoder):
    from . import motion as M
    if merge_encoder != "none":
        return M.motion_cuts(motion_result)
    # 运动切自带短状态合并和首尾半秒保护；关闭合并时也保留边缘的状态切换。
    cut_pts = M.motion_cuts(motion_result, min_len=0.0)
    for prev, cur in pairwise(motion_result["samples"]):
        t = round(cur.t0, 3)
        if not 0.5 < t < motion_result["duration"] - 0.5 and M.classify(prev) != M.classify(cur):
            cut_pts.append(t)
    return cut_pts


def _source_clips(video, out_dir, strategy, duration, good, report, cancel_event, *, scene_threshold,
                  smart_threshold, motion_result, merge_encoder, min_clip_d, max_clip_d):
    if strategy == "keyframe_cut":
        return None
    report(0.65, f"正在用「{STRATEGY_LABELS[strategy]}」分段")
    if strategy == "scene_cut":
        _, cut_pts = extract_scene_frames(
            video, os.path.join(out_dir, "frames_scene"),
            scene_threshold, extract_jpg=False)
    elif strategy == "smart_cut":
        cut_pts = extract_transnet_cuts(video, threshold=smart_threshold, cancel_event=_DEVICE_EVENT.get())
    else:
        cut_pts = _motion_cuts(motion_result, merge_encoder)
    _check_cancel(cancel_event)
    pieces = _initial_pieces(cut_pts, duration, good, min_clip_d, max_clip_d)
    report(0.8, f"初切完成（{len(pieces)} 段）")
    return [{"idx": i, "start": cleaned_time(s, good), "end": cleaned_time(e, good)}
            for i, (s, e) in enumerate(pieces, 1)]


def _report_merge(initial, clips, merge, note, target_clips, report):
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
                     merge_threshold=None,
                     merge_encoder=DEFAULTS["merge_encoder"], target_clips=DEFAULTS["target_clips"],
                     cancel_event=None, merge_continuity=False):
    """质量过滤 + 预切片。产物：cleaned.mp4 / clips.json / mapping.json /
    stats.json，返回 stats dict（兼容键 proxy/proxy_duration/removed 等）。"""
    min_clip_d, target_clips, merge_threshold = _validate_options(
        strategy, merge_encoder, target_clips, repeat_strength, merge_threshold, min_clip_d, max_clip_d)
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
    with ExitStack() as stack:
        storage = None
        if strategy == 'motion_cut' or use_motion or repeat_strength > 0:
            storage = stack.enter_context(tempfile.SpooledTemporaryFile(
                max_size=256 * 1024, mode='w+t', encoding='utf-8', dir=out_dir))
        bad, good, motion_result, removed_sec = _filter_intervals(
            video, duration, strategy, report, cancel_event, use_black=use_black, black_pix_th=black_pix_th,
            use_freeze=use_freeze, freeze_min_d=freeze_min_d, use_blur=use_blur, blur_th=blur_th,
            use_motion=use_motion, motion_sensitivity=motion_sensitivity, repeat_strength=repeat_strength,
            storage=storage)
        initial = _source_clips(
            video, out_dir, strategy, duration, good, report, cancel_event, scene_threshold=scene_threshold,
            smart_threshold=smart_threshold, motion_result=motion_result, merge_encoder=merge_encoder,
            min_clip_d=min_clip_d, max_clip_d=max_clip_d)
        report(.65 if initial is None else .85,
               "正在转码完整视频" if good == [(0, duration)] else "正在拼接转码保留片段")
        cleaned_path = os.path.join(out_dir, "cleaned.mp4")
        seams = [round(t, 3) for t in accumulate(e - s for s, e in good[:-1])]
        review = _continuity_options(merge_continuity, merge_encoder, target_clips, merge_threshold)
        initial, clips, merge, note = _render_and_merge(
            video, cleaned_path, good, probe["has_audio"], initial, seams, min_clip_d, max_clip_d,
            report=report, merge_threshold=merge_threshold, merge_encoder=merge_encoder,
            target_clips=target_clips, cancel_event=device_event, **review)
        _check_cancel(cancel_event)
        _report_merge(initial, clips, merge, note, target_clips, report)
        params = {
            "scene_threshold": scene_threshold,
            "use_black": use_black,
            "black_pix_th": black_pix_th,
            "use_freeze": use_freeze,
            "freeze_min_d": freeze_min_d,
            "use_blur": use_blur,
            "blur_th": blur_th,
            "use_motion": use_motion,
            "motion_sensitivity": motion_sensitivity,
            "repeat_strength": repeat_strength,
            "merge_threshold": merge_threshold,
            "merge_encoder": merge_encoder,
            "target_clips": target_clips,
            **review,
            "min_clip_d": min_clip_d,
            "max_clip_d": max_clip_d,
        }
        return save_outputs(
            video, out_dir, strategy=strategy, strategy_label=STRATEGY_LABELS[strategy], probe=probe,
            good=good, bad=bad, removed_sec=removed_sec, motion_result=motion_result, cleaned_path=cleaned_path,
            initial=initial, clips=clips, seams=seams, merge=merge, note=note, params=params,
            report=report, cancel_event=cancel_event)