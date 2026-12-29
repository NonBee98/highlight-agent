"""本地 WeMM 的轻量客户端；仅在独立进程里加载模型和 GPU 后端。"""
from __future__ import annotations

import base64
import inspect
import json
import math
import os
from pathlib import Path
import platform
import select
import stat
import subprocess
import sys
import tempfile
import threading
import time

from ..paths import wemm_python
from .trace import diagnostics_enabled
from . import wemm_lora


_PYTHON = wemm_python()
_WINDOWS = sys.platform == 'win32'
_NATIVE = _WINDOWS or sys.platform == 'darwin'
_WORKER = Path(__file__).with_name('wemm_worker.py').resolve()
_ROOT = os.environ.get('HIGHLIGHT_RUNTIME_ROOT')
if _ROOT is not None and (not Path(_ROOT).is_absolute() or '..' in Path(_ROOT).parts):
    raise ValueError('HIGHLIGHT_RUNTIME_ROOT 必须是绝对路径，且不能包含 ..')
_CACHE = Path(_ROOT) / 'runtime' if _ROOT is not None else Path('/mnt/e/cache/highlight_wemm/runtime')
_LOAD_TIMEOUT = 300
_ASK_TIMEOUT = 240
_QUEUE_TIMEOUT = 600
# CPU 无原生 BF16 加速时长上下文预填充显著更慢。仍逐次限时，取消轮询不变。
_CPU_LOAD_TIMEOUT = 900
_CPU_ASK_TIMEOUT = 1800


class _CudaUnavailable(RuntimeError):
    """仅表示 WeMM 已明确归因的 CUDA 启动故障，不用异常正文判断能否重试。"""


def _cuda_switch_reason(exc):
    # 已确认是 CUDA 启动失败。只翻译已知类别，不回显异常，也不据 CPU 结果猜显存不足。
    message = str(exc)
    for prefix, reason in (('可用显存不足：', '可用显存不足'), ('所选显卡不支持原生 BF16', '显卡不支持原生 BF16'),
                           ('当前 PyTorch 不含 CUDA 支持', 'PyTorch 不支持 CUDA'),
                           ('无法绑定所选显卡', '显卡绑定失败'), ('无法核对所选显卡身份', '显卡身份核验失败'),
                           ('所选显卡加载失败', '显卡加载失败')):
        if message.startswith(prefix):
            return reason + '，已切换'
    return 'CUDA 不可用，已切换'


class _MpsUnavailable(RuntimeError):
    """只接受原生 MPS 进程发回的专用设备错误，不猜测日志或普通异常。"""


class _MpsMemoryError(_MpsUnavailable):
    """仅接受已验证的 MPS 内存故障回执。"""


_CUDA_MIB = ('total_mib', 'budget_mib', 'free_before_mib', 'free_after_mib',
             'peak_allocated_mib', 'peak_reserved_mib', 'reserved_before_mib')


def _valid_cuda_stats(stats, minimum):
    from .wemm_worker import _cuda_capacity, _MIB

    fraction = stats.get('allocator_fraction')
    if (any(type(stats.get(k)) is not int or not 0 <= stats[k] < 1 << 44 for k in _CUDA_MIB)
            or type(fraction) not in (int, float) or not 0 < fraction < 1):
        return False
    total, budget, before, after, allocated, peak, own = (stats[k] for k in _CUDA_MIB)
    if not (before + own <= total and 256 <= after <= total and own <= min(budget, peak)
            and 0 < allocated <= peak <= budget + 1 and minimum // _MIB <= budget < total):
        return False
    # 空闲量与原有池各向下取整一次；峰值向上取整。worker 仍逐字节校验。
    capacity = _cuda_capacity(total * _MIB, before * _MIB, own * _MIB)
    return budget <= capacity // _MIB + 2 and abs(fraction * total - budget) <= 1.01


def _device_stats(stats, kind):
    from .wemm_worker import _WEMM_MIN_BYTES

    cpu = kind == 'cpu'
    keys = ('total_mib', 'budget_mib', 'free_before_mib', 'free_after_mib',
            'peak_allocated_mib', 'peak_reserved_mib')
    mps_keys = ('mps_allocated_bytes', 'mps_driver_bytes', 'mps_limit_bytes')
    if kind == 'mps':
        if (stats.get('device') != 'mps:0' or stats.get('dtype') != 'torch.bfloat16'
                or any(type(stats.get(k)) is not int for k in mps_keys)
                or any(k in stats for k in (*_CUDA_MIB, 'allocator_fraction', 'peak_rss_mib', 'rss_limit_mib'))):
            raise RuntimeError('本地 WeMM MPS 设备或内存统计无效')
        from .native_runtime import valid_mps_usage
        if not valid_mps_usage(*(stats[k] for k in mps_keys), wemm=True):
            raise RuntimeError('本地 WeMM MPS 内存用量或预算异常')
        return
    if kind not in ('cpu', 'cuda') or any(k in stats for k in mps_keys):
        raise RuntimeError('本地 WeMM 设备统计不匹配')
    fraction = stats.get('allocator_fraction')
    if (stats.get('device') != ('cpu' if cpu else 'cuda:0') or stats.get('dtype') != 'torch.bfloat16'
            or any(type(stats.get(k)) is not int or stats[k] < 0 for k in keys)
            or type(fraction) not in (int, float) or not 0 <= fraction <= 1):
        raise RuntimeError('本地 WeMM 设备或显存统计无效')
    if cpu:
        if any(stats[k] for k in keys) or fraction or stats.get('gpu', '') != '':
            raise RuntimeError('本地 WeMM CPU 任务出现显卡用量')
        if _NATIVE or 'peak_rss_mib' in stats:
            peak = stats.get('peak_rss_mib')
            limit = stats.get('rss_limit_mib')
            if type(peak) is not int or not 0 < peak < 1 << 43:
                raise RuntimeError('本地 WeMM CPU 内存统计无效')
            if 'rss_limit_mib' in stats and (type(limit) is not int or not peak <= limit < 1 << 43):
                raise RuntimeError('本地 WeMM CPU 内存统计超过任务预算')
    elif 'rss_limit_mib' in stats or not _valid_cuda_stats(stats, _WEMM_MIN_BYTES):
        raise RuntimeError('本地 WeMM 显卡用量或预算异常')


def _local_video(video):
    path = Path(video)
    if _WINDOWS:
        from .wemm_native import open_local
        # Path.resolve/is_file 自身就可能通过 UNC 访问远端，必须先检查。
        with open_local(path.absolute()):
            pass
    if '://' in str(video) or not path.is_file():
        raise ValueError('本地 WeMM 只接受已存在的本地视频文件')
    return str(path.resolve(strict=True))


def _batch_reply(reply, requests):
    if (type(reply) is not dict or set(reply) != {'rows'} or type(reply['rows']) is not list
            or len(reply['rows']) not in (0, 2)):
        raise RuntimeError('本地 WeMM 批量响应数量或格式无效')
    if not reply['rows']:
        return None
    for i, (row, req) in enumerate(zip(reply['rows'], requests, strict=True)):
        if (type(row) is not dict or set(row) != {'text', 'stats'} or type(row['text']) is not str
                or type(row['stats']) is not dict):
            raise RuntimeError('本地 WeMM 批量响应字段无效')
        stats = row['stats']
        _device_stats(stats, 'cuda')
        if i and any(stats[k] != reply['rows'][0]['stats'][k] for k in (*_CUDA_MIB, 'allocator_fraction')):
            raise RuntimeError('本地 WeMM 同一批次显存统计不一致')
        audio, pts = stats.get('has_audio'), stats.get('pts')
        samples = stats.get('decoded_samples')
        if (type(stats.get('batch_size')) is not int or stats['batch_size'] != 2
                or type(stats.get('batch_index')) is not int or stats['batch_index'] != i
                or type(audio) is not bool or stats.get('mode') != ('video_audio' if audio else 'video')
                or 'skip_reason' in stats or type(stats.get('audio_tokens')) is not int
                or stats['audio_tokens'] < 0 or bool(stats['audio_tokens']) != audio
                or type(samples) is not int or samples < 0 or bool(samples) != audio
                or type(pts) is not list or not 4 <= len(pts) <= req['max_frames']
                or not all(type(t) in (int, float) and req['start'] <= t < req['end'] for t in pts)
                or pts != sorted(set(pts))
                or type(stats.get('input_tokens')) is not int or not 0 < stats['input_tokens'] <= 16384 - req['max_new_tokens']
                or type(stats.get('output_tokens')) is not int or not 0 < stats['output_tokens'] <= req['max_new_tokens']
                or type(stats.get('elapsed_s')) not in (float, int) or not math.isfinite(stats['elapsed_s'])
                or stats['elapsed_s'] < 0):
            raise RuntimeError('本地 WeMM 批量生成的顺序、媒体或推理统计无效')
    return reply['rows']


def _environment(home):
    # 白名单而非复制父进程环境：不传项目密钥、代理、用户 HF 配置或 PYTHONPATH。
    env = {
        **({'HIGHLIGHT_RUNTIME_ROOT': _ROOT} if _ROOT is not None else {}),
        'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'HOME': home, 'TMPDIR': home,
        'HF_HOME': home + '/hf', 'HF_MODULES_CACHE': home + '/modules',
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1',
        'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1', 'HF_HUB_DISABLE_PROGRESS_BARS': '1',
        'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1',
        'PYTORCH_JIT': '0', 'TORCH_COMPILE_DISABLE': '1', 'TORCHDYNAMO_DISABLE': '1',
        'CUDA_DISABLE_PTX_JIT': '1', 'CUDA_CACHE_DISABLE': '1',
    }
    if _NATIVE:
        env.update(TEMP=home, TMP=home, XDG_CACHE_HOME=home, XDG_CONFIG_HOME=home,
                   TORCH_DEVICE_BACKEND_AUTOLOAD='0', MKL_NUM_THREADS='4',
                   USERNAME='highlight', USER='highlight', TORCHINDUCTOR_CACHE_DIR=str(Path(home) / 'inductor'),
                   HF_HOME=str(Path(home) / 'hf'), HF_MODULES_CACHE=str(Path(home) / 'modules'))
    if _WINDOWS:
        from .acceleration import _windows_smi
        # 只取系统 API/注册表返回的系统目录，不执行 nvidia-smi 或传递父环境。
        _, system = _windows_smi()
        if not system.get('SystemRoot'):
            raise RuntimeError('无法确定 Windows 系统目录')
        env.update(system, USERPROFILE=home, APPDATA=home, LOCALAPPDATA=home)
    return env


def _dispose_job(tmp):
    if not _WINDOWS:
        tmp.cleanup()
        return
    path = Path(tmp.name)
    before = path.lstat()
    if (path.parent != _CACHE or not path.name.startswith('job-') or not stat.S_ISDIR(before.st_mode)
            or getattr(before, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise RuntimeError('本地推理工作目录已变化，未清理。')
    # Windows may still be releasing a worker's cwd after both process handles are signalled.
    # Retry sharing violations only, without transferring ownership or following a replacement.
    for delay in (.025, .05, .1, .2, .4, .5, None):
        try:
            tmp.cleanup()
            return
        except OSError as exc:
            if delay is None or getattr(exc, 'winerror', None) not in (32, 33):
                raise
            time.sleep(delay)
            now = path.lstat()
            if (not os.path.samestat(before, now) or not stat.S_ISDIR(now.st_mode)
                    or getattr(now, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise RuntimeError('本地推理工作目录已变化，未清理。') from None


class WeMMRuntime:
    """每个 with 一个离线任务，仅 CUDA 或 MPS 子进程独占 GPU 租约。"""

    _name = 'WeMM'
    _result = ('text', str)
    _send_lease_fd = False
    _win_warm = False  # 仅 Windows UI 的专用槽设置，不透传父环境开关给普通任务。

    def __init__(self, run_dir, cancel_event=None, *, lora=None):
        self.run_dir = Path(run_dir)
        self._worker = _WORKER
        self.pid = self.returncode = None
        self._cancel = cancel_event
        self._lora = None
        if self._name == 'WeMM':
            bound = wemm_lora.selected(cancel_event)
            if lora is not None and bound is not None and lora != bound:
                raise wemm_lora.LoRAError('任务与模型的 LoRA 选择不一致。')
            self._lora = lora if lora is not None else bound
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._lease = self._tmp = self._proc = None
        self._win_worker = self._io_thread = None
        self._wemm_device = None
        self._mps_cpu = None
        self.info = {}
        self.last_stats = {}

    def _check(self):
        if self._cancel is not None and self._cancel.is_set():
            raise RuntimeError(f'本地 {self._name} 任务已取消')
        if self._closed.is_set():
            raise RuntimeError(f'本地 {self._name} 运行时已关闭')

    def _acquire(self):
        import fcntl  # 与 GPU 环境同在 WSL；不影响其它路线在非 Linux 平台的导入
        _CACHE.mkdir(parents=True, exist_ok=True)
        self._lease = (_CACHE / 'gpu.lock').open('a')
        deadline = time.monotonic() + _QUEUE_TIMEOUT
        while True:
            self._check()
            try:
                fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f'本地 {self._name} 显卡排队超时，请等待其他任务完成')
                self._closed.wait(.1)

    def __enter__(self):
        with self._lock:
            self._check()
            if self._proc is not None:
                raise RuntimeError(f'本地 {self._name} 运行时不能重复进入')
            if not _PYTHON.is_file():
                raise RuntimeError(f'缺少本地 {self._name} 独立环境 .venv-wemm，请检查安装')
            if not self._worker.is_file():
                raise RuntimeError(f'缺少本地 {self._name} 推理程序 {self._worker.name}')
            try:
                if _NATIVE and (not _ROOT or self._send_lease_fd):
                    raise RuntimeError(f'本地 {self._name} 原生运行目录或启动模式无效')
                if self._send_lease_fd:
                    # InternVL 只接收父 PID 和租约描述符；所选单卡仍须通过白名单环境传入。
                    from .model_devices import model_devices
                    devices = model_devices(self._cancel, cuda_only=self._name)
                    self._start(devices[0][1])
                else:
                    self._start_wemm()
                if self._cancel is not None:
                    threading.Thread(target=self._watch_cancel, daemon=True).start()
                return self
            except BaseException as exc:
                self.close()
                if isinstance(exc, (ImportError, OSError)):
                    raise RuntimeError(f'本地 {self._name} 启动失败，请检查运行环境和目录权限：{exc}') from exc
                raise

    def _start_wemm(self):
        from . import acceleration as accel, device_ui
        from .wemm_worker import _valid_mask

        if _NATIVE:
            # 单次评估/CLI 绝不借 UI 槽；也不要排在自己进程的空闲租约后面。
            from sys import modules
            pool = getattr(modules.get(f'{__package__}.wemm_windows_pool'), 'pool', None)
            if pool is not None:
                pool.discard()
        event = self._cancel if self._cancel is not None else threading.Event()
        choice = accel.bind(event)
        candidates = accel.candidates(event, model=True)
        switch = ''
        for device in candidates:
            self._check()
            if device.kind not in ('cuda', 'mps', 'cpu') or (choice != 'auto' and device.key != choice):
                raise accel.DeviceError('本地 WeMM 不支持所选设备')
            if device.kind == 'mps':
                if (not _NATIVE or _WINDOWS or sys.platform != 'darwin' or platform.machine().lower() != 'arm64'
                        or device.index != 0 or device.uuid):
                    raise accel.DeviceError('本地 WeMM MPS 设备绑定无效')
                if choice == 'auto':
                    self._mps_cpu = next((d for d in candidates if d.kind == d.key == 'cpu'), None)
            self._wemm_device = device
            mask = ''
            try:
                if device.kind == 'cuda':
                    try:
                        mask = accel.cuda_mask(device)
                    except accel.DeviceError as exc:
                        raise _CudaUnavailable('无法绑定所选显卡') from exc
                    if not _valid_mask(mask) or mask.lower() != device.uuid.lower():
                        raise _CudaUnavailable('无法核对所选显卡身份')
                self._start(mask)
            except _MpsUnavailable as exc:
                self._fallback_mps(exc)
                return
            except _CudaUnavailable as exc:
                if choice != 'auto' or device.kind != 'cuda':
                    raise accel.DeviceError(f'本地 WeMM 所选显卡不可用：{exc}') from exc
                switch = _cuda_switch_reason(exc)
                # 此时尚未送入任何问题。先回收旧进程、租约和独立目录，再尝试下一设备。
                self._stop_worker()
                self._check()
                continue
            self._check()
            device_ui.note_wemm(event, device, self.info, 'BF16' if device.kind == 'mps' else '', switch=switch)
            return
        raise accel.DeviceError('本地 WeMM 没有可用的所选设备')

    def _fallback_mps(self, exc):
        from . import acceleration as accel, device_ui

        self._check()
        if self._mps_cpu is None:
            if isinstance(exc, _MpsMemoryError):
                from .device_ui import MpsMemoryError
                raise MpsMemoryError('本地 WeMM MPS 统一内存预算不足') from exc
            raise accel.DeviceError(f'本地 WeMM 所选 MPS 不可用：{exc}') from exc
        # 只允许自动模式使用任务开始时冻结的 CPU 候选。先退出并回收 MPS，再重验相同模型。
        self._stop_worker()
        self._check()
        self._wemm_device, self._mps_cpu = self._mps_cpu, None
        self.info, self.last_stats = {}, {}
        self._start('')
        self._check()
        self.info['fallback'] = f'MPS 转 CPU：{exc}'
        reason = 'MPS 统一内存不足' if isinstance(exc, _MpsMemoryError) else 'MPS 不可用'
        detail = reason + '，已回退'
        device_ui.note_wemm(self._cancel, self._wemm_device, self.info, detail, switch=detail)

    def _start(self, mask):
        if mask == '' or _NATIVE:
            _CACHE.mkdir(parents=True, exist_ok=True)
        else:
            self._acquire()
        self._check()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Windows 常驻槽由 shutdown/close 在实际进程退出后显式 cleanup。不能让
        # TemporaryDirectory 的弱引用退出钩子先删掉仍作为 worker cwd 的私有目录。
        if self._win_warm and 'delete' not in inspect.signature(tempfile.TemporaryDirectory).parameters:
            # Python 3.11 没有 delete=False；由 _stop_worker 在进程退出后显式回收。
            import shutil
            from types import SimpleNamespace
            folder = tempfile.mkdtemp(dir=_CACHE, prefix='job-')
            self._tmp = SimpleNamespace(name=folder, cleanup=lambda: shutil.rmtree(folder))
        else:
            options = {'delete': False} if self._win_warm else {}
            self._tmp = tempfile.TemporaryDirectory(dir=_CACHE, prefix='job-', **options)
        home = self._tmp.name
        env = _environment(home)
        if self._lora is not None:
            wemm_lora.stage(self._lora, home, env)
            self._check()
        cmd = [str(_PYTHON), '-IBu']
        if _NATIVE:
            cmd.extend(['-X', 'utf8'])
        cmd.extend([str(self._worker), str(os.getpid())])
        env['CUDA_VISIBLE_DEVICES'] = '-1' if _WINDOWS and not mask else mask
        if self._wemm_device is not None:
            cmd.append(self._wemm_device.kind)
        if mask and not _NATIVE:
            cmd.append(str(self._lease.fileno()))
        if self._win_warm:
            if _WINDOWS and mask and os.environ.get('HIGHLIGHT_WIN_WARM') == '1':
                env['HIGHLIGHT_WIN_WARM'] = '1'
            elif (_NATIVE and not mask and os.environ.get('HIGHLIGHT_LOCAL_REUSE') == '1'
                  and self._wemm_device.kind in ('cpu', 'mps')):
                if self.generation:
                    # MPS 内存恢复时，原请求已在借用期内。新进程仅执行余下请求，
                    # 不继承之前的代次、缓存或租约，也不再回到空闲槽。
                    self.retire = True
                else:
                    env['HIGHLIGHT_LOCAL_REUSE'] = '1'
            else:
                raise RuntimeError('本地 WeMM 预读未启用')
        # 第三方库的 stderr 可能含原始输入；诊断只记录主进程筛过的协议回执。
        self._proc = subprocess.Popen(
            cmd, cwd=home, env=env, close_fds=True, bufsize=0,
            # 父进程异常退出时，在内核清理 GPU 子进程前仍持同一把锁。
            pass_fds=(self._lease.fileno(),) if self._lease is not None else (),
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        self.pid, self.returncode = self._proc.pid, None
        if _WINDOWS:
            from .wemm_native import WindowsWorker
            started = self._exchange(None, 30)['ready']
            if set(started) != {'pid', 'phase'} or started['phase'] != 'started':
                raise RuntimeError('本地 WeMM 进程启动握手无效')
            self._win_worker = WindowsWorker(self._proc, started['pid'])
            self.pid = started['pid']
            # 首次写入空管道一个字节；此前即使取消也不会留下加载中的孙进程。
            if os.write(self._proc.stdin.fileno(), b'1') != 1:
                raise RuntimeError('本地 WeMM 启动确认失败')
        queue = _QUEUE_TIMEOUT if _NATIVE and not self._win_warm else 0
        mps = self._wemm_device is not None and self._wemm_device.kind == 'mps'
        timeout = _LOAD_TIMEOUT + queue if mask or mps else _CPU_LOAD_TIMEOUT
        ready = self._exchange(None, timeout)['ready']
        self._accept_ready(ready, mask)
        if self._lora is not None:
            # No adapter files are needed once the worker returns a verified merge receipt.
            for name in wemm_lora._FILES:
                (Path(home) / name).unlink()

    def _cuda_window(self, stats):
        previous = getattr(self, '_cuda_limits', None)
        total, limit = stats.get('total_mib'), stats.get('budget_mib')
        if (type(total) is not int or type(limit) is not int
                or previous is not None and (total != previous[0] or limit > previous[1])):
            raise RuntimeError(f'本地 {self._name} 显存总量变化或预算放宽')
        self._cuda_limits = total, limit

    def _accept_ready(self, ready, mask):
        wemm_lora.confirm(self._lora, ready)
        if self._wemm_device is not None:
            _device_stats(ready, self._wemm_device.kind)
            if self._wemm_device.kind == 'cuda':
                self._cuda_limits = ready['total_mib'], ready['budget_mib']
            policy = 'seccomp:socket,execve,execveat'
            if _NATIVE:
                from .wemm_native import _POLICIES
                from .wemm_worker import _MANIFEST
                policy = _POLICIES[sys.platform]
                if (ready.get('manifest_sha256') != _MANIFEST or ready.get('prefetched') is not False
                        or ready.get('dependencies_pid') != self.pid):
                    raise RuntimeError('本地 WeMM 原生快照身份无效')
                if self._win_warm:
                    expected = 'win-cuda-v1' if mask else 'native-local-v1'
                    if not mask and self.generation:
                        expected = None
                    if ready.get('task_protocol') != expected:
                        raise RuntimeError('本地 WeMM 预读协议无效')
            mps = self._wemm_device.kind == 'mps'
            if mps and (mask or ready.get('gpu') != self._wemm_device.name):
                raise RuntimeError('本地 WeMM MPS 显卡与所选设备不匹配')
            if (type(ready.get('pid')) is not int or ready['pid'] != self.pid
                    or ready.get('offline') != policy or ready.get('attention') != 'sdpa'
                    or type(ready.get('gpu')) is not str or bool(ready['gpu'].strip()) != (bool(mask) or mps)):
                raise RuntimeError('本地 WeMM 设备握手无效')
        self.info = ready
        self._record_metrics(ready)

    def _record_metrics(self, data):
        if self._win_warm or not diagnostics_enabled():
            return  # 持久槽由借用该槽的任务单独记录。
        from .wemm_devices import diagnostic_fields

        fields = diagnostic_fields(data)
        if type(data.get('request_pid')) is int and data['request_pid'] == self.pid:
            fields['request_pid'] = data['request_pid']
        path = self.run_dir / self._worker.with_suffix('.log').name
        with path.open('a', encoding='utf-8') as log:
            print(json.dumps(fields, ensure_ascii=False, allow_nan=False), file=log)

    def _watch_cancel(self):
        # 生成器停在 yield / 两轮推理之间时也要响应任务取消。
        while not self._closed.wait(.1):
            if self._cancel.is_set():
                self.close()
                return

    def _exchange(self, request, timeout):
        """有截止时间的双向管道。大 prompt 写满管道、子进程只写了半行时也能取消。"""
        proc = self._proc
        deadline = time.monotonic() + timeout
        pending = memoryview((json.dumps(request, ensure_ascii=False) + '\n').encode() if request else b'')
        if _WINDOWS:
            result = self._windows_transfer(proc, pending, deadline, timeout, request is not None)
        else:
            result = self._poll_transfer(proc, pending, deadline, timeout, request)
        try:
            reply = json.loads(result)
        except ValueError as exc:
            raise RuntimeError(f'本地 {self._name} 响应无效') from exc
        self._check()
        if not isinstance(reply, dict):
            raise RuntimeError(f'本地 {self._name} 响应格式无效')
        if 'error' in reply:
            if request is None and reply == {'error': 'wemm_lora'} and self._lora is not None:
                raise wemm_lora.LoRAError(wemm_lora._FAILED)
            if (self._wemm_device is not None and set(reply) == {'error', 'device_error'}
                    and reply['device_error'] == self._wemm_device.kind and type(reply['error']) is str
                    and reply['error'].strip()):
                if request is None and reply['device_error'] == 'cuda':
                    raise _CudaUnavailable(reply['error'])
                if reply['device_error'] == 'mps' and _NATIVE and sys.platform == 'darwin':
                    if reply['error'] == 'mps_memory':
                        raise _MpsMemoryError('MPS 统一内存预算不足')
                    raise _MpsUnavailable('MPS 设备或算子不可用')
            if self._wemm_device is not None and self._wemm_device.kind == 'mps':
                raise RuntimeError('本地 WeMM 运行失败，请检查模型校验和运行环境')
            raise RuntimeError(reply['error'])
        if isinstance(request, dict) and request.get('op') == 'ask_batch':
            return reply  # ask_batch 按两行一起校验，整组合法才交付。
        # 图片比较只改变本次响应类型，原 ask 和共享管道的子类仍用各自的协议。
        if isinstance(request, dict) and request.get('op') == 'compare_pair':
            key, kind = 'score', float
        else:
            key, kind = self._result
        if (request is None and not isinstance(reply.get('ready'), dict)) or (
                request is not None and (not isinstance(reply.get(key), kind)
                                         or not isinstance(reply.get('stats'), dict))):
            raise RuntimeError(f'本地 {self._name} 响应字段不完整')
        if (self._win_warm and self._wemm_device.kind == 'cuda'
                and request and request.get('op') in ('begin_task', 'end_task')):
            self._cuda_window(reply['stats'])  # 预读槽还会检查完整设备、代次和缓存回执。
        return reply

    def _windows_transfer(self, proc, pending, deadline, timeout, asking):
        # Windows 的匿名管道不能 select/poll。只允许一轮读写在途；取消/超时由
        # 调用方 close() 终止真实 worker，解除阻塞后再回收线程，不重放请求。
        result = bytearray()
        done = threading.Event()
        failures = []

        def transfer(data):
            try:
                while data:
                    written = os.write(proc.stdin.fileno(), data[:65536])
                    if not written:
                        raise BrokenPipeError
                    data = data[written:]
                while not result.endswith(b'\n'):
                    block = os.read(proc.stdout.fileno(), 65536)
                    if not block:
                        raise BrokenPipeError
                    result.extend(block)
                    if len(result) > 2**20:
                        raise RuntimeError(f'本地 {self._name} 响应过大')
            except BaseException as exc:
                failures.append(exc)
            finally:
                done.set()

        thread = threading.Thread(target=transfer, args=(pending,), name='wemm-pipe', daemon=True)
        thread.start()
        self._io_thread = thread
        while True:
            self._check()
            left = deadline - time.monotonic()
            if left <= 0:
                stage = '推理' if asking else '加载模型'
                raise RuntimeError(f'本地 {self._name} {stage}超时（{timeout} 秒）')
            if done.wait(min(.05, left)):
                break
        thread.join()
        self._io_thread = None
        self._check()
        if failures:
            if isinstance(failures[0], OSError):
                raise RuntimeError(f'本地 {self._name} 进程意外退出，请检查运行环境和设备可用内存') from failures[0]
            raise failures[0]
        return result

    def _poll_transfer(self, proc, pending, deadline, timeout, request):
        result = bytearray()
        poll = select.poll()
        if pending:
            poll.register(proc.stdin, select.POLLOUT)
        poll.register(proc.stdout, select.POLLIN)
        while True:
            self._check()
            if time.monotonic() >= deadline:
                stage = '推理' if request else '加载模型'
                raise RuntimeError(f'本地 {self._name} {stage}超时（{timeout} 秒）')
            for fd, events in poll.poll(100):
                if fd == proc.stdin.fileno():
                    if events & select.POLLOUT:
                        pending = pending[os.write(fd, pending[:select.PIPE_BUF]):]
                    else:
                        pending = pending[:0]
                    if not pending:
                        poll.unregister(fd)
                    continue
                chunk = os.read(fd, 65536)
                if not chunk:
                    raise RuntimeError(f'本地 {self._name} 进程意外退出，请检查运行环境和设备可用内存')
                result.extend(chunk)
                if len(result) > 2**20:
                    raise RuntimeError(f'本地 {self._name} 响应过大')
                if result.endswith(b'\n'):
                    return result

    def _wemm_request(self, request):
        # 只认已经验证的硬件故障回执，不重放断管、超时、输入或协议错误。
        # 设备选择和自动模式的 CPU 候选在任务开始时就已固定。
        cpu = self._wemm_device is not None and self._wemm_device.kind == 'cpu'
        try:
            try:
                reply = self._exchange(request, _CPU_ASK_TIMEOUT if cpu else _ASK_TIMEOUT)
            except _MpsMemoryError:
                # 长任务中 Metal 的驱动占用会逐轮增长。仅在这个 worker 已成功
                # 回答过问题，且当前请求没有结果时，回收它并在原卡冷启一次。
                # 不能对启动失败、首问失败或同一问题再次失败进行循环重试。
                if not self.last_stats or self._wemm_device.kind != 'mps':
                    raise
                self._check()
                self._stop_worker()
                self._check()
                self.info, self.last_stats = {}, {}
                self._start('')  # 重验快照、设备身份和新进程的可用内存。
                self._check()
                reply = self._exchange(request, _ASK_TIMEOUT)
        except _MpsUnavailable as exc:
            self._fallback_mps(exc)
            reply = self._exchange(request, _CPU_ASK_TIMEOUT)
        if self._wemm_device is not None and request.get('op') != 'ask_batch':
            _device_stats(reply['stats'], self._wemm_device.kind)
            if self._wemm_device.kind == 'cuda':
                self._cuda_window(reply['stats'])
            if (self._wemm_device.kind == 'mps'
                    and reply['stats']['mps_limit_bytes'] != self.info['mps_limit_bytes']):
                raise RuntimeError('本地 WeMM MPS 任务内存预算发生变化')
        return reply

    def ask(self, prompt, *, video=None, start=None, end=None, audio=True,
            max_frames=12, max_new_tokens=256, peak_t=None, audio_only=False):
        """audio_only=True 只听当前视频段，不看画面。无音轨、音轨与段无交集或
        采样全零时不调用模型，返回空串，原因见 last_stats['skip_reason']。
        音频解码失败报错；非静音（含音乐、噪声）返回模型原文，不等于存在发言。
        """
        with self._lock:
            self._check()
            if self._proc is None:
                raise RuntimeError('请在 with WeMMRuntime(...) 中执行本地推理')
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 200000:
                raise ValueError('本地 WeMM 提示词为空或过长')
            if type(audio_only) is not bool or (audio_only and (video is None or audio is not True)):
                raise ValueError('本地 WeMM 纯音频模式需要本地视频且 audio=True')
            if type(max_frames) is not int or not 1 <= max_frames <= 24:
                raise ValueError('本地 WeMM 抽帧数应为 1 至 24 的整数')
            if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 2048:
                raise ValueError('本地 WeMM 输出长度应为 1 至 2048 的整数')
            if video is not None:
                video = _local_video(video)
                if (any(v is not None and not math.isfinite(v) for v in (start, end, peak_t))
                        or (start or 0) < 0 or (end is not None and end <= (start or 0))):
                    raise ValueError('本地 WeMM 视频时间范围无效')
            request = dict(prompt=prompt, video=video, start=start, end=end, audio=audio, audio_only=audio_only,
                           max_frames=max_frames, max_new_tokens=max_new_tokens, peak_t=peak_t)
            try:
                reply = self._wemm_request(request)
                stats = reply['stats']
                if video is not None and self._wemm_device is not None:
                    mode = 'audio' if audio_only else 'video_audio' if audio and stats.get('has_audio') else 'video'
                    skip = stats.get('skip_reason')
                    if (stats.get('mode') != mode or type(stats.get('has_audio')) is not bool
                            or type(stats.get('audio_tokens')) is not int or stats['audio_tokens'] < 0
                            or bool(stats['audio_tokens']) != (mode != 'video' and not skip)
                            or (skip and (not audio_only or reply['text'] or skip not in (
                                'no_audio_stream', 'outside_audio_stream', 'digital_silence')))):
                        raise RuntimeError('本地 WeMM 音视频模式或音频 token 无效')
                self.last_stats = stats
                self._record_metrics(stats)
                return reply['text']
            except BaseException:
                self.close()
                raise

    def ask_batch(self, rows):
        """只接收两个独立的逐片问题。None 表示未生成，可按原顺序逐条推理。"""
        from .wemm_worker import _check_batch_rows

        with self._lock:
            try:
                self._check()
                if self._proc is None:
                    raise RuntimeError('请在 with WeMMRuntime(...) 中执行本地推理')
                self.last_stats = {}  # 每行的统计只随该行返回，不留待读结果。
                if self._wemm_device is None or self._wemm_device.kind != 'cuda':
                    return None
                if self.info.get('device') != 'cuda:0' or self.info.get('dtype') != 'torch.bfloat16':
                    raise RuntimeError('本地 WeMM 批量生成设备或精度无效')
                _check_batch_rows(rows)
                requests = [row.copy() for row in rows]
                video = _local_video(requests[0]['video'])
                for row in requests:
                    row['video'] = video
                self._check()
                reply = self._wemm_request(dict(op='ask_batch', rows=requests))
                result = _batch_reply(reply, requests)
                if result:
                    self._cuda_window(result[0]['stats'])
                    for row in result:
                        self._record_metrics(row['stats'])
                self._check()
                return result
            except BaseException:
                self.close()
                raise

    def compare_pair(self, png: bytes, prompt: str) -> float:
        """在当前任务中比较一张上下拼图，返回 logit(A) - logit(B)。"""
        from .wemm_worker import _pair_image, _valid_pair_grid

        with self._lock:
            self._check()
            if self._proc is None:
                raise RuntimeError('请在 with WeMMRuntime(...) 中执行本地推理')
            # 和 ask 一样，调用方参数错误不向进程写入，也不撤销现有租约。
            _pair_image(png, prompt).close()
            request = dict(op='compare_pair', png=base64.b64encode(png).decode('ascii'), prompt=prompt)
            try:
                reply = self._wemm_request(request)
                if (not isinstance(reply, dict) or set(reply) != {'score', 'stats'}
                        or type(reply['score']) is not float or not math.isfinite(reply['score'])):
                    raise RuntimeError('本地 WeMM 图片比较响应无效')
                stats = reply['stats']
                mps = self._wemm_device is not None and self._wemm_device.kind == 'mps'
                if (not isinstance(stats, dict) or stats.get('mode') != 'image_pair'
                        or type(stats.get('input_tokens')) is not int or not 0 < stats['input_tokens'] < 4096
                        or (not mps and (type(stats.get('peak_reserved_mib')) is not int
                                         or stats['peak_reserved_mib'] < 0))
                        or not _valid_pair_grid(stats.get('grid'))):
                    raise RuntimeError('本地 WeMM 图片比较统计无效')
                self.last_stats = stats
                self._record_metrics(stats)
                return reply['score']
            except BaseException:
                self.close()
                raise

    def _stop_worker(self):
        proc, self._proc = self._proc, None
        try:
            if proc is not None:
                # 不依赖 Python GC 或 empty_cache：退出进程归还整个 GPU context。
                try:
                    if self._win_worker is not None:
                        win, self._win_worker = self._win_worker, None
                        win.stop()
                    elif self._win_warm and _WINDOWS:
                        # 未确认启动时实际解释器还在等第一个字节。先送 EOF 让它和
                        # venv 跳板一起退出，避免只杀跳板后孙进程仍占着私有目录。
                        proc.stdin.close()
                        try:
                            proc.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            pass
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                finally:
                    self.returncode = proc.returncode
                    proc.stdin.close()
                    if self._io_thread is not None:
                        self._io_thread.join(timeout=2)
                        self._io_thread = None
                    proc.stdout.close()
        finally:
            if self._lease is not None:
                self._lease.close()
                self._lease = None
            if self._tmp is not None:
                _dispose_job(self._tmp)
                self._tmp = None

    def close(self):
        self._closed.set()
        with self._lock:
            self._stop_worker()

    def __exit__(self, *_):
        self.close()


def _ui_pool():
    if _NATIVE:
        from .wemm_windows_pool import pool
    else:
        from .wemm_pool import pool
    return pool


def prefetch_wemm(lora=None):
    """显式、异步预读；不接收任务素材。Linux 的预读快照只服务原版。"""
    if lora is None:
        _ui_pool().prefetch()
    elif _NATIVE:
        _ui_pool().prefetch(lora)
    else:
        _ui_pool().discard()


def discard_wemm():
    """异步驱逐预读和空闲快照，借出的快照在任务结束后驱逐。"""
    _ui_pool().discard()


def warm_session(run_dir, cancel_event=None):
    """UI 单任务上下文。未启用复用或缺环境时由 analyze 按原设备策略启动。"""
    return _ui_pool().session(run_dir, cancel_event)
