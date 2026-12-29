"""原生编辑器的单个可回收推理进程。只在两次已确认的任务边界之间开放推理。"""
from __future__ import annotations

import atexit
from contextlib import contextmanager, nullcontext
import json
import os
import sys
from pathlib import Path
import threading
import time

from . import acceleration as accel, device_ui
from . import wemm_runtime as rt
from . import wemm_worker as worker
from .wemm_devices import diagnostic_fields
from .trace import diagnostics_enabled
from .wemm_native import open_local

_IDLE = 45.
_BOUNDARY_TIMEOUT = 15.


def _enabled():
    if rt._WINDOWS:
        return os.environ.get('HIGHLIGHT_WIN_WARM') == '1'
    return (sys.platform == 'darwin' and os.environ.get('HIGHLIGHT_MAC_WARM') == '1'
            and os.environ.get('HIGHLIGHT_LOCAL_REUSE') == '1')


def _candidate(event):
    choice = accel.selected(event)
    local = os.environ.get('HIGHLIGHT_LOCAL_REUSE') == '1'
    if (not _enabled() or (choice == 'cpu' and not local) or not rt._ROOT
            or not rt._PYTHON.is_file() or not rt._WORKER.is_file()):
        return None
    with open_local(Path(rt._ROOT) / 'models/WeMM-Video-2B/SHA256SUMS'):
        pass  # 只检查是否值得启动；真正的校验和加载都在原隔离进程内。
    devices = accel.candidates(event, model=True)
    if not devices:
        return None
    device = devices[0]
    if local and choice in ('auto', device.key):
        if device.kind == 'cpu' and device.key == 'cpu':
            return device
        if (device.kind == 'mps' and sys.platform == 'darwin' and accel.apple_silicon()
                and device.index == 0 and not device.uuid):
            return device
    if device.kind != 'cuda' or not rt._WINDOWS:
        return None
    mask = accel.cuda_mask(device)
    if (device.kind == 'cuda' and choice in ('auto', device.key) and worker._valid_mask(mask)
            and mask.lower() == device.uuid.lower()):
        return device
    return None


def _installation():
    return rt._ROOT, tuple((path, worker._stamp(path.stat())) for path in (rt._PYTHON, rt._WORKER))


class _ManagedRuntime(rt.WeMMRuntime):
    """池内常驻和冷启均沿用 WindowsWorker.stop 对真实解释器句柄的等待。"""

    def __init__(self, owner, run_dir, event=None):
        super().__init__(run_dir, event)
        self.owner, self.lease = owner, None

    def _stop_worker(self):
        # 在运行时锁内记录失败，不能让另一个 close() 因 _proc 已摘除而误报成功。
        try:
            super()._stop_worker()
        except BaseException:
            with self.owner.cv:
                self.owner.failed = True
                self.owner.cv.notify_all()
            raise
        # 交付给调用方的冷启进程已彻底退出，不必再等取消信号或调用方退栈。
        if self._closed.is_set() and not self._win_warm:
            with self.owner.cv:
                if self.lease is not None:
                    self.owner._release(self.lease)


class _Slot(_ManagedRuntime):
    """单一进程所有者。独立于任何任务句柄、输出目录和取消事件。"""

    _win_warm = True

    def __init__(self, owner, device=None):
        super().__init__(owner, rt._CACHE)
        self.probe = threading.Event()
        self.choice = accel.bind(self.probe)
        self._wemm_device = device
        self.prefetched = device is None
        self.generation = 0
        self.ready = self.retire = self.borrowed = False

    def prepare(self):
        if self._wemm_device is None:
            self._wemm_device = _candidate(self.probe)
            if self._wemm_device is None or self._wemm_device.kind != 'cuda':
                return False  # CPU 和 Apple 统一内存只在用户提交任务后加载。
        with self._lock:
            self._check()
            if (self._wemm_device is None or self.choice != accel.preference()
                    or self.choice not in ('auto', self._wemm_device.key)):
                return False
            self.installation = _installation()
            # 预读绝不自动换卡或启动 CPU 模型。失败后只有真实任务能走原设备策略。
            if self._wemm_device.kind == 'mps' and self.choice == 'auto':
                self._mps_cpu = next((d for d in accel.candidates(self.probe, model=True)
                                      if d.kind == d.key == 'cpu'), None)
            self._start(accel.cuda_mask(self._wemm_device) if self._wemm_device.kind == 'cuda' else '')
            return True

    def boundary(self, op):
        with self._lock:
            self._check()
            if op == 'begin_task':
                if self.installation != _installation():
                    raise RuntimeError('本地 WeMM 安装已变化')
                self.generation += 1
            response = self._exchange(dict(op=op, generation=self.generation), _BOUNDARY_TIMEOUT)
            stats = response['stats']
            rt._device_stats(stats, self._wemm_device.kind)
            if (self._wemm_device.kind == 'mps'
                    and stats['mps_limit_bytes'] != self.info.get('mps_limit_bytes')):
                raise RuntimeError('MPS 跨项目复用时预算发生变化')
            self.last_stats = {}
            if (response['text'] != op or set(response) != {'text', 'stats'}
                    or any(type(stats.get(k)) is not int or stats[k] != v
                           for k, v in (('pid', self.pid), ('generation', self.generation), ('cache_size', 0)))):
                raise RuntimeError('本地 WeMM 任务边界握手无效')
            return stats


class _Client:
    """每次借用发新句柄；离开 with 后旧引用不能再发问、关停或读取新任务的统计。"""

    def __init__(self, slot, run_dir, queued, waiting, activating, stats):
        self._slot = slot
        self._lock = slot._lock
        self.pid = slot.pid
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.last_stats = {}
        hit = slot.generation > 1
        self.info = dict(slot.info, prefetched=slot.prefetched or hit, warm_generation=slot.generation,
                         snapshot_pid=slot.pid, load_peak_reserved_mib=slot.info.get('peak_reserved_mib', 0),
                         cache_hit=hit, model_cache_hit=hit, dependencies_cache_hit=hit,
                         queue_s=round(waiting - queued, 3), prefetch_wait_s=round(activating - waiting, 3),
                         activation_s=round(time.monotonic() - activating, 3))
        self.info.update({k: v for k, v in stats.items() if k in self.info})
        self._log = self.run_dir / slot._worker.with_suffix('.log').name
        self._record(self.info)

    def _record(self, data):
        if not diagnostics_enabled():
            return
        fields = diagnostic_fields(data)
        device = getattr(getattr(self, '_slot', None), '_wemm_device', None)
        if name := device_ui.verified_model_name(device, data):
            fields['gpu'] = name
        with self._log.open('a', encoding='utf-8') as log:
            print(json.dumps(fields, ensure_ascii=False, allow_nan=False), file=log)

    def _call(self, method, *args, **kwargs):
        with self._lock:
            slot = self._slot
            if slot is None:
                raise RuntimeError('本地 WeMM 运行时已关闭')
            try:
                value = getattr(slot, method)(*args, **kwargs)
                self.last_stats = slot.last_stats
                # MPS 的同任务内存恢复取决于上一次成功回执。只在借用期内保留。
                if slot._wemm_device.kind != 'mps':
                    slot.last_stats = {}
                if self.last_stats:  # 批量结果的统计由场景后端分别记录，不在此缓存整组。
                    self._record(self.last_stats)
                return value
            except BaseException:
                slot.close()
                raise

    def ask(self, prompt, **kwargs):
        return self._call('ask', prompt, **kwargs)

    def ask_batch(self, rows):
        return self._call('ask_batch', rows)

    def compare_pair(self, png, prompt):
        return self._call('compare_pair', png, prompt)

    def close(self):
        with self._lock:
            if self._slot is not None:
                self._slot.close()
                self._slot = None

    def finish(self):
        with self._lock:
            slot, self._slot = self._slot, None
            if slot is None or slot.retire or not _enabled():
                return False
            try:
                slot.boundary('end_task')
                return True
            except (RuntimeError, OSError):
                # 回收失败销毁整个进程，不重放媒体，也不丢弃已完成的有效回答。
                return False


class _Pool:
    def __init__(self):
        self.cv = threading.Condition()
        self.slot = self.thread = self.active = self.cold = None
        self.stopping = self.again = self.failed = False
        self.handoffs = 0

    def _release(self, lease):
        # 由持有 cv 的调用者归还。取消事件可以复用，不能作为借用凭证。
        if self.active is lease and not self.failed:
            self.active = self.cold = None
            self.cv.notify_all()

    def _start(self, device=None, lora=None):
        self.slot = _Slot(self, device)
        self.slot._lora = lora
        self.thread = threading.Thread(target=self._own, args=(self.slot,), name='wemm-win-slot', daemon=True)
        try:
            self.thread.start()
        except RuntimeError:
            self.thread = self.slot = None

    def prefetch(self, lora=None):
        # UI 回调只登记意图，设备枚举、磁盘访问、管道 I/O 和回收均在锁外。
        with self.cv:
            choice = accel.preference()
            if not _enabled():
                self.discard()
                return
            if choice == 'cpu' or not rt._WINDOWS:
                if self.slot is not None and (self.slot.choice != choice or self.slot._lora != lora):
                    self.discard()
                return
            if self.stopping or self.failed or self.handoffs or self.active is not None:
                return
            slot = self.slot
            if slot is None:
                self._start(lora=lora)
            elif slot._closed.is_set() or slot.choice != choice or slot._lora != lora:
                self.discard()
                self.again = (lora,)
            elif slot.ready:
                slot.expires = time.monotonic() + _IDLE

    def discard(self):
        with self.cv:
            self.again = False
            if self.slot is not None:
                self.slot.retire = True
                if not self.slot.borrowed:
                    self.slot._closed.set()  # 中断启动握手、加载等待或空闲等待。
                self.cv.notify_all()

    def _drain(self, cancel, lease=None):
        # 调用者持有 cv。_closed 仅表示停止请求，只有 _own 收妥真实进程后才摘槽。
        # 冷启回退仍占有本次租约，只等旧槽；外部交卡还要等借用中的任务归还。
        deadline = time.monotonic() + rt._QUEUE_TIMEOUT
        self.discard()
        while True:
            if lease is not None:
                self._check(cancel, lease)
            elif cancel.is_set():
                raise InterruptedError('显卡交接已取消')
            if self.stopping or self.failed:
                raise accel.DeviceError('无法确认本地 WeMM 进程退出，请重启编辑器。')
            if self.slot is None and self.active is lease:
                return
            left = deadline - time.monotonic()
            if left <= 0:
                raise accel.DeviceError('等待本地 WeMM 交还显卡超时。')
            self.cv.wait(min(.05, left))

    @contextmanager
    def gpu_handoff(self, cancel):
        """只供实际 GPU 作业使用。先退预读再取显卡锁，直到作业结束都不重启预读。"""
        with self.cv:
            if cancel.is_set():
                raise InterruptedError('显卡交接已取消')
            self.handoffs += 1
        try:
            with self.cv:
                self._drain(cancel)
            yield
        finally:
            with self.cv:
                self.handoffs -= 1
                self.cv.notify_all()

    def _own(self, slot):
        try:
            if not slot.prepare():
                return
            with self.cv:
                slot.ready = True
                slot.expires = time.monotonic() + _IDLE
                self.cv.notify_all()
                while not self.stopping and not slot._closed.is_set():
                    proc = slot._proc
                    if (proc is None or proc.poll() is not None) and not slot.borrowed:
                        break
                    if slot.borrowed:
                        if slot._cancel.is_set():  # 包括调用方暂停在两次提问之间的情形。
                            break
                    elif (slot.retire or time.monotonic() >= slot.expires or not _enabled()
                          or slot.choice != accel.preference()):
                        break
                    self.cv.wait(.1)
                slot._closed.set()
        except Exception:
            pass  # 可选优化失败；正式请求仍经完整冷启动校验。
        finally:
            slot._closed.set()
            try:
                slot.close()
            except Exception:
                with self.cv:
                    self.failed = True  # 无法证明退出，后续交卡和借用必须拒绝。
            finally:
                with self.cv:
                    self.slot = self.thread = None
                    if slot.lease is not None:
                        self._release(slot.lease)
                    if self.again:
                        pending, self.again = self.again, False
                        self.prefetch(*pending)
                    self.cv.notify_all()

    def session(self, run_dir, cancel_event=None):
        event = cancel_event if cancel_event is not None else threading.Event()
        if _enabled():
            accel.bind(event)  # 排队前冻结用户选择，不把预读线程的选择当任务选择。
            if self.failed and accel.selected(event) != 'cpu':
                raise accel.DeviceError('无法确认本地 WeMM 进程退出，请重启编辑器。')
            try:
                device = _candidate(event)
            except (OSError, ValueError, RuntimeError):
                device = None
            if device is not None:
                return self._session(run_dir, event, device)
        self.discard()
        return None

    def _check(self, event, lease=None):
        if event.is_set():
            raise RuntimeError('本地 WeMM 任务已取消')
        if self.failed:
            raise accel.DeviceError('无法确认本地 WeMM 进程退出，请重启编辑器。')
        if self.stopping or (lease is not None and self.active is not lease):
            raise RuntimeError('本地 WeMM 运行时已关闭')

    def _take(self, event, device, deadline):
        lora = rt.wemm_lora.selected(event)
        if lora is not None:
            # Verify outside the pool lock, including a cache hit after a file was moved or overwritten.
            try:
                rt.wemm_lora.verified(lora)
            except rt.wemm_lora.LoRAError:
                self.discard()
                raise
        with self.cv:
            self._check(event)
            if self.slot is None and not self.handoffs and _enabled() and accel.selected(event) == accel.preference():
                self._start(device, lora)
            slot = self.slot
            while slot is not None and slot is self.slot and not slot._closed.is_set():
                if event.is_set() or time.monotonic() >= deadline or self.stopping:
                    self.discard()
                    self._check(event)
                    raise RuntimeError('本地 WeMM 预读排队超时')
                if (not _enabled() or slot.choice != accel.selected(event) or slot._lora != lora
                        or slot.ready and (time.monotonic() >= slot.expires or slot._wemm_device.key != device.key
                                           or slot._wemm_device.kind != device.kind
                                           or slot._wemm_device.uuid.lower() != device.uuid.lower())):
                    self.discard()
                    return None
                if slot.ready:
                    slot.borrowed = True
                    slot._cancel = event
                    return slot
                self.cv.wait(.05)
        return None

    @contextmanager
    def _session(self, run_dir, event, device):
        queued = time.monotonic()
        deadline = queued + rt._QUEUE_TIMEOUT
        with self.cv:
            while self.active is not None or self.handoffs:
                self._check(event)
                if time.monotonic() >= deadline:
                    raise RuntimeError('本地 WeMM 任务排队超时')
                self.cv.wait(.05)
            if event.is_set():
                self.discard()
            self._check(event)
            self.active = lease = object()
        slot = client = None
        keep = False
        try:
            waiting = time.monotonic()
            slot = self._take(event, device, deadline)
            if slot is not None:
                activating = time.monotonic()
                try:
                    stats = slot.boundary('begin_task')
                except (RuntimeError, OSError):
                    slot.close()  # 未提交任何媒体，才允许返回原设备选择和冷启动路径。
                else:
                    client = _Client(slot, run_dir, queued, waiting, activating, stats)
                    device_ui.note_wemm(event, device, client.info)
            self._check(event, lease)
            owner = slot
            if client is None:
                with self.cv:
                    self._check(event, lease)
                    self._drain(event, lease)
                    self.cold = owner = _ManagedRuntime(self, run_dir, event)
            # 只在 yield 期间让进程回收者代还租约。握手失败仍要冷启，正常退栈
            # 仍由本会话负责收尾；通信错误后即使取消迟到也不依赖已退出的监视线程。
            with (nullcontext(client) if client is not None else owner) as runtime:
                with self.cv:
                    self._check(event, lease)
                    owner._check()
                    owner.lease = lease
                yield runtime
                with self.cv:
                    self._check(event, lease)
                    owner.lease = None
            if client is not None:
                keep = client.finish()
            self._check(event, lease)
        finally:
            try:
                with self.cv:
                    if slot is not None and self.active is lease and self.slot is slot:
                        keep = keep and not (slot.retire or event.is_set() or self.stopping or slot._closed.is_set())
                        if keep:
                            slot.expires = time.monotonic() + _IDLE
                            slot.borrowed = False
                            slot._cancel = None
                        else:
                            slot._closed.set()
                        self.cv.notify_all()
                if not keep and slot is not None:
                    if client is not None:
                        client.close()
                    slot.close()
            finally:
                with self.cv:
                    self._release(lease)

    def shutdown(self):
        with self.cv:
            self.stopping = True
            self.discard()
            if self.slot is not None:
                self.slot._closed.set()
            cold, thread = self.cold, self.thread
        if cold is not None:
            cold.close()
        if thread is not None:
            thread.join(timeout=6)


pool = _Pool()
atexit.register(pool.shutdown)
