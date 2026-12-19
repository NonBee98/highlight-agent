"""UI 专用单槽。仅复用已封存的模型快照，不复用导入过推理依赖的进程。"""
from __future__ import annotations

import atexit
from contextlib import contextmanager
import os
import socket
import subprocess
import tempfile
import threading
import time

from . import acceleration as accel
from . import wemm_runtime as rt
from . import wemm_worker as worker

_IDLE = 180.


def _candidate():
    if (accel.preference() == 'cpu' or not hasattr(os, 'memfd_create') or not hasattr(socket, 'send_fds')
            or not rt._PYTHON.is_file() or not rt._WORKER.is_file()
            or not (worker._MODEL / 'SHA256SUMS').is_file()):
        return None
    worker._CpuBudget._require_ram(10)
    device = accel.candidates(model=True)[0]
    mask = accel.cuda_mask(device)
    return device if worker._valid_mask(mask) and mask.lower() == device.uuid.lower() else None


class _Slot(rt.WeMMRuntime):
    """控制通道。启动线程活到快照进程退出，不能使用短命的 UI 回调线程。"""

    def __init__(self):
        super().__init__(rt._CACHE)
        self.control = self.device = self.child = None
        self.generation = 0
        self.ready = self.borrowed = self.retire = False
        self.expires = time.monotonic() + _IDLE

    def prepare(self):
        if not self.generation:
            self.device = _candidate()
            self._check()
            if self.device is None:
                return False
            rt._CACHE.mkdir(parents=True, exist_ok=True)
            self._tmp = tempfile.TemporaryDirectory(dir=rt._CACHE, prefix='warm-')
            home = self._tmp.name
            self.control, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            with peer:
                cmd = [str(rt._PYTHON), '-IBu', str(self._worker), str(os.getpid()), 'prefetch', str(peer.fileno())]
                self._proc = subprocess.Popen(
                    cmd, cwd=home, env=dict(rt._environment(home), CUDA_VISIBLE_DEVICES=''),
                    close_fds=True, bufsize=0, pass_fds=(peer.fileno(),),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.pid = self._proc.pid
        else:
            self.control.sendall(b'next')
        standby = self._exchange(None, rt._LOAD_TIMEOUT)['ready']
        self.generation += 1
        self.child = standby.get('pid')
        if (type(self.child) is not int or self.child <= 1 or self.child == self.pid
                or standby != dict(phase='standby', pid=self.child, generation=self.generation)):
            raise RuntimeError('本地 WeMM 预读握手无效')
        return True

    def close(self):
        try:
            super().close()
        finally:
            if self.control is not None:
                self.control.close()


class _Session(rt.WeMMRuntime):
    slot = None

    def _start(self, mask):
        slot = self.slot
        if slot is None:
            return super()._start(mask)
        if (not mask or self._wemm_device.key != slot.device.key
                or mask.lower() != slot.device.uuid.lower()):
            self._stop_worker()  # 切卡或 CPU：先释放整份旧快照，再走原路径。
            return super()._start(mask)
        self._acquire()
        self._check()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._proc, self.pid = slot._proc, slot.child
        try:
            # 只通过继承的匿名本地通道转交本轮锁和日志；不开放端口，锁的同一
            # open file description 随任务进程存活，父进程异常退出也不会提前解锁。
            with (self.run_dir / self._worker.with_suffix('.log').name).open('ab') as log:
                packet = mask.encode('ascii')
                if socket.send_fds(slot.control, [packet], [self._lease.fileno(), log.fileno()]) != len(packet):
                    raise RuntimeError('本地 WeMM 预读激活失败')
            ready = self._exchange(None, rt._LOAD_TIMEOUT)['ready']
            if (ready.get('snapshot_pid') != slot.pid or ready.get('warm_generation') != slot.generation
                    or ready.get('manifest_sha256') != worker._MANIFEST
                    or ready.get('cache_hit') is not (slot.generation > 1)
                    or ready.get('dependencies_pid') != slot.child or ready.get('dependencies_cache_hit') is not False):
                raise RuntimeError('本地 WeMM 快照身份无效')
            self._accept_ready(ready, mask)
        except (RuntimeError, OSError):
            # 可能是库导入时已缓存了空 CUDA 掩码。未发媒体才允许在同一张卡冷启动；
            # 不根据预读错误换卡，原有 _start_wemm 仍是设备策略的唯一入口。
            self._stop_worker()
            self._check()
            super()._start(mask)

    def _stop_worker(self):
        slot, self.slot = self.slot, None
        if slot is not None:
            self._proc = None
            try:
                slot.close()
                self.returncode = slot.returncode
            finally:
                if self._lease is not None:
                    self._lease.close()
                    self._lease = None
        else:
            super()._stop_worker()

    def finish(self):
        with self._lock:
            self._check()
            if self.slot is None:
                return
            # 此时没有在途请求，严格一问一答；只有 waitpid 确认整个任务进程退出
            # 才允许复用。崩溃、超时、半包及取消走 close，销毁整个槽而非尝试重同步。
            try:
                end = b'{"op":"end"}\n'
                if os.write(self._proc.stdin.fileno(), end) != len(end):
                    return
                if self._exchange(None, 10)['ready'] != dict(phase='reaped', pid=self.pid):
                    return
            except (RuntimeError, OSError):
                self._check()
                return  # 不因缓存回收失败丢失已完成的结果。
            self._proc = self.slot = None
            self.returncode = 0
            self._lease.close()
            self._lease = None


class _Pool:
    def __init__(self):
        self.cv = threading.Condition()
        self.slot = self.active = self.thread = None
        self.stopping = self.again = False

    def prefetch(self):
        if rt._NATIVE:
            return  # 原生任务一律从新解释器启动，不进入 memfd/fork 预读协议。
        with self.cv:
            if self.stopping or self.active is not None:
                return
            if self.slot is not None:
                if self.slot._closed.is_set():
                    self.again = True
                else:
                    self.slot.expires = time.monotonic() + _IDLE
                return
            self.slot = _Slot()
            self.thread = threading.Thread(target=self._own, args=(self.slot,), name='wemm-snapshot', daemon=True)
            try:
                self.thread.start()
            except RuntimeError:
                self.slot = self.thread = None

    def discard(self):
        with self.cv:
            self.again = False
            if self.slot is not None:
                self.slot.retire = True
                if not self.slot.borrowed:
                    self.slot._closed.set()
                self.cv.notify_all()

    def _own(self, slot):
        try:
            while not slot._closed.is_set() and slot.prepare():
                with self.cv:
                    slot.ready = True
                    slot.expires = time.monotonic() + _IDLE
                    self.cv.notify_all()
                    while slot.ready or slot.borrowed:
                        if slot.borrowed:
                            self.cv.wait()
                            continue
                        left = slot.expires - time.monotonic()
                        try:
                            if slot._closed.is_set() or left <= 0 or slot._proc.poll() is not None:
                                slot._closed.set()
                                return
                            worker._CpuBudget._require_ram(2)
                        except Exception:
                            slot._closed.set()
                            return
                        self.cv.wait(min(2., left))
        except Exception:
            # 可选优化不可用（包括离线依赖、快照损坏）；真实任务仍经原有校验并明确报错。
            pass
        finally:
            with self.cv:
                slot._closed.set()
            try:
                slot.close()
            finally:
                with self.cv:
                    self.slot = self.thread = None
                    if self.again:
                        self.again = False
                        self.prefetch()
                    self.cv.notify_all()

    @contextmanager
    def session(self, run_dir, cancel_event=None):
        event = cancel_event if cancel_event is not None else threading.Event()
        accel.bind(event)  # 在任何队列等待之前冻结任务设备。
        client = _Session(run_dir, event)
        queued = time.monotonic()
        deadline = queued + rt._QUEUE_TIMEOUT
        with self.cv:
            while self.active is not None:
                client._check()
                if time.monotonic() >= deadline:
                    raise RuntimeError('本地 WeMM 任务排队超时')
                self.cv.wait(.1)
            client._check()
            if self.stopping:
                raise RuntimeError('本地 WeMM 运行时已关闭')
            self.active = client
        try:
            waiting = time.monotonic()
            with self.cv:
                while self.slot is not None:
                    client._check()
                    if time.monotonic() >= deadline:
                        raise RuntimeError('本地 WeMM 预读排队超时')
                    slot = self.slot
                    if accel.selected(event) == 'cpu':
                        slot._closed.set()
                        self.cv.notify_all()
                    if slot.ready and time.monotonic() >= slot.expires:
                        slot._closed.set()
                        self.cv.notify_all()
                    if slot.ready and not slot._closed.is_set():
                        slot.borrowed = True
                        client.slot = slot
                        break
                    self.cv.wait(.1)
            try:
                launching = time.monotonic()
                client.__enter__()
                client.info.update(queue_s=round(waiting - queued, 3), prefetch_wait_s=round(launching - waiting, 3),
                                   activation_s=round(time.monotonic() - launching, 3))
                yield client
                client.finish()
            finally:
                # __enter__ 也可能在打开进程之前失败（文件被移走或已取消）。
                client.close()
        finally:
            with self.cv:
                self.active = None
                if self.slot is not None:
                    slot = self.slot
                    if slot.borrowed:
                        slot.borrowed = slot.ready = False
                    if slot.retire or event.is_set():
                        slot._closed.set()
                self.cv.notify_all()

    def shutdown(self):
        with self.cv:
            self.stopping = True
            self.discard()
            active, thread = self.active, self.thread
        if active is not None:
            active.close()
            with self.cv:
                if self.slot is not None:
                    self.slot.borrowed = False
                    self.slot._closed.set()
                    self.cv.notify_all()
        if thread is not None:
            thread.join(timeout=4)


pool = _Pool()
atexit.register(pool.shutdown)
