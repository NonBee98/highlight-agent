"""本地 WeMM 的轻量客户端；仅在独立进程里加载模型和 CUDA。"""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import select
import subprocess
import tempfile
import threading
import time


_ROOT = Path(__file__).resolve().parents[1]
_PYTHON = _ROOT / '.venv-wemm/bin/python'
_WORKER = Path(__file__).with_name('wemm_worker.py').resolve()
_CACHE = Path('/mnt/e/cache/highlight_wemm/runtime')
_LOAD_TIMEOUT = 300
_ASK_TIMEOUT = 240
_QUEUE_TIMEOUT = 600


def _environment(home):
    # 白名单而非复制父进程环境：不传项目密钥、代理、用户 HF 配置或 PYTHONPATH。
    return {
        'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'HOME': home, 'TMPDIR': home,
        'HF_HOME': home + '/hf', 'HF_MODULES_CACHE': home + '/modules',
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1',
        'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1', 'HF_HUB_DISABLE_PROGRESS_BARS': '1',
        'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1',
        'PYTORCH_JIT': '0', 'TORCH_COMPILE_DISABLE': '1', 'TORCHDYNAMO_DISABLE': '1',
        'CUDA_DISABLE_PTX_JIT': '1', 'CUDA_CACHE_DISABLE': '1',
    }


class WeMMRuntime:
    """一个 with 对应一个独占 GPU 的离线任务；ask 的返回值为原始模型文本。"""

    _name = 'WeMM'
    _result = ('text', str)
    _send_lease_fd = False

    def __init__(self, run_dir, cancel_event=None):
        self.run_dir = Path(run_dir)
        self._worker = _WORKER
        self.pid = self.returncode = None
        self._cancel = cancel_event
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._lease = self._tmp = self._proc = None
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
                self._acquire()
                self.run_dir.mkdir(parents=True, exist_ok=True)
                self._tmp = tempfile.TemporaryDirectory(dir=_CACHE, prefix='job-')
                home = self._tmp.name
                cmd = [str(_PYTHON), '-IBu', str(self._worker), str(os.getpid())]
                if self._send_lease_fd:
                    cmd.append(str(self._lease.fileno()))
                with (self.run_dir / self._worker.with_suffix('.log').name).open('ab') as log:
                    self._proc = subprocess.Popen(
                        cmd,
                        cwd=home, env=_environment(home), close_fds=True, bufsize=0,
                        # 父进程异常退出时，在内核清理 GPU 子进程前仍持同一把锁。
                        pass_fds=(self._lease.fileno(),),
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                    )
                self.pid = self._proc.pid
                self.info = self._exchange(None, _LOAD_TIMEOUT)['ready']
                if self._cancel is not None:
                    threading.Thread(target=self._watch_cancel, daemon=True).start()
                return self
            except BaseException as exc:
                self.close()
                if isinstance(exc, (ImportError, OSError)):
                    raise RuntimeError(f'本地 {self._name} 启动失败，请检查 WSL 环境和目录权限：{exc}') from exc
                raise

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
                    raise RuntimeError(f'本地 {self._name} 进程意外退出，请查看任务目录下的 {self._worker.stem}.log')
                result.extend(chunk)
                if len(result) > 2**20:
                    raise RuntimeError(f'本地 {self._name} 响应过大')
                if result.endswith(b'\n'):
                    try:
                        reply = json.loads(result)
                    except ValueError as exc:
                        raise RuntimeError(f'本地 {self._name} 响应无效') from exc
                    self._check()
                    if not isinstance(reply, dict):
                        raise RuntimeError(f'本地 {self._name} 响应格式无效')
                    if 'error' in reply:
                        raise RuntimeError(reply['error'])
                    # 图片比较只改变本次响应类型，原 ask 和共享管道的子类仍用各自的协议。
                    if isinstance(request, dict) and request.get('op') == 'compare_pair':
                        key, kind = 'score', float
                    else:
                        key, kind = self._result
                    if (request is None and not isinstance(reply.get('ready'), dict)) or (
                            request is not None and (not isinstance(reply.get(key), kind)
                                                     or not isinstance(reply.get('stats'), dict))):
                        raise RuntimeError(f'本地 {self._name} 响应字段不完整')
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
                path = Path(video)
                if '://' in str(video) or not path.is_file():
                    raise ValueError('本地 WeMM 只接受已存在的本地视频文件')
                video = str(path.resolve(strict=True))
                if (any(v is not None and not math.isfinite(v) for v in (start, end, peak_t))
                        or (start or 0) < 0 or (end is not None and end <= (start or 0))):
                    raise ValueError('本地 WeMM 视频时间范围无效')
            request = dict(prompt=prompt, video=video, start=start, end=end, audio=audio, audio_only=audio_only,
                           max_frames=max_frames, max_new_tokens=max_new_tokens, peak_t=peak_t)
            try:
                reply = self._exchange(request, _ASK_TIMEOUT)
                self.last_stats = reply['stats']
                return reply['text']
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
                reply = self._exchange(request, _ASK_TIMEOUT)
                if (not isinstance(reply, dict) or set(reply) != {'score', 'stats'}
                        or type(reply['score']) is not float or not math.isfinite(reply['score'])):
                    raise RuntimeError('本地 WeMM 图片比较响应无效')
                stats = reply['stats']
                if (not isinstance(stats, dict) or stats.get('mode') != 'image_pair'
                        or type(stats.get('input_tokens')) is not int or not 0 < stats['input_tokens'] < 4096
                        or type(stats.get('peak_reserved_mib')) is not int or stats['peak_reserved_mib'] < 0
                        or not _valid_pair_grid(stats.get('grid'))):
                    raise RuntimeError('本地 WeMM 图片比较统计无效')
                self.last_stats = stats
                return reply['score']
            except BaseException:
                self.close()
                raise

    def close(self):
        self._closed.set()
        with self._lock:
            proc, self._proc = self._proc, None
            try:
                if proc is not None:
                    # 不依赖 Python GC 或 empty_cache：退出进程归还整个 CUDA context。
                    try:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                    finally:
                        self.returncode = proc.returncode
                        proc.stdin.close()
                        proc.stdout.close()
            finally:
                if self._lease is not None:
                    self._lease.close()
                    self._lease = None
                if self._tmp is not None:
                    self._tmp.cleanup()
                    self._tmp = None

    def __exit__(self, *_):
        self.close()
