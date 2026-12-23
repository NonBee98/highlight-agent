"""InternVL3.5 2B 双帧评分与切片评估客户端；应用进程不加载推理库。"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import threading
import time

from .assessment_runtime import check_clip_prompt, check_clip_session, clip_text, evaluate_clip
from .local_models import INTERNVL, MANUAL_PAIR_PROMPT, PAIR_PROMPT
from .model_devices import model_devices
from . import wemm_runtime as shared
from .trace import diagnostics_enabled
from .wemm_devices import diagnostic_fields

_WORKER = Path(__file__).with_name('internvl_worker.py').resolve()
_PNG = b'\x89PNG\r\n\x1a\n'


def _gpu_stats(data):
    if not shared._valid_cuda_stats(data, 5 << 30):
        raise RuntimeError(f'本地 {INTERNVL} 显存统计无效')
    return data


def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError(f'本地 {INTERNVL} 切片评估超时')
    return left


class _InternVLRuntime(shared.WeMMRuntime):
    _name = INTERNVL
    _result = ('score', float)
    _send_lease_fd = True

    def __init__(self, run_dir, cancel_event):
        # 父类按同一事件创建单卡环境并托管租约；本模型并不具备 WeMM 的 CPU 路径。
        if cancel_event is None:
            cancel_event = threading.Event()
        if cancel_event.is_set():
            raise RuntimeError(f'本地 {INTERNVL} 任务已取消')
        model_devices(cancel_event, cuda_only=INTERNVL)
        super().__init__(run_dir, cancel_event)
        self._worker = _WORKER

    def _accept_ready(self, ready, mask):
        self._cuda_window(_gpu_stats(ready))
        super()._accept_ready(ready, mask)

    def _image_request(self, png, prompt, *, deadline=None, **fields):
        self._check()
        request = dict(png=base64.b64encode(png).decode('ascii'), prompt=prompt, **fields)
        reply = self._exchange(request, shared._ASK_TIMEOUT if deadline is None else _remaining(deadline))
        self._cuda_window(_gpu_stats(reply['stats']))
        return reply

    def score(self, png, *, auto=False):
        with self._lock:
            reply = self._image_request(png, PAIR_PROMPT if auto else MANUAL_PAIR_PROMPT)
            if not math.isfinite(reply['score']):
                raise RuntimeError(f'本地 {INTERNVL} 返回非有限分数')
            self.last_stats = reply['stats']
            return reply['score']

    def finish(self):
        # 全部应答后以 EOF 正常退出；非零退出不能当成功。失败仍由 with 强制回收。
        with self._lock:
            self._check()
            self._proc.stdin.close()
            deadline = time.monotonic() + 10
            while self._proc.poll() is None:
                self._check()
                if time.monotonic() >= deadline:
                    raise RuntimeError(f'本地 {INTERNVL} 退出超时')
                self._closed.wait(.05)
            if self._proc.returncode:
                raise RuntimeError(f'本地 {INTERNVL} 退出异常：{self._proc.returncode}')
            self._check()


class _ClipRuntime(_InternVLRuntime):
    # 复用同一 worker、显卡租约和管道；不改动原评分客户端的响应类型。
    _result = ('text', str)

    def describe(self, png, prompt, choices, deadline):
        with self._lock:
            fields = dict(choices=list(choices)) if choices else {}
            reply = self._image_request(png, prompt, deadline=deadline, op='describe_clip', **fields)
            if set(reply) != {'text', 'stats'}:
                raise RuntimeError(f'本地 {INTERNVL} 切片评估响应无效')
            self.last_stats = reply['stats']
            return clip_text(reply['text'])


def run_clip_session(png, run_dir, evaluate, cancel_event=None):
    """只取一次租约、加载一次模型；所有提问共享原有生成时限。"""
    check_clip_session(png, evaluate)
    with _ClipRuntime(run_dir, cancel_event) as rt:
        deadline = time.monotonic() + shared._ASK_TIMEOUT

        def check():
            rt._check()
            _remaining(deadline)

        def generate(prompt, choices):
            return rt.describe(png, prompt, choices, deadline)

        result = evaluate_clip(evaluate, generate, check)
        rt.finish()
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError(f'本地 {INTERNVL} 任务已取消')
    return result


def describe_clip(png, prompt, run_dir, cancel_event=None) -> str:
    """单张片内拼图，成功生成并正常退出后才交付模型原文。"""
    check_clip_prompt(prompt)
    return run_clip_session(png, run_dir, lambda ask: ask(prompt), cancel_event)


def score_pairs(pairs, run_dir, cancel_event=None, *, auto=False) -> list[float]:
    """同一任务只加载一次，顺序返回每张双帧图的 logit(A) - logit(B)。"""
    if not isinstance(pairs, (list, tuple)) or not 1 <= len(pairs) <= 64:
        raise ValueError(f'本地 {INTERNVL} 需要 1 至 64 张双帧图')
    if any(not isinstance(p, bytes) or not p.startswith(_PNG) or len(p) > 32 << 20 for p in pairs):
        raise ValueError(f'本地 {INTERNVL} 只接受 PNG 字节')
    rt = _InternVLRuntime(run_dir, cancel_event)
    rt.run_dir.mkdir(parents=True, exist_ok=True)
    scores = []
    stats = dict(model=INTERNVL, requested=len(pairs), status='error', load_s=None,
                 budget_mib=None, peak_allocated_mib=None, peak_reserved_mib=None)
    try:
        with rt:
            stats.update(diagnostic_fields(rt.info))
            stats['min_budget_mib'] = stats['budget_mib']
            for png in pairs:
                scores.append(rt.score(png, auto=auto))
                for key in ('peak_allocated_mib', 'peak_reserved_mib'):
                    stats[key] = max(stats[key], rt.last_stats[key])
                stats['min_budget_mib'] = min(stats['min_budget_mib'], rt.last_stats['budget_mib'])
                stats['free_after_mib'] = rt.last_stats['free_after_mib']
            rt.finish()
        stats['status'] = 'ok'
        return scores
    except Exception as exc:
        if cancel_event is not None and cancel_event.is_set():
            stats['status'] = 'cancelled'
        stats['error'] = type(exc).__name__
        raise
    finally:
        stats.update(pid=rt.pid, scored=len(scores), returncode=rt.returncode)
        if diagnostics_enabled():
            (rt.run_dir / 'internvl_stats.json').write_text(
                json.dumps(stats, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
