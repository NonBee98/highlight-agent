"""Qwen3-VL 2B Q8：独占离线服务，双帧取 A/B 对数概率，切片评估独立生成文本。"""
import base64
import errno
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
from time import monotonic as now, sleep

from ..paths import wemm_python
from . import acceleration as accel
from .trace import diagnostics_enabled
from .assessment_runtime import check_clip_prompt, check_clip_session, clip_text, evaluate_clip
from .local_models import MANUAL_PAIR_PROMPT, QWEN_PAIR_PROMPT as PAIR_PROMPT
from .model_devices import is_cuda_uuid, model_devices
from .qwen_worker import DIST, HOST, MMPROJ, SERVER, WEIGHTS


def _nvidia_dir():
    # 独立环境的 Python 小版本可能与启动器不同。不运行解释器探测，也不搜索系统库。
    lib = wemm_python().parent.parent / 'lib'
    if ':' in str(lib) or ';' in str(lib):
        raise ValueError('独立环境路径不能包含 LD_LIBRARY_PATH 分隔符')
    roots = [p for p in lib.glob('python3.*/site-packages/nvidia')
             if re.fullmatch(r'python3\.[0-9]+', p.parents[1].name) and p.is_dir()]
    # 未安装或存在多版时仍使用原版的 3.12 布局。
    return roots[0] if len(roots) == 1 else lib / 'python3.12/site-packages/nvidia'


_PYTHON = Path(sys.executable)
_WORKER = Path(__file__).with_name('qwen_worker.py').resolve()
_NVIDIA = _nvidia_dir()
_LOCK = Path('/mnt/e/cache/highlight_wemm/runtime/gpu.lock')
_SMI = '/usr/lib/wsl/lib/nvidia-smi'
_MIB = 1 << 20
# llama-server 本身只是入口，服务实现及主要原生库也固定版本。
_FILES = {
    SERVER: '3d3dbd25e75064983ba146f5c886e94dc021a5b5af927666c44fbf2973e3d340',
    DIST / 'libllama-server-impl.so': 'ee469ac315be9c7b810817f3aca5132fb130abeaf2ac9341c59c75c369ebcbf6',
    DIST / 'libllama-common.so.1.1.1': '6fb3ab7ce75cd70da618e70f195d5b9e8c46e9e4d2525247603654c63df71a53',
    DIST / 'libllama.so.1.1.1': 'd53f54e66b09b364591746d30ae0622801faf1287a5c839c2700081110b24b67',
    DIST / 'libmtmd.so.1.1.1': 'de7e2a676e447da04e181e0499cb33f946071261b150177c5b8221a7ba2190a9',
    DIST / 'libggml.so.1.2.0': '9793733fafb658222f073e551128f2f5b5862070f063fcb401f4c2e5421cf108',
    DIST / 'libggml-base.so.1.2.0': '34655db401f5c2334e7db96a94d635eec3def9a591f1f57a0a2f124f1f6df6f0',
    DIST / 'libggml-cuda.so': '6f1c5de08cb889b1f4ca1dc7d45ac500341ed46cbcbcc28c2a5c029bf7207edb',
    WEIGHTS: '1e8db19207c8ce0733ddd78c2eff8a9e22c27c82f4443df94c25792ed8fe04f2',
    MMPROJ: 'f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82',
}
_QUEUE_S, _VERIFY_S, _RUN_S, _POLL_S = 600, 120, 120, 0.2
_CHAT = '/v1/chat/completions'
_PARAMS = dict(grammar='root ::= [AB]\n', max_tokens=1, temperature=1, logprobs=True,
               top_logprobs=20, post_sampling_probs=False, cache_prompt=False, seed=0,
               samplers=['temperature'], top_k=0, top_p=1, min_p=0, repeat_penalty=1, stream=False)
_CLIP_PARAMS = dict(max_tokens=320, temperature=0, seed=0, cache_prompt=False, stream=False,
                    chat_template_kwargs=dict(enable_thinking=False))


def _chat_body(png, prompt, params):
    url = 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')
    content = [dict(type='image_url', image_url=dict(url=url)), dict(type='text', text=prompt)]
    return json.dumps(dict(**params, messages=[dict(role='user', content=content)]),
                      ensure_ascii=False).encode()


def _body(png, *, auto=False):
    return _chat_body(png, PAIR_PROMPT if auto else MANUAL_PAIR_PROMPT, _PARAMS)


def _clip_response(data, *, constrained=False):
    try:
        reply = json.loads(data)
        usage = reply['usage']
        count = usage['completion_tokens']
        choice, = reply['choices']
        if (type(count) is not int or not 0 < count <= _CLIP_PARAMS['max_tokens']
                or type(usage['prompt_tokens']) is not int or usage['prompt_tokens'] <= 0
                or usage.get('prompt_tokens_details', {}).get('cached_tokens', 0) != 0
                or (constrained and choice.get('finish_reason', 'stop') != 'stop')
                or choice.get('logprobs') is not None):
            raise ValueError
        # 只接收最终答复，不用 reasoning_content 或 A/B 概率填充空结果。
        return clip_text(choice['message']['content'])
    except (KeyError, TypeError, ValueError, AttributeError):
        raise RuntimeError('本地 Qwen 切片评估响应无效') from None


def _score(data):
    try:
        reply = json.loads(data)
        usage = reply['usage']
        if (usage['completion_tokens'] != 1 or usage['prompt_tokens'] <= 0 or
                usage.get('prompt_tokens_details', {}).get('cached_tokens', 0) != 0):
            raise ValueError
        choice, = reply['choices']
        raw = choice['message']['content']
        token, = choice['logprobs']['content']
        top = token['top_logprobs']
        if raw not in ('A', 'B') or token['token'] != raw or not 2 <= len(top) <= _PARAMS['top_logprobs']:
            raise ValueError
        values = {}
        for item in top:
            label = item['token']
            if label not in ('A', 'B'):
                continue
            lp = item['logprob']
            if (label in values or type(lp) not in (float, int) or not math.isfinite(lp)
                    or lp > 0 or math.exp(lp) == 0):
                raise ValueError
            values[label] = lp
        a, b = values['A'], values['B']
        if (math.exp(a) + math.exp(b) > 1.0001 or type(token['logprob']) not in (float, int)
                or not math.isclose(token['logprob'], values[raw], abs_tol=1e-6)):
            raise ValueError
        return float(a - b)
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        raise RuntimeError('本地 Qwen 未返回有效、完整的 A/B 对数概率') from None


def _check(cancel, deadline=None):
    if cancel is not None and cancel.is_set():
        raise RuntimeError('本地 Qwen 任务已取消')
    if deadline is not None and now() >= deadline:
        raise TimeoutError('本地 Qwen 任务超时')


def _verify(cancel):
    deadline = now() + _VERIFY_S
    model_bytes = 0
    for path, expected in _FILES.items():
        if path.resolve(strict=True) != path or not path.is_file():
            raise RuntimeError(f'本地 Qwen 文件路径异常：{path.name}')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            while chunk := stream.read(4 << 20):
                _check(cancel, deadline)
                digest.update(chunk)
            if path in (WEIGHTS, MMPROJ):
                model_bytes += stream.tell()
        if digest.hexdigest() != expected:
            raise RuntimeError(f'本地 Qwen 文件 SHA256 不符：{path.name}')
    if not os.access(SERVER, os.X_OK):
        raise RuntimeError('本地 Qwen 引擎不可执行')
    # 全层上卡；按已校验的量化权重、视觉投影和单槽 4096 上下文工作区估算准入量。
    return (model_bytes + _MIB - 1) // _MIB + 512


def _environment(home, mask=''):
    return dict(PATH=home + '/bin', HOME=home, TMPDIR=home, TMP=home, TEMP=home, XDG_CACHE_HOME=home,
                LD_LIBRARY_PATH=f'{DIST}:{_NVIDIA}/cublas/lib:{_NVIDIA}/cuda_runtime/lib:/usr/lib/wsl/lib',
                CUDA_VISIBLE_DEVICES=mask,
                HF_HUB_OFFLINE='1', CUDA_DISABLE_PTX_JIT='1', CUDA_DISABLE_JIT='1', CUDA_CACHE_DISABLE='1')


class _GPUUnavailable(accel.DeviceError):
    pass


def _sample(env, gpu):
    mask = env.get('CUDA_VISIBLE_DEVICES')
    if not is_cuda_uuid(mask):
        raise accel.DeviceError('本地 Qwen 需要指定唯一的 CUDA 显卡')
    try:
        out = subprocess.run([_SMI, '--id=' + mask, '--query-gpu=uuid,memory.total,memory.free',
                              '--format=csv,noheader,nounits'],
                             env=env, check=True, capture_output=True, text=True, timeout=2,
                             stdin=subprocess.DEVNULL).stdout.strip()
    except subprocess.SubprocessError:
        raise _GPUUnavailable('本地 Qwen 无法获取所选显卡的显存数据') from None
    except OSError:
        raise accel.DeviceError('本地 Qwen 无法启动显存检查') from None
    identity, _, numbers = out.partition(',')
    if identity.lower() != mask.lower() or not re.fullmatch(r' *[0-9]+, *[0-9]+', numbers):
        raise accel.DeviceError('本地 Qwen 未返回所选显卡的有效显存数据')
    total, free = map(int, numbers.split(','))
    if not 0 <= free <= total or not 0 < total < 1 << 44 or total != gpu.get('total_mib', total):
        raise RuntimeError('本地 Qwen 显存数据异常')
    if 'baseline_free_mib' not in gpu:
        from .wemm_worker import _cuda_capacity
        budget = _cuda_capacity(total * _MIB, free * _MIB) // _MIB
        if budget < gpu['required_mib']:
            raise _GPUUnavailable('本地 Qwen 所选显卡可用显存不足')
        gpu.update(total_mib=total, baseline_free_mib=free, budget_mib=budget)
    # 独立 llama-server 无 PyTorch 分配器回执。整卡空闲量降幅包含其他进程，
    # 只作保守监测，不当作自身缓存加回；运行中空闲量回升也不放宽初始预算。
    gpu['min_free_mib'] = min(gpu.get('min_free_mib', free), free)
    gpu['peak_delta_mib'] = gpu['baseline_free_mib'] - gpu['min_free_mib']
    if gpu['peak_delta_mib'] > gpu['budget_mib']:
        raise RuntimeError(f'本地 Qwen 触发显存保护，剩余 {free} MiB')


def _owns_listener(pid, port):
    endpoint = f'0100007F:{port:04X}'
    with open('/proc/net/tcp', encoding='ascii') as table:
        owners = {f'socket:[{row[9]}]' for row in map(str.split, table)
                  if row[1] == endpoint and row[3] == '0A'}
    if len(owners) != 1:
        return False
    for fd in Path(f'/proc/{pid}/fd').iterdir():
        try:
            if os.readlink(fd) in owners:
                return True
        except FileNotFoundError:
            continue
    return False


def _exchange(proc, port, path, body=None, key=None):
    # 直连、不用代理、不跟重定向。建立连接后再验监听者，随后才允许发送请求。
    conn = http.client.HTTPConnection(HOST, port, timeout=15)
    conn.set_debuglevel(0)
    try:
        conn.connect()
        if proc.poll() is not None or not _owns_listener(proc.pid, port):
            raise RuntimeError('本地 Qwen 监听进程不符')
        headers = {'Content-Type': 'application/json'}
        if key is not None:
            headers['Authorization'] = 'Bearer ' + key
        conn.request('GET' if body is None else 'POST', path, body=body, headers=headers)
        response = conn.getresponse()
        return response.status, response.read(1 << 20)
    except http.client.HTTPException:
        raise RuntimeError('本地 Qwen 服务响应异常') from None
    finally:
        conn.close()


def _ready(proc, port, cancel, deadline):
    while proc.poll() is None:
        _check(cancel, deadline)
        try:
            status, body = _exchange(proc, port, '/health')
        except ConnectionRefusedError:
            status = 503
        if status == 200 and json.loads(body).get('status') == 'ok':
            if _exchange(proc, port, _CHAT, b'{}')[0] != 401:
                raise RuntimeError('本地 Qwen 服务未拒绝未认证请求')
            return
        if status != 503:
            raise RuntimeError(f'本地 Qwen 服务状态异常：{status}')
        sleep(.05)
    raise RuntimeError(f'本地 Qwen 加载失败，进程退出码 {proc.returncode}')


def _launch(port, lock_fd, env, key):
    # 密钥只经匿名内存文件传入，不放入参数、环境、任务文件或进程日志。
    with os.fdopen(os.memfd_create('qwen-auth'), 'w+b') as auth:
        os.fchmod(auth.fileno(), 0o600)
        auth.write((key + '\n').encode('ascii'))
        auth.seek(0)
        return subprocess.Popen(
            [str(_PYTHON), '-IBS', str(_WORKER), str(os.getpid()), str(port), str(auth.fileno())],
            cwd=env['HOME'], env=env, start_new_session=True, pass_fds=(lock_fd, auth.fileno()),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _stop(proc, stats):
    requested = proc.poll() is None
    if requested:
        proc.terminate()
        try:
            proc.wait(timeout=.5)
        except subprocess.TimeoutExpired:
            proc.kill()
    stats.update(exit_code=proc.wait(), reaped=True)
    with socket.socket() as sock:
        sock.settimeout(1)
        stats['port_closed'] = sock.connect_ex((HOST, stats['port'])) == errno.ECONNREFUSED
    if not stats['port_closed']:
        raise RuntimeError('本地 Qwen 端口未关闭')
    return requested


def _infer(images, lock_fd, env, cancel, stats, *, auto=False, evaluate=None):
    _check(cancel)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = stats['port'] = sock.getsockname()[1]
    done = threading.Event()
    problems, results = [], []
    gpu = stats['gpu']
    key = secrets.token_hex(32)
    start = now()
    deadline = start + _RUN_S
    _check(cancel, deadline)

    def guard():
        tick = start + _POLL_S
        try:
            while not done.wait(max(0, tick - now())):
                _check(cancel, deadline)
                if proc.poll() is not None:
                    raise RuntimeError(f'本地 Qwen 服务意外退出：{proc.returncode}')
                tick = now() + _POLL_S
                _sample(env, gpu)
        except BaseException as exc:
            problems.append(exc)
            proc.kill()  # 同时打断阻塞中的本地 HTTP 读取，主线程统一 wait。

    watcher = threading.Thread(target=guard, name='qwen-vram-guard')
    proc = _launch(port, lock_fd, env, key)
    try:
        stats['pid'] = proc.pid
        watcher.start()
        _ready(proc, port, cancel, deadline)
        stats['load_s'] = round(now() - start, 3)

        def request(body):
            _check(cancel, deadline)
            status, data = _exchange(proc, port, _CHAT, body, key)
            if status != 200:
                raise RuntimeError(f'本地 Qwen 评分失败：HTTP {status}')
            stats['auth_checked'] = True
            return data

        if evaluate is None:
            for png in images:
                results.append(_score(request(_body(png, auto=auto))))
                stats['scored_pairs'] = len(results)
        else:
            png, = images

            def generate(prompt, choices):
                params = _CLIP_PARAMS
                if choices:
                    words = ' | '.join(json.dumps(word, ensure_ascii=False) for word in choices)
                    params = dict(params, grammar=f'root ::= {words}\n')
                data = request(_chat_body(png, prompt, params))
                return _clip_response(data, constrained=bool(choices))

            results.append(evaluate_clip(evaluate, generate, lambda: _check(cancel, deadline)))
            stats['described_clips'] = 1
    finally:
        done.set()
        try:
            if watcher.ident is not None:
                watcher.join()
            # 短会话也要有一次加载后的显存检查，避免与守护线程并发写入统计。
            if results and not problems:
                _check(cancel, deadline)
                _sample(env, gpu)
        finally:
            requested = _stop(proc, stats)
        if problems:
            raise problems[0] from None
    if not requested:
        raise RuntimeError('本地 Qwen 服务提前退出')
    _check(cancel, deadline)
    return results


def _run(pairs, run_dir, cancel_event, *, auto=False, evaluate=None):
    start = now()
    _check(cancel_event)
    devices = model_devices(cancel_event, cuda_only='Qwen')
    import fcntl
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    stats = dict(status='error', load_s=None, pid=None, port=None, gpu=dict(poll_s=_POLL_S),
                 exit_code=None, reaped=False, auth_checked=False, scored_pairs=0)
    try:
        if not isinstance(pairs, (tuple, list)) or not 1 <= len(pairs) <= 64:
            raise ValueError('本地 Qwen 需要 1 至 64 张双帧 PNG')
        images = tuple(pairs)
        if any(not isinstance(png, bytes) or not png.startswith(b'\x89PNG\r\n\x1a\n\0\0\0\rIHDR')
               or not png.endswith(b'\0\0\0\0IEND\xaeB`\x82') for png in images):
            raise ValueError('本地 Qwen 只接受 PNG 字节')
        _LOCK.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK.open('a+b') as lock:
            while True:
                _check(cancel_event, start + _QUEUE_S)
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    sleep(.1)
            stats['lock_wait_s'] = round(now() - start, 3)
            required_mib = _verify(cancel_event)
            with tempfile.TemporaryDirectory(dir=run_dir, prefix='qwen-') as home:
                # 只在启动前的单卡准入失败时尝试自动模式下一张卡；不重放请求。
                for i, (device, mask) in enumerate(devices):
                    _check(cancel_event)
                    env = _environment(home, mask)
                    gpu = dict(poll_s=_POLL_S, required_mib=required_mib)
                    try:
                        _sample(env, gpu)
                    except _GPUUnavailable:
                        _check(cancel_event)
                        if i == len(devices) - 1:
                            raise
                        continue
                    stats.update(device=device.label, gpu=gpu)
                    break
                results = _infer(images, lock.fileno(), env, cancel_event, stats,
                                 auto=auto, evaluate=evaluate)
        _check(cancel_event)
        if len(results) != len(images) or (evaluate is None and not all(math.isfinite(s) for s in results)):
            raise RuntimeError('本地 Qwen 评分数量或数值异常')
        stats['status'] = 'ok'
        return results
    except TimeoutError:
        stats['status'] = 'timeout'
        raise
    finally:
        if stats['status'] != 'ok' and cancel_event is not None and cancel_event.is_set():
            stats['status'] = 'cancelled'
        stats['gpu'].setdefault('min_free_mib', None)
        stats['elapsed_s'] = round(now() - start, 3)
        if diagnostics_enabled():
            # 设备标签可能来自驱动，不原样记录名称或物理标识。
            stats.pop('device', None)
            (run_dir / 'qwen_stats.json').write_text(json.dumps(stats, allow_nan=False), encoding='utf-8')


def score_pairs(pairs, run_dir, cancel_event=None, *, auto=False) -> list[float]:
    """按传入的时间顺序返回每张双帧 PNG 对应的 log P(A) - log P(B)。"""
    return _run(pairs, run_dir, cancel_event, auto=auto)


def run_clip_session(png, run_dir, evaluate, cancel_event=None):
    """一个切片复用一个已认证的回环服务和同一份运行预算。"""
    check_clip_session(png, evaluate)
    return _run((png,), run_dir, cancel_event, evaluate=evaluate)[0]


def describe_clip(png, prompt, run_dir, cancel_event=None) -> str:
    """一张片内拼图，一次独立的非流式文本生成。"""
    check_clip_prompt(prompt)
    return run_clip_session(png, run_dir, lambda ask: ask(prompt), cancel_event)
