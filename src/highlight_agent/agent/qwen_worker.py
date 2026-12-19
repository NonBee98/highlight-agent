"""一次性启动器：在独立、单线程的解释器中设父死保护，然后原 PID 换成 llama-server。"""
import os
from pathlib import Path
import sys


ROOT = Path('/mnt/e/cache/highlight_roughcut')
DIST = ROOT / 'native/dist/llama-b13332'
SERVER = DIST / 'llama-server'
WEIGHTS = ROOT / 'weights/qwen3vl_q8/Qwen3VL-2B-Instruct-Q8_0.gguf'
MMPROJ = WEIGHTS.with_name('mmproj-' + WEIGHTS.name)
HOST = '127.0.0.1'


def _arm(parent):
    import ctypes
    import resource
    import signal

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # PR_SET_PDEATHSIG；同时覆盖启动解释器到设置信号之间父进程消失的窗口。
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        raise SystemExit(125)


def _command(port, fd):
    return [str(SERVER), '--offline', '--host', HOST, '--port', str(port),
            '--api-key-file', f'/proc/self/fd/{fd}', '--no-warmup', '--load-mode', 'none',
            '-m', str(WEIGHTS), '--mmproj', str(MMPROJ), '--device', 'CUDA0',
            '-ngl', '99', '--fit', 'off',
            '-c', '4096', '--image-max-tokens', '512', '-t', '4', '--parallel', '1',
            '--no-webui', '--no-slots', '--cache-ram', '0', '--no-cache-prompt', '--log-disable']


if __name__ == '__main__':
    import runpy
    parent, port, fd = map(int, sys.argv[1:])
    _arm(parent)
    # CUDA0 是进程内唯一可见的逻辑卡；禁止把宿主机默认设备交给引擎。
    runpy.run_path(str(Path(__file__).with_name('model_devices.py')))['check_visible']()
    os.execv(SERVER, _command(port, fd))
