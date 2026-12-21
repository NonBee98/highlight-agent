"""Explicit, offline Apple Silicon smoke test. No user media or model weights."""
from importlib import metadata
import os
from pathlib import Path
import platform
import re
import runpy
import subprocess
import sys
import tempfile


_USAGE = ('用法：python -m highlight_agent.mac_check [--ai | --wemm]\n'
          '用合成片段检查 VideoToolbox；--ai 另测受管 PyTorch MPS，--wemm 另测 WeMM 的 MPS 启动条件（不加载模型）。')
_AGENT = Path(__file__).with_name('agent')


def _media(root, tmp):
    from .media_tools import media_path

    stage = '离线 FFmpeg 校验失败，请检查安装和数据目录权限。'
    try:
        with media_path(root):
            # media_path prepends the verified directory. Never search the rest of PATH.
            directory = Path(os.get_exec_path()[0])
            if directory.parent != root / 'media-tools':
                raise ValueError
            ffmpeg = [str(directory / 'ffmpeg'), '-nostdin', '-v', 'error', '-xerror', '-n']
            env = {'HOME': str(tmp), 'TMPDIR': str(tmp), 'PATH': '/usr/bin:/bin'}

            def run(*args):
                subprocess.run([*ffmpeg, *args], cwd=tmp, env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=30)

            stage = 'H.264 硬件编码未通过（h264_videotoolbox，禁止软件回退）。'
            run('-f', 'lavfi', '-i', 'testsrc2=size=320x192:rate=24:duration=0.5',
                '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=0.5',
                '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'h264_videotoolbox', '-allow_sw', '0',
                '-require_sw', '0', '-pix_fmt', 'nv12', '-b:v', '2M', '-c:a', 'aac', 'sample.mp4')
            if not (tmp / 'sample.mp4').stat().st_size:
                raise ValueError
            stage = 'VideoToolbox 解码或音视频回读未通过，无法确认硬件解码。'
            # FFmpeg 9.0.2 requires hardware for H.264 VT sessions. hwdownload also
            # rejects ordinary CPU frames if libavcodec silently retries in software.
            run('-hwaccel', 'videotoolbox', '-hwaccel_output_format', 'videotoolbox_vld',
                '-i', 'sample.mp4', '-map', '0:v:0', '-vf', 'hwdownload,format=nv12',
                '-fps_mode', 'passthrough', '-f', 'rawvideo', 'video.nv12',
                '-map', '0:a:0', '-c:a', 'pcm_s16le', '-f', 's16le', 'audio.pcm')
            video, audio = tmp / 'video.nv12', tmp / 'audio.pcm'
            # AAC may pad its last 1024-sample block. Check duration and signal.
            if (video.stat().st_size != 12 * 320 * 192 * 3 // 2 or not 48000 <= audio.stat().st_size <= 50048
                    or len(set(video.read_bytes()[:320 * 192])) < 2 or not any(audio.read_bytes())):
                raise ValueError
    except subprocess.TimeoutExpired:
        print('超时：' + stage)
        return False
    except Exception:
        print(stage)
        return False
    print('VideoToolbox：H.264 硬件编码、解码通过（12 帧 NV12，AAC 回读通过）。')
    return True


def _offline(event, args):
    if event in ('socket.__new__', 'socket.connect', 'socket.getaddrinfo', 'socket.bind',
                 'subprocess.Popen', 'os.exec', 'os.spawn', 'os.posix_spawn', 'os.system'):
        raise PermissionError


def _wemm_preflight(native, expected):
    """Run only the installed worker's device gates, never its model entry point."""
    from importlib import util

    stage = 14
    try:
        spec = util.spec_from_file_location('_wemm_check', _AGENT / 'wemm_worker.py')
        worker = util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        worker._native['_seatbelt']()
        sys.addaudithook(worker._native['_audit'])
        stage = 12
        import torch
        if not torch.backends.mps.is_available():
            return stage

        # The constructor groups BF16 and get_name errors. Mark their boundary
        # without parsing exceptions or repeating the probe or budget check.
        probe = worker._probe_mps
        stats = {}

        def marked_probe(t):
            nonlocal stage
            stage = 16
            tensor = probe(t)
            stage = 17
            return tensor

        def measure(t):
            nonlocal stats
            stats = native['check_mps'](t)
            return stats

        worker._probe_mps = marked_probe
        worker._shared = dict(native, check_mps=measure)
        stage = 15
        budget = worker._MpsBudget(torch)
        if budget.gpu != expected:
            return 18
        stage = 19
        try:
            budget.begin()
        except native['MpsUnavailable']:
            if stats and stats['mps_limit_bytes'] < 7_000_000_000:
                print('WEMM_LOW', stats['mps_limit_bytes'])
            return stage
        print('WEMM1', stats['mps_allocated_bytes'], stats['mps_driver_bytes'], stats['mps_limit_bytes'])
        return 0
    except Exception:
        return stage


def _worker(parent):
    """Only called by the verified isolated interpreter. Keep the lease until exit."""
    global _lease
    if (sys.platform != 'darwin' or platform.machine().lower() != 'arm64'
            or not sys.flags.isolated or not sys.flags.dont_write_bytecode
            or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0'):
        return 10
    native = runpy.run_path(str(_AGENT / 'native_runtime.py'))
    native['watch_parent'](parent)
    sys.addaudithook(_offline)
    stage = 11
    try:
        _lease = native['acquire_mps'](Path(os.environ['HIGHLIGHT_RUNTIME_ROOT']), parent, timeout=10)
        if type(_lease) is not int or _lease < 0:
            return stage
        if 'HIGHLIGHT_CHECK_MPS_NAME' in os.environ:
            return _wemm_preflight(native, os.environ['HIGHLIGHT_CHECK_MPS_NAME'])
        stage = 12
        import torch
        if not torch.backends.mps.is_available():
            return stage
        stage = 13
        native['configure_mps'](torch)
        x = torch.tensor([2.0, 3.0], device='mps')
        y = x.square().sum()
        torch.mps.synchronize()
        if x.device.type != 'mps' or y.device.type != 'mps' or y.item() != 13.0:
            return stage
        stats = native['check_mps'](torch)
        print('MPS1', stats['mps_allocated_bytes'], stats['mps_driver_bytes'], stats['mps_limit_bytes'])
        return 0
    except Exception:
        return stage


def _ai(root, tmp, *, wemm=False):
    from . import bootstrap, paths

    if 'HIGHLIGHT_WEMM_PYTHON' in os.environ or os.getenv('HIGHLIGHT_PORTABLE') == '1':
        print('MPS：仅检查受管运行库，不执行外置或便携解释器。')
        return False
    env = dict(HOME=str(tmp), TMPDIR=str(tmp), PATH='/usr/bin:/bin', HIGHLIGHT_RUNTIME_ROOT=str(root),
               TORCH_HOME=str(tmp), TORCH_DEVICE_BACKEND_AUTOLOAD='0', TORCH_COMPILE_DISABLE='1',
               PYTORCH_JIT='0', PYTORCH_ENABLE_MPS_FALLBACK='0', OMP_NUM_THREADS='1')
    if wemm:
        # Enumerate as the editor does, outside the no-subprocess sandbox. Don't
        # import the editor, read saved preferences or print hardware identities.
        try:
            accel = runpy.run_path(str(_AGENT / 'acceleration.py'))
            device, = (d for d in accel['candidates'](model=True) if d.kind == 'mps')
            if device.index != 0 or device.uuid or not device.name.strip():
                raise ValueError
        except Exception:
            print('WeMM：系统未能确认可用的 Apple GPU 候选，自动模式可能使用 CPU。')
            return False
        print('WeMM：系统已识别 Apple GPU 候选。')
        env.update(HIGHLIGHT_CHECK_MPS_NAME=device.name, CUDA_VISIBLE_DEVICES='', TORCHDYNAMO_DISABLE='1',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    launch = "import runpy,sys;sys.exit(runpy.run_path(sys.argv[1])['_worker'](int(sys.argv[2])))"
    try:
        with bootstrap._ai_lock(root, probe=True):
            home = bootstrap._active_home(root)
            if bootstrap._verified_mode(home) != 'cpu':  # The Mac non-CUDA wheel includes MPS.
                raise ValueError
            result = subprocess.run([str(paths._wemm_at(home)), '-IB', '-c', launch,
                                     str(Path(__file__).resolve()), str(os.getpid())], cwd=tmp, env=env,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    timeout=90, check=False)
    except subprocess.TimeoutExpired:
        print('MPS：自检超时，请关闭其他任务后重试。')
        return False
    except Exception:
        print('MPS：受管运行库忙、缺失或未通过校验。请关闭编辑器，运行 python -m highlight_agent.bootstrap --auto。')
        return False
    prefix = b'WEMM1' if wemm else b'MPS1'
    receipt = re.fullmatch(prefix + rb' ([0-9]{1,11}) ([0-9]{1,11}) ([0-9]{1,11})\n', result.stdout)
    if result.returncode == 0 and receipt:
        allocated, driver, limit = map(int, receipt.groups())
        # Mirror native_runtime's bounds. Probe tensors are live at measurement.
        cap, guard = (9_000_000_000, 10_000_000_000) if wemm else (8_000_000_000, 9_000_000_000)
        if 0 < allocated < limit and (1 << 30) <= limit <= cap and 0 < driver < guard:
            if wemm:
                if allocated > driver or limit < 7_000_000_000:
                    print('WeMM：MPS 统一内存数据或预算无效。')
                    return False
                print('WeMM：MPS 初始化通过。\nWeMM：BF16 算子通过（Conv3D、Conv1D、Unfold、SDPA）。\n'
                      'WeMM：PyTorch 与系统设备名一致。\nWeMM：统一内存预算通过（未加载模型或执行推理）。')
            print(f'MPS：张量实算通过。统一内存（字节）：已分配 {allocated}，驱动 {driver}，分配器上限 {limit}。')
            return True
    errors = {10: '需要原生 arm64 隔离解释器。', 11: '未取得独占锁，请关闭其他任务后重试。',
              12: '受管 PyTorch 无法使用 MPS。', 13: '张量运算或内存预算检查失败，请释放内存后重试。'}
    if wemm:
        errors.update({14: 'WeMM 预检脚本或 macOS 离线沙箱初始化失败。',
                       15: 'MPS 初始化或基础内存检查失败，请释放统一内存后重试。',
                       16: 'WeMM BF16 算子预检失败（Conv3D、Conv1D、Unfold、SDPA）。',
                       17: 'WeMM 无法从 PyTorch 取得有效的 MPS 设备名。',
                       18: 'WeMM 的 MPS 设备名与系统识别的 Apple GPU 不匹配。',
                       19: 'WeMM 统一内存或同步复核失败，请释放内存后重试。'})
        low = re.fullmatch(rb'WEMM_LOW ([0-9]{10})\n', result.stdout)
        if low and (1 << 30) <= (limit := int(low[1])) < 7_000_000_000:
            errors[19] = f'WeMM 统一内存预算不足：分配器上限 {limit} 字节，至少需要 7 GB。请释放内存后重试。'
    print('MPS：' + errors.get(result.returncode, '子进程异常或未返回有效的实算与内存数据。'))
    return False


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ['--ai'], ['--wemm']):
        print(_USAGE)
        return 0 if args in (['-h'], ['--help']) else 2
    if sys.platform != 'darwin':
        print('This check requires macOS and native arm64 Python.')
        return 2
    try:
        try:
            version = metadata.version('highlight-agent')
            if not re.fullmatch(r'[0-9]+(?:\.[0-9]+){1,3}(?:(?:a|b|rc)[0-9]+)?', version):
                version = '未知版本'
        except metadata.PackageNotFoundError:
            version = '源码'
        mac = platform.mac_ver()[0]
        if not re.fullmatch(r'[0-9]+(?:\.[0-9]+){1,2}', mac):
            mac = '未知版本'
        elif mac == '10.16' or mac.startswith('10.16.'):
            mac += '（Python 兼容版本）'
        print(f'Highlight Agent {version} · Python {platform.python_version()} · macOS {mac}')
        if platform.machine().lower() != 'arm64':
            print('需要 Apple Silicon 原生 arm64 Python，请勿使用 Rosetta。')
            return 2
        print('原生 arm64：通过。')
        from . import media_tools, paths
        from .native_bundle import _safe
        if media_tools.media_platform() != 'osx-arm64':
            print('无法确认 Apple Silicon 平台。')
            return 2
        root = _safe(paths.data_root())
        media_tools.private_dir(root)
        with tempfile.TemporaryDirectory(prefix='.mac-check-', dir=root) as folder:
            media = _media(root, Path(folder))
            ai = not args or _ai(root, Path(folder), wemm=args == ['--wemm'])
            return 0 if media and ai else 1
    except KeyboardInterrupt:
        print('自检已取消。')
        return 130
    except Exception:
        print('自检准备或清理失败，请检查 macOS 15+、Python 3.12+ 和私有数据目录权限。')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())