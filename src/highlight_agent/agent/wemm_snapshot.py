"""WeMM 可信文件快照与 Linux 预读进程保护。禁止在此引入推理依赖。"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import signal
import sys
import time


def _copy_shard(source, shard):
    """单次顺序读；读下一块时校验并暂存上一块。最多两块在途，按原顺序写入。"""
    sha = hashlib.sha256()

    def store(block):
        sha.update(block)
        if shard.write(block) != len(block):
            raise OSError('本地 WeMM 权重快照写入不完整')

    with ThreadPoolExecutor(max_workers=1) as writer:
        pending = None
        while block := source.read(4 << 20):
            if pending is not None:
                pending.result()
            pending = writer.submit(store, block)
        if pending is not None:
            pending.result()
    shard.flush()
    return sha.hexdigest()


def linux_snapshot(model, manifest_hash, destination, stack, *, image, stamps, stamp, copy_shard):
    import fcntl
    started = time.monotonic()
    manifest_path = model / 'SHA256SUMS'
    if stamps is not None:
        stamps[manifest_path] = stamp(manifest_path.lstat())
    manifest = manifest_path.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != manifest_hash:
        raise RuntimeError('本地 WeMM 模型清单校验失败，拒绝加载')
    destination.mkdir()
    for line in manifest.decode('ascii').splitlines():
        digest, name = line.split()
        if not name.endswith(('.py', '.json', '.jinja', '.safetensors')):
            continue
        source, target = model / name, destination / name
        if stamps is not None:
            stamps[source] = stamp(source.lstat())
        if source.is_symlink() or not source.is_file():
            raise RuntimeError(f'本地 WeMM 缺少受信模型文件：{name}')
        if name.endswith('.safetensors'):
            # 在校验的同一次顺序读取中暂存到匿名 RAM，避免 WSL 对挂载盘逐页 mmap，
            # 同时封住校验后源文件被替换的窗口。冷启动加载后关闭，预读时仅快照进程保留。
            fd = os.memfd_create(name, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
            shard = stack.enter_context(os.fdopen(fd, 'wb'))
            with source.open('rb') as fp:
                actual = copy_shard(fp, shard)
            if actual == digest:
                fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK)
                target.symlink_to(f'/proc/self/fd/{fd}')
                if image is not None:
                    image[name] = fd
        else:
            data = source.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
            if actual == digest:
                target.write_bytes(data)
                if image is not None:
                    image[name] = data
        if actual != digest:
            raise RuntimeError(f'本地 WeMM 文件校验失败，拒绝加载：{name}')
    return time.monotonic() - started


def _check_template():
    # CUDA 版 torch 即使不枚举设备，也可能在加载 cuBLASLt 等依赖时映射驱动。
    # 模板只用标准库；既不依赖空掩码来隔离驱动，也不改写任何 CUDA 探测函数。
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or 'torch' in sys.modules or 'transformers' in sys.modules
            or re.search(rb'/(?:libcuda|libnvidia-ml|libdxcore|libtorch_cuda|libcudart)\.so\b',
                         Path('/proc/self/maps').read_bytes())):
        raise RuntimeError('本地 WeMM 预读进程检测到显卡状态或推理依赖')
    if os.listdir('/proc/self/task') != [str(os.getpid())]:
        raise RuntimeError('本地 WeMM 预读线程未退出')


def restore_snapshot(image):
    snapshot = Path.cwd() / 'wemm_verified'
    snapshot.mkdir()
    for name, item in image.items():
        if type(item) is int:
            (snapshot / name).symlink_to(f'/proc/self/fd/{item}')
        else:
            (snapshot / name).write_bytes(item)
    return snapshot


def reap(child):
    # 不让 SIGTERM 留下推理孙进程。先 WNOWAIT 防止信号窗口内 PID 被复用。
    def stop(*_):
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, stop)
    try:
        os.waitid(os.P_PID, child, os.WEXITED | os.WNOWAIT)
    except BaseException:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)
        raise
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _, status = os.waitpid(child, 0)
    return status
