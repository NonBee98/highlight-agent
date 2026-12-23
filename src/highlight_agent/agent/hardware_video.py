"""轨道硬编与 Apple Silicon 的 H.264 硬解；剪点、滤镜和音频仍用原时间轴。"""
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import acceleration as accel


class _Unavailable(Exception):
    """仅在确定硬件不能完成这次编码时，允许自动模式换后端。"""


@dataclass(frozen=True)
class Encoder:
    codec: str
    options: tuple
    setup: tuple = ()
    upload: str = ''
    cuda: str = ''
    dxgi: accel.Device | None = field(default=None, repr=False)
    decode: bool = False


_CPU = Encoder('libx264', ('-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p'))
_UUID = re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')
# 含对齐的 UHD/DCI 4K；限制输入面积、上传队列、参考帧和预读。
_MAX_PIXELS = 4096 * 2160
_UPLOAD = ',format=nv12,hwupload=extra_hw_frames=16,format=d3d11'

# 不能以 -hwaccel 或退出码证明硬解。强制 H.264 解码器输出 VT 帧并显式下载；
# 软件帧无法通过 hwdownload。FFmpeg libavcodec/videotoolbox.c 对 H.264 要求
# RequireHardwareAcceleratedVideoDecoder，HEVC 只要求 Enable，故不冒充硬解。
_VT_INPUT = ('-hwaccel', 'videotoolbox', '-hwaccel_output_format', 'videotoolbox_vld',
             '-codec:v', 'h264')
_DOWNLOAD = 'hwdownload,format=nv12,format=yuv420p,'


def can_decode(media):
    if not media or not accel.apple_silicon():
        return False
    videos = [s for s in media['streams'] if s.get('codec_type') == 'video']
    if len(videos) != 1:
        return False  # 自动选流与 v:0 不一定相同，不能强制所有视频流使用同一解码器。
    stream, = videos
    w, h = stream.get('width'), stream.get('height')
    return (stream.get('codec_name') == 'h264' and stream.get('pix_fmt') == 'yuv420p'
            and stream.get('field_order') == 'progressive'
            and stream.get('color_range') in (None, 'tv', 'unknown')
            and stream.get('color_transfer') not in ('smpte2084', 'arib-std-b67')
            and not stream.get('side_data_list')  # 自动旋转等须在原软件帧上处理。
            and all(type(n) is int and 0 < n <= 4096 and not n % 2 for n in (w, h))
            and w * h <= _MAX_PIXELS)


def _dxgi_index(device):
    n = device.index
    if (type(n) is not int or n < 0 or not any(
            d.kind == device.kind and d.key == device.key and d.index == n
            for d in accel.inventory(refresh=True))):
        raise _Unavailable('显卡编号已变化，请刷新设备列表')
    return n


def _encoder(device, size):
    kind = device.kind
    if kind == 'cpu':
        return _CPU
    width, height = size
    if (min(width, height) < 1 or max(width, height) > 4096
            or ((width + 1) & ~1) * ((height + 1) & ~1) > _MAX_PIXELS):
        raise _Unavailable('分辨率超出硬件编码预算')
    if kind == 'cuda':
        # 物理序号不是 CUDA 进程内序号。只接受完整的已核实 UUID，不猜第 0 张卡。
        mask = accel.cuda_mask(device)
        if not isinstance(mask, str) or mask != device.uuid or not _UUID.fullmatch(mask):
            raise _Unavailable('无法核实所选 NVIDIA 显卡的硬件身份')
        return Encoder('h264_nvenc', (
            '-gpu', '0', '-preset', 'p5', '-rc', 'vbr', '-cq', '18', '-b:v', '0',
            '-rc-lookahead', '0', '-surfaces', '8', '-refs:v', '3', '-pix_fmt', 'yuv420p'),
            cuda=mask)
    if sys.platform == 'win32' and kind in ('qsv', 'amf'):
        n = _dxgi_index(device)
        if kind == 'qsv':
            # 唯一的 QSV 上下文供编码器接收 NV12；hw 而非 auto/sw，禁止软件会话。
            init = f'qsv=hw:hw,child_device={n},child_device_type=d3d11va'
            return Encoder('h264_qsv', ('-global_quality', '18', '-pix_fmt', 'nv12',
                                       '-async_depth', '2'),
                           ('-init_hw_device', init, '-filter_hw_device', 'hw'), dxgi=device)
        # AMF 必须交给编码器所选设备的 D3D11 硬件帧，不能让它从 CPU 帧另选卡。
        return Encoder('h264_amf', ('-quality', 'quality', '-rc', 'cqp', '-qp_i', '18',
                                    '-qp_p', '18', '-pix_fmt', 'd3d11'),
                       ('-init_hw_device', f'd3d11va=enc:{n}', '-filter_hw_device', 'enc'), _UPLOAD, dxgi=device)
    if sys.platform == 'darwin' and kind == 'videotoolbox' and device.index == 0:
        # Intel Mac 不一定支持 qscale；按画幅给高质量目标码率，禁止软件编码。
        return Encoder('h264_videotoolbox', (
            '-allow_sw', '0', '-require_sw', '0', '-b:v', str(max(4_000_000, width * height * 10)),
            '-pix_fmt', 'nv12'))
    raise _Unavailable('当前平台不能绑定所选硬件编码器')


def check(cancel):
    if cancel.is_set():
        raise InterruptedError('视频导出已取消') from None


def render(cancel, size, attempt, *, decode=False):
    """每次尝试独立建临时目录、校验、发布；成功才登记实际编码器。"""
    check(cancel)
    selection = accel.selected(cancel)
    for device in accel.candidates(cancel):
        check(cancel)
        if selection != 'auto' and device.key != selection:
            raise accel.DeviceError('所选设备已变化，请重新选择加速设备。')
        try:
            encoder = _encoder(device, size)
            if decode and device.kind == 'videotoolbox' and accel.apple_silicon():
                encoder = replace(encoder, decode=True)
            check(cancel)
            attempt(encoder)
        except _Unavailable as error:
            check(cancel)
            if selection != 'auto' or device.kind == 'cpu':
                raise accel.DeviceError(f'{error}，请检查驱动或手动选择 CPU。') from None
            continue
        accel.note(cancel, 'encode', device, encoder.codec)
        if accel.apple_silicon():
            accel.note(cancel, 'decode', device if encoder.decode else accel._CPU)
        return
    raise accel.DeviceError('没有可用的编码设备，请重新选择加速设备。')


@contextmanager
def _lease(cancel, *, videotoolbox=False):
    # 硬件编解码与 MPS 共用统一内存。编辑器代取锁，子进程也持有同一描述符，
    # 只在 FFmpeg 已退出后关闭；路径或身份异常不能按设备忙处理。
    if videotoolbox and accel.apple_silicon():
        from ..paths import data_root
        from .native_runtime import acquire_mps

        root = Path(os.environ.get('HIGHLIGHT_RUNTIME_ROOT', data_root()))
        parent = os.getppid()
        deadline = time.monotonic() + 600
        while True:
            check(cancel)
            try:
                fd = acquire_mps(root, parent, timeout=.1)
                break
            except TimeoutError:
                check(cancel)
                if accel.selected(cancel) == 'auto' or time.monotonic() >= deadline:
                    raise _Unavailable('Apple GPU 正忙') from None
        try:
            yield fd
        finally:
            os.close(fd)
        return
    if sys.platform == 'win32' and (before_encode := getattr(cancel, 'before_encode', None)):
        with before_encode(cancel):
            yield None
        return
    # 与模型共用同一把锁。由子进程也持有描述符，父进程意外退出不会提前放行。
    if sys.platform != 'linux':
        yield None
        return
    import fcntl
    from ..preprocessing.preprocess import _GPU_LOCK, _ROOT

    # Old native Linux installs have no shared WSL mount. A configured root
    # explicitly opts in to the same lock as the local inference workers.
    if _ROOT is None and not re.search('microsoft|wsl', os.uname().release, re.I):
        yield None
        return
    if _GPU_LOCK.resolve() != _GPU_LOCK:
        raise accel.DeviceError('显卡锁路径异常，无法安全编码。')
    _GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(_GPU_LOCK, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise accel.DeviceError('显卡锁文件异常，无法安全编码。')
        deadline = time.monotonic() + 600
        while True:
            check(cancel)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise accel.DeviceError('等待显卡超时，请稍后重试。') from None
                time.sleep(.1)
        if not os.path.samestat(info, _GPU_LOCK.lstat()):
            raise accel.DeviceError('显卡锁文件已变化，无法安全编码。')
        yield fd
    finally:
        os.close(fd)


# 便携 GUI 的 Popen 会再次执行 media_process 并替换 env。只在同步创建这一个
# 已核对参数的进程期间提供掩码，不改变调用者、其他任务或 ffprobe 的环境。
_CHILD = ContextVar('track_video_child', default=None)
_MASK = 'CUDA_VISIBLE_DEVICES'


def _bind_cuda(env, mask, *, inherited=False):
    # 仅 media_process 重建白名单时可把继承的可见集收窄到任务卡。
    # prepare 返回的最终环境若另有限制，不能忽略，也不能因冲突自动换卡。
    for key in env:
        if not isinstance(key, str) or (key.upper() == _MASK and key != _MASK):
            raise accel.DeviceError('无法核实硬件编码环境中的显卡掩码。')
    if _MASK in env and env[_MASK] != mask:
        if not (inherited and _MASK in os.environ and env[_MASK] == os.environ[_MASK]):
            raise accel.DeviceError('硬件编码环境与所选显卡不一致。')
    env[_MASK] = mask


def child_environment(cmd, env):
    active = _CHILD.get()
    if active is None or cmd[0] != 'ffmpeg' or active[0] != tuple(cmd[1:]):
        return
    if active[1]:
        _bind_cuda(env, active[1], inherited=True)
    if sys.platform == 'win32':
        for key in ('PROGRAMFILES', 'PROGRAMW6432', 'PROGRAMFILES(X86)', 'PROGRAMDATA'):
            if key in os.environ:
                env[key] = os.environ[key]


def _start(cmd, stdout, stderr, prepare, encoder, lease):
    active = (tuple(cmd[1:]), encoder.cuda) if encoder else None
    nvenc = encoder and encoder.codec == 'h264_nvenc'
    if nvenc and (cmd[0] != 'ffmpeg' or not isinstance(encoder.cuda, str)
                  or not _UUID.fullmatch(encoder.cuda)):
        raise accel.DeviceError('无法核实硬件编码所选的 NVIDIA 显卡。')
    token = _CHILD.set(active)
    try:
        args, options = prepare(cmd) if prepare else (cmd, {})
        options = dict(options)
        if (encoder or accel.apple_silicon()) and 'env' not in options:
            keys = ('PATH', 'SystemRoot', 'WINDIR', 'SystemDrive', 'TEMP', 'TMP', 'TMPDIR',
                    'LANG', 'LC_ALL', 'LC_CTYPE', 'OMP_NUM_THREADS', 'LD_LIBRARY_PATH')
            options['env'] = {k: os.environ[k] for k in keys if k in os.environ}
            child_environment(cmd, options['env'])
        if nvenc:
            # 允许可信工具路径替换，不允许重写参数或退回继承整个父进程环境。
            if tuple(args[1:]) != active[0] or not isinstance(options['env'], Mapping):
                raise accel.DeviceError('无法核实硬件编码的启动参数或环境。')
            options['env'] = dict(options['env'])
            _bind_cuda(options['env'], encoder.cuda)
        if lease is not None:
            options['pass_fds'] = (*options.get('pass_fds', ()), lease)
        return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, **options)
    finally:
        _CHILD.reset(token)


# 不用泛化的“编码失败/无输出/Invalid argument”作回退依据。只认实际编码器或
# 设备初始化发出的能力错误；混入输入、解码、音频、存储等错误时优先终止。
_OTHER_ERROR = re.compile(
    r'\[(?:in#|[av]ist#|[av]ist:|dec:|aac |h264 |hevc |mov,|matroska|mpegts |mp4 )|'
    r'corrupt|invalid data found|decod(?:ing|er) error|error (?:while )?decoding|'
    r'error (?:opening|reading) input|error writing output|moov atom not found|'
    r'no space left|permission denied|read-only file|i/o error|disk quota|file exists|'
    r'error writing (?:header|trailer|packet)|broken pipe|received signal', re.I)
_DEVICE_ERROR = re.compile(
    r'cannot load|cannot init|(?:failed to|could not) (?:load|init|create|open|query|set up)|'
    r'no (?:capable|available|encode|cuda|supported|compatible)|nvenc api|driver does not support|'
    r'openencodesessionex failed|initializeencoder failed|unsupported|not supported|'
    r"does(?: not|n't) support|createcomponent\(.*\) failed|"
    r'out of memory|cuda_error_|error (?:initializing|creating|querying)|'
    r'(?:init|create|open)\w* (?:failed|returned)|cannot create|cannot open|'
    r'failed to configure encoder|hardware accelerator failed|invalid device', re.I)


_VT_ERROR = re.compile(
    r'^(?:\[h264 @ [^\]\n]+\] Failed setup for format videotoolbox_vld: hwaccel initiali[sz]ation returned error\.|'
    r'(?:\[(?:vist#|in#)[^\]\n]+\] )?(?:Unrecognized hwaccel: videotoolbox\.|'
    r'Unrecognised hwaccel output format: videotoolbox_vld|'
    r'No device available for decoder: device type videotoolbox needed for codec h264\.)|'
    r'\[Parsed_hwdownload_\d+ @ [^\]\n]+\] (?:The input must have a hardware frame reference\.|'
    r'Invalid output format nv12 for hwframe download\.|Input frames must have hardware context\.))$', re.M)

# 若解码器直接返回软件帧，FFmpeg 会尝试在 hwdownload 前插入 auto_scale。
# 必须同时匹配该转换失败及同一编号连向硬件下载的链路，不能泛化到其他滤镜。
_SOFTWARE_FRAME = re.compile(
    r"^Impossible to convert between the formats supported by the filter '[^'\n]+' and the filter '(auto_scale_\d+)'\r?$"
    r"(?:\n[^\n]*){0,5}\nLink '\1\.default' -> 'Parsed_hwdownload_\d+\.default':", re.M)


def _vt_unavailable(text):
    # 只豁免确切的硬解诊断行，其他 h264、输入、磁盘等错误仍优先终止。
    rest, count = _VT_ERROR.subn('', text)
    return (bool(count or _SOFTWARE_FRAME.search(text)) and not _OTHER_ERROR.search(rest)
            and 'Error opening output file' not in rest)


def _capability_error(encoder, errors):
    errors.seek(0)
    data = errors.read(65537)
    if not data or len(data) > 65536:
        return False
    text = data.decode('utf-8', 'replace')
    if encoder.decode and _vt_unavailable(text):
        return True
    if _OTHER_ERROR.search(text):
        return False
    # 缺编码器时 FFmpeg 同样会打印 Error opening output file。
    if f"Unknown encoder '{encoder.codec}'" in text:
        return 'Error opening output file ' not in text or 'Encoder not found' in text
    if 'Error opening output file ' in text:
        return False
    for line in text.splitlines():
        if any(line == f"Unrecognized option '{flag[1:]}'." for flag in encoder.options[::2]):
            return True
        if (f'[{encoder.codec} @ ' in line or '[AVHWDeviceContext @ ' in line) and _DEVICE_ERROR.search(line):
            return True
        if encoder.setup and line.startswith('Device creation failed:'):
            return True
    return False


def _communicate(proc, cancel):
    try:
        while True:
            check(cancel)
            try:
                result = proc.communicate(timeout=0.1)
                check(cancel)
                return result
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def run(cmd, cancel, stdout, prepare=None, encoder=None):
    """所有 ffmpeg / ffprobe 走原来的工具校验；异常先杀掉并回收子进程再释放锁。"""
    check(cancel)
    with (_lease(cancel, videotoolbox=encoder.codec == 'h264_videotoolbox') if encoder else nullcontext()) as lease, \
            (tempfile.TemporaryFile(dir=Path(cmd[-1]).parent) if encoder
             else nullcontext(subprocess.DEVNULL)) as errors:
        check(cancel)
        # 等待预读退让和编码锁期间 DXGI 可能重排。只核对本次候选，不按新序号换卡。
        if encoder and encoder.dxgi is not None and getattr(cancel, 'before_encode', None):
            _dxgi_index(encoder.dxgi)
            check(cancel)
        with _start(cmd, stdout, errors, prepare, encoder, lease) as proc:
            data, _ = _communicate(proc, cancel)
            if proc.returncode:
                if encoder and proc.returncode > 0 and _capability_error(encoder, errors):
                    stage = '编解码' if encoder.decode else '编码'
                    raise _Unavailable(f'{encoder.codec} 无法在所选显卡上完成硬件{stage}')
                raise RuntimeError
            return data


_CLEAN_TRIM = re.compile(r'(\[0:v\]trim=start=[0-9.eE+-]+:end=[0-9.eE+-]+,)(?=setpts=PTS-STARTPTS\[(?:sample)?v\d+\])')


def _clean_outputs(cmd):
    # 只接管 _render_cleaned 的两种输出布局。关键帧切片依赖净片的 GOP，
    # 因此这里保留 x264；不改 skip_frame、抽图、纯音频或未知命令。
    if (cmd[:5] != ['ffmpeg', '-y', '-hwaccel', 'none', '-i'] or len(cmd) < 20
            or cmd[6] != '-filter_complex' or not cmd[7].startswith('[0:v]trim=')
            or cmd[-9:-1] != ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p']):
        return ()
    if (cmd[7].count('[0:v]') != len(_CLEAN_TRIM.findall(cmd[7]))
            or not str(cmd[-1]).endswith('.mp4')):
        return ()
    maps = cmd[8:-9]
    outputs = ()
    if (maps[:1] == ['-frames:v'] and maps[2:10] == [
            '-map', '[small]', '-c:v', 'rawvideo', '-threads:v', '1', '-f', 'rawvideo']):
        outputs = (18,)
        maps = maps[11:]
    if maps not in (['-map', '[v]', '-an'], ['-map', '[v]', '-map', '[a]', '-c:a', 'aac']):
        return ()
    return (*outputs, -1)


def _clean_attempt(cmd, outputs, cancel, hardware):
    # 两次尝试均用独立目录；不能让失败的 RGB 或半个 MP4 混入重试。
    with tempfile.TemporaryDirectory(dir=Path(cmd[-1]).parent) as tmp:
        args = list(cmd)
        args[1] = '-n'
        staged = {index: Path(tmp) / ('cleaned.mp4' if index == -1 else 'samples.rgb') for index in outputs}
        for index, path in staged.items():
            args[index] = str(path)
        if hardware:
            # 每段先按原时间戳 trim，再下载该段，避免每个 trim 都复制一遍整片。
            args[7] = _CLEAN_TRIM.sub(r'\1' + _DOWNLOAD, args[7])
            args[2:4] = ['-v', 'error', '-xerror', '-abort_on', 'empty_output_stream',
                         '-max_pixels:v', str(4096 * 2304), *_VT_INPUT]
        with (_lease(cancel, videotoolbox=True) if hardware else nullcontext()) as lease:
            check(cancel)
            with _start(args, subprocess.PIPE, subprocess.PIPE, None, None, lease) as proc:
                out, err = _communicate(proc, cancel)
        result = subprocess.CompletedProcess(cmd, proc.returncode, out.decode('utf-8', 'replace'),
                                             err.decode('utf-8', 'replace'))
        if proc.returncode:
            if hardware and proc.returncode > 0 and len(err) <= 65536 and _vt_unavailable(result.stderr):
                raise _Unavailable('VideoToolbox 硬件解码不可用')
            return result
        check(cancel)
        if not staged[-1].stat().st_size:
            raise RuntimeError('净片转码未生成视频')
        for index, path in staged.items():
            os.link(path, cmd[index])
        return result


def preprocess(cmd, cancel):
    outputs = _clean_outputs(cmd)
    if not outputs:
        return None
    from .track_video import probe_streams

    selection = accel.bind(cancel)
    device = next((d for d in accel.candidates(cancel) if d.kind == 'videotoolbox' and d.index == 0), None)
    if not device:
        if selection not in ('auto', 'cpu'):
            raise accel.DeviceError('无法绑定所选解码设备。')
        return None
    if selection not in ('auto', device.key):
        raise accel.DeviceError('所选设备已变化，请重新选择加速设备。')
    if not can_decode(probe_streams(cmd[5], cancel)):
        return None
    if any(os.path.lexists(cmd[index]) for index in outputs):
        raise FileExistsError('净片转码目标已存在')
    try:
        result = _clean_attempt(cmd, outputs, cancel, True)
    except _Unavailable as error:
        check(cancel)
        if selection != 'auto':
            raise accel.DeviceError(f'{error}，请手动选择 CPU。') from None
        device = accel._CPU
        result = _clean_attempt(cmd, outputs, cancel, False)
    if result.returncode == 0:
        accel.note(cancel, 'decode', device)
    return result


def encode(runner, encoder, cancel, folder, inputs, graph, audio, timing):
    """CPU 保持原命令；硬件路径额外记录编码器入口逐帧 PTS，用于拒绝 VFR 量化。"""
    script = folder / 'cuts.ffscript'
    result = folder / 'track.mp4'
    trace = None
    stats = []
    decoder = ('-hwaccel', 'none')
    if encoder.decode:
        decoder = _VT_INPUT
        if not graph.startswith('[0:v:0]settb=AVTB,'):
            raise ValueError('不支持的硬解滤镜图')
        graph = graph.replace('[0:v:0]', '[0:v:0]' + _DOWNLOAD, 1)
    if encoder is not _CPU:
        # 首帧之外也限制分辨率突变；给解码器保留少量块对齐空间。
        inputs = ['-max_pixels:v', str(4096 * 2304), *inputs]
        trace = folder / 'input.pts'
        stats = ['-stats_enc_pre:v', str(trace), '-stats_enc_pre_fmt:v', '{pts} {tb}']
        if encoder.upload:
            graph = graph.replace('[v]', encoder.upload + '[v]', 1)
    with script.open('x', encoding='ascii') as f:
        f.write(graph)
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-n', '-xerror',
           '-abort_on', 'empty_output_stream', '-copyts', '-filter_threads', '1',
           '-filter_complex_threads', '1', *encoder.setup, *decoder, *inputs,
           '-/filter_complex', str(script), '-map', '[v]', *audio,
           '-map_metadata', '-1', '-map_chapters', '-1', '-c:v', encoder.codec,
           '-threads:v', '2', *encoder.options, '-bf', '0', '-fps_mode:v', 'passthrough',
           '-enc_time_base:v', '1:1000000', '-bsf:v', timing, '-video_track_timescale', '1000000',
           *stats, '-movflags', '+faststart', str(result)]
    if encoder is _CPU:
        runner(cmd, cancel)
    else:
        runner(cmd, cancel, encoder=encoder)
    return result, trace


def verify_packets(packets, anchors, length, cancel, min_last_pts, trace):
    """验证 DTS=PTS、逐包时长、接缝、尾片和微秒时基；硬件还须逐帧对上输入。"""
    position = 0
    previous = -1
    stream = drift = False
    with (trace.open('rb') if trace else nullcontext()) as source:
        for line in packets:
            check(cancel)
            fields = line.rstrip().split(b',')
            if fields[0] == b'stream':
                # 有附加元数据时，ffprobe 的 CSV 可能给未请求的 side data 留一个空列。
                if len(fields) == 5 and fields[-1] == b'':
                    fields.pop()
                if stream or fields[1:] != [b'h264', b'0', b'1/1000000']:
                    raise ValueError
                stream = True
                continue
            if fields[0] != b'packet':
                raise ValueError
            pts, dts, duration = map(int, fields[1:])
            if pts != position or dts != pts or duration <= 0:
                raise ValueError
            expected = pts
            if source:
                raw, base = source.readline().split()
                expected = int(raw)
                if base != b'1/1000000' or not 0 <= expected < length or expected <= previous:
                    raise ValueError
                if expected != pts:
                    # 一些驱动把 PTS 往返量化至 90 kHz；只有可证实的量化才允许自动重试。
                    ticks = (expected * 9 + 50) // 100
                    if (ticks * 100 + 4) // 9 != pts:
                        raise ValueError
                    drift = True
            anchors.discard(expected)
            previous = expected
            position += duration
        if (not stream or anchors or position != length or previous < min_last_pts
                or (source and source.readline())):
            raise ValueError
        if drift:
            raise _Unavailable('当前硬件编码器无法保留微秒时间轴')
