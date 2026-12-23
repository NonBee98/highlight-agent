"""本机加速候选、进程偏好和任务快照。只枚举，不在主进程初始化计算或编解码器。

编号供显示和当次绑定；持久化只用 key。UUID 只交给所选子进程，不能写日志。
各后端仍须验证实际能力，成功后才 note；只有自动模式会给出下一候选。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import os
import platform
import re
import subprocess
import sys
import threading
import time


class DeviceError(RuntimeError):
    """设备已失效或与所请求的本地任务不兼容。"""


# 仅允许简短的硬件型号、编解码器名等进入 UI，不转发诊断输出、路径、硬件 ID。
_TEXT = re.compile(r'[\w .()+®™·（）、，-]{1,128}')
_PRIVATE = re.compile(r'GPU-|MIG-|[a-f0-9]{8}-[a-f0-9]{4}-|[a-f0-9]{16}|'
                      r'\b(?:uuid|serial|token|secret|api[-_ ]?key)\b|\bsk-', re.I)


def _text(value: str) -> str:
    if (isinstance(value, str) and _TEXT.fullmatch(value) and not _PRIVATE.search(value)
            and value.isprintable()):
        return ' '.join(value.split())
    return ''


@dataclass(frozen=True, slots=True)
class Device:
    key: str
    name: str
    kind: str
    index: int
    uuid: str = field(default='', repr=False)

    @property
    def label(self) -> str:
        if self.kind == 'cpu':
            return 'CPU'
        suffix = {'qsv': ' · QSV', 'amf': ' · AMF',
                  'mps': ' · MPS',
                  'videotoolbox': ' · VideoToolbox（系统调度）'}.get(self.kind, '')
        return f'GPU {self.index} · {_text(self.name) or "图形处理器"}{suffix}'


_CPU = Device('cpu', 'CPU', 'cpu', 0)
_AUTO = ('自动 · GPU 优先', 'auto')
_TTL = 5.0
_cache_lock = threading.Lock()
_cache = None
_state_lock = threading.Lock()
_default = 'auto'


def _key(kind: str, identity: str) -> str:
    digest = sha256(f'{kind}\0{identity}'.encode('utf-8')).hexdigest()
    return 'gpu_' + digest[:32]


def _query(executable, *args, env=None, timeout=3):
    # 不查 PATH，不在项目目录加载 DLL，不继承应用密钥；枚举失败不是应用启动失败。
    if not os.path.isabs(executable) or not os.path.isfile(executable):
        return ''
    try:
        proc = subprocess.run(
            [executable, *args], cwd=os.path.dirname(executable),
            env=env or {'LC_ALL': 'C', 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin'},
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            close_fds=True, timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        if proc.returncode == 0 and len(proc.stdout) <= 2**20:
            return proc.stdout.decode('utf-8')
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    return ''


def _windows_smi():
    import ctypes as c
    import ntpath
    import winreg

    # 不信任环境中的 SystemRoot、ProgramFiles 或工作目录中的同名程序。
    directory = c.create_unicode_buffer(32768)
    kernel = c.WinDLL('kernel32.dll', winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    if not 0 < kernel.GetSystemDirectoryW(directory, len(directory)) < len(directory):
        return (), {}
    system = directory.value
    root = ntpath.dirname(system)
    paths = [ntpath.join(system, 'nvidia-smi.exe')]
    env = {'SystemRoot': root, 'windir': root, 'PATH': system}
    # 即使 nvidia-smi 在 System32 下，缺少 ProgramFiles 也会使某些 NVML 返回 255。
    # 只读本机 64 位注册表中的系统目录；不展开引用用户环境的字符串。
    base = r'SOFTWARE\Microsoft\Windows\CurrentVersion'
    for key, values in (
        (base, {'ProgramFiles': 'ProgramFilesDir', 'ProgramW6432': 'ProgramW6432Dir',
                'ProgramFiles(x86)': 'ProgramFilesDir (x86)'}),
        (base + r'\Explorer\Shell Folders', {'ProgramData': 'Common AppData'}),
    ):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key, 0,
                                winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as k:
                for variable, value in values.items():
                    try:
                        path, typ = winreg.QueryValueEx(k, value)
                    except OSError:
                        continue
                    if typ == winreg.REG_SZ and re.fullmatch(r'[A-Za-z]:\\[^:;%\x00-\x1f]+', path):
                        env[variable] = path
        except OSError:
            continue
    if 'ProgramFiles' in env:
        paths.append(ntpath.join(env['ProgramFiles'], 'NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe'))
    return paths, env


_GUID = r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}'
_UUID = re.compile('GPU-' + _GUID)
_PCI = re.compile(r'([0-9a-fA-F]{4}(?:[0-9a-fA-F]{4})?):([0-9a-fA-F]{2}):([01][0-9a-fA-F])\.([0-7])')
_INDEX = re.compile(r'0|[1-9][0-9]{0,3}')


def _valid_uuid(value: str) -> bool:
    return (isinstance(value, str) and bool(_UUID.fullmatch(value))
            and value[4:].replace('-', '').lower() not in ('0' * 32, 'f' * 32))


def cuda_mask(device: Device) -> str:
    """用于子进程的 CUDA_VISIBLE_DEVICES；不以可能已重排的编号代替 UUID。"""
    if device.kind == 'cuda' and _valid_uuid(device.uuid):
        return device.uuid
    return ''


def _parse_smi(output):
    # 同一轮中只接受一一对应的物理编号、PCI 地址和完整 UUID。
    rows = []
    seen, conflicts = set(), set()
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(',')]
        if len(parts) != 4:
            continue
        ordinal, name, address, uuid = parts
        pci = _PCI.fullmatch(address)
        name = _text(name)
        if not (_INDEX.fullmatch(ordinal) and name and pci and _valid_uuid(uuid)):
            continue
        bus = tuple(int(n, 16) for n in pci.groups())
        uuid = 'GPU-' + uuid[4:].lower()
        index = int(ordinal)
        identity = (index, bus, uuid)
        conflicts.update(seen.intersection(identity))
        seen.update(identity)
        rows.append((identity, Device(_key('cuda', uuid), name, 'cuda', index, uuid)))
    return [(ids[1], dev) for ids, dev in rows if conflicts.isdisjoint(ids)]


# 只在隔离解释器中枚举；不创建上下文、不加载应用和推理框架。v2 区分 MIG
# 实例与父卡，旧接口可能返回父卡 UUID，不能用于解除数字掩码的歧义。
_CUDA_PROBE = r"""
import ctypes as c
import os
import platform
import sys
from uuid import UUID

mask = os.environ['CUDA_VISIBLE_DEVICES']
if not mask:
    sys.exit(1)
if sys.platform == 'win32':
    driver = c.WinDLL('nvcuda.dll', winmode=0x800)  # System32 only
else:
    paths = ('/usr/lib/wsl/lib/libcuda.so.1', '/usr/lib/x86_64-linux-gnu/libcuda.so.1',
             '/usr/lib/aarch64-linux-gnu/libcuda.so.1', '/usr/lib64/libcuda.so.1')
    driver = c.CDLL(next(p for p in paths if os.path.isfile(p)))
count = c.c_int()
if (driver.cuInit(0) or driver.cuDeviceGetCount(c.byref(count))
        or count.value != len(mask.split(','))):
    sys.exit(1)
ids = []
for ordinal in range(count.value):
    handle = c.c_int()
    raw = (c.c_ubyte * 16)()
    if (driver.cuDeviceGet(c.byref(handle), ordinal)
            or driver.cuDeviceGetUuid_v2(c.byref(raw), handle)):
        sys.exit(1)
    ids.append('GPU-' + str(UUID(bytes=bytes(raw))))
print(*ids, sep='\n')
"""


def _cuda_uuids(mask, order, env):
    # 原样传递本次掩码和顺序；不清空掩码探测全机，也不继承应用环境。
    if (getattr(sys, 'frozen', False) or not sys.executable
            or _signature()[1:] != (mask, order)):
        return ()
    child = dict(env or {'LC_ALL': 'C'}, CUDA_VISIBLE_DEVICES=mask)
    if order is not None:
        child['CUDA_DEVICE_ORDER'] = order
    data = _query(sys.executable, '-I', '-S', '-B', '-c', _CUDA_PROBE, env=child)
    return data.splitlines()


def _visible_cuda(rows, mask, order, *, complete=True, probe=None):
    devices = [dev for _, dev in sorted(rows, key=lambda row: row[1].index)]
    if mask is None:
        return tuple(devices)
    complete = complete and all(d.index == i for i, d in enumerate(devices))
    items = mask.split(',')
    # SMI 编号只供显示。完整单卡和明确的 PCI 顺序可静态确定；多卡默认
    # FASTEST_FIRST 只能按原掩码下驱动实际枚举的逻辑顺序匹配完整 UUID。
    by_ordinal = {}
    if complete and (len(devices) == 1 or order == 'PCI_BUS_ID'):
        by_ordinal = {i: dev for i, (_, dev) in enumerate(sorted(rows, key=lambda row: row[0]))}
    elif (complete and len(devices) > 1 and probe is not None
          and order in (None, 'FASTEST_FIRST') and _INDEX.fullmatch(items[0])):
        if (len(set(items)) != len(items)
                or not all(_INDEX.fullmatch(s) and int(s) < len(devices) for s in items)):
            return ()
        ids = probe()
        by_uuid = {dev.uuid: dev for dev in devices}
        if (len(ids) != len(items) or len(set(ids)) != len(ids)
                or any(uid not in by_uuid for uid in ids)):
            return ()
        return tuple(by_uuid[uid] for uid in ids)
    visible = []
    for item in items:
        if _INDEX.fullmatch(item):
            if not by_ordinal:
                return ()
            dev = by_ordinal.get(int(item))
        elif re.fullmatch(r'GPU-[0-9A-Fa-f-]{1,36}', item):
            # CUDA 允许唯一的 UUID 前缀；MIG、歧义或无效项不能扩展可见范围。
            if not complete and not _valid_uuid(item):
                break  # 有行无法识别时不能证明前缀唯一
            hits = [d for d in devices if d.uuid.startswith('GPU-' + item[4:].lower())]
            dev = hits[0] if len(hits) == 1 else None
        else:
            break
        if dev is None:
            break
        if dev in visible:
            return ()
        visible.append(dev)
    return tuple(visible)


def _nvidia(mask, order):
    if mask is not None and mask.strip() in ('', '-1'):
        return ()
    if sys.platform == 'win32':
        paths, env = _windows_smi()
    elif sys.platform.startswith('linux'):
        paths, env = ('/usr/lib/wsl/lib/nvidia-smi', '/usr/bin/nvidia-smi'), None
    else:
        return ()
    for path in paths:
        data = _query(path, '--query-gpu=index,name,pci.bus_id,uuid',
                      '--format=csv,noheader,nounits', env=env)
        if data:
            rows = _parse_smi(data)
            complete = len(rows) == sum(bool(line.strip()) for line in data.splitlines())
            return _visible_cuda(rows, mask, order, complete=complete,
                                 probe=lambda: _cuda_uuids(mask, order, env))
    return ()


def _dxgi_adapters():
    """按 DXGI 物理序号枚举，不创建设备。LUID 仅用于本轮查询，不跨启动保存。"""
    import ctypes as c
    from uuid import UUID

    UINT, PTR = c.c_uint32, c.c_void_p
    LUID = UINT * 2

    class Desc(c.Structure):  # DXGI_ADAPTER_DESC1
        _fields_ = [('name', c.c_wchar * 128), ('vendor', UINT), ('device', UINT),
                    ('subsystem', UINT), ('revision', UINT), ('video', c.c_size_t),
                    ('system', c.c_size_t), ('shared', c.c_size_t), ('luid', LUID), ('flags', UINT)]

    class AdapterName(c.Structure):  # DISPLAYCONFIG_ADAPTER_NAME (含头部)
        _fields_ = [('type', UINT), ('size', UINT), ('luid', LUID), ('id', UINT),
                    ('path', c.c_wchar * 128)]

    def method(obj, slot, *types):
        table = c.cast(obj, c.POINTER(c.POINTER(PTR))).contents
        return c.WINFUNCTYPE(c.c_long, PTR, *types)(table[slot])

    dxgi = c.WinDLL('dxgi.dll', winmode=0x800)
    user = c.WinDLL('user32.dll', winmode=0x800)
    get_name = user.DisplayConfigGetDeviceInfo
    get_name.argtypes = (c.POINTER(AdapterName),)
    create = dxgi.CreateDXGIFactory1
    create.argtypes = (PTR, c.POINTER(PTR))
    iid = UUID('770aae78-f26f-4dba-a829-253c83d1b387').bytes_le  # IID_IDXGIFactory1
    factory = PTR()
    if create(iid, c.byref(factory)) != 0 or not factory:
        return
    try:
        enum = method(factory, 12, UINT, c.POINTER(PTR))  # EnumAdapters1
        for index in range(256):
            adapter, desc = PTR(), Desc()
            if enum(factory, index, c.byref(adapter)) != 0 or not adapter:
                break
            try:
                get_desc = method(adapter, 10, c.POINTER(Desc))  # GetDesc1
                if get_desc(adapter, c.byref(desc)) != 0:
                    continue
                if desc.vendor not in (0x8086, 0x1002, 0x10de):
                    continue  # 不压缩后续适配器序号
                info = AdapterName(4, c.sizeof(AdapterName), desc.luid, 0)
                if get_name(c.byref(info)) == 0:
                    yield index, desc.vendor, desc.device, desc.flags, desc.name, info.path
            finally:
                method(adapter, 2)(adapter)  # IUnknown::Release
    finally:
        method(factory, 2)(factory)


_PNP = re.compile(r'\\\\\?\\PCI#VEN_([A-F0-9]{4})&DEV_([A-F0-9]{4})(?:&[A-Z0-9_]+)*#'
                  r'([A-Z0-9&_.-]+)#\{' + _GUID + r'\}')


def _windows_media():
    devices = []
    for index, vendor, device, flags, name, path in _dxgi_adapters():
        if flags & 3:  # DXGI_ADAPTER_FLAG_REMOTE / SOFTWARE
            continue
        # DXGI 不能证明 CUDA 可用，更不能提供 CUDA UUID；NVIDIA 只接受 NVML 结果。
        kind = {0x8086: 'qsv', 0x1002: 'amf'}.get(vendor)
        pnp = _PNP.fullmatch(path.upper())
        name = _text(name)
        if (kind and name and pnp and int(pnp[1], 16) == vendor and int(pnp[2], 16) == device
                and not re.search(r'microsoft|software|virtual|basic (render|display)|standard vga|\bwarp\b', name, re.I)):
            # PCI 实例路径区分同型号卡；无可信身份不回退到名称、序号或易变的 LUID。
            devices.append(Device(_key(kind, path.upper()), name, kind, index))
    keys = [d.key for d in devices]
    return tuple(d for d in devices if keys.count(d.key) == 1)


def apple_silicon():
    return sys.platform == 'darwin' and platform.machine().lower() == 'arm64'


def _mac_media():
    import json

    data = _query('/usr/sbin/system_profiler', 'SPDisplaysDataType', '-json', timeout=5)
    if not data:
        return ()
    info = json.loads(data)
    cards = info.get('SPDisplaysDataType') if isinstance(info, dict) else None
    names = []
    for card in cards if isinstance(cards, list) else ():
        if not isinstance(card, dict) or card.get('sppci_device_type', 'spdisplays_gpu') != 'spdisplays_gpu':
            continue
        name = _text(card.get('sppci_model') or card.get('_name'))
        if (re.match(r'(Apple M\d|AMD |ATI |Intel|NVIDIA |Radeon |GeForce )', name, re.I)
                and not re.search(r'software|virtual|simulator', name, re.I)):
            names.append(name)
    if not names:
        return ()
    # FFmpeg 的 VideoToolbox 接口由系统调度，只展示一个真实设备池，不假装可逐卡绑定。
    names.sort()
    title = ' + '.join(names)
    if len(title) > 128:
        title = f'{names[0][:96]} 等 {len(names)} 张显卡'
    return (Device(_key('videotoolbox', '\0'.join(names)), title, 'videotoolbox', 0),)


def _detect(mask, order):
    devices = ()
    if sys.platform == 'darwin':
        try:
            return _mac_media()
        except (OSError, ValueError, RecursionError):
            return ()
    try:
        devices = _nvidia(mask, order)
    except (ImportError, OSError, AttributeError, ValueError):
        pass
    if sys.platform == 'win32':
        try:
            devices += _windows_media()
        except (ImportError, OSError, AttributeError, ValueError):
            pass  # DXGI 不可用不应屏蔽已验证的 CUDA，反之亦然
    return devices


def _signature():
    return sys.platform, os.environ.get('CUDA_VISIBLE_DEVICES'), os.environ.get('CUDA_DEVICE_ORDER')


def _cached(signature):
    snapshot = _cache
    if snapshot and snapshot[0] == signature and time.monotonic() < snapshot[1]:
        return snapshot[2]
    return None


def inventory(refresh=False) -> tuple[Device, ...]:
    global _cache
    signature = _signature()
    with _cache_lock:
        devices = None if refresh else _cached(signature)
        if devices is None:
            devices = _detect(*signature[1:])
            _cache = (signature, time.monotonic() + _TTL, devices)
        return devices


def choices(refresh=False) -> list[tuple[str, str]]:
    return [_AUTO, *((d.label, d.key) for d in inventory(refresh)), ('CPU', 'cpu')]


def _validated(value):
    if type(value) is str:
        if value in ('auto', 'cpu'):
            return value
        if re.fullmatch(r'gpu_[0-9a-f]{32}', value):
            if any(d.key == value for d in inventory(refresh=True)):
                return value
            raise DeviceError('所选 GPU 已不可用，请刷新设备列表，重新选择 GPU 或 CPU。')
    raise DeviceError('无效的加速设备，请从设备列表中选择。')


def select(value: str) -> str:
    global _default
    key = _validated(value)
    with _state_lock:
        _default = key
    return key


def preference() -> str:
    with _state_lock:
        return _default


def summary() -> str:
    key = preference()
    # 强制 CPU 时最多复用设置页刚刚枚举的结果，不为状态文案启动探测。
    devices = (_cached(_signature()) or ()) if key == 'cpu' else inventory()
    detected = '检测到：' + '；'.join(d.label for d in devices) + '。' if devices else ''
    if key == 'cpu':
        return '当前选择：CPU。已关闭 GPU 加速。' + detected
    gpu = next((d for d in devices if d.key == key), None)
    if key != 'auto' and gpu is None:
        return '所选 GPU 不可用，不会自动换卡。请刷新后重新选择 GPU 或 CPU。' + detected
    if not devices:
        return '当前选择：自动。未检测到可用 GPU，使用 CPU。'
    current = gpu.label if gpu else '自动，GPU 优先，不可用时使用 CPU'
    result = f'当前选择：{current}。' + detected
    kinds = {d.kind for d in devices}
    if 'videotoolbox' in kinds:
        if apple_silicon():
            return result + '视频使用 VideoToolbox，本地模型运行时验证 MPS。'
        return result + 'VideoToolbox 仅加速导出编码，由系统调度；WeMM 和 ViCLIP 使用 CPU。'
    if sys.platform == 'win32':
        result += 'WeMM 和 ViCLIP 支持 NVIDIA CUDA 或 CPU；智能镜头切和解码使用 CPU。'
    if kinds & {'qsv', 'amf'}:
        result += '、'.join(k.upper() for k in ('qsv', 'amf') if k in kinds) + ' 仅用于视频。'
    if gpu and gpu.kind != 'cuda':
        result += '本地模型请选择 CUDA 或 CPU。'
    elif not gpu and 'cuda' not in kinds:
        result += '本地模型使用 CPU。'
    return result


def bind(cancel, value=None) -> str:
    """任务登记时冻结偏好。重复登记不覆盖已有选择；命令行指定值不改变全局。"""
    with _state_lock:
        existing = getattr(cancel, '_highlight_device_key', None)
        if existing is not None:
            return existing
        key = _default
    if value is not None:
        key = _validated(value)
    if cancel is None:
        return key
    with _state_lock:
        if not hasattr(cancel, '_highlight_device_key'):
            cancel._highlight_device_key = key
        return cancel._highlight_device_key


def selected(cancel=None) -> str:
    with _state_lock:
        return getattr(cancel, '_highlight_device_key', _default)


def candidates(cancel=None, *, model=False) -> tuple[Device, ...]:
    key = selected(cancel)
    if key == 'cpu':
        return (_CPU,)
    if model and sys.platform == 'darwin' and not apple_silicon():
        if key == 'auto':
            return (_CPU,)
        raise DeviceError('VideoToolbox 只支持视频编码，本地推理请选择自动或 CPU。')
    # 指定卡和 Windows DXGI 序号在使用前重新解析，绝不沿用上次的 GPU 0。
    devices = inventory(refresh=key != 'auto' or sys.platform == 'win32')
    if model and apple_silicon():
        # 同一系统设备池、同一持久化 key；这里只是候选，worker 持锁后实测。
        devices = tuple(Device(d.key, d.name, 'mps', d.index) for d in devices
                        if d.kind == 'videotoolbox' and d.name.lower().startswith('apple'))
    if key == 'auto':
        return tuple(d for d in devices if not model or d.kind in ('cuda', 'mps')) + (_CPU,)
    for dev in devices:
        if dev.key == key:
            if model and dev.kind not in ('cuda', 'mps'):
                raise DeviceError('所选 GPU 仅支持视频加速。运行本地模型请选择 CUDA 显卡或 CPU。')
            return (dev,)
    raise DeviceError('所选 GPU 已不可用，任务不会自动换卡。请重新选择 GPU 或 CPU。')


def note(cancel, stage: str, device: Device, detail: str = '') -> None:
    if cancel is None or stage not in ('encode', 'decode', 'wemm', 'viclip', 'transnet', 'mobile'):
        return
    detail = _text(detail)
    text = device.label + (f' · {detail}' if detail else '')
    _record_usage(cancel, stage, text)


def _record_usage(cancel, stage, text):
    with _state_lock:
        if not hasattr(cancel, '_highlight_device_report'):
            cancel._highlight_device_report = {}
        cancel._highlight_device_report[stage] = text


def report(cancel) -> dict[str, str]:
    with _state_lock:
        return dict(getattr(cancel, '_highlight_device_report', {}))
