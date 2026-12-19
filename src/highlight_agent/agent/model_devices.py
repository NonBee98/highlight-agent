"""模型进程的单卡边界。-IB 子进程按同目录绝对路径加载，只调用 check_visible。"""
import os
import re


def is_cuda_uuid(value):
    return isinstance(value, str) and bool(re.fullmatch(
        r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', value))


def check_visible(cuda=None, *, cpu=False):
    """先验子进程环境；有 CUDA 运行库时再核实逻辑 0 确实是指定物理卡。"""
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if cpu:
        if mask != '':
            raise RuntimeError('CPU 进程未屏蔽显卡')
        return mask
    if not is_cuda_uuid(mask):
        raise RuntimeError('需要指定唯一的 CUDA 显卡')
    if cuda is not None:
        if cuda.device_count() != 1:
            raise RuntimeError('指定的 CUDA 显卡不可用')
        prop = cuda.get_device_properties(0)
        identity = getattr(prop, 'uuid', None)
        if identity is None:
            # 较旧的 PyTorch 未暴露 uuid；通过已初始化的 CUDA 驱动校验，不能猜序号。
            import ctypes
            import uuid
            driver = ctypes.CDLL('libcuda.so.1')
            handle = ctypes.c_int()
            raw = (ctypes.c_ubyte * 16)()
            if (driver.cuDeviceGet(ctypes.byref(handle), 0) or
                    driver.cuDeviceGetUuid(ctypes.byref(raw), handle)):
                raise RuntimeError('无法核验 CUDA 显卡')
            identity = uuid.UUID(bytes=bytes(raw))
        if str(identity).removeprefix('GPU-').lower() != mask[4:].lower():
            raise RuntimeError('CUDA 显卡与所选设备不符')
    return mask


def model_devices(cancel, *, cuda_only=None):
    """仅在应用端调用。显式选择只能产生一个候选；旧模型不支持 CPU。"""
    from threading import Event
    from . import acceleration as accel

    if cancel is None:
        cancel = Event()
    key = accel.bind(cancel)
    candidates = accel.candidates(cancel, model=True)
    if key != 'auto' and (len(candidates) != 1 or candidates[0].key != key):
        raise accel.DeviceError('所选推理设备不可用，请重新选择')
    result = []
    for device in candidates:
        if device.kind == 'cpu':
            if not cuda_only:
                result.append((device, ''))
            continue
        if device.kind != 'cuda':
            raise accel.DeviceError('所选显卡不支持本地 CUDA 推理')
        mask = accel.cuda_mask(device)
        if not is_cuda_uuid(mask) or mask != device.uuid:
            raise accel.DeviceError('无法核验所选 CUDA 显卡，请刷新设备列表')
        result.append((device, mask))
    if not result:
        if cuda_only:
            raise accel.DeviceError(f'本地 {cuda_only} 不支持 CPU 推理，需要可用的 CUDA 显卡')
        raise accel.DeviceError('没有可用的本地推理设备')
    return tuple(result)
