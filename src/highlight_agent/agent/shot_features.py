"""CPU 上的相邻切片表征。只读净片旁路 RGB 小图，不重新解码或下载权重。"""
import hashlib
import math
from pathlib import Path

import numpy as np

from .config import ROOT_DIR


# MobileNetV3-Small ImageNet，去掉分类头。输出全局平均池化的 576 维特征。
_MODEL = Path(ROOT_DIR) / 'assets' / 'shot_features.onnx'
_MAX_MODEL_BYTES = 8 * 1024 * 1024
_SHA = '3308ff3e78f0219ebd5432f4bbf7ebf182d4750478f695c9f5df32842b20ccc9'
_SHAPE = (96, 160, 3)
_BYTES = math.prod(_SHAPE)
_MEAN = np.float32([.485, .456, .406])
_STD = np.float32([.229, .224, .225])


def _encoder():
    import cv2
    with _MODEL.open('rb') as f:
        data = f.read(_MAX_MODEL_BYTES + 1)
    if len(data) > _MAX_MODEL_BYTES or hashlib.sha256(data).hexdigest() != _SHA:
        raise ValueError('切片特征模型校验失败')
    # 直接解析已校验的字节，避免 OpenCV 在 Windows 上重新打开中文路径。
    # 每个任务独立的 CPU net，避免多个会话交错 setInput/forward。
    return cv2.dnn.readNetFromONNX(np.frombuffer(data, dtype=np.uint8))


def _indices(start, end, count):
    """4 fps 固定时钟。取段内靠前、中央、靠后三个不同样本，不借用邻段画面。"""
    if not 0 <= start < end or not math.isfinite(end):
        raise ValueError('切片时间异常')
    left = math.ceil(start * 4 - 1e-9)
    right = min(count, math.ceil(end * 4 - 1e-9))
    if left >= right:
        return []
    return sorted({left + int((right - left - 1) * f + .5) for f in (.12, .5, .88)})


def _embed(net, pixels):
    x = (pixels.astype(np.float32) / 255. - _MEAN) / _STD
    net.setInput(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
    y = net.forward().reshape(len(x), 576)
    length = np.linalg.norm(y, axis=1, keepdims=True)
    if not np.isfinite(length).all() or (length < 1e-7).any() or (np.abs(y) > 1000).any():
        raise ValueError('切片特征值异常')
    return y / length


def extract(raw_path, clips):
    """结果与原切片一一对应，缺少段内采样时留空，不能改变编号。"""
    path = Path(raw_path)
    count, extra = divmod(path.stat().st_size, _BYTES)
    if extra or not count:
        raise ValueError('切片采样不完整')
    groups = [_indices(c['start'], c['end'], count) for c in clips]
    indices = [i for group in groups for i in group]
    if not indices:
        return [None] * len(groups)
    net = _encoder()
    vectors = np.empty((len(indices), 576), dtype=np.float32)
    # 只读取需要推理的帧，避免把长片的全部 RGB 常驻内存。
    with path.open('rb') as stream:
        for base in range(0, len(indices), 16):
            batch = indices[base:base + 16]
            pixels = np.empty((len(batch), *_SHAPE), dtype=np.uint8)
            for j, index in enumerate(batch):
                stream.seek(index * _BYTES)
                if stream.readinto(pixels[j]) != _BYTES:
                    raise ValueError('切片采样提前终止')
            vectors[base:base + len(batch)] = _embed(net, pixels)
    result, pos = [], 0
    for group in groups:
        result.append(vectors[pos:pos + len(group)] if group else None)
        pos += len(group)
    return result
