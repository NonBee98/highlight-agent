"""Restore the pinned shot encoder from the official MobileNetV3-Small ZIP.

Only raw storage members are read. No torch, pickle, ONNX or protobuf runtime.
The caller owns downloading and installing the verified result.
"""
import hashlib
import io
from pathlib import Path
import struct
import zipfile

import numpy as np


_SOURCE_SHA = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
_MODEL_SHA = '3308ff3e78f0219ebd5432f4bbf7ebf182d4750478f695c9f5df32842b20ccc9'
_GRAPH_SHA = 'd5c5b51e0e39b427bffba5e95746756edc9120ba74b9431abc005fd4b75f4375'
_GRAPH = Path(__file__).resolve().parent / 'assets' / 'mobile_graph.bin'

# Zero-based ZIP central-directory indices in the exact archive above, matched
# offline by storage bytes. Each row emits one Conv weight and bias, in order:
# (conv, BN gamma, beta, running mean, variance) or (SE weight, bias).
_STORAGE = (
    (38, 39, 40, 41, 42),       # features.0.0
    (44, 45, 46, 47, 48),       # features.1.block.0.0
    (50, 51),                   # features.1.block.1.fc1
    (52, 53),                   # features.1.block.1.fc2
    (54, 55, 56, 57, 58),       # features.1.block.2.0
    (60, 61, 62, 63, 64),       # features.2.block.0.0
    (68, 69, 70, 71, 72),       # features.2.block.1.0
    (74, 75, 76, 77, 78),       # features.2.block.2.0
    (80, 81, 82, 83, 84),       # features.3.block.0.0
    (86, 87, 88, 89, 66),       # features.3.block.1.0
    (90, 91, 92, 93, 94),       # features.3.block.2.0
    (96, 97, 98, 99, 100),      # features.4.block.0.0
    (102, 103, 104, 105, 106),  # features.4.block.1.0
    (108, 109),                 # features.4.block.2.fc1
    (110, 111),                 # features.4.block.2.fc2
    (112, 113, 114, 115, 116),  # features.4.block.3.0
    (118, 119, 120, 121, 122),  # features.5.block.0.0
    (124, 125, 126, 127, 128),  # features.5.block.1.0
    (130, 131),                 # features.5.block.2.fc1
    (132, 133),                 # features.5.block.2.fc2
    (134, 135, 136, 137, 138),  # features.5.block.3.0
    (140, 141, 142, 143, 144),  # features.6.block.0.0
    (146, 147, 148, 149, 150),  # features.6.block.1.0
    (152, 153),                 # features.6.block.2.fc1
    (154, 155),                 # features.6.block.2.fc2
    (156, 157, 158, 159, 160),  # features.6.block.3.0
    (162, 163, 164, 165, 166),  # features.7.block.0.0
    (168, 169, 170, 171, 172),  # features.7.block.1.0
    (174, 175),                 # features.7.block.2.fc1
    (176, 177),                 # features.7.block.2.fc2
    (178, 179, 180, 181, 182),  # features.7.block.3.0
    (184, 185, 186, 187, 188),  # features.8.block.0.0
    (190, 191, 192, 193, 194),  # features.8.block.1.0
    (196, 197),                 # features.8.block.2.fc1
    (198, 199),                 # features.8.block.2.fc2
    (200, 201, 202, 203, 204),  # features.8.block.3.0
    (206, 207, 208, 209, 210),  # features.9.block.0.0
    (212, 213, 214, 215, 216),  # features.9.block.1.0
    (218, 219),                 # features.9.block.2.fc1
    (220, 221),                 # features.9.block.2.fc2
    (222, 223, 224, 225, 226),  # features.9.block.3.0
    (228, 229, 230, 231, 232),  # features.10.block.0.0
    (234, 235, 236, 237, 238),  # features.10.block.1.0
    (240, 18),                  # features.10.block.2.fc1
    (21, 19),                   # features.10.block.2.fc2
    (17, 23, 25, 26, 30),       # features.10.block.3.0
    (29, 28, 24, 4, 3),         # features.11.block.0.0
    (6, 22, 31, 32, 33),        # features.11.block.1.0
    (35, 243),                  # features.11.block.2.fc1
    (244, 36),                  # features.11.block.2.fc2
    (37, 1, 2, 7, 8),           # features.11.block.3.0
    (10, 11, 12, 13, 14),       # features.12.0
)


def _parameters(archive):
    members = archive.infolist()
    for row in _STORAGE:
        raw = []
        for index in row:
            member = members[index]
            if not member.filename.startswith('archive/data/'):
                raise ValueError('MobileNet 参数索引异常')
            raw.append(archive.read(member))
        if len(row) == 2:
            yield from raw
            continue

        w, gamma, beta, mean, var = (np.frombuffer(v, '<f4') for v in raw)
        # Match the exporter's float32 rounding, including operation order:
        # gamma / sqrt(...) and mean * (inv * gamma) are NOT bit-equivalent.
        inv = np.float32(1) / np.sqrt(var + np.float32(0.001))
        fused = w.reshape(gamma.size, -1) * (inv * gamma)[:, None]
        bias = beta - mean * inv * gamma
        yield fused.astype('<f4', copy=False).tobytes()
        yield bias.astype('<f4', copy=False).tobytes()

    # Tile repeats for SE gates at each spatial resolution, not learned data.
    for height, width in [(24, 40)] + [(6, 10)] * 5 + [(3, 5)] * 3:
        yield struct.pack('<4q', 1, 1, height, width)


def _length(n):
    """Unsigned protobuf length, little-endian base 128."""
    buf = bytearray()
    while n >= 128:
        buf.append(128 | (n & 127))
        n >>= 7
    buf.append(n)
    return bytes(buf)


def _populate(model, parameters):
    # The SHA-pinned template is the original ModelProto with ALL initializer
    # raw_data fields cleared. ModelProto.graph (tag 0x3a) has a 3-byte length
    # at offset 20. GraphProto.initializer records occupy [13864, 16073).
    # Each empty TensorProto has a one-byte length and only dims, type and name.
    graph = bytearray(model[23:13864])
    pos = 13864
    for data in parameters:
        if model[pos] != 0x2a:
            raise ValueError('MobileNet 图参数位置异常')
        end = pos + 2 + model[pos + 1]
        header = model[pos + 2:end] + b'\x4a' + _length(len(data))  # raw_data
        graph.extend(b'\x2a' + _length(len(header) + len(data)) + header)
        graph.extend(data)
        pos = end
    if pos != 16073:
        raise ValueError('MobileNet 图参数数量异常')
    graph.extend(model[pos:21382])  # inputs, outputs and shape annotations
    return b''.join((model[:20], _length(len(graph)), graph, model[21382:]))


def restore(data: bytes) -> bytes:
    """Return the byte-identical shot_features.onnx or reject the conversion."""
    if (not isinstance(data, bytes) or len(data) != 10306551
            or hashlib.sha256(data).hexdigest() != _SOURCE_SHA):
        raise ValueError('MobileNet 原始权重校验失败')
    model = _GRAPH.read_bytes()
    if hashlib.sha256(model).hexdigest() != _GRAPH_SHA:
        raise ValueError('MobileNet 网络结构校验失败')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        result = _populate(model, _parameters(archive))
    if hashlib.sha256(result).hexdigest() != _MODEL_SHA:
        raise ValueError('MobileNet 特征模型还原校验失败')
    return result
