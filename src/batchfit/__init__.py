"""批处理参数选型。

按样本量决定分桶粒度，再用一张稠密小表给出配置编号。
"""

from __future__ import annotations

import math
import struct

N_ACTIONS = 6
_D = 2
_SIDE_CAP = 19
_MAGIC = b"SC11"
_RANGE = struct.Struct("<" + "d" * (2 * _D))
_BITS = 3  # 每个格子 3 bit，足够容纳 6 种配置编号
_HEAD = 6 + 16 * _D  # 魔数+维度信息 + 特征范围
_SIZE_MAX = 176
_H_CELLS = 2.5  # 高斯核带宽（以格宽为单位），用于抗标注噪声的平滑投票


def _packed_len(cells):
    return (cells * _BITS + 7) // 8


def _max_side():
    side = 2
    while _HEAD + _packed_len((side + 1) ** _D) <= _SIZE_MAX:
        side += 1
    return min(side, _SIDE_CAP)


def _plan(count):
    target = 3 * count
    if target < 8:
        target = 8
    side = int(round(target ** (1.0 / _D)))
    if side < 2:
        side = 2
    cap = _max_side()
    if side > cap:
        side = cap
    return side


def _cell(value, low, high, side):
    if high - low <= 1e-12:
        return 0
    pos = (value - low) / (high - low)
    if pos <= 0.0:
        return 0
    if pos >= 1.0:
        return side - 1
    return int(pos * side)


def _coords(key, side):
    cells = []
    for _ in range(_D):
        cells.append(key % side)
        key //= side
    return tuple(reversed(cells))


def fit(samples):
    rows = []
    for sample in samples:
        rows.append(([float(x) for x in sample["f"]][:_D], int(sample["a"])))
    if rows:
        low = [min(row[0][j] for row in rows) for j in range(_D)]
        high = [max(row[0][j] for row in rows) for j in range(_D)]
    else:
        low = [0.0] * _D
        high = [1.0] * _D
    side = _plan(len(rows))
    cells = side ** _D
    overall = {}
    for _, action in rows:
        overall[action] = overall.get(action, 0) + 1
    default = 0
    if overall:
        default = min(overall.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    # 把样本投到以格宽为单位的归一化坐标系，再对每个格心做高斯核加权投票：
    # 攒批样本里混有噪声标注，硬多数派在稀疏格子上会被带偏，
    # 核平滑用邻近样本一起表决，流量形态再偏也能稳住边界。
    span = [max(high[j] - low[j], 1e-9) for j in range(_D)]
    pts = [
        (tuple(((feats[j] - low[j]) / span[j]) * side for j in range(_D)), action)
        for feats, action in rows
    ]
    h = _H_CELLS
    cutoff = 3.0 * h
    table = [default] * cells
    for key in range(cells):
        center = [c + 0.5 for c in _coords(key, side)]
        acc = {}
        for pos, action in pts:
            skip = False
            dist2 = 0.0
            for j in range(_D):
                d = pos[j] - center[j]
                if d > cutoff or d < -cutoff:
                    skip = True
                    break
                dist2 += d * d
            if skip:
                continue
            weight = math.exp(-0.5 * dist2 / (h * h))
            acc[action] = acc.get(action, 0.0) + weight
        if acc:
            table[key] = min(acc.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return {"low": low, "high": high, "side": side, "table": table, "default": default}


def score(model, queries):
    low = model["low"]
    high = model["high"]
    side = model["side"]
    table = model["table"]
    out = []
    for query in queries:
        feats = [float(x) for x in query["f"]]
        key = 0
        for j in range(_D):
            key = key * side + _cell(feats[j], low[j], high[j], side)
        out.append(int(table[key]))
    return out


def serialize(model):
    head = _MAGIC + bytes([_D, model["side"]])
    body = _RANGE.pack(*(list(model["low"]) + list(model["high"])))
    table = model["table"]
    packed = bytearray(_packed_len(len(table)))
    bitpos = 0
    for value in table:
        v = int(value) & ((1 << _BITS) - 1)
        idx = bitpos >> 3
        off = bitpos & 7
        packed[idx] |= (v << off) & 0xFF
        if off + _BITS > 8:
            packed[idx + 1] |= v >> (8 - off)
        bitpos += _BITS
    return head + body + bytes(packed)


def deserialize(data):
    data = bytes(data)
    if len(data) < _HEAD or data[:4] != _MAGIC:
        raise ValueError("bad model bytes")
    dims = data[4]
    side = data[5]
    if dims != _D or side < 2:
        raise ValueError("bad layout")
    cells = side ** _D
    start = 6
    end = start + 16 * _D
    if len(data) != end + _packed_len(cells):
        raise ValueError("bad length")
    values = _RANGE.unpack(data[start:end])
    packed = data[end:]
    table = []
    mask = (1 << _BITS) - 1
    for i in range(cells):
        bitpos = i * _BITS
        idx = bitpos >> 3
        off = bitpos & 7
        v = packed[idx] >> off
        if off + _BITS > 8:
            v |= packed[idx + 1] << (8 - off)
        table.append(v & mask)
    return {
        "low": list(values[:_D]),
        "high": list(values[_D:]),
        "side": side,
        "table": table,
        "default": 0,
    }