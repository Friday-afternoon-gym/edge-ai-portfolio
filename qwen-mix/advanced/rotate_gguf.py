"""Write a marked GGUF with a block H32 transform on Qwen2 FFN-down rows."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import struct

import numpy as np

TYPES = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
MARKER = b"edge.ffn_down_hadamard32"
DOWN = re.compile(rb"blk\.\d+\.ffn_down\.weight")


def fwht32(blocks):
    """Float32 butterflies, normalize once in the same order as the CPU op."""
    y = np.asarray(blocks, dtype=np.float32).copy()
    for stride in (1, 2, 4, 8, 16):
        pairs = y.reshape(-1, 2, stride)
        left, right = pairs[:, 0, :].copy(), pairs[:, 1, :].copy()
        pairs[:, 0, :] = left + right
        pairs[:, 1, :] = left - right
    return y * np.float32(1.0 / np.sqrt(32.0))


def inspect(source):
    def read(fmt):
        return struct.unpack("<"+fmt, source.read(struct.calcsize("<"+fmt)))[0]

    def string():
        return source.read(read("Q"))

    def skip(kind):
        if kind == 8:
            source.seek(read("Q"), 1)
        elif kind == 9:
            subtype, count = read("I"), read("Q")
            if subtype in TYPES:
                source.seek(TYPES[subtype]*count, 1)
            else:
                for _ in range(count):
                    skip(subtype)
        else:
            source.seek(TYPES[kind], 1)

    if source.read(4) != b"GGUF" or read("I") != 3:
        raise ValueError("Expected a little-endian GGUF v3")
    count, meta = read("Q"), read("Q")
    alignment, architecture = 32, None
    for _ in range(meta):
        key, kind = string(), read("I")
        if key == MARKER:
            raise ValueError("The input already carries the H32 marker")
        if key == b"general.alignment" and kind == 4:
            alignment = read("I")
        elif key == b"general.architecture" and kind == 8:
            architecture = string()
        else:
            skip(kind)
    if architecture != b"qwen2" or alignment < 1 or alignment > 4096 or alignment & (alignment-1):
        raise ValueError("Unsupported architecture or tensor alignment")
    meta_end = source.tell()
    targets = []
    for _ in range(count):
        name = string()
        shape = tuple(read("Q") for _ in range(read("I")))
        dtype, offset = read("I"), read("Q")
        if DOWN.fullmatch(name):
            if dtype != 1 or shape != (4864,896):
                raise ValueError("Expected Qwen2.5-0.5B F16 FFN-down weights")
            targets.append((offset, 4864*896*2))
    if len(targets) != 24:
        raise ValueError("Expected 24 marked FFN-down tensors")
    return alignment, meta, meta_end, source.tell(), sorted(targets)


def copy_n(src, dst, remaining):
    while remaining:
        payload = src.read(min(remaining, 1 << 22))
        if not payload:
            raise ValueError("Unexpected EOF")
        dst.write(payload)
        remaining -= len(payload)


def transform(src: Path, dst: Path):
    if dst.exists() or not src.is_file():
        raise ValueError("A readable input and a new output path are required")
    tmp = dst.with_name(dst.name + ".partial")
    written = False
    try:
        with src.open("rb") as a, tmp.open("xb") as b:
            written = True
            align, meta, meta_end, head_end, tensors = inspect(a)
            old_offset = (head_end+align-1)//align*align
            a.seek(0)
            header = a.read(head_end)
            marker_kv = struct.pack("<Q",len(MARKER))+MARKER+struct.pack("<II",4,1)
            header = header[:16]+struct.pack("<Q",meta+1)+header[24:meta_end]+marker_kv+header[meta_end:]
            b.write(header)
            b.write(bytes((-len(header))%align))
            a.seek(old_offset)
            position = 0
            for offset, size in tensors:
                if offset < position:
                    raise ValueError("Overlapping tensor payload")
                copy_n(a, b, offset-position)
                data = a.read(size)
                if len(data) != size:
                    raise ValueError("Truncated tensor")
                w = np.frombuffer(data, dtype="<f2").reshape(-1,32)
                b.write(fwht32(w).astype("<f2").tobytes())
                position = offset+size
            copy_n(a, b, src.stat().st_size-a.tell())
        os.replace(tmp, dst)
    except BaseException:
        if written:
            tmp.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    x=np.arange(-64,64,dtype=np.float32).reshape(4,32)/32
    assert np.allclose(fwht32(fwht32(x)),x,atol=3e-7)
    transform(args.source,args.output)

