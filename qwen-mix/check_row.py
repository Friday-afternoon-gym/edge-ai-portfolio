"""Check one real FFN row in a pair of little-endian, trusted GGUF v3 files."""
import struct
import sys

SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
               10: 8, 11: 8, 12: 8}


def read_row(path, expected_type, nbytes, name="blk.0.ffn_gate.weight"):
    with open(path, "rb") as f:
        def get(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(get("Q")).decode()

        def skip(kind):
            if kind == 8:
                f.seek(get("Q"), 1)
            elif kind == 9:
                element, count = get("I"), get("Q")
                if element in SCALAR_SIZE:
                    f.seek(count * SCALAR_SIZE[element], 1)
                else:
                    for _ in range(count):
                        skip(element)
            else:
                f.seek(SCALAR_SIZE[kind], 1)

        if f.read(4) != b"GGUF" or get("I") != 3:
            raise ValueError("Expected GGUF v3")
        count, fields, alignment = get("Q"), get("Q"), 32
        for _ in range(fields):
            key, kind = string(), get("I")
            if key == "general.alignment" and kind == 4:
                alignment = get("I")
            else:
                skip(kind)
        target = None
        for _ in range(count):
            key = string()
            dims = [get("Q") for _ in range(get("I"))]
            dtype, offset = get("I"), get("Q")
            if key == name:
                if dims[0] != 896 or dtype != expected_type:
                    raise ValueError("This probe needs width 896 and F16/Q4_0")
                target = offset
        if target is None:
            raise KeyError(name)
        f.seek((f.tell()+alignment-1)//alignment*alignment + target)
        data = f.read(nbytes)
        if len(data) != nbytes:
            raise EOFError("Truncated row")
        return data


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def encode(block):
    if len(block) != 32:
        raise ValueError("Expected 32 weights")
    peak = max(block, key=abs)
    scale = peak / -8.0 if peak else -0.0
    inv = f32(1.0 / scale) if scale else 0.0
    q = [min(15, int(f32(f32(v * inv) + 8.5))) for v in block]
    return struct.pack("<e", scale) + bytes(q[i] | (q[i+16] << 4) for i in range(16))


def decode(block):
    d = struct.unpack_from("<e", block)[0]
    return [d * (((v >> shift) & 15) - 8) for shift in (0, 4) for v in block[2:]]


if __name__ == "__main__":
    assert decode(encode([0.] * 32)) == [0.] * 32
    assert decode(encode([8., -8.] + [0.] * 30))[:2] == [8., -7.]
    assert decode(encode([-8., 8.] + [0.] * 30))[:2] == [-8., 7.]
    values = struct.unpack("<896e", read_row(sys.argv[1], 1, 1792))
    output = b"".join(encode(values[i:i+32]) for i in range(0, 896, 32))
    native = read_row(sys.argv[2], 2, 504)
    if native != output:
        raise ValueError("Row differs from llama.cpp")
    print("blk.0.ffn_gate.weight row 0: 28 blocks, 504 bytes identical")
