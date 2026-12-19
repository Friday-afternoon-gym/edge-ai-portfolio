"""Read matrix type metadata from trusted, little-endian GGUF v3 models."""
from collections import Counter
import csv
import re
import struct
import sys

SIZES = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
TYPES = {0:"f32", 1:"f16", 2:"q4_0", 6:"q5_0", 7:"q5_1", 8:"q8_0",
         12:"q4_k", 13:"q5_k", 14:"q6_k", 20:"iq4_nl"}
DECODER = re.compile(r"blk\.\d+\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight")


def load(path, decoder_only=True):
    with open(path, "rb") as stream:
        def read(fmt):
            return struct.unpack("<"+fmt, stream.read(struct.calcsize("<"+fmt)))[0]

        def skip(kind):
            if kind == 8:
                stream.seek(read("Q"),1)
            elif kind == 9:
                element, count = read("I"), read("Q")
                if element in SIZES:
                    stream.seek(count*SIZES[element],1)
                else:
                    for _ in range(count):
                        skip(element)
            else:
                stream.seek(SIZES[kind],1)

        if stream.read(4) != b"GGUF" or read("I") != 3:
            raise ValueError("GGUF v3 expected")
        tensors, metadata = read("Q"), read("Q")
        for _ in range(metadata):
            skip(8)
            skip(read("I"))
        out = {}
        for _ in range(tensors):
            name = stream.read(read("Q")).decode()
            dimensions = [read("Q") for _ in range(read("I"))]
            dtype = read("I")
            read("Q")
            if not decoder_only or DECODER.fullmatch(name):
                out[name] = (dimensions[0], TYPES.get(dtype, str(dtype)))
        if decoder_only and len(out)!=168:
            raise ValueError(f"{path}: expected 168 decoder matrices, found {len(out)}")
        return out


if __name__ == "__main__":
    base, tuned = load(sys.argv[1]), load(sys.argv[2])
    if base.keys()!=tuned.keys():
        raise ValueError("Model tensors differ")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("tensor","row_width","base_type","tuned_type"))
    for name in sorted(base):
        width, src = base[name]
        dst_width, dst = tuned[name]
        if width!=dst_width:
            raise ValueError("Model shapes differ")
        if src!=dst and width%256==0:
            raise ValueError("Policy unexpectedly changed an aligned matrix")
        writer.writerow((name,width,src,dst))
    print(Counter(v[1] for v in base.values()), file=sys.stderr)
    print(Counter(v[1] for v in tuned.values()), file=sys.stderr)
    print(f"changed={sum(base[k]!=tuned[k] for k in base)}", file=sys.stderr)

