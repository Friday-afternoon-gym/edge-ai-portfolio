#!/usr/bin/env python3
"""
Extracts real Qwen2.5-0.5B-Instruct Layer-0 RMSNorm & Linear weights from F16 GGUF,
prepares [K, N] contiguous FP16 & Per-Channel INT8 weights + realistic hidden activations,
and writes binary fixtures for Ascend 310B4 NPU verification.
"""
import os
import struct
import sys
import numpy as np

GGUF_TYPE_F32 = 0
GGUF_TYPE_F16 = 1


def read_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def skip_val(f, vtype):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in sizes:
        f.read(sizes[vtype])
    elif vtype == 8:
        read_str(f)
    elif vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        for _ in range(cnt):
            skip_val(f, et)
    else:
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def load_gguf_tensors(path, wanted_names):
    with open(path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", f"Not a GGUF file: {magic}"
        alignment = 32
        for _ in range(n_kv):
            k = read_str(f)
            (vt,) = struct.unpack("<I", f.read(4))
            if k == "general.alignment" and vt == 4:
                (alignment,) = struct.unpack("<I", f.read(4))
            else:
                skip_val(f, vt)

        infos = {}
        for _ in range(n_tensors):
            name = read_str(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
            ttype, offset = struct.unpack("<IQ", f.read(12))
            if name in wanted_names:
                infos[name] = (dims, ttype, offset)

        pos = f.tell()
        data_base = ((pos + alignment - 1) // alignment) * alignment
        out = {}
        for name, (dims, ttype, offset) in infos.items():
            f.seek(data_base + offset)
            count = 1
            for d in dims:
                count *= d
            if ttype == GGUF_TYPE_F16:
                arr = np.frombuffer(f.read(count * 2), dtype=np.float16).copy()
            elif ttype == GGUF_TYPE_F32:
                arr = np.frombuffer(f.read(count * 4), dtype=np.float32).astype(np.float16)
            else:
                raise ValueError(f"Unexpected tensor type {ttype} for {name}")
            # GGUF dims: dims[0] = K (inner contiguous), dims[1] = N (outer rows)
            if len(dims) == 2:
                arr = arr.reshape((dims[1], dims[0]))  # [N, K]
            out[name] = arr
        return out


def export_case(out_dir, tag, M, gamma_1d, weight_nk, seed):
    N, K = weight_nk.shape
    # Transpose [N, K] -> [K, N] contiguous row-major for GEMM: A[M, K] @ W[K, N] = C[M, N]
    w_kn_fp16 = np.ascontiguousarray(weight_nk.T, dtype=np.float16)
    w_kn_fp32 = w_kn_fp16.astype(np.float32)

    # Per-channel (per output column N) symmetric INT8 quantization
    col_max = np.max(np.abs(w_kn_fp32), axis=0)
    w_scale = np.maximum(col_max / 127.0, 1e-8).astype(np.float32)  # [N]
    w_kn_int8 = np.clip(np.rint(w_kn_fp32 / w_scale[None, :]), -127, 127).astype(np.int8)

    rng = np.random.default_rng(seed)
    # Realistic heavy-tailed LLM hidden activation + residual
    x_fp16 = rng.normal(0.0, 0.85, size=(M, K)).astype(np.float16)
    # Inject realistic outlier channels as observed in Qwen2 hidden states
    x_fp16[:, 7::64] = (x_fp16[:, 7::64].astype(np.float32) * 6.5).astype(np.float16)
    r_fp16 = rng.normal(0.0, 0.65, size=(M, K)).astype(np.float16)
    g_fp16 = np.ascontiguousarray(gamma_1d, dtype=np.float16)

    prefix = os.path.join(out_dir, tag)
    with open(prefix + ".meta", "w") as mf:
        mf.write(f"{M} {K} {N}\n")
    x_fp16.tofile(prefix + ".x.fp16")
    r_fp16.tofile(prefix + ".r.fp16")
    g_fp16.tofile(prefix + ".g.fp16")
    w_kn_fp16.tofile(prefix + ".w.fp16")
    w_kn_int8.tofile(prefix + ".w.int8")
    w_scale.tofile(prefix + ".wscale.fp32")
    print(f"Exported {tag}: M={M} K={K} N={N} | gamma={g_fp16.shape} | w_scale_mean={float(w_scale.mean()):.6f}")


def main():
    gguf_path = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    wanted = {
        "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_v.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_down.weight",
    }
    t = load_gguf_tensors(gguf_path, wanted)
    M = 64
    export_case(out_dir, "blk0_attn_v",   M, t["blk.0.attn_norm.weight"], t["blk.0.attn_v.weight"],   101)
    export_case(out_dir, "blk0_attn_q",   M, t["blk.0.attn_norm.weight"], t["blk.0.attn_q.weight"],   102)
    export_case(out_dir, "blk0_ffn_gate", M, t["blk.0.ffn_norm.weight"],  t["blk.0.ffn_gate.weight"], 103)
    # For ffn_down (K=4864 -> N=896), synthesize matching 4864-dim unit gamma to test the full 4864->896 fused chain
    gamma_4864 = np.ones((4864,), dtype=np.float16)
    export_case(out_dir, "blk0_ffn_down", M, gamma_4864,                  t["blk.0.ffn_down.weight"], 104)


if __name__ == "__main__":
    main()
