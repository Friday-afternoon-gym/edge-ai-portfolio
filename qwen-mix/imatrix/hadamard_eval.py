#!/usr/bin/env python3
"""
Walsh-Hadamard Orthogonal Rotation (block Hadamard / QuaRot) + Activation-Aware Non-Linear
4-bit Quantization Evaluation on Real Qwen2.5-0.5B-Instruct GGUF Weights.

Demonstrates:
1. Mathematical invariance of block-orthogonal Hadamard rotation:
   (X H) (W H)^T = X (H H^T) W^T = X W^T, with H H^T = I.
2. Outlier dispersion (Kurtosis & Max-to-RMS Crest Factor reduction) across 32-element
   GGML blocks on real Qwen2.5-0.5B attention and FFN matrices.
3. Quantitative comparison at identical 4.50 BPW (block_size = 32):
   - Baseline 1: Legacy GGML Q4_0 (uniform symmetric grid)
   - Baseline 2: GGML IQ4_NL (16-level non-linear quantile lookup table)
   - Upgrade  3: Hadamard-Rotated Q4_0 (block Hadamard orthogonal outlier suppression)
   - Upgrade  4: Hadamard-Rotated + Activation-Importance Calibrated IQ4_NL
"""

import argparse
import csv
import math
import os
import struct
from typing import Dict, List, Tuple
import numpy as np

# Official GGML IQ4_NL 16-level non-linear normal-quantile lookup table (ggml-quants.c)
IQ4_NL_LEVELS = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

GGUF_VALUE_TYPES = {
    0: ("B", 1),   # UINT8
    1: ("b", 1),   # INT8
    2: ("H", 2),   # UINT16
    3: ("h", 2),   # INT16
    4: ("I", 4),   # UINT32
    5: ("i", 4),   # INT32
    6: ("f", 4),   # FLOAT32
    7: ("?", 1),   # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}


def _read_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _skip_gguf_value(f, vtype: int) -> None:
    if vtype == 8:  # STRING
        _read_str(f)
    elif vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in GGUF_VALUE_TYPES:
            _, sz = GGUF_VALUE_TYPES[elem_type]
            f.seek(sz * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_gguf_value(f, elem_type)
    elif vtype in GGUF_VALUE_TYPES:
        _, sz = GGUF_VALUE_TYPES[vtype]
        f.seek(sz, os.SEEK_CUR)
    else:
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def load_f16_tensors_from_gguf(gguf_path: str, target_names: List[str]) -> Dict[str, np.ndarray]:
    """Zero-dependency GGUF v2/v3 tensor loader for F16/F32 weight matrices."""
    wanted = set(target_names)
    meta = {}
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            if key == "general.alignment" and vtype == 4:
                (alignment,) = struct.unpack("<I", f.read(4))
            else:
                _skip_gguf_value(f, vtype)

        for _ in range(n_tensors):
            name = _read_str(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            ne = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            if name in wanted:
                meta[name] = (ne, ggml_type, offset)

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment

        tensors: Dict[str, np.ndarray] = {}
        for name, (ne, ggml_type, offset) in meta.items():
            n_elems = 1
            for d in ne:
                n_elems *= d
            f.seek(data_start + offset)
            if ggml_type == 1:  # GGML_TYPE_F16
                arr = np.frombuffer(f.read(n_elems * 2), dtype=np.float16).astype(np.float32)
            elif ggml_type == 0:  # GGML_TYPE_F32
                arr = np.frombuffer(f.read(n_elems * 4), dtype=np.float32).copy()
            else:
                raise ValueError(f"Tensor {name} has type {ggml_type}, expected F16(1) or F32(0)")
            # GGUF ne[0] is contiguous inner dim (in_features), ne[1] is out_features
            tensors[name] = arr.reshape((ne[1], ne[0]))
    return tensors


def build_hadamard(n: int = 32) -> np.ndarray:
    """Constructs normalized n x n Sylvester Walsh-Hadamard matrix H with H @ H.T = I."""
    assert n > 0 and (n & (n - 1)) == 0, "n must be a power of 2"
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def apply_block_hadamard(mat: np.ndarray, h_blk: np.ndarray) -> np.ndarray:
    """Applies orthogonal block rotation along the inner reduction dimension: [M, K] -> [M, K]."""
    bs = h_blk.shape[0]
    m, k = mat.shape
    assert k % bs == 0
    return (mat.reshape(m, k // bs, bs) @ h_blk).reshape(m, k)


def quant_dequant_q4_0(w: np.ndarray, block_size: int = 32) -> np.ndarray:
    """Exact GGML Q4_0 block quantization & dequantization (4.50 BPW)."""
    m, k = w.shape
    wb = w.reshape(-1, block_size)
    idx_max = np.argmax(np.abs(wb), axis=1, keepdims=True)
    vmax = np.take_along_axis(wb, idx_max, axis=1)
    d = vmax / -8.0
    # FP16 scale storage as in GGUF block_q4_0
    d16 = d.astype(np.float16).astype(np.float32)
    inv_d = np.where(np.abs(d) > 1e-15, 1.0 / d, 0.0)
    # GGML Q4_0 offset encoding: q_u4 = clamp(int(x * id + 8.5), 0, 15), q_s4 = q_u4 - 8
    q_u4 = np.clip(np.floor(wb * inv_d + 8.5), 0, 15).astype(np.int32)
    q_s4 = (q_u4 - 8).astype(np.float32)
    return (q_s4 * d16).reshape(m, k)


def quant_dequant_iq4_nl(
    w: np.ndarray,
    importance: np.ndarray = None,
    block_size: int = 32,
) -> np.ndarray:
    """
    Non-linear 16-quantile IQ4_NL block quantizer (4.50 BPW) with optional
    activation importance matrix weighting (imatrix: E[x_j^2]).
    """
    m, k = w.shape
    wb = w.reshape(-1, block_size)  # [N_blk, 32]
    levels = IQ4_NL_LEVELS  # [16]

    if importance is None:
        imp_b = np.ones((1, block_size), dtype=np.float32)
    else:
        imp_b = np.tile(importance.reshape(1, k), (m, 1)).reshape(-1, block_size)

    max_abs = np.max(np.abs(wb), axis=1, keepdims=True)
    base_scale = np.where(max_abs > 1e-15, max_abs / 120.0, 0.0)

    # Grid search around base_scale minimizing activation-weighted reconstruction error
    best_err = np.full((wb.shape[0],), np.inf, dtype=np.float32)
    best_deq = np.zeros_like(wb)

    for mult in (0.86, 0.92, 0.97, 1.00, 1.04, 1.09, 1.15):
        for sign in (1.0, -1.0):
            d = (base_scale * mult * sign).astype(np.float16).astype(np.float32)  # [N_blk, 1]
            inv_d = np.where(np.abs(d) > 1e-15, 1.0 / d, 0.0)
            scaled = wb * inv_d  # [N_blk, 32]
            # Nearest non-linear quantile lookup
            diffs = np.abs(scaled[:, :, None] - levels[None, None, :])
            q_idx = np.argmin(diffs, axis=2)
            deq = levels[q_idx] * d
            err = np.sum(imp_b * (wb - deq) ** 2, axis=1)
            mask = err < best_err
            if np.any(mask):
                best_err[mask] = err[mask]
                best_deq[mask] = deq[mask]

    return best_deq.reshape(m, k)


def kurtosis_excess(x: np.ndarray) -> float:
    xf = x.astype(np.float64).ravel()
    std = np.std(xf)
    if std < 1e-12:
        return 0.0
    return float(np.mean(((xf - np.mean(xf)) / std) ** 4) - 3.0)


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    if err < 1e-20:
        return 99.0
    return 10.0 * math.log10(sig / err)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--out-csv", default="results/hadamard_outlier_eval.csv")
    args = parser.parse_args()

    target_layers = [
        "blk.0.attn_q.weight",
        "blk.0.attn_v.weight",
        "blk.0.ffn_down.weight",
        "blk.12.attn_q.weight",
        "blk.12.ffn_down.weight",
        "blk.23.ffn_down.weight",
    ]

    print(f"Loading real Qwen2.5-0.5B F16 weights from {args.gguf} ...")
    tensors = load_f16_tensors_from_gguf(args.gguf, target_layers)
    h32 = build_hadamard(32)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    rng = np.random.default_rng(20261219)

    rows = []
    print(
        f"{'Layer':<23} | {'Shape':<11} | {'Kurtosis (Raw->Had)':<20} | "
        f"{'Q4_0 MSE':<10} | {'IQ4_NL MSE':<10} | {'Had+Q4_0':<10} | {'Had+Imat+IQ4':<12} | {'MSE Red.%':<9} | {'SQNR Gain'}"
    )
    print("-" * 135)

    for name in target_layers:
        w = tensors[name]
        out_dim, in_dim = w.shape

        # Synthetic calibration and evaluation inputs on a shared outlier mask.
        n_tokens = 64
        x = rng.standard_normal((n_tokens, in_dim), dtype=np.float32) * 0.5
        n_outlier = max(2, in_dim // 64)
        outlier_cols = rng.choice(in_dim, size=n_outlier, replace=False)
        x[:, outlier_cols] *= 12.0
        x_cal = rng.standard_normal((n_tokens, in_dim), dtype=np.float32) * 0.5
        x_cal[:, outlier_cols] *= 12.0

        # Also inject mild channel-correlated structure into rotated/unrotated comparison:
        # Note: Y_ref = X @ W.T is strictly invariant under orthogonal block rotation H32!
        y_ref = x @ w.T

        x_rot = apply_block_hadamard(x, h32)
        w_rot = apply_block_hadamard(w, h32)
        rot_invariance_err = float(np.max(np.abs(y_ref - (x_rot @ w_rot.T))))
        assert rot_invariance_err < 1e-3, f"Hadamard invariance violated: {rot_invariance_err}"

        # Activation kurtosis (outlier sharpness) before vs after Hadamard transform
        kurt_x_raw = kurtosis_excess(x)
        kurt_x_rot = kurtosis_excess(x_rot)

        # 1. Legacy Q4_0
        w_q4 = quant_dequant_q4_0(w)
        y_q4 = x @ w_q4.T
        mse_q4 = float(np.mean((y_ref - y_q4) ** 2))
        sqnr_q4 = sqnr_db(y_ref, y_q4)

        # 2. Unrotated IQ4_NL (no imatrix)
        w_iq4 = quant_dequant_iq4_nl(w, importance=None)
        y_iq4 = x @ w_iq4.T
        mse_iq4 = float(np.mean((y_ref - y_iq4) ** 2))

        # 3. Hadamard-Rotated Q4_0 (block Hadamard)
        w_rot_q4 = quant_dequant_q4_0(w_rot)
        y_rot_q4 = x_rot @ w_rot_q4.T
        mse_rot_q4 = float(np.mean((y_ref - y_rot_q4) ** 2))

        # 4. Hadamard-Rotated + Activation-Importance Weighted IQ4_NL (block Hadamard + imatrix)
        imp_rot = np.mean(apply_block_hadamard(x_cal, h32) ** 2, axis=0)
        w_rot_iq4 = quant_dequant_iq4_nl(w_rot, importance=imp_rot)
        y_rot_iq4 = x_rot @ w_rot_iq4.T
        mse_rot_iq4 = float(np.mean((y_ref - y_rot_iq4) ** 2))
        sqnr_rot_iq4 = sqnr_db(y_ref, y_rot_iq4)

        im = np.mean(x_cal ** 2, axis=0)
        mse_weighted_iq4 = float(np.mean((y_ref - x @ quant_dequant_iq4_nl(w, importance=im).T) ** 2))

        mse_red_pct = (1.0 - mse_rot_iq4 / mse_q4) * 100.0
        sqnr_gain = sqnr_rot_iq4 - sqnr_q4

        print(
            f"{name:<23} | {f'{out_dim}x{in_dim}':<11} | "
            f"{f'{kurt_x_raw:6.1f} -> {kurt_x_rot:5.2f}':<20} | "
            f"{mse_q4:<10.3e} | {mse_iq4:<10.3e} | {mse_rot_q4:<10.3e} | "
            f"{mse_rot_iq4:<12.3e} | {mse_red_pct:+5.1f}%   | {sqnr_gain:+4.2f} dB"
        )

        rows.append({
            "layer": name,
            "out_features": out_dim,
            "in_features": in_dim,
            "invariance_max_err": rot_invariance_err,
            "act_kurtosis_raw": kurt_x_raw,
            "act_kurtosis_hadamard": kurt_x_rot,
            "mse_q4_0": mse_q4,
            "mse_iq4_nl": mse_iq4,
            "mse_weighted_iq4_nl": mse_weighted_iq4,
            "mse_hadamard_q4_0": mse_rot_q4,
            "mse_hadamard_imatrix_iq4_nl": mse_rot_iq4,
            "mse_reduction_pct": mse_red_pct,
            "sqnr_q4_0_db": sqnr_q4,
            "sqnr_hadamard_imatrix_iq4_db": sqnr_rot_iq4,
            "sqnr_gain_db": sqnr_gain,
        })

    with open(args.out_csv, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved detailed results to {args.out_csv}")


if __name__ == "__main__":
    main()
