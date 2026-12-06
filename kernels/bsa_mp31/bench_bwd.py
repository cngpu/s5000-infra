"""Standalone correctness + performance benchmark harness for bsa_bwd_mp31.mu."""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
import jit_build  # noqa: E402


def _load_bwd_lib():
    lib = jit_build.compile_and_load(
        "bsa_bwd_mp31",
        ["bsa_bwd_mp31.mu"],
        headers=["bsa_common.muh"],
    )
    fn = lib.bsa_bwd_mp31_launch
    fn.argtypes = [
        ctypes.c_void_p,  # q
        ctypes.c_void_p,  # k
        ctypes.c_void_p,  # v
        ctypes.c_void_p,  # out
        ctypes.c_void_p,  # dout
        ctypes.c_void_p,  # lse
        ctypes.c_void_p,  # delta
        ctypes.c_void_p,  # dq
        ctypes.c_void_p,  # dk
        ctypes.c_void_p,  # dv
        ctypes.c_void_p,  # dq_accum_fp32
        ctypes.c_void_p,  # q2k_indices
        ctypes.c_void_p,  # q2k_indptr
        ctypes.c_void_p,  # q2k_num
        ctypes.c_int32,   # q2k_max_sel
        ctypes.c_void_p,  # k2q_indices
        ctypes.c_void_p,  # k2q_indptr
        ctypes.c_void_p,  # k2q_num
        ctypes.c_int32,   # k2q_max_sel
        ctypes.c_void_p,  # kv_work_order
        ctypes.c_void_p,  # q_work_order
        ctypes.c_void_p,  # q_valid_bits
        ctypes.c_void_p,  # kv_valid_bits
        ctypes.c_int32,   # B
        ctypes.c_int32,   # H_q
        ctypes.c_int32,   # H_kv
        ctypes.c_int32,   # S_q
        ctypes.c_int32,   # S_kv
        ctypes.c_int32,   # block_m
        ctypes.c_int32,   # block_n
        ctypes.c_float,   # softmax_scale
        ctypes.c_int32,   # causal
        ctypes.c_int32,   # dtype
        ctypes.c_void_p,  # stream_ptr
    ]
    fn.restype = ctypes.c_int
    return fn


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def pack_valid_bits(valid_bool: torch.Tensor) -> torch.Tensor:
    """Pack [B, S] bool tensor into uint32 [B, ceil(S/64), 2] on same device."""
    B, S = valid_bool.shape
    num_sub = (S + 63) // 64
    pad = num_sub * 64 - S
    v = valid_bool.to(torch.int64)
    if pad > 0:
        v = torch.cat([v, torch.zeros((B, pad), device=v.device, dtype=torch.int64)], dim=1)
    v = v.view(B, num_sub, 2, 32)
    shifts = torch.arange(32, device=v.device, dtype=torch.int64)
    words = (v << shifts).sum(dim=-1)  # [B, num_sub, 2] int64
    return words.to(torch.int32).contiguous()  # same bit pattern as uint32


def build_csr_and_csc_from_mask(mask_bh_nq_nk: torch.Tensor):
    """Build CSR (q2k) and CSC (k2q) + dense representations from bool [B, H_q, N_q, N_kv]."""
    B, H_q, N_q, N_kv = mask_bh_nq_nk.shape
    m_cpu = mask_bh_nq_nk.cpu().view(B * H_q, N_q, N_kv)

    # CSR q2k
    q2k_indptr = [0]
    q2k_indices = []
    max_q2k = 0
    for bh in range(B * H_q):
        for qb in range(N_q):
            cols = torch.nonzero(m_cpu[bh, qb], as_tuple=False).flatten().tolist()
            q2k_indices.extend(cols)
            q2k_indptr.append(len(q2k_indices))
            if len(cols) > max_q2k:
                max_q2k = len(cols)

    # CSC k2q
    k2q_indptr = [0]
    k2q_indices = []
    max_k2q = 0
    for bh in range(B * H_q):
        for kb in range(N_kv):
            rows = torch.nonzero(m_cpu[bh, :, kb], as_tuple=False).flatten().tolist()
            k2q_indices.extend(rows)
            k2q_indptr.append(len(k2q_indices))
            if len(rows) > max_k2q:
                max_k2q = len(rows)

    dev = mask_bh_nq_nk.device
    q2k_indptr_t = torch.tensor(q2k_indptr, dtype=torch.int32, device=dev)
    q2k_indices_t = torch.tensor(q2k_indices if q2k_indices else [0], dtype=torch.int32, device=dev)
    k2q_indptr_t = torch.tensor(k2q_indptr, dtype=torch.int32, device=dev)
    k2q_indices_t = torch.tensor(k2q_indices if k2q_indices else [0], dtype=torch.int32, device=dev)

    # Dense versions
    q2k_max_sel = max(1, max_q2k)
    k2q_max_sel = max(1, max_k2q)
    q2k_dense = torch.full((B * H_q * N_q, q2k_max_sel), -1, dtype=torch.int32)
    q2k_num = torch.zeros((B * H_q * N_q,), dtype=torch.int32)
    for r in range(B * H_q * N_q):
        s, e = q2k_indptr[r], q2k_indptr[r + 1]
        c = e - s
        q2k_num[r] = c
        if c > 0:
            q2k_dense[r, :c] = torch.tensor(q2k_indices[s:e], dtype=torch.int32)

    k2q_dense = torch.full((B * H_q * N_kv, k2q_max_sel), -1, dtype=torch.int32)
    k2q_num = torch.zeros((B * H_q * N_kv,), dtype=torch.int32)
    for r in range(B * H_q * N_kv):
        s, e = k2q_indptr[r], k2q_indptr[r + 1]
        c = e - s
        k2q_num[r] = c
        if c > 0:
            k2q_dense[r, :c] = torch.tensor(k2q_indices[s:e], dtype=torch.int32)

    return {
        "q2k_indptr": q2k_indptr_t,
        "q2k_indices": q2k_indices_t,
        "q2k_dense": q2k_dense.to(dev).contiguous(),
        "q2k_num": q2k_num.to(dev).contiguous(),
        "q2k_max_sel": q2k_max_sel,
        "k2q_indptr": k2q_indptr_t,
        "k2q_indices": k2q_indices_t,
        "k2q_dense": k2q_dense.to(dev).contiguous(),
        "k2q_num": k2q_num.to(dev).contiguous(),
        "k2q_max_sel": k2q_max_sel,
        "nnz": len(q2k_indices),
    }


def fp32_reference_fwd_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    block_mask: torch.Tensor,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    q_valid: torch.Tensor | None = None,
    kv_valid: torch.Tensor | None = None,
):
    """Exact FP32 autograd reference for block-sparse attention FWD + BWD."""
    B, H_q, S_q, D = q.shape
    _, H_kv, S_kv, _ = k.shape
    gqa = H_q // H_kv
    device = q.device

    qf = q.detach().float().requires_grad_(True)
    kf = k.detach().float().requires_grad_(True)
    vf = v.detach().float().requires_grad_(True)

    k_exp = kf.repeat_interleave(gqa, dim=1) if gqa > 1 else kf
    v_exp = vf.repeat_interleave(gqa, dim=1) if gqa > 1 else vf

    # Build token-level mask [B, H_q, S_q, S_kv]
    q_blk_idx = torch.arange(S_q, device=device) // block_m
    k_blk_idx = torch.arange(S_kv, device=device) // block_n
    tok_mask = block_mask[:, :, q_blk_idx, :][:, :, :, k_blk_idx].clone()

    if causal:
        q_pos = torch.arange(S_q, device=device)[:, None]
        k_pos = torch.arange(S_kv, device=device)[None, :]
        tok_mask = tok_mask & (k_pos <= q_pos)[None, None, :, :]
    if q_valid is not None:
        tok_mask = tok_mask & q_valid[:, None, :, None]
    if kv_valid is not None:
        tok_mask = tok_mask & kv_valid[:, None, None, :]

    scores = torch.matmul(qf, k_exp.transpose(-1, -2)) * softmax_scale
    scores = scores.masked_fill(~tok_mask, float("-inf"))

    row_has_any = tok_mask.any(dim=-1)  # [B, H_q, S_q]
    lse = torch.logsumexp(scores, dim=-1)
    lse = torch.where(row_has_any, lse, torch.full_like(lse, float("-inf")))

    # Safe softmax: empty rows -> 0 probability -> 0 output & 0 grad
    safe_scores = torch.where(row_has_any.unsqueeze(-1), scores, torch.zeros_like(scores))
    probs = torch.softmax(safe_scores, dim=-1)
    probs = torch.where(tok_mask, probs, torch.zeros_like(probs))

    out = torch.matmul(probs, v_exp)
    dout_masked = dout.detach().float()
    if q_valid is not None:
        dout_masked = dout_masked * q_valid[:, None, :, None].float()

    out.backward(dout_masked)
    return out.detach(), lse.detach(), qf.grad.detach(), kf.grad.detach(), vf.grad.detach()


def compare_tensor(name: str, got: torch.Tensor, ref: torch.Tensor, min_cos: float, max_rel: float):
    g = got.float().reshape(-1)
    r = ref.float().reshape(-1)
    assert not torch.isnan(g).any(), f"{name}: NaN detected!"
    assert not torch.isinf(g).any(), f"{name}: Inf detected!"
    g_norm = g.norm().item()
    r_norm = r.norm().item()
    max_abs = (g - r).abs().max().item()
    if r_norm < 1e-6:
        ok = g_norm < 1e-4 and max_abs < 1e-4
        return ok, f"{name}: zero-ref g_norm={g_norm:.2e} max_abs={max_abs:.2e}"
    cos = torch.nn.functional.cosine_similarity(g.unsqueeze(0), r.unsqueeze(0)).item()
    rel = (g - r).norm().item() / (r_norm + 1e-12)
    ok = (cos >= min_cos) and (rel <= max_rel)
    return ok, f"{name}: cos={cos:.6f} rel={rel:.4e} max_abs={max_abs:.4e}"


def run_correctness_suite(launch_fn):
    print("=== Running Strict FP32-Autograd Parity Suite (MUSA_LAUNCH_BLOCKING=1) ===")
    device = torch.device("musa:0")
    torch.manual_seed(42)

    cases = [
        # (desc, B, H_q, H_kv, S_q, S_kv, bm, bn, dtype, use_csr, causal, partial_valid, empty_rc, pass_delta)
        ("bf16_64x64_csr",        1,  4, 4, 256, 256,  64,  64, torch.bfloat16, True,  False, False, False, False),
        ("fp16_64x64_csr",        1,  4, 4, 256, 256,  64,  64, torch.float16,  True,  False, False, False, False),
        ("bf16_64x64_dense",      1,  4, 4, 256, 256,  64,  64, torch.bfloat16, False, False, False, False, True),
        ("bf16_64x64_causal",     1,  4, 4, 256, 256,  64,  64, torch.bfloat16, True,  True,  False, False, False),
        ("fp16_64x64_causal",     1,  4, 4, 256, 256,  64,  64, torch.float16,  True,  True,  False, False, False),
        ("bf16_64x64_valid_empty",2,  4, 4, 256, 256,  64,  64, torch.bfloat16, True,  False, True,  True,  False),
        ("bf16_64x64_nonmult64",  2,  4, 4, 195, 211,  64,  64, torch.bfloat16, True,  False, True,  True,  False),
        ("bf16_64x64_gqa_24_6",   1, 24, 6, 256, 256,  64,  64, torch.bfloat16, True,  False, True,  False, False),
        ("fp16_64x64_gqa_causal", 2, 12, 3, 195, 195,  64,  64, torch.float16,  False, True,  True,  True,  False),
        ("bf16_128x128_csr",      1,  4, 4, 384, 384, 128, 128, torch.bfloat16, True,  False, False, False, False),
        ("fp16_128x128_causal",   2,  4, 4, 300, 300, 128, 128, torch.float16,  True,  True,  True,  True,  False),
        ("bf16_128x128_gqa",      1, 24, 6, 256, 256, 128, 128, torch.bfloat16, False, False, True,  False, False),
        ("bf16_128x64_csr",       1,  4, 4, 384, 256, 128,  64, torch.bfloat16, True,  False, True,  True,  False),
        ("fp16_128x64_causal",    2,  8, 2, 260, 260, 128,  64, torch.float16,  False, True,  True,  True,  False),
        ("bf16_all_empty",        1,  4, 4, 128, 128,  64,  64, torch.bfloat16, True,  False, True,  True,  False),
    ]

    all_ok = True
    for (desc, B, H_q, H_kv, S_q, S_kv, bm, bn, dtype, use_csr, causal, partial_valid, empty_rc, pass_delta) in cases:
        N_q = (S_q + bm - 1) // bm
        N_kv = (S_kv + bn - 1) // bn
        scale = 1.0 / math.sqrt(128.0)

        q = (torch.randn(B, H_q, S_q, 128, device=device, dtype=torch.float32) * 0.5).to(dtype).contiguous()
        k = (torch.randn(B, H_kv, S_kv, 128, device=device, dtype=torch.float32) * 0.5).to(dtype).contiguous()
        v = (torch.randn(B, H_kv, S_kv, 128, device=device, dtype=torch.float32) * 0.5).to(dtype).contiguous()
        dout = (torch.randn(B, H_q, S_q, 128, device=device, dtype=torch.float32) * 0.5).to(dtype).contiguous()

        if desc == "bf16_all_empty":
            block_mask = torch.zeros((B, H_q, N_q, N_kv), dtype=torch.bool, device=device)
        else:
            block_mask = (torch.rand((B, H_q, N_q, N_kv), device=device) < 0.55)
            # Ensure at least some entries
            block_mask[:, :, 0, 0] = True
            if empty_rc and N_q > 1 and N_kv > 1:
                block_mask[:, :, N_q - 1, :] = False  # empty Q row -> lse=-inf!
                block_mask[:, :, :, N_kv - 1] = False  # empty KV col -> nnz=0!

        q_valid = None
        kv_valid = None
        q_bits = None
        kv_bits = None
        if partial_valid:
            q_valid = torch.ones((B, S_q), dtype=torch.bool, device=device)
            kv_valid = torch.ones((B, S_kv), dtype=torch.bool, device=device)
            q_valid[:, ::7] = False
            kv_valid[:, ::9] = False
            if S_q > 10:
                q_valid[:, -5:] = False
            if S_kv > 10:
                kv_valid[:, -3:] = False
            q_bits = pack_valid_bits(q_valid)
            kv_bits = pack_valid_bits(kv_valid)

        out_ref, lse_ref, dq_ref, dk_ref, dv_ref = fp32_reference_fwd_bwd(
            q, k, v, dout, block_mask, bm, bn, scale, causal, q_valid, kv_valid
        )
        out_in = out_ref.to(dtype).contiguous()
        lse_in = lse_ref.contiguous()

        delta_in = None
        if pass_delta:
            delta_in = (out_in.float() * dout.float()).sum(dim=-1).contiguous()
            if q_valid is not None:
                delta_in = delta_in * q_valid[:, None, :].float()

        sp = build_csr_and_csc_from_mask(block_mask)

        # Fill outputs with garbage NaNs to verify empty blocks are explicitly zeroed!
        dq_out = torch.full_like(q, float("nan"))
        dk_out = torch.full_like(k, float("nan"))
        dv_out = torch.full_like(v, float("nan"))

        stream = torch.musa.current_stream(device).musa_stream
        dtype_id = 0 if dtype == torch.bfloat16 else 1

        rc = launch_fn(
            _ptr(q), _ptr(k), _ptr(v), _ptr(out_in), _ptr(dout),
            _ptr(lse_in), _ptr(delta_in),
            _ptr(dq_out), _ptr(dk_out), _ptr(dv_out),
            ctypes.c_void_p(0),  # dq_accum_fp32
            _ptr(sp["q2k_indices"] if use_csr else sp["q2k_dense"]),
            _ptr(sp["q2k_indptr"] if use_csr else None),
            _ptr(None if use_csr else sp["q2k_num"]),
            ctypes.c_int32(sp["q2k_max_sel"]),
            _ptr(sp["k2q_indices"] if use_csr else sp["k2q_dense"]),
            _ptr(sp["k2q_indptr"] if use_csr else None),
            _ptr(None if use_csr else sp["k2q_num"]),
            ctypes.c_int32(sp["k2q_max_sel"]),
            ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(q_bits), _ptr(kv_bits),
            B, H_q, H_kv, S_q, S_kv, bm, bn,
            ctypes.c_float(scale),
            ctypes.c_int32(1 if causal else 0),
            ctypes.c_int32(dtype_id),
            ctypes.c_void_p(int(stream)),
        )
        torch.musa.synchronize()
        assert rc == 0, f"{desc}: launch returned {rc}"

        min_cos = 0.9995 if dtype == torch.bfloat16 else 0.9999
        max_rel = 0.03 if dtype == torch.bfloat16 else 0.008
        ok_q, mq = compare_tensor("dQ", dq_out, dq_ref, min_cos, max_rel)
        ok_k, mk = compare_tensor("dK", dk_out, dk_ref, min_cos, max_rel)
        ok_v, mv = compare_tensor("dV", dv_out, dv_ref, min_cos, max_rel)
        status = "PASS" if (ok_q and ok_k and ok_v) else "FAIL"
        print(f"  [{status}] {desc:24s} | {mq} | {mk} | {mv}")
        if not (ok_q and ok_k and ok_v):
            all_ok = False

    if not all_ok:
        raise RuntimeError("Correctness suite FAILED!")
    print("=== ALL CORRECTNESS TESTS PASSED! ===\n")


def make_vsa2_workload(n_mem: int, n_tgt: int, H: int, bm: int, bn: int, dtype, device, power_law: bool = True):
    """Build realistic VSA2 sparse mask (exact bin512/bin64/bin32 N and nnz)."""
    N_q = n_mem + n_tgt
    N_kv = n_mem + n_tgt
    S_q = N_q * bm
    S_kv = N_kv * bn
    B = 1
    k_mem = min(32, n_mem)

    # Power-law (Zipf) weights over memory blocks so some KV cols are very hot (150-400 Q blocks in bin512)
    torch.manual_seed(1234)
    if power_law and n_mem > k_mem:
        ranks = torch.arange(1, n_mem + 1, dtype=torch.float32)
        probs = (1.0 / (ranks ** 0.85))
        probs = probs / probs.sum()
    else:
        probs = torch.ones(n_mem, dtype=torch.float32) / max(1, n_mem)

    # Build q2k CSR and k2q CSC directly on CPU (fast even for bin512!)
    q2k_indptr = [0]
    q2k_indices = []
    k2q_lists = [[] for _ in range(H * N_kv)]

    # Memory Q blocks attend to k_mem memory KV blocks; target Q blocks attend to k_mem mem + all n_tgt tgt
    for h in range(H):
        # Sample k_mem unique memory indices per Q block using Zipf probs
        # Shift rank permutation slightly per head for realism
        perm = torch.roll(torch.arange(n_mem), shifts=(h * 7) % max(1, n_mem))
        h_probs = probs[perm]
        sampled = torch.multinomial(h_probs.expand(N_q, -1), k_mem, replacement=False)
        sampled, _ = torch.sort(sampled, dim=-1)
        sampled_list = sampled.tolist()
        tgt_range = list(range(n_mem, n_mem + n_tgt))
        for qb in range(N_q):
            cols = sampled_list[qb] if qb < n_mem else (sampled_list[qb] + tgt_range)
            q2k_indices.extend(cols)
            q2k_indptr.append(len(q2k_indices))
            base_k = h * N_kv
            for kb in cols:
                k2q_lists[base_k + kb].append(qb)

    k2q_indptr = [0]
    k2q_indices = []
    kv_counts = []
    for lst in k2q_lists:
        k2q_indices.extend(lst)
        k2q_indptr.append(len(k2q_indices))
        kv_counts.append(len(lst))

    q_counts = [q2k_indptr[i + 1] - q2k_indptr[i] for i in range(H * N_q)]
    # LPT descending-nnz work order
    kv_order = sorted(range(H * N_kv), key=lambda i: kv_counts[i], reverse=True)
    q_order = sorted(range(H * N_q), key=lambda i: q_counts[i], reverse=True)

    nnz = len(q2k_indices)
    max_col = max(kv_counts) if kv_counts else 0
    q = (torch.randn(B, H, S_q, 128, device=device, dtype=torch.float32) * 0.5).to(dtype).contiguous()
    k = (torch.randn(B, H, S_kv, 128, device=device, dtype=torch.float32) * 0.5).to(dtype).contiguous()
    v = (torch.randn(B, H, S_kv, 128, device=device, dtype=torch.float32) * 0.5).to(dtype).contiguous()
    out = (torch.randn(B, H, S_q, 128, device=device, dtype=torch.float32) * 0.5).to(dtype).contiguous()
    dout = (torch.randn(B, H, S_q, 128, device=device, dtype=torch.float32) * 0.5).to(dtype).contiguous()
    lse = torch.randn(B, H, S_q, device=device, dtype=torch.float32).contiguous()
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)

    return {
        "q": q, "k": k, "v": v, "out": out, "dout": dout, "lse": lse,
        "dq": dq, "dk": dk, "dv": dv,
        "q2k_indices": torch.tensor(q2k_indices, dtype=torch.int32, device=device),
        "q2k_indptr": torch.tensor(q2k_indptr, dtype=torch.int32, device=device),
        "k2q_indices": torch.tensor(k2q_indices, dtype=torch.int32, device=device),
        "k2q_indptr": torch.tensor(k2q_indptr, dtype=torch.int32, device=device),
        "kv_work_order": torch.tensor(kv_order, dtype=torch.int32, device=device),
        "q_work_order": torch.tensor(q_order, dtype=torch.int32, device=device),
        "B": B, "H": H, "S_q": S_q, "S_kv": S_kv, "bm": bm, "bn": bn,
        "nnz": nnz, "max_col": max_col,
    }


def run_benchmarks(launch_fn, warmup: int = 5, iters: int = 15):
    print("=== Steady-State VSA2 BWD Benchmark (MTT S5000 / MP31) ===")
    print(f"{'Case':24s} | {'Dtype':4s} | {'Blk':7s} | {'NNZ':8s} | {'MaxCol':6s} | {'Med(ms)':8s} | {'TFLOPS':7s} | {'@500T':6s} | {'@415.6T':7s}")
    print("-" * 104)
    device = torch.device("musa:0")
    scale = 1.0 / math.sqrt(128.0)

    configs = [
        ("bin512_64",  640, 43, 24,  64,  64, torch.bfloat16),
        ("bin64_64",    80, 43, 24,  64,  64, torch.bfloat16),
        ("bin32_64",    40, 43, 24,  64,  64, torch.bfloat16),
        ("bin512_64",  640, 43, 24,  64,  64, torch.float16),
        ("bin512_128", 320, 22, 24, 128, 128, torch.bfloat16),
        ("bin512_128", 320, 22, 24, 128, 128, torch.float16),
        ("bin512_128x64", 320, 22, 24, 128, 64, torch.bfloat16),
    ]

    for name, n_mem, n_tgt, H, bm, bn, dtype in configs:
        # For 128x64, match token count: n_mem_kv = 2*n_mem? Use square block counts for clean NNZ
        wl = make_vsa2_workload(n_mem, n_tgt, H, bm, bn, dtype, device, power_law=True)
        stream = torch.musa.current_stream(device).musa_stream
        dtype_id = 0 if dtype == torch.bfloat16 else 1

        def _call():
            rc = launch_fn(
                _ptr(wl["q"]), _ptr(wl["k"]), _ptr(wl["v"]), _ptr(wl["out"]), _ptr(wl["dout"]),
                _ptr(wl["lse"]), ctypes.c_void_p(0),
                _ptr(wl["dq"]), _ptr(wl["dk"]), _ptr(wl["dv"]),
                ctypes.c_void_p(0),
                _ptr(wl["q2k_indices"]), _ptr(wl["q2k_indptr"]), ctypes.c_void_p(0), ctypes.c_int32(0),
                _ptr(wl["k2q_indices"]), _ptr(wl["k2q_indptr"]), ctypes.c_void_p(0), ctypes.c_int32(0),
                _ptr(wl["kv_work_order"]), _ptr(wl["q_work_order"]),
                ctypes.c_void_p(0), ctypes.c_void_p(0),
                wl["B"], wl["H"], wl["H"], wl["S_q"], wl["S_kv"], bm, bn,
                ctypes.c_float(scale), ctypes.c_int32(0), ctypes.c_int32(dtype_id),
                ctypes.c_void_p(int(stream)),
            )
            assert rc == 0, f"launch failed rc={rc}"

        for _ in range(warmup):
            _call()
        torch.musa.synchronize()

        times = []
        for _ in range(iters):
            s_ev = torch.musa.Event(enable_timing=True)
            e_ev = torch.musa.Event(enable_timing=True)
            s_ev.record()
            _call()
            e_ev.record()
            torch.musa.synchronize()
            times.append(s_ev.elapsed_time(e_ev))
        times.sort()
        med_ms = times[len(times) // 2]
        flops = 10.0 * bm * bn * 128.0 * wl["nnz"]
        tflops = flops / (med_ms * 1e9)
        dt_str = "BF16" if dtype == torch.bfloat16 else "FP16"
        print(
            f"{name:24s} | {dt_str:4s} | {bm:3d}x{bn:<3d} | {wl['nnz']:8d} | {wl['max_col']:6d} | "
            f"{med_ms:8.3f} | {tflops:7.1f} | {100.0*tflops/500.0:5.1f}% | {100.0*tflops/415.59:6.1f}%"
        )
        del wl
        torch.musa.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["correctness", "bench", "all"], default="all")
    args = ap.parse_args()
    fn = _load_bwd_lib()
    if args.mode in ("correctness", "all"):
        run_correctness_suite(fn)
    if args.mode in ("bench", "all"):
        run_benchmarks(fn)


if __name__ == "__main__":
    main()
