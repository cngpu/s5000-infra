#!/usr/bin/env python3
"""Standalone correctness + performance benchmark harness for bsa_fwd_mp31.mu."""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch_musa  # noqa: F401

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from jit_build import compile_and_load  # noqa: E402

kLog2e = 1.44269504088896340736


def load_fwd_lib(extra_flags: tuple[str, ...] = ()) -> ctypes.CDLL:
    lib = compile_and_load(
        "bsa_fwd_mp31",
        sources=("bsa_fwd_mp31.mu",),
        headers=("bsa_common.muh",),
        extra_flags=extra_flags,
        use_mutlass=True,
    )
    lib.bsa_fwd_mp31_launch.argtypes = [
        ctypes.c_void_p,  # q
        ctypes.c_void_p,  # k
        ctypes.c_void_p,  # v
        ctypes.c_void_p,  # out
        ctypes.c_void_p,  # out_lse
        ctypes.c_void_p,  # out_lse_log2
        ctypes.c_void_p,  # q2k_indices
        ctypes.c_void_p,  # q2k_indptr
        ctypes.c_void_p,  # q2k_num
        ctypes.c_int32,   # max_sel
        ctypes.c_void_p,  # work_order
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
    lib.bsa_fwd_mp31_launch.restype = ctypes.c_int
    return lib


def run_bsa_fwd(
    lib: ctypes.CDLL,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q2k_indices: torch.Tensor,
    q2k_indptr: Optional[torch.Tensor] = None,
    q2k_num: Optional[torch.Tensor] = None,
    max_sel: int = 0,
    work_order: Optional[torch.Tensor] = None,
    q_valid_bits: Optional[torch.Tensor] = None,
    kv_valid_bits: Optional[torch.Tensor] = None,
    block_m: int = 64,
    block_n: int = 64,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    return_lse_log2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
    B, H_q, S_q, D = q.shape
    Bk, H_kv, S_kv, Dk = k.shape
    assert Bk == B and D == 128 and Dk == 128 and v.shape == (B, H_kv, S_kv, 128)
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()

    if q.dtype == torch.bfloat16:
        dtype_code = 0
    elif q.dtype == torch.float16:
        dtype_code = 1
    else:
        raise ValueError(f"Unsupported dtype: {q.dtype}")

    if softmax_scale is None:
        softmax_scale = D ** -0.5

    out = torch.empty_like(q)
    out_lse = torch.empty((B, H_q, S_q), device=q.device, dtype=torch.float32)
    out_lse_log2 = (
        torch.empty((B, H_q, S_q), device=q.device, dtype=torch.float32)
        if return_lse_log2
        else None
    )

    stream_ptr = torch.musa.current_stream(q.device).musa_stream

    def _ptr(t: Optional[torch.Tensor]) -> int:
        return 0 if t is None else int(t.data_ptr())

    rc = lib.bsa_fwd_mp31_launch(
        _ptr(q),
        _ptr(k),
        _ptr(v),
        _ptr(out),
        _ptr(out_lse),
        _ptr(out_lse_log2),
        _ptr(q2k_indices),
        _ptr(q2k_indptr),
        _ptr(q2k_num),
        int(max_sel),
        _ptr(work_order),
        _ptr(q_valid_bits),
        _ptr(kv_valid_bits),
        int(B),
        int(H_q),
        int(H_kv),
        int(S_q),
        int(S_kv),
        int(block_m),
        int(block_n),
        float(softmax_scale),
        1 if causal else 0,
        int(dtype_code),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"bsa_fwd_mp31_launch failed with error code {rc}")
    return out, out_lse, out_lse_log2


def pack_valid_bits(valid_bool: torch.Tensor) -> torch.Tensor:
    """Pack [B, S] bool tensor into [B, ceil(S/64), 2] uint32 (stored as int32 on device)."""
    B, S = valid_bool.shape
    n_sub = (S + 63) // 64
    padded = torch.zeros((B, n_sub * 64), dtype=torch.bool)
    padded[:, :S] = valid_bool.cpu()
    padded = padded.view(B, n_sub, 2, 32).to(torch.int64)
    shifts = (1 << torch.arange(32, dtype=torch.int64)).view(1, 1, 1, 32)
    words_u32 = (padded * shifts).sum(dim=-1).to(torch.uint32)
    return words_u32.contiguous()


def reference_bsa_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q2k_indices: torch.Tensor,
    q2k_indptr: Optional[torch.Tensor],
    q2k_num: Optional[torch.Tensor],
    max_sel: int,
    q_valid_bool: Optional[torch.Tensor],
    kv_valid_bool: Optional[torch.Tensor],
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    causal_bottom_right: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference implementation on CPU/GPU for correctness checks."""
    qf = q.float().cpu()
    kf = k.float().cpu()
    vf = v.float().cpu()
    B, H_q, S_q, D = qf.shape
    _, H_kv, S_kv, _ = kf.shape
    head_ratio = H_q // H_kv
    N_q = (S_q + block_m - 1) // block_m

    idx_cpu = q2k_indices.cpu()
    indptr_cpu = q2k_indptr.cpu() if q2k_indptr is not None else None
    num_cpu = q2k_num.cpu() if q2k_num is not None else None
    qv_cpu = q_valid_bool.cpu() if q_valid_bool is not None else torch.ones((B, S_q), dtype=torch.bool)
    kvv_cpu = kv_valid_bool.cpu() if kv_valid_bool is not None else torch.ones((B, S_kv), dtype=torch.bool)

    out = torch.zeros((B, H_q, S_q, D), dtype=torch.float32)
    lse = torch.full((B, H_q, S_q), float("-inf"), dtype=torch.float32)
    causal_offset = (S_kv - S_q) if causal_bottom_right else 0

    for b in range(B):
        for h_q in range(H_q):
            h_kv = h_q // head_ratio
            for mb in range(N_q):
                tile_id = (b * H_q + h_q) * N_q + mb
                if indptr_cpu is not None:
                    s0 = int(indptr_cpu[tile_id].item())
                    s1 = int(indptr_cpu[tile_id + 1].item())
                    sel_blks = idx_cpu[s0:s1].tolist()
                else:
                    cnt = int(num_cpu[tile_id].item()) if num_cpu is not None else max_sel
                    sel_blks = idx_cpu[tile_id, :cnt].tolist()

                q0 = mb * block_m
                q1 = min(q0 + block_m, S_q)
                if q0 >= q1 or len(sel_blks) == 0:
                    continue

                # Gather unique/ordered valid KV token positions (preserving multiplicity if any)
                k_parts = []
                v_parts = []
                k_pos_parts = []
                k_val_parts = []
                for kb in sel_blks:
                    if kb < 0:
                        continue
                    k0 = kb * block_n
                    if k0 >= S_kv:
                        continue
                    k1 = min(k0 + block_n, S_kv)
                    k_parts.append(kf[b, h_kv, k0:k1])
                    v_parts.append(vf[b, h_kv, k0:k1])
                    k_pos_parts.append(torch.arange(k0, k1, dtype=torch.int64))
                    k_val_parts.append(kvv_cpu[b, k0:k1])

                if not k_parts:
                    continue

                K_sel = torch.cat(k_parts, dim=0)
                V_sel = torch.cat(v_parts, dim=0)
                K_pos = torch.cat(k_pos_parts, dim=0)
                K_val = torch.cat(k_val_parts, dim=0)

                Q_blk = qf[b, h_q, q0:q1]
                Q_pos = torch.arange(q0, q1, dtype=torch.int64)
                Q_val = qv_cpu[b, q0:q1]

                scores = (Q_blk @ K_sel.T) * softmax_scale
                mask = K_val.unsqueeze(0).expand(q1 - q0, -1).clone()
                if causal:
                    mask &= K_pos.unsqueeze(0) <= (Q_pos.unsqueeze(1) + causal_offset)
                scores = scores.masked_fill(~mask, float("-inf"))

                row_max = scores.max(dim=-1).values
                has_any = torch.isfinite(row_max) & Q_val
                safe_max = torch.where(has_any, row_max, torch.zeros_like(row_max))
                exp_s = torch.exp(scores - safe_max.unsqueeze(-1))
                exp_s = torch.where(has_any.unsqueeze(-1), exp_s, torch.zeros_like(exp_s))
                row_sum = exp_s.sum(dim=-1)
                probs = torch.where(
                    (row_sum > 0).unsqueeze(-1),
                    exp_s / row_sum.clamp_min(1e-30).unsqueeze(-1),
                    torch.zeros_like(exp_s),
                )
                o_blk = probs @ V_sel
                lse_blk = torch.where(
                    has_any & (row_sum > 0),
                    row_max + torch.log(row_sum.clamp_min(1e-30)),
                    torch.full_like(row_max, float("-inf")),
                )
                out[b, h_q, q0:q1] = torch.where(has_any.unsqueeze(-1), o_blk, torch.zeros_like(o_blk))
                lse[b, h_q, q0:q1] = lse_blk

    return out, lse


def check_parity(
    name: str,
    out: torch.Tensor,
    lse: torch.Tensor,
    lse_log2: Optional[torch.Tensor],
    ref_out: torch.Tensor,
    ref_lse: torch.Tensor,
    dtype: torch.dtype,
):
    o = out.float().cpu()
    l = lse.float().cpu()
    ro = ref_out.float().cpu()
    rl = ref_lse.float().cpu()

    assert not torch.isnan(o).any(), f"[{name}] NaN in O!"
    assert not torch.isinf(o).any(), f"[{name}] Inf in O!"
    assert not torch.isnan(l).any(), f"[{name}] NaN in LSE!"

    # Check exact -inf parity on empty/invalid rows
    ref_inf = torch.isneginf(rl)
    got_inf = torch.isneginf(l)
    assert torch.equal(ref_inf, got_inf), (
        f"[{name}] -inf mask mismatch: ref={ref_inf.sum().item()}, got={got_inf.sum().item()}"
    )
    if ref_inf.any():
        empty_o_max = o[ref_inf].abs().max().item()
        assert empty_o_max == 0.0, f"[{name}] Non-zero O on empty/invalid rows: {empty_o_max}"

    max_abs_o = (o - ro).abs().max().item()
    if ro.norm().item() > 0:
        cos_o = torch.nn.functional.cosine_similarity(o.flatten().unsqueeze(0), ro.flatten().unsqueeze(0)).item()
    else:
        cos_o = 1.0 if o.norm().item() == 0 else 0.0

    finite_mask = ~ref_inf
    if finite_mask.any():
        max_abs_lse = (l[finite_mask] - rl[finite_mask]).abs().max().item()
    else:
        max_abs_lse = 0.0

    o_tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    cos_tol = 0.9999 if dtype == torch.bfloat16 else 0.99999
    lse_tol = 4e-3 if dtype == torch.bfloat16 else 2e-3
    lse2_tol = 6e-3 if dtype == torch.bfloat16 else 3e-3

    if lse_log2 is not None:
        l2 = lse_log2.float().cpu()
        assert torch.equal(torch.isneginf(l2), ref_inf), f"[{name}] lse_log2 -inf mismatch"
        if finite_mask.any():
            max_abs_l2 = (l2[finite_mask] - rl[finite_mask] * kLog2e).abs().max().item()
            assert max_abs_l2 <= lse2_tol, f"[{name}] lse_log2 max_abs={max_abs_l2:.5f} (> {lse2_tol})"

    ok = (max_abs_o <= o_tol) and (cos_o >= cos_tol) and (max_abs_lse <= lse_tol)
    status = "PASS" if ok else "FAIL"
    print(
        f"[{status}] {name:52s} | O max_abs={max_abs_o:.5f} (<= {o_tol}) "
        f"cos={cos_o:.7f} (>= {cos_tol}) | LSE max_abs={max_abs_lse:.5f} (<= {lse_tol})"
    )
    if not ok:
        raise AssertionError(f"Parity FAILED for {name}")


def run_correctness_suite(lib: ctypes.CDLL, causal_bottom_right: bool = True):
    print("=" * 110)
    print("RUNNING STRICT FP32-REFERENCE CORRECTNESS SUITE (MUSA_LAUNCH_BLOCKING=%s)" % os.environ.get("MUSA_LAUNCH_BLOCKING", "0"))
    print("=" * 110)
    torch.manual_seed(42)
    device = torch.device("musa:0")

    def _run_case(
        name: str,
        B: int,
        H_q: int,
        H_kv: int,
        S_q: int,
        S_kv: int,
        block_m: int,
        block_n: int,
        dtype: torch.dtype,
        mode: str = "csr",  # "csr", "dense_num", "dense_full"
        causal: bool = False,
        use_valid_bits: bool = False,
        use_work_order: bool = False,
        empty_rows: bool = False,
        return_lse_log2: bool = False,
    ):
        q = torch.randn((B, H_q, S_q, 128), device=device, dtype=dtype) * 0.5
        k = torch.randn((B, H_kv, S_kv, 128), device=device, dtype=dtype) * 0.5
        v = torch.randn((B, H_kv, S_kv, 128), device=device, dtype=dtype) * 0.5

        N_q = (S_q + block_m - 1) // block_m
        N_kv = (S_kv + block_n - 1) // block_n
        total_tiles = B * H_q * N_q
        max_sel = min(max(N_kv, 1), 6)

        sel_lists = []
        for tid in range(total_tiles):
            if empty_rows and (tid % 5 == 0):
                sel_lists.append([])
                continue
            if mode == "dense_full":
                cnt = max_sel
            else:
                cnt = int(torch.randint(1, max_sel + 1, (1,)).item())
            perm = torch.randperm(N_kv)[:cnt].sort().values.tolist()
            sel_lists.append(perm)

        if mode == "csr":
            indptr = [0]
            flat = []
            for lst in sel_lists:
                flat.extend(lst)
                indptr.append(len(flat))
            q2k_indices = torch.tensor(flat if flat else [0], device=device, dtype=torch.int32)
            q2k_indptr = torch.tensor(indptr, device=device, dtype=torch.int32)
            q2k_num = None
            m_sel = 0
        else:
            dense = torch.full((total_tiles, max_sel), -1, dtype=torch.int32)
            nums = torch.zeros((total_tiles,), dtype=torch.int32)
            for tid, lst in enumerate(sel_lists):
                nums[tid] = len(lst)
                for j, val in enumerate(lst):
                    dense[tid, j] = val
            q2k_indices = dense.to(device)
            q2k_indptr = None
            q2k_num = nums.to(device) if mode == "dense_num" else None
            m_sel = max_sel

        work_order = None
        if use_work_order:
            work_order = torch.randperm(total_tiles, device=device, dtype=torch.int32)

        q_valid_bool = None
        kv_valid_bool = None
        q_valid_bits = None
        kv_valid_bits = None
        if use_valid_bits:
            q_valid_bool = torch.rand((B, S_q)) > 0.15
            kv_valid_bool = torch.rand((B, S_kv)) > 0.15
            # Force at least one completely masked 64-token Q block and one completely masked KV block
            if S_q >= 128:
                q_valid_bool[0, 64:128] = False
            if S_kv >= 128:
                kv_valid_bool[0, 64:128] = False
            # Also force a tile whose selected KV blocks are all masked out
            if empty_rows and S_kv >= 64:
                kv_valid_bool[0, 0:64] = False
            q_valid_bits = pack_valid_bits(q_valid_bool).to(device)
            kv_valid_bits = pack_valid_bits(kv_valid_bool).to(device)

        scale = 128 ** -0.5
        out, lse, lse_log2 = run_bsa_fwd(
            lib,
            q,
            k,
            v,
            q2k_indices=q2k_indices,
            q2k_indptr=q2k_indptr,
            q2k_num=q2k_num,
            max_sel=m_sel,
            work_order=work_order,
            q_valid_bits=q_valid_bits,
            kv_valid_bits=kv_valid_bits,
            block_m=block_m,
            block_n=block_n,
            softmax_scale=scale,
            causal=causal,
            return_lse_log2=return_lse_log2,
        )
        torch.musa.synchronize()

        ref_out, ref_lse = reference_bsa_fp32(
            q,
            k,
            v,
            q2k_indices=q2k_indices,
            q2k_indptr=q2k_indptr,
            q2k_num=q2k_num,
            max_sel=m_sel,
            q_valid_bool=q_valid_bool,
            kv_valid_bool=kv_valid_bool,
            block_m=block_m,
            block_n=block_n,
            softmax_scale=scale,
            causal=causal,
            causal_bottom_right=causal_bottom_right,
        )
        check_parity(name, out, lse, lse_log2, ref_out, ref_lse, dtype)

        # Bitwise determinism check
        out2, lse2, _ = run_bsa_fwd(
            lib,
            q,
            k,
            v,
            q2k_indices=q2k_indices,
            q2k_indptr=q2k_indptr,
            q2k_num=q2k_num,
            max_sel=m_sel,
            work_order=work_order,
            q_valid_bits=q_valid_bits,
            kv_valid_bits=kv_valid_bits,
            block_m=block_m,
            block_n=block_n,
            softmax_scale=scale,
            causal=causal,
            return_lse_log2=False,
        )
        torch.musa.synchronize()
        assert torch.equal(out, out2), f"[{name}] Non-deterministic O!"
        assert torch.equal(lse, lse2), f"[{name}] Non-deterministic LSE!"

    # 1. All 3 block shapes x BF16 & FP16 (CSR + dense + causal + valid_bits + work_order)
    for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
        for bm, bn in ((64, 64), (128, 128), (128, 64)):
            _run_case(
                f"{dt_name} ({bm},{bn}) csr noncausal",
                B=1, H_q=4, H_kv=4, S_q=384, S_kv=512, block_m=bm, block_n=bn, dtype=dt,
                mode="csr", causal=False, return_lse_log2=True,
            )
            _run_case(
                f"{dt_name} ({bm},{bn}) dense_num causal valid_bits",
                B=2, H_q=4, H_kv=4, S_q=384, S_kv=384, block_m=bm, block_n=bn, dtype=dt,
                mode="dense_num", causal=True, use_valid_bits=True, use_work_order=True, empty_rows=True,
                return_lse_log2=True,
            )
            _run_case(
                f"{dt_name} ({bm},{bn}) dense_full non-mult64 GQA B2",
                B=2, H_q=24, H_kv=6, S_q=1000, S_kv=2018, block_m=bm, block_n=bn, dtype=dt,
                mode="dense_full", causal=False, use_valid_bits=True, use_work_order=True,
                return_lse_log2=True,
            )

    # 2. Edge cases: causal with S_q != S_kv, B=1 H=1 tiny non-mult-8 S_kv, all-empty nnz=0
    _run_case(
        "bf16 (64,64) causal S_q=1000 S_kv=2018 GQA",
        B=1, H_q=8, H_kv=2, S_q=1000, S_kv=2018, block_m=64, block_n=64, dtype=torch.bfloat16,
        mode="csr", causal=True, use_valid_bits=True, empty_rows=True, return_lse_log2=True,
    )
    _run_case(
        "fp16 (128,128) causal S_q=1000 S_kv=2018 GQA",
        B=1, H_q=8, H_kv=2, S_q=1000, S_kv=2018, block_m=128, block_n=128, dtype=torch.float16,
        mode="csr", causal=True, use_valid_bits=True, empty_rows=True, return_lse_log2=True,
    )
    _run_case(
        "bf16 (64,64) tiny B1 H1 S_q=130 S_kv=130 (non-mult8)",
        B=1, H_q=1, H_kv=1, S_q=130, S_kv=130, block_m=64, block_n=64, dtype=torch.bfloat16,
        mode="csr", causal=False, use_valid_bits=False, return_lse_log2=True,
    )

    # All-empty CSR (nnz = 0 everywhere)
    q_e = torch.randn((1, 4, 130, 128), device=device, dtype=torch.bfloat16)
    k_e = torch.randn((1, 4, 130, 128), device=device, dtype=torch.bfloat16)
    v_e = torch.randn((1, 4, 130, 128), device=device, dtype=torch.bfloat16)
    indptr_e = torch.zeros((1 * 4 * 3 + 1,), device=device, dtype=torch.int32)
    idx_e = torch.zeros((1,), device=device, dtype=torch.int32)
    o_e, l_e, l2_e = run_bsa_fwd(
        lib, q_e, k_e, v_e, q2k_indices=idx_e, q2k_indptr=indptr_e, block_m=64, block_n=64, return_lse_log2=True
    )
    torch.musa.synchronize()
    assert (o_e == 0).all() and torch.isneginf(l_e).all() and torch.isneginf(l2_e).all()
    print("[PASS] all-empty nnz=0 -> exact O=0, LSE=-inf, LSE_log2=-inf")
    print("ALL CORRECTNESS & BITWISE DETERMINISM CHECKS PASSED!\n")


def make_vsa2_pattern(
    B: int,
    H: int,
    n_mem: int,
    n_tgt: int,
    k_mem: int,
    device: torch.device,
    *,
    sort_work_order: bool = True,
):
    """Build exact Hierarchical 64-Token Block-Sparse (Direct64) pattern:
    - n_mem memory Q blocks each selecting k_mem=32 KV blocks in [0, n_mem)
    - n_tgt=43 target Q blocks each selecting k_mem=32 memory + all 43 target blocks = 75 KV blocks
    Total nnz = B * H * (n_mem * k_mem + n_tgt * (k_mem + n_tgt)):
      bin512: n_mem=640, n_tgt=43 -> 24 * (640*32 + 43*75) = 568,920
      bin64:  n_mem=80,  n_tgt=43 -> 24 * (80*32  + 43*75) = 138,840
      bin32:  n_mem=40,  n_tgt=43 -> 24 * (40*32  + 43*75) = 108,120
    """
    N = n_mem + n_tgt
    total_tiles = B * H * N
    gen = torch.Generator(device="cpu").manual_seed(12345)

    # Power-law / structured realistic selection for memory blocks (hot early/recent frames)
    indptr = torch.empty((total_tiles + 1,), dtype=torch.int32)
    nnz_per_tile = torch.empty((total_tiles,), dtype=torch.int32)
    nnz_per_row = torch.full((N,), k_mem, dtype=torch.int32)
    nnz_per_row[n_mem:] = k_mem + n_tgt
    nnz_per_tile[:] = nnz_per_row.repeat(B * H)
    indptr[0] = 0
    torch.cumsum(nnz_per_tile, dim=0, out=indptr[1:])
    total_nnz = int(indptr[-1].item())

    # Generate realistic Zipfian-like + local KV indices (vectorized on CPU for speed)
    indices = torch.empty((total_nnz,), dtype=torch.int32)
    tgt_range = torch.arange(n_mem, N, dtype=torch.int32)

    # Precompute a bank of 256 memory selections with Zipfian skew (matches real router hotspots)
    weights = 1.0 / (torch.arange(1, n_mem + 1, dtype=torch.float32) ** 0.7)
    mem_bank = torch.multinomial(weights.expand(256, -1), k_mem, replacement=False, generator=gen).sort(dim=-1).values.to(torch.int32)

    cursor = 0
    for bh in range(B * H):
        for r in range(N):
            sel_m = mem_bank[(bh * 131 + r * 17) & 255]
            if r < n_mem:
                indices[cursor : cursor + k_mem] = sel_m
                cursor += k_mem
            else:
                indices[cursor : cursor + k_mem] = sel_m
                indices[cursor + k_mem : cursor + k_mem + n_tgt] = tgt_range
                cursor += k_mem + n_tgt

    work_order = None
    if sort_work_order:
        # Per-head descending-nnz (head-stationary L2 locality, matching bsa_meta.mu!)
        per_head_order = torch.argsort(nnz_per_row, descending=True, stable=True).to(torch.int32)
        bh_offsets = (torch.arange(B * H, dtype=torch.int32) * N).unsqueeze(1)
        work_order = (bh_offsets + per_head_order.unsqueeze(0)).reshape(-1).to(device)

    return indices.to(device), indptr.to(device), work_order, total_nnz


def make_uniform_block_pattern(
    B: int,
    H: int,
    N_q: int,
    N_kv: int,
    k_sel: int,
    device: torch.device,
):
    total_tiles = B * H * N_q
    gen = torch.Generator(device="cpu").manual_seed(54321)
    weights = torch.tensor([1.0 / (i ** 0.5) for i in range(1, N_kv + 1)], dtype=torch.float32)
    bank = torch.multinomial(weights.expand(256, -1), k_sel, replacement=False, generator=gen).sort(dim=-1).values.to(torch.int32)
    row_ids = (torch.arange(total_tiles) * 37) & 255
    dense_idx = bank[row_ids].contiguous().to(device)
    indptr = (torch.arange(total_tiles + 1, dtype=torch.int32) * k_sel).to(device)
    flat_idx = dense_idx.view(-1).contiguous()
    return flat_idx, indptr, dense_idx, total_tiles * k_sel


def bench_case(
    lib: ctypes.CDLL,
    label: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q2k_indices: torch.Tensor,
    q2k_indptr: Optional[torch.Tensor],
    q2k_num: Optional[torch.Tensor] = None,
    max_sel: int = 0,
    work_order: Optional[torch.Tensor] = None,
    block_m: int = 64,
    block_n: int = 64,
    nnz: int,
    warmup: int = 10,
    iters: int = 20,
):
    scale = 128 ** -0.5
    for _ in range(warmup):
        run_bsa_fwd(
            lib, q, k, v,
            q2k_indices=q2k_indices, q2k_indptr=q2k_indptr, q2k_num=q2k_num, max_sel=max_sel,
            work_order=work_order, block_m=block_m, block_n=block_n, softmax_scale=scale, causal=False,
        )
    torch.musa.synchronize()

    times_ms = []
    for _ in range(iters):
        ev0 = torch.musa.Event(enable_timing=True)
        ev1 = torch.musa.Event(enable_timing=True)
        ev0.record()
        run_bsa_fwd(
            lib, q, k, v,
            q2k_indices=q2k_indices, q2k_indptr=q2k_indptr, q2k_num=q2k_num, max_sel=max_sel,
            work_order=work_order, block_m=block_m, block_n=block_n, softmax_scale=scale, causal=False,
        )
        ev1.record()
        torch.musa.synchronize()
        times_ms.append(ev0.elapsed_time(ev1))

    times_ms.sort()
    med_ms = times_ms[len(times_ms) // 2]
    min_ms = times_ms[0]
    flops = 4.0 * block_m * block_n * 128.0 * float(nnz)
    tflops = flops / (med_ms * 1e-3) / 1e12
    pct_500 = 100.0 * tflops / 500.0
    pct_415 = 100.0 * tflops / 415.59
    print(
        f"{label:44s} | nnz={nnz:7d} | med={med_ms:6.3f} ms (min={min_ms:6.3f}) "
        f"| {tflops:6.2f} TFLOPS | {pct_500:5.1f}% @500T | {pct_415:5.1f}% @415.59T"
    )
    return med_ms, tflops


def run_benchmark_suite(lib: ctypes.CDLL, iters: int = 20):
    print("=" * 120)
    print(f"STEADY-STATE BENCHMARK SUITE (iters={iters}, MUSA_LAUNCH_BLOCKING={os.environ.get('MUSA_LAUNCH_BLOCKING', '0')})")
    print("=" * 120)
    device = torch.device("musa:0")
    torch.manual_seed(0)

    # 1. Direct64 VSA2 benchmarks (bin512, bin64, bin32) in BF16 and FP16
    for dt_name, dt in (("BF16", torch.bfloat16), ("FP16", torch.float16)):
        for bin_name, n_mem, n_tgt in (("bin512", 640, 43), ("bin64", 80, 43), ("bin32", 40, 43)):
            N = n_mem + n_tgt
            S = N * 64
            q = torch.randn((1, 24, S, 128), device=device, dtype=dt)
            k = torch.randn((1, 24, S, 128), device=device, dtype=dt)
            v = torch.randn((1, 24, S, 128), device=device, dtype=dt)
            idx, indptr, wo, nnz = make_vsa2_pattern(1, 24, n_mem, n_tgt, 32, device, sort_work_order=True)
            bench_case(
                lib, f"{bin_name} (64,64) {dt_name} CSR+work_order",
                q, k, v, q2k_indices=idx, q2k_indptr=indptr, work_order=wo,
                block_m=64, block_n=64, nnz=nnz, iters=iters,
            )
            if bin_name == "bin512" and dt == torch.bfloat16:
                bench_case(
                    lib, f"{bin_name} (64,64) {dt_name} CSR (no work_order)",
                    q, k, v, q2k_indices=idx, q2k_indptr=indptr, work_order=None,
                    block_m=64, block_n=64, nnz=nnz, iters=iters,
                )
            del q, k, v, idx, indptr, wo
            torch.musa.empty_cache()

    # 2. Block-128 benchmarks: (128, 128) and (128, 64) in BF16 and FP16
    for dt_name, dt in (("BF16", torch.bfloat16), ("FP16", torch.float16)):
        S_128 = 342 * 128  # 43,776 tokens (~bin512 length!)
        q = torch.randn((1, 24, S_128, 128), device=device, dtype=dt)
        k = torch.randn((1, 24, S_128, 128), device=device, dtype=dt)
        v = torch.randn((1, 24, S_128, 128), device=device, dtype=dt)

        # (128, 128) with k_sel = 24 sparse blocks (= 48 x 64 sub-blocks, ~1.43 TFLOPs)
        idx, indptr, dense, nnz = make_uniform_block_pattern(1, 24, 342, 342, 24, device)
        bench_case(
            lib, f"S=43776 (128,128) k=24 {dt_name} CSR",
            q, k, v, q2k_indices=idx, q2k_indptr=indptr,
            block_m=128, block_n=128, nnz=nnz, iters=iters,
        )
        if dt == torch.bfloat16:
            bench_case(
                lib, f"S=43776 (128,128) k=24 {dt_name} Dense",
                q, k, v, q2k_indices=dense, q2k_indptr=None, max_sel=24,
                block_m=128, block_n=128, nnz=nnz, iters=iters,
            )

        # (128, 64) with k_sel = 48 sparse blocks (= 48 x 64 sub-blocks, ~1.43 TFLOPs)
        idx64, indptr64, _, nnz64 = make_uniform_block_pattern(1, 24, 342, 684, 48, device)
        bench_case(
            lib, f"S=43776 (128,64)  k=48 {dt_name} CSR",
            q, k, v, q2k_indices=idx64, q2k_indptr=indptr64,
            block_m=128, block_n=64, nnz=nnz64, iters=iters,
        )
        del q, k, v, idx, indptr, dense, idx64, indptr64
        torch.musa.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("all", "correctness", "bench"), default="all")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--extra-flag", action="append", default=[])
    parser.add_argument("--causal-bottom-right", action="store_true")
    args = parser.parse_args()

    extra = list(args.extra_flag)
    if args.causal_bottom_right:
        extra.append("-DBSA_FWD_CAUSAL_BOTTOM_RIGHT=1")

    lib = load_fwd_lib(tuple(extra))
    if args.mode in ("all", "correctness"):
        run_correctness_suite(lib, causal_bottom_right=args.causal_bottom_right)
    if args.mode in ("all", "bench"):
        run_benchmark_suite(lib, iters=args.iters)


if __name__ == "__main__":
    main()
