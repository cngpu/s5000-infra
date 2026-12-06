"""Comprehensive end-to-end correctness & autograd test suite for bsa_mp31.

Run under `MUSA_LAUNCH_BLOCKING=1`:
    MUSA_LAUNCH_BLOCKING=1 python3 test_bsa_mp31.py
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F
import torch_musa

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kernels.bsa_mp31 import (
    BSA,
    block_sparse_attention,
    fine_attention_bsa_mp31,
    pack_valid_bits,
)


def ref_bsa_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: torch.Tensor,  # [B, H_q, N_q, N_kv] bool
    *,
    block_m: int,
    block_n: int,
    q_valid: torch.Tensor | None = None,   # [B, S_q] bool
    kv_valid: torch.Tensor | None = None,  # [B, S_kv] bool
    causal: bool = False,
    softmax_scale: float | None = None,
):
    B, H_q, S_q, D = q.shape
    _, H_kv, S_kv, _ = k.shape
    rep = H_q // H_kv
    qf = q.float()
    kf = k.float().repeat_interleave(rep, dim=1)
    vf = v.float().repeat_interleave(rep, dim=1)
    scale = (D ** -0.5) if softmax_scale is None else softmax_scale

    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale  # [B, H_q, S_q, S_kv]
    # Expand block_mask [B, H_q, N_q, N_kv] -> token mask [B, H_q, S_q, S_kv]
    q_blk = torch.arange(S_q, device=q.device) // block_m
    k_blk = torch.arange(S_kv, device=q.device) // block_n
    tok_mask = block_mask[:, :, q_blk][:, :, :, k_blk]
    if kv_valid is not None:
        tok_mask = tok_mask & kv_valid[:, None, None, :]
    if q_valid is not None:
        tok_mask = tok_mask & q_valid[:, None, :, None]
    if causal:
        c_mask = torch.arange(S_kv, device=q.device)[None, :] <= torch.arange(S_q, device=q.device)[:, None]
        tok_mask = tok_mask & c_mask[None, None, :, :]

    has_any = tok_mask.any(dim=-1, keepdim=True)
    masked = scores.masked_fill(~tok_mask, float("-inf"))
    lse = torch.where(has_any.squeeze(-1), torch.logsumexp(masked, dim=-1), torch.full((B, H_q, S_q), float("-inf"), device=q.device))
    safe = torch.where(has_any, masked, torch.zeros_like(masked))
    probs = safe.softmax(dim=-1).masked_fill(~tok_mask, 0.0)
    out = torch.matmul(probs, vf)
    return out, lse


def check_close(name: str, got: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype, is_grad: bool = False):
    g = got.float().flatten()
    r = ref.float().flatten()
    max_abs = (g - r).abs().max().item()
    if r.norm().item() < 1e-6:
        assert max_abs < 1e-4, f"{name}: expected zero, got max_abs={max_abs}"
        return max_abs, 1.0
    cos = F.cosine_similarity(g, r, dim=0).item()
    if dtype == torch.bfloat16:
        min_cos = 0.9990 if is_grad else 0.9998
        max_tol = 0.08 if is_grad else 0.025
    else:
        min_cos = 0.9998 if is_grad else 0.99995
        max_tol = 0.02 if is_grad else 0.008
    assert cos >= min_cos and max_abs <= max_tol, (
        f"FAIL {name} ({dtype}): cos={cos:.6f} (min {min_cos}), max_abs={max_abs:.5f} (max {max_tol})"
    )
    return max_abs, cos


def run_all():
    dev = torch.device("musa:0")
    torch.manual_seed(1234)

    # 1. cuDNN BSA API style: BSA(q, k, v, q2k_block_index=..., block_sizes=...) with auto-k2q BWD!
    for block_size in (64, 128, (128, 64)):
        bm, bn = (block_size, block_size) if isinstance(block_size, int) else block_size
        for dtype in (torch.bfloat16, torch.float16):
            for causal in (False, True):
                B, H_q, H_kv = 2, 8, 4  # GQA 2x!
                S_q = 4 * bm - 13       # non-multiple of block_m!
                S_kv = 5 * bn - 19      # non-multiple of block_n!
                N_q = (S_q + bm - 1) // bm
                N_kv = (S_kv + bn - 1) // bn
                k_sel = 3

                q = torch.randn(B, H_q, S_q, 128, device=dev, dtype=dtype, requires_grad=True)
                k = torch.randn(B, H_kv, S_kv, 128, device=dev, dtype=dtype, requires_grad=True)
                v = torch.randn(B, H_kv, S_kv, 128, device=dev, dtype=dtype, requires_grad=True)

                # Build q2k_block_index + q2k_block_num (including an empty row count=0!)
                q2k_idx = torch.zeros(B, H_q, N_q, k_sel, device=dev, dtype=torch.int32)
                q2k_num = torch.full((B, H_q, N_q), k_sel, device=dev, dtype=torch.int32)
                bmask = torch.zeros(B, H_q, N_q, N_kv, device=dev, dtype=torch.bool)
                for b in range(B):
                    for h in range(H_q):
                        for qb in range(N_q):
                            if b == 1 and h == 0 and qb == 0:
                                q2k_num[b, h, qb] = 0
                                continue
                            picks = torch.randperm(N_kv, device=dev)[:k_sel].sort().values.to(torch.int32)
                            cnt = k_sel if qb != N_q - 1 else 2
                            q2k_num[b, h, qb] = cnt
                            q2k_idx[b, h, qb, :cnt] = picks[:cnt]
                            for kb in picks[:cnt].tolist():
                                bmask[b, h, qb, kb] = True

                # Variable cuDNN block_sizes per KV block
                bsizes = torch.full((N_kv,), bn, device=dev, dtype=torch.int32)
                bsizes[0] = bn - 11
                bsizes[1] = 0  # completely empty KV block!
                kv_valid = torch.zeros(B, S_kv, device=dev, dtype=torch.bool)
                for kb in range(N_kv):
                    ln = min(int(bsizes[kb].item()), max(0, S_kv - kb * bn))
                    if ln > 0:
                        kv_valid[:, kb * bn : kb * bn + ln] = True

                out, lse = BSA(
                    q, k, v,
                    q2k_block_index=q2k_idx,
                    q2k_block_num=q2k_num,
                    block_size=block_size,
                    block_sizes=bsizes,
                    causal=causal,
                    return_lse=True,
                )
                dout = torch.randn_like(out)
                out.backward(dout)

                q_r = q.detach().clone().requires_grad_(True)
                k_r = k.detach().clone().requires_grad_(True)
                v_r = v.detach().clone().requires_grad_(True)
                out_r, lse_r = ref_bsa_fp32(
                    q_r, k_r, v_r, bmask,
                    block_m=bm, block_n=bn, kv_valid=kv_valid, causal=causal,
                )
                out_r.backward(dout.float())

                dt_s = "bf16" if dtype is torch.bfloat16 else "fp16"
                tag = f"BSA({bm}x{bn},{dt_s},causal={int(causal)})"
                # Verify empty rows have LSE = -inf and O = 0
                assert torch.equal(torch.isinf(lse), torch.isinf(lse_r)), f"{tag} empty-row LSE inf mismatch!"
                fin = torch.isfinite(lse_r)
                lse_err = (lse[fin] - lse_r[fin]).abs().max().item() if fin.any() else 0.0
                assert lse_err < 1.5e-2, f"{tag} lse_err={lse_err}"
                o_err, o_cos = check_close(f"{tag}.out", out, out_r, dtype)
                dq_err, dq_cos = check_close(f"{tag}.dq", q.grad, q_r.grad, dtype, is_grad=True)
                dk_err, dk_cos = check_close(f"{tag}.dk", k.grad, k_r.grad, dtype, is_grad=True)
                dv_err, dv_cos = check_close(f"{tag}.dv", v.grad, v_r.grad, dtype, is_grad=True)
                print(
                    f"PASS {tag:28s} | O_cos={o_cos:.5f} lse={lse_err:.1e} | "
                    f"dQ={dq_cos:.5f} dK={dk_cos:.5f} dV={dv_cos:.5f}",
                    flush=True,
                )

    # 2. Direct64 VSA2 exact fine_attention_bsa_mp31 (5D cube-major + exact valid_bits + asymmetric block_types)
    B, H, n_mem, n_tgt = 1, 8, 20, 12
    N = n_mem + n_tgt
    q5 = torch.randn(B, H, N, 64, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k5 = torch.randn_like(q5, requires_grad=True)
    v5 = torch.randn_like(q5, requires_grad=True)
    valid = torch.ones(B, N, 64, device=dev, dtype=torch.bool)
    valid[0, -1, 35:] = False
    valid[0, 3, :] = False  # empty cube!
    valid[0, 7, ::3] = False  # non-prefix arbitrary bitmask!
    bt = torch.zeros(B, N, device=dev, dtype=torch.int64)
    bt[:, n_mem:] = 1
    sel = torch.zeros(B, H, N, N, device=dev, dtype=torch.bool)
    sel.scatter_(-1, torch.rand(B, H, N, n_mem, device=dev).topk(8, dim=-1).indices, True)
    sel[:, :, n_mem:, n_mem:] = True
    sel[:, :, 0, :] = True  # test forbidden M->T clearing!

    out5, lse2 = fine_attention_bsa_mp31(q5, k5, v5, valid, bt, sel, return_lse_log2=True)
    dout5 = torch.randn_like(out5)
    out5.backward(dout5)

    forbidden = (bt[:, :, None] == 0) & (bt[:, None, :] == 1)
    sel_clean = sel & ~forbidden[:, None]
    q5r = q5.detach().clone().requires_grad_(True)
    k5r = k5.detach().clone().requires_grad_(True)
    v5r = v5.detach().clone().requires_grad_(True)
    out5r, lse_r = ref_bsa_fp32(
        q5r.reshape(B, H, N * 64, 128),
        k5r.reshape(B, H, N * 64, 128),
        v5r.reshape(B, H, N * 64, 128),
        sel_clean, block_m=64, block_n=64,
        q_valid=valid.reshape(B, N * 64),
        kv_valid=valid.reshape(B, N * 64),
        causal=False,
    )
    out5r.backward(dout5.reshape(B, H, N * 64, 128).float())
    o_err, o_cos = check_close("Direct64.out", out5, out5r.reshape(q5.shape), torch.bfloat16)
    dq_err, dq_cos = check_close("Direct64.dq", q5.grad, q5r.grad, torch.bfloat16, is_grad=True)
    dk_err, dk_cos = check_close("Direct64.dk", k5.grad, k5r.grad, torch.bfloat16, is_grad=True)
    dv_err, dv_cos = check_close("Direct64.dv", v5.grad, v5r.grad, torch.bfloat16, is_grad=True)
    lse2_ref = lse_r.reshape(B, H, N, 64) / math.log(2.0)
    assert torch.equal(torch.isinf(lse2), torch.isinf(lse2_ref))
    fin = torch.isfinite(lse2_ref)
    assert (lse2[fin] - lse2_ref[fin]).abs().max().item() < 2e-2
    print(f"PASS Direct64 fine_attention_bsa_mp31 | O={o_cos:.5f} dQ={dq_cos:.5f} dK={dk_cos:.5f} dV={dv_cos:.5f}")
    print("\nALL bsa_mp31 END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    run_all()
