#!/usr/bin/env python3
"""
Full verification, bit-exact determinism, autograd/MATE monkey-patch,
250-iter async stress, and mt-compute-sanitizer coverage suite for fa256_bwd_mp31.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fa256_bwd_mp31 as fa


def fp32_ref_bhsd(q, k, v, dout, causal: bool, scale: float):
    B, H_q, S_q, D = q.shape
    _, H_kv, S_kv, _ = k.shape
    rep = H_q // H_kv
    qf = q.float().detach().requires_grad_(True)
    kf = k.float().detach().requires_grad_(True)
    vf = v.float().detach().requires_grad_(True)
    ke = kf.repeat_interleave(rep, dim=1) if rep > 1 else kf
    ve = vf.repeat_interleave(rep, dim=1) if rep > 1 else vf
    scores = torch.matmul(qf, ke.transpose(-1, -2)) * scale
    if causal:
        shift = S_kv - S_q
        q_idx = torch.arange(S_q, device=q.device)[:, None]
        k_idx = torch.arange(S_kv, device=q.device)[None, :]
        mask = k_idx > (q_idx + shift)
        scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    p = torch.exp(scores - lse.unsqueeze(-1))
    p = torch.nan_to_num(p, nan=0.0)
    out = torch.matmul(p, ve)
    dq, dk, dv = torch.autograd.grad(out, (qf, kf, vf), dout.float())
    return out.to(q.dtype).detach(), lse.detach(), dq.detach(), dk.detach(), dv.detach()


def fp32_ref_varlen(q, k, v, dout, cu_q, cu_k, causal: bool, scale: float):
    total_q, H_q, _ = q.shape
    total_k, H_kv, _ = k.shape
    out = torch.zeros_like(q)
    lse = torch.full((H_q, total_q), float("-inf"), dtype=torch.float32, device=q.device)
    dq = torch.zeros((total_q, H_q, 256), dtype=torch.float32, device=q.device)
    dk = torch.zeros((total_k, H_kv, 256), dtype=torch.float32, device=q.device)
    dv = torch.zeros((total_k, H_kv, 256), dtype=torch.float32, device=q.device)
    cq = cu_q.cpu().tolist()
    ck = cu_k.cpu().tolist()
    for b in range(len(cq) - 1):
        qs, qe = cq[b], cq[b + 1]
        ks, ke = ck[b], ck[b + 1]
        if qs == qe or ks == ke:
            continue
        qb = q[qs:qe].transpose(0, 1).unsqueeze(0).contiguous()
        kb = k[ks:ke].transpose(0, 1).unsqueeze(0).contiguous()
        vb = v[ks:ke].transpose(0, 1).unsqueeze(0).contiguous()
        dob = dout[qs:qe].transpose(0, 1).unsqueeze(0).contiguous()
        ob, lb, dqb, dkb, dvb = fp32_ref_bhsd(qb, kb, vb, dob, causal, scale)
        out[qs:qe] = ob.squeeze(0).transpose(0, 1)
        lse[:, qs:qe] = lb.squeeze(0)
        dq[qs:qe] = dqb.squeeze(0).transpose(0, 1)
        dk[ks:ke] = dkb.squeeze(0).transpose(0, 1)
        dv[ks:ke] = dvb.squeeze(0).transpose(0, 1)
    return out, lse, dq, dk, dv


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    if not torch.isfinite(af).all():
        return float("inf")
    denom = bf.norm().item()
    diff = (af - bf).norm().item()
    if denom < 1e-4:
        return (af - bf).abs().max().item()
    return diff / denom


def check_grads(tag: str, dq, dk, dv, dq_r, dk_r, dv_r, dtype: torch.dtype, packed_atomic: bool):
    # Packed 2x16b atomic has slightly higher quantization noise in BF16 (~1-2.5e-2),
    # FP32 atomic & DET are tighter (<1.5e-2 BF16, <5e-3 FP16).
    if dtype == torch.bfloat16:
        tol_q = 0.035 if packed_atomic else 0.020
        tol_kv = 0.020
    else:
        tol_q = 0.015 if packed_atomic else 0.008
        tol_kv = 0.008
    eq, ek, ev = rel_l2(dq, dq_r), rel_l2(dk, dk_r), rel_l2(dv, dv_r)
    ok = (eq <= tol_q) and (ek <= tol_kv) and (ev <= tol_kv)
    if not ok:
        raise AssertionError(
            f"FAIL [{tag}]: rel_l2 dQ={eq:.5f} (tol {tol_q}), "
            f"dK={ek:.5f} (tol {tol_kv}), dV={ev:.5f} (tol {tol_kv})"
        )
    return eq, ek, ev


def run_verify():
    print("=== [1/5] Parallel compilation warmup ===", flush=True)
    t0 = time.perf_counter()
    fa.warmup_compile()
    print(f"Compiled & loaded all 3 libraries in {time.perf_counter() - t0:.2f}s", flush=True)

    torch.manual_seed(2026)
    dev = torch.device("musa")
    scale = 1.0 / math.sqrt(256.0)

    print("\n=== [2/5] Fixed-length BHSD + BSHD Verification ===", flush=True)
    fixed_cases = [
        (2, 4, 4, 1, 1),
        (2, 4, 2, 17, 37),
        (2, 4, 4, 64, 64),
        (2, 4, 4, 128, 128),
        (2, 4, 2, 137, 137),
        (2, 4, 1, 199, 263),
        (2, 4, 4, 263, 199),
        (2, 8, 2, 512, 512),
        (1, 8, 8, 1024, 1024),
    ]
    modes = [
        ("a3_pk1", False, False),
        ("a3_f32", False, True),
        ("det", True, False),
    ]
    n_fixed = 0
    max_e = {"dq": 0.0, "dk": 0.0, "dv": 0.0}
    for dtype in (torch.bfloat16, torch.float16):
        dname = "bf16" if dtype == torch.bfloat16 else "fp16"
        for (B, Hq, Hkv, Sq, Skv) in fixed_cases:
            q_bhsd = torch.randn((B, Hq, Sq, 256), device=dev, dtype=dtype) * 0.5
            k_bhsd = torch.randn((B, Hkv, Skv, 256), device=dev, dtype=dtype) * 0.5
            v_bhsd = torch.randn((B, Hkv, Skv, 256), device=dev, dtype=dtype) * 0.5
            do_bhsd = torch.randn((B, Hq, Sq, 256), device=dev, dtype=dtype) * 0.5
            for causal in (False, True):
                o_bhsd, lse, dq_r, dk_r, dv_r = fp32_ref_bhsd(q_bhsd, k_bhsd, v_bhsd, do_bhsd, causal, scale)
                q_bshd = q_bhsd.transpose(1, 2).contiguous()
                k_bshd = k_bhsd.transpose(1, 2).contiguous()
                v_bshd = v_bhsd.transpose(1, 2).contiguous()
                o_bshd = o_bhsd.transpose(1, 2).contiguous()
                do_bshd = do_bhsd.transpose(1, 2).contiguous()
                dq_r_bshd = dq_r.transpose(1, 2).contiguous()
                dk_r_bshd = dk_r.transpose(1, 2).contiguous()
                dv_r_bshd = dv_r.transpose(1, 2).contiguous()
                for layout in ("bhsd", "bshd"):
                    for mname, det, f32a in modes:
                        if layout == "bhsd":
                            dq, dk, dv = fa.flash_attn_bwd_d256(
                                q_bhsd, k_bhsd, v_bhsd, o_bhsd, do_bhsd, lse,
                                causal=causal, softmax_scale=scale,
                                deterministic=det, exact_fp32_atomic=f32a, layout="bhsd",
                            )
                            eq, ek, ev = check_grads(
                                f"fixed/{dname}/{layout}/{mname}/c={int(causal)}/{B}x{Hq}({Hkv})x{Sq}x{Skv}",
                                dq, dk, dv, dq_r, dk_r, dv_r, dtype, (not det and not f32a),
                            )
                        else:
                            # Test both [B,H,S] and [B,S,H] LSE strides
                            lse_in = lse.transpose(1, 2).contiguous() if (n_fixed % 2 == 1) else lse
                            dq, dk, dv = fa.flash_attn_bwd_d256(
                                q_bshd, k_bshd, v_bshd, o_bshd, do_bshd, lse_in,
                                causal=causal, softmax_scale=scale,
                                deterministic=det, exact_fp32_atomic=f32a, layout="bshd",
                            )
                            eq, ek, ev = check_grads(
                                f"fixed/{dname}/{layout}/{mname}/c={int(causal)}/{B}x{Hq}({Hkv})x{Sq}x{Skv}",
                                dq, dk, dv, dq_r_bshd, dk_r_bshd, dv_r_bshd, dtype, (not det and not f32a),
                            )
                        max_e["dq"] = max(max_e["dq"], eq)
                        max_e["dk"] = max(max_e["dk"], ek)
                        max_e["dv"] = max(max_e["dv"], ev)
                        n_fixed += 1
    torch.musa.synchronize()
    print(f"PASS {n_fixed}/{n_fixed} fixed BHSD+BSHD cases! max rel_l2={max_e}", flush=True)

    print("\n=== [3/5] Packed Varlen Verification ===", flush=True)
    varlen_cases = [
        ("mixed_with_empty", 4, 4, [37, 0, 137, 256, 512], [37, 0, 137, 256, 512]),
        ("mixed_gqa",        8, 2, [19, 128, 300, 64],     [19, 128, 300, 64]),
        ("asym_empty",       4, 2, [0, 73, 200, 137],      [50, 0, 100, 263]),
        ("aligned_long",     8, 2, [512, 1024, 512],       [512, 1024, 512]),
    ]
    n_varlen = 0
    max_ev = {"dq": 0.0, "dk": 0.0, "dv": 0.0}
    for dtype in (torch.bfloat16, torch.float16):
        dname = "bf16" if dtype == torch.bfloat16 else "fp16"
        for cname, Hq, Hkv, sqs, sks in varlen_cases:
            cu_q = torch.tensor([0] + list(torch.tensor(sqs).cumsum(0).tolist()), device=dev, dtype=torch.int32)
            cu_k = torch.tensor([0] + list(torch.tensor(sks).cumsum(0).tolist()), device=dev, dtype=torch.int32)
            tq, tk = int(cu_q[-1].item()), int(cu_k[-1].item())
            mq, mk = max(sqs), max(sks)
            q = torch.randn((tq, Hq, 256), device=dev, dtype=dtype) * 0.5
            k = torch.randn((tk, Hkv, 256), device=dev, dtype=dtype) * 0.5
            v = torch.randn((tk, Hkv, 256), device=dev, dtype=dtype) * 0.5
            do = torch.randn((tq, Hq, 256), device=dev, dtype=dtype) * 0.5
            for causal in (False, True):
                o, lse, dq_r, dk_r, dv_r = fp32_ref_varlen(q, k, v, do, cu_q, cu_k, causal, scale)
                for mname, det, f32a in modes:
                    lse_in = lse.transpose(0, 1).contiguous() if (n_varlen % 2 == 1) else lse
                    dq, dk, dv = fa.flash_attn_varlen_bwd_d256(
                        q, k, v, o, do, lse_in, cu_q, cu_k, mq, mk,
                        causal=causal, softmax_scale=scale,
                        deterministic=det, exact_fp32_atomic=f32a,
                    )
                    eq, ek, ev = check_grads(
                        f"varlen/{dname}/{cname}/{mname}/c={int(causal)}",
                        dq, dk, dv, dq_r, dk_r, dv_r, dtype, (not det and not f32a),
                    )
                    max_ev["dq"] = max(max_ev["dq"], eq)
                    max_ev["dk"] = max(max_ev["dk"], ek)
                    max_ev["dv"] = max(max_ev["dv"], ev)
                    n_varlen += 1
    torch.musa.synchronize()
    print(f"PASS {n_varlen}/{n_varlen} packed Varlen cases! max rel_l2={max_ev}", flush=True)

    print("\n=== [4/5] 100% Bit-Exact Determinism (torch.equal) ===", flush=True)
    n_det = 0
    for dtype in (torch.bfloat16, torch.float16):
        for causal in (False, True):
            for layout in ("bhsd", "bshd"):
                shape_q = (2, 8, 512, 256) if layout == "bhsd" else (2, 512, 8, 256)
                shape_k = (2, 2, 512, 256) if layout == "bhsd" else (2, 512, 2, 256)
                q = torch.randn(shape_q, device=dev, dtype=dtype) * 0.5
                k = torch.randn(shape_k, device=dev, dtype=dtype) * 0.5
                v = torch.randn(shape_k, device=dev, dtype=dtype) * 0.5
                o = torch.randn(shape_q, device=dev, dtype=dtype) * 0.5
                do = torch.randn(shape_q, device=dev, dtype=dtype) * 0.5
                lse = torch.randn((2, 8, 512), device=dev, dtype=torch.float32)
                ref = fa.flash_attn_bwd_d256(q, k, v, o, do, lse, causal=causal, deterministic=True, layout=layout)
                for _ in range(3):
                    cur = fa.flash_attn_bwd_d256(q, k, v, o, do, lse, causal=causal, deterministic=True, layout=layout)
                    for r, c in zip(ref, cur):
                        assert torch.equal(r, c), f"Non-deterministic fixed {dtype} {layout} causal={causal}"
                n_det += 1
            # Varlen bit-exact
            sqs = [137, 256, 512]
            cu = torch.tensor([0, 137, 393, 905], device=dev, dtype=torch.int32)
            q = torch.randn((905, 8, 256), device=dev, dtype=dtype) * 0.5
            k = torch.randn((905, 2, 256), device=dev, dtype=dtype) * 0.5
            v = torch.randn((905, 2, 256), device=dev, dtype=dtype) * 0.5
            o = torch.randn((905, 8, 256), device=dev, dtype=dtype) * 0.5
            do = torch.randn((905, 8, 256), device=dev, dtype=dtype) * 0.5
            lse = torch.randn((8, 905), device=dev, dtype=torch.float32)
            ref = fa.flash_attn_varlen_bwd_d256(q, k, v, o, do, lse, cu, cu, 512, 512, causal=causal, deterministic=True)
            for _ in range(3):
                cur = fa.flash_attn_varlen_bwd_d256(q, k, v, o, do, lse, cu, cu, 512, 512, causal=causal, deterministic=True)
                for r, c in zip(ref, cur):
                    assert torch.equal(r, c), f"Non-deterministic varlen {dtype} causal={causal}"
            n_det += 1
    torch.musa.synchronize()
    print(f"PASS {n_det}/{n_det} bit-exact determinism checks (torch.equal x3)!", flush=True)

    print("\n=== [5/5] End-to-End torch.autograd.grad & MATE Monkey-Patch ===", flush=True)
    n_auto = 0
    for layout in ("bhsd", "bshd"):
        for causal in (False, True):
            for det in (False, True):
                q0 = torch.randn((2, 8, 256, 256), device=dev, dtype=torch.bfloat16) * 0.5
                k0 = torch.randn((2, 2, 256, 256), device=dev, dtype=torch.bfloat16) * 0.5
                v0 = torch.randn((2, 2, 256, 256), device=dev, dtype=torch.bfloat16) * 0.5
                do0 = torch.randn((2, 8, 256, 256), device=dev, dtype=torch.bfloat16) * 0.5
                _, _, dq_r, dk_r, dv_r = fp32_ref_bhsd(q0, k0, v0, do0, causal, scale)
                if layout == "bshd":
                    q = q0.transpose(1, 2).contiguous().requires_grad_(True)
                    k = k0.transpose(1, 2).contiguous().requires_grad_(True)
                    v = v0.transpose(1, 2).contiguous().requires_grad_(True)
                    do = do0.transpose(1, 2).contiguous()
                    dq_r, dk_r, dv_r = dq_r.transpose(1, 2), dk_r.transpose(1, 2), dv_r.transpose(1, 2)
                else:
                    q = q0.clone().requires_grad_(True)
                    k = k0.clone().requires_grad_(True)
                    v = v0.clone().requires_grad_(True)
                    do = do0
                out = fa.flash_attn_d256_func(q, k, v, causal=causal, softmax_scale=scale, deterministic=det, layout=layout)
                dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
                check_grads(f"autograd/fixed/{layout}/c={int(causal)}/det={int(det)}", dq, dk, dv, dq_r, dk_r, dv_r, torch.bfloat16, not det)
                n_auto += 1

    # Varlen autograd
    cu = torch.tensor([0, 128, 384, 768], device=dev, dtype=torch.int32)
    q_v = torch.randn((768, 8, 256), device=dev, dtype=torch.bfloat16) * 0.5
    k_v = torch.randn((768, 2, 256), device=dev, dtype=torch.bfloat16) * 0.5
    v_v = torch.randn((768, 2, 256), device=dev, dtype=torch.bfloat16) * 0.5
    do_v = torch.randn((768, 8, 256), device=dev, dtype=torch.bfloat16) * 0.5
    for causal in (False, True):
        _, _, dq_r, dk_r, dv_r = fp32_ref_varlen(q_v, k_v, v_v, do_v, cu, cu, causal, scale)
        for det in (False, True):
            q = q_v.clone().requires_grad_(True)
            k = k_v.clone().requires_grad_(True)
            v = v_v.clone().requires_grad_(True)
            out = fa.flash_attn_d256_varlen_func(q, k, v, cu, cu, 384, 384, causal=causal, softmax_scale=scale, deterministic=det)
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), do_v)
            check_grads(f"autograd/varlen/c={int(causal)}/det={int(det)}", dq, dk, dv, dq_r, dk_r, dv_r, torch.bfloat16, not det)
            n_auto += 1

    # MATE monkey-patch end-to-end test (4D BSHD & 3D Varlen)
    import mate
    fa.patch_mate_d256_bwd()
    try:
        for causal in (False, True):
            for det in (False, True):
                # 4D BSHD via mate.flash_attn_varlen_func
                q0 = torch.randn((2, 8, 256, 256), device=dev, dtype=torch.bfloat16) * 0.5
                k0 = torch.randn((2, 2, 256, 256), device=dev, dtype=torch.bfloat16) * 0.5
                v0 = torch.randn((2, 2, 256, 256), device=dev, dtype=torch.bfloat16) * 0.5
                do0 = torch.randn((2, 8, 256, 256), device=dev, dtype=torch.bfloat16) * 0.5
                _, _, dq_r, dk_r, dv_r = fp32_ref_bhsd(q0, k0, v0, do0, causal, scale)
                q = q0.transpose(1, 2).contiguous().requires_grad_(True)
                k = k0.transpose(1, 2).contiguous().requires_grad_(True)
                v = v0.transpose(1, 2).contiguous().requires_grad_(True)
                do = do0.transpose(1, 2).contiguous()
                out = mate.flash_attn_varlen_func(q, k, v, softmax_scale=scale, causal=causal, deterministic=det)
                dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
                check_grads(
                    f"mate_patch/4d/c={int(causal)}/det={int(det)}",
                    dq, dk, dv, dq_r.transpose(1, 2), dk_r.transpose(1, 2), dv_r.transpose(1, 2),
                    torch.bfloat16, not det,
                )
                n_auto += 1

                # 3D Varlen via mate.flash_attn_varlen_func
                _, _, dq_rv, dk_rv, dv_rv = fp32_ref_varlen(q_v, k_v, v_v, do_v, cu, cu, causal, scale)
                qv = q_v.clone().requires_grad_(True)
                kv = k_v.clone().requires_grad_(True)
                vv = v_v.clone().requires_grad_(True)
                outv = mate.flash_attn_varlen_func(
                    qv, kv, vv, cu_seqlens_q=cu, cu_seqlens_k=cu,
                    max_seqlen_q=384, max_seqlen_k=384,
                    softmax_scale=scale, causal=causal, deterministic=det,
                )
                dqv, dkv, dvv = torch.autograd.grad(outv, (qv, kv, vv), do_v)
                check_grads(
                    f"mate_patch/varlen/c={int(causal)}/det={int(det)}",
                    dqv, dkv, dvv, dq_rv, dk_rv, dv_rv, torch.bfloat16, not det,
                )
                n_auto += 1
    finally:
        assert fa.unpatch_mate_d256_bwd() is True
    torch.musa.synchronize()
    print(f"PASS {n_auto}/{n_auto} autograd & MATE monkey-patch end-to-end checks!", flush=True)
    print(f"\nALL VERIFICATION CHECKS PASSED ({n_fixed + n_varlen + n_det + n_auto} total)!", flush=True)


def run_stress(iters: int = 250):
    fa.warmup_compile()
    dev = torch.device("musa")
    torch.manual_seed(42)

    # Pre-allocate diverse shapes to hammer async queue without host-side OOM
    pool_fixed = []
    for dtype in (torch.bfloat16, torch.float16):
        for layout in ("bhsd", "bshd"):
            for (B, Hq, Hkv, S) in ((2, 8, 8, 1024), (2, 8, 2, 1024), (2, 4, 2, 317)):
                sq = (B, Hq, S, 256) if layout == "bhsd" else (B, S, Hq, 256)
                sk = (B, Hkv, S, 256) if layout == "bhsd" else (B, S, Hkv, 256)
                pool_fixed.append((
                    layout, dtype,
                    torch.randn(sq, device=dev, dtype=dtype) * 0.5,
                    torch.randn(sk, device=dev, dtype=dtype) * 0.5,
                    torch.randn(sk, device=dev, dtype=dtype) * 0.5,
                    torch.randn(sq, device=dev, dtype=dtype) * 0.5,
                    torch.randn(sq, device=dev, dtype=dtype) * 0.5,
                    torch.randn((B, Hq, S), device=dev, dtype=torch.float32),
                ))

    cu = torch.tensor([0, 137, 393, 905, 1929], device=dev, dtype=torch.int32)
    pool_varlen = []
    for dtype in (torch.bfloat16, torch.float16):
        for (Hq, Hkv) in ((8, 8), (8, 2)):
            pool_varlen.append((
                dtype,
                torch.randn((1929, Hq, 256), device=dev, dtype=dtype) * 0.5,
                torch.randn((1929, Hkv, 256), device=dev, dtype=dtype) * 0.5,
                torch.randn((1929, Hkv, 256), device=dev, dtype=dtype) * 0.5,
                torch.randn((1929, Hq, 256), device=dev, dtype=dtype) * 0.5,
                torch.randn((1929, Hq, 256), device=dev, dtype=dtype) * 0.5,
                torch.randn((Hq, 1929), device=dev, dtype=torch.float32),
            ))

    t0 = time.perf_counter()
    for i in range(iters):
        causal = bool(i & 1)
        m = i % 3
        det = (m == 2)
        f32a = (m == 1)
        if i % 4 == 3:
            dtype, q, k, v, o, do, lse = pool_varlen[i % len(pool_varlen)]
            dq, dk, dv = fa.flash_attn_varlen_bwd_d256(
                q, k, v, o, do, lse, cu, cu, 1024, 1024,
                causal=causal, deterministic=det, exact_fp32_atomic=f32a,
            )
        else:
            layout, dtype, q, k, v, o, do, lse = pool_fixed[i % len(pool_fixed)]
            dq, dk, dv = fa.flash_attn_bwd_d256(
                q, k, v, o, do, lse,
                causal=causal, deterministic=det, exact_fp32_atomic=f32a, layout=layout,
            )
        if (i + 1) % 50 == 0:
            torch.musa.synchronize()
            assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()
            print(f"  stress {i + 1}/{iters} ok ({time.perf_counter() - t0:.2f}s)", flush=True)
    torch.musa.synchronize()
    print(f"PASS ASYNC STRESS {iters}/{iters} in {time.perf_counter() - t0:.2f}s (ZERO HANG, ZERO NaN)!", flush=True)


def run_memcheck():
    """Exercise every production template instantiation concisely for mt-compute-sanitizer."""
    fa.warmup_compile()
    dev = torch.device("musa")
    torch.manual_seed(7)

    cnt = 0
    # 1. Fixed BHSD + BSHD: aligned (256) & unaligned (137), causal & nc, pk1/f32/det, BF16 & FP16, MHA & GQA
    for dtype in (torch.bfloat16, torch.float16):
        for layout in ("bhsd", "bshd"):
            for (S, Hq, Hkv) in ((256, 4, 4), (137, 4, 2)):
                sq = (2, Hq, S, 256) if layout == "bhsd" else (2, S, Hq, 256)
                sk = (2, Hkv, S, 256) if layout == "bhsd" else (2, S, Hkv, 256)
                q = torch.randn(sq, device=dev, dtype=dtype) * 0.5
                k = torch.randn(sk, device=dev, dtype=dtype) * 0.5
                v = torch.randn(sk, device=dev, dtype=dtype) * 0.5
                o = torch.randn(sq, device=dev, dtype=dtype) * 0.5
                do = torch.randn(sq, device=dev, dtype=dtype) * 0.5
                lse = torch.randn((2, Hq, S), device=dev, dtype=torch.float32)
                for causal in (False, True):
                    for det, f32a in ((False, False), (False, True), (True, False)):
                        fa.flash_attn_bwd_d256(
                            q, k, v, o, do, lse,
                            causal=causal, deterministic=det, exact_fp32_atomic=f32a, layout=layout,
                        )
                        cnt += 1

    # 2. Varlen: mixed + empty seq, MHA & GQA, causal & nc, pk1/f32/det, BF16 & FP16
    cu_q = torch.tensor([0, 37, 37, 174, 430], device=dev, dtype=torch.int32)
    cu_k = torch.tensor([0, 37, 50, 187, 443], device=dev, dtype=torch.int32)
    for dtype in (torch.bfloat16, torch.float16):
        for (Hq, Hkv) in ((4, 4), (4, 2)):
            q = torch.randn((430, Hq, 256), device=dev, dtype=dtype) * 0.5
            k = torch.randn((443, Hkv, 256), device=dev, dtype=dtype) * 0.5
            v = torch.randn((443, Hkv, 256), device=dev, dtype=dtype) * 0.5
            o = torch.randn((430, Hq, 256), device=dev, dtype=dtype) * 0.5
            do = torch.randn((430, Hq, 256), device=dev, dtype=dtype) * 0.5
            lse = torch.randn((Hq, 430), device=dev, dtype=torch.float32)
            for causal in (False, True):
                for det, f32a in ((False, False), (False, True), (True, False)):
                    fa.flash_attn_varlen_bwd_d256(
                        q, k, v, o, do, lse, cu_q, cu_k, 256, 256,
                        causal=causal, deterministic=det, exact_fp32_atomic=f32a,
                    )
                    cnt += 1
    torch.musa.synchronize()
    print(f"MEMCHECK WORKLOAD COMPLETE ({cnt} launches across all fixed BHSD/BSHD & Varlen instantiations)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify", "stress", "memcheck"], default="verify")
    ap.add_argument("--iters", type=int, default=250)
    args = ap.parse_args()
    if args.mode == "verify":
        run_verify()
    elif args.mode == "stress":
        run_stress(args.iters)
    else:
        run_memcheck()


if __name__ == "__main__":
    main()
