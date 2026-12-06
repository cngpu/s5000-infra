#!/usr/bin/env python3
"""Standalone PyTorch Autograd E2E (Forward + Backward) benchmark for bsa_mp31."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch_musa  # noqa: F401

_THIS_DIR = Path(__file__).resolve().parents[2]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from kernels.bsa_mp31 import BSA, fine_attention_bsa_mp31  # noqa: E402


def bench_generic_bsa():
    dev = torch.device("musa:0")
    print("=== 1. Standalone Generic BSA Autograd E2E (H=24, D=128) ===", flush=True)
    cases = [
        ("S16384_dense_128x64", 16384, (128, 64), 256),
        ("S43776_k96_128x64",   43776, (128, 64), 96),
        ("S43776_k48_128x64",   43776, (128, 64), 48),
        ("S84736_k64_128x64",   84736, (128, 64), 64),
        ("S43776_k24_128x128",  43776, (128, 128), 24),
        ("S43776_k48_64x64",    43776, (64, 64), 48),
    ]
    for label, S, bs, k_sel in cases:
        bm, bn = bs if isinstance(bs, tuple) else (bs, bs)
        B, H = 1, 24
        N_q, N_kv = S // bm, S // bn
        k_eff = min(k_sel, N_kv)
        torch.manual_seed(0)
        q = torch.randn(B, H, S, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn_like(q, requires_grad=True)
        q2k = (
            torch.rand(B, H, N_q, N_kv, device=dev)
            .topk(k_eff, dim=-1)
            .indices.sort(dim=-1)
            .values.to(torch.int32)
            .contiguous()
        )
        dout = torch.randn_like(q)
        nnz = B * H * N_q * k_eff
        fwd_flops = 4.0 * bm * bn * 128 * nnz
        bwd_flops = 10.0 * bm * bn * 128 * nnz

        for _ in range(3):
            q.grad = k.grad = v.grad = None
            out = BSA(q, k, v, q2k_block_index=q2k, block_size=(bm, bn))
            out.backward(dout)
        torch.musa.synchronize()

        e0, e1, e2 = [torch.musa.Event(enable_timing=True) for _ in range(3)]
        f_list, b_list = [], []
        for _ in range(10):
            q.grad = k.grad = v.grad = None
            e0.record()
            out = BSA(q, k, v, q2k_block_index=q2k, block_size=(bm, bn))
            e1.record()
            out.backward(dout)
            e2.record()
            torch.musa.synchronize()
            f_list.append(e0.elapsed_time(e1))
            b_list.append(e1.elapsed_time(e2))

        f_ms = sorted(f_list)[len(f_list) // 2]
        b_ms = sorted(b_list)[len(b_list) // 2]
        f_tf = (fwd_flops / 1e12) / (f_ms / 1e3)
        b_tf = (bwd_flops / 1e12) / (b_ms / 1e3)
        print(
            f"  {label:22s} | FWD={f_ms:6.2f} ms ({f_tf:5.1f} TF, {f_tf/5.0:4.1f}%@500T) | "
            f"BWD={b_ms:6.2f} ms ({b_tf:5.1f} TF, {b_tf/5.0:4.1f}%@500T)",
            flush=True,
        )


def bench_direct64_fine():
    dev = torch.device("musa:0")
    print("\n=== 2. Direct64 (64, 64) 5D Cube-Major Fine Attention E2E ===", flush=True)
    for label, n_mem, n_tgt in [("S52992 (N=828)", 785, 43), ("S102144 (N=1596)", 1553, 43)]:
        B, H, D = 1, 24, 128
        N = n_mem + n_tgt
        torch.manual_seed(42)
        q = torch.randn(B, H, N, 64, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn_like(q, requires_grad=True)
        valid = torch.ones(B, N, 64, device=dev, dtype=torch.bool)
        bt = torch.zeros(B, N, device=dev, dtype=torch.int64)
        bt[:, n_mem:] = 1
        sel = torch.zeros(B, H, N, N, device=dev, dtype=torch.bool)
        sel.scatter_(-1, torch.rand(B, H, N, n_mem, device=dev).topk(32, dim=-1).indices, True)
        sel[:, :, n_mem:, n_mem:] = True
        dout = torch.randn_like(q)

        for _ in range(3):
            q.grad = k.grad = v.grad = None
            out = fine_attention_bsa_mp31(q, k, v, valid, bt, sel)
            out.backward(dout)
        torch.musa.synchronize()

        e0, e1, e2 = [torch.musa.Event(enable_timing=True) for _ in range(3)]
        fl, bl = [], []
        for _ in range(8):
            q.grad = k.grad = v.grad = None
            e0.record()
            out = fine_attention_bsa_mp31(q, k, v, valid, bt, sel)
            e1.record()
            out.backward(dout)
            e2.record()
            torch.musa.synchronize()
            fl.append(e0.elapsed_time(e1))
            bl.append(e1.elapsed_time(e2))

        f_ms = sorted(fl)[len(fl) // 2]
        b_ms = sorted(bl)[len(bl) // 2]
        print(f"  {label:22s} | FWD={f_ms:6.2f} ms | BWD={b_ms:6.2f} ms | Total={f_ms+b_ms:6.2f} ms", flush=True)


if __name__ == "__main__":
    bench_generic_bsa()
    bench_direct64_fine()
