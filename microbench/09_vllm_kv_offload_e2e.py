"""Live S5000 vLLM-MUSA OffloadingConnector End-to-End Benchmark (Stock vs musa_kvcacheio).

Forces genuine GPU->CPU KV cache eviction and CPU->GPU KV restoration on real 32GB
Qwen3-30B-A3B-FP8 weights (48 layers, block_size=64, 1.5 MB/block/rank, ~372 MB per 16K doc/rank)
by capping GPU KV blocks to 360 (~23K tokens) while rotating 3 distinct ~15.8K-token documents
through a 32 GiB pinned Host RAM tier via vLLM V1 OffloadingConnector.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

def make_long_doc(doc_id: int, target_repeats: int = 300) -> str:
    base = (
        f"[Archive {doc_id}] Systems report on MTT S5000 MoE inference with "
        f"hierarchical host-memory KV cache offloading over PCIe Gen5 x16, "
        f"full-mesh MTLink MT2 interconnect, and double-buffered DMA pipelines. "
    )
    return f"=== DOCUMENT #{doc_id} ===\n" + (base * target_repeats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--model",
        default=os.environ.get("S5000_MODEL_PATH", "/workspace/models/Qwen3-30B-A3B-FP8"),
    )
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--ep", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-num-seqs", type=int, help="Defaults to 16 for TP=1 and 128 for TP>1")
    parser.add_argument("--cpu-gb", type=int, default=32)
    parser.add_argument(
        "--num-kv-blocks",
        type=int,
        default=360,
        help="360 blocks * 64 tok/block = 23,040 tok GPU KV capacity -> forces 100% eviction of 16K docs",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.tp < 1 or (args.max_num_seqs is not None and args.max_num_seqs < 1):
        parser.error("--tp and --max-num-seqs must be positive")
    ep = args.ep if args.ep is not None else args.tp > 1
    max_num_seqs = args.max_num_seqs or (16 if args.tp == 1 else 128)

    import numpy as np
    import torch
    import torch_musa  # noqa: F401
    from vllm import LLM, SamplingParams
    from vllm.config import CompilationConfig, CUDAGraphMode, KVTransferConfig

    s5000_opt_enabled = os.environ.get("S5000_OPT_ENABLE") == "1"
    print(f"=== [{args.tag}] Live {args.tp}xS5000 vLLM OffloadingConnector E2E | S5000_OPT_ENABLE={s5000_opt_enabled} ===")

    kv_cfg = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": args.cpu_gb * (1024 ** 3),
            "eviction_policy": "lru",
        },
    )
    comp_cfg = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        cudagraph_capture_sizes=[size for size in (1, 2, 4, 8, 16) if size <= max_num_seqs],
        pass_config={
            "fuse_norm_quant": True,
            "fuse_act_quant": True,
            "fuse_allreduce_rms": args.tp > 1,
        },
    )

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        enable_expert_parallel=ep,
        max_num_seqs=max_num_seqs,
        max_model_len=16384,
        num_gpu_blocks_override=args.num_kv_blocks,
        enable_prefix_caching=True,
        kv_transfer_config=kv_cfg,
        trust_remote_code=True,
        compilation_config=comp_cfg,
    )
    init_s = time.perf_counter() - t0
    print(f"[{args.tag}] Engine ready in {init_s:.1f}s (GPU KV blocks={args.num_kv_blocks}, CPU offload={args.cpu_gb} GiB)")

    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1)
    sp_gen = SamplingParams(temperature=0.0, max_tokens=16)

    # Warmup BOTH cold 16K prefill shape and prefix-hit continuation shape so zero JIT noise affects timing
    warm_doc = make_long_doc(999, target_repeats=300)
    llm.generate([warm_doc + "\nQuestion: Warmup cold prefill."], sp_ttft)
    llm.generate([warm_doc + "\nFollow-up: Warmup prefix continuation."], sp_ttft)

    docs = [make_long_doc(i, target_repeats=300) for i in range(3)]

    cold_ttft_ms = []
    doc_lens = []
    for i, doc in enumerate(docs):
        q = doc + f"\nQuestion: Summarize archive #{i} in one sentence."
        torch.musa.synchronize()
        ts = time.perf_counter()
        out = llm.generate([q], sp_ttft)[0]
        torch.musa.synchronize()
        dt_ms = (time.perf_counter() - ts) * 1000.0
        n_in = len(out.prompt_token_ids)
        cold_ttft_ms.append(round(dt_ms, 2))
        doc_lens.append(n_in)
        print(f"  [Cold Prefill + Offload Doc {i}] in={n_in} tok | TTFT={dt_ms:6.1f} ms")

    restore_ttft_ms = []
    for round_idx in range(2):
        for i in [0, 1, 2]:
            q = docs[i] + f"\nRound {round_idx} question: Which GPU and interconnect are described in archive #{i}?"
            torch.musa.synchronize()
            ts = time.perf_counter()
            out = llm.generate([q], sp_ttft)[0]
            torch.musa.synchronize()
            dt_ms = (time.perf_counter() - ts) * 1000.0
            restore_ttft_ms.append(round(dt_ms, 2))
            print(f"  [Round {round_idx} CPU->GPU Restore Doc {i}] in={len(out.prompt_token_ids)} tok | TTFT={dt_ms:6.1f} ms")

    gen_out = llm.generate(
        [docs[0] + "\nAnswer briefly: what interconnect is mentioned in Document #0?"],
        sp_gen,
    )[0].outputs[0].text
    print(f"  [Sanity Gen after CPU->GPU restore]: {gen_out!r}")

    avg_cold = float(np.mean(cold_ttft_ms))
    avg_restore = float(np.mean(restore_ttft_ms))
    speedup = avg_cold / avg_restore if avg_restore > 0 else 0.0
    print(
        f"[{args.tag}] Summary: avg_cold_TTFT={avg_cold:.1f}ms | "
        f"avg_evicted_CPU_restore_TTFT={avg_restore:.1f}ms | TTFT_speedup={speedup:.2f}x"
    )

    res = {
        "tag": args.tag,
        "s5000_opt_enabled": s5000_opt_enabled,
        "init_s": round(init_s, 2),
        "num_gpu_blocks": args.num_kv_blocks,
        "cpu_gb": args.cpu_gb,
        "tp": args.tp,
        "ep": ep,
        "max_num_seqs": max_num_seqs,
        "doc_token_lens": doc_lens,
        "cold_ttft_ms": cold_ttft_ms,
        "restore_ttft_ms": restore_ttft_ms,
        "avg_cold_ttft_ms": round(avg_cold, 2),
        "avg_restore_ttft_ms": round(avg_restore, 2),
        "ttft_speedup_vs_cold": round(speedup, 2),
        "sanity_gen": gen_out,
    }
    out_path = args.out or str(Path(__file__).resolve().parents[1] / f"results/09_kv_offload_{args.tag}.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
