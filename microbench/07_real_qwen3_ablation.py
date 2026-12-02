from pathlib import Path
import os
import argparse, json, os, time
import torch, torch_musa
from vllm import LLM, SamplingParams
from vllm.config import CompilationConfig, CUDAGraphMode

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--fuse-ar-rms", action="store_true")
    parser.add_argument("--full-decode-only", action="store_true")
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--ep", action="store_true", default=True)
    parser.add_argument("--no-ep", dest="ep", action="store_false")
    args = parser.parse_args()

    model_path = os.environ.get("S5000_MODEL_PATH", "/workspace/models/Qwen3-30B-A3B-FP8")
    capture_sizes = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256, 512]
    cg_mode = CUDAGraphMode.FULL_DECODE_ONLY if args.full_decode_only else CUDAGraphMode.FULL_AND_PIECEWISE

    comp_cfg = CompilationConfig(
        cudagraph_mode=cg_mode,
        cudagraph_capture_sizes=capture_sizes,
        pass_config={
            "fuse_norm_quant": True,
            "fuse_act_quant": True,
            "fuse_allreduce_rms": args.fuse_ar_rms,
        },
    )

    print(f"=== [{args.tag}] Real Qwen3-30B-A3B-FP8 | TP={args.tp} EP={args.ep} | cg_mode={cg_mode.name} | fuse_ar_rms={args.fuse_ar_rms} ===")
    t0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        tensor_parallel_size=args.tp,
        enable_expert_parallel=args.ep,
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
        compilation_config=comp_cfg,
    )
    init_s = time.perf_counter() - t0
    print(f"[{args.tag}] Init done in {init_s:.1f}s")

    # Sanity / correctness check with deterministic greedy prompt
    sanity_prompt = "Explain in 3 concise bullet points why GPU memory bandwidth limits LLM decode speed:"
    sanity_out = llm.generate([sanity_prompt], SamplingParams(temperature=0.0, max_tokens=64))
    sanity_text = sanity_out[0].outputs[0].text
    sanity_ids = list(sanity_out[0].outputs[0].token_ids)
    print(f"[{args.tag}] Sanity output (first 160 chars): {sanity_text[:160]!r}")

    # Warmup
    llm.generate(["Warmup prompt " * 32] * 8, SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True))

    base_prompt = (
        "You are a systems architect designing high-throughput inference infrastructure for "
        "large Mixture-of-Experts language models on modern GPU clusters with high-bandwidth interconnects. "
    ) * 20  # ~420 tokens

    results = {
        "tag": args.tag,
        "tp": args.tp,
        "ep": args.ep,
        "cg_mode": cg_mode.name,
        "fuse_ar_rms": args.fuse_ar_rms,
        "init_s": round(init_s, 2),
        "sanity_ids": sanity_ids,
        "sanity_text": sanity_text,
        "benchmarks": [],
    }

    for bs in [1, 8, 32, 64, 128]:
        prompts = [f"[Req {i}] " + base_prompt for i in range(bs)]
        sp = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
        torch.musa.synchronize()
        ts = time.perf_counter()
        outs = llm.generate(prompts, sp)
        torch.musa.synchronize()
        dt = time.perf_counter() - ts
        in_toks = sum(len(o.prompt_token_ids) for o in outs)
        out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        out_tps = out_toks / dt
        total_tps = (in_toks + out_toks) / dt
        step_ms = (dt / 128.0) * 1000.0
        print(f"  [{args.tag} BS={bs:3d}] in={in_toks:6d}, out={out_toks:5d}, dt={dt:6.3f}s | out_tps={out_tps:7.1f} tok/s | step={step_ms:6.2f} ms/tok")
        results["benchmarks"].append({
            "bs": bs, "in_toks": in_toks, "out_toks": out_toks,
            "total_s": round(dt, 4), "out_tps": round(out_tps, 2),
            "total_tps": round(total_tps, 2), "approx_step_ms": round(step_ms, 2),
        })

    out_file = str(Path(__file__).resolve().parents[1] / f"results/07_{args.tag}.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_file}")

if __name__ == "__main__":
    main()
