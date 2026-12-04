import argparse
from pathlib import Path
import os, time, json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--ep", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    if args.tp < 1:
        parser.error("--tp must be positive")
    ep = args.ep if args.ep is not None else args.tp > 1

    import torch, torch_musa
    from vllm import LLM, SamplingParams
    from vllm.config import CompilationConfig, ProfilerConfig

    model_path = os.environ.get("S5000_MODEL_PATH", "/tmp/test_qwen3_meta")
    prof_dir = str(Path(__file__).resolve().parents[1] / f"results/vllm_qwen3_tp{args.tp}_mupti")
    os.makedirs(prof_dir, exist_ok=True)

    # MUSA-aware graph budget: 48 layers x 12 piecewise + 12 full = 588 << 1900 cap!
    capture_sizes = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256, 512]
    fuse_ar_rms = args.tp > 1 and os.environ.get("S5000_FUSE_AR_RMS", "0") == "1"
    comp_cfg = CompilationConfig(
        cudagraph_capture_sizes=capture_sizes,
        pass_config={"fuse_norm_quant": True, "fuse_act_quant": True, "fuse_allreduce_rms": fuse_ar_rms},
    )
    prof_cfg = ProfilerConfig(
        profiler="torch",
        torch_profiler_dir=prof_dir,
    )

    print(f"=== Initializing Optimized vLLM-MUSA (TP={args.tp}, EP={ep}, capture_sizes={capture_sizes}, fuse_allreduce_rms={fuse_ar_rms}) ===")
    t0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        load_format="dummy",
        tensor_parallel_size=args.tp,
        enable_expert_parallel=ep,
        enable_prefix_caching=False,
        max_model_len=4096,
        gpu_memory_utilization=0.80,
        trust_remote_code=True,
        compilation_config=comp_cfg,
        profiler_config=prof_cfg,
    )
    init_s = time.perf_counter() - t0
    print(f"OPT Init done in {init_s:.1f}s (vs 832.8s baseline!)")

    # Warmup
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    llm.generate(["Hello world " * 64], sp)

    prompt = "The architecture of modern GPUs involves tensor cores and memory hierarchy. " * 40
    results = {"init_s": round(init_s, 2), "capture_sizes": capture_sizes, "benchmarks": []}
    for bs in [1, 8, 32, 64]:
        prompts = [f"{prompt} Request {i:04d}." for i in range(bs)]
        sp = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
        torch.musa.synchronize()
        t_s = time.perf_counter()
        outs = llm.generate(prompts, sp)
        torch.musa.synchronize()
        dt = time.perf_counter() - t_s
        in_toks = sum(len(o.prompt_token_ids) for o in outs)
        out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        tps = out_toks / dt
        tpot_ms = (dt / 64.0) * 1000.0
        print(f"  [OPT BS={bs:2d}] in={in_toks:5d}, out={out_toks:4d}, total={dt:.3f}s | out_tps={tps:7.1f} tok/s | approx_step={tpot_ms:6.2f} ms/tok")
        results["benchmarks"].append({"bs": bs, "in_toks": in_toks, "out_toks": out_toks, "total_s": round(dt, 4), "out_tps": round(tps, 2), "approx_step_ms": round(tpot_ms, 2)})

    # Capture MUPTI profile for BS=8 and BS=64 (short 8-token decode)
    print("=== Capturing MUPTI Profile (BS=8 & BS=64) ===")
    llm.start_profile(profile_prefix="bs8_opt")
    llm.generate([f"{prompt} Request {i:04d}." for i in range(8)], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True))
    llm.stop_profile()

    llm.start_profile(profile_prefix="bs64_opt")
    llm.generate([f"{prompt} Request {i:04d}." for i in range(64)], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True))
    llm.stop_profile()

    suffix = "" if args.tp == 8 else f"_tp{args.tp}"
    with open(str(Path(__file__).resolve().parents[1] / f"results/05_vllm_qwen3_opt{suffix}.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Saved optimized results & MUPTI traces!")

if __name__ == "__main__":
    main()
