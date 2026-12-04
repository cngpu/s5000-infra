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
    from vllm.config import ProfilerConfig

    prof_dir = str(Path(__file__).resolve().parents[1] / f"results/vllm_qwen3_tp{args.tp}_profile")
    model_path = os.environ.get("S5000_MODEL_PATH", "/tmp/test_qwen3_meta")
    print(f"=== Initializing vLLM-MUSA (Qwen3-30B-A3B-FP8, TP={args.tp}, EP={ep}, load_format=dummy) ===")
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
        profiler_config=ProfilerConfig(profiler="torch", torch_profiler_dir=prof_dir),
    )
    print(f"Init done in {time.perf_counter()-t0:.1f}s")

    # Warmup
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    llm.generate(["Hello world " * 64], sp)

    prompt = "The architecture of modern GPUs involves tensor cores and memory hierarchy. " * 40
    results = []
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
        print(f"  [BS={bs:2d}] in={in_toks:5d}, out={out_toks:4d}, total={dt:.3f}s | out_tps={tps:7.1f} tok/s | approx_step={tpot_ms:6.2f} ms/tok")
        results.append({"bs": bs, "in_toks": in_toks, "out_toks": out_toks, "total_s": round(dt, 4), "out_tps": round(tps, 2), "approx_step_ms": round(tpot_ms, 2)})

    # Profile BS=1 and BS=32
    print("=== Profiling BS=32 with MUPTI ===")
    llm.start_profile()
    prompts = [f"{prompt} Request {i:04d}." for i in range(32)]
    llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True))
    llm.stop_profile()

    suffix = "" if args.tp == 8 else f"_tp{args.tp}"
    with open(str(Path(__file__).resolve().parents[1] / f"results/04_vllm_qwen3_baseline{suffix}.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Saved baseline results!")

if __name__ == "__main__":
    main()
