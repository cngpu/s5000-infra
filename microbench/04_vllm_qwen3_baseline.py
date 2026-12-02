from pathlib import Path
import os, time, json
import torch, torch_musa
from vllm import LLM, SamplingParams

def main():
    os.environ["VLLM_TORCH_PROFILER_DIR"] = str(Path(__file__).resolve().parents[1] / "results/vllm_qwen3_tp8_profile")
    model_path = "/tmp/test_qwen3_meta"
    print("=== Initializing vLLM-MUSA (Qwen3-30B-A3B-FP8, TP=8, load_format=dummy) ===")
    t0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        load_format="dummy",
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        max_model_len=4096,
        gpu_memory_utilization=0.80,
        trust_remote_code=True,
    )
    print(f"Init done in {time.perf_counter()-t0:.1f}s")

    # Warmup
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    llm.generate(["Hello world " * 64], sp)

    results = []
    for bs in [1, 8, 32, 64]:
        prompts = ["The architecture of modern GPUs involves tensor cores and memory hierarchy. " * 40] * bs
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
    prompts = ["The architecture of modern GPUs involves tensor cores and memory hierarchy. " * 40] * 32
    llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True))
    llm.stop_profile()

    with open(str(Path(__file__).resolve().parents[1] / "results/04_vllm_qwen3_baseline.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Saved baseline results!")

if __name__ == "__main__":
    main()
