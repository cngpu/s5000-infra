import os
import time
from vllm import LLM, SamplingParams
from vllm.config import CompilationConfig, CUDAGraphMode

def main():
    t0 = time.perf_counter()
    llm = LLM(
        model=os.environ.get("S5000_MODEL_PATH", "/workspace/models/Qwen3-30B-A3B-FP8"),
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        all2all_backend="deepep_low_latency",
        max_model_len=2048,
        gpu_memory_utilization=0.80,
        trust_remote_code=True,
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[1, 8, 32, 64],
            pass_config={"fuse_norm_quant": True, "fuse_act_quant": True, "fuse_allreduce_rms": True},
        ),
    )
    print(f"[DeepEP LL + s5000_opt] Init OK in {time.perf_counter()-t0:.1f}s")
    outs = llm.generate(["Explain in one sentence why MT-DeepEP speeds up MoE decode:"], SamplingParams(temperature=0.0, max_tokens=48))
    print("[DeepEP LL + s5000_opt] Output:", repr(outs[0].outputs[0].text))

if __name__ == "__main__":
    main()
