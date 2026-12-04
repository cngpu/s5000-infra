#!/usr/bin/env python3
"""Measure training kernels, stand-alone VMM, or a live TP=1 vLLM sleep cycle."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def _time(fn, iterations, warmup=3):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    samples = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        torch.musa.synchronize()
        samples.append((time.perf_counter() - start) * 1000 / iterations)
    return statistics.median(samples)


def _compare(eager, native, inputs, iterations):
    outputs = eager(*inputs)
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    dy = tuple(torch.randn_like(y) for y in outputs)

    def step(fn):
        values = fn(*inputs)
        if isinstance(values, torch.Tensor):
            values = (values,)
        return *values, *torch.autograd.grad(values, inputs, dy)

    ref, got = step(eager), step(native)
    errors = [(a.float() - b.float()).abs().max().item() for a, b in zip(ref, got)]
    timings = {name: _time(lambda: step(op), iterations)
               for name, op in (("eager", eager), ("native", native))}
    return {
        "eager_ms": timings["eager"],
        "native_ms": timings["native"],
        "speedup": timings["eager"] / timings["native"],
        "max_abs_vs_eager_outputs_then_gradients": errors,
        "bitwise_equal_to_eager": all(torch.equal(a, b) for a, b in zip(ref, got)),
    }


def _grouped_candidates(x, w, counts, iterations):
    lengths = torch.tensor(counts, device=x.device, dtype=torch.int32)
    offsets = lengths.cumsum(0, dtype=torch.int32)
    dy = torch.randn(x.shape[0], w.shape[1], device=x.device, dtype=x.dtype)
    x_parts, dy_parts = x.split(counts), dy.split(counts)
    serial = {
        "fwd": lambda: torch.cat([t @ wi.T for t, wi in zip(x_parts, w)]),
        "dgrad": lambda: torch.cat([g @ wi for g, wi in zip(dy_parts, w)]),
        "wgrad": lambda: torch.stack([g.T @ t for g, t in zip(dy_parts, x_parts)]),
    }
    grouped = {
        "fwd": lambda: torch._grouped_mm(x, w.mT, offs=offsets),
        "dgrad": lambda: torch._grouped_mm(dy, w, offs=offsets),
        "wgrad": lambda: torch._grouped_mm(dy.T, x, offs=offsets),
    }
    candidates = {"per_expert": serial, "torch_grouped_mm": grouped}
    try:
        from mate import gemm
    except ModuleNotFoundError:
        gemm = None
    if gemm is not None:
        candidates["mate_mubin"] = {
            "fwd": lambda: gemm.ragged_m_moe_gemm_16bit(
                x, w, lengths, x.new_empty((x.shape[0], w.shape[1])),
                gemm_mode="per_expert", backend="mubin",
            ),
            "dgrad": lambda: gemm.ragged_m_moe_gemm_16bit(
                dy, w, lengths, torch.empty_like(x),
                gemm_mode="per_expert", major_b_mode="N", backend="mubin",
            ),
            "wgrad": lambda: gemm.ragged_k_moe_gemm_16bit(dy, x, lengths, torch.zeros_like(w)),
        }
    results = {}
    with torch.no_grad():
        for candidate, operations in candidates.items():
            results[candidate] = {}
            for name, op in operations.items():
                ref = serial[name]()
                try:
                    out = op()
                    elapsed = _time(op, iterations)
                except (RuntimeError, ValueError) as exc:
                    if candidate != "mate_mubin":
                        raise
                    results[candidate][name] = {"error": str(exc)}
                    continue
                results[candidate][name] = {
                    "ms": elapsed,
                    "bitwise_equal": torch.equal(ref, out),
                    "max_abs": (ref.float() - out.float()).abs().max().item(),
                }
    return results


def train(device, iterations):
    from kernels.train_ops import fused_swiglu, fused_vision_rope_3d, musa_group_gemm
    from kernels.train_ops.ops import _eager_rope

    def rand(shape, dtype, grad=True):
        return torch.randn(shape, device=device, dtype=dtype, requires_grad=grad)

    def silu_mul(g, u):
        return torch.nn.functional.silu(g) * u

    rows = {"swiglu": [], "vision_rope": [], "grouped_gemm": []}
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for shape in ((4096, 4096), (1025, 1537)):
            inputs = rand(shape, dtype), rand(shape, dtype)
            rows["swiglu"].append({
                "dtype": str(dtype), "shape": shape,
                **_compare(silu_mul, fused_swiglu, inputs, iterations),
            })

        for shape in ((4096, 16, 128), (2, 1025, 12, 64)):
            q = rand(shape, dtype)
            k = rand((*shape[:-2], shape[-2] // 2, shape[-1]), dtype)
            phase = rand((shape[-3], shape[-1]), torch.float32, False)
            cos, sin = phase.cos(), phase.sin()

            def eager_rope(a, b):
                return _eager_rope(a, cos, sin), _eager_rope(b, cos, sin)

            def native_rope(a, b):
                return fused_vision_rope_3d(a, b, cos, sin)

            rows["vision_rope"].append({
                "dtype": str(dtype), "q_shape": shape, "k_shape": tuple(k.shape),
                **_compare(eager_rope, native_rope, (q, k), iterations),
            })

    counts = (253, 127, 0, 300, 279, 100, 142, 821)
    dtype = torch.bfloat16
    for k, n in ((1024, 768), (2048, 1536)):
        x, w = rand((sum(counts), k), dtype), rand((len(counts), n, k), dtype)

        def serial(a, b):
            return torch.cat([t @ wi.T for t, wi in zip(a.split(counts), b)])

        def grouped(a, b):
            return musa_group_gemm(a, b, counts)

        rows["grouped_gemm"].append({
            "dtype": str(dtype), "input_shape": tuple(x.shape), "weight_shape": tuple(w.shape),
            "expert_counts": counts,
            **_compare(serial, grouped, (x, w), iterations),
            "primitives": _grouped_candidates(x, w, counts, iterations),
        })
    return rows


def _elapsed(fn):
    torch.musa.synchronize()
    start = time.perf_counter()
    fn()
    torch.musa.synchronize()
    return (time.perf_counter() - start) * 1000


def _vmm_cycle(sleep, wake):
    before = torch.musa.mem_get_info()[0]
    sleep_ms = _elapsed(sleep)
    sleeping = torch.musa.mem_get_info()[0]
    wake_ms = _elapsed(wake)
    awake = torch.musa.mem_get_info()[0]
    assert sleeping > before
    return {
        "sleep_ms": sleep_ms, "wake_ms": wake_ms, "freed_gib": (sleeping - before) / 2**30,
        "free_gib_before_sleep": before / 2**30, "free_gib_after_wake": awake / 2**30,
    }


def vmm(device, mib):
    from kernels.musa_vmm import CuMemAllocator

    allocator = CuMemAllocator.get_instance()
    n = mib * 1024**2 // 4
    with allocator.use_memory_pool("weights", device=device):
        x = torch.empty(n, dtype=torch.int32, device=device).fill_(23)
    with allocator.use_memory_pool("kv_cache", device=device):
        k = torch.empty_like(x).fill_(12)
    stream = torch.musa.Stream(device)
    graph = torch.musa.MUSAGraph()
    with torch.musa.stream(stream):
        y = 2 * x[:1048576] + k[:1048576]
    torch.musa.synchronize()
    with torch.musa.graph(graph, stream=stream):
        y = 2 * x[:1048576] + k[:1048576]
    graph.replay()
    expected = y.cpu().view(torch.uint8)

    def check():
        graph.replay()
        differences = torch.count_nonzero(expected != y.cpu().view(torch.uint8)).item()
        assert differences == 0 and (x.data_ptr(), k.data_ptr()) == addresses
        return differences

    addresses = x.data_ptr(), k.data_ptr()
    level1 = _vmm_cycle(lambda: allocator.sleep(("weights",)), allocator.wake_up)
    k.fill_(12)
    level1["graph_byte_differences"] = check()
    level2 = _vmm_cycle(lambda: allocator.sleep(()), allocator.wake_up)
    x.fill_(23)
    k.fill_(12)
    level2["graph_byte_differences"] = check()
    return {
        "weight_mib": mib, "kv_cache_mib": mib, "graph_output_bytes": expected.numel(),
        "graph_recaptures": 0, "level1": level1, "level2": level2,
    }


def live(model, level2):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from kernels.musa_vmm.vllm_sleep_patch import install_vllm_musa_sleep_mode
    from vllm import LLM, SamplingParams
    from vllm.compilation.counter import compilation_counter

    assert install_vllm_musa_sleep_mode()
    llm = LLM(
        model=model, enable_sleep_mode=True, tensor_parallel_size=1, max_model_len=256,
        max_num_seqs=2, gpu_memory_utilization=0.62, enable_prefix_caching=False,
        compilation_config={"cudagraph_capture_sizes": [1, 2]},
    )
    sampling = SamplingParams(temperature=0, max_tokens=12)
    prompt = "The capital of France is"

    def greedy():
        return llm.generate([prompt], sampling, use_tqdm=False)[0].outputs[0].token_ids

    before = greedy()
    captured = compilation_counter.num_cudagraph_captured
    assert captured > 0
    result = {
        "model": Path(model).name, "tensor_parallel_size": 1, "prompt": prompt,
        "token_ids_before": before, "graphs_before_sleep": captured,
    }
    result["level1"] = _vmm_cycle(lambda: llm.sleep(level=1), llm.wake_up)
    after = greedy()
    result["level1"].update(token_ids_after=after, greedy_tokens_equal=before == after,
                            graph_recaptures=compilation_counter.num_cudagraph_captured - captured)
    assert before == after and compilation_counter.num_cudagraph_captured == captured
    if level2:
        result["level2"] = _vmm_cycle(lambda: llm.sleep(level=2), llm.wake_up)
        result["level2"]["reload_weights_ms"] = _elapsed(lambda: llm.collective_rpc("reload_weights"))
        after = greedy()
        result["level2"].update(token_ids_after=after, greedy_tokens_equal=before == after,
                                graph_recaptures=compilation_counter.num_cudagraph_captured - captured)
        assert before == after and compilation_counter.num_cudagraph_captured == captured
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("train", "vmm", "live"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--mib", type=int, default=256)
    parser.add_argument("--model", default="/workspace/models/Qwen3-30B-A3B-FP8")
    parser.add_argument("--live-level-2", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.iterations < 1 or args.mib < 1:
        parser.error("--iterations and --mib must be positive")
    if args.section == "live" and (args.device != 0 or torch.musa.device_count() != 1):
        parser.error("live expects one visible MUSA device")
    torch.musa.set_device(args.device)
    torch.manual_seed(43)
    device = torch.device("musa", args.device)
    if args.section == "train":
        metrics = train(device, args.iterations)
    elif args.section == "vmm":
        metrics = vmm(device, args.mib)
    else:
        metrics = live(args.model, args.live_level_2)
    report = {
        "device": torch.musa.get_device_name(device), "torch": torch.__version__,
        "torch_musa": torch_musa.__version__, "visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"),
        "device_index": args.device, "metrics": metrics,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
