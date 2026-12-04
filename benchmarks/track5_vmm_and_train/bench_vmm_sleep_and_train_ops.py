#!/usr/bin/env python3
"""Measure training kernels, stand-alone VMM, or a live TP=1 vLLM sleep cycle."""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


class TrackCWorkerMetrics:
    def track_c_graph_captures(self):
        from vllm.compilation.counter import compilation_counter

        return compilation_counter.num_cudagraph_captured

    def track_c_pinned_bytes(self):
        return torch.musa.host_memory_stats()["allocated_bytes.current"]


def _time(fn, iterations, warmup=10):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    wall, gpu = [], []
    for _ in range(3):
        begin = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start = time.perf_counter()
        begin.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter() - start) * 1000 / iterations)
        gpu.append(begin.elapsed_time(end) / iterations)
    return {"wall_ms": statistics.median(wall), "musa_event_ms": statistics.median(gpu)}


def _compare(operations, inputs, iterations):
    def as_tuple(value):
        return (value,) if isinstance(value, torch.Tensor) else value

    eager = operations["eager"]
    dy = tuple(torch.randn_like(y) for y in as_tuple(eager(*inputs)))

    def step(fn):
        values = as_tuple(fn(*inputs))
        return *values, *torch.autograd.grad(values, inputs, dy)

    ref = step(eager)
    timings = {}
    for name, op in operations.items():
        try:
            got = step(op)
            timings[name] = {
                **_time(lambda: step(op), iterations),
                "max_abs_vs_eager_outputs_then_gradients": [
                    (a.float() - b.float()).abs().max().item() for a, b in zip(ref, got)
                ],
                "bitwise_equal_to_eager": all(torch.equal(a, b) for a, b in zip(ref, got)),
            }
        except (RuntimeError, NotImplementedError) as exc:
            if name in ("eager", "native"):
                raise
            timings[name] = {"error": str(exc)}
            if name == "veomni_mudnn":
                try:
                    timings[name]["forward_only"] = _time(lambda: op(*inputs), iterations)
                except (RuntimeError, NotImplementedError) as forward_exc:
                    timings[name]["forward_error"] = str(forward_exc)
    return timings


def _grouped_candidates(x, w, counts, iterations):
    lengths = torch.tensor(counts, device=x.device, dtype=torch.int32)
    offsets = lengths.cumsum(0, dtype=torch.int32)
    dy = torch.randn(x.shape[0], w.shape[1], device=x.device, dtype=x.dtype)
    x_parts, dy_parts = x.split(counts), dy.split(counts)
    x64, w64, dy64 = [t.detach().cpu().double() for t in (x, w, dy)]
    reference = {
        "fwd": torch.cat([t @ wi.T for t, wi in zip(x64.split(counts), w64)]),
        "dgrad": torch.cat([g @ wi for g, wi in zip(dy64.split(counts), w64)]),
        "wgrad": torch.stack([g.T @ t for g, t in zip(dy64.split(counts), x64.split(counts))]),
    }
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
                ref, out = serial[name](), op()
                error = (out.cpu().double() - reference[name]).abs()
                results[candidate][name] = {
                    **_time(op, iterations),
                    "bitwise_equal_to_per_expert": torch.equal(ref, out),
                    "max_abs_vs_fp64": error.max().item(),
                    "mean_abs_vs_fp64": error.mean().item(),
                }
    return results


def train(device, iterations):
    from kernels.train_ops import fused_swiglu, fused_vision_rope_3d, musa_group_gemm
    from kernels.train_ops.ops import _eager_rope

    try:
        from veomni.ops.kernels.rotary.musa import apply_rotary_pos_emb_vision_musa
    except ModuleNotFoundError:
        apply_rotary_pos_emb_vision_musa = None

    def rand(shape, dtype, grad=True):
        return torch.randn(shape, device=device, dtype=dtype, requires_grad=grad)

    def silu_mul(g, u):
        return torch.nn.functional.silu(g) * u

    def compiled(fn):
        return torch.compile(fn, fullgraph=True, dynamic=False)

    rows = {"swiglu": [], "vision_rope": [], "grouped_gemm": []}
    shapes = ((4096, 4096), (1025, 1537))
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for shape in shapes:
            inputs = rand(shape, dtype), rand(shape, dtype)
            print("SwiGLU", dtype, shape, flush=True)
            rows["swiglu"].append({
                "dtype": str(dtype), "shape": shape,
                "forward_backward": _compare({
                    "eager": silu_mul, "native": fused_swiglu, "torch_compile": compiled(silu_mul),
                }, inputs, iterations),
            })

        for shape in ((4096, 16, 128), (2, 1025, 12, 64)):
            q = rand(shape, dtype)
            k = rand((*shape[:-2], shape[-2] // 2, shape[-1]), dtype)
            phase = rand((shape[-3], shape[-1]), torch.float32, False)
            # HF phases duplicate both halves.
            phase = torch.cat((phase[..., :shape[-1] // 2],) * 2, dim=-1)
            cos, sin = phase.cos(), phase.sin()

            def eager_rope(a, b):
                return _eager_rope(a, cos, sin), _eager_rope(b, cos, sin)

            def native_rope(a, b):
                return fused_vision_rope_3d(a, b, cos, sin)

            operations = {"eager": eager_rope, "native": native_rope, "torch_compile": compiled(eager_rope)}
            if apply_rotary_pos_emb_vision_musa is not None:
                batch = shape[0] if len(shape) == 4 else 1
                cos_flat, sin_flat = cos.repeat(batch, 1), sin.repeat(batch, 1)

                def mudnn(a, b):
                    p, r = apply_rotary_pos_emb_vision_musa(
                        a.flatten(0, -3), b.flatten(0, -3), cos_flat, sin_flat
                    )
                    return p.reshape_as(a), r.reshape_as(b)

                operations["veomni_mudnn"] = mudnn
            print("Vision RoPE", dtype, shape, flush=True)
            rows["vision_rope"].append({
                "dtype": str(dtype), "q_shape": shape, "k_shape": tuple(k.shape),
                "forward_backward": _compare(operations, (q, k), iterations),
            })

    # Real Qwen3-VL / Qwen3.5-VL non-contiguous qkv.permute(1, 0, 2, 3).unbind(0) layout.
    qkv_nc = rand((4096, 3, 16, 128), torch.bfloat16)
    q_nc, k_nc, _ = qkv_nc.permute(1, 0, 2, 3).unbind(0)
    ph_nc = rand((4096, 64), torch.float32, False)
    ph_nc = torch.cat((ph_nc, ph_nc), dim=-1)
    cos_nc, sin_nc = ph_nc.cos(), ph_nc.sin()
    nc_ops = {
        "eager": lambda a, b: (_eager_rope(a, cos_nc, sin_nc), _eager_rope(b, cos_nc, sin_nc)),
        "native": lambda a, b: fused_vision_rope_3d(a, b, cos_nc, sin_nc),
    }
    if apply_rotary_pos_emb_vision_musa is not None:
        nc_ops["veomni_mudnn"] = lambda a, b: apply_rotary_pos_emb_vision_musa(a, b, cos_nc, sin_nc)
    print("Vision RoPE non-contiguous qkv.unbind bf16 (4096, 16, 128)", flush=True)
    rows["vision_rope"].append({
        "dtype": str(torch.bfloat16), "layout": "noncontiguous_qkv_unbind",
        "q_shape": tuple(q_nc.shape), "k_shape": tuple(k_nc.shape),
        "forward_backward": _compare(nc_ops, (q_nc, k_nc), iterations),
    })

    counts = (253, 127, 0, 300, 279, 100, 142, 821)
    device_counts = torch.tensor(counts, device=device, dtype=torch.int32)
    dtype = torch.bfloat16
    for k, n in ((1024, 768), (2048, 1536)):
        print("Grouped GEMM", dtype, k, n, flush=True)
        x, w = rand((sum(counts), k), dtype), rand((len(counts), n, k), dtype)

        def serial(a, b):
            return torch.cat([t @ wi.T for t, wi in zip(a.split(counts), b)])

        def grouped(a, b):
            return musa_group_gemm(a, b, device_counts)

        rows["grouped_gemm"].append({
            "dtype": str(dtype), "input_shape": tuple(x.shape), "weight_shape": tuple(w.shape),
            "expert_counts": counts, "expert_counts_on_device": True,
            "forward_backward": _compare({"eager": serial, "native": grouped}, (x, w), iterations),
            "primitives": _grouped_candidates(x, w, counts, iterations),
        })
    return {"warmup_iterations": 10, "iterations_per_round": iterations, "rounds": 3, **rows}


def _elapsed(fn):
    torch.musa.synchronize()
    start = time.perf_counter()
    fn()
    torch.musa.synchronize()
    return (time.perf_counter() - start) * 1000


def _vmm_cycle(sleep, wake, devices=None):
    def free():
        return [torch.musa.mem_get_info(device)[0] for device in devices]

    devices = devices or [torch.musa.current_device()]
    before = free()
    sleep_ms = _elapsed(sleep)
    sleeping = free()
    wake_ms = _elapsed(wake)
    awake = free()
    freed = [(after - prior) / 2**30 for prior, after in zip(before, sleeping)]
    assert all(size > 0 for size in freed)
    return {
        "sleep_ms": sleep_ms, "wake_ms": wake_ms, "freed_gib": sum(freed),
        "freed_gib_per_device": freed,
        "free_gib_before_sleep": sum(before) / 2**30, "free_gib_after_wake": sum(awake) / 2**30,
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


def live(model, level2, tp, disable_custom_all_reduce):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = str(int(tp > 1))
    if tp > 1:
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from kernels.musa_vmm.vllm_sleep_patch import install_vllm_musa_sleep_mode
    from vllm import LLM, SamplingParams

    assert install_vllm_musa_sleep_mode()
    benchmark_dir = str(Path(__file__).resolve().parent)
    if benchmark_dir not in sys.path:
        sys.path.insert(0, benchmark_dir)
    existing_pp = os.environ.get("PYTHONPATH", "")
    if benchmark_dir not in existing_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = (
            f"{benchmark_dir}{os.pathsep}{existing_pp}" if existing_pp else benchmark_dir
        )
    llm = LLM(
        model=model, enable_sleep_mode=True, tensor_parallel_size=tp, max_model_len=256,
        max_num_seqs=2, gpu_memory_utilization=0.62, enable_prefix_caching=False,
        compilation_config={"cudagraph_capture_sizes": [1, 2]},
        worker_extension_cls="bench_vmm_sleep_and_train_ops.TrackCWorkerMetrics",
        disable_custom_all_reduce=disable_custom_all_reduce,
    )
    sampling = SamplingParams(temperature=0, max_tokens=12)
    prompt = "The capital of France is"

    def greedy():
        return llm.generate([prompt], sampling, use_tqdm=False)[0].outputs[0].token_ids

    def check_cycle(level):
        pinned_before = llm.collective_rpc("track_c_pinned_bytes")
        cycle = _vmm_cycle(lambda: llm.sleep(level=level), llm.wake_up, list(range(tp)))
        cycle["pinned_host_bytes_before_sleep_per_worker"] = pinned_before
        cycle["pinned_host_bytes_after_wake_per_worker"] = llm.collective_rpc("track_c_pinned_bytes")
        if level == 2:
            cycle["reload_weights_ms"] = _elapsed(lambda: llm.collective_rpc("reload_weights"))
        after = greedy()
        captures_after = llm.collective_rpc("track_c_graph_captures")
        recaptures = [a - b for a, b in zip(captures_after, captured)]
        cycle.update(token_ids_after=after, greedy_tokens_equal=before == after,
                     graph_recaptures=sum(recaptures), graph_recaptures_per_worker=recaptures)
        assert before == after and captures_after == captured
        return cycle

    before = greedy()
    captured = llm.collective_rpc("track_c_graph_captures")
    assert len(captured) == tp and all(count > 0 for count in captured)
    result = {
        "model": Path(model).name, "tensor_parallel_size": tp, "prompt": prompt,
        "token_ids_before": before, "graphs_before_sleep_per_worker": captured,
        "multiprocessing": tp > 1, "disable_custom_all_reduce": disable_custom_all_reduce,
        "level1": check_cycle(1),
    }
    if level2:
        result["level2"] = check_cycle(2)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("train", "vmm", "live"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--mib", type=int, default=256)
    parser.add_argument("--model", default="/workspace/models/Qwen3-30B-A3B-FP8")
    parser.add_argument("--live-level-2", action="store_true")
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.iterations < 1 or args.mib < 1:
        parser.error("--iterations and --mib must be positive")
    if args.section == "live" and (args.device != 0 or torch.musa.device_count() != args.tp):
        parser.error("live expects exactly --tp visible MUSA devices starting at index 0")
    torch.musa.set_device(args.device)
    torch.manual_seed(43)
    device = torch.device("musa", args.device)
    if args.section == "train":
        metrics = train(device, args.iterations)
    elif args.section == "vmm":
        metrics = vmm(device, args.mib)
    else:
        metrics = live(args.model, args.live_level_2, args.tp, args.disable_custom_all_reduce)
    report = {
        "device": torch.musa.get_device_name(device), "torch": torch.__version__,
        "torch_musa": torch_musa.__version__, "visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"),
        "device_index": args.device, "metrics": metrics,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
