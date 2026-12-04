"""Summarize device kernel timings from a torch profiler trace."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import runpy
import sys
import tempfile


def _summarize(events: list[dict], activities: list[str]) -> dict:
    durations = defaultdict(list)
    eager = defaultdict(list)
    graph_replays = 0
    p2p_copies = 0
    copy_calls = 0
    peer_launches = 0
    eager_launches = set()
    for event in events:
        name = event.get("name", "").lower()
        category = event.get("cat", "")
        if category.endswith("_runtime") or category.endswith("_driver"):
            if "graphlaunch" in name:
                graph_replays += 1
            elif "launchkernel" in name and (corr := event.get("args", {}).get("correlation")) is not None:
                eager_launches.add(corr)
            elif "memcpypeer" in name:
                peer_launches += 1
        elif category == "cpu_op" and name == "aten::copy_":
            copy_calls += 1

    for event in events:
        name = event.get("name", "")
        category = event.get("cat")
        if category == "kernel":
            elapsed = event.get("dur", 0)
            durations[name].append(elapsed)
            if not graph_replays or event.get("args", {}).get("correlation") in eager_launches:
                eager[name].append(elapsed)
        elif category == "gpu_memcpy" and any(label in name.lower() for label in ("ptop", "p2p", "peer")):
            p2p_copies += 1

    total_us = sum(sum(samples) for samples in durations.values())
    rows = [{
        "kernel": name,
        "calls": len(samples),
        "total_gpu_ms": sum(samples) / 1000,
        "mean_gpu_us": sum(samples) / len(samples),
        "gpu_percent": 100 * sum(samples) / total_us if total_us else 0,
    } for name, samples in durations.items()]
    rows.sort(key=lambda row: row["total_gpu_ms"], reverse=True)
    findings = []

    def flag(name, evidence, action):
        findings.append({"name": name, "evidence": evidence, "action": action})

    short_kernels = [name for name, samples in eager.items() if len(samples) >= 100 and sum(samples) / len(samples) < 10]
    if short_kernels:
        flag("Eager Launch Cliff", short_kernels,
             "Set S5000_OPT_ENABLE=1 and VLLM_MUSA_AUTO_GRAPH_BUDGET=1, clear S5000_OPT_DISABLE_GRAPH_BUDGET, and use graph capture. "
             "Measured S5000 launch overhead is 16.04 µs eager and 1.94 µs with graphs.")

    names = {name: name.lower() for name in durations}
    silu = [name for name, lower in names.items()
            if any(op in lower for op in ("silu_and_mul_per_block_quant", "silu_and_mul_per_token_group_fp8_quant"))
            and "s5000" not in lower and "moe_fusion" not in lower]
    if silu:
        flag("SwiGLU quantization fallback", silu,
             "Set S5000_OPT_ENABLE=1 and clear S5000_OPT_DISABLE_MOE and S5000_OPT_DISABLE_DEEPGEMM_FUSION.")
    rms = [name for name, lower in names.items()
           if ("rms_norm" in lower or "rmsnorm" in lower)
           and "fp8" not in lower and "quant" not in lower]
    quant = [name for name, lower in names.items() if "per_token_group_quant" in lower]
    if rms and quant:
        flag("Possible unfused RMSNorm and FP8 quantization", rms + quant,
             "Set S5000_OPT_ENABLE=1, clear S5000_OPT_DISABLE_DEEPGEMM_FUSION and S5000_OPT_DISABLE_POSTGRAD_FUSION, "
             "and enable pass_config.fuse_norm_quant.")
    if p2p_copies or peer_launches:
        flag("Possible serialized P2P copies",
             [f"{p2p_copies} peer or device-to-device transfers, {peer_launches} peer-copy launches, {copy_calls} aten::copy_ calls"],
             "Check the streams for overlap and use MCCL collectives for collective traffic. For CPU↔GPU KV transfers, "
             "set S5000_OPT_ENABLE=1 and clear S5000_OPT_DISABLE_KVIO.")
    return {
        "activities": activities, "total_gpu_ms": total_us / 1000,
        "graph_replays": graph_replays, "kernels": rows, "findings": findings,
    }


def profile_callable(fn, *args, **kwargs) -> dict:
    """Run the callable once in this process and return its kernel profile."""
    import torch

    try:
        import torch_musa  # noqa: F401
    except ImportError:
        pass
    profiler = torch.profiler
    activity = profiler.ProfilerActivity
    supported = profiler.supported_activities()
    activities = [activity.CPU]
    musa = getattr(torch, "musa", None)
    if musa is not None and musa.is_available():
        candidates = (getattr(activity, "PrivateUse1", None), getattr(activity, "MUSA", None), activity.CUDA)
        device = musa
    elif torch.cuda.is_available():
        candidates = (activity.CUDA,)
        device = torch.cuda
    else:
        candidates = ()
        device = None
    for candidate in candidates:
        if candidate in supported:
            activities.append(candidate)
            break

    with profiler.profile(activities=activities) as captured:
        fn(*args, **kwargs)
        if device is not None and len(activities) > 1:
            device.synchronize()

    with tempfile.TemporaryDirectory() as temp:
        trace = Path(temp) / "trace.json"
        captured.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    return _summarize(events, [a.name for a in activities])


def profile_script(script: str, args: list[str]) -> dict:
    """Profile a Python file with its own argv and import path."""
    path = Path(script).resolve(strict=True)
    saved_argv, saved_path = sys.argv, sys.path
    sys.argv = [script, *args]
    sys.path = [str(path.parent), *saved_path]
    try:
        def run():
            try:
                runpy.run_path(str(path), run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise
        return profile_callable(run)
    finally:
        sys.argv, sys.path = saved_argv, saved_path


def format_profile(report: dict, top: int = 20) -> str:
    lines = [f"GPU kernel time {report['total_gpu_ms']:.3f} ms ({', '.join(report['activities'])})"]
    if report["kernels"]:
        lines.append(f"{'Calls':>8} {'GPU ms':>11} {'Mean µs':>11} {'GPU %':>8}  Kernel")
        for row in report["kernels"][:top]:
            lines.append(f"{row['calls']:8d} {row['total_gpu_ms']:11.3f} {row['mean_gpu_us']:11.3f} "
                         f"{row['gpu_percent']:8.2f}  {row['kernel']}")
    else:
        lines.append("No device kernels captured in this process.")
    for finding in report["findings"]:
        lines.extend(["", finding["name"], *(f"  {item}" for item in finding["evidence"]), f"  {finding['action']}"])
    return "\n".join(lines)
