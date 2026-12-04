#!/usr/bin/env python3
"""Measure Track B on S5000. Run each section separately on its assigned GPUs."""

from __future__ import annotations

import argparse
import ctypes as C
import json
import multiprocessing as mp
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path


def stats(samples, size):
    median = statistics.median(samples)
    return {
        "median_us": median * 1e6,
        "p95_us": sorted(samples)[int(0.95 * (len(samples) - 1))] * 1e6,
        "GB_per_s": size / median / 1e9,
        "samples": len(samples),
    }


def measure(fn, sync, repeats, size, *, verify=None):
    for _ in range(3):
        fn()
        if verify is not None:
            verify()
    sync()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - start)
        if verify is not None:
            verify()
    return stats(times, size)


def hicache_case(
    torch,
    module,
    *,
    mla,
    layers,
    rows,
    width,
    dtype,
    id_dtype,
    count,
    direction="d2d",
    page_first=False,
):
    device = "musa"
    planes = 1 if mla else 2
    generator = torch.Generator().manual_seed(5000)
    grids = [
        torch.randint(
            -120, 120, (rows, layers, width), dtype=torch.int16, generator=generator
        ).to(dtype)
        for _ in range(planes)
    ]

    def buffers(grids, where):
        views = [
            grid if page_first and where == "cpu" else grid.transpose(0, 1).contiguous()
            for grid in grids
        ]
        return [
            (view.pin_memory() if where == "cpu" else view.to(device)) for view in views
        ]

    sources = buffers(grids, "cpu" if direction == "h2d" else device)
    initial = [torch.full_like(grid, -1) for grid in grids]
    targets = buffers(initial, "cpu" if direction == "d2h" else device)
    source_rows = [
        [
            x[:, l] if page_first and x.device.type == "cpu" else x[l]
            for l in range(layers)
        ]
        for x in sources
    ]
    target_rows = [
        [
            x[:, l] if page_first and x.device.type == "cpu" else x[l]
            for l in range(layers)
        ]
        for x in targets
    ]
    source_ids = torch.randperm(rows, generator=generator)[:count].to(id_dtype)
    target_ids = torch.randperm(rows, generator=generator)[:count].to(id_dtype)
    src_ids = source_ids.to(device)
    dst_ids = target_ids.to(device)

    def ptrs(groups):
        return [
            torch.tensor(
                [x.data_ptr() for x in group], dtype=torch.uint64, device=device
            )
            for group in groups
        ]

    first_src = [x[0] for x in source_rows]
    first_dst = [x[0] for x in target_rows]
    src_stride = first_src[0].stride(0) * first_src[0].element_size()
    dst_stride = first_dst[0].stride(0) * first_dst[0].element_size()
    if layers == 1:
        if mla:
            launch = module.launch_one_mla
            args = (first_dst[0], dst_ids, first_src[0], src_ids)
        else:
            launch = module.launch_one
            args = (*first_dst, dst_ids, *first_src, src_ids)
    elif mla:
        launch = module.launch_all_mla
        args = (
            *ptrs(target_rows),
            dst_ids,
            *ptrs(source_rows),
            src_ids,
            src_stride,
            dst_stride,
        )
    else:
        launch = module.launch_all
        args = (
            *ptrs(target_rows),
            dst_ids,
            *ptrs(source_rows),
            src_ids,
            src_stride,
            dst_stride,
        )

    expected = [grid.clone() for grid in initial]
    for out, grid in zip(expected, grids):
        out.index_copy_(0, target_ids.long(), grid.index_select(0, source_ids.long()))

    cached_ids = {
        "cpu": (source_ids.long(), target_ids.long()),
        "musa": (src_ids.long(), dst_ids.long()),
    }

    def baseline():
        for src, dst in zip(source_rows, target_rows):
            for source, target in zip(src, dst):
                selected = source.index_select(0, cached_ids[source.device.type][0])
                target.index_copy_(
                    0, cached_ids[target.device.type][1], selected.to(target.device)
                )

    def verify():
        torch.musa.synchronize()
        for target, reference in zip(targets, expected):
            actual = (
                target.cpu()
                if page_first and target.device.type == "cpu"
                else target.cpu().transpose(0, 1)
            )
            assert torch.equal(
                actual.contiguous().view(torch.uint8), reference.view(torch.uint8)
            )

    size = count * width * first_src[0].element_size() * layers * planes
    return lambda: launch(*args), baseline, verify, size


def bench_hicache(repeats, device, block_quota):
    import torch
    import torchada  # noqa: F401

    from kernels.sglang_hicache import load_hicache_module

    torch.musa.set_device(device)
    output = []
    for mla, layers, width in [
        (False, 1, 512),
        (False, 8, 512),
        (True, 1, 576),
        (True, 8, 576),
    ]:
        for direction in ("d2d", "h2d", "d2h"):
            for use_ldg in (False, True):
                module = load_hicache_module(
                    element_size=width * 2,
                    unroll=2 if width == 512 else 1,
                    block_quota=block_quota,
                    use_ldg=use_ldg,
                )
                launch, baseline, verify, size = hicache_case(
                    torch,
                    module,
                    mla=mla,
                    layers=layers,
                    rows=2048,
                    width=width,
                    dtype=torch.bfloat16,
                    id_dtype=torch.int64,
                    count=1024,
                    direction=direction,
                    page_first=direction != "d2d",
                )
                item = {
                    "mla": mla,
                    "layers": layers,
                    "bytes_per_row": width * 2,
                    "direction": direction,
                    "load": "ldg" if use_ldg else "aligned",
                    "bytes": size,
                    "block_quota": block_quota,
                }
                item["jit"] = measure(launch, torch.musa.synchronize, repeats, size)
                verify()
                item["index_copy"] = measure(
                    baseline, torch.musa.synchronize, repeats, size
                )
                verify()
                item["byte_differences"] = 0
                output.append(item)
    return output


def bench_mode_b(repeats, device, block_quota):
    import torch
    import torchada  # noqa: F401

    from kernels.sglang_hicache import load_hicache_module, transfer_kv_pages

    torch.musa.set_device(device)
    return [
        row
        for width in (512, 8192)
        for row in mode_b_case(
            torch, load_hicache_module, transfer_kv_pages, width, repeats, block_quota
        )
    ]


def mode_b_case(
    torch, load_hicache_module, transfer_kv_pages, width, repeats, block_quota
):
    pages, count = 2048, 1024
    generator = torch.Generator().manual_seed(5000)
    a = (
        torch.randint(0, 120, (pages, width), generator=generator)
        .to(torch.bfloat16)
        .pin_memory()
    )
    b = torch.zeros_like(a, device="musa")
    src = torch.randperm(pages, generator=generator)[:count]
    dst = torch.randperm(pages, generator=generator)[:count]
    module = load_hicache_module(
        element_size=width * 2, unroll=2 if width == 512 else 1, block_quota=block_quota
    )
    gpu_src, gpu_dst = src.to("musa"), dst.to("musa")
    size = count * width * 2
    output = []
    for direction in ("h2d", "d2h"):
        if direction == "h2d":
            run = lambda: transfer_kv_pages(a, b, src, dst, gpu_page_ids_device=gpu_dst)
            jit = lambda: module.launch_one_mla(b, gpu_dst, a, gpu_src)
            verify = lambda: torch.equal(b[gpu_dst].cpu(), a[src])
        else:
            run = lambda: transfer_kv_pages(b, a, dst, src, gpu_page_ids_device=gpu_dst)
            jit = lambda: module.launch_one_mla(a, gpu_src, b, gpu_dst)
            verify = lambda: torch.equal(a[src], b[gpu_dst].cpu())
        row = {
            "direction": direction,
            "bytes": size,
            "page_bytes": width * 2,
            "block_quota": block_quota,
        }
        for name, call in (("mode_b", run), ("jit_aligned", jit)):
            if direction == "h2d":
                b.zero_()
            else:
                a.zero_()
            row[name] = measure(call, torch.musa.synchronize, repeats, size)
            assert verify()
        row["byte_differences"] = 0
        output.append(row)
    return output


def bench_moe(repeats, device):
    import torch
    import torchada  # noqa: F401
    from sglang.srt.hardware_backend.musa.jit_kernel.csrc.moe import (
        moe_sum_reduce,
        topk_softmax,
    )
    from sglang.srt.hardware_backend.musa.jit_kernel.csrc.quant import (
        per_token_group_quant_8bit,
    )
    from sglang.srt.layers.moe.topk import biased_grouped_topk, grouped_topk

    from kernels.moe_fusion import (
        fused_grouped_topk,
        fused_moe_weighted_sum,
        fused_silu_mul_fp8_block_quant,
        fused_topk_softmax_renorm,
    )

    torch.musa.set_device(device)
    torch.manual_seed(5000)

    def measure_shape(tokens, dtype):
        output = []
        logits = torch.randn((tokens, 128), device="musa", dtype=dtype)
        biased_logits = torch.randn((tokens, 256), device="musa", dtype=torch.float32)
        correction = torch.randn((256,), device="musa", dtype=torch.float32) * 0.1
        x = torch.randn((tokens, 8, 2048), device="musa", dtype=dtype)
        hidden = x[:, 0]
        gateup = torch.randn((tokens, 1536), device="musa", dtype=dtype)
        q = torch.empty((tokens, 768), device="musa", dtype=torch.float8_e4m3fn)
        scales = torch.empty((tokens, 6), device="musa", dtype=torch.float32)
        weights = torch.empty((tokens, 8), device="musa", dtype=torch.float32)
        ids = torch.empty((tokens, 8), device="musa", dtype=torch.int32)
        routed = torch.empty((tokens, 2048), device="musa", dtype=dtype)

        def baseline_topk():
            topk_softmax(weights, ids, logits, True)
            return weights, ids

        def baseline_sum():
            moe_sum_reduce(x, routed, 1.0)
            return (routed,)

        def baseline_fp8():
            per_token_group_quant_8bit(
                gateup, q, scales, 128, 1e-10, -448.0, 448.0, fuse_silu_and_mul=True
            )
            return q, scales

        cases = [
            (
                "topk_softmax",
                baseline_topk,
                lambda: fused_topk_softmax_renorm(logits, weights, ids),
            ),
            (
                "grouped_topk",
                lambda: grouped_topk(hidden, logits, 8, True, 8, 4),
                lambda: fused_grouped_topk(logits, 8, scoring_func="softmax"),
            ),
            (
                "mate_biased_grouped_topk",
                lambda: biased_grouped_topk(
                    hidden, biased_logits, correction, 8, True, 8, 4
                ),
                lambda: fused_grouped_topk(
                    biased_logits, 8, correction_bias=correction
                ),
            ),
            ("moe_sum", baseline_sum, lambda: (fused_moe_weighted_sum(x, routed),)),
            (
                "silu_mul_fp8",
                baseline_fp8,
                lambda: fused_silu_mul_fp8_block_quant(
                    gateup, q, scales, narrow_silu_mul=True
                ),
            ),
        ]
        for name, native, candidate in cases:
            row = {"name": name, "tokens": tokens, "dtype": str(dtype)}
            try:
                expected = [t.contiguous().view(torch.uint8).clone() for t in native()]
                actual = [t.contiguous().view(torch.uint8) for t in candidate()]
                row["byte_differences"] = [
                    int((a != b).sum()) for a, b in zip(actual, expected, strict=True)
                ]
                row["sglang"] = measure(native, torch.musa.synchronize, repeats, 0)
                row["candidate"] = measure(
                    candidate, torch.musa.synchronize, repeats, 0
                )
                row["speedup"] = (
                    row["sglang"]["median_us"] / row["candidate"]["median_us"]
                )
            except Exception as exc:  # noqa: BLE001
                row["error"] = str(exc)
            output.append(row)
        return output

    return [
        row
        for tokens in (1, 32, 256)
        for dtype in (torch.bfloat16, torch.float16)
        for row in measure_shape(tokens, dtype)
    ]


def bench_moe_sum_stress(device):
    import torch
    import torchada  # noqa: F401
    from sglang.srt.hardware_backend.musa.jit_kernel.csrc.moe import moe_sum_reduce

    from kernels.moe_fusion import fused_moe_weighted_sum

    torch.musa.set_device(device)
    torch.manual_seed(5000)
    results = []
    for dtype in (torch.bfloat16, torch.float16):
        for tokens in (32, 256):
            shape = (tokens, 8, 2048)
            baseline = torch.empty((tokens, 2048), device="musa", dtype=dtype)
            candidate = torch.empty_like(baseline)
            for variant in (
                "normal",
                "cancellation",
                "wide_finite",
                "all_bit_patterns",
            ):
                if variant in ("normal", "cancellation"):
                    x = torch.randn(shape, dtype=dtype, device="musa")
                    if variant == "cancellation":
                        x[:, 0] = torch.finfo(dtype).max
                        x[:, 6] = -torch.finfo(dtype).max
                else:
                    x = torch.randint(-32768, 32768, shape, dtype=torch.int32)
                    x = x.to(torch.int16).view(dtype)
                    if variant == "wide_finite":
                        x = x.float().nan_to_num(0.0, 0.0, 0.0).to(dtype)
                    x = x.to("musa")
                moe_sum_reduce(x, baseline, 1.0)
                fused_moe_weighted_sum(x, candidate)
                differences = (
                    (baseline.view(torch.uint8) != candidate.view(torch.uint8))
                    .sum()
                    .item()
                )
                results.append(
                    {
                        "dtype": str(dtype),
                        "tokens": tokens,
                        "input": variant,
                        "byte_differences": differences,
                    }
                )
    return results


class MusaBuffer:
    def __init__(self, size, device):
        self.runtime = C.CDLL("libmusart.so.5")
        self.size = size
        self.device = device
        self.pointer = C.c_void_p()
        if device is None:
            self.call(
                "musaHostAlloc", C.byref(self.pointer), C.c_size_t(size), C.c_uint(0)
            )
        else:
            self.call("musaSetDevice", C.c_int(device))
            self.call("musaMalloc", C.byref(self.pointer), C.c_size_t(size))

    def call(self, name, *args):
        result = getattr(self.runtime, name)(*args)
        if result:
            raise RuntimeError(f"{name} failed with MUSA status {result}")

    def write(self, value):
        if self.device is None:
            C.memset(self.pointer, value, self.size)
        else:
            self.call("musaMemset", self.pointer, C.c_int(value), C.c_size_t(self.size))
            self.call("musaDeviceSynchronize")

    def differences(self, size, value):
        if self.device is None:
            data = C.string_at(self.pointer, size)
        else:
            host = C.create_string_buffer(size)
            self.call("musaMemcpy", host, self.pointer, C.c_size_t(size), C.c_int(2))
            data = host.raw
        return size - data.count(bytes([value]))

    def close(self):
        self.call("musaFreeHost" if self.device is None else "musaFree", self.pointer)


def endpoint(protocol, host, nic, size, device):
    from mooncake.engine import TransferEngine

    buf = MusaBuffer(size, device)
    engine = TransferEngine()
    try:
        if engine.initialize(host, "P2PHANDSHAKE", protocol, nic):
            raise RuntimeError(
                f"Mooncake could not initialize {protocol} on {host} ({nic})"
            )
        if engine.register_memory(buf.pointer.value, size):
            raise RuntimeError(
                f"{protocol} memory registration failed on {host} ({nic}, device={device})"
            )
    except BaseException:
        del engine
        buf.close()
        raise
    return engine, buf


def mooncake_target(pipe, protocol, host, nic, size, device):
    try:
        engine, buf = endpoint(protocol, host, nic, size, device)
        try:
            pipe.send((f"{host}:{engine.get_rpc_port()}", buf.pointer.value))
            while request := pipe.recv():
                op, length, value = request
                if op == "fill":
                    buf.write(value)
                    pipe.send(0)
                else:
                    differences = buf.differences(length, value)
                    if protocol == "tcp":
                        # TCP write completion can precede receipt of the final bytes.
                        deadline = time.monotonic() + 2
                        while differences and time.monotonic() < deadline:
                            time.sleep(0.001)
                            differences = buf.differences(length, value)
                    pipe.send(differences)
        finally:
            engine.unregister_memory(buf.pointer.value)
            del engine
            buf.close()
    except Exception:  # noqa: BLE001
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def bench_mooncake(protocol, hosts, nics, devices, repeats):
    from mooncake import engine as binding

    sizes = (4096, 1024**2, 32 * 1024**2)
    capacity = max(sizes)
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(
        target=mooncake_target,
        args=(child, protocol, hosts[1], nics[1], capacity, devices[1]),
    )
    worker.start()
    child.close()

    def receive():
        if not parent.poll(60):
            raise TimeoutError(f"{protocol} peer did not reply")
        result = parent.recv()
        if isinstance(result, tuple) and result[0] == "error":
            raise RuntimeError(result[1])
        return result

    try:
        address, peer_ptr = receive()
        engine, buf = endpoint(protocol, hosts[0], nics[0], capacity, devices[0])
        try:

            def measure_transfer(engine, direction, size):
                buf.write(31 if direction == "write" else 0)
                parent.send(("fill", size, 0 if direction == "write" else 89))
                assert receive() == 0
                transfer = getattr(engine, f"transfer_sync_{direction}")

                def run():
                    if transfer(address, buf.pointer.value, peer_ptr, size) != 0:
                        raise RuntimeError(
                            f"{protocol} {direction} of {size} bytes failed"
                        )

                def verify_peer():
                    parent.send(("verify", size, 31))
                    return receive()

                def verify_tcp_write():
                    assert verify_peer() == 0
                    parent.send(("fill", size, 0))
                    assert receive() == 0

                if protocol == "tcp" and direction == "write":
                    row = measure(
                        run, lambda: None, repeats, size, verify=verify_tcp_write
                    )
                    differences = 0
                else:
                    row = measure(run, lambda: None, repeats, size)
                    differences = (
                        verify_peer()
                        if direction == "write"
                        else buf.differences(size, 89)
                    )
                assert differences == 0, (protocol, direction, size, differences)
                return dict(
                    row, direction=direction, bytes=size, byte_differences=differences
                )

            output = [
                measure_transfer(engine, direction, size)
                for size in sizes
                for direction in ("write", "read")
            ]
        finally:
            engine.unregister_memory(buf.pointer.value)
            del engine
            buf.close()
        return {
            "binding": binding.__file__,
            "hosts": hosts,
            "nics": nics,
            "devices": devices,
            "protocol": protocol,
            "transfers": output,
        }
    finally:
        if worker.is_alive():
            try:
                parent.send(None)
            except (BrokenPipeError, EOFError):
                pass
        parent.close()
        worker.join(10)
        if worker.is_alive():
            worker.terminate()
            worker.join()


def bench_sglang(model, work_dir, repeats):
    from urllib.error import URLError
    from urllib.request import Request, urlopen

    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    bootstrap = work_dir / "bootstrap"
    bootstrap.mkdir(exist_ok=True)
    (bootstrap / "sitecustomize.py").write_text(
        "from s5000_opt.sglang_patch import install\ninstall()\n"
    )
    env = dict(os.environ, S5000_OPT_ENABLE="1", S5000_OPT_VERBOSE="1")
    env["PYTHONPATH"] = f"{bootstrap}:{env.get('PYTHONPATH', '')}"
    env.setdefault("SGLANG_MUSA_JIT_CACHE_DIR", str(work_dir / "musa-jit"))
    env.setdefault("MATE_WORKSPACE_BASE", str(work_dir / "mate"))
    env.setdefault("MATE_MUBIN_DIR", str(work_dir / "mate-mubin"))

    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    log_path = work_dir / "server.log"
    options = [
        "--tp",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--mem-fraction-static",
        "0.65",
        "--max-total-tokens",
        "4096",
        "--context-length",
        "8192",
        "--max-running-requests",
        "8",
        "--cuda-graph-max-bs",
        "4",
        "--disable-piecewise-cuda-graph",
        "--enable-hierarchical-cache",
        "--enable-cache-report",
        "--hicache-size",
        "1",
        "--hicache-io-backend",
        "kernel",
        "--hicache-mem-layout",
        "layer_first",
        "--hicache-write-policy",
        "write_through",
        "--page-size",
        "16",
    ]

    def generate(ids, tokens):
        payload = {
            "input_ids": ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": tokens,
                "ignore_eos": True,
            },
        }
        req = Request(
            base_url + "/generate",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        with urlopen(req, timeout=180) as response:
            decoded = json.load(response)
        elapsed = time.perf_counter() - start
        meta = (
            [reply["meta_info"] for reply in decoded]
            if isinstance(decoded, list)
            else [decoded["meta_info"]]
        )
        return {
            "seconds": elapsed,
            "completion_tokens": sum(m["completion_tokens"] for m in meta),
            "output_tokens_per_s": sum(m["completion_tokens"] for m in meta) / elapsed,
            "cache": [
                m.get("cached_tokens_details", m.get("cached_tokens")) for m in meta
            ],
        }

    started = time.perf_counter()
    with log_path.open("w") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "sglang.launch_server",
                "--model-path",
                str(model),
                *options,
            ],
            env=env,
            cwd=work_dir,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = started + 1200
            while server.poll() is None and time.perf_counter() < deadline:
                try:
                    with urlopen(base_url + "/health", timeout=2):
                        break
                except (URLError, TimeoutError):
                    time.sleep(1)
            else:
                raise RuntimeError(
                    f"SGLang failed to become ready (status={server.poll()}). See {log_path}"
                )

            cold = generate([1100] * 768, 16)
            ready_seconds = time.perf_counter() - started
            for token in range(1200, 1208):
                generate([token] * 768, 8)
            restored = generate([1100] * 768, 16)
            throughputs = [
                generate([[1500 + i] * 256 for i in range(4)], 32)
                for _ in range(repeats)
            ]
            launches = sorted(
                {
                    line.rsplit("S5000 HiCache ", 1)[-1].strip()
                    for line in log_path.read_text().splitlines()
                    if "S5000 HiCache launch_" in line
                }
            )
            assert cold["completion_tokens"] == restored["completion_tokens"] == 16
            assert any(
                isinstance(entry, dict) and entry.get("host", 0) > 0
                for entry in restored["cache"]
            ), restored
            assert all(row["completion_tokens"] == 128 for row in throughputs)
            assert {"launch_all executed", "launch_one executed"} <= set(launches), (
                launches
            )
            return {
                "model": str(model),
                "server_options": options,
                "gemv_autotune_tokens": env.get("SGLANG_MUSA_GEMV_AUTOTUNE_TOKENS"),
                "ready_and_first_request_seconds": ready_seconds,
                "cold": cold,
                "after_eviction": restored,
                "jit_launches": launches,
                "batch_4": throughputs,
            }
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(15)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "section",
        choices=[
            "hicache",
            "mode-b",
            "moe",
            "moe-sum-stress",
            "tcp",
            "rdma",
            "rdma-gpu",
            "nvlink",
            "sglang",
        ],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="Logical MUSA device for HiCache, Mode B and MoE",
    )
    parser.add_argument(
        "--block-quota", type=int, default=2, help="HiCache JIT thread blocks"
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--hosts", nargs=2, default=["127.0.0.1", "127.0.0.1"])
    parser.add_argument("--nics", nargs=2, default=["", ""])
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.section == "hicache":
        result = bench_hicache(args.repeats, args.device, args.block_quota)
    elif args.section == "mode-b":
        result = bench_mode_b(args.repeats, args.device, args.block_quota)
    elif args.section == "moe":
        result = bench_moe(args.repeats, args.device)
    elif args.section == "moe-sum-stress":
        result = bench_moe_sum_stress(args.device)
    elif args.section == "sglang":
        if args.model is None or args.work_dir is None:
            parser.error("sglang requires --model and --work-dir")
        result = bench_sglang(args.model, args.work_dir, args.repeats)
    else:
        protocol = "rdma" if args.section == "rdma-gpu" else args.section
        devices = (
            (0, 1)
            if protocol == "nvlink"
            else (0, None)
            if args.section == "rdma-gpu"
            else (None, None)
        )
        result = bench_mooncake(protocol, args.hosts, args.nics, devices, args.repeats)
    args.output.write_text(
        json.dumps(
            {
                "section": args.section,
                "musa_visible_devices": os.getenv("MUSA_VISIBLE_DEVICES"),
                "logical_device": args.device
                if args.section in ("hicache", "mode-b", "moe", "moe-sum-stress")
                else None,
                "results": result,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
