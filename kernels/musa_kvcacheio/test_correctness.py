"""Bit-exact correctness (torch.equal) and 48-layer async race-condition test suite."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
import numpy as np
import torch
import torch_musa

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import musa_kvcacheio as kvio


def make_kv_pair(num_blocks, block_size, n_kv_heads, head_dim, device, fill_random=True):
    shape = (num_blocks, block_size, n_kv_heads, head_dim)
    if device == "cpu":
        k = kvio.alloc_pinned_tensor(shape, dtype=torch.bfloat16)
        v = kvio.alloc_pinned_tensor(shape, dtype=torch.bfloat16)
    else:
        k = torch.empty(shape, dtype=torch.bfloat16, device=device)
        v = torch.empty(shape, dtype=torch.bfloat16, device=device)
    if fill_random:
        # Use uint16 view for deterministic arbitrary bit patterns (including NaNs/subnormals edge-free)
        k_u16 = k.view(torch.uint16)
        v_u16 = v.view(torch.uint16)
        gen = torch.Generator().manual_seed(12345 if device == "cpu" else 54321)
        k_u16.copy_(torch.randint(0, 32600, shape, dtype=torch.int32, generator=gen).to(torch.uint16))
        v_u16.copy_(torch.randint(0, 32600, shape, dtype=torch.int32, generator=gen).to(torch.uint16))
    else:
        k.zero_()
        v.zero_()
    return k, v


def test_mode_a_and_b():
    print("=== Test 1: Mode A (Coalesced) & Mode B (Staged) H2D/D2H Bit-Exactness ===")
    torch.musa.set_device(0)
    rng = np.random.default_rng(42)

    pool_blocks = 1024
    xfer_blocks = 512   # 32K tokens @ block_size=64
    block_size, n_kv_heads, head_dim = 64, 4, 128  # Qwen3-30B-A3B TP1

    h_k_src, h_v_src = make_kv_pair(pool_blocks, block_size, n_kv_heads, head_dim, "cpu", True)
    g_k, g_v = make_kv_pair(pool_blocks, block_size, n_kv_heads, head_dim, "musa:0", False)
    h_k_out, h_v_out = make_kv_pair(pool_blocks, block_size, n_kv_heads, head_dim, "cpu", False)

    dma_stream = torch.musa.Stream()

    scenarios = {
        "contiguous": (
            np.arange(100, 100 + xfer_blocks, dtype=np.int64),
            np.arange(200, 200 + xfer_blocks, dtype=np.int64),
        ),
        "shuffled_contiguous": None,
        "host_contig_gpu_scattered": (
            np.arange(50, 50 + xfer_blocks, dtype=np.int64),
            rng.permutation(pool_blocks)[:xfer_blocks].astype(np.int64),
        ),
        "both_100pct_random_scattered": (
            rng.permutation(pool_blocks)[:xfer_blocks].astype(np.int64),
            rng.permutation(pool_blocks)[:xfer_blocks].astype(np.int64),
        ),
    }
    perm = rng.permutation(xfer_blocks)
    scenarios["shuffled_contiguous"] = (
        scenarios["contiguous"][0][perm],
        scenarios["contiguous"][1][perm],
    )

    # Also test tiny staging pool (forces multi-chunk streaming!)
    tiny_pool = kvio.StagingPool(device=0, gpu_staging_bytes=16 * 1024 * 1024, host_staging_bytes=16 * 1024 * 1024)

    for sname, (h_ids, g_ids) in scenarios.items():
        # --- Mode A ---
        g_k.zero_(); g_v.zero_(); h_k_out.zero_(); h_v_out.zero_()
        n_runs_h2d = kvio.transfer_kv_pages_coalesced(
            [h_k_src, h_v_src], [g_k, g_v], h_ids, g_ids, stream=dma_stream, return_num_runs=True
        )
        dma_stream.synchronize()
        ref_k = h_k_src[h_ids]
        ref_v = h_v_src[h_ids]
        assert torch.equal(g_k[g_ids].cpu(), ref_k), f"Mode A H2D K mismatch on {sname}"
        assert torch.equal(g_v[g_ids].cpu(), ref_v), f"Mode A H2D V mismatch on {sname}"

        n_runs_d2h = kvio.transfer_kv_pages_coalesced(
            [g_k, g_v], [h_k_out, h_v_out], g_ids, h_ids, stream=dma_stream, return_num_runs=True
        )
        dma_stream.synchronize()
        assert torch.equal(h_k_out[h_ids], ref_k), f"Mode A D2H K mismatch on {sname}"
        assert torch.equal(h_v_out[h_ids], ref_v), f"Mode A D2H V mismatch on {sname}"
        print(f"  [PASS] Mode A ({sname:28s}): H2D & D2H torch.equal=True (runs={n_runs_h2d})")

        # --- Mode B (normal staging pool & tiny chunked staging pool) ---
        for pool_name, pool in [("default_pool", None), ("chunked_16MB", tiny_pool)]:
            g_k.zero_(); g_v.zero_(); h_k_out.zero_(); h_v_out.zero_()
            kvio.transfer_kv_pages_staged(
                [h_k_src, h_v_src], [g_k, g_v], h_ids, g_ids,
                staging_pool=pool, stream=dma_stream,
            )
            dma_stream.synchronize()
            assert torch.equal(g_k[g_ids].cpu(), ref_k), f"Mode B ({pool_name}) H2D K mismatch on {sname}"
            assert torch.equal(g_v[g_ids].cpu(), ref_v), f"Mode B ({pool_name}) H2D V mismatch on {sname}"

            kvio.transfer_kv_pages_staged(
                [g_k, g_v], [h_k_out, h_v_out], g_ids, h_ids,
                staging_pool=pool, stream=dma_stream,
            )
            dma_stream.synchronize()
            assert torch.equal(h_k_out[h_ids], ref_k), f"Mode B ({pool_name}) D2H K mismatch on {sname}"
            assert torch.equal(h_v_out[h_ids], ref_v), f"Mode B ({pool_name}) D2H V mismatch on {sname}"
        print(f"  [PASS] Mode B ({sname:28s}): H2D & D2H (full + chunked) torch.equal=True")


def test_strided_and_adapters():
    print("=== Test 2: Non-Contiguous Strided Layout, SGLang Wrappers & vLLM V1 Adapter ===")
    torch.musa.set_device(0)
    rng = np.random.default_rng(7)
    num_blocks = 256
    xfer = 128
    page_bytes = 32768
    stride_bytes = 36864  # Padded block stride > page_bytes (like vLLM packed layouts)

    # Create strided int8 tensors (num_blocks, page_bytes) with stride(0) = stride_bytes
    raw_h = kvio.alloc_pinned_tensor((num_blocks, stride_bytes), dtype=torch.int8)
    raw_h.copy_(torch.randint(-128, 127, (num_blocks, stride_bytes), dtype=torch.int8))
    h_view = raw_h[:, :page_bytes]

    raw_g = torch.zeros((num_blocks, stride_bytes), dtype=torch.int8, device="musa:0")
    g_view = raw_g[:, :page_bytes]
    raw_h_back = kvio.alloc_pinned_tensor((num_blocks, stride_bytes), dtype=torch.int8)
    raw_h_back.zero_()
    h_back = raw_h_back[:, :page_bytes]

    h_ids = rng.permutation(num_blocks)[:xfer].astype(np.int64)
    g_ids = rng.permutation(num_blocks)[:xfer].astype(np.int64)

    # vLLM V1 adapter H2D + D2H
    h2d_handler = kvio.MusaKVOffloadingHandler([g_view], [h_view], gpu_to_cpu=False, mode="staged")
    d2h_handler = kvio.MusaKVOffloadingHandler([g_view], [h_back], gpu_to_cpu=True, mode="staged")

    h2d_handler.transfer_async(1, h_ids, g_ids)
    h2d_handler.wait([1])
    torch.musa.synchronize()
    fin = h2d_handler.get_finished()
    assert len(fin) == 1 and fin[0]["success"]
    assert torch.equal(g_view[g_ids].cpu(), h_view[h_ids]), "vLLM adapter strided H2D mismatch!"

    d2h_handler.transfer_async(2, g_ids, h_ids)
    d2h_handler.wait([2])
    torch.musa.synchronize()
    fin2 = d2h_handler.get_finished()
    assert len(fin2) == 1 and fin2[0]["success"]
    assert torch.equal(h_back[h_ids], h_view[h_ids]), "vLLM adapter strided D2H mismatch!"
    print("  [PASS] Strided vLLM V1 MusaKVOffloadingHandler H2D & D2H torch.equal=True")

    # SGLang transfer_kv_per_layer & transfer_kv_all_layer
    h_k, h_v = make_kv_pair(128, 64, 1, 128, "cpu", True)
    g_k, g_v = make_kv_pair(128, 64, 1, 128, "musa:0", False)
    idx_s = rng.permutation(128)[:64].astype(np.int64)
    idx_d = rng.permutation(128)[:64].astype(np.int64)
    kvio.transfer_kv_per_layer(h_k, g_k, h_v, g_v, idx_s, idx_d, io_backend="auto")
    torch.musa.synchronize()
    assert torch.equal(g_k[idx_d].cpu(), h_k[idx_s]) and torch.equal(g_v[idx_d].cpu(), h_v[idx_s])

    h_layers = [kvio.alloc_pinned_tensor((64, 64, 1, 128), torch.bfloat16) for _ in range(4)]
    g_layers = [torch.zeros((64, 64, 1, 128), dtype=torch.bfloat16, device="musa:0") for _ in range(4)]
    for i, hl in enumerate(h_layers):
        hl.fill_(float(i + 1.5))
    kvio.transfer_kv_all_layer(h_layers, g_layers, np.arange(64), rng.permutation(64), io_backend="staged")
    torch.musa.synchronize()
    for i in range(4):
        assert torch.all(g_layers[i] == float(i + 1.5))
    print("  [PASS] SGLang transfer_kv_per_layer & transfer_kv_all_layer torch.equal=True")


def test_mode_c_48layer_race_free():
    print("=== Test 3: Mode C 48-Layer Async Prefetch & Offload Race-Condition Stress Test ===")
    torch.musa.set_device(0)
    num_layers = 48
    num_blocks = 256    # 16K tokens @ block_size=64
    block_size, n_kv_heads, head_dim = 64, 1, 128  # Qwen3-30B-A3B TP8 per rank (8MB/layer -> 384MB total)

    # Create 48 layers with unique deterministic bit patterns per layer (impossible to pass if any race occurs!)
    host_layers = []
    expected_sums = []
    for L in range(num_layers):
        t = kvio.alloc_pinned_tensor((2, num_blocks, block_size, n_kv_heads, head_dim), dtype=torch.bfloat16)
        # Distinct values for K (L + 0.25) and V (-(L + 0.5)), plus unique marker at first & last block
        t[0].fill_(float((L + 1) * 0.125))
        t[1].fill_(float(-(L + 1) * 0.25))
        t[0, 0, 0, 0, 0] = float(L + 100)
        t[1, -1, -1, -1, -1] = float(-(L + 200))
        host_layers.append(t)
        expected_sums.append((t[0].view(torch.uint16).to(torch.int64).sum().item(), t[1].view(torch.uint16).to(torch.int64).sum().item()))

    prefetcher = kvio.AsyncLayerwiseKVPrefetcher(
        num_layers=num_layers,
        num_blocks_per_req=num_blocks,
        block_size=block_size,
        num_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        device=0,
    )

    # Dummy compute workload (real BF16 GEMM) + exact checksum verification on GPU
    a = torch.randn(512, 2048, dtype=torch.bfloat16, device="musa:0")
    b = torch.randn(2048, 2048, dtype=torch.bfloat16, device="musa:0")
    c = torch.empty(512, 2048, dtype=torch.bfloat16, device="musa:0")

    # 3A: Direct-to-Staging (Zero-VRAM-Overhead) 5 back-to-back iterations
    for it in range(5):
        got_k_sums = [None] * num_layers
        got_v_sums = [None] * num_layers
        got_markers = [None] * num_layers

        def layer_fn(L, k_buf, v_buf):
            torch.mm(a, b, out=c)
            got_k_sums[L] = k_buf.view(torch.uint16).to(torch.int64).sum()
            got_v_sums[L] = v_buf.view(torch.uint16).to(torch.int64).sum()
            got_markers[L] = (k_buf[0, 0, 0, 0].clone(), v_buf[-1, -1, -1, -1].clone())

        prefetcher.run_prefetch_pipeline(host_layers, layer_fn, overlap=True)
        torch.musa.synchronize()

        for L in range(num_layers):
            ks, vs = got_k_sums[L].item(), got_v_sums[L].item()
            ek, ev = expected_sums[L]
            mk, mv = got_markers[L][0].item(), got_markers[L][1].item()
            assert ks == ek and vs == ev, f"Iter {it} Layer {L} sum mismatch: ({ks},{vs}) vs ({ek},{ev})"
            assert mk == float(L + 100) and mv == float(-(L + 200)), f"Iter {it} Layer {L} marker race!"
    print("  [PASS] 48-layer Direct-Staging Async Prefetch x 5 iters (240 handshakes): ZERO races, 100% exact!")

    # 3B: Scattered Paged-Cache Hydration (48 layers -> scattered GPU pages)
    rng = np.random.default_rng(99)
    pool_blocks = 384
    dst_page_ids_h = rng.permutation(pool_blocks)[:num_blocks].astype(np.int64)
    dst_page_ids_d = torch.from_numpy(dst_page_ids_h).to("musa:0")
    gpu_paged = [
        (
            torch.zeros((pool_blocks, block_size, n_kv_heads, head_dim), dtype=torch.bfloat16, device="musa:0"),
            torch.zeros((pool_blocks, block_size, n_kv_heads, head_dim), dtype=torch.bfloat16, device="musa:0"),
        )
        for _ in range(num_layers)
    ]

    def paged_layer_fn(L, k_paged, v_paged):
        torch.mm(a, b, out=c)

    prefetcher.run_prefetch_pipeline(
        host_layers, paged_layer_fn,
        gpu_paged_kv_layers=gpu_paged,
        dst_page_ids_h=dst_page_ids_h,
        dst_page_ids_d=dst_page_ids_d,
        overlap=True,
    )
    torch.musa.synchronize()
    for L in range(num_layers):
        k_got = gpu_paged[L][0][dst_page_ids_h].cpu()
        v_got = gpu_paged[L][1][dst_page_ids_h].cpu()
        assert torch.equal(k_got, host_layers[L][0]), f"48-layer scattered H2D K mismatch at layer {L}"
        assert torch.equal(v_got, host_layers[L][1]), f"48-layer scattered H2D V mismatch at layer {L}"
    print("  [PASS] 48-layer Scattered Paged-Cache Async Prefetch: ALL 48 layers torch.equal=True!")

    # 3C: 48-layer Async D2H Offload (scattered GPU -> Pinned Host RAM)
    host_offload_dst = [
        torch.zeros_like(host_layers[L], pin_memory=True) for L in range(num_layers)
    ]
    prefetcher.run_offload_pipeline(
        gpu_paged, host_offload_dst, paged_layer_fn,
        src_page_ids_h=dst_page_ids_h,
        src_page_ids_d=dst_page_ids_d,
        overlap=True,
    )
    torch.musa.synchronize()
    for L in range(num_layers):
        assert torch.equal(host_offload_dst[L], host_layers[L]), f"48-layer scattered D2H offload mismatch at layer {L}"
    print("  [PASS] 48-layer Scattered Async D2H Offload: ALL 48 layers torch.equal=True!")




def test_concurrent_duplex_handlers():
    from kernels.musa_kvcacheio import MusaKVOffloadingHandler
    print("=== Test 4: Concurrent Bidirectional D2H + H2D Duplex Isolation ===")
    torch.musa.set_device(0)
    layers = 48
    page_bytes = 8192
    for n in (32, 128, 512):
        pool_blocks = n * 2
        rng = np.random.default_rng(1000 + n)
        d_gpu, h_gpu = np.split(rng.permutation(pool_blocks).astype(np.int64), 2)
        d_cpu, h_cpu = np.split(np.arange(pool_blocks, dtype=np.int64), 2)

        rows = np.arange(layers)[:, None, None]
        pages = np.arange(n)[None, :, None]
        expected_d = (1 + (11 * rows + 7 * pages) % 63).astype(np.int8)
        expected_h = (-127 + (13 * rows + 5 * pages) % 63).astype(np.int8)

        cpu = torch.empty((layers, pool_blocks, page_bytes), dtype=torch.int8, pin_memory=True)
        cpu_np = cpu.numpy()
        cpu_np[:, n:] = expected_h
        gpu_init = np.zeros(cpu.shape, dtype=np.int8)
        gpu_init[:, d_gpu] = expected_d
        gpu = torch.from_numpy(gpu_init).to("musa:0")
        expected_h_gpu = torch.from_numpy(expected_h).to("musa:0")
        h_gpu_t = torch.from_numpy(h_gpu).to("musa:0")

        d2h = MusaKVOffloadingHandler(list(gpu.unbind()), list(cpu.unbind()), gpu_to_cpu=True, mode="staged")
        h2d = MusaKVOffloadingHandler(list(gpu.unbind()), list(cpu.unbind()), gpu_to_cpu=False, mode="staged")
        for it in range(8):
            cpu_np[:, :n] = 0
            gpu.index_fill_(1, h_gpu_t, 0)
            torch.musa.synchronize()
            if it % 2 == 0:
                d2h.transfer_async(2 * it + 1, d_gpu, d_cpu)
                h2d.transfer_async(2 * it + 2, h_cpu, h_gpu)
            else:
                h2d.transfer_async(2 * it + 2, h_cpu, h_gpu)
                d2h.transfer_async(2 * it + 1, d_gpu, d_cpu)
            d2h.wait({2 * it + 1})
            h2d.wait({2 * it + 2})
            d2h.get_finished()
            h2d.get_finished()
            assert bool(np.all(cpu_np[:, :n] == expected_d)), f"Duplex D2H corruption at n={n}, it={it}"
            assert bool((gpu.index_select(1, h_gpu_t) == expected_h_gpu).all().item()), f"Duplex H2D corruption at n={n}, it={it}"
        d2h.shutdown()
        h2d.shutdown()
    print("  [PASS] MusaKVOffloadingHandler concurrent D2H+H2D duplex (32/128/512 pages x 48 layers): 0 corruptions!")

    # Direct low-level API concurrent duplex test (WITHOUT passing staging_pool):
    # transfer_kv_all_layer on two concurrent MUSA streams + 6-stream oversubscription
    s_d2h = torch.musa.Stream(device=0)
    s_h2d = torch.musa.Stream(device=0)
    for n in (32, 128, 512):
        pool_blocks = n * 2
        rng = np.random.default_rng(2000 + n)
        d_gpu, h_gpu = np.split(rng.permutation(pool_blocks).astype(np.int64), 2)
        d_cpu, h_cpu = np.split(np.arange(pool_blocks, dtype=np.int64), 2)
        rows = np.arange(layers)[:, None, None]
        pages = np.arange(n)[None, :, None]
        expected_d = (1 + (11 * rows + 7 * pages) % 63).astype(np.int8)
        expected_h = (-127 + (13 * rows + 5 * pages) % 63).astype(np.int8)
        cpu = torch.empty((layers, pool_blocks, page_bytes), dtype=torch.int8, pin_memory=True)
        cpu_np = cpu.numpy()
        cpu_np[:, n:] = expected_h
        gpu_init = np.zeros(cpu.shape, dtype=np.int8)
        gpu_init[:, d_gpu] = expected_d
        gpu = torch.from_numpy(gpu_init).to("musa:0")
        expected_h_gpu = torch.from_numpy(expected_h).to("musa:0")
        h_gpu_t = torch.from_numpy(h_gpu).to("musa:0")
        gpu_list = list(gpu.unbind())
        cpu_list = list(cpu.unbind())
        for it in range(8):
            cpu_np[:, :n] = 0
            gpu.index_fill_(1, h_gpu_t, 0)
            torch.musa.synchronize()
            if it % 2 == 0:
                kvio.transfer_kv_all_layer(gpu_list, cpu_list, d_gpu, d_cpu, io_backend="staged", stream=s_d2h)
                kvio.transfer_kv_all_layer(cpu_list, gpu_list, h_cpu, h_gpu, io_backend="staged", stream=s_h2d)
            else:
                kvio.transfer_kv_all_layer(cpu_list, gpu_list, h_cpu, h_gpu, io_backend="staged", stream=s_h2d)
                kvio.transfer_kv_all_layer(gpu_list, cpu_list, d_gpu, d_cpu, io_backend="staged", stream=s_d2h)
            s_d2h.synchronize()
            s_h2d.synchronize()
            assert bool(np.all(cpu_np[:, :n] == expected_d)), f"Direct transfer_kv_all_layer D2H corruption at n={n}, it={it}"
            assert bool((gpu.index_select(1, h_gpu_t) == expected_h_gpu).all().item()), f"Direct transfer_kv_all_layer H2D corruption at n={n}, it={it}"
    # Oversubscription: 6 simultaneous streams (> 4 default slots) must serialize via wait_event with 0 corruption
    streams6 = [torch.musa.Stream(device=0) for _ in range(6)]
    n6 = 64
    pool6 = n6 * 6
    rng6 = np.random.default_rng(7777)
    gpu_splits = np.split(rng6.permutation(pool6).astype(np.int64), 6)
    cpu_splits = np.split(np.arange(pool6, dtype=np.int64), 6)
    cpu6 = torch.empty((16, pool6, page_bytes), dtype=torch.int8, pin_memory=True)
    gpu6 = torch.zeros((16, pool6, page_bytes), dtype=torch.int8, device="musa:0")
    exp6 = []
    for k in range(6):
        val = (k + 1) * 17
        exp6.append(val)
        if k % 2 == 0:
            gpu6[:, gpu_splits[k]] = val
            cpu6[:, cpu_splits[k]] = 0
        else:
            cpu6[:, cpu_splits[k]] = val
            gpu6[:, gpu_splits[k]] = 0
    torch.musa.synchronize()
    g6_l, c6_l = list(gpu6.unbind()), list(cpu6.unbind())
    for k in range(6):
        if k % 2 == 0:
            kvio.transfer_kv_all_layer(g6_l, c6_l, gpu_splits[k], cpu_splits[k], io_backend="staged", stream=streams6[k])
        else:
            kvio.transfer_kv_all_layer(c6_l, g6_l, cpu_splits[k], gpu_splits[k], io_backend="staged", stream=streams6[k])
    torch.musa.synchronize()
    for k in range(6):
        if k % 2 == 0:
            assert bool((cpu6[:, cpu_splits[k]] == exp6[k]).all().item()), f"6-stream D2H corruption at k={k}"
        else:
            assert bool((gpu6[:, gpu_splits[k]] == exp6[k]).all().item()), f"6-stream H2D corruption at k={k}"
    print("  [PASS] Direct transfer_kv_all_layer concurrent duplex (32/128/512 pages + 6-stream oversubscription): 0 corruptions!")

    # Explicit shared StagingPool concurrent duplex test (passing the SAME StagingPool
    # instance to concurrent D2H + H2D streams & handlers — must serialize safely on GPU!)
    for pool_label, shared_pool in [
        ("explicit StagingPool()", kvio.StagingPool(device=0)),
        ("global get_staging_pool(0)", kvio.get_staging_pool(0)),
        ("small growing StagingPool(1MB)", kvio.StagingPool(device=0, gpu_staging_bytes=1 * 1024 * 1024, host_staging_bytes=1 * 1024 * 1024)),
    ]:
        n = 512
        pool_blocks = n * 2
        rng = np.random.default_rng(314159)
        d_gpu, h_gpu = np.split(rng.permutation(pool_blocks).astype(np.int64), 2)
        d_cpu, h_cpu = np.split(np.arange(pool_blocks, dtype=np.int64), 2)
        rows = np.arange(layers)[:, None, None]
        pages = np.arange(n)[None, :, None]
        expected_d = (1 + (11 * rows + 7 * pages) % 63).astype(np.int8)
        expected_h = (-127 + (13 * rows + 5 * pages) % 63).astype(np.int8)
        cpu = torch.empty((layers, pool_blocks, page_bytes), dtype=torch.int8, pin_memory=True)
        cpu_np = cpu.numpy()
        cpu_np[:, n:] = expected_h
        gpu_init = np.zeros(cpu.shape, dtype=np.int8)
        gpu_init[:, d_gpu] = expected_d
        gpu = torch.from_numpy(gpu_init).to("musa:0")
        expected_h_gpu = torch.from_numpy(expected_h).to("musa:0")
        h_gpu_t = torch.from_numpy(h_gpu).to("musa:0")
        gpu_list = list(gpu.unbind())
        cpu_list = list(cpu.unbind())
        for it in range(8):
            cpu_np[:, :n] = 0
            gpu.index_fill_(1, h_gpu_t, 0)
            torch.musa.synchronize()
            if it % 2 == 0:
                kvio.transfer_kv_all_layer(gpu_list, cpu_list, d_gpu, d_cpu, io_backend="staged", stream=s_d2h, staging_pool=shared_pool)
                kvio.transfer_kv_all_layer(cpu_list, gpu_list, h_cpu, h_gpu, io_backend="staged", stream=s_h2d, staging_pool=shared_pool)
            else:
                kvio.transfer_kv_all_layer(cpu_list, gpu_list, h_cpu, h_gpu, io_backend="staged", stream=s_h2d, staging_pool=shared_pool)
                kvio.transfer_kv_all_layer(gpu_list, cpu_list, d_gpu, d_cpu, io_backend="staged", stream=s_d2h, staging_pool=shared_pool)
            s_d2h.synchronize()
            s_h2d.synchronize()
            assert bool(np.all(cpu_np[:, :n] == expected_d)), f"Shared {pool_label} D2H corruption at it={it}"
            assert bool((gpu.index_select(1, h_gpu_t) == expected_h_gpu).all().item()), f"Shared {pool_label} H2D corruption at it={it}"
        # Also test two MusaKVOffloadingHandler instances explicitly sharing the same StagingPool
        d2h_sh = MusaKVOffloadingHandler(gpu_list, cpu_list, gpu_to_cpu=True, mode="staged", staging_pool=shared_pool)
        h2d_sh = MusaKVOffloadingHandler(gpu_list, cpu_list, gpu_to_cpu=False, mode="staged", staging_pool=shared_pool)
        for it in range(4):
            cpu_np[:, :n] = 0
            gpu.index_fill_(1, h_gpu_t, 0)
            torch.musa.synchronize()
            d2h_sh.transfer_async(2 * it + 1, d_gpu, d_cpu)
            h2d_sh.transfer_async(2 * it + 2, h_cpu, h_gpu)
            d2h_sh.wait({2 * it + 1})
            h2d_sh.wait({2 * it + 2})
            d2h_sh.get_finished()
            h2d_sh.get_finished()
            assert bool(np.all(cpu_np[:, :n] == expected_d)), f"Shared-pool handler D2H corruption ({pool_label}) it={it}"
            assert bool((gpu.index_select(1, h_gpu_t) == expected_h_gpu).all().item()), f"Shared-pool handler H2D corruption ({pool_label}) it={it}"
        d2h_sh.shutdown()
        h2d_sh.shutdown()
        if pool_label != "global get_staging_pool(0)":
            shared_pool.release()
    print("  [PASS] Explicit shared StagingPool concurrent D2H+H2D duplex (direct + handler + growing pool): 0 corruptions!")

    # Also test vLLM SingleDirectionOffloadingHandler patch under concurrent duplex
    try:
        from vllm.v1.kv_offload.base import CanonicalKVCacheRef, GPULoadStoreSpec
        from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
        from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler
        from s5000_opt.vllm_patch import get_patch_stats, install_kv_offload_patch
    except Exception as exc:
        print(f"  [SKIP] vLLM SingleDirectionOffloadingHandler duplex test unavailable: {exc}")
        return

    assert install_kv_offload_patch(verbose=False) is True, (
        "vLLM KV offload patch failed to install (ensure S5000_OPT_DISABLE_KVIO is not 1)"
    )
    stats_before = get_patch_stats()
    n = 512
    pool_blocks = n * 2
    rng = np.random.default_rng(271828)
    d_gpu, h_gpu = np.split(rng.permutation(pool_blocks).astype(np.int64), 2)
    d_cpu, h_cpu = np.split(np.arange(pool_blocks, dtype=np.int64), 2)
    rows = np.arange(layers)[:, None, None]
    pages = np.arange(n)[None, :, None]
    expected_d = (1 + (11 * rows + 7 * pages) % 63).astype(np.int8)
    expected_h = (-127 + (13 * rows + 5 * pages) % 63).astype(np.int8)
    cpu = torch.empty((layers, pool_blocks, page_bytes), dtype=torch.int8, pin_memory=True)
    cpu_np = cpu.numpy()
    cpu_np[:, n:] = expected_h
    gpu_init = np.zeros(cpu.shape, dtype=np.int8)
    gpu_init[:, d_gpu] = expected_d
    gpu = torch.from_numpy(gpu_init).to("musa:0")
    expected_h_gpu = torch.from_numpy(expected_h).to("musa:0")
    h_gpu_t = torch.from_numpy(h_gpu).to("musa:0")
    refs = [[CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=page_bytes) for i in range(layers)]]
    d2h = SingleDirectionOffloadingHandler(list(gpu.unbind()), list(cpu.unbind()), 1, refs, gpu_to_cpu=True)
    h2d = SingleDirectionOffloadingHandler(list(gpu.unbind()), list(cpu.unbind()), 1, refs, gpu_to_cpu=False)
    d_spec = (GPULoadStoreSpec(block_ids=d_gpu, group_sizes=(n,), block_indices=(0,)), CPULoadStoreSpec(block_ids=d_cpu))
    h_spec = (CPULoadStoreSpec(block_ids=h_cpu), GPULoadStoreSpec(block_ids=h_gpu, group_sizes=(n,), block_indices=(0,)))
    for it in range(12):
        cpu_np[:, :n] = 0
        gpu.index_fill_(1, h_gpu_t, 0)
        torch.musa.synchronize()
        if it % 2 == 0:
            assert d2h.transfer_async(2 * it + 1, d_spec)
            assert h2d.transfer_async(2 * it + 2, h_spec)
        else:
            assert h2d.transfer_async(2 * it + 2, h_spec)
            assert d2h.transfer_async(2 * it + 1, d_spec)
        d2h.wait({2 * it + 1})
        h2d.wait({2 * it + 2})
        d2h.get_finished()
        h2d.get_finished()
        assert bool(np.all(cpu_np[:, :n] == expected_d)), f"vLLM duplex D2H corruption at it={it}"
        assert bool((gpu.index_select(1, h_gpu_t) == expected_h_gpu).all().item()), f"vLLM duplex H2D corruption at it={it}"
    d2h.shutdown()
    h2d.shutdown()
    stats_after = get_patch_stats()
    d2h_delta = stats_after["kv_offload_d2h"] - stats_before["kv_offload_d2h"]
    h2d_delta = stats_after["kv_offload_h2d"] - stats_before["kv_offload_h2d"]
    assert d2h_delta == 12 and h2d_delta == 12, (
        f"Expected 12 patched D2H & 12 patched H2D calls, got d2h={d2h_delta}, h2d={h2d_delta}"
    )
    print(
        f"  [PASS] vLLM SingleDirectionOffloadingHandler concurrent duplex "
        f"(512 pages x 48 layers x 12 iters, patched d2h={d2h_delta}, h2d={h2d_delta}): 0 corruptions!"
    )


def _check_concurrent_b2(devices, iterations, shared_pool=None):
    start = threading.Barrier(2, timeout=30)

    def transfer(worker, device):
        torch.musa.set_device(device)
        stream = torch.musa.Stream(device=device)
        pool = shared_pool or kvio.StagingPool(device, 8 << 20, 8 << 20)
        rng = np.random.default_rng(123 + worker)
        h_ids = rng.permutation(320)[:256]
        g_ids = rng.permutation(320)[:256]
        shape = (2, 320, 32768)
        host = kvio.alloc_pinned_tensor(shape, torch.int8)
        data = rng.integers(-128, 128, size=shape, dtype=np.int8)
        if worker == 0:
            gpu = torch.from_numpy(data).to(f"musa:{device}")
        else:
            host.numpy()[:] = data
            gpu = torch.empty(shape, dtype=torch.int8, device=f"musa:{device}")
        host_tensors, gpu_tensors = host.unbind(), gpu.unbind()

        for i in range(iterations):
            host_ids = np.roll(h_ids, i)
            start.wait()
            if worker == 0:
                kvio.transfer_kv_pages_staged(
                    gpu_tensors, host_tensors, g_ids, host_ids, staging_pool=pool, stream=stream,
                )
                stream.synchronize()
                actual, expected = host.numpy()[:, host_ids], data[:, g_ids]
            else:
                kvio.transfer_kv_pages_staged(
                    host_tensors, gpu_tensors, host_ids, g_ids, staging_pool=pool, stream=stream,
                )
                stream.synchronize()
                actual, expected = gpu.cpu().numpy()[:, g_ids], data[:, host_ids]
            assert np.array_equal(actual, expected), f"B2 byte mismatch on musa:{device}, iteration {i}"
        if shared_pool is None:
            pool.release()

    with ThreadPoolExecutor(max_workers=2) as workers:
        tasks = [workers.submit(transfer, i, device) for i, device in enumerate(devices)]
        for task in tasks:
            task.result()


def test_shared_staging_pool_b2():
    pool = kvio.StagingPool(0, 8 << 20, 8 << 20)
    _check_concurrent_b2((0, 0), 8, pool)
    pool.release()
    print("  [PASS] Shared StagingPool B2 duplex, 2 threads and streams x 8 iterations: 0 byte differences")


def test_staging_slot_pool_release():
    pool = kvio.StagingSlotPool(0, num_slots=1, gpu_staging_bytes=256)
    leased = threading.Event()
    release_started = threading.Event()
    leave_lease = threading.Event()

    def use_slot():
        stream = torch.musa.Stream(device=0)
        with pool.lease(stream) as slot:
            buf = slot.get_gpu_buf()
            leased.set()
            assert leave_lease.wait(10), "Lease holder timed out"
            assert slot.get_gpu_buf() is buf, "release() replaced a buffer under an active lease"
            with torch.musa.stream(stream):
                buf.fill_(17)

    def release_pool():
        release_started.set()
        pool.release()

    with ThreadPoolExecutor(max_workers=2) as workers:
        holder = workers.submit(use_slot)
        try:
            assert leased.wait(10), "Slot acquisition timed out"
            releaser = workers.submit(release_pool)
            assert release_started.wait(10), "Release did not start"
            try:
                releaser.result(timeout=0.2)
            except TimeoutError:
                pass
            else:
                raise AssertionError("release() returned while a slot was leased")
        finally:
            leave_lease.set()
        holder.result(timeout=10)
        releaser.result(timeout=10)
    with pool.lease() as slot:
        slot.get_gpu_buf()
    pool.release()
    print("  [PASS] StagingSlotPool release waits for the active lease and the pool remains reusable")


def test_non_default_device():
    if torch.musa.device_count() < 2:
        print("  [SKIP] Non-default-device checks require two MUSA GPUs")
        return
    torch.musa.set_device(0)
    rng = np.random.default_rng(36)
    src = kvio.alloc_pinned_tensor((48, 1024), torch.int8)
    src.numpy()[:] = rng.integers(-128, 128, size=src.shape, dtype=np.int8)
    out = kvio.alloc_pinned_tensor(src.shape, torch.int8)
    gpu = torch.empty_like(src, device="musa:1")
    h_contiguous = np.arange(32)
    h_scattered = rng.permutation(48)[:32]
    g_ids = rng.permutation(48)[:32]
    stream1 = torch.musa.Stream(device=1)

    for stream in (None, stream1):
        for name, transfer, h_ids in (
            ("A", kvio.transfer_kv_pages_coalesced, h_contiguous),
            ("B1", kvio.transfer_kv_pages_staged, h_contiguous),
            ("B2", kvio.transfer_kv_pages_staged, h_scattered),
        ):
            out.zero_()
            gpu.zero_()
            torch.musa.synchronize(1)
            transfer(src, gpu, h_ids, g_ids, stream=stream)
            assert torch.musa.current_device() == 0
            torch.musa.synchronize(1)
            assert torch.equal(gpu.cpu()[g_ids], src[h_ids]), f"Mode {name} H2D mismatch on musa:1"
            transfer(gpu, out, g_ids, h_ids, stream=stream)
            assert torch.musa.current_device() == 0
            torch.musa.synchronize(1)
            assert torch.equal(out[h_ids], src[h_ids]), f"Mode {name} D2H mismatch on musa:1"

    peer = src.to("musa:0")
    kvio.transfer_kv_pages_coalesced(peer, gpu, h_scattered, g_ids, stream=stream1)
    stream1.synchronize()
    assert torch.equal(gpu.cpu()[g_ids], src[h_scattered]), "Peer D2D mismatch on musa:1"

    try:
        kvio.transfer_kv_pages_coalesced(src, gpu, h_contiguous, g_ids, stream=torch.musa.Stream(device=0))
    except ValueError as exc:
        assert "Stream device" in str(exc)
    else:
        raise AssertionError("Accepted a musa:0 stream for a musa:1 transfer")

    for d2h, host in ((False, src), (True, out)):
        if d2h:
            out.zero_()
        else:
            gpu.zero_()
            torch.musa.synchronize(1)
        handler = kvio.MusaKVOffloadingHandler([gpu], [host], gpu_to_cpu=d2h, mode="staged", num_streams=1)
        ids = (g_ids, h_scattered) if d2h else (h_scattered, g_ids)
        for job in range(2):
            assert handler.transfer_async(job, *ids)
        assert torch.musa.current_device() == 0
        handler.wait([0, 1], host_sync=False)
        torch.musa.synchronize(1)
        assert [record["job_id"] for record in handler.get_finished()] == [0, 1]
        actual = out[h_scattered] if d2h else gpu.cpu()[g_ids]
        assert torch.equal(actual, src[h_scattered])
        handler.shutdown()

    n_layers = 3
    host_layers = [kvio.alloc_pinned_tensor((2, 32, 1, 1, 1024), torch.int8) for _ in range(n_layers)]
    host_out = [kvio.alloc_pinned_tensor(layer.shape, layer.dtype) for layer in host_layers]
    gpu_layers = [tuple(torch.empty((48, 1, 1, 1024), dtype=torch.int8, device="musa:1") for _ in range(2))
                  for _ in range(n_layers)]
    for layer in host_layers:
        layer.numpy()[:] = rng.integers(-128, 128, size=layer.shape, dtype=np.int8)
    prefetcher = kvio.AsyncLayerwiseKVPrefetcher(n_layers, 32, 1, 1, 1024, dtype=torch.int8, device=1)

    def compute(_, k, v):
        k.bitwise_not_()
        v.bitwise_not_()

    g_ids_d = torch.from_numpy(g_ids).to("musa:1")
    for stream, overlap, device_ids in ((None, True, None), (stream1, False, g_ids_d)):
        for layer in host_out:
            layer.zero_()
        prefetcher.run_prefetch_pipeline(
            host_layers, compute, gpu_paged_kv_layers=gpu_layers, dst_page_ids_h=g_ids,
            dst_page_ids_d=device_ids, compute_stream=stream, overlap=overlap,
        )
        prefetcher.run_offload_pipeline(
            gpu_layers, host_out, compute, src_page_ids_h=g_ids, src_page_ids_d=device_ids,
            compute_stream=stream, overlap=overlap,
        )
        assert torch.musa.current_device() == 0
        torch.musa.synchronize(1)
        assert all(torch.equal(src, dst) for src, dst in zip(host_layers, host_out))
    print("  [PASS] musa:1 with current_device=0: A/B1/B2 H2D and D2H, peer D2D, handler, and Mode C")


def test_concurrent_multi_gpu_b2():
    if torch.musa.device_count() < 2:
        print("  [SKIP] Concurrent multi-GPU B2 requires two MUSA GPUs")
        return
    _check_concurrent_b2((0, 1), 24)
    print("  [PASS] Concurrent B2 on musa:0 and musa:1, 2 threads x 24 iterations: 0 crashes, 0 byte differences")


def test_jit_fallback():
    script = """
import torch
import torch_musa
from musa_kvcacheio import alloc_pinned_tensor, transfer_kv_pages_coalesced
src = alloc_pinned_tensor((1, 32), torch.uint8).fill_(133)
dst = torch.zeros(src.shape, dtype=src.dtype, device="musa:0")
transfer_kv_pages_coalesced(src, dst, [0], [0])
torch.musa.synchronize(0)
assert torch.equal(src, dst.cpu())
"""
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / "musa_kvcacheio"
        shutil.copytree(Path(__file__).resolve().parent, package, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        cache_dir = Path(tmp) / "cache"
        env = {**os.environ, "PYTHONPATH": tmp, "S5000_CACHE_DIR": str(cache_dir)}
        in_place = package / "libmusa_kvcacheio.so"

        def copy_with_jit():
            return subprocess.run(
                [sys.executable, "-c", script], cwd=tmp, env=env, check=True, timeout=90,
                stdout=subprocess.PIPE, text=True,
            ).stdout

        with ThreadPoolExecutor(max_workers=2) as workers:
            builds = list(workers.map(lambda _: copy_with_jit(), range(2)))
        assert sum(output.count("Built ") for output in builds) == 1
        so_files = list((cache_dir / "musa_kvcacheio").glob("libmusa_kvcacheio_*.so"))
        assert len(so_files) == 1 and not in_place.exists()
        cached = so_files[0]
        mtime = cached.stat().st_mtime_ns
        in_place.write_bytes(b"stale library")
        os.utime(in_place, (0, 0))
        copy_with_jit()
        assert cached.stat().st_mtime_ns == mtime
        assert in_place.read_bytes() == b"stale library"
    print("  [PASS] Auto-JIT handles missing and stale libraries, builds once across processes, and reuses the cache")


if __name__ == "__main__":
    test_mode_a_and_b()
    test_strided_and_adapters()
    test_mode_c_48layer_race_free()
    test_concurrent_duplex_handlers()
    test_shared_staging_pool_b2()
    test_staging_slot_pool_release()
    test_non_default_device()
    test_concurrent_multi_gpu_b2()
    test_jit_fallback()
    print("\nALL CORRECTNESS & RACE-FREEDOM TESTS PASSED 100%!")
