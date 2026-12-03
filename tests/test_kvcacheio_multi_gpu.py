from __future__ import annotations

import threading
import numpy as np
import pytest
import torch

torch_musa = pytest.importorskip("torch_musa")

import kernels.musa_kvcacheio as kvio


def test_shared_staging_pool_dual_scattered_multithread():
    torch.musa.set_device(0)
    shared_pool = kvio.StagingPool(device=0)
    layers = 16
    pool_blocks = 256
    n = 128
    page_bytes = 8192
    rng = np.random.default_rng(20261202)
    d_gpu, h_gpu = np.split(rng.permutation(pool_blocks).astype(np.int64), 2)
    d_cpu, h_cpu = np.split(rng.permutation(pool_blocks).astype(np.int64), 2)

    cpu = torch.empty((layers, pool_blocks, page_bytes), dtype=torch.int8, pin_memory=True)
    cpu_np = cpu.numpy()
    cpu_np[:, h_cpu] = -53
    cpu_np[:, d_cpu] = 0
    gpu = torch.zeros((layers, pool_blocks, page_bytes), dtype=torch.int8, device="musa:0")
    gpu[:, d_gpu] = 37
    torch.musa.synchronize()

    s_a = torch.musa.Stream(device=0)
    s_b = torch.musa.Stream(device=0)
    g_l, c_l = list(gpu.unbind()), list(cpu.unbind())
    errs: list[Exception] = []

    def _d2h():
        try:
            for _ in range(4):
                kvio.transfer_kv_all_layer(g_l, c_l, d_gpu, d_cpu, io_backend="staged", stream=s_a, staging_pool=shared_pool)
        except Exception as exc:
            errs.append(exc)

    def _h2d():
        try:
            for _ in range(4):
                kvio.transfer_kv_all_layer(c_l, g_l, h_cpu, h_gpu, io_backend="staged", stream=s_b, staging_pool=shared_pool)
        except Exception as exc:
            errs.append(exc)

    t1 = threading.Thread(target=_d2h)
    t2 = threading.Thread(target=_h2d)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    s_a.synchronize()
    s_b.synchronize()
    shared_pool.release()

    assert not errs, f"Unexpected errors: {errs}"
    assert bool(np.all(cpu_np[:, d_cpu] == 37))
    assert bool((gpu[:, h_gpu] == -53).all().item())


def test_staging_slot_pool_release_waits_for_active_lease():
    slot_pool = kvio.StagingSlotPool(device=0, num_slots=2)
    entered = threading.Event()
    allow_exit = threading.Event()
    release_done = threading.Event()

    def _holder():
        with slot_pool.lease() as p:
            _ = p.get_gpu_buf(4096)
            entered.set()
            allow_exit.wait(timeout=5.0)

    t_hold = threading.Thread(target=_holder)
    t_rel = threading.Thread(target=lambda: (entered.wait(timeout=5.0), slot_pool.release(), release_done.set()))
    t_hold.start()
    t_rel.start()
    assert entered.wait(timeout=5.0)
    assert not release_done.wait(timeout=0.08), "release() returned while lease was still active!"
    allow_exit.set()
    t_hold.join(timeout=5.0)
    t_rel.join(timeout=5.0)
    assert release_done.is_set()


@pytest.mark.skipif(torch.musa.device_count() < 2, reason="Requires >= 2 MUSA GPUs")
def test_non_default_device_and_concurrent_dual_gpu_subcase_b2():
    torch.musa.set_device(0)
    rng = np.random.default_rng(4242)
    h_src = kvio.alloc_pinned_tensor((128, 8192), dtype=torch.int8)
    h_src.copy_(torch.randint(-100, 100, (128, 8192), dtype=torch.int8))
    g_dst1 = torch.zeros((128, 8192), dtype=torch.int8, device="musa:1")
    h_out = kvio.alloc_pinned_tensor((128, 8192), dtype=torch.int8)

    h_ids = rng.permutation(128)[:64].astype(np.int64)
    g_ids = rng.permutation(128)[:64].astype(np.int64)

    # 1. Explicit stream on musa:1 while current_device == 0
    s1 = torch.musa.Stream(device=1)
    kvio.transfer_kv_pages_staged([h_src], [g_dst1], h_ids, g_ids, stream=s1)
    s1.synchronize()
    assert torch.equal(g_dst1[g_ids].cpu(), h_src[h_ids])

    # 2. Implicit stream (stream=None) on musa:1 while current_device == 0
    h_out.zero_()
    kvio.transfer_kv_pages_staged([g_dst1], [h_out], g_ids, h_ids, stream=None)
    torch.musa.current_stream(1).synchronize()
    assert torch.equal(h_out[h_ids], h_src[h_ids])
    assert torch.musa.current_device() == 0

    # 3. Concurrent dual-GPU Subcase B2 (HostThreadPool stress test across musa:0 + musa:1)
    h0 = [kvio.alloc_pinned_tensor((256, 16384), torch.int8) for _ in range(12)]
    h1 = [kvio.alloc_pinned_tensor((256, 16384), torch.int8) for _ in range(12)]
    for t in h0:
        t.fill_(19)
    for t in h1:
        t.fill_(-41)
    with torch.musa.device(0):
        g0 = [torch.zeros((256, 16384), dtype=torch.int8, device="musa:0") for _ in range(12)]
        st0 = torch.musa.Stream(device=0)
        p0 = kvio.StagingPool(device=0)
    with torch.musa.device(1):
        g1 = [torch.zeros((256, 16384), dtype=torch.int8, device="musa:1") for _ in range(12)]
        st1 = torch.musa.Stream(device=1)
        p1 = kvio.StagingPool(device=1)

    p_h = rng.permutation(256)[:128].astype(np.int64)
    p_g = rng.permutation(256)[:128].astype(np.int64)
    errs: list[Exception] = []

    def _worker(h_l, g_l, st, pl):
        try:
            for _ in range(16):
                kvio.transfer_kv_all_layer(h_l, g_l, p_h, p_g, io_backend="staged", stream=st, staging_pool=pl)
            st.synchronize()
        except Exception as exc:
            errs.append(exc)

    th0 = threading.Thread(target=_worker, args=(h0, g0, st0, p0))
    th1 = threading.Thread(target=_worker, args=(h1, g1, st1, p1))
    th0.start()
    th1.start()
    th0.join()
    th1.join()
    p0.release()
    p1.release()

    assert not errs, f"Dual-GPU Subcase B2 errors: {errs}"
    assert all(bool((t[p_g].cpu() == 19).all()) for t in g0)
    assert all(bool((t[p_g].cpu() == -41).all()) for t in g1)
