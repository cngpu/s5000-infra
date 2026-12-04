from __future__ import annotations

import builtins
import ctypes as C
import importlib.util
import logging
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from s5000_opt import sglang_patch

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "env,default,filename",
    [
        (
            "SGLANG_SOURCE",
            "/sgl-workspace/sglang",
            "0004-sglang-musa-hicache-mp31.patch",
        ),
        (
            "MOONCAKE_SOURCE",
            "/sgl-workspace/Mooncake",
            "0005-mooncake-musa52-and-ipc.patch",
        ),
    ],
)
def test_upstream_patch_applies(env, default, filename):
    source = Path(os.getenv(env, default))
    if not (source / ".git").exists():
        pytest.skip(f"{source} is unavailable")
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "apply",
            "--check",
            str(ROOT / "patches" / filename),
        ],
        check=True,
    )


def test_install_idempotent(monkeypatch):
    monkeypatch.delenv("S5000_OPT_ENABLE", raising=False)
    monkeypatch.setattr(sglang_patch, "_FINDER", None)
    monkeypatch.setattr(sys, "meta_path", sys.meta_path[:])
    assert not sglang_patch.install()

    monkeypatch.setenv("S5000_OPT_ENABLE", "1")
    monkeypatch.setenv("S5000_OPT_SGLANG_MOONCAKE", "0")
    assert sglang_patch.install()
    finder = sglang_patch._FINDER
    assert sglang_patch.install()
    assert sys.meta_path.count(finder) == 1


def test_graph_budget(monkeypatch):
    sglang_patch.reset_graph_budget()
    monkeypatch.setattr(sglang_patch, "_mp31", lambda _device=None: True)
    graph_module = ModuleType(sglang_patch._DECODE)
    graph_module.should_record_nolora_graph = lambda: False
    graph_module.get_batch_sizes_to_capture = lambda runner: (runner.sizes, [1, 2, 3])
    sglang_patch._patch_decode(graph_module)

    piecewise_inputs = []
    module = ModuleType(sglang_patch._MODEL)

    class ModelRunner:
        def init_piecewise_cuda_graphs(self):
            piecewise_inputs.extend(self.server_args.piecewise_cuda_graph_tokens)

    module.ModelRunner = ModelRunner
    sglang_patch._patch_piecewise(module)
    backend = SimpleNamespace(is_deepep=lambda: False, is_mooncake=lambda: False)
    piecewise = SimpleNamespace(
        get_moe_a2a_backend=lambda: backend,
        require_gathered_buffer=lambda args: True,
        get_attention_tp_size=lambda: 2,
        get_attention_cp_size=lambda: 1,
    )
    monkeypatch.setitem(sys.modules, sglang_patch._PIECEWISE, piecewise)

    runner = ModelRunner()
    runner.device = "musa"
    runner.gpu_id = 0
    runner.sizes = list(range(1, 2001))
    runner.model_config = SimpleNamespace(num_hidden_layers=48)
    runner.server_args = SimpleNamespace(
        enable_pdmux=False,
        disable_piecewise_cuda_graph=False,
        enable_breakable_cuda_graph=False,
        piecewise_cuda_graph_tokens=list(range(1, 257)),
    )
    selected, compiled = graph_module.get_batch_sizes_to_capture(runner)
    assert len(selected) == 1750
    assert (selected[0], selected[-1]) == (1, 2000)
    assert compiled == [size for size in [1, 2, 3] if size in selected]

    runner.graph_runner = SimpleNamespace(graphs=dict.fromkeys(range(50)))
    runner.init_piecewise_cuda_graphs()
    assert 50 + 49 * len(piecewise_inputs) <= 1750
    assert (piecewise_inputs[0], piecewise_inputs[-1]) == (2, 256)
    assert all(size % 2 == 0 for size in piecewise_inputs)
    assert runner.server_args.piecewise_cuda_graph_tokens == list(range(1, 257))
    sglang_patch.reset_graph_budget()


def test_graph_budget_edge_cases(monkeypatch, caplog):
    sglang_patch.reset_graph_budget()
    monkeypatch.setattr(sglang_patch, "_mp31", lambda _device=None: True)

    # 1. slots == 0 in _patch_decode must clamp to [sizes[0]] and warn (never fall back to full sizes)
    gm = ModuleType(sglang_patch._DECODE)
    gm.should_record_nolora_graph = lambda: True
    gm.get_stream_groups = lambda: list(range(1000))  # replicas = 2000 > 1750
    gm.get_batch_sizes_to_capture = lambda runner: (runner.sizes, [1, 2, 4])
    sglang_patch._patch_decode(gm)
    r_zero = SimpleNamespace(
        device="musa",
        gpu_id=0,
        sizes=[1, 2, 4, 8, 16],
        server_args=SimpleNamespace(enable_pdmux=True),
    )
    with caplog.at_level(logging.WARNING, logger="s5000_opt.sglang_patch"):
        sel, comp = gm.get_batch_sizes_to_capture(r_zero)
    assert sel == [1]
    assert comp == [1]
    assert "exhausted" in caplog.text

    # 2. Shared budget across target + EAGLE draft runner with speculative_num_steps > 1
    sglang_patch.reset_graph_budget()
    gm2 = ModuleType(sglang_patch._DECODE)
    gm2.should_record_nolora_graph = lambda: False
    gm2.get_batch_sizes_to_capture = lambda runner: (runner.sizes, [])
    sglang_patch._patch_decode(gm2)
    target = SimpleNamespace(
        device="musa",
        gpu_id=0,
        sizes=list(range(1, 1001)),
        is_draft_worker=False,
        server_args=SimpleNamespace(enable_pdmux=False),
    )
    draft = SimpleNamespace(
        device="musa",
        gpu_id=0,
        sizes=list(range(1, 501)),
        is_draft_worker=True,
        server_args=SimpleNamespace(enable_pdmux=False, speculative_num_steps=4),
    )
    t_sel, _ = gm2.get_batch_sizes_to_capture(target)
    d_sel, _ = gm2.get_batch_sizes_to_capture(draft)
    assert len(t_sel) == 1000
    assert len(t_sel) + 4 * len(d_sel) <= 1750

    # 3. _patch_piecewise when piecewise_cuda_graph_runner is not yet in sys.modules
    #    (dynamic import), num_attention_layers > num_hidden_layers, multimodal text_config,
    #    pp_size > 1, and enable_breakable_cuda_graph=True with DeepEP + tp=2.
    sglang_patch.reset_graph_budget()
    pw_mod = SimpleNamespace(
        get_moe_a2a_backend=lambda: SimpleNamespace(
            is_deepep=lambda: True, is_mooncake=lambda: False
        ),
        require_gathered_buffer=lambda args: True,
        get_attention_tp_size=lambda: 2,
        get_attention_cp_size=lambda: 1,
    )
    monkeypatch.delitem(sys.modules, sglang_patch._PIECEWISE, raising=False)
    real_import_module = sglang_patch.importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name == sglang_patch._PIECEWISE:
            return pw_mod
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(sglang_patch.importlib, "import_module", fake_import)

    captured = []
    mm = ModuleType(sglang_patch._MODEL)

    class MR:
        def init_piecewise_cuda_graphs(self):
            captured.clear()
            captured.extend(self.server_args.piecewise_cuda_graph_tokens)

    mm.ModelRunner = MR
    sglang_patch._patch_piecewise(mm)

    # 3a. breakable + DeepEP + tp=2 + num_attention_layers=96 (2x48)
    r_pw = MR()
    r_pw.device = "musa"
    r_pw.gpu_id = 0
    r_pw.graph_runner = SimpleNamespace(graphs=dict.fromkeys(range(50)))
    r_pw.model_config = SimpleNamespace(num_hidden_layers=48, num_attention_layers=96)
    r_pw.server_args = SimpleNamespace(
        disable_piecewise_cuda_graph=False,
        enable_breakable_cuda_graph=True,
        pp_size=1,
        piecewise_cuda_graph_tokens=list(range(1, 101)),
    )
    r_pw.init_piecewise_cuda_graphs()
    # graphs_per_size = (96 + 1) + 96 (DeepEP) = 193; available = 1700 -> <= 8 sizes
    assert 50 + 193 * len(captured) <= 1750
    assert len(captured) == 8
    assert all(x % 2 == 0 for x in captured)

    # 3b. Multimodal hf_config.text_config fallback + pp_size=2
    sglang_patch.reset_graph_budget()
    r_mm = MR()
    r_mm.device = "musa"
    r_mm.gpu_id = 1
    r_mm.graph_runner = SimpleNamespace(graphs=dict.fromkeys(range(20)))
    r_mm.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=64))
    )
    r_mm.server_args = SimpleNamespace(
        disable_piecewise_cuda_graph=False,
        enable_breakable_cuda_graph=False,
        pp_size=2,
        piecewise_cuda_graph_tokens=list(range(2, 202, 2)),
    )
    r_mm.init_piecewise_cuda_graphs()
    # local_layers = 64 / 2 = 32; graphs_per_size = (32 + 1) + 32 (DeepEP) = 65; available = 1730 -> 26
    assert 20 + 65 * len(captured) <= 1750
    assert len(captured) == 26
    sglang_patch.reset_graph_budget()


def test_mooncake_path_discovery_and_wheel_lock(monkeypatch, tmp_path, caplog):
    # 1. Missing/unbuilt S5000_MOONCAKE_PATH logs explicit WARNING
    monkeypatch.delitem(sys.modules, "mooncake.engine", raising=False)
    monkeypatch.setenv("S5000_MOONCAKE_PATH", str(tmp_path / "missing"))
    sglang_patch.reset_call_counts()
    with caplog.at_level(logging.WARNING, logger="s5000_opt.sglang_patch"):
        sglang_patch._prepend_mooncake_path()
    assert "does not contain a built mooncake/engine*.so" in caplog.text
    assert sglang_patch.get_call_counts().get("mooncake_path", 0) == 0

    # 2. Wheel unpack works via stdlib fcntl.flock even when tvm_ffi is unavailable
    wheel = tmp_path / "mooncake_transfer_engine-0.3.7-cp310-cp310-linux_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as zf:
        zf.writestr("mooncake/__init__.py", "")
        zf.writestr("mooncake/engine.so", b"stub")

    monkeypatch.setenv("S5000_BUILD_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("S5000_MOONCAKE_PATH", str(wheel))
    monkeypatch.setattr(sys, "path", sys.path[:])

    orig_import = builtins.__import__

    def block_tvm_ffi(name, *args, **kwargs):
        if name.startswith("tvm_ffi"):
            raise ModuleNotFoundError("blocked tvm_ffi")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_tvm_ffi)
    sglang_patch._prepend_mooncake_path()
    assert sglang_patch.get_call_counts()["mooncake_path"] == 1
    assert (Path(sys.path[0]) / "mooncake" / "engine.so").is_file()

    # 3. Already-imported mooncake.engine logs WARNING and skips override
    caplog.clear()
    fake_eng = ModuleType("mooncake.engine")
    fake_eng.__file__ = "/stale/mooncake/engine.so"
    monkeypatch.setitem(sys.modules, "mooncake.engine", fake_eng)
    with caplog.at_level(logging.WARNING, logger="s5000_opt.sglang_patch"):
        sglang_patch._prepend_mooncake_path()
    assert "already imported" in caplog.text


def test_hicache_mp31_does_not_fallback_to_ptx(monkeypatch):
    monkeypatch.setattr(sglang_patch, "_mp31", lambda _device=None: True)
    called_original = False

    def original_jit(**kwargs):
        nonlocal called_original
        called_original = True
        return "ptx"

    fake_hicache = ModuleType(sglang_patch._HICACHE)
    fake_hicache.cache_once = lambda fn: fn
    fake_hicache._jit_hicache_module = original_jit
    fake_hicache.can_use_hicache_jit_kernel = lambda **kw: True
    sglang_patch._patch_hicache(fake_hicache)

    fake_pkg = ModuleType("kernels.sglang_hicache")

    def boom(**kwargs):
        raise RuntimeError("synthetic MUSA JIT failure")

    fake_pkg.load_hicache_module = boom
    monkeypatch.setitem(sys.modules, "kernels.sglang_hicache", fake_pkg)

    with pytest.raises(RuntimeError, match="synthetic MUSA JIT failure"):
        fake_hicache._jit_hicache_module(element_size=1024, unroll=2, block_quota=2)
    assert not called_original


@pytest.fixture(scope="module")
def musa():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchada")
    if not sglang_patch._mp31():
        pytest.skip("requires an mp_31 MUSA GPU")
    pytest.importorskip("sglang")
    return torch


@pytest.mark.parametrize("mla,layers", [(False, 1), (False, 4), (True, 1), (True, 4)])
@pytest.mark.parametrize(
    "dtype,index_dtype", [("bfloat16", "int64"), ("float16", "int32")]
)
def test_hicache_bit_exact(musa, mla, layers, dtype, index_dtype):
    from kernels.sglang_hicache import load_hicache_module

    benchmark = (
        ROOT / "benchmarks/track4_sglang_mooncake/bench_sglang_hicache_and_mooncake.py"
    )
    spec = importlib.util.spec_from_file_location("track_b_benchmark", benchmark)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    width = 576 if mla else 256
    module = load_hicache_module(
        element_size=width * 2, unroll=1 if mla else 4, block_quota=2
    )
    for direction in ("d2d", "h2d", "d2h"):
        launch, _, verify, _ = bench.hicache_case(
            musa,
            module,
            mla=mla,
            layers=layers,
            rows=32,
            width=width,
            dtype=getattr(musa, dtype),
            id_dtype=getattr(musa, index_dtype),
            count=11,
            direction=direction,
            page_first=True,
        )
        launch()
        verify()

    # Zero-length indices (L = 0) across all 4 entrypoints
    empty = musa.empty((0,), dtype=getattr(musa, index_dtype), device="musa:0")
    buf = musa.zeros((4, width), dtype=getattr(musa, dtype), device="musa:0")
    ptrs = musa.tensor([buf.data_ptr()], dtype=musa.uint64, device="musa:0")
    stride = width * buf.element_size()
    module.launch_one(buf, buf, empty, buf, buf, empty)
    module.launch_one_mla(buf, empty, buf, empty)
    module.launch_all(ptrs, ptrs, empty, ptrs, ptrs, empty, stride, stride)
    module.launch_all_mla(ptrs, empty, ptrs, empty, stride, stride)
    musa.musa.synchronize(0)


def test_hicache_non_default_gpu_and_cross_device_guard(musa):
    if musa.musa.device_count() < 2:
        pytest.skip("requires at least 2 MUSA GPUs")

    from kernels.sglang_hicache import load_hicache_module

    mod = load_hicache_module(element_size=1024, unroll=2, block_quota=2)
    musa.musa.set_device(0)
    k_src = musa.randint(-100, 100, (16, 512), dtype=musa.int16, device="musa:1").to(
        musa.bfloat16
    )
    v_src = musa.randint(-100, 100, (16, 512), dtype=musa.int16, device="musa:1").to(
        musa.bfloat16
    )
    k_dst = musa.zeros_like(k_src)
    v_dst = musa.zeros_like(v_src)
    s_idx = musa.tensor([0, 3, 7, 15], dtype=musa.int64, device="musa:1")
    d_idx = musa.tensor([14, 2, 9, 1], dtype=musa.int64, device="musa:1")
    kp_s = musa.tensor([k_src.data_ptr()], dtype=musa.uint64, device="musa:1")
    vp_s = musa.tensor([v_src.data_ptr()], dtype=musa.uint64, device="musa:1")
    kp_d = musa.tensor([k_dst.data_ptr()], dtype=musa.uint64, device="musa:1")
    vp_d = musa.tensor([v_dst.data_ptr()], dtype=musa.uint64, device="musa:1")

    for fn, check_v in [
        (lambda: mod.launch_one(k_dst, v_dst, d_idx, k_src, v_src, s_idx), True),
        (lambda: mod.launch_one_mla(k_dst, d_idx, k_src, s_idx), False),
        (lambda: mod.launch_all(kp_d, vp_d, d_idx, kp_s, vp_s, s_idx, 1024, 1024), True),
        (lambda: mod.launch_all_mla(kp_d, d_idx, kp_s, s_idx, 1024, 1024), False),
    ]:
        k_dst.zero_()
        v_dst.zero_()
        musa.musa.synchronize(1)
        musa.musa.set_device(0)
        fn()
        assert musa.musa.current_device() == 0
        musa.musa.synchronize(1)
        assert musa.equal(k_dst[d_idx], k_src[s_idx])
        if check_v:
            assert musa.equal(v_dst[d_idx], v_src[s_idx])

    k0 = musa.zeros((16, 512), dtype=musa.bfloat16, device="musa:0")
    v0 = musa.zeros((16, 512), dtype=musa.bfloat16, device="musa:0")
    idx0 = musa.tensor([0, 3, 7, 15], dtype=musa.int64, device="musa:0")
    with pytest.raises(RuntimeError, match="device_id"):
        mod.launch_one(k0, v0, idx0, k_src, v_src, idx0)
    with pytest.raises(RuntimeError, match="device_id"):
        mod.launch_one_mla(k0, idx0, k_src, idx0)
    musa.musa.synchronize(0)
    musa.musa.synchronize(1)


def test_hicache_runtime_install(musa, monkeypatch):
    from sglang.jit_kernel import hicache

    monkeypatch.setenv("S5000_OPT_ENABLE", "1")
    monkeypatch.setenv("S5000_OPT_SGLANG_MOONCAKE", "0")
    monkeypatch.setattr(sglang_patch, "_FINDER", None)
    monkeypatch.setattr(hicache, "_jit_hicache_module", hicache._jit_hicache_module)
    monkeypatch.setattr(
        hicache, "can_use_hicache_jit_kernel", hicache.can_use_hicache_jit_kernel
    )
    monkeypatch.setattr(sys, "meta_path", sys.meta_path[:])
    assert sglang_patch.install()
    assert hicache.can_use_hicache_jit_kernel(element_size=1024)
    assert not hicache.can_use_hicache_jit_kernel(element_size=1025)
    i = musa.tensor([0, 2], device="musa")
    src = musa.full((3, 512), 4, device="musa", dtype=musa.float16)
    dst = musa.zeros_like(src)
    sglang_patch.reset_call_counts()
    hicache.transfer_hicache_one_layer_mla(dst, i, src, i)
    musa.musa.synchronize()
    assert musa.equal(dst[i], src[i])
    assert sglang_patch.get_call_counts()["hicache_launch_one_mla"] == 1


def test_mooncake_import(musa):
    if not os.getenv("S5000_MOONCAKE_PATH"):
        pytest.skip("set S5000_MOONCAKE_PATH to the rebuilt package directory")
    sglang_patch._prepend_mooncake_path()
    assert importlib.util.find_spec("mooncake.engine") is not None
    from mooncake import engine

    assert (
        Path(engine.__file__)
        .resolve()
        .is_relative_to(Path(os.environ["S5000_MOONCAKE_PATH"]).resolve())
    )
    assert callable(engine.TransferEngine)


def _ipc_peer_worker(pipe, peer_dev: int, mooncake_path: str):
    if mooncake_path not in sys.path:
        sys.path.insert(0, mooncake_path)
    import torch
    import torch_musa  # noqa: F401
    from mooncake.engine import TransferEngine

    lib = C.CDLL("libmusart.so.5")

    def mcall(name, *args):
        rc = getattr(lib, name)(*args)
        if rc != 0:
            raise RuntimeError(f"{name} failed with {rc}")

    def alloc_gpu(sz):
        mcall("musaSetDevice", C.c_int(peer_dev))
        p = C.c_void_p()
        mcall("musaMalloc", C.byref(p), C.c_size_t(sz))
        return p.value

    def memset_gpu(ptr, val, sz):
        mcall("musaSetDevice", C.c_int(peer_dev))
        mcall("musaMemset", C.c_void_p(ptr), C.c_int(val), C.c_size_t(sz))
        mcall("musaDeviceSynchronize")

    def read_gpu(ptr, sz):
        mcall("musaSetDevice", C.c_int(peer_dev))
        buf = C.create_string_buffer(sz)
        mcall("musaMemcpy", buf, C.c_void_p(ptr), C.c_size_t(sz), C.c_int(2))
        return buf.raw

    def free_gpu(ptr):
        mcall("musaSetDevice", C.c_int(peer_dev))
        mcall("musaFree", C.c_void_p(ptr))

    try:
        torch.musa.set_device(peer_dev)
        eng = TransferEngine()
        assert eng.initialize("127.0.0.1", "P2PHANDSHAKE", "nvlink", "") == 0
        pipe.send(("ready", f"127.0.0.1:{eng.get_rpc_port()}"))
        bufs: dict[str, tuple[int, int]] = {}
        tensors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        while True:
            cmd = pipe.recv()
            if cmd is None:
                break
            op = cmd[0]
            if op == "alloc":
                p = alloc_gpu(cmd[2])
                bufs[cmd[1]] = (p, cmd[2])
                pipe.send(("ok", p))
            elif op == "memset":
                memset_gpu(cmd[1], cmd[2], cmd[3])
                pipe.send(("ok", 0))
            elif op == "read_sample":
                raw = read_gpu(cmd[1], cmd[2])
                pipe.send(("ok", (raw[0], raw[-1], len(set(raw)))))
            elif op == "reg":
                pipe.send(("ok", eng.register_memory(cmd[1], cmd[2])))
            elif op == "unreg":
                pipe.send(("ok", eng.unregister_memory(cmd[1])))
            elif op == "free":
                p, _ = bufs.pop(cmd[1])
                free_gpu(p)
                pipe.send(("ok", 0))
            elif op == "torch_pair":
                torch.musa.set_device(peer_dev)
                t1 = torch.full(
                    (1024 * 1024,), 0x11, dtype=torch.uint8, device=f"musa:{peer_dev}"
                )
                t2 = torch.full(
                    (1024 * 1024,), 0x22, dtype=torch.uint8, device=f"musa:{peer_dev}"
                )
                torch.musa.synchronize(peer_dev)
                rc1 = eng.register_memory(t1.data_ptr(), t1.nbytes)
                rc2 = eng.register_memory(t2.data_ptr(), t2.nbytes)
                tensors["pair"] = (t1, t2)
                pipe.send(("ok", (t1.data_ptr(), t2.data_ptr(), t1.nbytes, rc1, rc2)))
            elif op == "torch_pair_check":
                t1, t2 = tensors["pair"]
                torch.musa.synchronize(peer_dev)
                pipe.send(
                    (
                        "ok",
                        (
                            int(t1[0].item()),
                            int(t1[-1].item()),
                            int(t2[0].item()),
                            int(t2[-1].item()),
                        ),
                    )
                )
            elif op == "torch_pair_unreg":
                t1, t2 = tensors.pop("pair")
                eng.unregister_memory(t1.data_ptr())
                eng.unregister_memory(t2.data_ptr())
                pipe.send(("ok", 0))
        del eng
    except Exception:  # noqa: BLE001
        pipe.send(("err", traceback.format_exc()))
    finally:
        pipe.close()


def test_mooncake_musa_ipc_subslice_invalidation_and_batch(musa):
    mc_path = os.getenv("S5000_MOONCAKE_PATH")
    if not mc_path:
        pytest.skip("set S5000_MOONCAKE_PATH to the rebuilt package directory")
    if musa.musa.device_count() < 2:
        pytest.skip("requires at least 2 MUSA GPUs")

    sglang_patch._prepend_mooncake_path()
    from mooncake.engine import TransferEngine

    lib = C.CDLL("libmusart.so.5")

    def mcall(name, *args):
        rc = getattr(lib, name)(*args)
        if rc != 0:
            raise RuntimeError(f"{name} failed with {rc}")

    def get_dev():
        d = C.c_int(-1)
        mcall("musaGetDevice", C.byref(d))
        return d.value

    def read_gpu0(ptr, sz):
        mcall("musaSetDevice", C.c_int(0))
        buf = C.create_string_buffer(sz)
        mcall("musaMemcpy", buf, C.c_void_p(ptr), C.c_size_t(sz), C.c_int(2))
        return buf.raw

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_ipc_peer_worker, args=(child, 1, mc_path))
    proc.start()
    child.close()

    def rpc(cmd):
        parent.send(cmd)
        assert parent.poll(30), f"peer timed out on {cmd}"
        tag, val = parent.recv()
        if tag == "err":
            raise RuntimeError(val)
        return val

    local_ptr = C.c_void_p()
    eng = None
    try:
        assert parent.poll(30)
        tag, addr = parent.recv()
        assert tag == "ready", (tag, addr)

        mcall("musaSetDevice", C.c_int(0))
        mcall("musaMalloc", C.byref(local_ptr), C.c_size_t(16 * 1024 * 1024))
        eng = TransferEngine()
        assert eng.initialize("127.0.0.1", "P2PHANDSHAKE", "nvlink", "") == 0
        assert eng.register_memory(local_ptr.value, 16 * 1024 * 1024) == 0

        # P0-2a: Native sub-slice base + 1 MiB must not corrupt base + 0 MiB sentinel
        base = rpc(("alloc", "big", 16 * 1024 * 1024))
        rpc(("memset", base, 0xAA, 16 * 1024 * 1024))
        s1 = base + 1024 * 1024
        slen = 1024 * 1024
        assert rpc(("reg", s1, slen)) == 0
        mcall("musaMemset", local_ptr, C.c_int(0x55), C.c_size_t(slen))
        mcall("musaDeviceSynchronize")
        assert eng.transfer_sync_write(addr, local_ptr.value, s1, slen) == 0
        assert rpc(("read_sample", base, 4096)) == (0xAA, 0xAA, 1)
        assert rpc(("read_sample", s1, 4096)) == (0x55, 0x55, 1)
        assert rpc(("read_sample", s1 + slen, 4096)) == (0xAA, 0xAA, 1)

        # P0-3a: Post-handshake dynamic 2nd sub-slice + partial unregister refcount
        s2 = base + 4 * 1024 * 1024
        assert rpc(("reg", s2, slen)) == 0
        mcall("musaMemset", local_ptr, C.c_int(0x77), C.c_size_t(slen))
        mcall("musaDeviceSynchronize")
        assert eng.transfer_sync_write(addr, local_ptr.value, s2, slen) == 0
        assert rpc(("read_sample", s2, 4096)) == (0x77, 0x77, 1)
        assert rpc(("read_sample", s1, 4096)) == (0x55, 0x55, 1)
        assert rpc(("unreg", s1)) == 0
        assert eng.transfer_sync_read(addr, local_ptr.value, s1, 4096) != 0
        assert rpc(("unreg", s2)) == 0
        rpc(("free", "big"))

        # P0-2b: Two real PyTorch tensors sharing one Caching Allocator block
        p1, p2, nb, rc1, rc2 = rpc(("torch_pair",))
        assert rc1 == 0 and rc2 == 0
        mcall("musaMemset", local_ptr, C.c_int(0xAA), C.c_size_t(nb))
        mcall("musaDeviceSynchronize")
        assert eng.transfer_sync_write(addr, local_ptr.value, p1, nb) == 0
        mcall("musaMemset", local_ptr, C.c_int(0xBB), C.c_size_t(nb))
        mcall("musaDeviceSynchronize")
        assert eng.transfer_sync_write(addr, local_ptr.value, p2, nb) == 0
        assert rpc(("torch_pair_check",)) == (0xAA, 0xAA, 0xBB, 0xBB)
        rpc(("torch_pair_unreg",))

        # P0-3b: Unregister -> free -> realloc (same VA) -> re-register fresh data
        pA = rpc(("alloc", "A", 4 * 1024 * 1024))
        rpc(("memset", pA, 0x66, 4 * 1024 * 1024))
        assert rpc(("reg", pA, 4 * 1024 * 1024)) == 0
        assert eng.transfer_sync_read(addr, local_ptr.value, pA, 4096) == 0
        assert read_gpu0(local_ptr.value, 4096)[0] == 0x66
        assert rpc(("unreg", pA)) == 0
        rpc(("free", "A"))
        pB = rpc(("alloc", "B", 4 * 1024 * 1024))
        rpc(("memset", pB, 0x77, 4 * 1024 * 1024))
        assert rpc(("reg", pB, 4 * 1024 * 1024)) == 0
        mcall("musaMemset", local_ptr, C.c_int(0x00), C.c_size_t(4096))
        mcall("musaDeviceSynchronize")
        assert eng.transfer_sync_read(addr, local_ptr.value, pB, 4096) == 0
        assert read_gpu0(local_ptr.value, 4096)[0] == 0x77
        assert rpc(("unreg", pB)) == 0
        rpc(("free", "B"))

        # P1-1: Batch 64 x 64 KiB transfer throughput & device context preservation
        pBatch = rpc(("alloc", "batch", 8 * 1024 * 1024))
        rpc(("memset", pBatch, 0x00, 8 * 1024 * 1024))
        assert rpc(("reg", pBatch, 8 * 1024 * 1024)) == 0
        mcall("musaMemset", local_ptr, C.c_int(0x3C), C.c_size_t(4 * 1024 * 1024))
        mcall("musaDeviceSynchronize")
        srcs = [local_ptr.value + i * 65536 for i in range(64)]
        dsts = [pBatch + i * 65536 for i in range(64)]
        lens = [65536] * 64
        mcall("musaSetDevice", C.c_int(1))
        assert eng.batch_transfer_sync_write(addr, srcs, dsts, lens) == 0
        assert get_dev() == 1
        mcall("musaSetDevice", C.c_int(0))
        t0 = time.perf_counter()
        for _ in range(5):
            assert eng.batch_transfer_sync_write(addr, srcs, dsts, lens) == 0
        avg_s = (time.perf_counter() - t0) / 5
        gb_s = (4 * 1024 * 1024) / avg_s / 1e9
        assert rpc(("read_sample", pBatch + 63 * 65536, 4096)) == (0x3C, 0x3C, 1)
        assert gb_s >= 4.0, f"Batch NVLink IPC throughput regressed: {gb_s:.2f} GB/s"
        assert rpc(("unreg", pBatch)) == 0
        rpc(("free", "batch"))
    finally:
        if eng is not None and local_ptr.value:
            eng.unregister_memory(local_ptr.value)
        del eng
        if local_ptr.value:
            mcall("musaSetDevice", C.c_int(0))
            mcall("musaFree", local_ptr)
        try:
            parent.send(None)
        except (BrokenPipeError, EOFError):
            pass
        parent.close()
        proc.join(10)
        if proc.is_alive():
            proc.terminate()
            proc.join()
