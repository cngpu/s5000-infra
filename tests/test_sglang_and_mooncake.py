from __future__ import annotations

import importlib.util
import subprocess
import sys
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
    import os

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
    monkeypatch.setattr(sglang_patch, "_mp31", lambda _device: True)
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
    monkeypatch.setitem(
        sys.modules, "sglang.srt.model_executor.piecewise_cuda_graph_runner", piecewise
    )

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
    import os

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
