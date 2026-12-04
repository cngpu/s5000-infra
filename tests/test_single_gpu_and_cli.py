from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from s5000_opt import doctor, profiler, vllm_patch


def test_doctor_json_and_text(capsys):
    from s5000_opt.cli import main

    assert main(["doctor", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["versions"]["python"]
    assert "libmusart.so.5" in report["libraries"]
    assert report["gpu"]["device_count"] >= 0
    assert set(report["abi"]) == {"deep_ep", "mooncake"}
    assert "--tensor-parallel-size 1" in doctor.format_doctor(report)


@pytest.mark.parametrize(("package", "module", "patch"), [
    ("deep_ep", "deep_ep", "patches/0003"),
    ("mooncake", "mooncake.store", "patches/0005"),
])
def test_doctor_detects_stale_abi(monkeypatch, package, module, patch):
    monkeypatch.setattr(doctor, "_run", lambda *a, **kw: (None, "ImportError: libmusart.so.4: cannot open shared object file"))
    report = doctor._abi_probe(package, module, patch)
    assert report["status"] == "stale_musa_abi"
    assert patch in report["action"] and "S5000_OPT_ENABLE=1" in report["action"]


def test_profiler_uses_device_durations_and_graph_correlation():
    def kernel(name, duration, correlation):
        return {"cat": "kernel", "name": name, "dur": duration, "args": {"correlation": correlation}}

    eager = kernel("silu_and_mul_per_block_quant", 4, 6)
    graph = kernel("graph_kernel", 3, 7)
    events = [eager] * 100 + [graph] * 100 + [
        {"cat": "musa_runtime", "name": "musaLaunchKernel", "args": {"correlation": 6}},
        {"cat": "musa_runtime", "name": "musaGraphLaunch", "args": {"correlation": 7}},
        {"cat": "musa_runtime", "name": "musaMemcpy", "dur": 5000},
        {"cat": "gpu_memcpy", "name": "Memcpy PtoP", "dur": 100},
        kernel("rms_norm_kernel", 12, 8),
        kernel("per_token_group_quant", 12, 8),
    ]
    report = profiler._summarize(events, ["CPU", "PrivateUse1"])
    assert report["total_gpu_ms"] == pytest.approx(0.724)
    assert report["kernels"][0]["mean_gpu_us"] == 4
    assert report["kernels"][0]["calls"] == 100
    assert sum(k["gpu_percent"] for k in report["kernels"]) == pytest.approx(100)
    findings = {f["name"]: f for f in report["findings"]}
    assert findings["Eager Launch Cliff"]["evidence"] == ["silu_and_mul_per_block_quant"]
    assert "S5000_OPT_DISABLE_DEEPGEMM_FUSION" in findings["SwiGLU quantization fallback"]["action"]
    assert "Possible unfused RMSNorm and FP8 quantization" in findings
    assert "Possible serialized P2P copies" in findings


def test_profile_cli_passes_script_args_and_writes_full_json(tmp_path, monkeypatch, capsys):
    from s5000_opt.cli import main

    script = tmp_path / "example.py"
    script.write_text("import sys\nassert sys.argv[1:] == ['--flag', 'hello world']\n")
    original_argv = sys.argv
    original_path = sys.path

    def capturer(fn):
        fn()
        kernel = {"cat": "kernel", "name": "demo", "dur": 2}
        return profiler._summarize([kernel, {**kernel, "name": "another_kernel"}], ["CPU", "PrivateUse1"])

    monkeypatch.setattr(profiler, "profile_callable", capturer)
    output = tmp_path / "profile.json"
    assert main(["profile", "--top", "1", "--json-out", str(output), "--", str(script), "--flag", "hello world"]) == 0
    printed = capsys.readouterr().out
    assert "demo" in printed and "another_kernel" not in printed
    assert len(json.loads(output.read_text())["kernels"]) == 2
    assert sys.argv is original_argv
    assert sys.path is original_path


@pytest.mark.parametrize(("act", "norm", "bf16", "mp31", "row_major", "disabled", "expected"), [
    (True, True, True, True, True, None, ["silu", "rms"]),
    (False, True, True, True, True, None, ["rms"]),
    (True, False, True, True, True, None, ["silu"]),
    (True, True, False, True, True, None, []),
    (True, True, True, False, True, None, []),
    (True, True, True, True, False, None, []),
    (True, True, True, True, True, "S5000_OPT_DISABLE_DEEPGEMM_FUSION", []),
    (True, True, True, True, True, "S5000_OPT_DISABLE_POSTGRAD_FUSION", []),
])
def test_postgrad_configure_conditions(monkeypatch, act, norm, bf16, mp31, row_major, disabled, expected):
    config = SimpleNamespace(model_config=SimpleNamespace(dtype="bf16" if bf16 else "fp16"))
    monkeypatch.delenv("S5000_OPT_DISABLE_DEEPGEMM_FUSION", raising=False)
    monkeypatch.delenv("S5000_OPT_DISABLE_POSTGRAD_FUSION", raising=False)
    if disabled:
        monkeypatch.setenv(disabled, "1")

    in_context = []

    @contextmanager
    def set_config(cfg, *, check_compile):
        assert not check_compile
        in_context.append(cfg)
        try:
            yield
        finally:
            in_context.pop()

    class Silu:
        key = "silu"

        def __init__(self, cfg):
            assert in_context == [cfg]

    class RMS(Silu):
        key = "rms"

    class Manager:
        def __init__(self):
            self.passes = []

        def configure(self, cfg):
            assert cfg is config
            self.pass_config = SimpleNamespace(fuse_act_quant=act, fuse_norm_quant=norm)

    pm = SimpleNamespace(
        MusaPostGradPassManager=Manager, MusaSiluDeepGemmFusionPass=Silu,
        MusaRMSDeepGemmFusionPass=RMS, set_current_vllm_config=set_config,
        _has_validated_musa_device_capability=lambda: mp31,
        _use_row_major_activation_scales=lambda e8m0: row_major and not e8m0,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "vllm_musa.compilation.passes", SimpleNamespace(pass_manager=pm))
    vllm_patch._install_postgrad_fusion_patch()
    configure = Manager.configure
    vllm_patch._install_postgrad_fusion_patch()
    assert Manager.configure is configure
    manager = Manager()
    manager.configure(config)
    manager.configure(config)
    assert [p.key for p in manager.passes] == expected


def test_postgrad_cache_factor_distinguishes_opt_out(monkeypatch):
    factors = {}
    envs = SimpleNamespace(environment_variables=factors)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=envs))
    monkeypatch.delenv("S5000_OPT_DISABLE_DEEPGEMM_FUSION", raising=False)
    monkeypatch.delenv("S5000_OPT_DISABLE_POSTGRAD_FUSION", raising=False)

    class Platform:
        @classmethod
        def get_pass_manager_cls(cls):
            return "vllm_musa.compilation.passes.MusaPostGradPassManager"

    installs = []
    monkeypatch.setattr(vllm_patch, "_install_postgrad_fusion_patch", lambda: installs.append(True))
    monkeypatch.setattr(vllm_patch, "_install_deepgemm_op_hooks", lambda: True)
    vllm_patch._hook_postgrad_pass_manager(Platform)
    factor = factors["S5000_OPT_POSTGRAD_CACHE_VERSION"]
    assert factor() == "1"
    assert Platform.get_pass_manager_cls().endswith("MusaPostGradPassManager")
    monkeypatch.setenv("S5000_OPT_DISABLE_POSTGRAD_FUSION", "1")
    assert factor() == "off"
    Platform.get_pass_manager_cls()
    assert installs == [True]


@pytest.mark.parametrize(("file", "message"), [
    ("02_comm_mtlink_bench.py", "WORLD_SIZE=1"),
    ("06_car_vs_mccl_crossover.py", "WORLD_SIZE=1"),
    ("08_vllm_deepep_smoke.py", "WORLD_SIZE=2"),
])
def test_multigpu_benchmarks_report_bad_world_size(monkeypatch, file, message):
    monkeypatch.setenv("WORLD_SIZE", message.split("=")[1])
    repo = Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, str(repo / "microbench" / file)], capture_output=True, text=True)
    assert proc.returncode == 1
    assert message in proc.stderr


def test_live_profiler_captures_musa_kernels():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("MUSA device required")
    x = torch.ones(1024, device="musa")
    report = profiler.profile_callable(lambda: x + x)
    assert report["total_gpu_ms"] > 0
    assert set(report["activities"]) & {"PrivateUse1", "MUSA", "CUDA"}


@pytest.mark.parametrize("page_kib", [256, 512, 1536])
def test_live_kv_offload_page_boundary(page_kib):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    pytest.importorskip("vllm")
    if not torch.musa.is_available():
        pytest.skip("MUSA device required")
    import numpy as np
    from vllm.v1.kv_offload.base import CanonicalKVCacheRef, GPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler

    assert vllm_patch.install_kv_offload_patch()
    page = page_kib * 1024
    ids = np.arange(2, dtype=np.int64)
    gpu = torch.full((2, page), 23, dtype=torch.int8, device="musa")
    cpu = torch.zeros((2, page), dtype=torch.int8, pin_memory=True)
    spec = (GPULoadStoreSpec(block_ids=ids[::-1].copy(), group_sizes=(2,), block_indices=(0,)), CPULoadStoreSpec(block_ids=ids))
    handler = SingleDirectionOffloadingHandler([gpu], [cpu], 1, [[CanonicalKVCacheRef(0, page)]], gpu_to_cpu=True)
    before = vllm_patch.get_patch_stats()
    try:
        assert handler.transfer_async(1, spec)
        handler.wait({1})
        assert handler.get_finished()[0].success
        assert torch.equal(gpu.cpu(), cpu)
        after = vllm_patch.get_patch_stats()
        assert after["kv_offload_d2h"] - before["kv_offload_d2h"] == (page_kib <= 512)
        assert after["kv_offload_fallbacks"] - before["kv_offload_fallbacks"] == (page_kib > 512)
    finally:
        handler.shutdown()


def test_live_deepgemm_unaligned_views_fall_back():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    pytest.importorskip("vllm")
    if not torch.musa.is_available():
        pytest.skip("MUSA device required")
    from vllm_musa.model_executor.kernels.linear.scaled_mm import deep_gemm

    assert vllm_patch._install_deepgemm_op_hooks()

    def unaligned(shape):
        size = 1
        for dim in shape:
            size *= dim
        view = torch.ones(size + 1, dtype=torch.bfloat16, device="musa")[1:].view(shape)
        assert view.is_contiguous() and view.data_ptr() % 16 != 0
        return view

    h = 2048
    x = torch.ones((16, h), dtype=torch.bfloat16, device="musa")
    r = torch.ones_like(x)
    norm = torch.ones_like(x[0])
    w = torch.ones_like(x).new_ones((128, h)).to(torch.float8_e4m3fn)
    scale = torch.ones((1, h // 128), dtype=torch.float32, device="musa")
    before = vllm_patch.get_patch_stats()
    for i in range(3):
        args = [x, r, norm]
        args[i] = unaligned(args[i].shape)
        result, residual = deep_gemm._musa_fused_add_rms_deepgemm_fp8_op(*args, w, scale, 128, False, 1e-6)
        assert result.shape == (16, 128)
        assert torch.equal(residual, x + r)
    result = deep_gemm._musa_silu_deepgemm_fp8_op(unaligned((16, 2 * h)), w, scale, 128, False)
    assert result.shape == (16, 128)
    after = vllm_patch.get_patch_stats()
    assert after["add_rms_deepgemm"] == before["add_rms_deepgemm"]
    assert after["silu_deepgemm"] == before["silu_deepgemm"]


@pytest.mark.parametrize("file", [
    "04_vllm_qwen3_baseline.py",
    "05_vllm_qwen3_graph_opt_and_profile.py",
    "09_vllm_kv_offload_e2e.py",
])
@pytest.mark.parametrize(("options", "tp", "ep"), [
    ([], 8, True),
    (["--tp", "1"], 1, False),
    (["--tp", "1", "--ep"], 1, True),
    (["--tp", "2", "--no-ep"], 2, False),
])
def test_benchmark_tp_ep_options(monkeypatch, tmp_path, file, options, tp, ep):
    import runpy
    import shutil

    repo = Path(__file__).resolve().parents[1]
    bench = tmp_path / "microbench" / file
    bench.parent.mkdir()
    shutil.copyfile(repo / "microbench" / file, bench)
    offload = file.startswith("09")
    argv = [str(bench), *options]
    if offload:
        argv.extend(["--tag", "test"])

    class Config(SimpleNamespace):
        pass

    class ReachedLLM(Exception):
        pass

    def llm(**kwargs):
        assert kwargs["tensor_parallel_size"] == tp
        assert kwargs["enable_expert_parallel"] == ep
        if offload:
            assert kwargs["max_num_seqs"] == (16 if tp == 1 else 128)
            assert kwargs["compilation_config"].pass_config["fuse_allreduce_rms"] == (tp > 1)
        raise ReachedLLM

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch_musa", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=llm, SamplingParams=object))
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(
        CompilationConfig=Config, ProfilerConfig=Config, KVTransferConfig=Config,
        CUDAGraphMode=SimpleNamespace(FULL_DECODE_ONLY="full_decode_only"),
    ))
    with pytest.raises(ReachedLLM):
        runpy.run_path(str(bench), run_name="__main__")
