import importlib.util

import pytest

torch = pytest.importorskip("torch")

from kernels.train_ops import fused_swiglu, fused_vision_rope_3d, musa_group_gemm


@pytest.fixture(params=[0, 1])
def musa_device(request):
    pytest.importorskip("torch_musa")
    if torch.musa.device_count() <= request.param:
        pytest.skip("requires a visible MUSA device at this index")
    return torch.device("musa", request.param)


_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _close(actual, reference):
    eps = torch.finfo(actual.dtype).eps
    torch.testing.assert_close(actual.cpu(), reference.to(actual.dtype).cpu(),
                               atol=max(eps / 8, 2e-6), rtol=max(eps, 2e-6))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape,offset", [((17, 258), 0), ((3, 9, 131), 1), ((0, 64), 0)])
def test_swiglu_fp64_gradients(musa_device, dtype, shape, offset):
    n = 1
    for dim in shape:
        n *= dim
    host = torch.Generator().manual_seed(42)
    g, u, dy = [torch.randn(n + offset, generator=host).to(dtype) for _ in range(3)]
    g, u, dy = [t.to(musa_device)[offset:].view(shape) for t in (g, u, dy)]
    g.requires_grad_()
    u.requires_grad_()
    y = fused_swiglu(g, u)
    grads = torch.autograd.grad(y, (g, u), dy)
    g64, u64 = [t.detach().cpu().double().requires_grad_() for t in (g, u)]
    ref = torch.nn.functional.silu(g64) * u64
    expected = torch.autograd.grad(ref, (g64, u64), dy.cpu().double())
    for actual, target in zip((y, *grads), (ref, *expected)):
        _close(actual, target)


@pytest.mark.parametrize("dtype,cos_dtype,sin_dtype", [
    (torch.bfloat16, torch.float32, torch.float16),
    (torch.float16, torch.bfloat16, torch.float32),
    (torch.float32, torch.float16, torch.bfloat16),
])
@pytest.mark.parametrize("batched", [False, True])
def test_vision_rope_strides_and_transpose(musa_device, dtype, cos_dtype, sin_dtype, batched):
    rng = torch.Generator().manual_seed(4)

    def rand(shape, t):
        return torch.randn(shape, generator=rng).to(device=musa_device, dtype=t)

    batch = (2,) if batched else ()
    seq, dim = 19, 30
    q = rand((*batch, 7, seq, dim), dtype).transpose(-3, -2).requires_grad_()
    k = rand((*batch, seq, 3, 2 * dim), dtype)[..., ::2].requires_grad_()
    cos = rand((*batch, seq, 2 * dim), cos_dtype)[..., ::2]
    sin = rand((*batch, seq, dim), sin_dtype)
    dq, dk = [rand(t.shape, t.dtype) for t in (q, k)]
    result = fused_vision_rope_3d(q, k, cos, sin)
    grads = torch.autograd.grad(result, (q, k), (dq, dk))

    def reference(x):
        left, right = x.chunk(2, dim=-1)
        return x * cos.cpu().double().unsqueeze(-2) + (
            torch.cat((-right, left), dim=-1) * sin.cpu().double().unsqueeze(-2)
        )

    q64, k64 = [t.detach().cpu().double().requires_grad_() for t in (q, k)]
    expected = reference(q64), reference(k64)
    expected_grads = torch.autograd.grad(expected, (q64, k64), (dq.cpu().double(), dk.cpu().double()))
    for actual, target in zip((*result, *grads), (*expected, *expected_grads)):
        _close(actual, target)


def test_vision_rope_phase_gradients():
    q, k = [torch.randn(3, 2, 6, requires_grad=True) for _ in range(2)]
    cos, sin = [torch.randn(3, 6, requires_grad=True) for _ in range(2)]
    y, z = fused_vision_rope_3d(q, k, cos, sin)
    got = torch.autograd.grad(y.sum() + z.sum(), (cos, sin))
    left, right = (q + k).chunk(2, -1)
    torch.testing.assert_close(got[0], (q + k).sum(dim=-2))
    torch.testing.assert_close(got[1], torch.cat((-right, left), dim=-1).sum(dim=-2))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("counts,k,n", [((3, 0, 7, 1), 32, 24), ((2, 0, 4), 17, 19), ((0, 0), 32, 24)])
def test_grouped_gemm_exact_reference(musa_device, dtype, counts, k, n):
    rng = torch.Generator().manual_seed(61)

    def rand(*shape):
        return torch.randn(shape, generator=rng).to(device=musa_device, dtype=dtype)

    x, w = rand(sum(counts), k), rand(len(counts), n, k)
    x.requires_grad_()
    w.requires_grad_()
    grad = rand(sum(counts), n)
    result = musa_group_gemm(x, w, torch.tensor(counts))
    grads = torch.autograd.grad(result, (x, w), grad)
    reference = torch.cat([rows @ weight.T for rows, weight in zip(x.split(counts), w)])
    ref_dx = torch.cat([dy @ weight for dy, weight in zip(grad.split(counts), w)])
    ref_dw = torch.stack([dy.T @ rows for dy, rows in zip(grad.split(counts), x.split(counts))])
    for actual, expected in zip((result, *grads), (reference, ref_dx, ref_dw)):
        assert torch.equal(actual, expected)
    x64, w64, grad64 = [t.detach().cpu().double() for t in (x, w, grad)]
    high_precision = [
        torch.cat([rows @ weight.T for rows, weight in zip(x64.split(counts), w64)]),
        torch.cat([dy @ weight for dy, weight in zip(grad64.split(counts), w64)]),
        torch.stack([dy.T @ rows for dy, rows in zip(grad64.split(counts), x64.split(counts))]),
    ]
    for actual, expected in zip((result, *grads), high_precision):
        _close(actual, expected)


def test_grouped_gemm_validates_counts():
    x = torch.ones(3, 4)
    w = torch.ones(2, 2, 4)
    with pytest.raises(ValueError, match="partition"):
        musa_group_gemm(x, w, (4, -1))
    with pytest.raises(TypeError):
        musa_group_gemm(x, w, torch.tensor([1., 2.]))


def test_raw_vmm_region(musa_device):
    from kernels.musa_vmm import MusaVMMRegion

    data = torch.arange(65537, dtype=torch.int32)
    with MusaVMMRegion(data.nbytes, musa_device) as region:
        address = region.data_ptr()
        region.copy_from_host(data)
        region.sleep()
        region.sleep()
        region.wake_up()
        assert region.data_ptr() == address
        assert torch.equal(region.copy_to_host().view(torch.int32), data)


def test_tagged_pool_and_graph(musa_device):
    from kernels.musa_vmm import CuMemAllocator

    allocator = CuMemAllocator()
    with torch.musa.device(musa_device):
        with allocator.use_memory_pool("weights"):
            x = torch.arange(1024 * 1024, device=musa_device, dtype=torch.int32)
            with pytest.raises(RuntimeError, match="allocation scopes"):
                allocator.sleep("weights")
        with allocator.use_memory_pool("kv_cache"):
            kv = torch.zeros_like(x)

        graph = torch.musa.MUSAGraph()
        stream = torch.musa.Stream()
        with torch.musa.stream(stream):
            y = 2 * x + kv
        torch.musa.synchronize()
        with torch.musa.graph(graph, stream=stream):
            y = 2 * x + kv
        graph.replay()
        before = y.cpu().view(torch.uint8)
        before_free = torch.musa.mem_get_info()[0]
        address = x.data_ptr()
        allocator.sleep("weights")
        assert torch.musa.mem_get_info()[0] >= before_free + x.nbytes + kv.nbytes
        allocator.wake_up(["weights"])
        assert x.data_ptr() == address
        with pytest.raises(RuntimeError, match="Wake all"):
            with allocator.use_memory_pool("weights"):
                pass
        allocator.wake_up(["kv_cache"])
        kv.zero_()
        graph.replay()
        assert torch.equal(before, y.cpu().view(torch.uint8))
        allocator.sleep(())
        allocator.wake_up()
        x.fill_(7)
        kv.fill_(3)
        graph.replay()
        assert torch.all(y == 17).item()
        graph.reset()


def test_vmm_two_devices_share_allocator():
    pytest.importorskip("torch_musa")
    if torch.musa.device_count() < 2:
        pytest.skip("requires two visible MUSA devices")
    from kernels.musa_vmm import CuMemAllocator

    allocator = CuMemAllocator.get_instance()
    with allocator.use_memory_pool("weights", device=0):
        x = torch.full((1024,), 9, dtype=torch.int32, device="musa:0")
    with allocator.use_memory_pool("weights", device=1):
        y = torch.full((1024,), 17, dtype=torch.int32, device="musa:1")
    addresses = x.data_ptr(), y.data_ptr()
    allocator.sleep("weights")
    allocator.wake_up()
    assert (x.data_ptr(), y.data_ptr()) == addresses
    assert torch.all(x == 9).item() and torch.all(y == 17).item()


def test_veomni_registration(musa_device):
    if importlib.util.find_spec("veomni") is None:
        pytest.skip("VeOmni is not installed")
    from s5000_opt.veomni_patch import install
    from veomni.ops.kernel_registry import KERNEL_REGISTRY

    assert install() and install()
    assert KERNEL_REGISTRY.resolve("rotary_pos_emb_vision", "full", "s5000") is fused_vision_rope_3d
    assert callable(KERNEL_REGISTRY.resolve("swiglu_mlp", "standard", "s5000"))
    assert callable(KERNEL_REGISTRY.resolve("moe_experts", "standard", "musa_group_gemm"))


def test_vmm_peer_kernel_before_and_after_sleep(tmp_path):
    import ctypes
    import os
    import subprocess
    from pathlib import Path

    pytest.importorskip("torch_musa")
    if torch.musa.device_count() < 2 or not torch.musa.can_device_access_peer(1, 0):
        pytest.skip("requires a second MUSA GPU with access to GPU 0")
    from kernels.musa_vmm import CuMemAllocator

    source = tmp_path / "peer.mu"
    library = tmp_path / "peer.so"
    source.write_text("""
#include <musa_runtime.h>
__global__ void exchange(int* peer, int* local) {
    local[0] = peer[0];
    peer[0] += 9;
}
extern "C" int launch(int* peer, int* local) {
    exchange<<<1, 1>>>(peer, local);
    musaError_t rc = musaGetLastError();
    return rc != musaSuccess ? rc : musaDeviceSynchronize();
}
__global__ void deferred_read(const int* x, int* result) {
    const auto start = clock64();
    while (clock64() - start < 20'000'000) {}
    *result = *x;
}
extern "C" int launch_later(const int* x, int* result, musaStream_t stream) {
    deferred_read<<<1, 1, 0, stream>>>(x, result);
    return musaGetLastError();
}
""")
    toolkit = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    subprocess.run([str(toolkit / "bin/mcc"), "--offload-arch=mp_31", "-shared", "-fPIC",
                    str(source), "-o", str(library)], check=True)
    module = ctypes.CDLL(str(library))
    peer = module.launch
    peer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    allocator = CuMemAllocator()
    with allocator.use_memory_pool("weights", device=0):
        x = torch.full((1,), 17, dtype=torch.int32, device="musa:0")
    y = torch.empty((1,), dtype=torch.int32, device="musa:1")
    torch.musa.synchronize(0)
    address = x.data_ptr()
    for value in (17, 26):
        with torch.musa.device(1):
            assert peer(address, y.data_ptr()) == 0
        assert y.item() == value
        assert x.item() == value + 9
        allocator.sleep("weights")
        allocator.wake_up()
        assert x.data_ptr() == address
    later = module.launch_later
    later.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    finished = torch.musa.Event()
    with torch.musa.device(0):
        result = torch.zeros_like(x)
        torch.musa.synchronize()
        stream = torch.musa.Stream()
        assert later(address, result.data_ptr(), stream.musa_stream) == 0
        finished.record(stream)
    with torch.musa.device(1):
        del x
        allocator._release_idle_pools()
        torch.musa.empty_cache()
        assert allocator.get_current_usage() == 0
    assert finished.query()
    assert result.item() == 35


def test_sleep_upgrade_discards_already_offloaded_weights(musa_device):
    from kernels.musa_vmm import CuMemAllocator, MusaVMMRegion

    allocator = CuMemAllocator()
    with allocator.use_memory_pool("weights", device=musa_device):
        tensor = torch.ones(1024, device=musa_device)
    allocator.sleep("weights")
    assert allocator._backups
    allocator.sleep(())
    assert not allocator._backups
    allocator.wake_up()
    tensor.zero_()

    with MusaVMMRegion(1024, musa_device) as region:
        region.copy_from_host(torch.ones(1024, dtype=torch.uint8))
        region.sleep()
        region.sleep(offload=False)
        assert region._backup is None


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("needs", [(True, True), (True, False), (False, True)])
def test_swiglu_extreme_finite(musa_device, dtype, needs):
    limit, huge, wide = (6e4, 2e4, 6e4) if dtype == torch.float16 else (3e38, 1e20, 1e38)
    gate = torch.tensor([-limit, -100., -50., -10., 0., 10., 50., 100., limit],
                        device=musa_device, dtype=dtype, requires_grad=needs[0])
    up = torch.tensor([2., huge, huge, wide, .3, .5, .5, .5, .5],
                      device=musa_device, dtype=dtype, requires_grad=needs[1])
    dy = torch.tensor([2., huge, huge, 1., 1., 1., 1., 1., 1.], device=musa_device, dtype=dtype)
    result = fused_swiglu(gate, up)
    assert torch.signbit(result[0]).item() and result[0].item() == 0.0
    grads = torch.autograd.grad(result, [x for x in (gate, up) if x.requires_grad], dy)
    g64, u64 = [x.detach().cpu().double().requires_grad_(need) for x, need in zip((gate, up), needs)]
    expected = torch.nn.functional.silu(g64) * u64
    ref_grads = torch.autograd.grad(expected, [x for x in (g64, u64) if x.requires_grad], dy.cpu().double())
    for got, ref in zip((result, *grads), (expected, *ref_grads)):
        assert torch.isfinite(got).all().item()
        torch.testing.assert_close(got.cpu(), ref.to(dtype), rtol=max(1e-5, torch.finfo(dtype).eps), atol=1e-38)


@pytest.mark.parametrize("dtype,k,n", [(torch.bfloat16, 128, 256), (torch.float16, 128, 256),
                                      (torch.float32, 19, 23)])
def test_grouped_gpu_counts_without_tolist(musa_device, dtype, k, n, monkeypatch):
    lengths = (3, 0, 17, 5)
    counts = torch.tensor(lengths, device=musa_device)
    x = torch.randn(sum(lengths), k, device=musa_device, dtype=dtype, requires_grad=True)
    w = torch.randn(len(lengths), n, k, device=musa_device, dtype=dtype, requires_grad=True)
    dy = torch.randn(sum(lengths), n, device=musa_device, dtype=dtype)
    original_tolist = torch.Tensor.tolist

    def tolist(tensor):
        assert tensor.device.type != "musa", "grouped GEMM copied GPU counts to the host"
        return original_tolist(tensor)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "tolist", tolist)
        y = musa_group_gemm(x, w, counts)
        dx, dw = torch.autograd.grad(y, (x, w), dy)
    x64, w64 = [t.detach().cpu().double().requires_grad_() for t in (x, w)]
    y64 = torch.cat([rows @ weight.T for rows, weight in zip(x64.split(lengths), w64)])
    dx64, dw64 = torch.autograd.grad(y64, (x64, w64), dy.cpu().double())
    for actual, expected in zip((y, dx, dw), (y64, dx64, dw64)):
        _close(actual, expected)
    assert torch.count_nonzero(dw[1]).item() == 0


def test_vmm_prunes_dead_pool_and_pinned_cache(musa_device):
    import gc
    from kernels.musa_vmm import CuMemAllocator, _empty_host_cache

    gc.collect()
    _empty_host_cache()
    allocator = CuMemAllocator()
    with allocator.use_memory_pool("weights", device=musa_device):
        tensor = torch.ones(4 * 1024**2, device=musa_device)
    pinned = lambda: torch.musa.host_memory_stats()["allocated_bytes.current"]
    baseline = pinned()
    allocator.sleep("weights")
    assert pinned() >= baseline + tensor.nbytes
    allocator.wake_up()
    assert pinned() <= baseline
    allocator.sleep("weights")
    assert pinned() >= baseline + tensor.nbytes
    del tensor
    with allocator.use_memory_pool("new", device=musa_device):
        assert not allocator._backups
        assert pinned() <= baseline


def test_vmm_raw_wake_retry_and_finalizer(musa_device, monkeypatch):
    import gc
    import kernels.musa_vmm as vmm

    region = vmm.MusaVMMRegion(4096, musa_device)
    data = torch.full((4096,), 29, dtype=torch.uint8)
    region.copy_from_host(data)
    region.sleep()

    def fail(*args):
        raise RuntimeError("injected H2D error")

    with monkeypatch.context() as patch:
        patch.setattr(vmm, "_enqueue", fail)
        with pytest.raises(RuntimeError, match="injected H2D error"):
            region.wake_up()
    assert region._region.mapped and region._backup is not None
    region.wake_up()
    assert torch.equal(region.copy_to_host(), data)

    key = region._region.key
    del region
    gc.collect()
    with pytest.raises(RuntimeError, match="region was freed"):
        vmm.load().python_create_and_map(*key)


def test_veomni_qwen35_vision_and_custom_mlp_width(musa_device):
    from types import ModuleType, SimpleNamespace

    if importlib.util.find_spec("veomni") is None:
        pytest.skip("VeOmni is not installed")
    from s5000_opt.veomni_patch import S5000SwiGLUMLP, install
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision
    from veomni.models import auto

    assert install()
    model = ModuleType("veomni.models.transformers.qwen3_5.generated.patched_modeling_qwen3_5_gpu")
    model.apply_rotary_pos_emb_vision = apply_rotary_pos_emb_vision
    assert auto._bind_veomni_ops(model, SimpleNamespace(rotary_pos_emb_vision_implementation="s5000"))
    q = torch.randn(9, 4, 32, device=musa_device)
    k = torch.randn(9, 2, 32, device=musa_device)
    cos, sin = (torch.randn(9, 32, device=musa_device) for _ in range(2))
    for got, expected in zip(model.apply_rotary_pos_emb_vision(q, k, cos, sin),
                             fused_vision_rope_3d(q, k, cos, sin)):
        assert torch.equal(got, expected)
    layer = S5000SwiGLUMLP(SimpleNamespace(hidden_size=8, intermediate_size=32),
                            intermediate_size=15, device=musa_device)
    assert layer.gate_proj.out_features == 15
    assert layer.gate_proj.bias is None
    assert layer(torch.randn(2, 8, device=musa_device)).shape == (2, 8)
    biased = S5000SwiGLUMLP(SimpleNamespace(hidden_size=8, intermediate_size=16, mlp_bias=True),
                            device=musa_device)
    assert biased.gate_proj.bias is not None and biased.down_proj.bias is not None
    explicit = S5000SwiGLUMLP(SimpleNamespace(hidden_size=8, intermediate_size=16),
                              bias=True, device=musa_device)
    assert explicit.gate_proj.bias is not None


def test_vision_rope_qkv_unbind_and_stride0_grad(musa_device):
    rng = torch.Generator().manual_seed(17)
    qkv = torch.randn(37, 3, 13, 64, generator=rng).to(device=musa_device, dtype=torch.bfloat16).requires_grad_()
    q, k, _ = qkv.permute(1, 0, 2, 3).unbind(0)
    assert not q.is_contiguous() and not k.is_contiguous()
    phase = torch.randn(37, 32, generator=rng).to(device=musa_device, dtype=torch.float32)
    phase = torch.cat((phase, phase), dim=-1)
    cos, sin = phase.cos(), phase.sin()
    q_out, k_out = fused_vision_rope_3d(q, k, cos, sin)
    (q_out.sum() + k_out.sum()).backward()

    qkv64 = qkv.detach().cpu().double().requires_grad_()
    q64, k64, _ = qkv64.permute(1, 0, 2, 3).unbind(0)
    c64, s64 = cos.cpu().double().unsqueeze(-2), sin.cpu().double().unsqueeze(-2)
    def ref(x):
        l, r = x.chunk(2, dim=-1)
        return x * c64 + torch.cat((-r, l), dim=-1) * s64
    rq, rk = ref(q64), ref(k64)
    (rq.sum() + rk.sum()).backward()
    for actual, target in zip((q_out, k_out, qkv.grad), (rq, rk, qkv64.grad)):
        _close(actual, target)


@pytest.mark.parametrize("dtype,k,n", [(torch.bfloat16, 128, 256), (torch.float16, 128, 256),
                                       (torch.float32, 32, 24)])
def test_grouped_gemm_noncontiguous_gpu_counts_and_empty_edges(musa_device, dtype, k, n):
    lengths = (0, 17, 0, 128, 1, 0)
    interleaved = []
    for c in lengths:
        interleaved.extend((c, 999))
    counts_nc = torch.tensor(interleaved, device=musa_device, dtype=torch.int32)[::2]
    assert not counts_nc.is_contiguous()
    x = torch.randn(sum(lengths), k, device=musa_device, dtype=dtype, requires_grad=True)
    w = torch.randn(len(lengths), n, k, device=musa_device, dtype=dtype, requires_grad=True)
    dy = torch.randn(sum(lengths), n, device=musa_device, dtype=dtype)
    y = musa_group_gemm(x, w, counts_nc)
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    for empty_idx in (0, 2, 5):
        assert torch.count_nonzero(dw[empty_idx]).item() == 0
    y_contig = musa_group_gemm(x, w, counts_nc.contiguous())
    assert torch.equal(y, y_contig)
    x64, w64 = [t.detach().cpu().double().requires_grad_() for t in (x, w)]
    y64 = torch.cat([rows @ weight.T for rows, weight in zip(x64.split(lengths), w64)])
    dx64, dw64 = torch.autograd.grad(y64, (x64, w64), dy.cpu().double())
    for actual, expected in zip((y, dx, dw), (y64, dx64, dw64)):
        eps = torch.finfo(dtype).eps
        torch.testing.assert_close(actual.cpu(), expected.to(dtype),
                                   atol=max(eps / 2, 2e-5), rtol=max(eps * 2, 5e-5))


def test_vmm_sleep_does_not_initialize_peer_context():
    import os
    import subprocess
    import sys

    pytest.importorskip("torch_musa")
    if torch.musa.device_count() < 2:
        pytest.skip("requires two visible MUSA devices")
    code = """
import ctypes, torch, torch_musa
from kernels.musa_vmm import CuMemAllocator
lib = ctypes.CDLL("libmusa.so")
lib.muDevicePrimaryCtxGetState.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_int)]
def active(dev):
    f, a = ctypes.c_uint(0), ctypes.c_int(0)
    assert lib.muDevicePrimaryCtxGetState(dev, ctypes.byref(f), ctypes.byref(a)) == 0
    return a.value
torch.musa.set_device(0)
alloc = CuMemAllocator()
with alloc.use_memory_pool("weights", device=0):
    t = torch.ones(1024, device="musa:0")
assert active(0) == 1 and active(1) == 0, f"alloc touched peer ctx: {active(1)}"
alloc.sleep("weights")
assert active(1) == 0, f"sleep touched peer ctx: {active(1)}"
alloc.wake_up()
assert active(1) == 0, f"wake_up touched peer ctx: {active(1)}"
"""
    subprocess.run([sys.executable, "-c", code], check=True, env=os.environ.copy())


def test_vmm_discarded_wake_up_zeroes_dirty_pages(musa_device):
    from kernels.musa_vmm import CuMemAllocator, MusaVMMRegion

    allocator = CuMemAllocator()
    with allocator.use_memory_pool("kv_cache", device=musa_device):
        kv = torch.full((4 * 1024 * 1024,), 0x5A, dtype=torch.uint8, device=musa_device)
    allocator.sleep(())
    allocator.wake_up()
    assert torch.count_nonzero(kv).item() == 0

    with MusaVMMRegion(2 * 1024 * 1024, musa_device) as region:
        region.copy_from_host(torch.full((2 * 1024 * 1024,), 0xA5, dtype=torch.uint8))
        region.sleep(offload=False)
        region.wake_up()
        assert torch.count_nonzero(region.copy_to_host()).item() == 0
