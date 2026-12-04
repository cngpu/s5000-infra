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
