"""Ragged expert GEMMs with native MATE forward and training gradients."""

import ctypes
from contextlib import contextmanager
from functools import cache
from operator import index

import torch
from torch.autograd.function import once_differentiable

from .ops import fused_swiglu


@cache
def _mate():
    try:
        from mate import gemm
    except ModuleNotFoundError as exc:
        if exc.name != "mate":
            raise
        return None
    return gemm


@cache
def _runtime_set_device():
    fn = ctypes.CDLL("libmusart.so").musaSetDevice
    fn.argtypes = [ctypes.c_int]
    fn.restype = ctypes.c_int
    return fn


@contextmanager
def _mate_device(x):
    with torch.musa.device(x.device):
        # Autograd's default-device thread can have a device index and no
        # current driver context. MATE encodes tensor descriptors via libmusa.
        status = _runtime_set_device()(x.get_device())
        if status:
            raise RuntimeError(f"musaSetDevice failed with status {status}")
        yield


@cache
def _mate_plan(device, dispatch_name, **options):
    from mate.jit.mubin.gemm.gemm_api import _get_gemm_mubin_runtime
    from mate.jit.mubin.launcher import get_mubin_launch_function, render_gemm_mubin_launcher

    dispatcher = _get_gemm_mubin_runtime()
    kernel = getattr(dispatcher, dispatch_name)(**options)
    entry, path = dispatcher.resolve_kernel_artifact(kernel)
    # MATE's generated launcher caches MUmodule/MUfunction in DSO statics.
    # Each primary context needs its own instance of those statics.
    original = entry.kernel_name
    name = f"{original}_s5000_device_{device}"
    source = render_gemm_mubin_launcher(kernel, original).replace(f"run_{original}", f"run_{name}")
    return str(path), get_mubin_launch_function("gemm", name, source)


def _mate_gemm(a, b, counts, out, *, dgrad=False, wgrad=False):
    from mate.jit.mubin.gemm.gemm_api import _estimate_optimal_block
    from mate.jit.mubin.gemm.types import TensorMajor, TensorQuantMode
    from mate.mate_runtime import get_physical_num_mps

    device = a.get_device()
    common = dict(type_a=a.dtype, type_b=b.dtype, type_d=out.dtype, quant_tile=128,
                  quant_mode_a=TensorQuantMode.NO_QUANT, quant_mode_b=TensorQuantMode.NO_QUANT)
    if wgrad:
        path, launch = _mate_plan(device, "get_k_contig_asm_id",
                                  major_scale_a=TensorMajor.MN, **common)
    else:
        num_mp = get_physical_num_mps(a.device)
        block = _estimate_optimal_block(a.shape[0], out.shape[-1], counts.numel(), num_mp)
        path, launch = _mate_plan(
            device, "get_ragged_expert_layout_asm_id", candidate_block_id=block,
            major_b=TensorMajor.MN if dgrad else TensorMajor.K, **common,
        )
    launch(path, a, b, out, None, None, None, counts, None, None, None)
    return out


def _counts(x, weight, lengths):
    if x.ndim != 2 or weight.ndim != 3 or x.shape[1] != weight.shape[2]:
        raise ValueError("Expected x[T, K] and weight[E, N, K]")
    if x.device != weight.device or x.dtype != weight.dtype:
        raise ValueError("x and weight must have matching device and dtype")
    if isinstance(lengths, torch.Tensor):
        if lengths.ndim != 1 or lengths.dtype not in (torch.int32, torch.int64):
            raise TypeError("Expert counts must be a one-dimensional integer tensor")
        if lengths.device.type == "musa":
            if lengths.device != x.device or lengths.numel() != weight.shape[0]:
                raise ValueError("Device expert counts must match weights and input device")
            torch._assert_async((lengths >= 0).all() & (lengths.sum() == x.shape[0]),
                                "Expert counts must partition all input rows")
            return lengths.to(torch.int32).contiguous(), None
        if lengths.device.type != "cpu":
            raise ValueError("Expert counts must be on CPU or the input MUSA device")
        lengths = lengths.tolist()
    counts = tuple(map(index, lengths))
    if len(counts) != weight.shape[0] or any(n < 0 for n in counts) or sum(counts) != x.shape[0]:
        raise ValueError("Expert counts must be nonnegative and partition all input rows")
    return None, counts


def _pack(x):
    x = x.contiguous()
    return x.clone() if x.data_ptr() % 16 else x


class MusaGroupedGemmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, counts, host_counts, backend):
        if backend in ("mate", "torch"):
            x, weight = _pack(x), _pack(weight)
        offsets = counts.cumsum(0, dtype=torch.int32) if backend == "torch" else None
        ctx.save_for_backward(x, weight, counts, offsets)
        ctx.host_counts, ctx.backend = host_counts, backend

        if backend == "mate":
            out = x.new_empty((x.shape[0], weight.shape[1]))
            with _mate_device(x):
                return _mate_gemm(x, weight, counts, out)
        if backend == "torch":
            return torch._grouped_mm(x, weight.mT, offs=offsets)
        if backend == "empty":
            return x.new_zeros((x.shape[0], weight.shape[1]))
        return torch.cat([rows @ w.T for rows, w in zip(x.split(host_counts), weight)])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, counts, offsets = ctx.saved_tensors
        need_x, need_weight = ctx.needs_input_grad[:2]
        dx = dw = None
        if ctx.backend == "mate":
            grad = _pack(grad)
            with _mate_device(x):
                if need_x:
                    dx = _mate_gemm(grad, weight, counts, torch.empty_like(x), dgrad=True)
                if need_weight:
                    dtype = torch.float32 if x.dtype == torch.float16 else x.dtype
                    dw = _mate_gemm(grad, x, counts, torch.zeros_like(weight, dtype=dtype),
                                    wgrad=True).to(weight.dtype)
        elif ctx.backend == "torch":
            grad = _pack(grad)
            if need_x:
                dx = torch._grouped_mm(grad, weight, offs=offsets)
            if need_weight:
                dw = torch._grouped_mm(grad.T, x, offs=offsets)
        elif ctx.backend == "empty":
            dx = torch.zeros_like(x) if need_x else None
            dw = torch.zeros_like(weight) if need_weight else None
        else:
            split_grad = grad.split(ctx.host_counts)
            if need_x:
                dx = torch.cat([g @ w for g, w in zip(split_grad, weight)])
            if need_weight:
                dw = torch.stack([g.T @ rows for g, rows in zip(split_grad, x.split(ctx.host_counts))])
        return dx, dw, None, None, None


def musa_group_gemm(x, weight, expert_counts):
    """Multiply expert-sorted rows by per-expert [N, K] weights."""
    counts, host = _counts(x, weight, expert_counts)
    args = counts, host
    if not x.numel() or not weight.numel():
        return MusaGroupedGemmFunction.apply(x, weight, *args, "empty")
    if x.device.type != "musa":
        return MusaGroupedGemmFunction.apply(x, weight, *args, "reference")
    if x.shape[0] >= 2**31 or x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("MUSA Grouped GEMM requires BF16, FP16 or FP32 and int32 token offsets")

    n, k = weight.shape[1:]
    low_precision = x.dtype in (torch.bfloat16, torch.float16)
    if low_precision and n % 128 == k % 128 == 0 and _mate() is not None:
        backend = "mate"
    else:
        backend = "torch"
    alignment = 16 // x.element_size()
    if backend == "torch" and (k % alignment or n % alignment):
        if host is not None:
            return MusaGroupedGemmFunction.apply(x, weight, *args, "reference")
        # The grouped ATen primitive requires 16-byte leading dimensions.
        # Padding keeps GPU counts on device even for unaligned input sizes.
        x = torch.nn.functional.pad(x, (0, -k % alignment))
        weight = torch.nn.functional.pad(weight, (0, -k % alignment, 0, -n % alignment))
    if counts is None:
        counts = torch.tensor(host, dtype=torch.int32, device=x.device)
    out = MusaGroupedGemmFunction.apply(x, weight, counts, None, backend)
    return out if out.shape[-1] == n else out[..., :n]


musa_moe_grouped_gemm = musa_group_gemm


def _experts(x, counts, gate, up, down, merged, limit):
    if merged is None:
        g, u = musa_group_gemm(x, gate, counts), musa_group_gemm(x, up, counts)
    else:
        g, u = musa_group_gemm(x, merged, counts).chunk(2, dim=-1)
    if limit is not None:
        g, u = g.clamp(max=limit), u.clamp(min=-limit, max=limit)
    return musa_group_gemm(fused_swiglu(g, u), down, counts)


def _expert_parallel(x, counts, weights, group):
    import torch.distributed as dist
    from torch.distributed.nn.functional import all_to_all_single

    world, rank = group.size(), group.rank()
    experts = counts.numel()
    if experts % world:
        raise ValueError("The number of experts must divide evenly over the EP group")
    local = experts // world
    gathered = counts.new_empty(world * experts)
    dist.all_gather_into_tensor(gathered, counts.contiguous(), group=group)
    incoming = gathered.view(world, world, local)[:, rank]
    send = counts.view(world, local).sum(1).tolist()
    recv = incoming.sum(1).tolist()
    dispatched = all_to_all_single(x.new_empty((sum(recv), x.shape[-1])), x,
                                   recv, send, group)

    # Every source sends its local expert chunks in expert order.
    # GEMM consumes one contiguous group per expert across all sources.
    order = [source * local + expert for expert in range(local) for source in range(world)]
    lengths = incoming.flatten().tolist()
    chunks = dispatched.split(lengths)
    grouped_lengths = [lengths[i] for i in order]
    grouped = torch.cat([chunks[i] for i in order])
    result = _experts(grouped, incoming.sum(0).tolist(), *weights)
    chunks = result.split(grouped_lengths)
    inverse = sorted(range(len(order)), key=order.__getitem__)
    source_order = torch.cat([chunks[i] for i in inverse])
    return all_to_all_single(x.new_empty((sum(send), result.shape[-1])), source_order,
                             send, recv, group)


def veomni_fused_moe_forward(
    num_experts, routing_weights, selected_experts, hidden_states,
    fc1_1_weight, fc1_2_weight, fc2_weight, fc1_1_2_weight=None, swiglu_limit=None,
):
    from veomni.distributed.parallel_state import get_parallel_state

    if fc1_1_2_weight is None:
        if fc1_1_weight is None or fc1_2_weight is None:
            raise ValueError("Both split gate and up weights are required")
    elif fc1_1_weight is not None or fc1_2_weight is not None:
        raise ValueError("Use either merged or split gate and up weights")

    weights = fc1_1_weight, fc1_2_weight, fc2_weight, fc1_1_2_weight, swiglu_limit
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    slots = selected_experts.reshape(-1)
    top_k = selected_experts.shape[-1]
    order = slots.argsort(stable=True)
    counts = torch.bincount(slots, minlength=num_experts)
    if counts.numel() != num_experts:
        raise ValueError("Expert ID is outside the configured range")
    sorted_x = x[order // top_k]
    ep_state = get_parallel_state()
    if ep_state.ep_enabled:
        sorted_out = _expert_parallel(sorted_x, counts, weights, ep_state.ep_group)
    else:
        sorted_out = _experts(sorted_x, counts, *weights)
    out = torch.empty_like(sorted_out).index_copy_(0, order, sorted_out)
    weighted = out.view(x.shape[0], top_k, out.shape[-1]) * routing_weights.reshape(x.shape[0], top_k, 1)
    return weighted.sum(1).reshape(hidden_states.shape)
