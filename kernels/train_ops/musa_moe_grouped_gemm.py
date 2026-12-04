"""Ragged expert GEMMs backed by torch_musa's aten::_grouped_mm."""

from itertools import accumulate
from operator import index

import torch
from torch.autograd.function import once_differentiable

from .ops import fused_swiglu


def _offsets(x, weight, lengths):
    if x.ndim != 2 or weight.ndim != 3 or x.shape[1] != weight.shape[2]:
        raise ValueError("Expected x[T, K] and weight[E, N, K]")
    if x.device != weight.device or x.dtype != weight.dtype:
        raise ValueError("x and weight must have matching device and dtype")
    if isinstance(lengths, torch.Tensor):
        if lengths.ndim != 1 or lengths.dtype not in (torch.int32, torch.int64):
            raise TypeError("Expert counts must be a one-dimensional integer tensor")
        lengths = lengths.tolist()
    counts = tuple(map(index, lengths))
    if len(counts) != weight.shape[0] or any(n < 0 for n in counts) or sum(counts) != x.shape[0]:
        raise ValueError("Expert counts must be nonnegative and partition all input rows")
    native = (
        x.device.type == "musa" and hasattr(torch, "_grouped_mm") and
        x.dtype in (torch.bfloat16, torch.float16, torch.float32) and
        all(d and d * x.element_size() % 16 == 0 for d in weight.shape[1:])
        and 0 < x.shape[0] < 2**31
    )
    if not native:
        return counts, None
    offsets = torch.tensor(tuple(accumulate(counts)), dtype=torch.int32, device=x.device)
    return counts, offsets


def _pack(x):
    # Contiguous slices can still be misaligned after a nonzero storage offset.
    x = x.contiguous()
    return x.clone() if x.data_ptr() % 16 else x


class MusaGroupedGemmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, counts, offsets):
        if offsets is not None:
            x, weight = _pack(x), _pack(weight)
        ctx.save_for_backward(x, weight, offsets)
        ctx.counts = counts
        if offsets is not None:
            return torch._grouped_mm(x, weight.mT, offs=offsets)
        if not counts:
            return x.new_empty((0, weight.shape[1]))
        return torch.cat([rows @ w.T for rows, w in zip(x.split(counts), weight)])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, offsets = ctx.saved_tensors
        dx = dw = None
        if offsets is not None:
            grad = _pack(grad)
            if ctx.needs_input_grad[0]:
                dx = torch._grouped_mm(grad, weight, offs=offsets)
            if ctx.needs_input_grad[1]:
                dw = torch._grouped_mm(grad.T, x, offs=offsets)
        elif ctx.counts:
            split_grad = grad.split(ctx.counts)
            if ctx.needs_input_grad[0]:
                dx = torch.cat([g @ w for g, w in zip(split_grad, weight)])
            if ctx.needs_input_grad[1]:
                dw = torch.stack([g.T @ rows for g, rows in zip(split_grad, x.split(ctx.counts))])
        else:
            dx, dw = torch.zeros_like(x), torch.zeros_like(weight)
        return dx, dw, None, None


def musa_group_gemm(x, weight, expert_counts):
    """Multiply expert-sorted rows by per-expert [N, K] weights, including empty experts."""
    return MusaGroupedGemmFunction.apply(x, weight, *_offsets(x, weight, expert_counts))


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
        sorted_out = _experts(sorted_x, counts.tolist(), *weights)
    out = torch.empty_like(sorted_out).index_copy_(0, order, sorted_out)
    weighted = out.view(x.shape[0], top_k, out.shape[-1]) * routing_weights.reshape(x.shape[0], top_k, 1)
    return weighted.sum(1).reshape(hidden_states.shape)
