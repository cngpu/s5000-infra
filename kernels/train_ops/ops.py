"""PyTorch autograd adapters for the native training kernels."""

import torch
from torch.autograd.function import once_differentiable

from .jit import load

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _stream(x):
    return torch.musa.current_stream(x.device).musa_stream


class FusedSwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        gate, up = gate.contiguous(), up.contiguous()
        result = torch.empty_like(gate)
        ctx.save_for_backward(gate, up)
        if gate.numel():
            load().swiglu_forward(gate, up, result, _stream(gate))
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        gate, up = ctx.saved_tensors
        d_gate, d_up = torch.empty_like(gate), torch.empty_like(up)
        if gate.numel():
            load().swiglu_backward(gate, up, grad.contiguous(), d_gate, d_up, _stream(gate))
        return d_gate, d_up


def fused_swiglu(gate, up):
    """Apply SiLU(gate) * up with FP32 register math and one output rounding."""
    if gate.shape != up.shape or gate.device != up.device or gate.dtype != up.dtype:
        raise ValueError("gate and up must have the same shape, device, and dtype")
    if gate.device.type != "musa":
        return torch.nn.functional.silu(gate) * up
    if gate.dtype not in _DTYPES:
        raise TypeError("MUSA SwiGLU supports BF16, FP16, and FP32")
    return FusedSwiGLUFunction.apply(gate, up)


def musa_swiglu_mlp(self, x):
    return self.down_proj(fused_swiglu(self.gate_proj(x), self.up_proj(x)))


def _rotate(x, cos, sin, backward):
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if x.numel():
        load().vision_rope(x, cos, sin, out, backward, _stream(x))
    return out


class _VisionRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        ctx.set_materialize_grads(False)
        return _rotate(q, cos, sin, False), _rotate(k, cos, sin, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k):
        cos, sin = ctx.saved_tensors
        d_q = _rotate(grad_q, cos, sin, True) if grad_q is not None else None
        d_k = _rotate(grad_k, cos, sin, True) if grad_k is not None else None
        return d_q, d_k, None, None


def _eager_rope(x, cos, sin):
    a, b = x.float().chunk(2, dim=-1)
    rotated = torch.cat((-b, a), dim=-1)
    return (x.float() * cos.unsqueeze(-2).float() + rotated * sin.unsqueeze(-2).float()).to(x.dtype)


def fused_vision_rope_3d(q, k, cos, sin):
    """Rotate SHD or BSHD tensors using shared or per-batch half-split phases."""
    if q.ndim not in (3, 4) or k.ndim != q.ndim or q.shape[:-2] != k.shape[:-2]:
        raise ValueError("q and k must be SHD or BSHD with matching batch and sequence")
    dim = q.shape[-1]
    if not dim or dim % 2 or dim != k.shape[-1]:
        raise ValueError("q and k must have the same positive, even head dimension")
    seq = q.shape[-3]
    batch = q.shape[0] if q.ndim == 4 else 1
    phase_shapes = {(seq, dim), (1, seq, dim), (batch, seq, dim)}
    if cos.shape != sin.shape or tuple(cos.shape) not in phase_shapes:
        raise ValueError("cos and sin must have matching [S, D], [1, S, D], or [B, S, D] shapes")
    if any(t.device != q.device for t in (k, cos, sin)):
        raise ValueError("q, k, cos, and sin must be on the same device")

    unbatched = q.ndim == 3
    if unbatched:
        q, k = q.unsqueeze(0), k.unsqueeze(0)
    if cos.ndim == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    if q.device.type != "musa" or (torch.is_grad_enabled() and (cos.requires_grad or sin.requires_grad)):
        q_out, k_out = _eager_rope(q, cos, sin), _eager_rope(k, cos, sin)
    else:
        if any(t.dtype not in _DTYPES for t in (q, k, cos, sin)):
            raise TypeError("MUSA Vision RoPE supports BF16, FP16, and FP32")
        q_out, k_out = _VisionRoPE.apply(q, k, cos, sin)
    return (q_out.squeeze(0), k_out.squeeze(0)) if unbatched else (q_out, k_out)
