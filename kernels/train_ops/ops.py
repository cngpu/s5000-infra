"""PyTorch autograd adapters for the native training kernels."""

import torch
from torch.autograd.function import once_differentiable

from .jit import load

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SWIGLU_DTYPES = {dtype: code for code, dtype in enumerate(_DTYPES)}
_swiglu_forward = _swiglu_backward = _vision_rope = None
_raw_stream = None


def _initialize():
    global _swiglu_forward, _swiglu_backward, _vision_rope, _raw_stream
    from torch_musa import _MUSAC

    module = load()
    _raw_stream = getattr(_MUSAC, "_musa_getCurrentRawStream", None)
    if _raw_stream is None:
        _raw_stream = lambda device: torch.musa.current_stream(device).musa_stream
    _swiglu_backward = module.swiglu_backward
    _vision_rope = module.vision_rope
    _swiglu_forward = module.swiglu_forward


class FusedSwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        if not gate.is_contiguous():
            gate = gate.contiguous()
        if not up.is_contiguous():
            up = up.contiguous()
        result = torch.empty_like(gate)
        ctx.save_for_backward(gate, up)
        n = gate.numel()
        if n:
            if _swiglu_forward is None:
                _initialize()
            device = gate.get_device()
            ctx.launch = n, _SWIGLU_DTYPES[gate.dtype], device
            _swiglu_forward(gate.data_ptr(), up.data_ptr(), result.data_ptr(),
                            *ctx.launch, _raw_stream(device))
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        gate, up = ctx.saved_tensors
        need_gate, need_up = ctx.needs_input_grad
        if not (need_gate or need_up):
            return None, None
        d_gate = torch.empty_like(gate) if need_gate else None
        d_up = torch.empty_like(up) if need_up else None
        if hasattr(ctx, "launch"):
            if not grad.is_contiguous():
                grad = grad.contiguous()
            _swiglu_backward(gate.data_ptr(), up.data_ptr() if need_gate else 0, grad.data_ptr(),
                             d_gate.data_ptr() if need_gate else 0, d_up.data_ptr() if need_up else 0,
                             *ctx.launch, _raw_stream(ctx.launch[2]))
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


def _launch_rope(q, y, k, z, cos, sin, backward, device, stream):
    ref = q if q is not None else k
    batches, seq, _, dim = ref.shape
    c_strides = cos.stride()
    s_strides = sin.stride()
    cb = 0 if cos.shape[0] == 1 else c_strides[0]
    sb = 0 if sin.shape[0] == 1 else s_strides[0]
    if q is not None:
        qs = q.stride()
        q_args = (q.data_ptr(), y.data_ptr(), qs[0], qs[1], qs[2], qs[3], q.shape[2])
    else:
        q_args = (0, 0, 0, 0, 0, 0, 0)
    if k is not None:
        ks = k.stride()
        k_args = (k.data_ptr(), z.data_ptr(), ks[0], ks[1], ks[2], ks[3], k.shape[2])
    else:
        k_args = (0, 0, 0, 0, 0, 0, 0)
    _vision_rope(
        *q_args, *k_args,
        cos.data_ptr(), cb, c_strides[1], c_strides[2],
        sin.data_ptr(), sb, s_strides[1], s_strides[2],
        batches, seq, dim // 2,
        _SWIGLU_DTYPES[ref.dtype], _SWIGLU_DTYPES[cos.dtype], _SWIGLU_DTYPES[sin.dtype],
        backward, device, stream,
    )


def _rotate_pair(q, k, cos, sin, backward):
    y = torch.empty_like(q, memory_format=torch.contiguous_format) if q is not None else None
    z = torch.empty_like(k, memory_format=torch.contiguous_format) if k is not None else None
    has_q, has_k = q is not None and q.numel() != 0, k is not None and k.numel() != 0
    if has_q or has_k:
        if _vision_rope is None:
            _initialize()
        device = (q if has_q else k).get_device()
        stream = _raw_stream(device)
        if has_q and has_k and q.dtype == k.dtype:
            _launch_rope(q, y, k, z, cos, sin, backward, device, stream)
        else:
            if has_q:
                _launch_rope(q, y, None, None, cos, sin, backward, device, stream)
            if has_k:
                _launch_rope(None, None, k, z, cos, sin, backward, device, stream)
    return y, z


class _VisionRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        ctx.set_materialize_grads(False)
        return _rotate_pair(q, k, cos, sin, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k):
        cos, sin = ctx.saved_tensors
        d_q, d_k = _rotate_pair(grad_q, grad_k, cos, sin, True)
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
