"""Register the S5000 training backends with VeOmni on demand."""

import importlib.util
from threading import Lock

_LOCK = Lock()
_INSTALLED = False


def install() -> bool:
    """Expose s5000 for SwiGLU/Vision RoPE and fused_musa_group_gemm for MoE."""
    global _INSTALLED
    with _LOCK:
        if _INSTALLED:
            return True
        if importlib.util.find_spec("veomni") is None:
            return False

        from veomni.ops.config.registry import BackendSpec, get_op
        from veomni.ops.kernel_registry import KERNEL_REGISTRY, HardwareRequirement, KernelSpec
        from veomni.ops.kernels import moe

        from kernels.train_ops import fused_vision_rope_3d, musa_swiglu_mlp
        from kernels.train_ops.musa_moe_grouped_gemm import veomni_fused_moe_forward

        hardware = HardwareRequirement(device_type="musa")
        kernels = (
            ("s5000", "swiglu_mlp", "standard", lambda: musa_swiglu_mlp),
            ("s5000", "rotary_pos_emb_vision", "full", lambda: fused_vision_rope_3d),
            ("musa_group_gemm", "moe_experts", "standard",
             lambda: moe._make_moe_experts_adapter(veomni_fused_moe_forward)),
        )
        for name, op, variant, factory in kernels:
            KERNEL_REGISTRY.register(KernelSpec(
                name=name, op_name=op, variant=variant, factory=factory, hardware=hardware
            ))

        get_op("swiglu_mlp").backends["s5000"] = BackendSpec(
            entry="s5000_opt.veomni_patch:S5000SwiGLUMLP", requires=("torch_musa",)
        )
        original = moe.apply_veomni_fused_moe_patch

        def bind_moe(fused_moe_kernel="triton"):
            if fused_moe_kernel != "musa_group_gemm":
                return original(fused_moe_kernel)
            from veomni.lora.ops import bind_lora_moe_kernels

            moe._fused_moe_forward = veomni_fused_moe_forward
            bind_lora_moe_kernels(fused_moe_kernel)

        moe.apply_veomni_fused_moe_patch = bind_moe
        _INSTALLED = True
        return True


def __getattr__(name):
    if name == "S5000SwiGLUMLP":
        # The config registry expects a MLP class, while OpSlot takes an unbound forward.
        from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP
        from kernels.train_ops import musa_swiglu_mlp

        class S5000SwiGLUMLP(Qwen2MLP):
            forward = musa_swiglu_mlp

        S5000SwiGLUMLP.__qualname__ = name
        globals()[name] = S5000SwiGLUMLP
        return S5000SwiGLUMLP
    raise AttributeError(name)
