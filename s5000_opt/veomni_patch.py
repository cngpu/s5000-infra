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
        from veomni.models import auto
        from veomni.models.transformers.qwen3_5.qwen3_5_musa_runtime_patch import (
            install_qwen3_5_musa_rotary_patch,
        )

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
        original_bind = auto._bind_veomni_ops

        def bind_model(modeling_module, ops_config):
            family = modeling_module.__name__.split(".")[-3:]
            if (
                getattr(ops_config, "rotary_pos_emb_vision_implementation", "eager") == "s5000"
                and ("qwen3_5" in family or "qwen3_5_moe" in family)
                and hasattr(modeling_module, "apply_rotary_pos_emb_vision")
                and not hasattr(modeling_module, "veomni_apply_rotary_pos_emb_vision")
            ):
                install_qwen3_5_musa_rotary_patch(modeling_module, install_text=False, install_vision=True)
            return original_bind(modeling_module, ops_config)

        auto._bind_veomni_ops = bind_model
        _INSTALLED = True
        return True


def __getattr__(name):
    if name == "S5000SwiGLUMLP":
        # The config registry expects a MLP class, while OpSlot takes an unbound forward.
        from torch import nn
        from kernels.train_ops import musa_swiglu_mlp

        class S5000SwiGLUMLP(nn.Module):
            def __init__(self, config, intermediate_size=None, **linear_kwargs):
                super().__init__()
                self.config = config
                self.hidden_size = config.hidden_size
                self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
                bias = linear_kwargs.pop("bias", getattr(config, "mlp_bias", False))
                self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, **linear_kwargs)
                self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, **linear_kwargs)
                self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias, **linear_kwargs)

            forward = musa_swiglu_mlp

        S5000SwiGLUMLP.__qualname__ = name
        globals()[name] = S5000SwiGLUMLP
        return S5000SwiGLUMLP
    raise AttributeError(name)
