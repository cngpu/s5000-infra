"""S5000-Infer-Opt: Production optimization & missing-operator toolkit for Moore Threads MTT S5000 (mp_31)."""

from .bootstrap import activate
from .doctor import format_doctor, run_doctor
from .graph_budget import MUSA_SAFE_GRAPH_CAP, estimate_musa_graphs, plan_musa_cudagraph_config
from .profiler import format_profile, profile_callable, profile_script
from .vllm_patch import (
    get_patch_stats,
    install,
    install_ar_rms_val_patch,
    install_early_platform_patches,
    install_kv_offload_patch,
)

__all__ = [
    "MUSA_SAFE_GRAPH_CAP",
    "activate",
    "estimate_musa_graphs",
    "format_doctor",
    "format_profile",
    "get_patch_stats",
    "install",
    "install_ar_rms_val_patch",
    "install_early_platform_patches",
    "install_kv_offload_patch",
    "plan_musa_cudagraph_config",
    "profile_callable",
    "profile_script",
    "run_doctor",
]
