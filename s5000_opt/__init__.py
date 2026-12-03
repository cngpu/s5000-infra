"""S5000-Infer-Opt: Production optimization toolkit for Moore Threads MTT S5000 (mp_31)."""

from .graph_budget import estimate_musa_graphs, plan_musa_cudagraph_config
from .vllm_patch import get_patch_stats, install, install_kv_offload_patch

__all__ = [
    "estimate_musa_graphs",
    "plan_musa_cudagraph_config",
    "install",
    "install_kv_offload_patch",
    "get_patch_stats",
]
