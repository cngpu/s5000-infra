"""MUSA Graph-Cap Budget Planner for Moore Threads MTT S5000 (mp_31).

MUSA / torchada imposes a live graph executable cap (~1900). On deep models
(>= 37 layers, e.g., Qwen3-30B-A3B=48L, DeepSeek-V3/R1=61L, Qwen3-235B=94L),
vLLM default 51 piecewise capture sizes exceed the cap (48 * 51 + 51 = 2499 > 1900),
triggering `torchada graph-exec rotation` (11-min cold start, 11.7 GiB VRAM waste,
and 6x-27x decode latency collapse on small/medium batches).
"""
from __future__ import annotations

from typing import List, Tuple

MUSA_SAFE_GRAPH_CAP = 1750
DEFAULT_GEOMETRIC_LADDER = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]


def plan_musa_cudagraph_config(
    num_hidden_layers: int,
    max_num_seqs: int = 512,
    prefer_full_decode_only: bool = True,
    safe_cap: int = MUSA_SAFE_GRAPH_CAP,
) -> Tuple[str, List[int]]:
    """Compute a rotation-free (cudagraph_mode, capture_sizes) plan for MTT S5000.

    Returns:
        (cudagraph_mode_name, capture_sizes)
    """
    if num_hidden_layers < 0:
        raise ValueError(f"num_hidden_layers must be >= 0, got {num_hidden_layers}")
    if max_num_seqs < 1:
        raise ValueError(f"max_num_seqs must be >= 1, got {max_num_seqs}")
    if safe_cap < 1:
        raise ValueError(f"safe_cap must be >= 1, got {safe_cap}")

    ladder = [s for s in DEFAULT_GEOMETRIC_LADDER if s <= max_num_seqs]
    if not ladder:
        ladder = [1]

    if prefer_full_decode_only:
        # FULL_DECODE_ONLY creates 1 graph per capture size (total <= 15 << 1900),
        # avoids piecewise fragmentation, and keeps MUSA native C++ RMSNorm/FP8 ops active.
        return "FULL_DECODE_ONLY", ladder[:safe_cap]

    # Under FULL_AND_PIECEWISE, total live graphs ~= (num_layers + 1) * len(sizes).
    max_sizes = max(1, safe_cap // max(1, num_hidden_layers + 1))
    if len(ladder) > max_sizes:
        if max_sizes == 1:
            ladder = [ladder[0]]
        else:
            # Keep endpoints and evenly subsample geometric ladder
            indices = sorted({0, len(ladder) - 1} | {
                int(round(i * (len(ladder) - 1) / (max_sizes - 1)))
                for i in range(max_sizes)
            })
            ladder = [ladder[i] for i in indices][:max_sizes]
    return "FULL_AND_PIECEWISE", ladder
