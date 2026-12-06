"""bsa_mp31: Standalone Pure MUSA C++ Block-Sparse Attention for Moore Threads MP31 (MTT S5000)."""
from .api import (
    BSA,
    block_sizes_to_valid_bits,
    block_sparse_attention,
    build_csr_csc_from_mask,
    build_k2q_from_q2k,
    fine_attention_bsa_mp31,
    pack_valid_bits,
)

__all__ = [
    "BSA",
    "block_sparse_attention",
    "fine_attention_bsa_mp31",
    "pack_valid_bits",
    "block_sizes_to_valid_bits",
    "build_csr_csc_from_mask",
    "build_k2q_from_q2k",
]
