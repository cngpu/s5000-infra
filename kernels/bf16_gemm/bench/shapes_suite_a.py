"""Standard BF16 GEMM training benchmark shape suite for MTT S5000 (MP31).

Layouts (all tensors are contiguous row-major in memory):
  TN (layout=0): A[M, K] @ B[N, K]^T -> C[M, N]   (PyTorch F.linear forward; A=K-major, B=K-major)
  NN (layout=1): A[M, K] @ B[K, N]   -> C[M, N]   (Backward dX = dY @ W;    A=K-major, B=N-major)
  NT (layout=2): A[K, M]^T @ B[K, N] -> C[M, N]   (Backward dW = dY^T @ X;  A=M-major, B=N-major)
"""
from dataclasses import dataclass

LAYOUT_TO_ID = {"TN": 0, "NN": 1, "NT": 2}
ID_TO_LAYOUT = {0: "TN", 1: "NN", 2: "NT"}

@dataclass(frozen=True)
class GemmCase:
    name: str
    M: int
    N: int
    K: int
    layout: str  # "TN", "NN", "NT"
    category: str

    @property
    def flops(self) -> float:
        return 2.0 * float(self.M) * float(self.N) * float(self.K)

    @property
    def layout_id(self) -> int:
        return LAYOUT_TO_ID[self.layout]

SHAPES: list[GemmCase] = [
    # --- 1. Canonical Square Peak Reference ---
    GemmCase("sq_4096_tn",        4096,  4096,  4096, "TN", "square"),
    GemmCase("sq_4096_nn",        4096,  4096,  4096, "NN", "square"),
    GemmCase("sq_4096_nt",        4096,  4096,  4096, "NT", "square"),
    GemmCase("sq_8192_tn",        8192,  8192,  8192, "TN", "square"),
    GemmCase("sq_8192_nn",        8192,  8192,  8192, "NN", "square"),
    GemmCase("sq_8192_nt",        8192,  8192,  8192, "NT", "square"),

    # --- 2. Wan2.2 5B DiT / World Model Training (D=3072, FFN=14336) ---
    GemmCase("dit_proj_tn",      16384,  3072,  3072, "TN", "dit_fwd"),
    GemmCase("dit_qkv_tn",       16384,  9216,  3072, "TN", "dit_fwd"),
    GemmCase("dit_ffn_up_tn",    16384, 14336,  3072, "TN", "dit_fwd"),
    GemmCase("dit_ffn_dn_tn",    16384,  3072, 14336, "TN", "dit_fwd"),
    GemmCase("dit_ffn_dx_nn",    16384,  3072, 14336, "NN", "dit_bwd_dx"),
    GemmCase("dit_ffn_dw_nt",     3072, 14336, 16384, "NT", "dit_bwd_dw"),
    GemmCase("dit_up_dw_nt",     14336,  3072, 16384, "NT", "dit_bwd_dw"),

    # --- 3. LLM 8B / 19B / 70B Training ---
    GemmCase("llm8b_up_tn",       8192, 14336,  4096, "TN", "llm_fwd"),
    GemmCase("llm8b_dn_tn",       8192,  4096, 14336, "TN", "llm_fwd"),
    GemmCase("llm19b_proj_tn",    8192,  5120,  5120, "TN", "llm_fwd"),
    GemmCase("llm19b_up_tn",      8192, 13824,  5120, "TN", "llm_fwd"),
    GemmCase("llm70b_up_tn",      4096, 28672,  8192, "TN", "llm_fwd"),
    GemmCase("llm70b_dn_tn",      4096,  8192, 28672, "TN", "llm_fwd"),
    GemmCase("llm70b_dx_nn",      8192,  8192, 28672, "NN", "llm_bwd_dx"),
    GemmCase("llm_long_dw_nt",    8192,  4096, 32768, "NT", "llm_bwd_dw"),

    # --- 4. Small-Batch / Tall-Skinny / Non-Aligned Edge Shapes ---
    GemmCase("sm_ffn_up_tn",      1024, 14336,  3072, "TN", "small_m"),
    GemmCase("sm_ffn_dn_tn",      1024,  3072, 14336, "TN", "small_m"),
    GemmCase("edge_2700_tn",      2700,  3072,  3072, "TN", "edge_unaligned"),
    GemmCase("edge_6144_tn",      6144,  6144,  6144, "TN", "edge_nonpow2"),
]

# Fast subset (8 representative shapes) for quick worker iteration loops
FAST_SUBSET_NAMES = {
    "sq_4096_tn", "sq_8192_tn", "sq_4096_nn", "sq_4096_nt",
    "dit_ffn_up_tn", "dit_ffn_dw_nt", "sm_ffn_dn_tn", "edge_2700_tn",
}
