from dataclasses import dataclass

@dataclass(frozen=True)
class ShapeSpec:
    name: str
    category: str
    M: int
    N: int
    K: int
    layout: str  # "TN", "NN", "NT"

# Suite B: 17 Extreme / Small-Tile (MoE, LoRA) / Non-Aligned / Long-Seq 19B LLM Shapes
# Tracked STRICTLY SEPARATELY from Suite A (original 25 standard training shapes).
SHAPES_SUITE_B = [
    # Long-Seq 19B LLM real training shapes (including K%64 != 0 backward dW!)
    ShapeSpec("long33k_qkv_tn","long_seq",       33750, 21504,  5376, "TN"),
    ShapeSpec("long33k_up_tn", "long_seq",       33750, 28672,  5376, "TN"),
    ShapeSpec("long33k_dw_nt", "unalign_k",  5376, 14336, 33750, "NT"),
    # MoE / decode small-M shapes
    ShapeSpec("moe_m64_tn",    "moe",         64,  4608,  5120, "TN"),
    ShapeSpec("moe_m128_tn",   "moe",        128,  4096,  6144, "TN"),
    ShapeSpec("moe_m256_tn",   "moe",        256, 14336,  5376, "TN"),
    ShapeSpec("small_m512_nn", "small_m",    512,  5120, 13824, "NN"),
    # LoRA / skinny-N / ultra-short-K shapes
    ShapeSpec("lora_n64_tn",   "lora",     16384,    64,  5376, "TN"),
    ShapeSpec("lora_k64_tn",   "lora",     16384,  5376,    64, "TN"),
    ShapeSpec("short_k512_tn", "short_k",  16384,  4096,   512, "TN"),
    ShapeSpec("skinny_n512_tn","skinny_n", 16384,   512,  8192, "TN"),
    # Huge-M
    ShapeSpec("huge_m65536_tn","huge_m",   65536,  3072,  3072, "TN"),
    # Odd / non-16B-aligned / non-64-aligned dimensions
    ShapeSpec("odd_m1337_tn",  "odd",       1337,  3072,  3072, "TN"),
    ShapeSpec("odd_m3333_nt",  "odd_nt",    3333,  5376,  7168, "NT"),
    ShapeSpec("odd_m2049_nn",  "odd",       2049,  4096,  3072, "NN"),
    ShapeSpec("unalign_n3080", "unalign",   2048,  3080,  3072, "TN"),
    ShapeSpec("unalign_k3080", "unalign_k", 2048,  3072,  3080, "TN"),
]
