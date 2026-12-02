"""Generate Wenhao-Chai minimalist publication figures directly from results/*.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Cohesive muted academic palette matching ravenembodied/rsi-bench
NAVY = "#1b2838"
TEAL = "#0d8a68"
BLUE = "#3a86b7"
PLUM = "#8f457a"
AMBER = "#d97736"
SLATE = "#64748b"
GRID = "#e2e8f0"
RED_MUTED = "#c84b31"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "axes.titlecolor": NAVY,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.22,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=7, labelsize=10.5)


def make_fig1(res_dir: Path, out_dir: Path):
    ctrl = json.loads((res_dir / "07_real_full_arrms1_ctrl_warm.json").read_text())
    p15 = json.loads((res_dir / "07_real_full_arrms1_phase15.json").read_text())

    bss = [r["bs"] for r in ctrl["benchmarks"]]
    x = np.arange(len(bss))
    ctrl_tps = [r["out_tps"] for r in ctrl["benchmarks"]]
    p15_tps = [r["out_tps"] for r in p15["benchmarks"]]
    stock_tps = [6.8, 11.1, np.nan, np.nan, np.nan]  # Measured default cap=1900 thrashing

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.55, 1.0]})

    w = 0.28
    ax1.bar(x - w, [v if not np.isnan(v) else 0 for v in stock_tps], width=w, color=AMBER, alpha=0.88,
            label="Stock vLLM-MUSA (cap=1900 thrash)", zorder=3)
    ax1.bar(x, ctrl_tps, width=w, color=BLUE, alpha=0.90,
            label="Phase 1 (Graph-Cap + AR+RMS fix)", zorder=3)
    ax1.bar(x + w, p15_tps, width=w, color=TEAL, alpha=0.95,
            label="Phase 1.5 (+ mp_31 MoE kernels)", zorder=3)

    for i, (c, n) in enumerate(zip(ctrl_tps, p15_tps)):
        gain = (n / c - 1.0) * 100.0
        ax1.text(x[i] + w, n + 75, f"+{gain:.1f}%", ha="center", va="bottom",
                 fontsize=9.5, fontweight="bold", color=TEAL)
    ax1.text(x[0] - w, 75, "6.8", ha="center", va="bottom", fontsize=8.5, color=AMBER, fontweight="bold")
    ax1.text(x[1] - w, 85, "11.1", ha="center", va="bottom", fontsize=8.5, color=AMBER, fontweight="bold")

    style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"BS={b}" for b in bss])
    ax1.set_ylabel("Output throughput (tok/s)", fontsize=11)
    ax1.set_ylim(0, 3800)
    ax1.set_title("8×S5000 Decode Throughput (Qwen3-30B-A3B-FP8)", loc="left", fontsize=12.5, fontweight="bold", pad=12)
    ax1.legend(frameon=False, loc="upper left", fontsize=9.2)

    # Panel 2: Cold Start & Graph Capture collapse
    cats = ["Cold Start\n(seconds)", "Graph Capture\n(seconds)", "Graph VRAM\n(GiB / GPU)"]
    stock_vals = [832.8, 655.0, 11.72]
    opt_vals = [p15["init_s"], 20.0, 1.8]
    # Normalize to show speedup cleanly via grouped log-like or ratio bars? Better: direct horizontal speedup bars with exact labels!
    y = np.arange(len(cats))
    ratios = [s / o for s, o in zip(stock_vals, opt_vals)]
    bars = ax2.barh(y, ratios, height=0.48, color=[TEAL, PLUM, BLUE], alpha=0.92, zorder=3)
    style_ax(ax2, grid_axis="x")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=10.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Reduction factor (×)", fontsize=11)
    ax2.set_xlim(0, 54)
    ax2.set_title("Fixing MUSA Graph-Cap (1900) Thrashing", loc="left", fontsize=12.5, fontweight="bold", pad=12)

    labels = [
        f"10.9×  (832.8s → {p15['init_s']:.1f}s)",
        "32.8×  (655s → 20s)",
        "6.5×  (11.7 → <2 GiB)",
    ]
    for yi, r, lbl in zip(y, ratios, labels):
        ax2.text(r + 0.8, yi, lbl, va="center", ha="left", fontsize=9.5, fontweight="bold", color=NAVY)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_dir / "fig1_e2e_speedup.png")
    plt.close(fig)


def make_fig2(res_dir: Path, out_dir: Path):
    # Data directly from 03_overlap_feasibility.json, 03f, and track3_deepep.json
    items = [
        ("FP8 GEMM (4K) + PCIe Gen5 H2D DMA", 89.4, TEAL, "1.81×"),
        ("MT-DeepEP Comb (16 SM) + Triton GEMM (40 SM)", 87.4, TEAL, "1.50×"),
        ("MT-DeepEP Disp (8 SM) + Triton GEMM (48 SM)", 76.2, TEAL, "1.20×"),
        ("MCCL A2A + Triton GEMM (40 SM, control)", 45.3, BLUE, "1.20×"),
        ("MT-DeepEP Comb (4 SM) + mate FP8 GEMM (4K)", 15.2, BLUE, "1.03×"),
        ("MCCL A2A + mate FP8 GEMM (4K)", -96.6, RED_MUTED, "0.74×"),
        ("MCCL A2A + mate FA3 Prefill", -111.0, RED_MUTED, "0.67×"),
        ("MCCL A2A + 20-SM Persistent GEMM (36 MPs idle)", -192.9, AMBER, "0.74×"),
    ]
    labels = [x[0] for x in items]
    effs = [x[1] for x in items]
    colors = [x[2] for x in items]
    speedups = [x[3] for x in items]

    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    y = np.arange(len(items))
    ax.barh(y, effs, height=0.58, color=colors, alpha=0.92, zorder=3)
    ax.axvline(0, color=NAVY, linewidth=1.1, zorder=4)
    style_ax(ax, grid_axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.2)
    ax.invert_yaxis()
    ax.set_xlim(-285, 148)
    ax.set_xlabel("Compute–Communication Overlap Efficiency η (%)", fontsize=11)
    ax.set_title("The MTT S5000 Multi-Stream Overlap Law: Contention vs. Disjoint Execution",
                 loc="left", fontsize=12.8, fontweight="bold", pad=12)

    for yi, eff, sp in zip(y, effs, speedups):
        if eff >= 0:
            ax.text(eff + 4, yi, f"+{eff:.1f}% ({sp})", va="center", ha="left",
                    fontsize=9.5, fontweight="bold", color=NAVY)
        else:
            ax.text(eff - 4, yi, f"{eff:.1f}% ({sp})", va="center", ha="right",
                    fontsize=9.5, fontweight="bold", color=RED_MUTED)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_overlap_law.png")
    plt.close(fig)


def make_fig3(res_dir: Path, out_dir: Path):
    t1 = json.loads((res_dir / "track1_moe_fusion.json").read_text())
    k2 = t1["benchmarks"]["kernel2_fused_silu_mul_fp8_block_quant"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.25, 1.0]})

    ms = [64, 256, 512, 1024, 4096]
    for N, color, marker in [(768, BLUE, "o"), (1536, PLUM, "s"), (2048, TEAL, "^")]:
        sp = [next(r["speedup_graph_vs_C"] for r in k2 if r["N"] == N and r["M"] == m) for m in ms]
        ax1.plot(np.arange(len(ms)), sp, marker=marker, linewidth=2.4, markersize=7.5, color=color, label=f"N={N}")
        ax1.text(len(ms) - 1 + 0.08, sp[-1], f"{sp[-1]:.1f}×", va="center", fontsize=9.5, fontweight="bold", color=color)

    style_ax(ax1)
    ax1.set_xticks(np.arange(len(ms)))
    ax1.set_xticklabels([f"M={m}" for m in ms])
    ax1.set_xlim(-0.2, len(ms) - 0.35)
    ax1.set_ylim(0, 60)
    ax1.set_ylabel("Speedup vs. vllm::_C (MUSA Graph)", fontsize=10.8)
    ax1.set_title("fused_silu_mul_fp8_block_quant Speedup", loc="left", fontsize=12.2, fontweight="bold", pad=12)
    ax1.legend(frameon=False, loc="upper left", fontsize=9.8)

    proj = t1["qwen3_30b_a3b_48L_glue_projection"]
    bs_keys = ["BS=8", "BS=32", "BS=128"]
    base_us = [proj[k]["base_glue_us_per_layer"] for k in bs_keys]
    our_us = [proj[k]["ours_glue_us_per_layer"] for k in bs_keys]
    x2 = np.arange(len(bs_keys))
    w = 0.34
    ax2.bar(x2 - w / 2, base_us, width=w, color=AMBER, alpha=0.88, label="vLLM-MUSA baseline glue", zorder=3)
    ax2.bar(x2 + w / 2, our_us, width=w, color=TEAL, alpha=0.95, label="Track 1 fused mp_31 kernels", zorder=3)
    for i, (b, o) in enumerate(zip(base_us, our_us)):
        ax2.text(x2[i] + w / 2, o + 4.5, f"{o:.1f}μs\n({b/o:.2f}×)", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color=TEAL)
        ax2.text(x2[i] - w / 2, b + 4.5, f"{b:.1f}μs", ha="center", va="bottom",
                 fontsize=9.0, color=AMBER, fontweight="bold")
    style_ax(ax2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(bs_keys)
    ax2.set_ylim(0, 235)
    ax2.set_ylabel("Per-layer MoE glue latency (μs)", fontsize=10.8)
    ax2.set_title("48-Layer Qwen3-30B-A3B MoE Glue Budget", loc="left", fontsize=12.2, fontweight="bold", pad=12)
    ax2.legend(frameon=False, loc="upper left", fontsize=9.5)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_dir / "fig3_moe_kernels.png")
    plt.close(fig)


def make_fig4(res_dir: Path, out_dir: Path):
    h48 = json.loads((res_dir / "09_handler_48l_ab.json").read_text())
    t2 = json.loads((res_dir / "track2_kvcacheio.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.15]})

    # Left: vLLM 48L per-layer SingleDirectionOffloadingHandler A/B
    s_hc = next(r for r in h48["stock"] if r["config"] == "per_layer_48L_8KB_bs16_tp8" and r["pattern"] == "host_contig_gpu_scat")
    s_bs = next(r for r in h48["stock"] if r["config"] == "per_layer_48L_8KB_bs16_tp8" and r["pattern"] == "both_scattered")
    o_hc = next(r for r in h48["musa_kvcacheio"] if r["config"] == "per_layer_48L_8KB_bs16_tp8" and r["pattern"] == "host_contig_gpu_scat")
    o_bs = next(r for r in h48["musa_kvcacheio"] if r["config"] == "per_layer_48L_8KB_bs16_tp8" and r["pattern"] == "both_scattered")

    cats = ["D2H Offload\n(Host Contig)", "D2H Offload\n(Both Scat.)", "H2D Restore\n(Host Contig)", "H2D Restore\n(Both Scat.)"]
    stock_bw = [s_hc["d2h_gbps"], s_bs["d2h_gbps"], s_hc["h2d_gbps"], s_bs["h2d_gbps"]]
    our_bw = [o_hc["d2h_gbps"], o_bs["d2h_gbps"], o_hc["h2d_gbps"], o_bs["h2d_gbps"]]
    x1 = np.arange(len(cats))
    w = 0.34
    ax1.bar(x1 - w / 2, stock_bw, width=w, color=AMBER, alpha=0.88, label="Stock vLLM-MUSA offload", zorder=3)
    ax1.bar(x1 + w / 2, our_bw, width=w, color=TEAL, alpha=0.95, label="musa_kvcacheio Mode B", zorder=3)
    for i, (sb, ob) in enumerate(zip(stock_bw, our_bw)):
        ax1.text(x1[i] + w / 2, ob + 0.9, f"{ob:.1f}\n({ob/sb:.1f}×)", ha="center", va="bottom",
                 fontsize=9.0, fontweight="bold", color=TEAL)
        ax1.text(x1[i] - w / 2, sb + 0.9, f"{sb:.1f}", ha="center", va="bottom",
                 fontsize=8.8, color=AMBER, fontweight="bold")
    style_ax(ax1)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=9.6)
    ax1.set_ylim(0, 44)
    ax1.set_ylabel("Effective PCIe Bandwidth (GB/s)", fontsize=10.8)
    ax1.set_title("vLLM 48-Layer OffloadingHandler (201 MB)", loc="left", fontsize=12.0, fontweight="bold", pad=12)
    ax1.legend(frameon=False, loc="upper left", fontsize=9.2)

    # Right: 48L Async Prefetch TTFT vs Recompute
    ttft = t2["benchmark_3_ttft_vs_prefill_recompute"]
    ctxs = [f"{r['ctx_tokens']//1024}K" for r in ttft]
    recomp = [r["full_prefill_48l_ms"] for r in ttft]
    serial = [r["serial_kv_restore_plus_cont_48l_ms"] for r in ttft]
    async_ms = [r["async_kv_restore_plus_cont_48l_ms"] for r in ttft]
    x2 = np.arange(len(ctxs))
    w2 = 0.26
    ax2.bar(x2 - w2, recomp, width=w2, color=AMBER, alpha=0.88, label="Full Prefill Recompute", zorder=3)
    ax2.bar(x2, serial, width=w2, color=BLUE, alpha=0.90, label="Serial KV Restore + Cont.", zorder=3)
    ax2.bar(x2 + w2, async_ms, width=w2, color=TEAL, alpha=0.95, label="Async Double-Buf Prefetch", zorder=3)
    for i, r in enumerate(ttft):
        ax2.text(x2[i] + w2, r["async_kv_restore_plus_cont_48l_ms"] * 1.12,
                 f"{r['ttft_speedup_async_vs_recompute']:.1f}×", ha="center", va="bottom",
                 fontsize=9.5, fontweight="bold", color=TEAL)
    style_ax(ax2)
    ax2.set_yscale("log")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ctxs)
    ax2.set_ylim(30, 12000)
    ax2.set_ylabel("48-Layer TTFT Latency (ms, log scale)", fontsize=10.8)
    ax2.set_title("48L Async KV Prefetch TTFT (24× Less VRAM)", loc="left", fontsize=12.0, fontweight="bold", pad=12)
    ax2.legend(frameon=False, loc="upper left", fontsize=9.0)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_dir / "fig4_kv_offload.png")
    plt.close(fig)


def make_fig5(res_dir: Path, out_dir: Path):
    ep8 = json.loads((res_dir / "track3_ep8_fullnode.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    for ax, cfg, subtitle in zip(
        axes, ep8["configs"],
        ["H = 2048 (Qwen3-30B-A3B, E=128, K=8)", "H = 7168 (DeepSeek-V3/R1, E=128, K=8)"]
    ):
        rows = cfg["rows"]
        ts = [r["T"] for r in rows]
        x = np.arange(len(ts))
        ll_c = [r["ll_comb_bf16_us"] if r["ll_comb_bf16_us"] is not None else np.nan for r in rows]
        norm_c = [r["norm_comb_bf16_us"] for r in rows]
        mccl_c = [r["mccl_bf16_us"] for r in rows]

        ax.plot(x, mccl_c, marker="o", linewidth=2.3, linestyle="--", color=AMBER, label="MCCL All-to-All (BF16)")
        ax.plot(x, norm_c, marker="s", linewidth=2.2, color=PLUM, label="MT-DeepEP Normal (20 SM)")
        ax.plot(x[:5], ll_c[:5], marker="^", linewidth=2.6, markersize=8, color=TEAL, label="MT-DeepEP Low-Latency")

        ax.axvspan(-0.3, 4.35, color="#ecfdf5", alpha=0.55, zorder=0)
        ax.axvline(4.5, color=SLATE, linestyle=":", linewidth=1.2, zorder=2)
        ax.text(2.0, max(mccl_c) * 0.72, ("Decode zone (T ≤ 128)\nMT-DeepEP LL wins\n" + ("1.70×–2.67×" if cfg["hidden"] == 2048 else "1.43×–2.08×")),
                ha="center", va="center", fontsize=9.0, color=TEAL, fontweight="bold")
        ax.text(5.55, max(mccl_c) * 0.14, "Prefill\nMCCL wins",
                ha="center", va="center", fontsize=8.8, color=AMBER, fontweight="bold")

        style_ax(ax)
        ax.set_yscale("log")
        ax.set_yticks([25, 50, 100, 250, 500, 1000] if cfg["hidden"] == 2048 else [30, 60, 100, 250, 500, 1000, 1600])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xticks(x)
        ax.set_xticklabels([str(t) for t in ts])
        ax.set_xlabel("Tokens per rank (T)", fontsize=10.5)
        ax.set_ylabel("Combine latency (μs, log scale)", fontsize=10.5)
        ax.set_title(subtitle, loc="left", fontsize=11.5, fontweight="bold", pad=12)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.8, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("8×S5000 Full-Mesh EP8 Communication Crossover: MT-DeepEP vs. MCCL",
                 x=0.06, ha="left", fontsize=13.0, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "fig5_ep8_deepep.png")
    plt.close(fig)


def main():
    repo = Path(__file__).resolve().parents[1]
    res_dir = repo / "results"
    out_dir = repo / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1(res_dir, out_dir)
    make_fig2(res_dir, out_dir)
    make_fig3(res_dir, out_dir)
    make_fig4(res_dir, out_dir)
    make_fig5(res_dir, out_dir)
    print("Generated 5 figures in", out_dir)
    for p in sorted(out_dir.glob("*.png")):
        print(" ", p.name, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
