"""Print a concise unified summary of all JSON benchmark results in results/."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    res_dir = Path(__file__).resolve().parents[1] / "results"
    print("=== S5000-Infer-Opt Measured Benchmark Summary ===")

    ctrl = res_dir / "07_real_full_arrms1_ctrl_warm.json"
    p15 = res_dir / "07_real_full_arrms1_phase15.json"
    if ctrl.exists() and p15.exists():
        c, n = json.loads(ctrl.read_text()), json.loads(p15.read_text())
        print("\n[8xS5000 Real Qwen3-30B-A3B-FP8 E2E Warm A/B]")
        print(f"  Init: {c['init_s']:.1f}s -> {n['init_s']:.1f}s (vs 832.8s stock default)")
        for rc, rn in zip(c["benchmarks"], n["benchmarks"]):
            gain = (rn["out_tps"] / rc["out_tps"] - 1.0) * 100.0
            print(
                f"  BS={rc['bs']:3d}: {rc['out_tps']:7.1f} -> {rn['out_tps']:7.1f} out tok/s "
                f"({gain:+5.1f}%) | step {rc['approx_step_ms']:5.2f} -> {rn['approx_step_ms']:5.2f} ms"
            )

    t1 = res_dir / "track1_moe_fusion.json"
    if t1.exists():
        d = json.loads(t1.read_text())
        print("\n[Track 1: 48L MoE Glue Projection (MUSA Graph)]")
        for k, v in d.get("qwen3_30b_a3b_48L_glue_projection", {}).items():
            print(
                f"  {k:6s}: {v['base_glue_us_per_layer']:.1f} -> {v['ours_glue_us_per_layer']:.1f} us/L "
                f"({v['glue_speedup_vs_mupti_baseline']:.2f}x, -{v['saved_ms_per_48L_step']:.2f} ms/step)"
            )

    t2 = res_dir / "track2_kvcacheio.json"
    if t2.exists():
        d = json.loads(t2.read_text())
        print("\n[Track 2: musa_kvcacheio 48L Async Prefetch TTFT]")
        for row in d.get("benchmark_3_ttft_vs_prefill_recompute", []):
            print(
                f"  ctx={row['ctx_tokens']:5d}: recompute={row['full_prefill_48l_ms']:6.1f}ms -> "
                f"async_restore={row['async_kv_restore_plus_cont_48l_ms']:5.1f}ms "
                f"({row['ttft_speedup_async_vs_recompute']:.2f}x TTFT)"
            )

    t3 = res_dir / "track3_ep8_fullnode.json"
    if t3.exists():
        d = json.loads(t3.read_text())
        print("\n[Track 3: 8xS5000 Full-Mesh EP8 MT-DeepEP LL vs MCCL (H=2048)]")
        for row in d["configs"][0]["rows"]:
            if row["ll_disp_fp8_us"] is not None:
                print(
                    f"  T={row['T']:3d}: LL Disp={row['ll_disp_fp8_us']:5.1f}us ({row['speedup_disp']:.2f}x) | "
                    f"LL Comb={row['ll_comb_bf16_us']:5.1f}us ({row['speedup_comb']:.2f}x)"
                )

    kv_s = res_dir / "09_kv_offload_stock_offload.json"
    kv_o = res_dir / "09_kv_offload_musa_kvcacheio.json"
    if kv_s.exists() and kv_o.exists():
        s, o = json.loads(kv_s.read_text()), json.loads(kv_o.read_text())
        print("\n[Live 8xS5000 vLLM OffloadingConnector E2E (16K docs, true GPU eviction)]")
        print(
            f"  Stock Offload : cold_TTFT={s['avg_cold_ttft_ms']:.1f}ms -> "
            f"CPU_restore_TTFT={s['avg_restore_ttft_ms']:.1f}ms ({s['ttft_speedup_vs_cold']:.2f}x)"
        )
        print(
            f"  musa_kvcacheio: cold_TTFT={o['avg_cold_ttft_ms']:.1f}ms -> "
            f"CPU_restore_TTFT={o['avg_restore_ttft_ms']:.1f}ms ({o['ttft_speedup_vs_cold']:.2f}x)"
        )


if __name__ == "__main__":
    main()
