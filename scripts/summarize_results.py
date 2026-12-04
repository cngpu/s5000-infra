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

    ta = res_dir / "track_a_single_gpu.json"
    if ta.exists():
        d = json.loads(ta.read_text())
        opt = d["qwen3_30b_a3b_fp8_tp1"]
        stk = d["qwen3_30b_a3b_fp8_tp1_stock"]["default_51_sizes"]
        ctrl = d["qwen3_30b_a3b_fp8_tp1_stock"]["fixed_sizes_control"]
        print("\n[Track A: Single-GPU TP1 Qwen3-30B-A3B-FP8 & Dense/MoE Post-Grad DeepGEMM Fusions]")
        print(
            f"  TP1 Init/VRAM: stock_51={stk['init_s']:.1f}s ({stk['gpu_memory_delta_bytes']/2**30:.1f} GiB) -> "
            f"opt_decode_only={opt['init_s']:.1f}s ({opt['gpu_memory_delta_bytes']/2**30:.1f} GiB, -{(stk['gpu_memory_delta_bytes']-opt['gpu_memory_delta_bytes'])/2**30:.1f} GiB)"
        )
        for rc, ro in zip(ctrl["benchmarks"], opt["benchmarks"]):
            print(
                f"  TP1 BS={ro['batch']:3d}: ctrl={rc['output_tokens_per_s']:7.1f} | "
                f"opt={ro['output_tokens_per_s']:7.1f} out tok/s"
            )
        dg = d["deepgemm_layers"]["rows"]
        r0 = next(r for r in dg if r["h"] == 2048 and r["tokens"] == 128 and r["op"] == "add_rms_deepgemm")
        s0 = next(r for r in dg if r["h"] == 2560 and r["tokens"] == 128 and r["op"] == "silu_deepgemm")
        print(
            f"  Post-Grad DeepGEMM: add_rms H=2048 T=128 {r0['unfused_gpu_us']:.1f} -> {r0['patched_gpu_us']:.1f}us ({r0['speedup_vs_unfused']:.2f}x) | "
            f"silu H=2560 T=128 {s0['unfused_gpu_us']:.1f} -> {s0['patched_gpu_us']:.1f}us ({s0['speedup_vs_unfused']:.2f}x)"
        )

    t4 = res_dir / "track4_sglang_mooncake.json"
    if t4.exists():
        b = json.loads(t4.read_text())["benchmarks"]
        sg = b["sglang"]["results"]
        nv = b["nvlink"]["results"]
        t32_w = next(x for x in nv["transfers"] if x["bytes"] == 33554432 and x["direction"] == "write")
        t32_r = next(x for x in nv["transfers"] if x["bytes"] == 33554432 and x["direction"] == "read")
        b_w = next(x for x in nv["batch_transfers"] if x["direction"] == "write")
        b_r = next(x for x in nv["batch_transfers"] if x["direction"] == "read")
        print("\n[Track 4: SGLang mp_31 HiCache & Mooncake MUSA 5.2 IPC]")
        print(
            f"  SGLang Qwen3-30B-A3B-FP8 TP1: warm_host_restore={sg['after_eviction_warm']['seconds']*1000:.1f}ms "
            f"({sg['after_eviction_warm']['output_tokens_per_s']:.1f} tok/s, exact_match={sg['exact_greedy_output_match']}) | "
            f"BS=4 uncached={sg['batch_4_uncached_median_output_tokens_per_s']:.1f} tok/s"
        )
        print(
            f"  Mooncake MT2 IPC: 32MiB write={t32_w['GB_per_s']:.2f} GB/s, read={t32_r['GB_per_s']:.2f} GB/s | "
            f"64x64KiB batch write={b_w['GB_per_s']:.2f} GB/s, read={b_r['GB_per_s']:.2f} GB/s"
        )

    t5 = res_dir / "track5_vmm_and_train.json"
    if t5.exists():
        d = json.loads(t5.read_text())
        tp2 = d["live_vllm_tp2"]["metrics"]
        tr = d["training"]["metrics"]
        print("\n[Track 5: MUSA VMM Sleep-Mode (vLLM TP2) & Training Kernels]")
        print(
            f"  vLLM TP2 Qwen3-30B-A3B-FP8: L1 freed={tp2['level1']['freed_gib']:.2f} GiB "
            f"(wake={tp2['level1']['wake_ms']/1000:.2f}s, recaptures={tp2['level1']['graph_recaptures']}) | "
            f"L2 freed={tp2['level2']['freed_gib']:.2f} GiB (wake={tp2['level2']['wake_ms']:.0f}ms)"
        )
        sw = tr["swiglu"][0]["forward_backward"]
        print(
            f"  SwiGLU 4096x4096 BF16 fwd+bwd: {sw['eager']['musa_event_ms']:.3f}ms -> "
            f"{sw['native']['musa_event_ms']:.3f}ms ({sw['eager']['musa_event_ms']/sw['native']['musa_event_ms']:.2f}x)"
        )


if __name__ == "__main__":
    main()
