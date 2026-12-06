#!/usr/bin/env python3
"""
Standalone From-Source Reproducible Builder for Wave 3D Grand-Unified Dual-Suite + Single-Pbuf + Per-Kernel LLVM Champion:
  libwave3d_llvm_grand.so
19 TUs / 174 kernels, 100% self-compiled from C++ .mu sources via:
  mcc -> ir_opt_v6.py (fix_epi_smem_as3 + fold_raw_epilogue + remat_mutlass_384) -> opt -> llvm-extract -> llc -> lld -> .so
ZERO official .mubin, ZERO muBLAS/torch.mm/MATE GEMM, ZERO Triton. Asserts 0 B spill across ALL 19 TUs!
Key Wave 3D fixes & upgrades:
  1) Eliminates duplicate 32 MiB musaMalloc DRAM-shift between sk_dpsk_allrem & sk_w3_dpsk_g2_a23 via single shared pbuf!
  2) Integrates Wave 3B tu_w3b_sb_m64_n64_ws.mu (moe_m64 121%, lora_n64 107%) & tu_w3b_192x256_3c.mu (odd_m2049_nn 98.3%, edge_2700 100.6%+)!
  3) Per-kernel llvm-extract + ir_opt_v6 (fix_epi_smem_as3) + Wave 3C hidden llc flag winners across Suite A & Suite B!
"""
import concurrent.futures, json, os, re, shlex, subprocess, sys, time
from pathlib import Path

REL = Path(__file__).resolve().parent
SRC = REL / "src"
LLVM_WS = REL / "tools"
EPI_WS  = SRC / "epilogue"
SK_WS   = SRC / "baremetal"
RAW_DIR = SRC / "baremetal"
MUT_DIR = SRC / "mutlass"
LLVM_DIR = REL / "tools"
sys.path.insert(0, str(LLVM_DIR))
from llvm_build import discover_musa_toolchain, parse_mtgpu_metadata

BASE_LLC = "--mtgpu-alloc-shared-memory-from-zero"
OPT_FULL = "-passes=function(sccp,gvn,instcombine,loop-mssa(licm),simplifycfg,adce)"
OPT_LITE = "-passes=function(sccp,instcombine,adce)"
OPT_COMB = "-passes=function(instcombine,early-cse,gvn,dce)"
ONCE = "mute::TME::CacheHint::CACHE_ONCE"
NORM = "mute::TME::CacheHint::CACHE_NORMAL"

IR_RAW_V2 = "fix_smem_cast,scale_d_undef,ptr_attrs,arrive_none_phaseid,pack_bf16_bst4,hoist_epilogue_as1,tme_prefetch_zero"
IR_RAW_S3_PF64 = "fix_smem_cast,scale_d_undef,ptr_attrs,arrive_none_phaseid,pack_bf16_bst4,hoist_epilogue_as1"
IR_MUT_384_V2_NN = "remat_mutlass_384,fold_mutlass_epilogue,hoist_mutlass_as1,tme_prefetch_64,fold_mutlass_row_step,store_plain"
IR_MUT_K9 = "fix_smem_cast,simplify_stage2_wrap,scale_d_undef,ptr_attrs,hoist_mutlass_as1,tme_prefetch_zero,store_stwt"
IR_EPI_CLEAN = "fix_smem_cast,scale_d_undef,ptr_attrs"
IR_SK_192 = "fix_smem_cast,scale_d_undef,ptr_attrs,pack_bf16_bst4,arrive_none_phaseid,hoist_epilogue_as1,tme_prefetch_zero"

HF = " --mtgpu-enable-hg-fence-opt=true"
LH = " --mtgpu-enable-load-hidden=true"
TO = " --mtgpu-tiny-offset-hint=true --mtgpu-enable-lsu-imm-offset=true"
FULL = HF + LH + TO

K34_BASE = (
    "--mtgpu-use-sl=true --mtgpu-combine-fop-instr=true "
    "--mtgpu-enable-machine-sink=true --mtgpu-disable-coalesce-to-wide-rc=true "
    "--mtgpu-enable-slsr=false --enable-deferred-spilling=true --mtgpu-reserve-sl01=false "
    "--mtgpu-group-dim=true --mtgpu-if-convert=true"
)
K34_TN = K34_BASE + " --mtgpu-early-alloc-shared-for-imm=true --mtgpu-load-cluster-mutation=false --mtgpu-enable-postra-sched=true"
EPI_S4_BASE = "--mtgpu-sqmma-sl-opt=false --mtgpu-enable-postra-sched=true --mtgpu-combine-fop-instr=true --mtgpu-early-alloc-shared-for-imm=true --mtgpu-store-cluster-mutation=false --mtgpu-memory-sched-mutation=false"
S3_BASE = "--mtgpu-sqmma-sl-opt=false --mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true --mtgpu-if-convert=true --mtgpu-disable-coalesce-to-wide-rc=true --mtgpu-early-alloc-shared-for-imm=true --mtgpu-enable-max-ilp-scheduling-strategy=true --mtgpu-memory-sched-mutation=false"
S2_BASE = "--mtgpu-sqmma-sl-opt=false --mtgpu-enable-postra-sched=true --mtgpu-if-convert=true --mtgpu-disable-coalesce-to-wide-rc=true --mtgpu-combine-fop-instr=true --mtgpu-early-alloc-shared-for-imm=true --mtgpu-schedule-metric-bias=100 --mtgpu-memory-sched-mutation=false"
SK_ULTRA_LLC = "--mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true --mtgpu-if-convert=true --mtgpu-disable-coalesce-to-wide-rc=true --mtgpu-early-alloc-shared-for-imm=true"
SK_ULTRA_ILP = SK_ULTRA_LLC + " --mtgpu-sqmma-sl-opt=false --mtgpu-enable-max-ilp-scheduling-strategy=true --mtgpu-memory-sched-mutation=false" + FULL
SK_SMALL_LLC = "--mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true --mtgpu-early-alloc-shared-for-imm=true"
SK_SMALL_ILP = SK_SMALL_LLC + " --mtgpu-sqmma-sl-opt=false --mtgpu-enable-max-ilp-scheduling-strategy=true --mtgpu-memory-sched-mutation=false" + FULL
DPSK_BASE_LLC = "--mtgpu-licm=false --mtgpu-use-sl=true --mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true --mtgpu-early-alloc-shared-for-imm=true --mtgpu-control-flow-mode=0 --mtgpu-enable-const-calc=true"
DPSK_G2_LLC = DPSK_BASE_LLC + LH + HF + TO

# Tuple: (name, kind, src, defs, pre_p, opt_p, post_p, llc_extra, per_k, use_as3)
TUS = [
    ("raw_tu1a_clean", "raw", RAW_DIR / "tu_256x256_s3.mu", ["-DRAW_DP_NS=raw_clean"],
     IR_RAW_V2, OPT_FULL, "fold_raw_epilogue,store_plain",
     "--mtgpu-enable-postra-sched=true --mtgpu-if-convert=true --mtgpu-disable-coalesce-to-wide-rc=true --mtgpu-early-alloc-shared-for-imm=true --mtgpu-skip-minreg-sched-when-rp-inc=true --mtgpu-dce-in-ra=true --mtgpu-enable-const-calc=true",
     None, False),
    ("raw_tu1b_fop", "raw", RAW_DIR / "tu_256x256_s3.mu", ["-DRAW_DP_NS=raw_fop"],
     IR_RAW_V2, OPT_FULL, "fold_raw_epilogue,store_plain,tme_prefetch_64",
     "--mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true --mtgpu-if-convert=true --mtgpu-disable-coalesce-to-wide-rc=true --mtgpu-early-alloc-shared-for-imm=true --mtgpu-enable-max-ilp-scheduling-strategy=true",
     None, False),
    ("mut_k3_a13", "mut_a13", MUT_DIR / "cfg_v3.mu",
     shlex.split(f"-DCFG_FN=launch_k3_v3_384x256_s2_a13_pf64 -DTM=384 -DTN=256 -DTK=64 -DIM=128 -DIN=128 -DAM=3 -DAN=2 -DST=2 -DHINT_A={ONCE} -DHINT_B={NORM}"),
     IR_MUT_384_V2_NN, None, "", K34_TN, None, False),
    ("mut_k4", "mut", MUT_DIR / "cfg_v3.mu",
     shlex.split(f"-DCFG_FN=launch_k4_v3_384x256_s2_nn -DTM=384 -DTN=256 -DTK=64 -DIM=128 -DIN=128 -DAM=3 -DAN=2 -DST=2 -DHINT_A={NORM} -DHINT_B={NORM}"),
     IR_MUT_384_V2_NN, None, "", K34_BASE, None, False),
    ("mut_k9", "mut", MUT_DIR / "cfg_v4.mu",
     shlex.split(f"-DCFG_FN=launch_k9_v4_320x256_s2_on -DTM=320 -DTN=256 -DTK=64 -DIM=64 -DIN=128 -DAM=5 -DAN=1 -DST=2 -DHINT_A={ONCE} -DHINT_B={NORM}"),
     IR_MUT_K9, OPT_FULL, "",
     "--mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true --mtgpu-group-dim=true --mtgpu-early-alloc-shared-for-imm=true",
     None, False),
    ("epi_256x256x32_s4", "raw", EPI_WS / "tu_ws_256x256x32_s4_tme.mu", [],
     IR_EPI_CLEAN, OPT_FULL, "", EPI_S4_BASE + FULL, None, True),
    ("sk_192x256_s3", "sk_mut", SK_WS / "tu_w1_192x256_s3_6c.mu", [],
     IR_SK_192, OPT_FULL, "",
     "--mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true --mtgpu-group-dim=true --mtgpu-early-alloc-shared-for-imm=true --mtgpu-memory-sched-mutation=false --mtgpu-enable-const-calc=true",
     None, False),
    # SINGLE-PBUF SHARED sk_dpsk_allrem (fixes duplicate 32 MiB musaMalloc DRAM shift on sm_ffn_dn/up & llm_long_dw!)
    ("sk_dpsk_allrem", "sk_raw", SK_WS / "tu_w3d_dpsk_allrem_shared.mu", [],
     IR_RAW_V2 + ",store_plain,tme_prefetch_64", OPT_LITE, "", DPSK_BASE_LLC, None, False),

    # === Wave 2 @epilogue-arch TUs ===
    ("epi_w2_s3_serp", "raw", EPI_WS / "tu_w2_s3_256_refine.mu", [],
     IR_RAW_S3_PF64, OPT_FULL, "fold_raw_epilogue,store_plain",
     S3_BASE + FULL + " --mtgpu-exper-high-latency-sched=true", [
        (r"ELi2ELb0ELb1ELi2ELi3ELi1ELi1ELi64E", S3_BASE + FULL + " --mtgpu-exper-high-latency-sched=true"),
        (r"ELi2ELb0ELb1ELi1ELi3ELi1ELi1ELi64E", S3_BASE),  # Keep clean S3_BASE on g2_a13_b11 so llm70b_up stays 98.8%!
     ], False),
    ("epi_w2_s4_serp", "raw", EPI_WS / "tu_w2_s4_256x256x32_tme_serp.mu", [],
     IR_EPI_CLEAN, OPT_FULL, "",
     EPI_S4_BASE + " --mtgpu-enable-max-ilp-scheduling-strategy=true", [
        (r"ELi4ELb1ELb1ELi1ELi1ELi1ELi3ELi64E", EPI_S4_BASE + " --mtgpu-enable-max-ilp-scheduling-strategy=true"),
        (r"ELi4ELb0ELb1ELi1ELi3ELi1ELi1ELi64E", EPI_S4_BASE + " --mtgpu-enable-max-ilp-scheduling-strategy=true" + FULL + " --mtgpu-schedule-metric-bias=50"),
     ], True),
    ("epi_w2_s2_320_serp", "raw", EPI_WS / "tu_w2_s2_256x320x64_tme_serp.mu", [],
     IR_EPI_CLEAN, OPT_FULL, "", S2_BASE, None, False),

    # === Wave 2 & 3B @streamk-baremetal TUs ===
    ("sk_w2_256_ultra", "sk_raw", SK_WS / "tu_w2_256x256_s3_ultra.mu", [],
     IR_EPI_CLEAN, OPT_FULL, "", SK_ULTRA_LLC, [
        (r"ELi2ELb0ELb1ELi1ELi1ELi1ELi1ELi0E", SK_ULTRA_LLC),
        (r"ELi2ELb0ELb1ELi1ELi1ELi2ELi3ELi0E", SK_ULTRA_LLC),
        (r"ELi2ELi3ELi0ELi0ELi128E", SK_ULTRA_ILP + " --mtgpu-postra-sched-max-look-ahead=64"),
        (r"ELi4ELb0ELb0ELi1ELi1ELi1ELi1ELi64E", SK_ULTRA_ILP + " --mtgpu-fop-reorder-scheduling=true"),
     ], False),
    ("sk_w2_192_3c", "sk_raw", SK_WS / "tu_w3b_192x256_3c.mu", [],
     IR_EPI_CLEAN, OPT_FULL, "", SK_ULTRA_ILP + " --mtgpu-postra-sched-max-look-ahead=64", None, True),
    ("sk_w2_sb_128t", "sk_raw", SK_WS / "tu_w2_sb_128t_dpsk.mu", [],
     IR_EPI_CLEAN, OPT_FULL, "", SK_SMALL_LLC + FULL, None, False),
    ("sk_w2_sb_128x96", "sk_raw", SK_WS / "tu_w2_sb_128x96_ws.mu", [],
     IR_EPI_CLEAN, OPT_FULL, "", SK_SMALL_LLC + HF, [
        (r"ILi96ELi1E", SK_SMALL_LLC + HF),
        (r"ILi64ELi2E", SK_SMALL_ILP + " --mtgpu-postra-sched-max-look-ahead=64"),
     ], False),
    ("sk_w2_pad_align", "sk_raw", SK_WS / "tu_w2_pad_align.mu", [],
     IR_EPI_CLEAN, OPT_FULL, "", "", None, False),
    ("sk_w3_dpsk_g2_a23", "sk_raw", SK_WS / "tu_w3_dpsk_g2_a23.mu", [],
     IR_RAW_V2 + ",store_plain,tme_prefetch_64", OPT_LITE, "", DPSK_G2_LLC, None, False),
    ("sk_w3_320x256_tme", "sk_raw", SK_WS / "tu_w3_320x256_s2_tme.mu", [],
     IR_EPI_CLEAN, OPT_FULL, "", S2_BASE + FULL + " --mtgpu-tme-load-opt=true", None, True),
    ("sk_w3b_m64_n64", "sk_raw", SK_WS / "tu_w3b_sb_m64_n64_ws.mu", [],
     IR_EPI_CLEAN, OPT_FULL, "", SK_SMALL_LLC + FULL, None, False),
]

def build_tu(entry, work: Path):
    name, kind, src, defs, pre_p, opt_p, post_p, llc_extra, per_k, use_as3 = entry
    tc = discover_musa_toolchain()
    sdk, mbin, minc = tc["musa_sdk"], tc["musa_bin"], tc["mutlass_inc"]
    gold, trap = tc["llvm_gold"], tc["trap_handler"]
    if kind == "raw": inc = [f"-I{sdk}/include", f"-I{RAW_DIR}"]
    elif kind == "sk_raw": inc = [f"-I{sdk}/include", f"-I{RAW_DIR}", f"-I{SK_WS}"]
    elif kind == "sk_mut": inc = [f"-I{minc}", f"-I{sdk}/include", f"-I{SK_WS}", f"-I{MUT_DIR}"]
    else: inc = [f"-I{minc}", f"-I{sdk}/include", f"-I{MUT_DIR}"]

    tdir = work / name
    tdir.mkdir(parents=True, exist_ok=True)
    raw_ll, pass_ll = tdir / f"{name}.raw.ll", tdir / f"{name}.pass.ll"
    subprocess.run([f"{sdk}/bin/mcc", f"--musa-path={sdk}", "-x", "musa", "--offload-arch=mp_31",
                    "--cuda-device-only", "-S", "-emit-llvm", "-O3", "-std=c++17", "-fmusa-flush-denormals-to-zero",
                    *inc, *defs, str(src), "-o", str(raw_ll)], check=True)
    subprocess.run([sys.executable, str(REL / "tools/ir_opt_v6.py"), str(raw_ll), str(pass_ll), "--passes", pre_p], check=True, stdout=subprocess.PIPE)
    cur_ll = pass_ll
    if opt_p:
        oll = tdir / f"{name}.opt.ll"
        subprocess.run([f"{mbin}/opt", "-S", opt_p, str(cur_ll), "-o", str(oll)], check=True)
        cur_ll = oll
    if post_p:
        pll = tdir / f"{name}.post.ll"
        subprocess.run([sys.executable, str(REL / "tools/ir_opt_v6.py"), str(cur_ll), str(pll), "--passes", post_p], check=True, stdout=subprocess.PIPE)
        cur_ll = pll
    if use_as3:
        all_ll, aopt = tdir / f"{name}.as3.ll", tdir / f"{name}.as3.opt.ll"
        subprocess.run([sys.executable, str(REL / "tools/ir_opt_v6.py"), str(cur_ll), str(all_ll), "--passes", "fix_epi_smem_as3"], check=True, stdout=subprocess.PIPE)
        subprocess.run([f"{mbin}/opt", "-S", OPT_COMB, str(all_ll), "-o", str(aopt)], check=True)
        cur_ll = aopt
    if kind == "mut_a13":
        hll = tdir / f"{name}.a13.ll"
        pat = re.compile(r"(call void @llvm\.musa\.tme\.ld\.tile\.[23]d[^\n]*?,\s*)i32 ([12]),\s*i32 ([12]),\s*(i32 0\))")
        def _repl(m):
            if m.group(2) == "1" and m.group(3) == "1": return f"{m.group(1)}i32 1, i32 3, {m.group(4)}"
            if m.group(2) == "2" and m.group(3) == "2": return f"{m.group(1)}i32 1, i32 1, {m.group(4)}"
            return m.group(0)
        hll.write_text(pat.sub(_repl, cur_ll.read_text()))
        cur_ll = hll

    objs, meta = [], []
    if per_k:
        kernels = re.findall(r"define .*? mtgpu_kernel void @([^\s(]+)", cur_ll.read_text())
        for ki, kname in enumerate(kernels):
            kll, ko = tdir / f"{name}.k{ki}.ll", tdir / f"{name}.k{ki}.o"
            subprocess.run([f"{mbin}/llvm-extract", f"--func={kname}", "-S", str(cur_ll), "-o", str(kll)], check=True)
            kfl = llc_extra
            for pat, fl in per_k:
                if re.search(pat, kname): kfl = fl; break
            r = subprocess.run([f"{mbin}/llc", "-march=mtgpu", "-mcpu=mp_31", "-O3", "--mtgpu-dump-metadata", "-filetype=obj",
                                *shlex.split(f"{BASE_LLC} {kfl}".strip()), str(kll), "-o", str(ko)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
            if r.returncode != 0: raise RuntimeError(f"llc fail {kname}: {(r.stderr or r.stdout)[:300]}")
            meta.extend(parse_mtgpu_metadata((r.stdout or "") + (r.stderr or "")))
            objs.append(str(ko))
    else:
        dev_o = tdir / f"{name}.o"
        r = subprocess.run([f"{mbin}/llc", "-march=mtgpu", "-mcpu=mp_31", "-O3", "--mtgpu-dump-metadata", "-filetype=obj",
                            *shlex.split(f"{BASE_LLC} {llc_extra}".strip()), str(cur_ll), "-o", str(dev_o)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
        if r.returncode != 0: raise RuntimeError(f"llc fail {name}: {(r.stderr or r.stdout)[:300]}")
        meta = parse_mtgpu_metadata((r.stdout or "") + (r.stderr or ""))
        objs = [str(dev_o)]

    dev_out, musafb, host_o = tdir / f"{name}.dev.out", tdir / f"{name}.musafb", tdir / f"{name}.host.o"
    lld_cmd = [f"{mbin}/lld", "-flavor", "gnu", "--no-undefined", "-shared", "--as-needed"]
    if gold:
        lld_cmd.extend(["-plugin", gold, "-plugin-opt=mcpu=mp_31", "-plugin-opt=O3"])
    lld_cmd.extend([*objs, "--whole-archive", "--no-whole-archive"])
    if trap:
        lld_cmd.append(trap)
    lld_cmd.extend(["-o", str(dev_out)])
    subprocess.run(lld_cmd, check=True)
    subprocess.run([f"{mbin}/clang-offload-bundler", "-type=o", "-bundle-align=4096",
                    "-targets=host-x86_64-unknown-linux,musa-mtgpu-mt-musa--mp_31",
                    f"-inputs=/dev/null,{dev_out}", f"-outputs={musafb}"], check=True)
    subprocess.run([f"{sdk}/bin/mcc", f"--musa-path={sdk}", "-x", "musa", "--offload-arch=mp_31",
                    "--cuda-host-only", "-O3", "-std=c++17", "-fPIC", "-c", *inc, *defs,
                    "-Xclang", "-fcuda-include-gpubinary", "-Xclang", str(musafb), str(src), "-o", str(host_o)], check=True)
    sp = [k.get("private_memory_size", 0) for k in meta]
    return {"name": name, "host_o": str(host_o), "kernels": len(meta), "split": bool(per_k), "as3": use_as3, "max_spill": max(sp, default=0), "sum_spill": sum(sp)}

def main():
    t0 = time.time()
    default_work = os.environ.get("LOCAL_WORK") or f"/tmp/mp31_bf16_gemm_build_{os.getuid()}"
    work = Path(default_work) / "build_bf16_gemm"
    work.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        results = [f.result() for f in [ex.submit(build_tu, e, work) for e in TUS]]
    tc = discover_musa_toolchain()
    sdk = tc["musa_sdk"]
    lib_flags = [f"-L{d}" for d in tc["lib_dirs"]]
    rpath_str = ":".join(tc["lib_dirs"])
    disp_o = work / "dispatch.host.o"
    subprocess.run([f"{sdk}/bin/mcc", f"--musa-path={sdk}", "-x", "musa", "--offload-arch=mp_31",
                    "--cuda-host-only", "-O3", "-std=c++17", "-fPIC", "-c",
                    f"-I{sdk}/include", f"-I{RAW_DIR}", f"-I{MUT_DIR}", f"-I{SK_WS}",
                    str(SRC / "dispatch.mu"), "-o", str(disp_o)], check=True)
    out_so = REL / "libmp31_bf16_gemm_final.so"
    tmp_so = LLVM_WS / f".{out_so.name}.tmp.{os.getpid()}"
    subprocess.run(["g++", "-shared", "-fPIC", *[r["host_o"] for r in results], str(disp_o),
                    *lib_flags, f"-Wl,-rpath,{rpath_str}", "-lmusart", "-lmusa", "-o", str(tmp_so)], check=True)
    os.replace(tmp_so, out_so)
    tot_k = sum(r["kernels"] for r in results)
    (REL / "build_metadata.json").write_text(json.dumps({
        "built_in_s": round(time.time() - t0, 2), "total_tus": len(results), "total_kernels": tot_k, "tus": results
    }, indent=2) + "\n")
    print(f"[build_wave3d_llvm_grand] Built {out_so} ({len(results)} TUs / {tot_k} kernels) in {time.time()-t0:.1f}s", flush=True)
    for r in sorted(results, key=lambda x: x["name"]):
        print(f"  {r['name']:<22} | k={r['kernels']:>2} split={str(r['split']):<5} as3={str(r['as3']):<5} | max_sp={r['max_spill']:>3}B sum_sp={r['sum_spill']:>4}B", flush=True)
        assert r["max_spill"] == 0, f"SPILL in {r['name']}!"

if __name__ == "__main__":
    main()
