#!/usr/bin/env python3
"""
Portable LLVM IR -> MTGPU llc -> lld -> musafb -> host .so build pipeline for MP31 (MUSA 5.2.0+).

Supports:
  1. .mu -> device LLVM IR (.ll) via mcc --cuda-device-only -S -emit-llvm
  2. Optional Python LLVM IR transform script (--ir-pass <script.py> [--ir-pass-args "..."])
  3. Optional LLVM opt passes (--opt-flags "...")
  4. llc -march=mtgpu -mcpu=mp_31 --mtgpu-dump-metadata [custom MTGPU flags] -> device .o
  5. Automatic parsing of MTGPU YAML metadata (temp_reg_count, private_memory_size/spills,
     slot_reg_count, shared_reg_count, shared_memory_size, internal_reg_count)
  6. lld -> .out -> clang-offload-bundler -> .musafb -> mcc --cuda-host-only -> final .so
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import shlex
import site
import subprocess
import sys
import time
from pathlib import Path


def run_cmd(cmd, env=None, capture=False, verbose=False):
    if verbose:
        print("[CMD]", " ".join(shlex.quote(str(x)) for x in cmd), flush=True)
    res = subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
    )
    if res.returncode != 0:
        if capture:
            sys.stderr.write(res.stdout or "")
            sys.stderr.write(res.stderr or "")
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(map(str, cmd))}")
    return (res.stdout or "") + (res.stderr or "")


def discover_musa_toolchain() -> dict:
    """Auto-discover MUSA SDK, LLVM tools, linker plugins, and MUTLASS/MATE include paths."""
    musa_sdk = os.environ.get("MUSA_SDK") or os.environ.get("MUSA_HOME") or "/usr/local/musa"
    extra_root = os.environ.get("MUSA_EXTRA_ROOT", "")

    bin_candidates = [f"{musa_sdk}/bin"]
    if extra_root:
        bin_candidates.insert(0, f"{extra_root}/musa/bin")
    musa_bin = next((b for b in bin_candidates if Path(b, "llc").exists()), f"{musa_sdk}/bin")

    gold_candidates = [f"{musa_sdk}/lib/LLVMgold.so"]
    if extra_root:
        gold_candidates.insert(0, f"{extra_root}/musa/lib/LLVMgold.so")
    gold_candidates.extend(glob.glob(f"{musa_sdk}/**/LLVMgold.so", recursive=True))
    llvm_gold = next((g for g in gold_candidates if Path(g).exists()), "")

    trap_candidates = []
    if extra_root:
        trap_candidates.extend(glob.glob(f"{extra_root}/musa/lib/clang/*/lib/linux/trap_handler.o"))
    trap_candidates.extend(glob.glob(f"{musa_sdk}/lib/clang/*/lib/linux/trap_handler.o"))
    trap_handler = next((t for t in trap_candidates if Path(t).exists()), "")

    mutlass_inc = os.environ.get("MUTLASS_INC") or os.environ.get("MUTLASS_INCLUDE_DIR") or ""
    mate_inc = os.environ.get("MATE_INC") or ""

    if not mutlass_inc or not Path(mutlass_inc).is_dir():
        cands = [
            Path(f"{musa_sdk}/include"),
            Path("/opt/mutlass/include"),
            Path("/usr/local/include/mutlass"),
        ]
        for sp in list(sys.path) + (site.getsitepackages() if hasattr(site, "getsitepackages") else []):
            if sp:
                cands.append(Path(sp) / "mate" / "data" / "mutlass" / "include")
                cands.append(Path(sp) / "tilelang" / "3rdparty" / "mutlass" / "include")
        for pkg_name, rel in (("mate", "data/mutlass/include"), ("tilelang", "3rdparty/mutlass/include")):
            try:
                spec = importlib.util.find_spec(pkg_name)
                if spec and spec.origin:
                    cands.append(Path(spec.origin).resolve().parent / rel)
            except Exception:
                pass
        found = next((c for c in cands if (c / "mute" / "arch" / "mma_mp31_sqmma.hpp").exists()), None)
        mutlass_inc = str(found) if found else f"{musa_sdk}/include"

    if not mate_inc or not Path(mate_inc).is_dir():
        cands_m = []
        try:
            spec = importlib.util.find_spec("mate")
            if spec and spec.origin:
                cands_m.append(Path(spec.origin).resolve().parent / "data" / "include")
        except Exception:
            pass
        found_m = next((c for c in cands_m if c.is_dir()), None)
        mate_inc = str(found_m) if found_m else ""

    lib_dirs = [f"{musa_sdk}/lib"]
    if extra_root:
        for sub in ("system", "musa/lib"):
            p = f"{extra_root}/{sub}"
            if Path(p).is_dir():
                lib_dirs.append(p)

    return {
        "musa_sdk": musa_sdk,
        "musa_bin": musa_bin,
        "llvm_gold": llvm_gold,
        "trap_handler": trap_handler,
        "mutlass_inc": mutlass_inc,
        "mate_inc": mate_inc,
        "lib_dirs": lib_dirs,
    }


def parse_mtgpu_metadata(yaml_text: str):
    """Extract per-kernel register/spill/SMEM metrics from llc --mtgpu-dump-metadata output."""
    kernels = []
    blocks = re.split(r"(?=^\s*-\s*\.arch_id:)", yaml_text, flags=re.MULTILINE)
    fields = [
        "name",
        "temp_reg_count",
        "private_memory_size",
        "shared_memory_size",
        "shared_reg_count",
        "slot_reg_count",
        "internal_reg_count",
        "coef_reg_count",
        "temp_reg_max_num",
        "max_block_size",
        "wave_mode",
        "has_barrier",
    ]
    for blk in blocks:
        if ".arch_id:" not in blk:
            continue
        info = {}
        for f in fields:
            m = re.search(rf"^\s{{4}}\.{f}:\s*(.+?)\s*$", blk, flags=re.MULTILINE)
            if m:
                val = m.group(1).strip().strip("\"'")
                if val.isdigit():
                    info[f] = int(val)
                elif val in ("true", "false"):
                    info[f] = (val == "true")
                else:
                    info[f] = val
        if "name" in info:
            kernels.append(info)
    return kernels


def main():
    default_work = os.environ.get("LOCAL_WORK") or f"/tmp/mp31_llvm_build_{os.getuid()}"
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Input .mu source file")
    ap.add_argument("--out", required=True, help="Output .so path")
    ap.add_argument("--work-dir", "--work", dest="work_dir", default=default_work)
    ap.add_argument("--tag", default="build", help="Prefix for intermediate files in work-dir")
    ap.add_argument("--include", action="append", default=[], help="Extra -I include dirs")
    ap.add_argument("--define", action="append", default=[], help="Extra -D macros")
    ap.add_argument("--mcc-device-flags", default="", help="Extra flags for device .ll emission")
    ap.add_argument("--opt-flags", default="", help="Optional LLVM opt flags (e.g. -O3)")
    ap.add_argument("--ir-pass", default="", help="Python IR pass script: script.py <in.ll> <out.ll> [extra]")
    ap.add_argument("--ir-pass-args", default="", help="Extra args for --ir-pass")
    ap.add_argument("--llc-flags", default="", help="Extra flags passed to llc (MTGPU backend flags)")
    ap.add_argument("--reuse-ll", default="", help="Skip mcc device frontend and start from existing .ll")
    ap.add_argument("--keep-ll", default="", help="Copy final .ll to this path")
    ap.add_argument("--meta-json", default="", help="Write parsed metadata JSON to this path")
    ap.add_argument("--llc-only", action="store_true", help="Stop after llc + metadata parse")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    tc = discover_musa_toolchain()
    musa_sdk = tc["musa_sdk"]
    musa_bin = tc["musa_bin"]

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    src = Path(args.src).resolve()
    out_so = Path(args.out).resolve()
    out_so.parent.mkdir(parents=True, exist_ok=True)

    ll_raw = work / f"{args.tag}.raw.ll"
    ll_cur = work / f"{args.tag}.cur.ll"
    dev_o = work / f"{args.tag}.mp31.o"
    dev_out = work / f"{args.tag}.mp31.out"
    musafb = work / f"{args.tag}.musafb"

    inc_flags = [f"-I{tc['mutlass_inc']}", f"-I{musa_sdk}/include"]
    if tc["mate_inc"]:
        inc_flags.append(f"-I{tc['mate_inc']}")
    for d in args.include:
        inc_flags.append(f"-I{d}")
    def_flags = [f"-D{d}" for d in args.define]

    t0 = time.time()

    if args.reuse_ll:
        ll_raw = Path(args.reuse_ll).resolve()
        ll_cur = ll_raw
    else:
        cmd_emit = [
            f"{musa_sdk}/bin/mcc",
            f"--musa-path={musa_sdk}",
            "-x", "musa",
            "--offload-arch=mp_31",
            "--cuda-device-only",
            "-O3",
            "-std=c++17",
            "-fmusa-flush-denormals-to-zero",
            "-S", "-emit-llvm",
            *inc_flags,
            *def_flags,
            *shlex.split(args.mcc_device_flags),
            str(src),
            "-o", str(ll_raw),
        ]
        run_cmd(cmd_emit, verbose=args.verbose)
        ll_cur = ll_raw

    t_emit = time.time()

    if args.ir_pass:
        ll_pass = work / f"{args.tag}.pass.ll"
        cmd_pass = [
            sys.executable,
            args.ir_pass,
            str(ll_cur),
            str(ll_pass),
            *shlex.split(args.ir_pass_args),
        ]
        out_pass = run_cmd(cmd_pass, capture=True, verbose=args.verbose)
        if out_pass.strip():
            print(out_pass.strip(), flush=True)
        ll_cur = ll_pass

    if args.opt_flags:
        ll_opt = work / f"{args.tag}.opt.ll"
        cmd_opt = [
            f"{musa_bin}/opt",
            "-S",
            *shlex.split(args.opt_flags),
            str(ll_cur),
            "-o", str(ll_opt),
        ]
        run_cmd(cmd_opt, verbose=args.verbose)
        ll_cur = ll_opt

    if args.keep_ll:
        Path(args.keep_ll).parent.mkdir(parents=True, exist_ok=True)
        Path(args.keep_ll).write_text(Path(ll_cur).read_text())

    t_ir = time.time()

    cmd_llc = [
        f"{musa_bin}/llc",
        "-march=mtgpu",
        "-mcpu=mp_31",
        "-O3",
        "--mtgpu-dump-metadata",
        "-filetype=obj",
        *shlex.split(args.llc_flags),
        str(ll_cur),
        "-o", str(dev_o),
    ]
    llc_out = run_cmd(cmd_llc, capture=True, verbose=args.verbose)
    meta = parse_mtgpu_metadata(llc_out)
    t_llc = time.time()

    if not args.llc_only:
        cmd_lld = [
            f"{musa_bin}/lld",
            "-flavor", "gnu",
            "--no-undefined",
            "-shared",
            "--as-needed",
        ]
        if tc["llvm_gold"]:
            cmd_lld.extend(["-plugin", tc["llvm_gold"], "-plugin-opt=mcpu=mp_31", "-plugin-opt=O3"])
        cmd_lld.extend([str(dev_o), "--whole-archive", "--no-whole-archive"])
        if tc["trap_handler"]:
            cmd_lld.append(tc["trap_handler"])
        cmd_lld.extend(["-o", str(dev_out)])
        run_cmd(cmd_lld, verbose=args.verbose)

        cmd_bundle = [
            f"{musa_bin}/clang-offload-bundler",
            "-type=o",
            "-bundle-align=4096",
            "-targets=host-x86_64-unknown-linux,musa-mtgpu-mt-musa--mp_31",
            f"-inputs=/dev/null,{dev_out}",
            f"-outputs={musafb}",
        ]
        run_cmd(cmd_bundle, verbose=args.verbose)

        tmp_so = out_so.parent / f".{out_so.name}.tmp.{os.getpid()}"
        lib_flags = [f"-L{d}" for d in tc["lib_dirs"]]
        cmd_host = [
            f"{musa_sdk}/bin/mcc",
            f"--musa-path={musa_sdk}",
            "-x", "musa",
            "--offload-arch=mp_31",
            "--cuda-host-only",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            *inc_flags,
            *def_flags,
            "-Xclang", "-fcuda-include-gpubinary",
            "-Xclang", str(musafb),
            str(src),
            *lib_flags,
            "-lmusart",
            "-lmusa",
            "-o", str(tmp_so),
        ]
        run_cmd(cmd_host, verbose=args.verbose)
        os.replace(tmp_so, out_so)

    t_end = time.time()
    report = {
        "src": str(src),
        "out": str(out_so) if not args.llc_only else None,
        "llc_flags": args.llc_flags,
        "opt_flags": args.opt_flags,
        "ir_pass": args.ir_pass,
        "timings_s": {
            "emit_ll": round(t_emit - t0, 2),
            "ir_opt": round(t_ir - t_emit, 2),
            "llc": round(t_llc - t_ir, 2),
            "link_host": round(t_end - t_llc, 2),
            "total": round(t_end - t0, 2),
        },
        "kernels": meta,
    }
    if args.meta_json:
        Path(args.meta_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.meta_json).write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"[llvm_build] total={report['timings_s']['total']}s "
        f"(ll={report['timings_s']['emit_ll']}s, llc={report['timings_s']['llc']}s) kernels={len(meta)}",
        flush=True,
    )
    for k in meta:
        short_name = k["name"]
        if len(short_name) > 72:
            short_name = short_name[:69] + "..."
        print(
            f"  kernel={short_name} | temp_reg={k.get('temp_reg_count')} | spill_B={k.get('private_memory_size')} | "
            f"sl_reg={k.get('slot_reg_count')} | sh_reg={k.get('shared_reg_count')} | smem_B={k.get('shared_memory_size')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
