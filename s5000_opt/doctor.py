"""Read-only S5000 runtime and deployment diagnostics."""
from __future__ import annotations

import ctypes
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

_LIBRARIES = ("libmusart.so.5", "libmusa.so", "libmupti.so", "libmccl.so")
_DRIVER_ATTRIBUTES = {"VMM_SUPPORTED": 102, "DMA_BUF_SUPPORTED": 124, "GPUDIRECT_RDMA_SUPPORTED": 116}
_FP8_FUSIONS = """--compilation-config '{"pass_config":{"fuse_norm_quant":true,"fuse_act_quant":true}}'"""
_COOKBOOK = {
    "1-GPU Dense": 'MUSA_VISIBLE_DEVICES=0 S5000_OPT_ENABLE=1 vllm serve "${DENSE_FP8_MODEL:?set DENSE_FP8_MODEL}" --tensor-parallel-size 1 --dtype bfloat16 ' + _FP8_FUSIONS,
    "1-GPU MoE": "MUSA_VISIBLE_DEVICES=0 S5000_OPT_ENABLE=1 vllm serve /workspace/models/Qwen3-30B-A3B-FP8 --tensor-parallel-size 1 " + _FP8_FUSIONS,
    "8-GPU TP8": "S5000_OPT_ENABLE=1 vllm serve /workspace/models/Qwen3-30B-A3B-FP8 --tensor-parallel-size 8 --enable-expert-parallel",
    "vLLM Sleep Mode (RL)": "S5000_OPT_ENABLE=1 vllm serve /workspace/models/Qwen3-30B-A3B-FP8 --tensor-parallel-size 2 --enable-sleep-mode",
    "SGLang HiCache": "MUSA_VISIBLE_DEVICES=0 S5000_OPT_ENABLE=1 python3 -m sglang.launch_server --model-path /workspace/models/Qwen3-30B-A3B-FP8 --tp 1 --enable-hierarchical-cache --hicache-io-backend kernel --hicache-mem-layout layer_first",
    "Long-context KV offload": "MUSA_VISIBLE_DEVICES=0 S5000_OPT_ENABLE=1 python microbench/09_vllm_kv_offload_e2e.py --tp 1 --tag single_gpu",
}


def _run(args: list[str], timeout: int = 10) -> tuple[str | None, str | None]:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc)
    if proc.returncode:
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        for line in reversed(lines):
            if "libmusart.so.4" in line:
                return None, line
        return None, lines[-1] if lines else f"Exited with status {proc.returncode}"
    return proc.stdout.strip(), None


def _version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _abi_probe(package: str, module: str, patch: str) -> dict:
    _, error = _run([sys.executable, "-c", f"import {module}"], timeout=30)
    if error is None:
        return {"status": "ok"}
    if "libmusart.so.4" in error:
        return {
            "status": "stale_musa_abi",
            "error": error,
            "action": f"Rebuild {package} for MUSA 5 using {patch}, then run with S5000_OPT_ENABLE=1.",
        }
    missing = f"No module named '{package}'" in error or f"No module named '{module}'" in error
    return {"status": "missing" if missing else "error", "error": error}


def _deepep_status(repo_root: Path) -> dict:
    deepep = repo_root / "third_party" / "MT-DeepEP"
    if (deepep / "deep_ep").is_dir() and any(p.is_file() for p in deepep.glob("deep_ep_cpp*.so")):
        return {"status": "ready_via_s5000_opt", "action": "Set S5000_OPT_ENABLE=1 to load the repo-local MT-DeepEP build."}
    return _abi_probe("deep_ep", "deep_ep", "patches/0003-mt-deepep-musa52-build.patch")


def _mooncake_status(repo_root: Path) -> dict:
    explicit = os.environ.get("S5000_MOONCAKE_PATH")
    vendor = repo_root / "third_party" / "Mooncake"
    candidates = [Path(explicit).expanduser()] if explicit else [vendor / "mooncake_install", vendor / "mooncake-wheel", vendor]
    for root in candidates:
        if root.suffix == ".whl" and root.is_file():
            return {"status": "ready_via_s5000_opt", "action": "Set S5000_OPT_ENABLE=1 to unpack and load the MUSA 5.2 Mooncake wheel."}
        if root.is_dir():
            pkg = root if root.name == "mooncake" else root / "mooncake"
            if any(p.is_file() for p in pkg.glob("engine*.so")) or any(
                p.is_file() for d in (root / "dist", root) if d.is_dir() for p in d.glob("mooncake_transfer_engine-*.whl")
            ):
                return {"status": "ready_via_s5000_opt", "action": "Set S5000_OPT_ENABLE=1 to load the MUSA 5.2 Mooncake build."}
    return _abi_probe("mooncake", "mooncake.engine", "patches/0005-mooncake-musa52-and-ipc.patch")


def _driver_attributes(driver, bus_id: str | None) -> dict:
    attrs = dict.fromkeys(_DRIVER_ATTRIBUTES)
    if driver is None or bus_id is None:
        return attrs
    try:
        device = ctypes.c_int()
        if driver.muInit(0) or driver.muDeviceGetByPCIBusId(ctypes.byref(device), bus_id.encode()):
            return attrs
        for name, attribute in _DRIVER_ATTRIBUTES.items():
            value = ctypes.c_int()
            if driver.muDeviceGetAttribute(ctypes.byref(value), attribute, device) == 0:
                attrs[name] = bool(value.value)
    except AttributeError:
        pass
    return attrs


def _gmi_links() -> dict:
    args = ["mthreads-gmi", "-q", "--json"]
    visible = os.environ.get("MUSA_VISIBLE_DEVICES", "")
    selectors = visible.split(",") if visible and all(i.isdecimal() for i in visible.split(",")) else [None]
    links = {}
    for selector in selectors:
        output, _ = _run(args if selector is None else [*args, "-i", selector])
        if not output:
            continue
        try:
            for gpu in json.loads(output).get("GPU", []):
                pci = gpu["PCI"]
                link = pci.get("GPU Link Info", {})
                links[pci["Bus ID"].lower()] = {
                    "generation": link.get("PCIe Generation", {}),
                    "width": link.get("Link Width", {}),
                }
        except (ValueError, KeyError, TypeError):
            continue
    return links


def _gpu_inventory(driver) -> dict:
    report = {"device_count": 0, "devices": []}
    try:
        import torch
        import torch_musa  # noqa: F401

        report["device_count"] = torch.musa.device_count()
        links = _gmi_links() if report["device_count"] else {}
        for i in range(report["device_count"]):
            props = torch.musa.get_device_properties(i)
            capability = torch.musa.get_device_capability(i)
            free, total = torch.musa.mem_get_info(i)
            bus_id = None
            if hasattr(props, "pci_bus_id"):
                bus_id = f"{props.pci_domain_id:08x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
            report["devices"].append({
                "index": i,
                "name": props.name,
                "capability": list(capability),
                "architecture": f"mp_{capability[0]}{capability[1]}",
                "multiprocessors": props.multi_processor_count,
                "l2_cache_bytes": getattr(props, "L2_cache_size", None),
                "vram_free_bytes": free,
                "vram_total_bytes": total,
                "pci_bus_id": bus_id,
                "pcie": links.get(bus_id, {}),
                "driver_attributes": _driver_attributes(driver, bus_id),
            })
    except Exception as exc:
        report["error"] = str(exc)
    return report


def _roce_ports() -> list[dict]:
    ports = []
    for port in sorted(Path("/sys/class/infiniband").glob("*/ports/*")):
        for gid_type in (port / "gid_attrs/types").glob("*"):
            try:
                if gid_type.read_text().strip() != "RoCE v2":
                    continue
                ports.append({
                    "adapter": port.parent.parent.name,
                    "port": port.name,
                    "state": (port / "state").read_text().strip(),
                    "rate": (port / "rate").read_text().strip(),
                })
                break
            except OSError:
                continue
    return ports


def _jit_cache() -> dict:
    default = Path.home() / ".cache/s5000_opt"
    build = os.environ.get("S5000_BUILD_CACHE")
    cache = os.environ.get("S5000_CACHE_DIR")
    result = {}
    for name, directory in (
        ("moe_fusion", build or cache or default),
        ("musa_kvcacheio", cache or build or default),
        ("sglang_hicache", build or cache or default),
        ("musa_vmm", build or cache or default),
        ("train_ops", build or cache or default),
    ):
        root = Path(directory).expanduser() / name
        parent = next((p for p in (root, *root.parents) if p.exists()), root)
        writable = parent.is_dir() and os.access(parent, os.W_OK | os.X_OK)
        entry = {"path": str(root), "writable": writable, "shared_objects": 0, "empty_files": []}
        try:
            for file in root.rglob("*.so"):
                entry["shared_objects"] += 1
                if file.stat().st_size == 0:
                    entry["empty_files"].append(str(file))
        except OSError as exc:
            entry["error"] = str(exc)
        result[name] = entry
    return result


def run_doctor() -> dict:
    """Report runtime availability without compiling kernels or changing configuration."""
    libs = {}
    driver = None
    for name in _LIBRARIES:
        try:
            lib = ctypes.CDLL(name)
            libs[name] = {"loadable": True}
            if name == "libmusa.so":
                driver = lib
        except OSError as exc:
            libs[name] = {"loadable": False, "error": str(exc)}

    musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    mcc = shutil.which("mcc") or shutil.which(str(musa_home / "bin/mcc"))
    mcc_version, mcc_error = _run([mcc, "--version"]) if mcc else (None, "mcc was not found")
    ibstat, ibstat_error = _run(["ibstat"])
    return {
        "versions": {"python": platform.python_version(), **{
            name: _version(name) for name in ("torch", "torch_musa", "vllm", "vllm_musa", "sglang")
        }},
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
        "libraries": libs,
        "mcc": {"path": mcc, "version": mcc_version, "error": mcc_error},
        "gpu": _gpu_inventory(driver),
        "rdma": {
            "mt_peermem": Path("/sys/module/mt_peermem").is_dir(),
            "ibstat": ibstat,
            "ibstat_error": ibstat_error,
            "rocev2_ports": _roce_ports(),
        },
        "abi": {
            "deep_ep": _deepep_status(Path(__file__).resolve().parents[1]),
            "mooncake": _mooncake_status(Path(__file__).resolve().parents[1]),
        },
        "jit_cache": _jit_cache(),
        "cookbook": dict(_COOKBOOK),
    }


def format_doctor(report: dict) -> str:
    lines = ["S5000 runtime doctor", "", "Versions"]
    lines.extend(f"  {name:<11} {value or 'unavailable'}" for name, value in report["versions"].items())
    lines.extend(["", f"LD_LIBRARY_PATH={report['ld_library_path'] or '(unset)'}"])
    for name, entry in report["libraries"].items():
        lines.append(f"  {name:<16} {'loadable' if entry['loadable'] else entry['error']}")
    mcc = report["mcc"]
    lines.append(f"  mcc             {mcc['path'] or mcc['error']}")
    if mcc["version"]:
        lines.append(f"                  {mcc['version'].splitlines()[0]}")

    gpu = report["gpu"]
    lines.extend(["", f"MUSA GPUs ({gpu['device_count']} visible)"])
    if gpu.get("error"):
        lines.append(f"  {gpu['error']}")
    for device in gpu["devices"]:
        l2 = (device["l2_cache_bytes"] or 0) / 2**20
        free, total = (device[key] / 2**30 for key in ("vram_free_bytes", "vram_total_bytes"))
        link = device["pcie"]
        gen = link.get("generation", {}).get("Current", "?")
        width = link.get("width", {}).get("Current", "?")
        lines.append(f"  [{device['index']}] {device['name']} {device['architecture']} | "
                     f"{device['multiprocessors']} MPs | {l2:g} MiB L2 | {free:.1f}/{total:.1f} GiB free | PCIe Gen{gen} {width}")
        attrs = ", ".join(f"{key}={value if value is not None else 'unknown'}" for key, value in device["driver_attributes"].items())
        lines.append(f"      {attrs}")

    rdma = report["rdma"]
    lines.extend(["", f"RDMA (mt_peermem {'loaded' if rdma['mt_peermem'] else 'unavailable'})"])
    for port in rdma["rocev2_ports"]:
        lines.append(f"  RoCEv2 {port['adapter']}/{port['port']}  {port['state']}  {port['rate']}")
    if rdma["ibstat_error"]:
        lines.append(f"  ibstat  {rdma['ibstat_error']}")
    elif rdma["ibstat"]:
        lines.append(f"  ibstat  {rdma['ibstat'].count('Physical state: LinkUp')} links up")

    lines.extend(["", "Optional package ABI"])
    for name, entry in report["abi"].items():
        lines.append(f"  {name:<11} {entry['status']}")
        lines.extend(f"    {entry[key]}" for key in ("error", "action") if key in entry)
    lines.extend(["", "JIT cache"])
    for name, entry in report["jit_cache"].items():
        writable = "writable" if entry["writable"] else "read-only"
        lines.append(f"  {name:<16} {entry['path']} ({writable}, {entry['shared_objects']} libraries)")
        lines.extend(f"    Empty library {path}" for path in entry["empty_files"])
        if entry.get("error"):
            lines.append(f"    {entry['error']}")
    lines.extend(["", "Cookbook"])
    lines.extend(f"  {name}\n    {command}" for name, command in report["cookbook"].items())
    return "\n".join(lines)
