"""Command line entry points for S5000 diagnostics."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="s5000_opt")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check the Python, MUSA, and RDMA runtime")
    doctor.add_argument("--json", action="store_true", help="Emit JSON")
    profile = commands.add_parser("profile", help="Profile device kernels in a Python script")
    profile.add_argument("--top", type=int, default=20, help="Maximum rows in the printed kernel table")
    profile.add_argument("--json-out", type=Path, help="Write the full profile as JSON")
    profile.add_argument("script", nargs=argparse.REMAINDER, metavar="-- SCRIPT [ARGS ...]")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        from .doctor import format_doctor, run_doctor

        report = run_doctor()
        print(json.dumps(report, indent=2) if args.json else format_doctor(report))
        return 0

    if args.top < 1:
        profile.error("--top must be positive")
    if len(args.script) < 2 or args.script[0] != "--":
        profile.error("pass the Python script after --")
    script = Path(args.script[1])
    if not script.is_file():
        profile.error(f"script is not a file: {script}")
    output = None
    if args.json_out:
        try:
            output = args.json_out.resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists():
                if not output.is_file():
                    profile.error(f"profile output is not a regular file: {output}")
                os.close(os.open(output, os.O_WRONLY))
            else:
                with tempfile.TemporaryFile(dir=output.parent):
                    pass
        except (OSError, RuntimeError) as exc:
            profile.error(f"cannot write profile output: {exc}")
    from .profiler import format_profile, profile_script

    report = profile_script(str(script), args.script[2:])
    print(format_profile(report, args.top))
    if output:
        try:
            output.write_text(json.dumps(report, indent=2) + "\n")
        except OSError as exc:
            print(f"Could not write profile to {output}: {exc}", file=sys.stderr)
            return 1
    return 0
