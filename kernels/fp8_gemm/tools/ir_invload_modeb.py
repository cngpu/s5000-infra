#!/usr/bin/env python3
"""Custom LLVM IR pass for Mode B: inject !invariant.load on read-only sA/sB global float loads."""
import re, sys
from pathlib import Path

def main():
    inp, outp = Path(sys.argv[1]), Path(sys.argv[2])
    txt = inp.read_text()
    # Find max metadata ID
    ids = [int(x) for x in re.findall(r"^!(\d+)\s*=", txt, flags=re.M)]
    inv_id = (max(ids) + 1) if ids else 9999
    pat = re.compile(r"^(\s*%[\w.]+\s*=\s*load float, float\*\s+%[\w.]+,\s*align 4,\s*!tbaa !\d+)(\s*)$", re.M)
    new_txt, n = pat.subn(rf"\1, !invariant.load !{inv_id}\2", txt)
    if n > 0:
        new_txt += f"\n!{inv_id} = !{{}}\n"
    outp.write_text(new_txt)
    print(f"[ir_invload_modeb] tagged {n} sA/sB loads with !invariant.load !{inv_id}")

if __name__ == "__main__":
    main()
