from __future__ import annotations

from pathlib import Path
import re

from s5000_opt import MUSA_SAFE_GRAPH_CAP, estimate_musa_graphs, plan_musa_cudagraph_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_graph_budget_strict_cap_invariant():
    for layers in (0, 1, 12, 32, 36, 37, 48, 61, 94, 2000):
        for max_seqs in (1, 2, 8, 24, 64, 128, 256, 512, 1024):
            for prefer_full in (True, False):
                for cap in (1, 2, 5, 12, 15, 48, 49, 50, 97, 98, 100, MUSA_SAFE_GRAPH_CAP):
                    mode, sizes = plan_musa_cudagraph_config(
                        layers,
                        max_num_seqs=max_seqs,
                        prefer_full_decode_only=prefer_full,
                        safe_cap=cap,
                    )
                    assert len(sizes) >= 1
                    assert sizes == sorted(set(sizes))
                    assert all(1 <= s <= max(1, max_seqs) for s in sizes)
                    est = estimate_musa_graphs(mode, layers, len(sizes))
                    assert est <= cap, (
                        f"Budget exceeded: layers={layers}, max_seqs={max_seqs}, "
                        f"prefer_full={prefer_full}, cap={cap} -> ({mode}, {sizes}) est={est}"
                    )


def test_graph_budget_boundary_transitions():
    assert plan_musa_cudagraph_config(48, 512, prefer_full_decode_only=False, safe_cap=48)[0] == "FULL_DECODE_ONLY"
    assert plan_musa_cudagraph_config(48, 512, prefer_full_decode_only=False, safe_cap=49) == (
        "FULL_AND_PIECEWISE",
        [1],
    )
    assert plan_musa_cudagraph_config(48, 512, prefer_full_decode_only=False, safe_cap=98) == (
        "FULL_AND_PIECEWISE",
        [1, 512],
    )
    assert plan_musa_cudagraph_config(48, 256, prefer_full_decode_only=True, safe_cap=1750)[1][-1] == 256
    assert plan_musa_cudagraph_config(48, 512, prefer_full_decode_only=True, safe_cap=5)[1] == [1, 16, 48, 128, 512]


def test_graph_budget_invalid_inputs():
    for args, kwargs in [
        ((-1, 512), {}),
        ((48, 0), {}),
        ((48, 512), {"safe_cap": 0}),
    ]:
        try:
            plan_musa_cudagraph_config(*args, **kwargs)
            raise AssertionError(f"Expected ValueError for {args} {kwargs}")
        except ValueError:
            pass

    try:
        estimate_musa_graphs("INVALID_MODE", 48, 12)
        raise AssertionError("Expected ValueError for INVALID_MODE")
    except ValueError:
        pass


def test_all_patches_have_exact_unified_diff_hunk_counts():
    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    patch_files = sorted((REPO_ROOT / "patches").glob("*.patch"))
    assert len(patch_files) >= 3

    for pf in patch_files:
        lines = pf.read_text(encoding="utf-8").splitlines()
        assert any(l.startswith("diff --git ") for l in lines), f"{pf.name} missing diff --git header"
        i = 0
        hunks = 0
        while i < len(lines):
            m = hunk_re.match(lines[i])
            if not m:
                i += 1
                continue
            hunks += 1
            exp_old = int(m.group(2) or "1")
            exp_new = int(m.group(4) or "1")
            got_old = 0
            got_new = 0
            i += 1
            while i < len(lines) and not lines[i].startswith("diff --git ") and not hunk_re.match(lines[i]):
                line = lines[i]
                if line.startswith("\\ No newline"):
                    i += 1
                    continue
                if line.startswith("-"):
                    got_old += 1
                elif line.startswith("+"):
                    got_new += 1
                else:
                    got_old += 1
                    got_new += 1
                i += 1
            assert (got_old, got_new) == (exp_old, exp_new), (
                f"Corrupt hunk #{hunks} in {pf.name}: expected (-{exp_old}, +{exp_new}), got (-{got_old}, +{got_new})"
            )
        assert hunks >= 1, f"No hunks found in {pf.name}"


if __name__ == "__main__":
    test_graph_budget_strict_cap_invariant()
    test_graph_budget_boundary_transitions()
    test_graph_budget_invalid_inputs()
    test_all_patches_have_exact_unified_diff_hunk_counts()
    print("test_graph_budget_and_patches: ALL PASSED")
