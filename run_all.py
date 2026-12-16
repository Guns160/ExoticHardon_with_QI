#!/usr/bin/env python3
"""Master end-to-end reproducibility runner for PHYS-2026-001.

Executes the full verified computation and test pipeline:
  1. Unit tests for the shared QI library (pytest common/test_qi_observables.py)
  2. Independent foundation cross-checks (verification/verify_foundations.py)
  3. Channel A symbolic verification (channel_a/verify_symbolic_A.py)
  4. Channel A full numerical pipeline (channel_a/run_channel_a.py)
  5. Channel B full numerical pipeline (channel_b/run_channel_b.py)
  6. Channel C full numerical pipeline (channel_c/run_channel_c.py)

Then verifies that all output JSONs, figures, and literature provenance files exist
and parse cleanly, exiting with code 0 on full success.

Use `--check` to run inside an isolated temporary copy of the repository and
compare generated `results_{A,B,C}.json` numeric values against the committed
reference JSONs without modifying the working tree.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, List, Tuple

ROOT = Path(__file__).resolve().parent
DEFAULT_VENV_PY = ROOT / ".venv" / "bin" / "python"

EXPECTED_JSONS = [
    "literature/data_A.json",
    "literature/data_B.json",
    "literature/data_C.json",
    "channel_a/results_A.json",
    "channel_b/results_B.json",
    "channel_c/results_C.json",
]

RESULT_JSONS = [
    "channel_a/results_A.json",
    "channel_b/results_B.json",
    "channel_c/results_C.json",
]

EXPECTED_FIGURES = [
    "channel_a/figures/fig1_4d_qi_landscape_pcs4338.png",
    "channel_a/figures/fig2_pcs4459_twopole_dispersion.png",
    "channel_a/figures/fig3_triangle_loop_cusp_and_cutoffs.png",
    "channel_a/figures/fig4_fisher_Neff_LHCb.png",
    "channel_b/figures/fig1_qi_landscape_redundancy.png",
    "channel_b/figures/fig2_model_bands_f01710_ww.png",
    "channel_b/figures/fig3_model_bands_f02100_phiphi.png",
    "channel_b/figures/fig4_cross_flavor_and_purity.png",
    "channel_b/figures/fig5_fisher_neff_besiii.png",
    "channel_c/figures/fig1_besiii_formfactors_models.png",
    "channel_c/figures/fig2_4d_qi_observables.png",
    "channel_c/figures/fig3_angular_tomography_and_branches.png",
    "channel_c/figures/fig4_gap_c_kappaR_audit.png",
]


def resolve_python() -> str:
    if DEFAULT_VENV_PY.exists():
        return str(DEFAULT_VENV_PY)
    return sys.executable


def build_steps(py: str, work_root: Path) -> List[Tuple[str, List[str], Path]]:
    return [
        (
            "qi_core_pytest",
            [py, "-m", "pytest", "-v", str(work_root / "common" / "test_qi_observables.py")],
            work_root,
        ),
        (
            "verify_foundations",
            [py, str(work_root / "verification" / "verify_foundations.py")],
            work_root,
        ),
        (
            "channel_a_symbolic",
            [py, str(work_root / "channel_a" / "verify_symbolic_A.py")],
            work_root / "channel_a",
        ),
        (
            "channel_a_run",
            [py, str(work_root / "channel_a" / "run_channel_a.py")],
            work_root / "channel_a",
        ),
        (
            "channel_b_run",
            [py, str(work_root / "channel_b" / "run_channel_b.py")],
            work_root / "channel_b",
        ),
        (
            "channel_c_run",
            [py, str(work_root / "channel_c" / "run_channel_c.py")],
            work_root / "channel_c",
        ),
    ]


def verify_artifacts(work_root: Path) -> List[str]:
    errors: List[str] = []
    for rel in EXPECTED_JSONS:
        p = work_root / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty JSON: {rel}")
            continue
        try:
            with p.open("r", encoding="utf-8") as f:
                json.load(f)
        except Exception as exc:
            errors.append(f"Invalid JSON {rel}: {exc}")

    for rel in EXPECTED_FIGURES:
        p = work_root / rel
        if not p.exists() or p.stat().st_size < 1024:
            errors.append(f"Missing or tiny figure: {rel}")

    return errors


def compare_json_recursive(
    ref: Any,
    new: Any,
    path: str = "",
    rtol: float = 1e-4,
    atol: float = 1e-6,
    diffs: List[str] | None = None,
) -> List[str]:
    if diffs is None:
        diffs = []
    if type(ref) is bool or type(new) is bool:
        if ref != new:
            diffs.append(f"{path}: bool {ref} != {new}")
        return diffs
    if isinstance(ref, (int, float)) and isinstance(new, (int, float)):
        if math.isnan(ref) and math.isnan(new):
            return diffs
        if not math.isclose(float(ref), float(new), rel_tol=rtol, abs_tol=atol):
            diffs.append(f"{path}: {ref} != {new}")
        return diffs
    if isinstance(ref, dict) and isinstance(new, dict):
        if set(ref.keys()) != set(new.keys()):
            missing = sorted(set(ref.keys()) - set(new.keys()))
            extra = sorted(set(new.keys()) - set(ref.keys()))
            diffs.append(f"{path}: key mismatch missing={missing} extra={extra}")
            return diffs
        for k in ref:
            compare_json_recursive(ref[k], new[k], f"{path}.{k}", rtol, atol, diffs)
        return diffs
    if isinstance(ref, list) and isinstance(new, list):
        if len(ref) != len(new):
            diffs.append(f"{path}: len {len(ref)} != {len(new)}")
            return diffs
        for idx, (a, b) in enumerate(zip(ref, new)):
            compare_json_recursive(a, b, f"{path}[{idx}]", rtol, atol, diffs)
        return diffs
    if ref != new:
        diffs.append(f"{path}: {ref!r} != {new!r}")
    return diffs


def run_pipeline(work_root: Path, py: str, only: List[str] | None) -> Tuple[int, List[Tuple[str, int, float]]]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_root) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["MPLBACKEND"] = "Agg"

    steps = build_steps(py, work_root)
    if only:
        allowed = set(only)
        steps = [s for s in steps if s[0] in allowed]
        if not steps:
            print(f"ERROR: no matching steps in {only}", file=sys.stderr)
            return 2, []

    results: List[Tuple[str, int, float]] = []
    for name, cmd, cwd in steps:
        print(f"\n>>> [{name}] Running: {' '.join(cmd)}")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(cwd), env=env)
        dt = time.perf_counter() - t0
        results.append((name, proc.returncode, dt))
        status = "PASS" if proc.returncode == 0 else f"FAIL (rc={proc.returncode})"
        print(f"<<< [{name}] {status} in {dt:.2f}s")
        if proc.returncode != 0:
            print(f"\nABORTING: step '{name}' failed with exit code {proc.returncode}.", file=sys.stderr)
            return proc.returncode, results

    return 0, results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full PHYS-2026-001 pipeline.")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional subset of step names to execute.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run in an isolated temporary copy and diff generated results_*.json against committed files without modifying the working tree.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-4,
        help="Relative tolerance for numeric JSON diff in --check mode (default: 1e-4).",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-6,
        help="Absolute tolerance for numeric JSON diff in --check mode (default: 1e-6).",
    )
    args = parser.parse_args()

    py = resolve_python()
    mode_label = "CHECK (isolated temp copy)" if args.check else "IN-PLACE"
    print("=" * 76)
    print(f"PHYS-2026-001 Master Reproducibility Runner [{mode_label}] | Python: {py}")
    print("=" * 76)

    t_total = time.perf_counter()
    if args.check:
        with tempfile.TemporaryDirectory(prefix="phys_2026_001_check_") as tmpdir:
            work_root = Path(tmpdir) / "repo_copy"
            shutil.copytree(
                ROOT,
                work_root,
                ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", ".pytest_cache"),
            )
            rc, results = run_pipeline(work_root, py, args.only)
            if rc != 0:
                return rc
            errors = verify_artifacts(work_root)
            if errors:
                for err in errors:
                    print(f"  [ERROR] {err}", file=sys.stderr)
                return 1

            print("\nComparing regenerated results_*.json against committed reference JSONs...")
            step_names = {r[0] for r in results}
            to_check = []
            if "channel_a_run" in step_names:
                to_check.append("channel_a/results_A.json")
            if "channel_b_run" in step_names:
                to_check.append("channel_b/results_B.json")
            if "channel_c_run" in step_names:
                to_check.append("channel_c/results_C.json")

            any_diff = False
            for rel in to_check:
                ref_data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
                new_data = json.loads((work_root / rel).read_text(encoding="utf-8"))
                diffs = compare_json_recursive(ref_data, new_data, path=rel, rtol=args.rtol, atol=args.atol)
                if diffs:
                    any_diff = True
                    print(f"  [DIFF] {rel}: {len(diffs)} differences (showing up to 10):")
                    for d in diffs[:10]:
                        print(f"    - {d}")
                else:
                    print(f"  [OK] {rel}: matches committed reference within rtol={args.rtol}, atol={args.atol}")
            if any_diff:
                return 1
    else:
        rc, results = run_pipeline(ROOT, py, args.only)
        if rc != 0:
            return rc
        print("\n" + "=" * 76)
        print("Verifying output JSONs and figures...")
        errors = verify_artifacts(ROOT)
        if errors:
            for err in errors:
                print(f"  [ERROR] {err}", file=sys.stderr)
            return 1

    print(f"  [OK] All {len(EXPECTED_JSONS)} JSON files valid.")
    print(f"  [OK] All {len(EXPECTED_FIGURES)} PNG figures present and non-empty.")

    total_dt = time.perf_counter() - t_total
    print("\nSummary:")
    for name, rc, dt in results:
        print(f"  - {name:20s}: PASS ({dt:6.2f}s)")
    print(f"\nALL STEPS PASSED AND VERIFIED in {total_dt:.2f}s.")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
