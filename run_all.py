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
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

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


def build_steps(py: str) -> List[Tuple[str, List[str], Path]]:
    return [
        (
            "qi_core_pytest",
            [py, "-m", "pytest", "-v", str(ROOT / "common" / "test_qi_observables.py")],
            ROOT,
        ),
        (
            "verify_foundations",
            [py, str(ROOT / "verification" / "verify_foundations.py")],
            ROOT,
        ),
        (
            "channel_a_symbolic",
            [py, str(ROOT / "channel_a" / "verify_symbolic_A.py")],
            ROOT / "channel_a",
        ),
        (
            "channel_a_run",
            [py, str(ROOT / "channel_a" / "run_channel_a.py")],
            ROOT / "channel_a",
        ),
        (
            "channel_b_run",
            [py, str(ROOT / "channel_b" / "run_channel_b.py")],
            ROOT / "channel_b",
        ),
        (
            "channel_c_run",
            [py, str(ROOT / "channel_c" / "run_channel_c.py")],
            ROOT / "channel_c",
        ),
    ]


def verify_artifacts() -> List[str]:
    errors: List[str] = []
    for rel in EXPECTED_JSONS:
        p = ROOT / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty JSON: {rel}")
            continue
        try:
            with p.open("r", encoding="utf-8") as f:
                json.load(f)
        except Exception as exc:
            errors.append(f"Invalid JSON {rel}: {exc}")

    for rel in EXPECTED_FIGURES:
        p = ROOT / rel
        if not p.exists() or p.stat().st_size < 1024:
            errors.append(f"Missing or tiny figure: {rel}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full PHYS-2026-001 pipeline.")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional subset of step names to execute.",
    )
    args = parser.parse_args()

    py = resolve_python()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["MPLBACKEND"] = "Agg"

    steps = build_steps(py)
    if args.only:
        allowed = set(args.only)
        steps = [s for s in steps if s[0] in allowed]
        if not steps:
            print(f"ERROR: no matching steps in {args.only}", file=sys.stderr)
            return 2

    print("=" * 76)
    print(f"PHYS-2026-001 Master Reproducibility Runner | Python: {py}")
    print("=" * 76)

    t_total = time.perf_counter()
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
            return proc.returncode

    print("\n" + "=" * 76)
    print("Verifying output JSONs and figures...")
    errors = verify_artifacts()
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
