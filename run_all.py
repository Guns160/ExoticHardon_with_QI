#!/usr/bin/env python3
"""Master end-to-end reproducibility runner for PHYS-2026-001.

Executes the full verified computation and test pipeline across Phase 1
(Channels A, B, C + Channel C conditional calibration) and Phase 2
(Experimental Full-Tomography Calibration + Channels D, E, F):
  1. Independent foundation cross-checks (verification/verify_foundations.py)
  2. Channel A symbolic verification & numerical pipeline
  3. Channel B numerical pipeline
  4. Channel C numerical pipeline & conditional statistical calibration
  5. Experimental calibration pipeline (calibration/run_calibration.py)
  6. Channel D symbolic verification & numerical pipeline
  7. Channel E symbolic verification & numerical pipeline
  8. Channel F symbolic verification & numerical pipeline
  9. Shared QI tests and all channel/calibration/verification tests (pytest),
     executed after production stages so isolated `--check` runs validate
     freshly regenerated result JSONs and PNG figures.

Then verifies that all output JSONs, figures, and literature provenance files exist
and parse cleanly, exiting with code 0 on full success.

Use `--check` to run inside an isolated temporary copy of the repository and
compare generated result JSONs against the frozen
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

RESULTS_BY_STEP = {
    "channel_a_run": "channel_a/results_A.json",
    "channel_b_run": "channel_b/results_B.json",
    "channel_c_run": "channel_c/results_C.json",
    "calibrate_c": "verification/calibration_C.json",
    "calibration_run": "calibration/results_cal.json",
    "channel_d_run": "channel_d/results_D.json",
    "channel_e_run": "channel_e/results_E.json",
    "channel_f_run": "channel_f/results_F.json",
}
INPUT_JSONS = [
    "literature/data_A.json",
    "literature/data_B.json",
    "literature/data_C.json",
    "literature/data_cal.json",
    "literature/data_D.json",
    "literature/data_E.json",
    "literature/data_F.json",
]
EXPECTED_JSONS = INPUT_JSONS + list(RESULTS_BY_STEP.values())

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
    "calibration/figures/fig1_chic0_chic2_calibration.png",
    "calibration/figures/fig2_chic1_bose_null_test.png",
    "calibration/figures/fig3_psi3686_lambda_tomography.png",
    "channel_d/figures/fig1_d1_x3872_phase_scan_and_cross_channel.png",
    "channel_d/figures/fig2_d2_1pp_barriers_and_x4685_fisher.png",
    "channel_d/figures/fig3_d3_0pp_x4500_x4700_folding_and_bands.png",
    "channel_d/figures/fig4_d3_mixed_vs_pppp_fisher_comparison.png",
    "channel_e/figures/fig1_belle_besiii_helicity_fits.png",
    "channel_e/figures/fig2_pure_p_simplex_and_hqss_audit.png",
    "channel_e/figures/fig3_qutrit_qi_tomography_and_phase_audit.png",
    "channel_e/figures/fig4_cov_scale_and_pole_degeneracy_audit.png",
    "channel_f/figures/fig1_spin2_qi_polarization.png",
    "channel_f/figures/fig2_2pp_amplitude_space_map.png",
    "channel_f/figures/fig3_fisher_reach_comparison.png",
    "channel_f/figures/fig4_acceptance_and_layers_audit.png",
]


def resolve_python() -> str:
    if DEFAULT_VENV_PY.exists():
        return str(DEFAULT_VENV_PY)
    return sys.executable


def build_steps(py: str, work_root: Path) -> List[Tuple[str, List[str], Path]]:
    return [
        (
            "verify_foundations",
            [py, "-I", str(work_root / "verification" / "verify_foundations.py")],
            work_root,
        ),
        (
            "channel_a_symbolic",
            [py, "-I", str(work_root / "channel_a" / "verify_symbolic_A.py")],
            work_root / "channel_a",
        ),
        (
            "channel_a_run",
            [py, "-I", str(work_root / "channel_a" / "run_channel_a.py")],
            work_root / "channel_a",
        ),
        (
            "channel_b_run",
            [py, "-I", str(work_root / "channel_b" / "run_channel_b.py")],
            work_root / "channel_b",
        ),
        (
            "channel_c_run",
            [py, "-I", str(work_root / "channel_c" / "run_channel_c.py")],
            work_root / "channel_c",
        ),
        (
            "calibrate_c",
            [py, "-I", str(work_root / "verification" / "calibrate_channel_c.py")],
            work_root,
        ),
        (
            "calibration_run",
            [py, "-I", str(work_root / "calibration" / "run_calibration.py")],
            work_root / "calibration",
        ),
        (
            "channel_d_symbolic",
            [py, "-I", str(work_root / "channel_d" / "verify_symbolic_D.py")],
            work_root / "channel_d",
        ),
        (
            "channel_d_run",
            [py, "-I", str(work_root / "channel_d" / "run_channel_d.py")],
            work_root / "channel_d",
        ),
        (
            "channel_e_symbolic",
            [py, "-I", str(work_root / "channel_e" / "verify_symbolic_E.py")],
            work_root / "channel_e",
        ),
        (
            "channel_e_run",
            [py, "-I", str(work_root / "channel_e" / "run_channel_e.py")],
            work_root / "channel_e",
        ),
        (
            "channel_f_symbolic",
            [py, "-I", str(work_root / "channel_f" / "verify_symbolic_F.py")],
            work_root / "channel_f",
        ),
        (
            "channel_f_run",
            [py, "-I", str(work_root / "channel_f" / "run_channel_f.py")],
            work_root / "channel_f",
        ),
        (
            "qi_core_pytest",
            [py, "-I", "-m", "pytest", "-v", "-o", "pythonpath=.", "--rootdir=.",
             "common", "channel_a", "channel_b", "channel_c",
             "calibration", "channel_d", "channel_e", "channel_f", "verification"],
            work_root,
        ),
    ]


def selected_outputs(only):
    steps = set(only) if only else set(RESULTS_BY_STEP)
    results = [v for k, v in RESULTS_BY_STEP.items() if k in steps]
    figures = [f for f in EXPECTED_FIGURES if f.split("/")[0] + "_run" in steps]
    return results, figures


def load_json(path):
    def finite(text):
        x = float(text)
        if not math.isfinite(x):
            raise ValueError(f"Non-finite number {text}")
        return x

    return json.loads(path.read_text(encoding="utf-8"), parse_float=finite, parse_constant=finite)


def verify_artifacts(work_root: Path, only=None) -> List[str]:
    from PIL import Image
    results, figures = selected_outputs(only)
    errors: List[str] = []
    for rel in INPUT_JSONS + results:
        p = work_root / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty JSON: {rel}")
            continue
        try:
            load_json(p)
        except (OSError, ValueError) as exc:
            errors.append(f"Invalid JSON {rel}: {exc}")

    for rel in figures:
        p = work_root / rel
        if not p.exists() or p.stat().st_size < 1024:
            errors.append(f"Missing or tiny figure: {rel}")
            continue
        try:
            with Image.open(p, formats=["PNG"]) as image:
                image.verify()
            with Image.open(p) as image:
                image.load()
                if all(lo == hi for lo, hi in image.convert("RGB").getextrema()):
                    errors.append(f"Blank figure: {rel}")
        except (OSError, ValueError, SyntaxError) as exc:
            errors.append(f"Invalid figure {rel}: {exc}")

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
        if ref is not new:
            diffs.append(f"{path}: bool {ref} != {new}")
        return diffs
    if isinstance(ref, (int, float)) and isinstance(new, (int, float)):
        if isinstance(ref, int) or isinstance(new, int):
            if type(ref) is not type(new) or ref != new:
                diffs.append(f"{path}: {ref} != {new}")
        elif not (math.isfinite(ref) and math.isfinite(new)
                  and math.isclose(ref, new, rel_tol=rtol, abs_tol=atol)):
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
    env.pop("PYTEST_ADDOPTS", None)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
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
        choices=[name for name, _, _ in build_steps(sys.executable, ROOT)],
        help="Optional subset of step names to execute.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run in an isolated temporary copy and diff generated result JSONs against frozen files without modifying the working tree.",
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

    if not all(math.isfinite(tol) and tol >= 0 for tol in (args.rtol, args.atol)):
        parser.error("tolerances must be finite and nonnegative")
    to_check, figures = selected_outputs(args.only)
    py = resolve_python()
    mode_label = "CHECK (isolated temp copy)" if args.check else "IN-PLACE"
    print("=" * 76)
    print(f"PHYS-2026-001 Master Reproducibility Runner [{mode_label}] | Python: {py}")
    print("=" * 76)

    t_total = time.perf_counter()
    if args.check:
        with tempfile.TemporaryDirectory(prefix="phys_2026_001_check_") as tmpdir:
            work_root = Path(tmpdir) / "repo_copy"
            # Do not copy the expected products of selected stages. A successful
            # return without fresh JSONs or plots must not count as reproduction.
            skip = shutil.ignore_patterns(".git", ".venv", "__pycache__", ".pytest_cache",
                                          *(Path(f).name for f in to_check + figures))
            shutil.copytree(
                ROOT,
                work_root,
                ignore=skip,
            )
            rc, results = run_pipeline(work_root, py, args.only)
            if rc != 0:
                return rc
            errors = verify_artifacts(work_root, args.only)
            if errors:
                for err in errors:
                    print(f"  [ERROR] {err}", file=sys.stderr)
                return 1

            print("\nComparing regenerated result JSONs against frozen reference JSONs...")
            any_diff = False
            for rel in to_check:
                try:
                    ref_data = load_json(ROOT / rel)
                    new_data = load_json(work_root / rel)
                except (OSError, ValueError) as exc:
                    print(f"  [ERROR] Cannot compare {rel}: {exc}", file=sys.stderr)
                    return 1
                diffs = compare_json_recursive(ref_data, new_data, path=rel, rtol=args.rtol, atol=args.atol)
                if diffs:
                    any_diff = True
                    print(f"  [DIFF] {rel}: {len(diffs)} differences (showing up to 10):")
                    for d in diffs[:10]:
                        print(f"    - {d}")
                else:
                    print(f"  [OK] {rel}: matches frozen reference within rtol={args.rtol}, atol={args.atol}")
            if any_diff:
                return 1
    else:
        rc, results = run_pipeline(ROOT, py, args.only)
        if rc != 0:
            return rc
        print("\n" + "=" * 76)
        print("Verifying output JSONs and figures...")
        errors = verify_artifacts(ROOT, args.only)
        if errors:
            for err in errors:
                print(f"  [ERROR] {err}", file=sys.stderr)
            return 1

    print(f"  [OK] {len(INPUT_JSONS) + len(to_check)} selected JSON files valid.")
    print(f"  [OK] {len(figures)} selected PNG figures verified and decoded.")

    total_dt = time.perf_counter() - t_total
    print("\nSummary:")
    for name, rc, dt in results:
        print(f"  - {name:20s}: PASS ({dt:6.2f}s)")
    print(f"\nALL SELECTED STEPS PASSED in {total_dt:.2f}s.")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
