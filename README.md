# PHYS-2026-001: Final-State Quantum Information Observables as Structural Discriminants for Exotic Hadrons across Three Benchmark Decay Channels

Complete analytical derivations, verbatim literature extraction, reproducible numerical scans, figures, and independent verification audits for **PHYS-2026-001**.

> **Scope Note on Collider Bell/CGLMP Observables:** All CHSH ($B_{\max}^{\text{sub}} > 2$), Horodecki ($m_{12} > 1$, $\Delta\Theta_{\text{Bell}}$), and CGLMP ($I_3 > 2$) violations reported in this repository certify spin-density-matrix Bell-operator violations reconstructed from self-analyzing decay angular distributions as continuous structural discriminants; they are **not** loophole-free Bell tests of local realism.

## Three-Channel Verdict Summary

| Channel | Process & Hilbert Space | Formal Status | Key Established Separations / Model-Prior Exclusions | Primary Blocking Gap |
| :--- | :--- | :--- | :--- | :--- |
| **Channel A** | $P_{cs}(4338)^0 / P_{cs}(4459)^0 \to J/\psi\,\Lambda$ ($3\otimes 2$) | `STATUS: BLOCKED_BY_INPUT_GAP` | Exact $\mathcal{N}(x)$ & $M_2$ $\Delta\Phi$-invariance theorems; 23-moment 4-body tomography ($\sin\Delta\Phi$ survives at $\vec{P}=0$); two-pole $H_{A4}$ dispersion ($\lvert d\mathcal{N}/d\sqrt{s}\rvert_{\max}=103.95\text{ GeV}^{-1}$ LHCb / $12.38\text{ GeV}^{-1}$ OBE); OBE $P_{cs}(4472)$ phase separation ($N_{\text{eff}}^{3\sigma}=628$ at $P_T=0.5$, $891$ at $P=0$) | Gap-A1 (no published LHCb helicity ratio $x$ or polarization $\vec{P}$); Gap-A2 ($P_{cs}(4338)$ loop cutoff overlap for $\Lambda_0 \ge 0.50\text{ GeV}$ & $H_{A2}/H_{A3}$ $S$-wave degeneracy) |
| **Channel B** | $f_0(1710)\to\omega\omega$ ($\omega\phi/K^*\bar{K}^*$ tail) & $f_0(2100)\to\phi\phi$ ($3\otimes 3$) | `STATUS: BLOCKED_BY_INPUT_GAP` | Exact 1D collapse & phase-blindness of $(\mathcal{N}, S, \mathcal{C}_3, I_3^{\max})$; exact closed-form $M_2(f_L,\delta)$ with $\cos(3\delta)$ phase sensitivity; cubic near-threshold mirror degeneracy; binary $H_{B1}$ (glueball) vs $H_{B2}$ (Geng–Oset molecule) cleanly separated ($N_{\text{eff}}^{3\sigma}=20$–$53$ at $f_0(1710)\to\omega\omega$, $317$–$799$ at $f_0(2100)\to\phi\phi$) | Gap-B1 (no published BESIII $(f_L, \cos\delta)$ data); Gap-B2 (NR ${}^3P_0$ / tetraquark relativistic matching uncertainty causes $H_{B3}, H_{B4}$ to overlap both $H_{B1}$ and $H_{B2}$) |
| **Channel C** | $e^+e^- \to \psi(4660)/Y(1^{--}) \to \Lambda_c^+\bar{\Lambda}_c^-$ ($2\otimes 2$) | `STATUS: BLOCKED_BY_INPUT_GAP` | Exact Theorems C.1 & C.2 ($\cos\Delta\Phi$-sign invariance across all $\Theta\in[0,\pi]$ for all 5 QI observables); direct BESIII `2508.11400` + `2307.07316` 42-point exclusions under stated priors/parameterizations: published Chen VMD $H_{C1a}$ ($11.9\sigma$–$21.1\sigma$), single-resonance tetraquark $H_{C3,\text{1res}}$ ($12.4\sigma$), and HQSS hadro-charmonium $H_{C4}$ ($\lvert\kappa_R\rvert\le 0.35$, $14.1\sigma$) | Theory Gap-C (no first-principles QCD constraint on $\kappa_R=F_2/F_1$ & multi-state phases, yielding 95%–100% $1\sigma$ QI overlap among globally refitted $H_{C1b}, H_{C2}, H_{C3b}$); Secondary Exp Gap-C (no double-tag $C_{xz}$ & coarse $4.647\text{ GeV}$ threshold grid) |

## Repository Structure

- **[`report/01_analytical_derivations.md`](report/01_analytical_derivations.md)** — Unified analytical derivations, exact theorems, non-redundancy proofs, and angular tomography maps across all three channels.
- **[`report/02_verdict_and_gap_audit.md`](report/02_verdict_and_gap_audit.md)** — Master Verdict & Gap Audit Matrix, verbatim scan/exclusion/$N_{\text{eff}}$ tables, full 4-part Gap Audit Reports (`通道受阻审计报告`), and the Joint Selection-Rule × QI Screening Matrix.
- **[`common/`](common/)** — Shared quantum information observables library (`qi_observables.py`) and 45 unit tests (`test_qi_observables.py`).
- **[`literature/`](literature/)** — Verbatim extracted data from all 16 cited arXiv LaTeX sources (+ companion `2312.16753` and PDG 2025/2026) with provenance audit (`data_A.json`, `data_B.json`, `data_C.json`, `sources_index.md`).
- **[`channel_a/`](channel_a/)**, **[`channel_b/`](channel_b/)**, **[`channel_c/`](channel_c/)** — Per-channel derivations, reproducible Python scripts, frozen result JSONs, verdicts, and 13 publication figures (`figures/*.png`).
- **[`verification/`](verification/)** — Independent symbolic/numerical cross-check suite (`verify_foundations.py`), audit checklist, and final audit report (`final_audit_report.md`).
- **[`run_all.py`](run_all.py)** — End-to-end master reproducibility runner (supports `--check` isolated verification mode).

## Quick Start (Reproducibility)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Verify reproducibility in an isolated temp copy without modifying tracked files:
python run_all.py --check

# Or run in-place to regenerate all JSON outputs and figures:
python run_all.py
```

`run_all.py` executes all 6 verification and computation stages (`qi_core_pytest`, `verify_foundations`, `channel_a_symbolic`, `channel_a_run`, `channel_b_run`, `channel_c_run`) and validates all generated JSON outputs and PNG figures.
