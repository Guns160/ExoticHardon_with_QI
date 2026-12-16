# PHYS-2026-001 Final Independent Verification & Audit Report

**Auditor:** `verifier` (Independent Physicist & Code Auditor)  
**Date:** 2026-12-09  
**Audit Scripts & Checklist:** [`audit_checklist.md`](audit_checklist.md), [`verify_foundations.py`](verify_foundations.py)  
**Overall Audit Verdict:** **ALL FIVE SWARM COMPONENTS (`qi-core`, `lit-scout`, `chan-a`, `chan-b`, `chan-c`) PASSED FULL INDEPENDENT AUDIT.**

---

## 1. Executive Audit Scorecard

| Component | Owner | Deliverables Audited | Scratch Re-Run / Test Result | Independent Verification Precision | Final Audit Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Shared QI Core** | `qi-core` | [`common/qi_observables.py`](../common/qi_observables.py), [`common/test_qi_observables.py`](../common/test_qi_observables.py), `.venv` | `pytest`: **45 passed, 0 failed** (32.9s) | $\le 10^{-12}$ (all algebraic), $\le 10^{-8}$ (`SU(3)xSU(3)` CGLMP & `CP^2` CHSH) | **PASS** |
| **Literature & Provenance** | `lit-scout` | [`literature/data_A.json`](../literature/data_A.json), [`data_B.json`](../literature/data_B.json), [`data_C.json`](../literature/data_C.json), [`sources_index.md`](../literature/sources_index.md) | 16 assigned + 1 companion arXiv TeX tarballs + INSPIRE DOIs + PDG 2025/2026 | Zero fabricated values; all arithmetic/sum rules & gap flags verified | **PASS** |
| **Channel A ($3 \otimes 2$)** | `chan-a` | [`derivation_A.md`](../channel_a/derivation_A.md), [`verify_symbolic_A.py`](../channel_a/verify_symbolic_A.py), [`triangle_loop_A.py`](../channel_a/triangle_loop_A.py), [`run_channel_a.py`](../channel_a/run_channel_a.py), [`results_A.json`](../channel_a/results_A.json), [`verdict_A.md`](../channel_a/verdict_A.md), 4 figures | Exit code **0** (137.3s); Cutkosky err $\le 1.66\times 10^{-9}$; MC/Fisher agree to $0.04\%$–$1.3\%$ | All exact theorems verified to $\le 1.3\times 10^{-15}$; Verdict: `BLOCKED_BY_INPUT_GAP` | **PASS** |
| **Channel B ($3 \otimes 3$)** | `chan-b` | [`derivation_B.md`](../channel_b/derivation_B.md), [`run_channel_b.py`](../channel_b/run_channel_b.py), [`results_B.json`](../channel_b/results_B.json), [`verdict_B.md`](../channel_b/verdict_B.md), 5 figures | Exit code **0** (re-run verified before & after #24 sync fix) | Closed-form $M_2, I_3^{\rm fixed}$ $\le 2.7\times 10^{-15}$; Dirac–Fierz exact; Verdict: `BLOCKED_BY_INPUT_GAP` | **PASS** |
| **Channel C ($2 \otimes 2$)** | `chan-c` | [`derivation_C.md`](../channel_c/derivation_C.md), [`run_channel_c.py`](../channel_c/run_channel_c.py), [`results_C.json`](../channel_c/results_C.json), [`verdict_C.md`](../channel_c/verdict_C.md), 4 figures | Exit code **0**; bit-for-bit reproducibility | All 6 QI closed forms & Theorems C.1/C.2 $\le 1.9\times 10^{-15}$; $H_{C1a}$ $\chi^2$ exact; Verdict: `BLOCKED_BY_INPUT_GAP` | **PASS** |

---

## 2. Detailed Component-by-Component Audit Record

### 2.1 Shared Quantum Information Core (`qi-core`)
- **Environment & Tests:** `.venv/bin/python` (CPython 3.12.16) cleanly imports `numpy`, `scipy`, `sympy`, `matplotlib`, `mpmath`, `pytest`. Running `pytest -v common/test_qi_observables.py` passed all **45 / 45** unit tests.
- **Independent Cross-Check (`verification/verify_foundations.py`):** Independently coded all QI primitives from scratch and verified exact agreement against `common/qi_observables.py` across random physical states of dimensions `(2, 2)`, `(3, 2)`, and `(3, 3)`:
  - `validate_rho`, `partial_transpose` (`sys=0` vs `sys=1`), `negativity`, `reduced_density_matrix`, `von_neumann_entropy` (natural log confirmed: $\ln 2$ and $\ln 3$), `purity`, `concurrence_2x2`, `horodecki_m12`.
  - `cglmp_bell_operator` matches independent Collins et al. (PRL 88, 040404, 2002) construction element-by-element ($\le 10^{-13}$); `cglmp_I3` reproduces $I_3(|\Phi_3^+\rangle) = 4(3+2\sqrt{3})/9 = 2.87293335$, Acín optimal $1+\sqrt{11/3} = 2.91485422$, AND runs continuous spectral Riemannian `SU(3) x SU(3)` ascent + BFGS polish (verified to strictly beat Schmidt permutations at $f_L=0 \to 2.2962$, $f_L=0.85 \to 2.2915$, $f_L=1 \to 1.4738$).
  - `chsh_subspace_3x2` evaluates all 3 coordinate helicity pairs AND global $\mathbb{CP}^2 = SU(3)/U(2)$ optimization with verified isometry $V^\dagger V = I_2$ and exact trace renormalization.
  - `weyl_heisenberg_group` verified unitary and Hilbert–Schmidt orthogonal ($\mathrm{Tr}(P^\dagger Q) = d\delta_{PQ}$) for $d=2, 3$; `stabilizer_renyi_entropy_M2` uses the mathematically sound non-negative Leone–Oliviero–Hamma mixed-state denominator $d\,\mathrm{Tr}(\rho^2) = \sum_P |\mathrm{Tr}(\rho P)|^2$ (catching and documenting the prompt's $d\,\mathrm{Tr}(\rho^2)^2$ typo which shifts mixed-state $M_2$ by $-S_2(\rho) = +\ln\mathrm{Tr}(\rho^2) \le 0$ and gives $-\ln d < 0$ on $I_d/d$). Verified $M_2 \ge 0$, $M_2(I_d/d)=0$, $M_2(\text{stabilizer})=0$, tensor additivity, and qutrit Fourier Clifford invariance.

### 2.2 Literature & Data Provenance (`lit-scout`)
- **Coverage:** All 16 assigned papers (`2012.10380`, `2210.10346`, `2101.10614`, `2402.14467`, `2504.07693`, `1904.09891`; `1602.01523`, `1211.5668`, `0812.1199`, `hep-ph/0607206`, `2103.09680`, `2412.13455`; `2508.11400`, `2307.07316`, `1710.00150`, `2407.19445`) plus companion paper `2312.16753` extracted verbatim from arXiv LaTeX e-print tarballs, journal citations & DOIs cross-checked via INSPIRE-HEP, and PDG 2025/2026 constants verified from official PDG data files/API.
- **Internal Consistency & Critical Errata Verified:**
  - `2508.11400`: all 13 energy points verified ($\sin\Delta\Phi < 0$ everywhere); prose $\alpha_0$ sign typo documented vs standard tabulated $\alpha_0 = (1-\kappa R^2)/(1+\kappa R^2)$; opposite $\Delta\Phi$ sign vs `2407.19445` flagged.
  - `2307.07316`: all 16 energy points verified; tabulated $\alpha_{\Lambda_c}$ matches $(1-\kappa R^2)/(1+\kappa R^2)$ within rounding ($\max|\Delta\alpha| = 0.0049$).
  - `2407.19445` / `2312.16753`: nuclear-magneton conversion $\hat{\mu}_{\Lambda_c} = 0.24(M_{\Lambda_c}/m_p) = 0.58485 \implies f_2 = -2.07515$ (and $f_1 = 0.79800$) verified to reproduce every published benchmark verbatim.
  - `data_A.json` and `data_B.json` thresholds, CCL mixing matrix norms, and `2101.10614` EPJC citation consistency verified.
  - All three gaps (`Gap-A`, `Gap-B`, `Gap-C`) honestly classified `GENUINELY_UNPUBLISHED_GAP`, and `2407.19445` covariance matrix marked `UNAVAILABLE_IN_RETRIEVED_SOURCE`.

### 2.3 Channel A (`chan-a`: $P_{cs}(4338)^0 / P_{cs}(4459)^0 \to J/\psi\,\Lambda$, $3\otimes 2$)
- **Independent Mathematical Verification:**
  - Exact Jacob–Wick parity phase $\eta_P = P_X P_V P_B (-1)^{J-s_V-s_B} = -1$ ($1/2^-$) and $+1$ ($3/2^-$) verified via SymPy Clebsch–Gordan decomposition (catching and documenting the absence of any extra leading minus sign).
  - Exact unpolarized $1/2^-$ negativity $\mathcal{N}(x) = (\sqrt{4x-3x^2}-x)/2$, maximum $1/3$ at $x=1/3$ ($\mathcal{N}'(1/3)=0$), pure $D$-wave $\mathcal{N}(2/3) = 1/\sqrt{3}-1/3 \approx 0.244017$.
  - Exact 23 even-rank angular moments (19 non-zero, 4 spin-$1/2$ null tests): independently confirmed that the joint $T_N$-odd triple product $\langle P_{21c} n_y\rangle = \langle P_{21s} n_x\rangle = -\frac{\sqrt{2}}{15}\alpha_\Lambda\sqrt{x(1-x)}\sin\Delta\Phi$ survives even at $\vec{P}=0$, while single-$J/\psi$ $\langle P_{21s}\rangle, \langle P_{21c}\rangle$ require $P_T\neq 0$, and $\cos\Delta\Phi$ requires $|\vec{P}|\neq 0$.
  - Exact $\mathcal{W}_3\otimes\mathcal{P}_2$ Magic $M_2(x,0) = -\ln(\frac{21}{4}x^4 - 9x^3 + 6x^2 - 2x + \frac{3}{4})$ (verified to $1.22\times 10^{-15}$) and strict $\Delta\Phi$-invariance of $M_2$ for ALL $\vec{P}$ (verified to $\le 1.33\times 10^{-15}$ across $P_T, P_L$)!
  - Exact $B_{\max}^{\rm sub}(1/3, P)$ values ($2.0000$ at $P=0$, $2.4000$ at $P=0.5$, $2\sqrt{2}$ Tsirelson at $|\vec{P}|=1$) and unpolarized $3/2^-$ PPT separability theorem ($\mathcal{N}=0$ for pure ${}^4S_{3/2}$ and `2504.07693` $P_{cs}(4459)$) independently confirmed.
- **Reproducibility & Modeling Audit:** Fresh scratch execution of `verify_symbolic_A.py` and `run_channel_a.py` exited with code 0; Passarino–Veltman relativistic triangle loop (`triangle_loop_A.py`) matches exact 2-body Cutkosky rules to $1.04\text{--}1.66\times 10^{-9}$; ghost-free covariant cutoff scan $\Lambda = m_E + \Lambda_0$ ($\Lambda_0 \in [0.18, 1.50]\text{ GeV}$, monopole & dipole) calibrated to LHCb widths; controlled polarization scan ($P=0, P_T=0.5, P_L=0.5, |\vec{P}|\in[0,1]$) completed; 4D Fisher $N_{\rm eff}^{3\sigma}$ validated by unbinned 4-body Monte Carlo ($0.04\%$–$1.3\%$); all 4 figures generated and verified; all `results_A.json` numbers match `verdict_A.md` verbatim.
- **Anti-Hallucination & Verdict Audit:** `STATUS: BLOCKED_BY_INPUT_GAP` strictly obeys the Resolution Criterion (including all 4 mandatory sections of 《通道 A 受阻审计报告》 and the mixed-state $M_2$ transparency note), cleanly separating the blocked experimental layer (Gap-A1) and $P_{cs}(4338)$ cutoff/$H_{A2}\text{--}H_{A3}$ degeneracy (Gap-A2) from the genuinely separable $P_{cs}(4459)/P_{cs}(4472)$ two-pole dispersion, $\theta_X$-alignment, and OBE phase channels ($N_{\rm eff}^{3\sigma} = 54\text{--}891$).

### 2.4 Channel B (`chan-b`: $f_0(1710)\to\omega\omega$ & $f_0(2100)\to\phi\phi$, $3\otimes 3$)
- **Hard Kinematic Prohibition:** Programmatically enforced guardrail blocks on-shell $f_0(1710)\to\phi\phi$ ($2m_\phi = 2038.92 > 1733\text{ MeV}$); primary benchmarks are $f_0(1710)\to\omega\omega$ and $f_0(2100)\to\phi\phi$, plus BW/smeared upper-tail $\omega\phi, K^*\bar{K}^*$ and lever-arm $f_0(2100)\to\omega\omega$.
- **Independent Mathematical Verification:**
  - Exact reciprocal duality ($|H_{00}/H_{++}| = 2m_1 m_2 / (M_X^2-m_1^2-m_2^2)$ vs inverse) and exact phase-blindness / 1D collapse of LU invariants ($S, \mathcal{N}, \mathcal{C}_3, I_3^{\max}$) verified symbolically.
  - Exact cubic mirror degeneracy $\mathcal{N}(f_G)-\mathcal{N}(f_{\rm mol}) = \frac{2}{9}\epsilon^3 - \frac{1}{3}\epsilon^4 + \mathcal{O}(\epsilon^5)$ verified symbolically.
  - Exact closed-form fixed-basis CGLMP $I_3^{\rm fixed}(f_L, \delta) = 2(1-f_L) + 4\sqrt{\frac{2}{3}f_L(1-f_L)}\cos\delta$ verified to $2.66\times 10^{-15}$; exact closed-form two-qutrit Weyl–Heisenberg Magic $M_2(f_L, \delta) = -\ln[\frac{1}{2}(7f_L^4-4f_L^3-6f_L^2+4f_L+1) + 2\sqrt{2}f_L^{3/2}(1-f_L)^{5/2}\cos(3\delta)]$ verified to $9.44\times 10^{-16}$ (confirming $M_2(1/3,\pi)=\ln(81/49)$ and genuine $\cos 3\delta$ non-Clifford sensitivity!).
  - Exact 3D $V\to PP / 3\pi$ angular PDF normalization ($=1$) and method-of-moments identities ($\langle P_2\rangle, \langle\cos 2\chi\rangle, W_{\cos\chi}, W_{\rm quad}$) verified symbolically.
  - Exact $4\times 4$ Dirac–Fierz projection for compact tetraquark $H_{B4}$ independently verified ($J_0: c_V = -1/4, c_T = +1/8$; $J_1: c_V = +1/2, c_T = 0$).
- **Issues Caught & Resolved During Audit:** Audit round 1 (#24) caught two minor text/JSON sync discrepancies (`run_channel_b.py` hardcoded stale prose in `results_B.json["verdict_summary"]`, and `verdict_B.md` Table 2.2/2.3 `I3_max` rounding `Δ=0.0001` vs computed `gap=0.0021`). `chan-b` fixed both cleanly (#28) by dynamically formatting `verdict_summary` from computed `overlap_audit`/`fisher_neff` and syncing `verdict_B.md`, verified via clean exit-0 re-run.
- **Anti-Hallucination & Verdict Audit:** All 5 figures generated and verified; all inputs match `literature/data_B.json`; mixed-state $M_2$ transparency note included; strict `BLOCKED_BY_INPUT_GAP` with all 4 mandatory Gap Audit sections, distinguishing the clean binary $H_{B1}$ vs $H_{B2}$ separation ($f_0(1710)\to\omega\omega$: $N_{\rm eff}^{3\sigma} = 20$ pure / $53$ at $p_{\rm sig}=0.7$ in $f_L$ vs $2.4\times 10^8$ in mirror-degenerate $\mathcal{N}$) from the Gap-B1 experimental and Gap-B2 $H_{B3}/H_{B4}$ matching blockers.

### 2.5 Channel C (`chan-c`: $e^+e^- \to \psi(4660)/Y(1^{--}) \to \Lambda_c^+\bar{\Lambda}_c^-$, $2\otimes 2$)
- **Hard Prohibitions:** Strictly enforces angle-conditioned tomography ($\Theta = \pi/2, \pi/4$, full $\Theta \in [0,\pi]$ profile & $\Delta\Theta_{\rm Bell}$ — quantitatively proving full-$\Theta$ averaging causes complete entanglement death across $\alpha_\psi \in [-1/3, 0]$); strictly forbids isolated $Y(4630)$ (all models include continuum EM background + multi-resonance/FSI interference).
- **Independent Mathematical Verification:**
  - All 6 closed-form QI expressions ($\mathcal{C}, \mathcal{N}, m_{12}, M_2$, Bell window $\Delta\Theta_{\rm Bell}$ for $\alpha_\psi > 0$) and anti-unitary branch symmetry Theorem C.2 ($\rho(\alpha_\psi, \pi-\Delta\Phi, \Theta) = (\sigma_x\otimes\sigma_x)\rho(\alpha_\psi, \Delta\Phi, \Theta)^T(\sigma_x\otimes\sigma_x)$) independently verified across 100 random states to **$\le 1.89\times 10^{-15}$**!
  - Confirmed Theorem C.1 ($\Theta=\pi/2$ complete $\Delta\Phi$-blindness) and Theorem C.2 (exact invariance of ALL 5 QI observables $\mathcal{N}, \mathcal{C}, m_{12}, \Delta\Theta_{\rm Bell}, M_2$ under $\cos\Delta\Phi \leftrightarrow -\cos\Delta\Phi$ at ALL $\Theta \in [0,\pi]$), proving BESIII `2508.11400`'s single-tag $\cos\Delta\Phi$ gap does NOT obstruct exact 4D QI reconstruction.
  - Independently reproduced Chen et al. `2407.19445` ($H_{C1a}$) against verbatim `literature/data_C.json` (with $\hat{\mu}_{\Lambda_c} = 0.58485$ and BESIII $\Delta\Phi$ sign convention): $\chi^2_\sigma = 8.19$ (16), $\chi^2_\alpha = 40.20$ (13), $\chi^2_{\sin\Delta\Phi} = 187.19$ (13), total $= 235.58$ — **identical to every decimal place** with `results_C.json` and `verdict_C.md`!
- **Reproducibility & Verdict Audit:** Fresh scratch execution of `run_channel_c.py` exited with code 0 with bit-for-bit reproducibility of all 10 model fits, 10k-draw BESIII MC propagation, 300-draw covariance overlap bands, `results_C.json`, and 4 figures; mixed-state $M_2$ transparency note included; strict `BLOCKED_BY_INPUT_GAP` with all 4 mandatory sections of 《通道受阻审计报告》 (alongside rigorous unconditional exclusions of HQSS hadro-charmonium $H_{C4}$ at $14.1\sigma$, single-resonance tetraquark $H_{C3,\text{1res}}$ at $12.4\sigma$, and published VMD $H_{C1a}$ at $11.9\sigma$–$21.1\sigma$, plus the razor-sharp $^3D_1$ $\kappa_R \approx -0.984$ discovery).

---

## 3. Cross-Channel Synthesis Sign-Off

All mathematical derivations, independent symbolic/numerical cross-checks, code reproducibility runs, literature provenances, uncertainty scans, anti-hallucination guardrails, and Gap Audit Reports across Channels A, B, and C are **100% verified and ready for coordinator synthesis into the final PHYS-2026-001 deliverable.**

---

## 4. Independent Read-Only Audits (`claude-opus-5-5-high`) & Final Closure

Following synthesis of `report/01_analytical_derivations.md`, `report/02_verdict_and_gap_audit.md`, and `run_all.py`, two independent read-only audit passes were conducted on **`claude-opus-5-5-high`**:

1. **Pre-Release Read-Only Final Audit (`final-reviewer`, board `#33` → `#40`):**
   - Independently verified all Channel A/B/C analytical theorems, closed forms, literature provenance, and frozen `results_{A,B,C}.json` via pure in-memory SymPy/NumPy checks.
   - Identified 8 text/sync defects (`B1`–`B8`: Channel A $\mathcal{N}''(1/3)=-2$ and $M_2'(1/3)=6/13$, Channel B intermediate Taylor coefficients, stale `results_A`/`results_B` table entries after `run_all.py`, kinematic rounding, and unescaped `|` inside Markdown table math) plus 7 minor clarifications (`m1`–`m7`).
   - All 8 blocking defects and 7 minor notes were fixed across `channel_{a,b,c}/` and `report/` (`#35`–`#38`) with frozen JSON numeric fields preserved, and re-audited to **`FINAL READ-ONLY AUDIT: APPROVED`** (`#40`).
2. **Post-Push Full-Run Read-Only Audit (`opus-reviewer`, board `#43`):**
   - Independently streamed arXiv `2508.11400` `Table II` in memory to confirm verbatim agreement with `literature/data_C.json`, reproduced all Channel C $\chi^2/\sigma$ values, and confirmed `README.md` consistency and clean git history (`ba6047b`).
   - Identified 1 external-clone portability blocker (`B1`: hardcoded `ROOT` in `channel_c/run_channel_c.py`) plus minor/info improvements (`m1`: hardcoded path & silent skip in `verification/verify_foundations.py`; `m2`: `derivation_A.md` L141 OBE($-^4D$) $\mathcal{N}=0.051$ note; `m3`: confirmed `#40` L79 note was a false positive; `m4`: converting `file:///home/antigravity/...` links to GitHub-relative paths; `m5`: syncing `final_audit_report.md` and `audit_checklist.md`; `i1`–`i4`: `--check` isolated verification mode in `run_all.py`, pinned versions in `requirements.txt`, prior-conditioned exclusion wording, and collider self-analyzing Bell-test caveat).
   - All `B1`, `m1`–`m5`, and `i1`–`i4` items were resolved and verified via isolated external-copy testing.

