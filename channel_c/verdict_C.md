# Channel C Final Verdict & Gap-C Audit Report
**Process:** $e^+e^- \to \gamma^*/\psi(4660)/Y(1^{--}) \to \Lambda_c^+\bar{\Lambda}_c^-$ ($2 \otimes 2$ angle-conditioned mixed state)  
**Overall Verdict:** **`STATUS: BLOCKED_BY_INPUT_GAP`** *(with decisive model-prior exclusions of HQSS hadro-charmonium $H_{C4}$ ($\lvert\kappa_R\rvert\le 0.35$) at $14.1\sigma$, single-resonance tetraquark $H_{C3,\text{1res}}$ at $12.4\sigma$, and the published Chen VMD parameter set $H_{C1a}$ at $11.9\sigma$–$21.1\sigma$)*

---

## 1. Executive Summary of Verified Quantitative Findings

All analytical derivations (`derivation_C.md`) and numerical pipelines (`run_channel_c.py` $\to$ `results_C.json`, `figures/fig1–fig4`) were executed directly against the verified shared library `common/qi_observables.py` and verbatim arXiv TeX datasets in `literature/data_C.json` (BESIII PRL 120 `1710.00150`, BESIII PRL 131 `2307.07316`, BESIII PRX 16 `2508.11400`, and Chen–Yan–Xie CPC 49 `2407.19445` / CPL 41 `2312.16753`).

### 1.1 Exact Analytical & Tomography Theorems Verified to Machine Precision
1. **Closed-form vs. `common/qi_observables.py` (200 random $(\alpha_\psi, \Delta\Phi, \Theta)$ draws):** Max discrepancies are $4.44\times 10^{-16}$ ($\mathcal{N}$), $1.33\times 10^{-15}$ ($m_{12}$), $6.11\times 10^{-16}$ ($M_2$), $5.55\times 10^{-16}$ (purity), and $1.69\times 10^{-8}$ (rank-2 Wootters $\mathcal{C}$, matching the $\sqrt{\epsilon_{\text{mach}}}$ floor).
2. **Theorem C.1 ($\Theta = \pi/2$ Blindness to $\Delta\Phi$):** At $\Theta = \pi/2$, $\rho(\pi/2) = \frac{1+\alpha_\psi}{2}|\Phi^+\rangle\langle\Phi^+| + \frac{1-\alpha_\psi}{2}|\Psi^+\rangle\langle\Psi^+|$ is strictly independent of $\Delta\Phi$ ($|\Delta\rho| \le 1.8\times 10^{-17}$), giving $\mathcal{C}(\pi/2) = |\alpha_\psi|$, $\mathcal{N}(\pi/2) = |\alpha_\psi|/2$, $m_{12}(\pi/2) = 1+\alpha_\psi^2$, and $M_2(\pi/2) = \ln\!\frac{1+\alpha_\psi^2}{1+\alpha_\psi^4}$. Thus accessing $\Delta\Phi$ in QI space strictly requires $\Theta \neq \pi/2$ (specifically $\Theta = \pi/4$ and the Bell window $\Delta\Theta_{\text{Bell}}$).
3. **Theorem C.2 (Exact $\cos\Delta\Phi$-Sign Invariance across ALL $\Theta \in [0, \pi]$):** Because $\rho(\alpha_\psi, \pi-\Delta\Phi, \Theta) = (\sigma_x\otimes\sigma_x)\,\rho(\alpha_\psi, \Delta\Phi, \Theta)^T\,(\sigma_x\otimes\sigma_x)$ (verified to $1.08\times 10^{-16}$), **ALL FIVE QI observables** ($\mathcal{N}, \mathcal{C}, m_{12}, \Delta\Theta_{\text{Bell}}, M_2$) are **100% identically invariant** under $\Delta\Phi \leftrightarrow \pi - \Delta\Phi$ ($\cos\Delta\Phi \leftrightarrow -\cos\Delta\Phi$) at every angle $\Theta$ (verified to $< 2.2\times 10^{-14}$ for $\Delta\Theta_{\text{Bell}}$ and $< 6.7\times 10^{-16}$ for $\mathcal{N}, m_{12}, M_2$). **Consequence:** The unmeasured single-tag $\cos\Delta\Phi$ sign in BESIII `2508.11400` **does NOT block** exact experimental reconstruction of any of the 4 QI observables! It affects only full state tomography ($C_{xz} \to -C_{xz}$) and the tilt sign of the optimal CHSH analyzer plane.
4. **Full-$\Theta$ Averaging Prohibition Verified:** Integrating $\rho(\Theta)$ over $\Theta \in [0,\pi]$ at $\alpha_0 = -0.226$ ($4.5995\text{ GeV}$) gives $\langle P_y \rangle_\Theta = \langle C_{xz}\rangle_\Theta = 0$, complete entanglement death ($\mathcal{C}_{\text{avg}} = \mathcal{N}_{\text{avg}} = 0$ vs. $\mathcal{C}(\pi/2) = 0.226$), and $m_{12,\text{avg}} = 0.546 \ll 1$ (vs. $m_{12}(\pi/2) = 1.051 > 1$).
5. **Mixed-State Magic $M_2$ Normalization Transparency:** All results use the standard non-negative Leone–Oliviero–Hamma mixed-state SRE $M_2(\rho) = -\ln\!\left(\frac{\sum_P |\mathrm{Tr}(\rho P)|^4}{d\,\mathrm{Tr}(\rho^2)}\right) \ge 0$ (`common/qi_observables.py`), which differs from the prompt's typo $d\,\mathrm{Tr}(\rho^2)^2$ by $-S_2(\rho) = +\ln\mathrm{Tr}(\rho^2) \le 0$.

### 1.2 Real BESIII `2508.11400` 4D QI Reconstruction Highlights
Monte Carlo propagation ($10^4$ draws/point) of all 13 BESIII PRX 2026 measurements reveals striking non-monotonic QI dynamics across $[4.60, 4.951]\text{ GeV}$ (`figures/fig2_4d_qi_observables.png`):
- **Phase-driven entanglement at $\psi(4660)$ ($\sqrt{s} = 4.6612\text{ GeV}$):** $\alpha_0 = +0.008 \pm 0.044$ collapses $\mathcal{C}(\pi/2) \approx 0.008$ and shrinks the Bell window $\Delta\Theta_{\text{Bell}}$ from $120^\circ$ ($4.60\text{ GeV}$) down to **$1.3^\circ$**, yet $\sin\Delta\Phi = -0.484 \pm 0.081$ ($8.6\sigma$) sustains **purely phase-driven entanglement** $\mathcal{C}(\pi/4) = 0.066$, $\mathcal{N}(\pi/4) = 0.029$, and peaks Magic at $M_2(\pi/4) = 0.506\text{ nats}$ (`figures/fig3_angular_tomography_and_branches.png`).
- **Steep post-$\psi(4660)$ dispersion ramp ($4.6612 \to 4.6988\text{ GeV}$):**
  $$\frac{\Delta\mathcal{C}(\pi/2)}{\Delta\sqrt{s}} = +7.15 \pm 1.65\text{ GeV}^{-1}, \quad \frac{\Delta\mathcal{N}(\pi/2)}{\Delta\sqrt{s}} = +3.57 \pm 0.83\text{ GeV}^{-1}, \quad \frac{\Delta\mathcal{N}(\pi/4)}{\Delta\sqrt{s}} = +1.51 \pm 0.45\text{ GeV}^{-1}.$$
- **High-energy Bell-nonlocality surge ($4.918\text{--}4.951\text{ GeV}$):** $\mathcal{C}(\pi/2)$ reaches $0.61\text{--}0.75$, $m_{12}(\pi/2) = 1.37\text{--}1.56$ ($B_{\max}^{\text{CHSH}} = 2.34\text{--}2.50 > 2$), and $\Delta\Theta_{\text{Bell}} \approx 104^\circ\text{--}111^\circ$.

### 1.3 Quantitative Hypothesis Comparison ($H_{C1}$–$H_{C4}$) on 42 BESIII Measurements
All models are tested against the exact 42 independent BESIII inputs: 16 Born cross sections $\sigma_{\text{Born}}$ (`2307.07316`) + 13 $\alpha_0$ + 13 $\sin\Delta\Phi_{\text{BESIII}}$ (`2508.11400`), plus the covariance-accounted 2D QI statistic $\chi^2_{\text{QI,cov2D}}$ in $(\mathcal{C}(\pi/4), m_{12}(\pi/4))$ across 13 energies (26 dof, zero double-counting). Note also the exact magneton conversion $\hat{\mu}_{\Lambda_c} = 0.24\,(M_{\Lambda_c}/m_p) = 0.58485$ ($f_2 = -2.07515$) verified to reproduce Chen et al. `2407.19445` verbatim.

| Model | Calibration | $\chi^2_\sigma$ (16) | $\chi^2_\alpha$ (13) | $\chi^2_{\sin\Delta\Phi}$ (13) | $\chi^2_{\text{tot}}/\text{dof}$ | Global $\sigma_{\text{excl}}$ | $\chi^2_{\text{QI,cov2D}}$ (26) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **$H_{C1a}$ Published Chen VMD (`2407.19445`)** | Published | 8.19 | 40.20 | **187.19** | 235.58 / 33 (7.14) | **11.86$\sigma$** | **546.2** (21.1$\sigma$) | **EXCLUDED** |
| **$H_{C1b}$ Refitted VMD** | $(\sigma,\alpha_0)$ only | 7.24 | 26.04 | **212.87** | 246.14 / 33 (7.46) | **12.24$\sigma$** | **534.6** (20.8$\sigma$) | Phase-blind fit fails |
| **$H_{C1b}$ Refitted VMD (4 charmonia)** | Global 42-pt | 18.73 | 31.96 | **9.21** | **59.90 / 33 (1.82)** | 2.99$\sigma$ | **37.7** (1.85$\sigma$) | **Viable (Degenerate)** |
| **$H_{C2}$ $D_s^*\bar{D}_{s1}(2536)$ Mol.+FSI** | Global 42-pt | 14.29 | 42.41 | **7.21** | **63.91 / 30 (2.13)** | 3.61$\sigma$ | **47.9** (2.77$\sigma$) | **Viable (Degenerate)** |
| **$H_{C3,\text{1res}}$ Single Compact Tetraquark** | Global 42-pt | 71.60 | 123.70 | 54.76 | 250.06 / 33 (7.58) | **12.38$\sigma$** | **181.4** (10.4$\sigma$) | **EXCLUDED** |
| **$H_{C3b}$ Compact Tetraquark (free $\kappa_R\in\mathbb{C}$)** | Global 42-pt | 17.23 | 31.24 | **7.39** | **55.86 / 32 (1.75)** | 2.77$\sigma$ | **36.1** (1.70$\sigma$) | **Viable (Degenerate)** |
| **$H_{C4}$ Hadro-charmonium ($\lvert\kappa_R\rvert\le 0.35$)** | Global 42-pt | 17.12 | **154.07** | **130.98** | **302.17 / 33 (9.16)** | **14.11$\sigma$** | **218.4** (11.8$\sigma$) | **EXCLUDED** |

> **Goodness-of-Fit Note (All Three Survivors):** The "Global $\sigma_{\text{excl}}$" column reports the absolute 42-point $\chi^2$ goodness-of-fit tension (not pairwise separation). In particular, $H_{C2}$'s $3.61\sigma$ ($\chi^2/\text{dof}=2.13$) — as well as $H_{C1b}$'s $2.99\sigma$ ($1.82$) and $H_{C3b}$'s $2.77\sigma$ ($1.75$) — are global goodness-of-fit tensions showing that **all three surviving models fit the full 42-point BESIII dataset only modestly/poorly** (driven primarily by the $4.2\sigma$ tension in $\alpha_0$ at the near-threshold point $4.5995\text{ GeV}$), while remaining statistically indistinguishable from one another.

**Key Structural Discovery (Razor-Sharp $^3D_1$ Pauli/Dirac Minimum):**  
Scanning the resonant vertex ratio $\kappa_R \equiv F_2^{\psi(4660)}/F_1^{\psi(4660)}$ across $[-1.5, +1.5]$ (`figures/fig4_gap_c_kappaR_audit.png`) reveals an extraordinarily sharp minimum at
$$\kappa_R^{\text{fit}} = -0.984 \quad (H_{C1b}), \qquad \kappa_R^{\text{fit}} = -0.982 - 0.005i \quad (H_{C3b}),$$
sitting directly on the exact near-threshold **pure $^3D_1$ partial-wave value** $\kappa_R(^3D_1) = -\frac{1+2\sqrt{\tau}}{\tau+2\sqrt{\tau}} = -0.9873$ (at $4.661\text{ GeV}$), while cleanly ruling out pure Dirac $\gamma^\mu$ ($\kappa_R = 0$, hadro-charmonium $H_{C4}$) and pure $^3S_1$ ($\kappa_R = +0.981$) by $\Delta\chi^2 > 240$ ($>14\sigma$)!

---

## 2. Blocked-Channel Gap Audit Report (`《通道受阻审计报告》` — All 4 Mandatory Sections)

### Part 1: Exact Identification & Provenance of Missing Inputs (Gap-C Audit)

We audit both halves of Gap-C explicitly and separate what is **genuinely resolved** from what **genuinely blocks** full discrimination among $H_{C1}$, $H_{C2}$, and $H_{C3}$:

1. **Experimental Single-Tag $\cos\Delta\Phi$ Ambiguity — RESOLVED FOR 4D QI OBSERVABLES, STILL MISSING FOR FULL STATE TOMOGRAPHY:**
   - *Provenance:* Verified verbatim from `arXiv:2508.11400` (`draft.tex`, `literature/data_C.json`): single-tag analysis measures $(\alpha_0, \sin\Delta\Phi)$ across 13 energies but leaves $\mathrm{sgn}(\cos\Delta\Phi) = \pm 1$ (`GENUINELY_UNPUBLISHED_GAP`).
   - *Resolution for QI Observables:* By **Theorem C.2**, $\mathcal{N}, \mathcal{C}, m_{12}, \Delta\Theta_{\text{Bell}}, M_2$ are 100% invariant under $\cos\Delta\Phi \to -\cos\Delta\Phi$. Thus single-tag data **already suffices** for exact experimental 4D QI reconstruction.
   - *Remaining Experimental Deficit (Gap-C2):* (a) Double-tag $C_{xz}(\Theta)$ is absent, leaving $\mathrm{sgn}(\cos\Delta\Phi)$ unmeasured (all globally refitted models predict $\cos\Delta\Phi > +0.7$, whereas published $H_{C1a}$ flips to $\cos\Delta\Phi \approx -1$ above $4.80\text{ GeV}$); (b) BESIII's $20\text{ MeV}$ energy spacing across the $D_s^*\bar{D}_{s1}(2536)$ threshold ($4.6409 \to 4.6612\text{ GeV}$) and the $4.2\sigma$ tension in $\alpha_0$ at $4.5995\text{ GeV}$ ($-0.226 \pm 0.030$ vs. $-0.098$ in smooth VMD) lack the $\le 5\text{ MeV}$ energy resolution needed to distinguish a sharp molecular cusp from smooth charmonium interference.

2. **Theoretical Coupling-Ratio & Phase Deficit (Gap-C1 — PRIMARY BLOCKER):**
   - *Provenance:* No first-principles QCD calculation (lattice QCD, Dyson–Schwinger / Faddeev equations, or controlled EFT) currently predicts the complex electromagnetic/transition Pauli-to-Dirac vertex ratio $\kappa_R = F_2^{\text{res}}/F_1^{\text{res}}$ or the multi-resonance relative interference phases of $\psi(4500), \psi(4660), \psi(4790), \psi(4900)$ for a compact $[cq][\bar{c}\bar{q}]$ tetraquark ($H_{C3}$) vs. conventional excited charmonia ($H_{C1}$) vs. a $D_s^*\bar{D}_{s1}(2536)$ molecule ($H_{C2}$).
   - *Additional Provenance Gap:* Chen et al. `2407.19445` (`literature/data_C.json`) do not publish the full $9 \times 9$ parameter covariance matrix (only 1D marginalized errors), which was reconstructed here via direct refit to BESIII data.

### Part 2: Quantitative Sensitivity & Degeneracy Proof

When all competing hypotheses are calibrated to the **exact same** 42 BESIII measurements with full Gauss–Newton covariance sampling (300 draws per model across $\sqrt{s} \in [4.574, 4.960]\text{ GeV}$):

| QI Observable | $H_{C1b}$ (VMD) vs. $H_{C2}$ (Mol.+FSI) $1\sigma$ Overlap | $H_{C1b}$ (VMD) vs. $H_{C3b}$ (Free Tetraquark) $1\sigma$ Overlap | $H_{C1b}$ vs. $H_{C4}$ (Hadro-charm.) $1\sigma$ Overlap |
| :--- | :---: | :---: | :---: |
| $\mathcal{C}(\Theta = \pi/2)$ | **95.8%** | **100.0%** | 60.8% |
| $\mathcal{C}(\Theta = \pi/4)$ | **95.0%** | **100.0%** | 59.2% |
| $\mathcal{N}(\Theta = \pi/4)$ | **95.0%** | **100.0%** | 59.6% |
| $m_{12}(\Theta = \pi/4)$ | **96.2%** | **100.0%** | 66.9% |
| $\Delta\Theta_{\text{Bell}}$ | **96.2%** | **100.0%** | 94.6% |
| $M_2(\Theta = \pi/4)$ | **95.4%** | **100.0%** | 61.5% |

- **Algebraic Degeneracy Proof ($H_{C1b} \leftrightarrow H_{C3b}$):** Because $\kappa_R$ is not fixed from first principles, floating $\kappa_R \in \mathbb{C}$ in $H_{C3b}$ converges directly to $\kappa_R = -0.982 - 0.005i$, matching $H_{C1b}$'s fitted $\alpha_2/\beta_2 = -0.984$ ($\Delta\chi^2 = 4.05$ for 1 extra parameter, $p \approx 0.044$) with **100.0% $1\sigma$ band overlap** across every QI observable (`figures/fig4_gap_c_kappaR_audit.png`, panel b).
- **Molecular vs. Charmonium Degeneracy ($H_{C1b} \leftrightarrow H_{C2}$):** Replacing the Breit–Wigner $\psi(4660)$ with a coupled-channel $D_s^*\bar{D}_{s1}(2536)$ Flatté cusp plus elastic $\Lambda_c\bar{\Lambda}_c$ FSI phase yields global $\chi^2 = 63.91/30$ ($3.61\sigma$ GoF) vs. $59.90/33$ ($2.99\sigma$ GoF) and $\chi^2_{\text{QI,cov2D}} = 47.9$ vs. $37.7$, with **95.0%–96.2% $1\sigma$ band overlap** across all 6 QI observables. All three surviving models ($H_{C1b}, H_{C2}, H_{C3b}$) exhibit modest-to-poor global goodness-of-fit ($\chi^2/\text{dof} = 1.75\text{--}2.13$) and fail to separate cleanly from one another at the $\ge 3\sigma$ Resolution Criterion once calibrated to the same experimental cross sections and form factors.

### Part 3: Unconditional & Conditional Conclusions Already Established

Despite the `BLOCKED_BY_INPUT_GAP` overall verdict for three-way discrimination among $\{H_{C1}, H_{C2}, H_{C3}\}$, Channel C delivers **four rigorous, unconditional scientific results**:
1. **Decisive Exclusion of HQSS Hadro-Charmonium ($H_{C4}$):** Any $\psi(2S)f_0(980)$ core model satisfying $|\kappa_R| \le 0.35$ is **excluded at $14.1\sigma$** ($\chi^2 = 302.2/33$, $\chi^2_{\text{QI,cov2D}} = 218.4/26$), even when allowed the full 4-pole VMD continuum baseline!
2. **Decisive Exclusion of Single-Resonance + Smooth Continuum ($H_{C3,\text{1res}}$):** A single $Y(4660)$ tetraquark interfering with a monotonic dipole continuum is **excluded at $12.4\sigma$** ($\chi^2 = 250.1/33$).
3. **Proof of Genuine Phase-Sensitive Discriminating Power of $\Theta = \pi/4$ & $\Delta\Theta_{\text{Bell}}$ QI Tomography:** Both the published Chen et al. `2407.19445` benchmark ($H_{C1a}$) and any VMD/molecular fit calibrated solely to $(\sigma_{\text{Born}}, \alpha_0)$ are **excluded at $11.9\sigma\text{--}21.1\sigma$** by the $\Theta = \pi/4$ QI observables and $\sin\Delta\Phi$ (`2508.11400`), proving that angle-conditioned phase-sensitive QI observables add massive constraining power beyond cross-section and polar-angle fits.
4. **Sharp Conditional Discrimination Criterion for Future Theory:** Because the global $\chi^2(\kappa_R)$ wall rises steeply outside $\kappa_R \in [-1.01, -0.96]$ (`figures/fig4_gap_c_kappaR_audit.png`, panel a), **any future first-principles QCD calculation predicting a compact tetraquark Pauli/Dirac ratio outside $[-1.01, -0.96]$ (i.e., deviating by $>3\%$ from pure $^3D_1$ cancellation) will IMMEDIATELY exclude $H_{C3}$ at $>5\sigma$ using existing BESIII `2508.11400` data alone!**

### Part 4: Concrete Actionable Roadmap to Unblock Channel C

To promote Channel C from `BLOCKED_BY_INPUT_GAP` to a decisive `POSITIVE` structural verdict among VMD charmonia ($H_{C1}$), $D_s^*\bar{D}_{s1}$ molecule ($H_{C2}$), and compact tetraquark ($H_{C3}$), **two concrete, quantitative inputs** are required:

1. **First-Principles Theory Input (Unblocks $H_{C3}$ vs. $H_{C1}$):**
   - Lattice QCD (at physical/near-physical $m_\pi$ with $c\bar{c}$ + diquark–antidiquark + $D_s^*\bar{D}_{s1}$ interpolators) or covariant Dyson–Schwinger / quark-diquark Faddeev computation of the resonant transition ratio $\kappa_R = F_2^{\psi(4660)}/F_1^{\psi(4660)}$ to $\pm 0.05$ precision. Specifically: testing whether a compact $1^{--}$ $[cq][\bar{c}\bar{q}]$ state can naturally produce the near-exact $^3D_1$ cancellation $\kappa_R \approx -0.985$ required by BESIII data, or predicts a generic $O(1)$ departure ($\Delta\chi^2 > 100$).
2. **Targeted BESIII / STCF Experimental Inputs (Unblocks $H_{C2}$ vs. $H_{C1}$ & Completes Full State Tomography):**
   - **Fine threshold & cusp energy scan ($\Delta\sqrt{s} \le 5\text{ MeV}$ across $4.575\text{--}4.670\text{ GeV}$):** At least 10 energy points straddling $4.5995\text{ GeV}$ (resolving the current $4.2\sigma$ $\alpha_0$ tension in smooth VMD) and the $D_s^*\bar{D}_{s1}(2536)$ threshold at $4.6473\text{ GeV}$ (measuring $d\mathcal{N}(\pi/4)/d\sqrt{s}$ and $d\mathcal{C}(\pi/2)/d\sqrt{s}$ to $\pm 0.5\text{ GeV}^{-1}$ precision to expose or rule out a non-analytic molecular cusp).
   - **Double-tag $\Lambda_c^+\bar{\Lambda}_c^-$ spin correlation $C_{xz}(\Theta = \pi/4)$ at $4.68\text{ GeV}$ and $4.84\text{--}4.95\text{ GeV}$:** Achievable at the Super Tau-Charm Facility (STCF, $\mathcal{L} \sim 1\text{ ab}^{-1}/\text{yr}$, $>10^6$ $\Lambda_c\bar{\Lambda}_c$ pairs), directly resolving $\mathrm{sgn}(\cos\Delta\Phi)$, pinning down the physical Bell-test analyzer axes, and testing whether $\Delta\Phi(\sqrt{s})$ remains in Quadrant IV ($\cos\Delta\Phi > +0.7$) or winds across $\pm\pi/2$ above $4.85\text{ GeV}$.

---
*Generated from reproducible pipeline `channel_c/run_channel_c.py` (`results_C.json`, `figures/fig1–fig4.png`) verified against `common/qi_observables.py` and `literature/data_C.json`.*
