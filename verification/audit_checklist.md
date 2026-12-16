# PHYS-2026-001 Independent Verification & Audit Checklist

**Auditor:** `verifier`  
**Scope:** Full mathematical, physical, numerical, reproducibility, provenance, and anti-hallucination audit of `qi-core`, `lit-scout`, `chan-a`, `chan-b`, and `chan-c`.

---

## 1. Shared QI Foundations (`qi-core`: `common/qi_observables.py` & `common/test_qi_observables.py`)

### 1.1 Code & Test Execution
- [x] `.venv` Python environment imports `numpy`, `scipy`, `sympy`, `matplotlib`, `mpmath`, `pytest` cleanly.
- [x] `pytest common/test_qi_observables.py` passes with 0 failures and 0 warnings of numerical instability.
- [x] Independent cross-check script `verification/verify_foundations.py` agrees with every function in `common/qi_observables.py` to $< 10^{-10}$ (or specified optimizer tolerance for numerical `SU(3)` / `SU(2)` optimizations).

### 1.2 Mathematical & Physical Verification Criteria
- [x] **`validate_rho(rho)`**: enforces Hermiticity ($\|\rho - \rho^\dagger\| < \epsilon$), unit trace ($|\mathrm{Tr}(\rho) - 1| < \epsilon$), and positive semidefiniteness ($\lambda_{\min}(\rho) \ge -\epsilon$).
- [x] **`partial_transpose(rho, dims, sys)`**: verified for non-square dimensions `(3, 2)` as well as `(3, 3)` and `(2, 2)`; $\mathcal{N}(\rho)$ invariant under `sys=0` vs `sys=1`.
- [x] **`negativity(rho, dims)`**: $\mathcal{N}(\rho) = (\|\rho^{T_A}\|_1 - 1)/2 = \sum_{\lambda_i < 0} |\lambda_i|$. Exact match on:
  - Bell states ($2\otimes 2$): $\mathcal{N} = 1/2$.
  - Werner states $\rho_W(p) = p|\Psi^-\rangle\langle\Psi^-| + \frac{1-p}{4}I_4$: $\mathcal{N} = \max(0, (3p-1)/4)$.
  - Maximally entangled $3\otimes 3$: $\mathcal{N} = 1$.
  - Channel A unpolarized $1/2^-$ state: $\mathcal{N}(x) = (\sqrt{4x - 3x^2} - x)/2$.
  - Channel B pure $0^{++}\to VV$ state: $\mathcal{N}(f_L) = \frac{1-f_L}{2} + \sqrt{2 f_L (1-f_L)}$.
- [x] **`concurrence_2x2(rho)`**: Wootters formula with $\tilde{\rho} = (\sigma_y\otimes\sigma_y)\rho^*(\sigma_y\otimes\sigma_y)$; verified against Bell-diagonal states, Werner states ($\mathcal{C} = \max(0, (3p-1)/2)$), and Channel C $\rho(\Theta)$.
- [x] **`reduced_density_matrix` & `von_neumann_entropy`**: uses **natural logarithm** $\ln$ (NOT $\log_2$!), handles zero eigenvalues cleanly ($0\ln 0 = 0$); gives $\ln 2 \approx 0.693147$ for maximally entangled $2\otimes 2$ / Channel B glueball high-mass limit, and $\ln 3 \approx 1.098612$ for maximally entangled $3\otimes 3$.
- [x] **`purity(rho)`**: $\mathrm{Tr}(\rho^2) \in [1/d, 1]$.
- [x] **`horodecki_m12(rho)`**: $C_{ij} = \mathrm{Tr}[\rho(\sigma_i\otimes\sigma_j)]$, $m_{12} = \mu_1 + \mu_2$ (top two eigenvalues of $C^T C$); Bell threshold $m_{12} > 1$, CHSH $B_{\max} = 2\sqrt{m_{12}}$.
- [x] **`chsh_subspace_3x2(rho)`**: checks BOTH physical helicity-pair projections ($V$ onto $\{+1,0\}$, $\{0,-1\}$, $\{+1,-1\}$) AND full numerical optimization over 2D isometries $V:\mathbb{C}^2\to\mathbb{C}^3$ ($V^\dagger V = I_2$) with proper trace renormalization $\rho_V = (V^\dagger\otimes I_2)\rho(V\otimes I_2)/\mathrm{Tr}[(V^\dagger\otimes I_2)\rho(V\otimes I_2)]$.
- [x] **`cglmp_I3(rho)`**:
  - Exact Collins et al. (PRL 88, 040404, 2002) Bell operator $\mathcal{B}_{\text{CGLMP}}$; classical bound $I_3 \le 2$.
  - Maximally entangled $3\otimes 3$ state $|\Phi_3\rangle = \frac{1}{\sqrt{3}}\sum_{k=0}^2 |kk\rangle$ gives $I_3 = \frac{4(2\sqrt{3}+3)}{9} \approx 2.87293335$.
  - Acín et al. (PRA 65, 052325, 2002) optimal pure state $\gamma = (\sqrt{11}-\sqrt{3})/2 \approx 0.792287$ gives $I_3^{\max} = 1 + \sqrt{11/3} \approx 2.91485422$.
  - Both fixed-basis $I_3$ AND local-unitary optimized $I_3^{\max}$ implemented; for Schmidt-diagonal states, permutation of Schmidt coefficients into the middle slot $|11\rangle$ vs edge slots $|00\rangle,|22\rangle$ is properly maximized!
- [x] **`stabilizer_renyi_entropy_M2(rho, dims)`**:
  - Weyl-Heisenberg group $\mathcal{G} = \mathcal{G}_{d_A} \otimes \mathcal{G}_{d_B}$ satisfies exact Hilbert-Schmidt orthogonality $\mathrm{Tr}(P^\dagger Q) = d\,\delta_{PQ}$ and Parseval identity $\sum_{P\in\mathcal{G}} |\mathrm{Tr}(\rho P)|^2 = d\,\mathrm{Tr}(\rho^2)$.
  - Mixed-state normalization uses **$d\,\mathrm{Tr}(\rho^2)$** (Leone-Oliviero-Hamma PRL 128, 050402, 2022), NOT $d\,\mathrm{Tr}(\rho^2)^2$:
    $$M_2(\rho) = -\ln\!\left(\frac{\sum_{P\in\mathcal{G}} |\mathrm{Tr}(\rho P)|^4}{d\,\mathrm{Tr}(\rho^2)}\right) \ge 0.$$
  - Verified: $M_2 = 0$ for all pure stabilizer states (qubits and qutrits), $M_2 = 0$ for maximally mixed state $I/d$, $M_2 = 0$ for uniform mixtures of orthogonal stabilizer states, $M_2 \ge 0$ for all random mixed states, and invariant under local Clifford unitaries.

---

## 2. Literature & Provenance Audit (`lit-scout`: `literature/`)

- [x] All 16 specified references accounted for in `sources_index.md` and `data_A.json`, `data_B.json`, `data_C.json`.
- [x] Every numerical value (mass, width, branching fraction, cross section, $\alpha_\psi$, $|G_E/G_M|$, $\Delta\Phi$, $P_y$, couplings, mixing angles) carries explicit paper ID, source URL, and table/equation reference.
- [x] Zero fabricated data, zero silent memory estimates; inaccessible sources marked `UNAVAILABLE_IN_RETRIEVED_SOURCE` and genuinely unpublished quantities marked `GENUINELY_UNPUBLISHED_GAP`.
- [x] Explicit verification of the three structural data gaps:
  - **Gap-A**: LHCb `2012.10380` and `2210.10346` do NOT publish measured complex $H_{0,+1/2}/H_{+1,+1/2}$ or weak-production polarization $\vec{P}$; theoretical loop papers (`2101.10614`, `2402.14467`, `2504.07693`) publish spin-summed widths, not complex helicity ratios.
  - **Gap-B**: BESIII `1602.01523` and `1211.5668` do NOT publish $f_L$ or $\delta$ for $f_0(1710)\to\omega\omega/\omega\phi$ or $f_0(2100)\to\phi\phi$.
  - **Gap-C**: Exact audit of BESIII `2508.11400`, `2307.07316`, `1710.00150`, and `2407.19445`, specifically confirming which observables ($\alpha_\psi, |G_E/G_M|, \Delta\Phi, \sin\Delta\Phi, P_y, C_{xz}$) are measured across all energy points and whether $\mathrm{sgn}(\cos\Delta\Phi)$ is resolved.

---

## 3. Channel A Audit (`chan-a`: `channel_a/`)

### 3.1 Analytical & Mathematical Criteria
- [x] Exact Jacob-Wick parity phase $\eta_P = P_X P_V P_B (-1)^{J - s_V - s_B}$ verified against Clebsch-Gordan $L,S$ expansion:
  - $J^P = 1/2^-$: $\eta_P = (-1)(-1)(+1)(-1)^{-1} = -1$ ($H_{-\lambda_V,-\lambda_B} = -H_{\lambda_V,\lambda_B}$).
  - $J^P = 3/2^-$: $\eta_P = (-1)(-1)(+1)(-1)^{0} = +1$ ($H_{-\lambda_V,-\lambda_B} = +H_{\lambda_V,\lambda_B}$).
- [x] Exact normalized $6\times 6$ density matrix $\rho_{AB}(x, \Delta\Phi, \vec{P})$ for $1/2^-$ and full spin-$3/2$ multipole matrix for $3/2^-$.
- [x] Unpolarized $1/2^-$ negativity $\mathcal{N}(x) = (\sqrt{4x-3x^2}-x)/2$ verified, with global maximum $\mathcal{N}_{\max}=1/3$ at pure $S$-wave $x=1/3$, pure $D$-wave $\mathcal{N}(2/3) = 1/\sqrt{3}-1/3 \approx 0.244017$, and $\mathcal{N}(0)=\mathcal{N}(1)=0$.
- [x] Tomographic map: explicit demonstration of $J/\psi\to\ell^+\ell^-$ blind spot to odd-rank $T^1_M$, exact rank check of the 23 even-rank angular moments vs the 5 parameters $(x, \Delta\Phi, P_x, P_y, P_z)$ of $1/2^-$, closed-form extraction mapping, proof that single-$J/\psi$ $\sin\Delta\Phi$ requires $P_T \neq 0$ while the joint 4-body $T_N$-odd moment survives at $\vec{P}=0$ (verified #13), and PDG $\alpha_\Lambda$ matching `data_A.json`.
- [x] All 4 QI dimensions computed and analytically proved non-redundant: (I) $\mathcal{N}$, (II) $B_{\max}^{\text{sub}}$, (III) transverse-polarization phase cross-correlation moment & Magic $M_2$, (IV) global purity $\mathrm{Tr}(\rho^2)$ & across-peak slope $d\mathcal{N}/d\sqrt{s}$.

### 3.2 Physical Modeling & Anti-Hallucination Criteria
- [x] Competing models $H_{A1}$ (triangle hadron loop with **both** dispersive/real and absorptive/imaginary parts generating $\Delta\Phi \neq 0$, scanning $\Lambda \in [0.8, 1.5]$ GeV and monopole vs dipole form factors), $H_{A2}$ (compact pentaquark CMI $9j$ recoupling from `1904.09891` + relativistic $S/D$-wave uncertainty), $H_{A3}$ (hadro-charmonium $x=1/3, \Delta\Phi=0$ + recoil band), and $H_{A4}$ (coupled-channel / two-pole $1/2^-, 3/2^-$ overlap dispersion) are ALL calibrated to the SAME LHCb $P_{cs}(4338)$ and $P_{cs}(4459)$ mass/width constraints from `literature/data_A.json`.
- [x] Controlled initial polarization scan covers $P=0$, $P_T = 0.5$, and full $|\vec{P}| \in [0, 1]$; NO single-point center-value-only comparisons.
- [x] Script `run_channel_a.py` executes cleanly from scratch and reproduces `results_A.json` and `figures/`.
- [x] Verdict (`POSITIVE` / `NEGATIVE` / `BLOCKED_BY_INPUT_GAP`) strictly follows the Resolution Criterion based on actual error-band overlap and Gap-A status; if `BLOCKED_BY_INPUT_GAP`, includes all 4 mandatory sections of 《通道受阻审计报告》; if theoretical separation holds, includes rigorous $N_{\text{eff}}$ ($3\sigma$) estimate and clear separation of theoretical vs experimental layers.

---

## 4. Channel B Audit (`chan-b`: `channel_b/`)

### 4.1 Hard Prohibitions & Analytical Criteria
- [x] **HARD PROHIBITION**: ZERO on-shell $f_0(1710) \to \phi\phi$ calculations ($2m_\phi \approx 2039\text{ MeV} > M_{f_0(1710)} \approx 1733\text{ MeV}$). Primary on-shell benchmarks are $f_0(1710)\to\omega\omega$ and $f_0(2100)\to\phi\phi$, plus upper-tail / finite-width $\omega\phi$ and $K^*\bar{K}^*$ for cross-flavor scaling $\Delta\mathcal{N}_f$.
- [x] Exact covariant-to-helicity map verified for equal and unequal masses ($m_1, m_2$):
  - Glueball $G V_{\mu\nu}V^{\mu\nu}$: $|H_{00}/H_{++}| = \frac{2m_1 m_2}{M_X^2 - m_1^2 - m_2^2} \to \frac{2m_V^2}{M_X^2 - 2m_V^2}$ ($S \to \ln 2$ as $M_X \gg 2m_V$).
  - Vector molecule $V_\mu V^\mu$: $|H_{00}/H_{++}| = \frac{M_X^2 - m_1^2 - m_2^2}{2m_1 m_2} \to \frac{M_X^2 - 2m_V^2}{2m_V^2}$ ($S \to 0$ as $M_X \gg 2m_V$).
- [x] **Explicit Redundancy & Phase-Blindness Proof**: rigorously proves $S(\rho_V)$, $\mathcal{N}(\rho)$, and $I_3^{\max}(\rho)$ are strictly 1D functions of $f_L$ completely blind to $\delta$, and NEVER treats them as independent discriminating dimensions!
- [x] All 4 orthogonal dimensions implemented: (I) $\mathcal{N}/S(f_L)$, (II) CGLMP $I_3$ (fixed-basis $I_3(f_L,\delta)$ and optimal $I_3^{\max}(f_L)$), (III) fixed physical decay-plane azimuthal interference witness ($\langle\cos\chi\rangle, \langle\sin\chi\rangle$) & fixed-basis Weyl-Heisenberg Magic $M_2(f_L,\delta)$ (verifying $\delta$-dependence!), (IV) cross-flavor $\Delta\mathcal{N}_f$ + purity $\mathrm{Tr}(\rho^2)$ under non-resonant / $f_2$ background mixing.
- [x] Explicit angular tomography map for $V\to PP$ and $\omega \to 3\pi$ (Dalitz-plane normal), noting $T^1_M$ blind spot and parity closure.

### 4.2 Physical Modeling & Anti-Hallucination Criteria
- [x] Competing models $H_{B1}$ (pure glueball + higher-dim uncertainty), $H_{B2}$ (Geng-Oset `0812.1199` hidden-gauge molecule $q_{\max} \in [0.85, 1.05]$ GeV with BOTH contact limit and $t$-channel vector exchange loop), $H_{B3}$ (glueball-$q\bar{q}$ mixing `hep-ph/0607206` & `2103.09680` + ${}^3P_0$ $\beta_{\text{HO}} \in [0.35, 0.45]$ GeV + relativistic $g_D/g_S$ matching uncertainty), and $H_{B4}$ (compact tetraquark $\theta_{\text{diq}}$ scan + relativistic matching uncertainty) are ALL calibrated to the SAME BESIII/PDG constraints from `literature/data_B.json`.
- [x] Full parameter/matching uncertainty bands reported (no center-value-only separation claims!).
- [x] Script `run_channel_b.py` executes cleanly from scratch and reproduces `results_B.json` and `figures/`.
- [x] Verdict strictly follows the Resolution Criterion and Gap-B honesty mandate (including all 4 sections of 《通道受阻审计报告》 if `BLOCKED_BY_INPUT_GAP`, plus $N_{\text{eff}}$ estimate for BESIII $10^{10}\ J/\psi$).

---

## 5. Channel C Audit (`chan-c`: `channel_c/`)

### 5.1 Hard Prohibitions & Analytical Criteria
- [x] **HARD PROHIBITION 1**: NO full-$\Theta$ averaging! Analysis explicitly conditioned on scattering angle $\Theta$ (primary $\Theta = \pi/2$ and $\Theta = \pi/4$, plus full $\Theta\in[0,\pi]$ profile and Bell window $\Delta\Theta_{\text{Bell}}$).
- [x] **HARD PROHIBITION 2**: NO isolated $Y(4630)$ resonance! Models include continuum EM background + resonance interference in complex $G_E(s), G_M(s)$.
- [x] Exact $4\times 4$ density matrix $\rho(\sqrt{s}, \Theta)$ from single-photon $M_J = \pm 1$ alignment verified:
  - $P_y(\Theta) = \frac{\sqrt{1-\alpha_\psi^2}\sin\Delta\Phi\,\sin\Theta\cos\Theta}{1+\alpha_\psi\cos^2\Theta}$.
  - $C_{ij}(\Theta)$ signs & frame conventions rigorously matched to Perotti/Fäldt-Kupsc & BESIII `2508.11400`.
  - Exact $\Theta = \pi/2$ closed forms (completely $\Delta\Phi$-independent): $\mathcal{C}(\pi/2) = |\alpha_\psi|$, $\mathcal{N}(\pi/2) = |\alpha_\psi|/2$, $m_{12}(\pi/2) = 1 + \alpha_\psi^2$, $M_2(\pi/2) = -\ln\frac{1+\alpha_\psi^4}{1+\alpha_\psi^2}$.
  - **Exact $\mathrm{sgn}(\cos\Delta\Phi)$ Branch Theorem**: proves that $\rho(\Theta; \alpha_\psi, \pi-\Delta\Phi) = (\sigma_z\otimes\sigma_z)\rho(\Theta; \alpha_\psi, \Delta\Phi)^*(\sigma_z\otimes\sigma_z)$, implying $\mathcal{N}, \mathcal{C}, m_{12}, \Delta\Theta_{\text{Bell}}, M_2$ are **100% invariant** under $\Delta\Phi \leftrightarrow \pi - \Delta\Phi$ at ALL angles $\Theta$ (while $C_{xz} \propto \cos\Delta\Phi$ flips sign and selects the physical continuous branch of $G_E(s)/G_M(s)$ across $\sqrt{s}$!).

### 5.2 Experimental Confrontation & Anti-Hallucination Criteria
- [x] Direct propagation of REAL BESIII data from `literature/data_C.json` (`1710.00150`, `2307.07316`, `2508.11400` across $4.60$–$4.951$ GeV) into all 4 QI dimensions with proper MC/Jacobian error propagation.
- [x] All 4 competing models ($H_{C1}$ VMD Chen et al. `2407.19445`; $H_{C2}$ heavy molecule / $\Lambda_c\bar{\Lambda}_c$ FSI; $H_{C3}$ compact tetraquark with physically plausible $\kappa_R = F_2/F_1$ scan AND unconstrained-$\kappa_R$ Gap-C degeneracy check; $H_{C4}$ hadro-charmonium) are calibrated/fitted to the SAME BESIII cross-section $\sigma(\sqrt{s})$ and $|G_E/G_M|$ constraints.
- [x] Quantitative $\chi^2/\text{dof}$ and CL exclusion tests performed in the 4D QI observable space.
- [x] Script `run_channel_c.py` executes cleanly from scratch and reproduces `results_C.json` and `figures/`.
- [x] Verdict strictly follows the Resolution Criterion and Gap-C honesty mandate (including all 4 sections of 《通道受阻审计报告》 if `BLOCKED_BY_INPUT_GAP`).

---

## 6. Cross-Channel Synthesis Audit
- [x] Every experimental number used in `channel_a/`, `channel_b/`, `channel_c/` matches `literature/data_*.json` with zero silent edits or substitutions.
- [x] All figures exist, are non-empty, and match the quantitative numbers in `results_*.json` and `verdict_*.md`.
- [x] Final audit report written to `verification/final_audit_report.md` only after ALL components pass every checklist item above.
