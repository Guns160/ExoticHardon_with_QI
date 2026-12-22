# Channel A Final Verdict & Gap-A Audit Report: $P_{cs}(4338)^0 / P_{cs}(4459)^0 \to J/\psi\,\Lambda$ ($3 \otimes 2$ Mixed State)

**CHANNEL STATUS**: `STATUS: BLOCKED_BY_INPUT_GAP`  
**DATA PROVENANCE**: [`run_channel_a.py`](run_channel_a.py) uses [`literature/data_A.json`](../literature/data_A.json), explicit model assumptions, analytic formulas and [`common/qi_observables.py`](../common/qi_observables.py) to produce [`results_A.json`](results_A.json). The scalar $\operatorname{Im}C_0$ Cutkosky checks at one charged-channel benchmark have relative errors below $1.7\times10^{-9}$; they do not validate the full spin amplitudes. The Monte Carlo is a single-point study of moment estimators (Part 3).

---

## Executive Summary

**Experimental test: blocked.** The two discovery analyses (`2210.10346`, `2012.10380`) do not supply the fitted complex helicity ratio, production polarization and joint moments needed here. Fixing the lowest partial wave is a model restriction, not a measurement of $x$. The spin of the $4459$ structure remains unresolved in these inputs.

**What the angular analyzers can distinguish:**

- For an isolated $1/2^-$ state with $0<x<1$, the joint moments determine $\sin\Delta\Phi$ even at $P=0$. The cosine requires polarization; its inversion weight is $P_x^2+P_y^2+2P_z^2$. At $x=0,1$ the relative phase is undefined. A generic $6\times6$ state cannot be reconstructed from these moments.
- For the **unpolarized pure-$S$ two-peak model**, both spins and every incoherent mixture give the same 23 normalized moments. The changing negativity and purity are hidden model quantities, not spin measurements. Keeping the production angle allows a separate test of alignment, described in Part 2.
- At $4338$, $H_{A2}$ and $H_{A3}$ share a leading $S$ wave. The sampled $H_{A1}$ helicity range overlaps their assumed recoil envelopes, though the soft-dipole benchmarks lie outside. Near $x=1/3$, $\mathcal N'(1/3)=0$ but $M_2'(1/3)=6/13$ at $P=0$.
- At $4472$, transforming the OBE residue (`2504.07693`, Table III) and its sign-flipped $D$-wave variant predicts $\langle P_{21c}n_y\rangle=\mp0.0134$ even at $P=0$, and $\langle P_{21s}\rangle=\pm0.0269$ at $P_x=0.5$. These are benchmark contrasts against near-real amplitudes, not experimental reach estimates.

---

## 《通道 A 受阻审计报告》 (4-Part Channel A Blocked-by-Input-Gap Audit Report)

### Part 1: Exact Inventory of Missing Inputs & Literature Provenance (Gap-A)

| Gap ID | Category | Missing Quantity | Exact Provenance in `literature/data_A.json` | Impact on Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Gap-A1a** | Experimental | Measured $J/\psi\,\Lambda$ helicity ratio $x$ / $D$-wave fraction $a_{{}^4D}/a_{{}^2S}$ for $P_{cs}(4338)^0$ | `2210.10346` (`body.tex`, `appendix.tex` Table S1): Nominal fit fixes ONLY $L=0, S=1/2$ (forcing $x=1/3$); $L=2, S=3/2$ varied only internally for systematics and not reported there (`NOT_IN_CITED_ANALYSES`). | Blocks direct experimental test of $H_{A1}$ (soft cutoff) vs $H_{A2}/H_{A3}$. |
| **Gap-A1b** | Experimental | Measured 4-body angular moments, $\rho_{AB}$, $J^P$, and $1/2^-$ vs $3/2^-$ resolution for $P_{cs}(4459)^0$ | `2012.10380` (`main.tex`): Default fit treats $\Lambda$ as stable ($\Lambda\to p\pi^-$ angles used only as systematic check), fixes lowest $L$, $J^P$ undetermined ($\sim47$ from sample size times fit fraction, not $N_{\rm eff}$; `NOT_IN_CITED_ANALYSES`). | Blocks conditional alignment and phase tests. Mass binning alone cannot remove the pure-$S$ analyzer blind spot. |
| **Gap-A1c** | Experimental | Weak-production parent polarization $\vec{P} = (P_x, P_y, P_z)$ of $P_{cs}$ in $B^- \to P_{cs}\bar{p}$ and $\Xi_b^- \to P_{cs} K^-$ | Neither `2210.10346` nor `2012.10380` publishes $\vec{P}$. | Unknown $\lvert\vec{P}\rvert$ shifts $\mathcal{N}, B_{\max}^{\text{sub}}, M_2, \mathrm{Tr}\rho^2$ (can be jointly constrained in the single-state model of `derivation_A.md` §4.3). |
| **Gap-A2a** | Theoretical | First-principles hadronic form-factor cutoff $\Lambda_0$ & $D/D^*$ coupling ratios for $H_{A1}$ | `2101.10614` and `2402.14467` publish only spin-averaged widths / production BRs; `2402.14467` uses $\Lambda_0 \in [0.18, 0.26]\text{ GeV}$ while `2504.07693` uses $\Lambda_0 = 0.60\text{--}0.70\text{ GeV}$. | Causes $H_{A1}$ at $P_{cs}(4338)$ to sweep from $x = 0.617$ ($\Lambda_0=0.18$) down to $x = 0.320$ ($\Lambda_0=1.50$), overlapping $H_{A2}/H_{A3}$. |
| **Gap-A2b** | Theoretical | First-principles relativistic $D$-wave / OGE tensor mixing for compact pentaquark $H_{A2}$ vs hadro-charmonium $H_{A3}$ | `1904.09891` computes nonrelativistic $S$-wave CMI color-spin overlaps only; it does not supply a covariant quark-level $F_2/F_1$ prediction. | Leaves $H_{A2}$ and $H_{A3}$ structurally indistinguishable in $1/2^- \to J/\psi\,\Lambda$ spin observables alone. |

---

### Part 2: Model benchmarks and overlap of sampled ranges

#### 2.1 Controlled polarization scan (`results_A.json`)

Here $P_T=0.5$ means $P_x=0.5$ with $P_y=P_z=0$; $P_L=0.5$ means $P_z=0.5$ alone. The columns are related model diagnostics, not independent measurements. $B_{\max}^{\rm sub}$ is conditional on a populated qutrit projection. The polarized optimizations are numerical lower bounds. For $P=0$ and $x<1$ the value is 2, including the separable $x=0$ endpoint. At $x=1$ the state is a product and $B=2|\vec P|$. There is no universal violation for nonzero polarization (see [`derivation_A.md`](derivation_A.md) §3).

| Hypothesis Benchmark ($J^P = 1/2^-$) | $(x,\ \Delta\Phi)$ | Pol. | Dim I: $\mathcal{N}$ | Dim II: $B_{\max}^{\text{sub}}$ ($B_{\text{pair}}$) | Dim IIIa: $\langle P_{21s}\rangle$ / $\langle P_{21c} n_y\rangle$ | Dim IIIb: $M_2$ | Dim IV: $\mathrm{Tr}\rho^2$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **$H_{A3}$ Hadro-charmonium** (pure $S$) | $(0.3333,\ 0.00^\circ)$ | $P=0$ | $0.3333$ | $2.0000$ ($2.0000$) | $0.0000$ / $0.0000$ | $0.7309$ | $0.5000$ |
| | | $P_T=0.5$ | $0.3611$ | $2.4000$ ($2.2361$) | $0.0000$ / $0.0000$ | $0.7958$ | $0.6250$ |
| | | $P_L=0.5$ | $0.3611$ | $2.4000$ ($2.4000$) | $0.0000$ / $0.0000$ | $0.8013$ | $0.6250$ |
| **$H_{A2}$ Compact CMI** (minimal Dirac) | $(0.3512,\ 0.00^\circ)$ | $P=0$ | $0.3330$ | $2.0000$ ($2.0000$) | $0.0000$ / $0.0000$ | $0.7389$ | $0.5000$ |
| | | $P_T=0.5$ | $0.3599$ | $2.3927$ ($2.2361$) | $0.0000$ / $0.0000$ | $0.8062$ | $0.6250$ |
| | | $P_L=0.5$ | $0.3628$ | $2.4173$ ($2.4173$) | $0.0000$ / $0.0000$ | $0.8090$ | $0.6250$ |
| **$H_{A1}$ $P_{cs}(4338)$ Soft Dipole** ($\Lambda_0=0.22$) | $(0.5394,\ +3.52^\circ)$ | $P=0$ | $0.2970$ | $2.0000$ ($2.0000$) | $0.0000$ / $-0.00216$ | $0.8010$ | $0.5000$ |
| | | $P_T=0.5$ | $0.3213$ | $2.3911$ ($2.2361$) | $+0.00433$ / $-0.00216$ | $0.9159$ | $0.6250$ |
| | | $P_L=0.5$ | $0.3477$ | $2.4101$ ($2.3899$) | $0.0000$ / $-0.00216$ | $0.8727$ | $0.6250$ |
| **$H_{A1}$ $P_{cs}(4338)$ Hard Dipole** ($\Lambda_0=0.70$) | $(0.3421,\ +0.44^\circ)$ | $P=0$ | $0.3333$ | $2.0000$ ($2.0000$) | $0.0000$ / $-0.00025$ | $0.7349$ | $0.5000$ |
| | | $P_T=0.5$ | $0.3606$ | $2.3955$ ($2.2361$) | $+0.00051$ / $-0.00025$ | $0.8009$ | $0.6250$ |
| | | $P_L=0.5$ | $0.3620$ | $2.4090$ ($2.4090$) | $0.0000$ / $-0.00025$ | $0.8051$ | $0.6250$ |
| **$H_{A1}$ $P_{cs}(4472)$ OBE** (`2504.07693`, $+{}^4D$) | $(0.2281,\ +153.0^\circ)$ | $P=0$ | $0.3208$ | $2.0000$ ($2.0000$) | $0.0000$ / $-0.01343$ | $0.6668$ | $0.5000$ |
| | | $P_T=0.5$ | $0.3581$ | $2.4468$ ($2.2361$) | $+0.02694$ / $-0.01343$ | $0.7329$ | $0.6250$ |
| | | $P_L=0.5$ | $0.3373$ | $2.3606$ ($2.3200$) | $0.0000$ / $-0.01343$ | $0.7340$ | $0.6250$ |
| **$H_{A1}$ $P_{cs}(4472)$ OBE** (`2504.07693`, $-{}^4D$) | $(0.9465,\ -122.2^\circ)$ | $P=0$ | $0.0508$ | $2.0000$ ($2.0000$) | $0.0000$ / $+0.01343$ | $0.2056$ | $0.5000$ |
| | | $P_T=0.5$ | $0.0686$ | $2.3867$ ($2.2361$) | $-0.02694$ / $+0.01343$ | $0.3686$ | $0.6250$ |
| | | $P_L=0.5$ | $0.0923$ | $2.3404$ ($2.0000$) | $0.0000$ / $+0.01343$ | $0.3659$ | $0.6250$ |
| **Pure $D$-wave Reference** (${}^4D_{1/2}$) | $(0.6667,\ 180.0^\circ)$ | $P=0$ | $0.2440$ | $2.0000$ ($2.0000$) | $0.0000$ / $0.0000$ | $0.7903$ | $0.5000$ |
| | | $P_T=0.5$ | $0.2704$ | $2.3895$ ($2.2361$) | $0.0000$ / $0.0000$ | $0.9377$ | $0.6250$ |
| | | $P_L=0.5$ | $0.3063$ | $2.3760$ ($2.1818$) | $0.0000$ / $0.0000$ | $0.8818$ | $0.6250$ |

#### 2.2 Marginal envelopes and model-dependent contrasts

- **$P_{cs}(4338)^0$ ($1/2^-$)**:
  - $H_{A1}$ sampled covariant cutoffs $\Lambda_0\in[0.18,1.50]\text{ GeV}$ (monopole + dipole; calibrated $g_{\rm mol}\in[0.16,2.11]$ monopole, $[0.40,26.1]$ dipole): $x\in[0.3159,0.6169]$, $\mathcal N(P=0)\in[0.2673,0.3333]$, $M_2(P=0)\in[0.7226,0.8052]$, $\Delta\Phi\in[-0.003^\circ,+4.743^\circ]$. The $0.5\text{ MeV}$ threshold grid gives maximum absolute slopes of $2.39$ and $0.035\text{ GeV}^{-1}$ at $\Lambda_0=0.26$ and $0.65\text{ GeV}$. Separately, varying $\kappa_V$ and $g_{\psi D^*D}$ on the coupling grid gives $x\in[0.4902,0.5952]$ at $0.22\text{ GeV}$ and $[0.3030,0.4148]$ at $0.70\text{ GeV}$.
  - $H_{A2}$ compact CMI band: $x \in [0.3118, 0.3893]$, $\mathcal{N}(P=0) \in [0.3304, 0.3333]$, $|\Delta\Phi| \le 3^\circ$.
  - $H_{A3}$ hadro-charmonium band: $x \in [0.3333, 0.3641]$, $\mathcal{N}(P=0) \in [0.3324, 0.3333]$, $|\Delta\Phi| \le 2^\circ$.
  - **Overlap**: the three $x$ envelopes intersect; e.g. the nominal $0.70\text{ GeV}$ dipole point has $x=0.3421$, $\Delta\Phi=0.44^\circ$. The $H_{A2},H_{A3}$ phase allowances are assumptions. Marginal intervals are not a joint uncertainty analysis.
- **$P_{cs}(4459)^0 / P_{cs}(4472)^0$**:
  - **Unpolarized $H_{A4}$**: for pure $S$ and $1/2^-$ weight $w$, $\mathcal N=\max(0,w-2/3)$ and purity $=w^2/2+(1-w)^2/4$. Yet $W=1/(16\pi^2)$ for both spins and every mixture. `analyzer_23` compares the two component states and all 81 mixtures against the unpolarized $1/2^-$ reference: the maximum absolute differences are $1.39\times10^{-17}$ and $2.78\times10^{-17}$, respectively (numerical roundoff). In mass bins the 23 normalized moments still vanish. See [`derivation_A.md`](derivation_A.md) §5.4.
  - The internal pure-$S$ scan using LHCb two-peak masses and widths has $\mathcal N\in[0,0.2981]$, maximum absolute grid slope $103.95\text{ GeV}^{-1}$ and minimum purity $0.1669$. For the OBE mixture (first width broadened from $2.0$ to $7.5\text{ MeV}$), these are $[0,0.0624]$, $12.38\text{ GeV}^{-1}$ and $0.2481$. In contrast, the maximum absolute component-moment difference in the OBE example is $0.06588$. A nonzero contrast between fixed inputs does not make the model slopes direct analyzer observables.
  - OBE $4472$ and its sign variant give $\Delta\Phi=+153.0^\circ,-122.2^\circ$ and sines $+0.454,-0.846$, contrasting with $|\sin\Delta\Phi|\lesssim0.052$ for the assumed near-real alternatives. At $P=0$ the sine does not identify the phase branch.
  - The single-channel $\Xi_c\bar D^*$ model below threshold gives $x\in[0.3323,0.3604]$ and a nearly real ratio. The illustrative open-channel admixture gives $\Delta\Phi\simeq+0.7^\circ$ to $+6.9^\circ$.
  - **Retaining $\theta_X$**: for equal production weights at helicities $\pm1/2$, aligned $3/2^-$ pure ${}^4S$ gives $\mathcal N=0.2440$ independent of angle, but $\langle P_{20}\rangle$ changes from $-0.10$ to $+0.05$ between $0^\circ$ and $90^\circ$. For $1/2^-$ pure ${}^2S$ the moment is zero. The aligned OBE model has $\mathcal N=0.3221,0.0329,0.0520$ at $0^\circ,30^\circ,90^\circ$. These are conditional predictions, not universal spin tags.

---

### Part 3: Local Fisher scales and a separate toy study

The four-angle numerical Fisher calculation fixes $\alpha_\Lambda=0.748$. At $x=1/3,\Delta\Phi=0$ with polarization marginalized, the $\sigma\sqrt N$ bounds are $1.4907$ for $x$ and $6.3415$ for $\sin\Delta\Phi$ at $P=0$, and $1.3907$ and $4.8881$ respectively at $P_x=0.5$. The $P=0$ value for $x$ matches the analytic polar-only result $1/\sqrt{0.45}$.

These ideal $N_{\rm eff}^{3\sigma}$ scales extrapolate that local covariance to the indicated contrast against pure $H_{A3}$, not its full recoil band. They are not power or discovery forecasts. A dash means that no separate estimate is reported. The unpolarized pure-$S$ two-pole contrast is zero in the 23 normalized moments, so no finite event threshold follows from them.

| Benchmark | Contrast | $P=0$ | $P_x=0.5$ |
| :--- | :--- | ---: | ---: |
| $4472$ OBE $-{}^4D$ variant | $x$ only | 54 | — |
| $4338$ dipole $\Lambda_0=0.22\text{ GeV}$ | $x$ only | 471 | — |
| $4472$ OBE $+{}^4D$ | $x$ and $\sin\Delta\Phi$ | 891 | 628 |
| $4338$ dipole $\Lambda_0=0.22\text{ GeV}$ | $\sin\Delta\Phi$ only | 95,914 | 56,988 |
| $4338$ dipole $\Lambda_0=0.70\text{ GeV}$ | $x$ only | 260,237 | — |

**Separate MC injection:** $x=1/3,\Delta\Phi=0.25\text{ rad},\vec P=(0.5,0,0)$; 300 toys of 5,000 events, seed 2026. The empirical standard deviations times $\sqrt N$ are $1.5113$ for $x$, $6.3439$ for the joint sine estimator and $7.8205$ for the single-$J/\psi$ sine estimator using the injected $P_x$. These are moment-estimator spreads at one point, **not** validations of the Fisher bounds above.

The Run 1+2 products $4400\times0.125\simeq550$ and $1750\times0.027\simeq47$ are sample-size times fit-fraction proxies, not effective angular yields. No acceptance, background, resolution or experimental reach analysis is included.

---

### Part 4: Concrete Unblocking Roadmap (Minimal Required Experimental & Theoretical Deliverables)

1. **Experimental inputs:**
   - **$4338$ in $B^-\to J/\psi\,\Lambda\,\bar p$:** release a fitted complex ratio $a_{{}^4D}/a_{{}^2S}$ and production information, or the 23 efficiency-corrected moments with their covariance matrix. Include the four spin-$1/2$ null tests and report phase ambiguities.
   - **$4459/4472$ in $\Xi_b^-\to J/\psi\,\Lambda\,K^-$:** include the full $\Lambda\to p\pi^-$ angles and retain $\theta_X$ and mass. Compare conditional moments such as $\langle P_{20}\rangle$ under explicit production and interference models. More mass bins alone cannot recover the hidden pure-$S$ mixture weights.
2. **Minimal Theoretical Deliverables**:
   - **Lattice QCD / EFT calibration of $\Lambda_0$**: Constrain the $\Xi_c \bar{D}^{(*)} \to J/\psi\Lambda$ off-shell form factor cutoff $\Lambda_0$ (currently spanning $[0.18, 0.70]\text{ GeV}$ between `2402.14467` and `2504.07693`) from lattice $\Xi_c\bar{D}$–$J/\psi\Lambda$ coupled-channel phase shifts.
   - **Complementary non-QI channel to break $H_{A2}$ vs $H_{A3}$ degeneracy**: Because compact CMI pentaquarks and hadro-charmonium are spin-degenerate in $1/2^- \to J/\psi\Lambda$, separating them requires an orthogonal observable outside $J/\psi\Lambda$ spin space — specifically the $\Gamma(P_{cs}\to \eta_c\Lambda)/\Gamma(P_{cs}\to J/\psi\Lambda)$ ratio (`1904.09891` predicts $O(0.87\text{--}2.6)$ for compact CMI vs heavily suppressed in hadro-charmonium!).

---

## Figures Produced

- [`fig1_4d_qi_landscape_pcs4338.png`](figures/fig1_4d_qi_landscape_pcs4338.png): $\mathcal N(x)$, $M_2(x)$, polarization scan and postselected CHSH benchmarks.
- [`fig2_pcs4459_twopole_dispersion.png`](figures/fig2_pcs4459_twopole_dispersion.png): internal two-pole diagnostics and a separate equal-weight $\theta_X$ alignment model.
- [`fig3_triangle_loop_cusp_and_cutoffs.png`](figures/fig3_triangle_loop_cusp_and_cutoffs.png): covariant cutoff dependence and loop behavior near the two $\Xi_c\bar D$ thresholds.
- [`fig4_fisher_Neff_LHCb.png`](figures/fig4_fisher_Neff_LHCb.png): local four-angle Fisher bounds and ideal event scales, not yield forecasts.
