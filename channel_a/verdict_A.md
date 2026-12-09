# Channel A Final Verdict & Gap-A Audit Report: $P_{cs}(4338)^0 / P_{cs}(4459)^0 \to J/\psi\,\Lambda$ ($3 \otimes 2$ Mixed State)

**CHANNEL STATUS**: `STATUS: BLOCKED_BY_INPUT_GAP`  
**DATA PROVENANCE**: All experimental parameters, coupling constants, and partial-wave poles are loaded verbatim from [`literature/data_A.json`](file:///home/antigravity/phys_2026_001/literature/data_A.json). All QI observables are computed via [`common/qi_observables.py`](file:///home/antigravity/phys_2026_001/common/qi_observables.py) and reproduced by [`run_channel_a.py`](file:///home/antigravity/phys_2026_001/channel_a/run_channel_a.py) $\to$ [`results_A.json`](file:///home/antigravity/phys_2026_001/channel_a/results_A.json) (zero warnings, Cutkosky checks $<1.7\times 10^{-9}$, unbinned MC checks within $1.3\%$).

---

## Executive Summary

Applying the strict PHYS-2026-001 Resolution Criterion separates Channel A into two distinct layers:

1. **Experimental Testing Layer — `BLOCKED_BY_INPUT_GAP` (Gap-A1)**: Neither LHCb discovery paper (`2210.10346` for $P_{cs}(4338)^0$, `2012.10380` for $P_{cs}(4459)^0$) publishes the complex helicity ratio $H_{0,+1/2}/H_{+1,+1/2}$, the $D$-wave/$S$-wave amplitude ratio $a_{{}^4D}/a_{{}^2S}$, the weak-production polarization vector $\vec{P}$, or the 4-body joint angular moments of $W(\Omega_\psi, \Omega_\Lambda)$. Both nominal LHCb amplitude fits fix the decay to the lowest allowed $L$-wave ($L=0$, which forces $x = 1/3$ by Clebsch–Gordan fiat). Consequently, direct experimental confrontation in Channel A is strictly blocked.
2. **Pure Theoretical Prediction Layer — Mixed / Partial Structural Discriminability (Gap-A2 + Structural Degeneracy)**:
   - **Strict Negative / Degenerate Pairs (even in pure theory)**:
     - **$H_{A2}$ (Compact CMI pentaquark, `1904.09891`) vs $H_{A3}$ (Hadro-charmonium)**: **Completely degenerate** across all 4 QI dimensions in $J^P = 1/2^-$ ($J/\psi\,\Lambda$ final state). Both project onto the identical leading-order $L=0, S=1/2$ state ($x=1/3, \Delta\Phi=0, \mathcal{N}(P=0)=1/3$) because the CMI color-singlet overlap $c_{\Lambda J/\psi}$ cancels out identically in helicity ratios; their relativistic recoil bands overlap 100% ($x_{A2} \in [0.312, 0.389]$ vs $x_{A3} \in [0.333, 0.364]$ at $P_{cs}(4338)$).
     - **$P_{cs}(4338)^0$ ($1/2^-$) Full Band Audit ($H_{A1}$ vs $H_{A2}/H_{A3}$)**: Across the full ghost-free covariant cutoff scan $\Lambda = m_D + \Lambda_0$ ($\Lambda_0 \in [0.18, 1.50]\text{ GeV}$, monopole & dipole), $H_{A1}$ ($\Xi_c\bar{D}$ triangle loop) spans $x \in [0.3159, 0.6169]$, $\mathcal{N}(P=0) \in [0.2673, 0.3333]$, $\Delta\Phi \in [0.00^\circ, +4.74^\circ]$, **overlapping $H_{A2}$ and $H_{A3}$ in ALL 4 QI dimensions** once $\Lambda_0 \ge 0.50\text{ GeV}$ (including `2504.07693`'s $\Lambda_0 = 0.6\text{--}0.7\text{ GeV}$, which gives $x = 0.342, \mathcal{N} = 0.3333, \Delta\Phi = +0.44^\circ$). Moreover, because $\mathcal{N}(x)$ has a **flat quadratic maximum** at $x=1/3$ ($\mathcal{N}'(1/3)=0$, $\mathcal{N}''(1/3)=-2$), Dim I is quadratically blind to small $D$-wave shifts (while $x$ and Dim IIIb Magic $M_2'(1/3) = 6/13 \approx +0.4615$ remain linearly sensitive!). Only in the soft-dipole window of `2402.14467` ($\Lambda_0 \in [0.18, 0.26]\text{ GeV}$) does $H_{A1}$ shift cleanly away ($x \in [0.483, 0.617]$, $N_{\text{eff}}^{3\sigma} = 471$ events via $x$).
   - **Cleanly Separable Structural Pairs at $P_{cs}(4459)^0 / P_{cs}(4472)^0$ (Feasible in LHCb Run 3 / Upgrade II)**:
     - **$H_{A4}$ (Two-pole $3/2^- + 1/2^-$ overlap) vs any isolated $1/2^-$ resonance**: Unpolarized $3/2^-$ is **PPT-separable ($\mathcal{N}=0$)** whenever $|H_{+1,-1/2}| \ge |H_{+1,+1/2}|$ (Theorem 5), so scanning $\sqrt{s}$ across $4450\text{--}4475\text{ MeV}$ drives an across-peak entanglement jump ($\mathcal{N} \in [0, 0.2981]$ with $|d\mathcal{N}/d\sqrt{s}|_{\max} = 103.95\text{ GeV}^{-1}$ for LHCb 2-peak, and $\mathcal{N} \in [0, 0.0624]$ with $|d\mathcal{N}/d\sqrt{s}|_{\max} = 12.38\text{ GeV}^{-1}$ for OBE 2-pole) and a global purity dip ($\mathrm{Tr}\rho^2_{\min} = 0.1669\text{--}0.2481$ vs $0.5000$ for isolated $1/2^-$).
     - **$H_{A1}$ Coupled-Channel OBE $P_{cs}(4472)$ ($1/2^-$, `2504.07693` Table III) vs $H_{A2}/H_{A3}$**: Large coupled-channel ${}^4D_{1/2}$ tensor mixing generates $\Delta\Phi = +153.0^\circ$ ($+{}^4D$: $x=0.2281$) or $-122.2^\circ$ ($-{}^4D$: $x=0.9465$), cleanly separated from tree-level $\Delta\Phi \in \{0, \pi\}$ in Dim IIIa (joint 4-body $\langle P_{21c} n_y\rangle = \mp 0.0134$ even at $P=0$; single-$J/\psi$ $\langle P_{21s}\rangle = \pm 0.0269$ at $P_T=0.5$) with combined $N_{\text{eff}}^{3\sigma} = 628$ at $P_T=0.5$ (reachable in LHCb Run 3's $500\text{--}800$ projected events) and $891$ at $P=0$ (exceeding Run 3 yield; decisive in Upgrade II)!
     - **$\Xi_b^- \to P_{cs}(3/2^-) K^-$ $\theta_X$-Alignment Diagnostic**: Angular momentum conservation ($\lambda_{P_{cs}} = \pm 1/2$ only) separates $1/2^-$ ($\mathcal{N}(\theta_X) = 1/3$ flat), $3/2^-$ compact/hadro-charmonium pure ${}^4S$ ($\mathcal{N}(\theta_X) = 0.2440$ flat), and $3/2^-$ OBE molecule `2504.07693` ($\mathcal{N}(\theta_X)$ plunging from $0.3221$ at $\theta_X = 0^\circ$ to $0.0329$ at $\theta_X = 30^\circ$)!

---

## 《通道 A 受阻审计报告》 (4-Part Channel A Blocked-by-Input-Gap Audit Report)

### Part 1: Exact Inventory of Missing Inputs & Literature Provenance (Gap-A)

| Gap ID | Category | Missing Quantity | Exact Provenance in `literature/data_A.json` | Impact on Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Gap-A1a** | Experimental | Measured $J/\psi\,\Lambda$ helicity ratio $x$ / $D$-wave fraction $a_{{}^4D}/a_{{}^2S}$ for $P_{cs}(4338)^0$ | `2210.10346` (`body.tex`, `appendix.tex` Table S1): Nominal fit fixes ONLY $L=0, S=1/2$ (forcing $x=1/3$); $L=2, S=3/2$ varied only internally for systematics and never published (`GENUINELY_UNPUBLISHED_GAP`). | Blocks direct experimental test of $H_{A1}$ (soft cutoff) vs $H_{A2}/H_{A3}$. |
| **Gap-A1b** | Experimental | Measured 4-body angular moments, $\rho_{AB}$, $J^P$, and $1/2^-$ vs $3/2^-$ resolution for $P_{cs}(4459)^0$ | `2012.10380` (`main.tex`): Default fit treats $\Lambda$ as stable ($\Lambda\to p\pi^-$ angles used only as systematic check), fixes lowest $L$, $J^P$ undetermined ($\sim 47$ effective signal events in Run 1+2; `GENUINELY_UNPUBLISHED_GAP`). | Blocks direct test of $H_{A4}$ two-pole jump, $3/2^-$ alignment, and `2504.07693` $P_{cs}(4472)$ strong phase. |
| **Gap-A1c** | Experimental | Weak-production parent polarization $\vec{P} = (P_x, P_y, P_z)$ of $P_{cs}$ in $B^- \to P_{cs}\bar{p}$ and $\Xi_b^- \to P_{cs} K^-$ | Neither `2210.10346` nor `2012.10380` publishes $\vec{P}$. | Unknown $\lvert\vec{P}\rvert$ shifts $\mathcal{N}, B_{\max}^{\text{sub}}, M_2, \mathrm{Tr}\rho^2$ (must be simultaneously extracted via the 19-moment tomographic inversion map in `derivation_A.md` §4.3!). |
| **Gap-A2a** | Theoretical | First-principles hadronic form-factor cutoff $\Lambda_0$ & $D/D^*$ coupling ratios for $H_{A1}$ | `2101.10614` and `2402.14467` publish only spin-averaged widths / production BRs; `2402.14467` uses $\Lambda_0 \in [0.18, 0.26]\text{ GeV}$ while `2504.07693` uses $\Lambda_0 = 0.60\text{--}0.70\text{ GeV}$. | Causes $H_{A1}$ at $P_{cs}(4338)$ to sweep from $x = 0.617$ ($\Lambda_0=0.18$) down to $x = 0.320$ ($\Lambda_0=1.50$), overlapping $H_{A2}/H_{A3}$. |
| **Gap-A2b** | Theoretical | First-principles relativistic $D$-wave / OGE tensor mixing for compact pentaquark $H_{A2}$ vs hadro-charmonium $H_{A3}$ | `1904.09891` computes nonrelativistic $S$-wave CMI color-spin overlaps only; no covariant quark-level $F_2/F_1$ prediction exists. | Leaves $H_{A2}$ and $H_{A3}$ structurally indistinguishable in $1/2^- \to J/\psi\,\Lambda$ spin observables alone. |

---

### Part 2: Pure Theoretical Prediction Layer — Complete 4D QI Comparison & Band-Overlap Audit

#### 2.1 Controlled Polarization Scan Across All 4 Orthogonal QI Dimensions (`results_A.json`)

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

#### 2.2 Pairwise Full-Band Overlap Matrix (Strict Non-Cherry-Picking Audit)

- **$P_{cs}(4338)^0$ ($1/2^-$)**:
  - $H_{A1}$ full $\Lambda_0 \in [0.18, 1.50]\text{ GeV}$ band (monopole + dipole; calibrated $g_{\text{mol}} \in [0.16, 2.11]$ monopole, $[0.40, 26.1]$ dipole): $x \in [0.3159, 0.6169]$, $\mathcal{N}(P=0) \in [0.2673, 0.3333]$, $M_2(P=0) \in [0.7226, 0.8052]$, $\Delta\Phi \in [0.00^\circ, +4.74^\circ]$; threshold cusp $|d\mathcal{N}/d\sqrt{s}|_{\max} = 2.39\text{ GeV}^{-1}$ ($\Lambda_0=0.26$) / $0.035\text{ GeV}^{-1}$ ($\Lambda_0=0.65$). Coupling sensitivity ($\kappa_V \in [1.0, 2.5]$, $g_{\psi D^*D} \pm 30\%$) widens $x$ by $\pm 0.05$ without changing the overlap verdict.
  - $H_{A2}$ compact CMI band: $x \in [0.3118, 0.3893]$, $\mathcal{N}(P=0) \in [0.3304, 0.3333]$, $|\Delta\Phi| \le 3^\circ$.
  - $H_{A3}$ hadro-charmonium band: $x \in [0.3333, 0.3641]$, $\mathcal{N}(P=0) \in [0.3324, 0.3333]$, $|\Delta\Phi| \le 2^\circ$.
  - **Overlap Verdict for $P_{cs}(4338)^0$**: **`OVERLAPPING` across all 3 hypotheses** ($H_{A1} \cap H_{A2} \neq \emptyset$, $H_{A1} \cap H_{A3} \neq \emptyset$, $H_{A2} \cap H_{A3} \neq \emptyset$ in all 4 QI dimensions).
- **$P_{cs}(4459)^0 / P_{cs}(4472)^0$**:
  - $H_{A4}$ (Two-pole $3/2^- + 1/2^-$ overlap) vs any isolated $1/2^-$ pole: **`CLEANLY SEPARATED`** in Dim IV ($\mathcal{N} \in [0, 0.2981]$ with $|d\mathcal{N}/d\sqrt{s}|_{\max} = 103.95\text{ GeV}^{-1}$ for LHCb 2-peak; $\mathcal{N} \in [0, 0.0624]$ with $|d\mathcal{N}/d\sqrt{s}|_{\max} = 12.38\text{ GeV}^{-1}$ for OBE 2-pole, vs $0$ for isolated Breit–Wigner; $\mathrm{Tr}\rho^2_{\min} = 0.1669\text{--}0.2481$ vs $0.5000$!) and Dim I ($\mathcal{N}(3/2^-, \text{unpol}) = 0$ vs $0.24\text{--}0.33$).
  - $H_{A1}$ coupled-channel OBE $P_{cs}(4472)$ (`2504.07693`) vs $H_{A2}/H_{A3}$: **`CLEANLY SEPARATED`** in Dim IIIa strong phase ($\Delta\Phi = +153.0^\circ$ / $-122.2^\circ$, $|\sin\Delta\Phi| \in [0.454, 0.846]$ vs $|\sin\Delta\Phi| \le 0.052$ for $H_{A2}/H_{A3}$) AND robust against unknown polarization $\vec{P}$ because $\vec{P}$ is simultaneously measured from the 19 angular moments!
  - Single-channel $\Xi_c\bar{D}^*$ ($1/2^-$ below threshold) vs $H_{A2}/H_{A3}$: **`OVERLAPPING`** ($x \in [0.3325, 0.3601]$, $\Delta\Phi = 0^\circ$ by Watson's theorem; opening the coupled $\Xi_c\bar{D}$ cut lifts $\Delta\Phi$ to $+0.7^\circ\text{--}+6.9^\circ$).
  - $\Xi_b^- \to P_{cs}(3/2^-) K^-$ aligned profile: **`CLEANLY SEPARATES`** $1/2^-$ ($\mathcal{N}=0.3333$ flat), $3/2^-$ pure ${}^4S$ ($\mathcal{N}=0.2440$ flat), and $3/2^-$ OBE `2504.07693` ($\mathcal{N}: 0.3221 \to 0.0329$ across $\theta_X \in [0^\circ, 30^\circ]$).

---

### Part 3: Quantified Statistical Precision & Minimum Effective Yield $N_{\text{eff}}^{3\sigma}$ (4D Fisher + Unbinned MC)

Using $\alpha_\Lambda = 0.748 \pm 0.008$ (PDG 2025/2026), exact 4D Gauss–Legendre Fisher information (validated by 300 unbinned 4-body rejection-sampled Monte Carlo toys at $N_{\text{eff}} = 5000$):
- **$\sigma_x \sqrt{N_{\text{eff}}}$** (marginalized over $\vec{P}$ at $P=0$): **$1.4907$** (exact 1D analytic $1/\sqrt{0.45} = 1.4907$; MC: $1.5113$).
- **$\sigma_{\sin\Delta\Phi}\sqrt{N_{\text{eff}}}$** at $P = 0$ (via joint 4-body $T_N$-odd correlation $\langle P_{21c} n_y + P_{21s} n_x\rangle$): **$6.3415$** (MC: $6.3439$ — $0.04\%$ match!).
- **$\sigma_{\sin\Delta\Phi}\sqrt{N_{\text{eff}}}$** at $P_T = 0.5$ (combining single-$J/\psi$ $\langle P_{21s}\rangle$ + 4-body joint moment): **$4.8881$** (reducing required $N_{\text{eff}}$ for phase measurements by **$1.68\times$**!).

| Discrimination Target | Primary Discriminating Dim | $N_{\text{eff}}^{3\sigma}$ ($P=0$) | $N_{\text{eff}}^{3\sigma}$ ($P_T=0.5$) | LHCb Feasibility (Run 1+2 / Run 3 / Upg. II) |
| :--- | :--- | :---: | :---: | :--- |
| **$P_{cs}(4472)$ OBE ($-{}^4D$) vs $H_{A3}$** | Dim I ($x, \mathcal{N}$) + Dim IIIa | **54** | **54** | Already testable in Run 1+2 if $J/\psi\Lambda$ angles published; easy in Run 3 (~500–800 evts) |
| **$P_{cs}(4338)$ Soft Dipole ($\Lambda_0=0.22$) vs $H_{A3}$** | $x$ ($\langle P_{20}\rangle$) / Magic $M_2$ | **471** | **471** | Borderline Run 1+2 (~550 evts); **decisive ($>10\sigma$) in Run 3 (~6,000 evts)** |
| **$P_{cs}(4472)$ OBE ($+{}^4D$) vs $H_{A3}$** | Combined $x$ + Dim IIIa ($\sin\Delta\Phi$) | **891** | **628** | **Run 3 (~500–800 evts) reachable only at $P_T=0.5$ ($P=0$ exceeds Run 3); decisive in Upgrade II (~4,000 evts)** |
| **$P_{cs}(4459)$ $H_{A4}$ 2-pole vs 1-pole** | Dim IV ($d\mathcal{N}/d\sqrt{s}, \mathrm{Tr}\rho^2$) + $\theta_X$ | **800** (2-bin est.) | **800** (2-bin est.) | **Borderline in LHCb Run 3 (~500–800 evts); decisive in Upgrade II** |
| **$P_{cs}(4338)$ Soft Dipole ($\Lambda_0=0.22$) vs $H_{A3}$** | Dim IIIa strong phase $\sin\Delta\Phi$ alone | 95,914 | 56,988 | Beyond Run 3; Upgrade II borderline (phase too small, $+3.5^\circ$) |
| **$P_{cs}(4338)$ Hard Dipole ($\Lambda_0=0.70$) vs $H_{A3}$** | $x$ ($\Delta x = 0.0088$) | 260,237 | 260,237 | **Unresolvable** (inside $H_{A2}/H_{A3}$ theoretical recoil band!) |

*(Current LHCb Run 1+2 effective signal yields from `literature/data_A.json`: $P_{cs}(4338)^0 \approx 4400 \times 0.125 \approx 550$ events; $P_{cs}(4459)^0 \approx 1750 \times 0.027 \approx 47$ events. LHCb Run 3 ($23\text{ fb}^{-1}$ with full software trigger) projects $\sim 5{,}000\text{--}8{,}000$ $P_{cs}(4338)$ and $\sim 500\text{--}800$ $P_{cs}(4459)$ events; Upgrade II ($300\text{ fb}^{-1}$) projects $\sim 30{,}000\text{--}50{,}000$ and $\sim 3{,}000\text{--}5{,}000$ events respectively.)*

---

### Part 4: Concrete Unblocking Roadmap (Minimal Required Experimental & Theoretical Deliverables)

To lift Channel A out of `BLOCKED_BY_INPUT_GAP` into a decisive test:

1. **Minimal Experimental Deliverables (LHCb Run 3 / Belle II)**:
   - **For $P_{cs}(4338)^0$ in $B^- \to J/\psi(\to\mu^+\mu^-)\,\Lambda(\to p\pi^-)\,\bar{p}$**: Release the $L=2, S=3/2$ partial-wave amplitude (complex ratio $a_{{}^4D}/a_{{}^2S}$) OR directly publish the 19 non-zero even-rank angular moments $\langle f_\psi(\Omega_\psi) f_\Lambda(\Omega_\Lambda)\rangle$ (especially $\langle P_{20}\rangle$, $\langle P_{21c} n_y + P_{21s} n_x\rangle$, $\langle P_{21s}\rangle$, and $\langle P_{20} n_z\rangle$) along with their covariance matrix. With Run 3 statistics ($\sim 6{,}000$ events, $\sigma_x \approx 0.019$), LHCb will immediately test the soft-cutoff molecular window ($\Lambda_0 \le 0.30\text{ GeV}$) at $>10\sigma$!
   - **For $P_{cs}(4459)^0 / P_{cs}(4472)^0$ in $\Xi_b^- \to J/\psi\,\Lambda\,K^-$**: Include full $\Lambda \to p\pi^-$ decay angles in the nominal amplitude fit, publish $\theta_X$-binned $\Lambda$ spin observables (testing the $3/2^-$ OBE plunge vs $3/2^-$ pure ${}^4S$ vs $1/2^-$ flat profile), and perform a 2-mass-bin tomographic extraction across $[4448, 4462]\text{ MeV}$ and $[4462, 4478]\text{ MeV}$ to measure the Dim IV $d\mathcal{N}/d\sqrt{s}$ jump and purity dip.
2. **Minimal Theoretical Deliverables**:
   - **Lattice QCD / EFT calibration of $\Lambda_0$**: Constrain the $\Xi_c \bar{D}^{(*)} \to J/\psi\Lambda$ off-shell form factor cutoff $\Lambda_0$ (currently spanning $[0.18, 0.70]\text{ GeV}$ between `2402.14467` and `2504.07693`) from lattice $\Xi_c\bar{D}$–$J/\psi\Lambda$ coupled-channel phase shifts.
   - **Complementary non-QI channel to break $H_{A2}$ vs $H_{A3}$ degeneracy**: Because compact CMI pentaquarks and hadro-charmonium are spin-degenerate in $1/2^- \to J/\psi\Lambda$, separating them requires an orthogonal observable outside $J/\psi\Lambda$ spin space — specifically the $\Gamma(P_{cs}\to \eta_c\Lambda)/\Gamma(P_{cs}\to J/\psi\Lambda)$ ratio (`1904.09891` predicts $O(0.87\text{--}2.6)$ for compact CMI vs heavily suppressed in hadro-charmonium!).

---

## Figures Produced

- [`fig1_4d_qi_landscape_pcs4338.png`](file:///home/antigravity/phys_2026_001/channel_a/figures/fig1_4d_qi_landscape_pcs4338.png): 4-panel QI landscape ($\mathcal{N}(x)$, non-redundant $M_2(x)$, controlled $|\vec{P}|\in[0,1]$ scan, and Dim II CHSH nonlocality onset & Procrustean $2\sqrt{2}$ limit).
- [`fig2_pcs4459_twopole_dispersion.png`](file:///home/antigravity/phys_2026_001/channel_a/figures/fig2_pcs4459_twopole_dispersion.png): $P_{cs}(4459)/P_{cs}(4472)$ two-pole dispersion ($\mathcal{N}(\sqrt{s})$, $d\mathcal{N}/d\sqrt{s}$, purity dip $\mathrm{Tr}\rho^2$, and $\Xi_b^- \to P_{cs}(3/2^-)K^-$ $\theta_X$-alignment signature).
- [`fig3_triangle_loop_cusp_and_cutoffs.png`](file:///home/antigravity/phys_2026_001/channel_a/figures/fig3_triangle_loop_cusp_and_cutoffs.png): Relativistic $D/D^*$-exchange triangle loop $x(\Lambda_0)$ and $\Delta\Phi(\Lambda_0)$ (monopole vs dipole) plus near-threshold $\Xi_c^0\bar{D}^0 / \Xi_c^+ D^-$ double square-root cusp and exact Watson turn-on of $\Delta\Phi(\sqrt{s})$.
- [`fig4_fisher_Neff_LHCb.png`](file:///home/antigravity/phys_2026_001/channel_a/figures/fig4_fisher_Neff_LHCb.png): 4D Cramér–Rao statistical precision validated by unbinned 4-body Monte Carlo and $N_{\text{eff}}^{3\sigma}$ comparison against LHCb Run 1+2, Run 3, and Upgrade II yields.
