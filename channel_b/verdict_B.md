# Channel B Final Verdict & Gap-B Audit Report

**Channel:** Channel B ($3 \otimes 3$ two-qutrit pure state + incoherent/overlapping background mixing)  
**Benchmark Decays:** Primary on-shell $f_0(1710) \to \omega\omega$ and $f_0(2100) \to \phi\phi$; near-threshold upper-tail $f_0(1710) \to \omega\phi$ and $f_0(1710) \to K^*\bar{K}^*$; cross-flavor lever arm $f_0(2100) \to \omega\omega$.  
**Reproducible Code & Data:** [`run_channel_b.py`](file:///home/antigravity/phys_2026_001/channel_b/run_channel_b.py), [`results_B.json`](file:///home/antigravity/phys_2026_001/channel_b/results_B.json), [`derivation_B.md`](file:///home/antigravity/phys_2026_001/channel_b/derivation_B.md), [`literature/data_B.json`](file:///home/antigravity/phys_2026_001/literature/data_B.json), [`common/qi_observables.py`](file:///home/antigravity/phys_2026_001/common/qi_observables.py).

---

## Executive Verdict: `STATUS: BLOCKED_BY_INPUT_GAP` (Gap-B)

Under the strict Resolution Criterion, **Channel B receives `STATUS: BLOCKED_BY_INPUT_GAP`** for full four-hypothesis ($H_{B1}$–$H_{B4}$) structural discrimination and experimental confrontation, while revealing a **sharp, falsifiable, and statistically accessible binary separation** between the two canonical extreme hypotheses ($H_{B1}$ pure glueball vs $H_{B2}$ dynamically generated vector-vector molecule):

1. **Binary Extreme Test ($H_{B1}$ Pure Glueball vs $H_{B2}$ Vector Molecule) — Theoretically Separable in Dim II ($I_3^{\rm fixed}$) & Tomography ($f_L$), Degenerate in Dim I ($\mathcal{N}, S$):**
   - At **$f_0(1710) \to \omega\omega$** ($\kappa = 1.4514$), across all scanned uncertainties ($H_{B1}$: $|\xi_G| \le 0.25, |\phi_G| \le 0.25\text{ rad}, M_X \pm \Delta M$; $H_{B2}$: Geng–Oset `0812.1199` contact + exact covariant $t$-channel $K^*$-exchange triangle loop over $q_{\max} \in [0.85, 1.05]\text{ GeV}, w_t \in [0,1], |\phi_{\rm box}| \le 0.20\text{ rad}$), **$H_{B1}$ and $H_{B2}$ separate cleanly with zero band overlap** in $f_L$ ($[0.117, 0.246]$ vs $[0.464, 0.513]$) and fixed-basis CGLMP $I_3^{\rm fixed}$ ($[2.784, 2.915]$ vs $[2.574, 2.701]$). Exact 3D unbinned Fisher Information yields a $3\sigma$ threshold of only **$N_{\rm eff} = 20$ pure events** ($53$ at $p_{\rm sig}=0.7$) for $f_L$ and **$72$ pure events** ($1,698$ at $p_{\rm sig}=0.7$) for $I_3^{\rm fixed}$ — well within BESIII's $10^{10}\;J/\psi$ reach ($\sim 10^4$–$8\times 10^4$ events).
   - **Critical Discovery (Near-Threshold Cubic Mirror Degeneracy of Dim I):** Standard entanglement measures (Dim I: Negativity $\mathcal{N}$, Entropy $S$) suffer an exact $\mathcal{O}((\kappa-1)^3)$ cancellation near threshold ($\kappa - 1 \ll 1$) across the symmetric entanglement maximum $f_L = 1/3$. At $f_0(1710)\to\omega\omega$ ($\epsilon = \kappa - 1 = 0.4514$, where the small-$\epsilon$ series is no longer strictly converged), the reciprocal symmetry across $f_L = 1/3$ still compresses the contact-limit gap to $\mathcal{N}_{B1} = 0.9609$ vs $\mathcal{N}_{B2,{\rm cont}} = 0.9504$, and including the exact $t$-channel $K^*$ loop shifts $f_L$ from $0.5130$ to $0.4921$, bringing $\mathcal{N}_{B2} = 0.9610$ into near-exact coincidence with $\mathcal{N}_{B1} = 0.9609$ ($3\sigma$ $N_{\rm eff}(\mathcal{N}) = 2.4 \times 10^8$ events!) and $M_{2,B2} = 0.1009$ into near-coincidence with $M_{2,B1} = 0.1016$ ($3\sigma$ $N_{\rm eff}(M_2) = 6.4 \times 10^6$ events!). Thus **Dim II ($I_3^{\rm fixed}$) breaks the mirror degeneracy by 6 orders of magnitude in $N_{\rm eff}$**!
   - At **$f_0(2100) \to \phi\phi$** (PDG 2025 $M = 2095^{+17}_{-19}\text{ MeV}, \kappa = 1.1115$), near-threshold kinematic compression narrows the separation to $f_L \in [0.241, 0.315]$ ($H_{B1}$) vs $[0.358, 0.382]$ ($H_{B2}$): still zero-overlap in $f_L$ ($3\sigma$ $N_{\rm eff} = 317$ pure / $799$ at $p_{\rm sig}=0.7$, well below BESIII's projected $\sim 22,740$ events in $10^{10}\;J/\psi$), but marginally overlapping in $I_3^{\rm fixed}$ under $|\phi_G| \le 0.25$ and completely indistinguishable in Dim I ($\Delta\mathcal{N} \approx 0.0017$).

2. **Full Four-Hypothesis Discrimination ($H_{B1}$–$H_{B4}$) & Experimental Confrontation — `STATUS: BLOCKED_BY_INPUT_GAP`:**
   - **Experimental Input Gap (Gap-B1):** Zero published BESIII measurements of $(f_L, \cos\delta)$ or $|a_D/a_S|$ exist in $f_0(1710) \to \omega\omega$, $f_0(2100) \to \phi\phi$ (`1602.01523`), or $X(1810)/f_0(1710) \to \omega\phi$ (`1211.5668`, which explicitly drops $D$-wave).
   - **Theoretical Matching & Mixing-Phase Gap (Gap-B2):** Scanning the non-relativistic-to-covariant matching uncertainty of ${}^3P_0$ ($H_{B3}$, longitudinal-dominated NR ${}^3P_0$ vs Ward-identity transverse quark triangle) + unfixed glueball–$q\bar{q}$ strong phase $\phi_{Gq} \in [-\pi, \pi]$, AND the diquark mixing angle $\theta_{\rm diq}$ / non-factorizable matching in compact tetraquark $H_{B4}$, causes both $H_{B3}$ and $H_{B4}$ to **completely overlap $H_{B1}$ and $H_{B2}$** across all single-channel observables.

---

## Mandatory 4-Part Gap Audit Report (`STATUS: BLOCKED_BY_INPUT_GAP`)

### Part 1: Exact Missing Inputs & Provenance Audit

| Gap ID | Category | Missing Input | Verified Provenance (`literature/data_B.json`) |
| :--- | :--- | :--- | :--- |
| **Gap-B1a** | Experimental | $f_L$, $\lvert a_D/a_S\rvert$, $\delta$, and $\rho_{\phi\phi}$ for $f_0(2100) \to \phi\phi$ | BESIII `1602.01523` (`gphiphi_draft.tex`, $1.31\times 10^9\;J/\psi$, $45,852$ PWA events) fits covariant Zou–Bugg $S+D$ amplitudes ($\Delta N_{\rm dof} = 4$ for $0^{++}$) but publishes **only** total fit fraction $(6.5 \pm 0.6)\%$ and product BF $(0.43 \pm 0.04^{+0.24}_{-0.03})\times 10^{-4}$ (`GENUINELY_UNPUBLISHED_GAP`). |
| **Gap-B1b** | Experimental | $f_L$, $\lvert a_D/a_S\rvert$, and $\delta$ for near-threshold $f_0(1710)/X(1810) \to \omega\phi$ | BESIII `1211.5668` (`draft.tex`, lines 566–569, $225.3\times 10^6\;J/\psi$, $1,319 \pm 52$ signal events) explicitly fixes $D$-wave to zero in the PWA fit (`GENUINELY_UNPUBLISHED_GAP`). |
| **Gap-B1c** | Experimental | $f_L$ and $\cos\delta$ for $f_0(1710) \to \omega\omega$ and $f_0(2100) \to \omega\omega$ | No published BESIII $10^{10}\;J/\psi \to \gamma\omega\omega$ helicity-amplitude / 3D-angular tomography table exists (`GENUINELY_UNPUBLISHED_GAP`). |
| **Gap-B2a** | Theoretical | First-principles covariant $g_D/g_S$ matching for $q\bar{q}(0^{++}) \to VV$ & strong phase $\phi_{Gq}$ ($H_{B3}$) | Non-relativistic ${}^3P_0$ SHO wavefunctions ($\beta_{\rm HO} \in [0.35, 0.45]\text{ GeV}$) predict strong longitudinal dominance ($f_L \in [0.78, 0.96]$ for $1^3P_0 \to \omega\omega$), whereas a gauge-invariant covariant quark-triangle loop predicts transverse dominance ($H_{00}/H_{++} = 1/\kappa$, $f_L = 0.192$). Even with fixed mixing matrices (`hep-ph/0607206`, `2103.09680`), neither the relativistic matching interpolation nor the strong phase $\phi_{Gq}$ between $\lvert G\rangle \to VV$ and $\lvert q\bar{q}\rangle \to VV$ is determined from first principles. |
| **Gap-B2b** | Theoretical | First-principles diquark mixing angle $\theta_{\rm diq}$ & non-factorizable $g_D/g_S$ for $[qs][\bar{q}\bar{s}]$ ($H_{B4}$) | Exact Dirac–Fierz projection proves pure scalar diquark ($\theta_{\rm diq}=0$) gives $(\kappa + r_T)/(1+r_T\kappa)$ while pure axial-vector diquark ($\theta_{\rm diq}=\pi/2$) gives $\kappa$ (identical to $H_{B2}$ contact molecule!). Without a lattice/DSE determination of $\theta_{\rm diq}$ and non-factorizable matching corrections, $H_{B4}$ overlaps $H_{B2}$ (and extends into $H_{B1}$). |

*(Transparency Note on Mixed-State Magic $M_2$: All mixed-state $M_2$ values in this report and [`results_B.json`](file:///home/antigravity/phys_2026_001/channel_b/results_B.json) use the standard non-negative Leone–Oliviero–Hamma normalization $M_2(\rho) = -\ln\!\left[\sum_P |\mathrm{Tr}(\rho P)|^4 / (d\,\mathrm{Tr}(\rho^2))\right]$ implemented in [`common/qi_observables.py`](file:///home/antigravity/phys_2026_001/common/qi_observables.py), which equals the pure-state formula on $\mathrm{Tr}(\rho^2)=1$ and differs from the unnormalized $d\,\mathrm{Tr}(\rho^2)^2$ denominator by $+S_2(\rho) = -\ln\mathrm{Tr}(\rho^2) \ge 0$.)*

---

### Part 2: Quantitative Sensitivity, Overlap, Cross-Flavor, Purity, and $N_{\rm eff}$ Audit

#### 2.1 Competing Hypothesis Envelopes at $f_0(1710) \to \omega\omega$ ($\kappa = 1.4514$)

| Model / Scan Regime | $f_L$ | $\mathcal{N}(\rho)$ (Dim I) | $S(\rho_V)$ [nats] | $I_3^{\rm fixed}$ (Dim II) | $I_3^{\max}$ (Dim II) | $M_2$ (Dim III) | $W_{\cos\chi}$ (Dim III) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$H_{B1}$ Exact $G V_{\mu\nu}V^{\mu\nu}$** | **$0.1918$** | **$0.9609$** | $1.0490$ | **$2.9023$** | $2.9023$ | $0.1016$ | $-0.1782$ |
| **$H_{B1}$ Full Scan** ($\lvert\xi_G\rvert\le 0.25, \lvert\phi_G\rvert\le 0.25$) | $[0.117, 0.246]$ | $[0.897, 0.986]$ | $[0.974, 1.080]$ | $[2.784, 2.915]$ | $[2.826, 2.915]$ | $[0.037, 0.285]$ | $[-0.195, -0.141]$ |
| **$H_{B2}$ Exact Contact $V_\mu V^\mu$** | **$0.5130$** | $0.9504$ | $1.0304$ | **$2.6065$** | $2.8419$ | $0.1268$ | $-0.2262$ |
| **$H_{B2}$ Contact + $t$-loop** ($q_{\max}=0.95$) | **$0.4921$** | **$0.9610$** | $1.0451$ | **$2.6485$** | $2.8559$ | $0.1009$ | $-0.2262$ |
| **$H_{B2}$ Full Scan** ($q_{\max}\in[0.85,1.05], w_t, \phi_{\rm box}$) | $[0.464, 0.513]$ | $[0.950, 0.973]$ | $[1.030, 1.062]$ | $[2.574, 2.701]$ | $[2.842, 2.871]$ | $[0.070, 0.162]$ | $[-0.226, -0.221]$ |
| **$H_{B3}$ Tight CCL-2006 NR-${}^3P_0$** (real $\phi$) | $[0.014, 0.537]$ | $[0.661, 1.000]$ | $[0.759, 1.099]$ | $[0.882, 2.911]$ | $[2.500, 2.911]$ | $[0.000, 0.629]$ | $[-0.226, +0.130]$ |
| **$H_{B3}$ Full Gap-B** (all mixings, $\lambda_{\rm rel}, \phi_{Gq}$) | $[0.000, 0.616]$ | $[0.503, 1.000]$ | $[0.693, 1.099]$ | $[-0.561, 2.914]$ | $[2.296, 2.915]$ | $[0.002, 0.693]$ | $[-0.225, +0.226]$ |
| **$H_{B4}$ Width-Calibrated Dirac–Fierz** | $[0.082, 0.737]$ | $[0.755, 1.000]$ | $[0.759, 1.099]$ | $[1.965, 2.915]$ | $[2.547, 2.915]$ | $[0.000, 0.446]$ | $[-0.226, -0.124]$ |
| **$H_{B4}$ Full Gap-B** (+ non-fact. matching) | $[0.018, 0.771]$ | $[0.681, 1.000]$ | $[0.697, 1.099]$ | $[1.769, 2.915]$ | $[2.479, 2.915]$ | $[0.000, 0.616]$ | $[-0.226, -0.058]$ |

*Exact $t$-channel $K^*$ loop contribution in $H_{B2}$ at $f_0(1710) \to \omega\omega$:* Across $q_{\max} \in [0.85, 1.05]\text{ GeV}$, the pure $t$-channel Yang–Mills triangle loop gives $H_{00}/H_{++} \in [1.315 - 0.013i,\; 1.411 - 0.017i]$ ($f_L \in [0.464, 0.499]$, $\delta \in [-0.010, -0.012]\text{ rad}$, equivalent $g_D/g_S \in [-0.60, -0.18]$), leaving $H_{B2}$ robustly longitudinal and well separated from $H_{B1}$.

#### 2.2 Competing Hypothesis Envelopes at $f_0(2100) \to \phi\phi$ (PDG 2025: $M = 2095^{+17}_{-19}\text{ MeV}, \kappa = 1.1115$)

| Model / Scan Regime | $f_L$ | $\mathcal{N}(\rho)$ (Dim I) | $S(\rho_V)$ [nats] | $I_3^{\rm fixed}$ (Dim II) | $I_3^{\max}$ (Dim II) | $M_2$ (Dim III) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$H_{B1}$ Exact $G V_{\mu\nu}V^{\mu\nu}$** | **$0.2881$** | $0.9964$ | $1.0939$ | $2.9029$ | $2.9029$ | $0.0095$ |
| **$H_{B1}$ Full Scan** ($\lvert\xi_G\rvert\le 0.25, \lvert\phi_G\rvert\le 0.25$) | $[0.241, 0.315]$ | $[0.984, 0.999]$ | $[1.078, 1.098]$ | $[2.840, 2.915]$ | $[2.887, 2.914]$ | $[0.002, 0.090]$ |
| **$H_{B2}$ Exact Contact $V_\mu V^\mu$** | **$0.3819$** | $0.9962$ | $1.0934$ | $2.8230$ | $2.8852$ | $0.0102$ |
| **$H_{B2}$ Contact + $t$-loop** ($q_{\max}=0.95$) | **$0.3672$** | $0.9981$ | $1.0961$ | $2.8397$ | $2.8832$ | $0.0053$ |
| **$H_{B2}$ Full Scan** ($q_{\max}\in[0.85,1.05], w_t, \phi_{\rm box}$) | $[0.358, 0.382]$ | $[0.996, 0.999]$ | $[1.093, 1.097]$ | $[2.791, 2.849]$ | $[2.881, 2.885]$ | $[0.003, 0.050]$ |
| **$H_{B3}$ Full Gap-B** ($2^3P_0$ + Sarantsev mixings) | $[0.016, 1.000]$ | $[0.013, 1.000]$ | $[0.001, 1.099]$ | $[-0.725, 2.913]$ | $[1.475, 2.915]$ | $[0.000, 0.669]$ |
| **$H_{B4}$ Width-Calibrated Dirac–Fierz** | $[0.258, 0.426]$ | $[0.986, 1.000]$ | $[1.080, 1.099]$ | $[2.763, 2.913]$ | $[2.873, 2.913]$ | $[0.000, 0.036]$ |
| **$H_{B4}$ Full Gap-B** (+ non-fact. matching) | $[0.229, 0.468]$ | $[0.972, 1.000]$ | $[1.060, 1.099]$ | $[2.620, 2.915]$ | $[2.869, 2.914]$ | $[0.000, 0.153]$ |

*(Mass-input sensitivity check for $f_0(2100) \to \phi\phi$: at BESIII `1602.01523` $M = 2101\text{ MeV}$ ($\kappa = 1.1236$), $f_L^{(B1)} = 0.2837$ vs $f_L^{(B2,{\rm cont})} = 0.3869$; at Sarantsev `2103.09680` $M = 2075\text{ MeV}$ ($\kappa = 1.0714$), $f_L^{(B1)} = 0.3034$ vs $f_L^{(B2,{\rm cont})} = 0.3647$, further shrinking the near-threshold lever arm.)*

#### 2.3 Pairwise Separation Matrix (Across Full Parameter Scans)

| Hypothesis Pair | Channel | $f_L$ | $\mathcal{N}$ (Dim I) | $I_3^{\rm fixed}$ (Dim II) | $I_3^{\max}$ (Dim II) | $M_2$ (Dim III) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **$H_{B1}$ vs $H_{B2}$** | $f_0(1710)\to\omega\omega$ | **SEPARATED** ($\Delta=0.218$) | OVERLAP | **SEPARATED** ($\Delta=0.083$) | OVERLAP | OVERLAP |
| **$H_{B1}$ vs $H_{B2}$** | $f_0(2100)\to\phi\phi$ | **SEPARATED** ($\Delta=0.043$) | OVERLAP | OVERLAP (marginal) | **SEPARATED** ($\Delta=0.0021$) | OVERLAP |
| $H_{B1}$ or $H_{B2}$ vs **$H_{B3}$** (full Gap-B) | Both channels | OVERLAP | OVERLAP | OVERLAP | OVERLAP | OVERLAP |
| $H_{B1}$ or $H_{B2}$ vs **$H_{B4}$** (width-cal. / full) | Both channels | OVERLAP | OVERLAP | OVERLAP | OVERLAP | OVERLAP |

#### 2.4 Dim IV: Cross-Flavor Scaling $\Delta\mathcal{N}_f, \Delta f_{L,f}$ & Background Purity Thresholds

BW/tail-averaged cross-flavor differences (computed via incoherent phase-space $\times$ Breit–Wigner integration, including double-$K^*$ finite-width smearing for $K^*\bar{K}^*$):

| Cross-Flavor Comparison | Model | $\Delta\mathcal{N}_f$ | $\Delta f_{L,f}$ | $\Delta I_{3,f}^{\rm fixed}$ | Diagnostic Power |
| :--- | :--- | :---: | :---: | :---: | :--- |
| $f_0(1710): \omega\omega - \omega\phi$ (tail) | $H_{B1}$ Glueball | $-0.0316$ | **$-0.0620$** | $-0.0205$ | **Opposite sign of $\Delta f_L$** vs $H_{B2}$; $9\times$ smaller $\lvert\Delta I_3^{\rm fixed}\rvert$ |
| $f_0(1710): \omega\omega - \omega\phi$ (tail) | $H_{B2}$ Molecule | $-0.0458$ | **$+0.0934$** | $-0.1848$ | Strong negative drop in $I_3^{\rm fixed}$ toward lighter $\omega\omega$ |
| $f_0(1710): \omega\omega - K^*\bar{K}^*$ (smeared) | $H_{B1}$ Glueball | $-0.0297$ | **$-0.0591$** | $-0.0188$ | Nearly identical trend to $\omega\phi$ |
| $f_0(1710): \omega\omega - K^*\bar{K}^*$ (smeared) | $H_{B2}$ Molecule | $-0.0430$ | **$+0.0887$** | $-0.1742$ | Opposite sign of $\Delta f_L$ vs $H_{B1}$ |
| $f_0(2100): \omega\omega - \phi\phi$ | $H_{B1}$ Glueball | $-0.1333$ | **$-0.1361$** | $-0.1927$ | $f_0(2100)\to\omega\omega$ stays strongly Bell-violating ($I_3^{\rm fixed}=2.699$) |
| $f_0(2100): \omega\omega - \phi\phi$ | $H_{B2}$ Molecule | **$-0.2340$** | **$+0.2659$** | **$-0.7652$** | **$I_3^{\rm fixed}$ drops below $2$ ($1.873$) at $f_0(2100)\to\omega\omega$!** |
| $f_0(2100): \omega\omega - \phi\phi$ | $H_{B4}$ Scalar Diq. | $-0.0163$ | $+0.0700$ | $-0.0968$ | Nearly flat $\mathcal{N}_f$ across flavors! |

**Dim IV Background Purity Degradation (calibrated to BESIII `1602.01523`):**  
In `1602.01523`, $f_0(2100)$ has a raw fit fraction of only $6.5\%$ alongside dominant $0^{-+}$ waves ($\eta(2100)$ $54.2\%$, $\eta(2225)$ $41.0\%$, $0^{-+}$ PHSP $42.8\%$), $2^{++}$ $f_2(2010)$ ($5.9\%$), and $5.4\%$ non-$\phi\phi$ background. Mixing $\rho = p_{\rm sig}\rho_{0^{++}} + (1 - p_{\rm sig})\rho_{\rm BG}$ reveals:
- **Isotropic non-$VV$ background ($I_9/9$):** Bell violation $I_3^{\max} > 2$ requires $p_{\rm sig} > 0.689$ ($\mathrm{Tr}\,\rho^2 > 0.533$).
- **Unpolarized $2^{++}$ $f_2(2010)$ overlap:** Bell violation requires $p_{\rm sig} > 0.655$ ($\mathrm{Tr}\,\rho^2 > 0.453$).
- **Incoherent $0^{-+}$ $\eta(2100)$ overlap:** Remarkably **non-monotonic**! Because pure $0^{-+}$ is itself a $2\otimes 2$ Bell state ($I_3^{\max} = 2.296 > 2$) with opposite transverse sign ($|++\rangle - |--\rangle$), incoherent mixing cancels transverse coherence on $p_{\rm sig} \in [0.23, 0.50]$, pulling $I_3^{\max}$ down to $1.831 < 2$ at $p_{\rm sig} = 0.40$!
- **Operational Conclusion:** Event-by-event PWA separation (or $s\mathcal{P}lot$ / amplitude-projected tomography) isolating $p_{\rm sig} \gtrsim 0.70$ is mandatory before evaluating Bell/QI witnesses.

#### 2.5 Exact 3D Fisher-Information $N_{\rm eff}$ Reach vs BESIII $10^{10}\;J/\psi$ Sample

| Channel ($H_{B1}$ vs $H_{B2}$ Contact+$t$-loop) | Purity $p_{\rm sig}$ | Joint 3D $(f_L, \cos\delta)$ | Polar $f_L$ | Dim II $I_3^{\rm fixed}$ | Dim III $M_2$ | Dim I $\mathcal{N}$ | BESIII $10^{10}\;J/\psi$ Projected Yield |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$f_0(1710) \to \omega\omega$** ($3\sigma$) | $1.0$ | **$20$** | **$20$** | **$72$** | $6.4 \times 10^6$ | $2.4 \times 10^8$ | $1.0\text{--}8.0 \times 10^4$ |
| **$f_0(1710) \to \omega\omega$** ($3\sigma$) | $0.7$ | **$53$** | **$54$** | **$1,698$** | $2.2 \times 10^8$ | $6.5 \times 10^8$ | $1.0\text{--}8.0 \times 10^4$ |
| **$f_0(1710) \to \omega\omega$** ($5\sigma$) | $1.0$ | **$56$** | **$56$** | **$200$** | $1.8 \times 10^7$ | $6.6 \times 10^8$ | $1.0\text{--}8.0 \times 10^4$ |
| **$f_0(2100) \to \phi\phi$** ($3\sigma$) | $1.0$ | **$317$** | **$317$** | **$459$** | $4.4 \times 10^4$ | $1.3 \times 10^4$ | $\sim 2.27 \times 10^4$ (`1602.01523` $\times 7.63$) |
| **$f_0(2100) \to \phi\phi$** ($3\sigma$) | $0.7$ | **$799$** | **$813$** | $2.66 \times 10^4$ | $7.4 \times 10^6$ | $3.4 \times 10^4$ | $\sim 2.27 \times 10^4$ |

---

### Part 3: Concrete Unblocking Roadmap (Experimental & Theoretical Deliverables)

To upgrade Channel B from `BLOCKED_BY_INPUT_GAP` to a definitive four-hypothesis verdict:
1. **BESIII $10^{10}\;J/\psi$ Experimental Releases (Clears Gap-B1):**
   - Publish full 2-parameter helicity tomography $(f_L, \cos\delta)$ with full statistical + systematic covariance (extracted directly from the $S$- and $D$-wave covariant tensor couplings already fitted in the PWA!) for:
     1. $J/\psi \to \gamma f_0(1710) \to \gamma \omega\omega$ (highest single-channel lever arm, $\kappa = 1.451$; $3\sigma$ $H_{B1}$ vs $H_{B2}$ requires only $\sim 55$ events at $p_{\rm sig}=0.7$!),
     2. $J/\psi \to \gamma f_0(2100) \to \gamma \phi\phi$ (updating `1602.01523` to $10^{10}\;J/\psi$: $\sim 22,700$ events, enabling $>5\sigma$ $f_L$ precision!),
     3. $J/\psi \to \gamma f_0(2100) \to \gamma \omega\omega$ (combined with $\phi\phi$ gives the strongest Dim IV cross-flavor discriminator $\Delta f_L = -0.14$ vs $+0.27$ and $\Delta I_3^{\rm fixed} = -0.19$ vs $-0.77$!),
     4. $J/\psi \to \gamma X(1810)/f_0(1710) \to \gamma \omega\phi$ (updating `1211.5668` to $10^{10}\;J/\psi$, $\sim 58,500$ events, **releasing** the $D$-wave constraint!).
   - Exploit coherent $0^{++}$–$0^{-+}$ interference (e.g. $f_0(2100)$–$\eta(2100)$) to access the $T$-odd $\sin\chi$ asymmetry and resolve $\mathrm{sgn}(\sin\delta)$ beyond the $T^1_M$ blind spot.
2. **First-Principles QCD Theory Inputs (Clears Gap-B2):**
   - Lattice QCD / Dyson–Schwinger / covariant Bethe–Salpeter computation of the covariant form-factor ratio $g_D/g_S$ (both magnitude and relative phase) for $0^{++}(q\bar{q}) \to VV$ (resolving the NR ${}^3P_0$ vs covariant quark-triangle matching discrepancy in $H_{B3}$) and for $[qs][\bar{q}\bar{s}] \to VV$ (fixing $\theta_{\rm diq}$ and non-factorizable corrections in $H_{B4}$).

---

### Part 4: Falsifiable Decision Boundaries Once Unblocked

As soon as BESIII publishes $(f_L, \cos\delta)$ for $f_0(1710) \to \omega\omega$ (and $f_0(2100) \to \phi\phi, \omega\omega$), the following quantitative boundaries immediately falsify competing hypotheses:
- **Falsifies Pure Glueball ($H_{B1}$):** Measuring $f_L > 0.25$ (or $I_3^{\rm fixed} < 2.78$) at $f_0(1710) \to \omega\omega$, OR measuring positive cross-flavor slope $\Delta f_L(\omega\omega - \omega\phi) > 0$ / $\Delta f_L(\omega\omega - \phi\phi) > 0$, rules out $H_{B1}$ across its entire scanned higher-dimension operator band.
- **Falsifies Hidden-Gauge Vector Molecule ($H_{B2}$):** Measuring $f_L < 0.45$ (or $I_3^{\rm fixed} > 2.71$, or $\cos\delta < 0.90$) at $f_0(1710) \to \omega\omega$, OR $f_L < 0.35$ at $f_0(2100) \to \phi\phi$, OR negative $\Delta f_L(\omega\omega - \phi\phi) < 0$, rules out $H_{B2}$ across both contact and full $t$-channel exchange scans.
- **Smoking Gun for Mixed Glueball–$q\bar{q}$ ($H_{B3}$) or Destructive Tetraquark Interference ($H_{B4}$):** Measuring **negative** $\cos\delta < 0$ (flipped azimuthal witness $W_{\cos\chi} > 0$, suppressed $I_3^{\rm fixed} < 2.0$, and elevated non-Clifford qutrit Magic $M_2 > 0.35\text{ nats}$ via $\cos(3\delta) \to -1$) OR extreme $f_L > 0.55$ at $f_0(1710)\to\omega\omega$ immediately rules out **both** pure glueball ($H_{B1}$) and hidden-gauge vector molecule ($H_{B2}$)!
