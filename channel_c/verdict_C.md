# Channel C: what the form-factor fits establish

**Process:** $e^+e^-\to\Lambda_c^+\bar\Lambda_c^-$ through a transverse vector current.

**Structural verdict: `BLOCKED_BY_INPUT_GAP`.** This analysis rules out none of the proposed structures for $\psi(4660)$: conventional charmonium, a hadronic molecule, a compact tetraquark or hadro-charmonium. This does not imply equal support. The phase measurements constrain specific amplitudes, and the 29-component calibration of the molecular template cannot predict its FSI phase.

We withdraw the former exclusion claims. The fixed Chen benchmark's derived QI distance had no established $\chi^2_{26}$ reference law, and the QI inputs are not independent of the angular and phase measurements. The single-pole and bounded-real-vertex fits used raw observables, but their poor fits apply to restricted backgrounds and couplings. Neither is a test of an entire structural class. See the [comparison with the previous verdict](../report/02_verdict_and_gap_audit.md#why-no-exclusion).

## 1. Data and model comparison

`run_channel_c.py` reads 16 Born cross sections from `2307.07316` and 13 pairs $(\alpha_0,\sin\Delta\Phi_{\rm BESIII})$ from `2508.11400` in `literature/data_C.json`. These are **42 components at 16 energies**, not 42 independently established samples. Each residual uses the quoted statistical and systematic errors in quadrature. The calculation ignores unknown correlations between angular estimates, energies and analyses. A fitted partial sum is a contribution to the same objective, not a test with a separate reference distribution.

### Fixed benchmark and fits using all 42 components

The table gives the smallest raw objectives found in the specified searches, or the direct evaluation for the fixed point. $p$ counts coefficients optimized **here**. Nominal $42-p$ is bookkeeping only. $D^2$ is the separate data-centered diagnostic defined in [the derivation](derivation_C.md#53-objectives-and-interpretation). Rounding precedes neither summation nor comparison.

| Parameterization | $p$ | Cross sections (16) | $\alpha_0$ (13) | Phase sine (13) | Raw $\chi^2$ | $D^2$ |
|---|---:|---:|---:|---:|---:|---:|
| $H_{C1a}$ fixed Chen VMD | 0 | 8.19 | 40.20 | 187.19 | 235.58 | 546.20 |
| $H_{C1b}$ refitted VMD | 9 | 18.73 | 31.96 | 9.21 | 59.90 | 37.73 |
| $H_{C2}$ Flatté + FSI | 12 | 14.29 | 42.41 | 7.21 | 63.91 | 47.85 |
| $H_{C3,\mathrm{1res}}$ single pole + smooth continuum | 9 | 71.60 | 123.70 | 54.76 | 250.06 | 181.42 |
| $H_{C3b}$ complex $\kappa_R$ | 10 | 17.23 | 31.24 | 7.39 | 55.86 | 36.10 |
| $H_{C4}$ bounded real $\kappa_R$ | 9 | 24.82 | 142.51 | 126.19 | 293.52 | 255.05 |

The fixed benchmark uses nine published constants, **not nine parameters estimated from these residuals**. Its original calibration used overlapping data, so this is not an independent out-of-sample evaluation. The full Chen parameter covariance is unavailable. No other fit's correlations or rescaled marginal errors were substituted. Figures 1–2 show central curves, not model confidence bands.

### Phase-blind calibrations

`cal29` uses only the cross sections and asymmetries, including for constructing the starting points. No 42-component score, nominal 42-component degrees of freedom or phase prediction is assigned to these rows.

| Parameterization | $p$ | Nominal $29-p$ | Cross sections (16) | $\alpha_0$ (13) | Raw $\chi^2$ |
|---|---:|---:|---:|---:|---:|
| $H_{C1b}$ | 9 | 20 | 7.24 | 26.04 | 33.28 |
| $H_{C2}$ | 11 | 18 | 11.46 | 39.26 | 50.72 |
| $H_{C3b}$ | 10 | 19 | 7.33 | 25.88 | 33.20 |
| $H_{C4}$ | 9 | 20 | 37.80 | 77.69 | 115.48 |

For $H_{C2}$, $G_E=G_E^{(0)}\exp(i c_{\rm FSI}\beta)$ and $G_M=G_M^{(0)}$. Multiplication by a unit phase leaves both moduli unchanged, so **$c_{\rm FSI}$ is unidentified**, not zero or a fitted boundary value. It is absent from the 11-dimensional optimizer and `theta`. The 42-component fit uses the phase data and gives $c_{\rm FSI}\simeq0.492$ under the stated model.

## 2. Statistical and numerical limits

- **Boundaries and local solutions.** The blind $H_{C2}$ fit reaches $\beta_1=10$. The 42-component $H_{C4}$ fit reaches the assumed lower bound $\kappa_R=-0.35$; the single-pole fit reaches $c_1=200$ and $M_R=4.60$ GeV. Their residuals depend on the chosen bounds and backgrounds. Multiple interference branches occur: for example, a second $H_{C4}$ solution has $\chi^2\simeq302.17$, above the 293.52 reported here. Successful local termination does not prove global minimality. The JSON records bounds, active masks, ranks and objectives from the different starts. A numerically full-rank Jacobian is not a guarantee of precise parameter identification.
- **Reuse of data.** The phase and angular measurements enter the 42-component refits. The derived QI quantities are nonlinear functions of the same pairs. $D^2$ uses the within-energy covariance from measurement-centered propagation; neither it nor the one-dimensional distances are assigned a chi-square law or added to the raw objective. Different $D^2$ and raw rankings need not agree.
- **Conditional calibration.** The separate [VMD calibration](../verification/calibrate_channel_c.py) uses diagonal Gaussian pseudo-data and an independent null-pilot metric for its derived statistic, **not** the $D^2$ above. For the fixed point the nominal 42-component reference is conditional on treating all coefficients as known. For the bounded VMD refit the local plug-in bootstrap repeats the bounded fit. See [the calibration output](../verification/calibration_C.json) for exceedance counts and Monte Carlo intervals. These are model-specific goodness-of-fit checks; neither the assumed correlations nor selection among structures is calibrated by this procedure.

## 3. What the angle dependence adds

For positive angular rate the two cosine branches are related by transposition and conjugation by $\sigma_x\otimes\sigma_x$. They agree for $\mathcal C$, $\mathcal N$, $m_{12}$, the CHSH angular window and the chosen Pauli-moment diagnostic $M_2$. A nonzero $C_{xz}$ reverses sign. At $\Theta=\pi/2$ the state itself is phase blind, with $\mathcal C=|\alpha_0|$ and $m_{12}=1+\alpha_0^2$. The window describes optimal CHSH settings on a reconstructed state, not an experimental Bell test. Mixed-state $M_2$ is not a faithful magic monotone.

At 4.6612 GeV the measured $\alpha_0=0.008\pm0.044$ is near zero, not exactly zero. With $\sin\Delta\Phi_{\rm BESIII}=-0.484\pm0.081$ the central inputs give $\mathcal C(\pi/4)=0.0662$, $\mathcal N(\pi/4)=0.0294$ and a $1.34^\circ$ window. The latter has propagated median $5.13^\circ$ (16th–84th percentiles $1.54^\circ$–$11.12^\circ$). This difference illustrates why a nonlinear plug-in estimate is not the propagated mean or median. Figures 2 and 4 use measurement perturbations, not posterior samples or confidence intervals. Gaussian draws are projected to the physical interval; at 4.9509 GeV, 837 of 10,000 $\alpha_0$ draws and 1,178 sine draws require projection. The resulting boundary masses matter.

For 4.6612–4.6988 GeV the propagated means and standard deviations of the two-point slopes are $7.15\pm1.65$ GeV$^{-1}$ for $\mathcal C(\pi/2)$ and $1.51\pm0.45$ GeV$^{-1}$ for $\mathcal N(\pi/4)$. These summaries depend on the independence approximation and do not resolve the shape between scan points.

## 4. Structural interpretation and missing inputs

1. **Specific residual patterns.** The fixed Chen point disagrees mainly in the phase component. Refitting VMD substantially reduces that contribution but leaves tension in the full objective. The single-pole and bounded-real-ratio templates have larger residuals than the more flexible fits. This is evidence about these parameterizations under their stated restrictions, not all tetraquarks or hadro-charmonium models. A smaller objective for a more flexible model alone does not establish better predictive performance.
2. **Overlapping amplitudes.** The real slice of $H_{C3b}$ reproduces $H_{C1b}$ at nonzero $\beta_2$ when the ratio is allowed. The fitted ratios are $-0.98422$ and $-0.98248-0.00519i$ for $H_{C1b}$ and $H_{C3b}$, respectively. The real scan in Figure 4 has its lowest sampled value near $-0.984$. Proximity to the single-vertex $^3D_1$ reference $-0.98733$ at 4.6612 GeV does not prove wave purity. The scan does not supply a universal exclusion interval or a test between the non-nested templates. The assumed $|\kappa_R|\le0.35$ is not a general HQSS theorem.
3. **What would help.** The supplied inputs lack independent constraints on complex pole residues, relative phases and backgrounds. A joint experimental likelihood or covariance would allow a more defensible comparison. Finer energy coverage around the 4.64731 GeV threshold between 4.6409 and 4.6612 GeV could test the shape of the molecular template. Double-tag correlations where $C_{xz}\ne0$ could resolve the cosine branch for full tomography. No particular spacing, precision or future exclusion threshold follows from the present calculation.
