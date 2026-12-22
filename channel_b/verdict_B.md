# Channel B — what the benchmark comparison establishes

**Status: `BLOCKED_BY_INPUT_GAP`.** The leading field-strength and contact operators give distinct longitudinal fractions. The separation is conditional on the amplitudes used here. It does not identify a glueball or a molecule from existing data.

[Derivation](derivation_B.md) · [Numerical results](results_B.json) · [Calculation](run_channel_b.py) · [Angular information](angular_information.py) · [Tests](test_channel_b.py)

## 1. Inputs and missing measurements

For $f_0(1710)$ the nominal mass is 1.733 GeV, below $2m_\phi=2.03892$ GeV. The on-shell $\phi\phi$ channel is forbidden. The $\omega\phi$ and smeared $K^*\bar K^*$ calculations are tail models. `1211.5668` used an S-wave-only fit for $X(1810)$ and does not establish its identity with $f_0(1710)$. `1602.01523` provides a fit fraction in $J/\psi\to\gamma\phi\phi$, not the required joint helicity likelihood. The cited inputs do not supply the needed $(f_L,\cos\delta)$ with covariance for both targets.

## 2. Recalculated benchmarks and scan envelopes

Here $I_3^{\rm found}$ is an attainable expectation in the searched settings (legacy key `I3_max`), not a certified optimum. The nominal mixed point uses $q_{\max}=0.95$ GeV, in-phase transverse amplitudes and no final box-phase shift.

| Channel | Benchmark | $f_L$ | $\delta$ (rad) | $\mathcal N$ | $I_3^{\rm fixed}$ | $I_3^{\rm found}$ |
|---|---|---:|---:|---:|---:|---:|
| $\omega\omega$ | field strength | 0.19182 | 0 | 0.96091 | 2.90228 | 2.90228 |
| $\omega\omega$ | contact | 0.51299 | 0 | 0.95037 | 2.60647 | 2.84194 |
| $\omega\omega$ | contact + exchange | 0.44786 | −0.00367 | 0.97932 | 2.72835 | 2.87678 |
| $\phi\phi$ | field strength | 0.28810 | 0 | 0.99642 | 2.90289 | 2.90289 |
| $\phi\phi$ | contact | 0.38186 | 0 | 0.99616 | 2.82304 | 2.88516 |
| $\phi\phi$ | contact + exchange | 0.36281 | −0.01087 | 0.99856 | 2.84461 | 2.88230 |

| Finite grid, projected $f_L$ range | $\omega\omega$ | $\phi\phi$ |
|---|---:|---:|
| $H_{B1}$ field strength + corrections | 0.11743–0.24586 | 0.24077–0.31472 |
| $H_{B2}$ in-phase contact + exchange | 0.40239–0.51299 | 0.35403–0.38186 |
| $H_{B3}$ restricted NR mix | 0.01441–0.53676 | 0.00654–0.95057 |
| $H_{B3}$ extended matching | 0.000005–0.61626 | 0.01593–0.99992 |
| $H_{B4}$ rate cut | 0.08186–0.73668 | 0.25846–0.42614 |
| $H_{B4}$ extended matching with rate cut | 0.01839–0.77090 | 0.22929–0.46820 |

The first two $f_L$ envelopes have gaps 0.15653 and 0.03930. In contrast, their **fixed-basis** $I_3$ ranges overlap in both channels: $[2.78388,2.91485]$ vs $[2.57393,2.79678]$ and $[2.84014,2.91484]$ vs $[2.79141,2.85367]$. The $\phi\phi$ gap of about 0.00214 in the *attained* witness is not an error bound on the mathematical optimum. These are model grid extrema, not confidence intervals or a multivariate overlap test.

**Why the prior matters.** The reduced kernel conserves momentum at both vertices; it is not a covariant loop calculation. Its nominal exchange ratios are $1.18187-0.00710i$ and $1.05210-0.01550i$. Allowing a complex transverse amplitude ratio as in §6.2 of the derivation reproduces the field-strength helicity ratio to numerical precision. For the two channels the example retains 6.05% and 4.92% of the corresponding incoherent rates. A width measurement could constrain such cancellations, but no such fit enters this scan. The rate cuts in $H_{B3},H_{B4}$ are also priors. Projected overlaps alone do not establish equality of every joint distribution.

## 3. Local sensitivity and contamination

Field strength vs **in-phase contact + exchange** at the nominal masses, ideal acceptance and known isotropic signal fraction $p$. The scale is $z=3$ in the local covariance formula, not a finite-sample power guarantee.

| $p$ | Polar only, $\omega\omega$ | Joint, $\omega\omega$ | Polar only, $\phi\phi$ | Joint, $\phi\phi$ |
|---:|---:|---:|---:|---:|
| 1 | 44.92 | undefined | 564.71 | undefined |
| 0.7 | 88.44 | 72.23 | 1082.93 | 893.61 |
| 0.3 | 436.94 | 364.67 | 5200.23 | 4416.63 |

At pure-signal nodes the joint statistic is unavailable. For diluted samples the joint values are formal boundary metrics; polar numbers do not use the azimuth. `by_observable` propagates the joint covariance, not the sampling variance of an independent estimator. For comparison, the purely **contact** alternative gives polar-only scales of 28.62 and 361.54 in the pure sample.

The incoherent background study is separate. For isotropic contamination the estimated crossings of the searched witness through 2 are near $p=0.689$ in both channels; tensor contamination gives about 0.655. The pseudoscalar curve is nonmonotone, so a single bracketed threshold is not quoted. A PWA fit fraction is not $p$, and a projected raw yield cannot substitute for effective angular information. BW averages use the chosen spectral and phase-space weights only.

## 4. What would enable a structural test

Obtain a joint helicity likelihood including acceptance, coherent backgrounds and nuisance correlations. Constrain relative transverse amplitudes and rates in the same conventions, test sensitivity to the reduction and matching prescriptions, and calibrate the comparison with simulated experiments. A measurement outside a grid envelope challenges that parametrization and its priors, not an entire class of hadrons.
