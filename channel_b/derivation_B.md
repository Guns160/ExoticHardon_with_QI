# Channel B Analytical Derivation: Two-Qutrit ($3 \otimes 3$) Quantum Information Structure of $0^{++} \to V_1 V_2$ Decays

**Swarm / Task:** PHYS-2026-001 — Channel B (`chan-b`)  
**Benchmark Decays:** Primary on-shell $f_0(1710) \to \omega\omega$ and $f_0(2100) \to \phi\phi$; near-threshold upper-tail $f_0(1710) \to \omega\phi$ and $f_0(1710) \to K^*\bar{K}^*$; cross-flavor lever arm $f_0(2100) \to \omega\omega$.  
**Verified Inputs:** [`literature/data_B.json`](file:///home/antigravity/phys_2026_001/literature/data_B.json) (PDG 2025/2026, BESIII `1602.01523` & `1211.5668`, Geng–Oset `0812.1199`, Cheng–Chua–Liu `hep-ph/0607206`, Sarantsev et al. `2103.09680`, Chen et al. `2412.13455`).  
**Shared QI Core:** [`common/qi_observables.py`](file:///home/antigravity/phys_2026_001/common/qi_observables.py).

---

## 1. Hard Kinematic Guardrail and Physical Decay Channels

Using PDG 2025/2026 masses verbatim from [`literature/data_B.json`](file:///home/antigravity/phys_2026_001/literature/data_B.json):
- $m_\omega = 782.66 \pm 0.13\text{ MeV}$ ($\Gamma_\omega = 8.68 \pm 0.13\text{ MeV}$),
- $m_\phi = 1019.460 \pm 0.016\text{ MeV}$ ($\Gamma_\phi = 4.249 \pm 0.013\text{ MeV}$),
- $m_{K^{*0}} = 895.55 \pm 0.20\text{ MeV}$ ($\Gamma = 47.3 \pm 0.5\text{ MeV}$), $m_{K^{*\pm}} = 891.67 \pm 0.26\text{ MeV}$ ($\Gamma = 51.4 \pm 0.8\text{ MeV}$),
- $f_0(1710)$: $M = 1733^{+8}_{-7}\text{ MeV}$, $\Gamma = 150^{+12}_{-10}\text{ MeV}$,
- $f_0(2100)$: $M = 2095^{+17}_{-19}\text{ MeV}$, $\Gamma = 287^{+32}_{-24}\text{ MeV}$ (PDG 2025 average; BESIII `1602.01523` fixed $M = 2101\text{ MeV}, \Gamma = 224\text{ MeV}$; Sarantsev `2103.09680` found $M = 2075 \pm 20\text{ MeV}, \Gamma = 260 \pm 25\text{ MeV}$).

**Hard Kinematic Constraint:**  
$$2 m_\phi = 2038.92\text{ MeV} > M_{f_0(1710)} = 1733^{+8}_{-7}\text{ MeV} \quad (\text{deficit } \Delta M = -305.92\text{ MeV} \approx -2.0\,\Gamma_{f_0(1710)}).$$
On-shell $f_0(1710) \to \phi\phi$ is kinematically **strictly forbidden** and is programmatically blocked by an explicit guardrail in [`run_channel_b.py`](file:///home/antigravity/phys_2026_001/channel_b/run_channel_b.py).

For any kinematically open $0^{++}(M_X) \to V_1(p_1, m_1) V_2(p_2, m_2)$ decay ($M_X > m_1 + m_2$), the rest-frame kinematics are:
$$E_1 = \frac{M_X^2 + m_1^2 - m_2^2}{2 M_X}, \qquad E_2 = \frac{M_X^2 + m_2^2 - m_1^2}{2 M_X}, \qquad p = \frac{\lambda^{1/2}(M_X^2, m_1^2, m_2^2)}{2 M_X},$$
and the universal dimensionless relativistic boost factor is:
$$\kappa \equiv \frac{p_1 \cdot p_2}{m_1 m_2} = \frac{M_X^2 - m_1^2 - m_2^2}{2 m_1 m_2} \ge 1, \qquad \kappa^2 - 1 = \frac{M_X^2 p^2}{m_1^2 m_2^2}.$$
In the equal-mass case ($m_1 = m_2 = m_V$), $\kappa = \frac{M_X^2 - 2 m_V^2}{2 m_V^2} = 2\gamma^2 - 1$ where $\gamma = M_X / (2 m_V)$.

| Channel | Status | Threshold (MeV) | Nominal $M_X$ (MeV) | $p$ (MeV) | $\kappa$ | $1/\kappa$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| $f_0(1710) \to \omega\omega$ | Primary on-shell | $1565.32$ | $1733^{+8}_{-7}$ | $371.8$ | $1.4514$ | $0.6890$ |
| $f_0(2100) \to \phi\phi$ (PDG 2025) | Primary on-shell | $2038.92$ | $2095^{+17}_{-19}$ | $240.7$ | $1.1115$ | $0.8997$ |
| $f_0(2100) \to \phi\phi$ (`1602.01523`) | Sensitivity check | $2038.92$ | $2101$ | $253.5$ | $1.1236$ | $0.8900$ |
| $f_0(2100) \to \phi\phi$ (`2103.09680`) | Sensitivity check | $2038.92$ | $2075 \pm 20$ | $192.6$ | $1.0714$ | $0.9334$ |
| $f_0(1710) \to \omega\phi$ | Near-threshold BW upper tail | $1802.12$ | $M \in [1802, 2100]$ | tail | $\kappa_{\rm eff} = 1.272$ | — |
| $f_0(1710) \to K^*\bar{K}^*$ | Finite-width smeared tail | $\approx 1787.2$ | double-$K^*$ BW | tail | $\kappa_{\rm eff} = 1.287$ | — |
| $f_0(2100) \to \omega\omega$ | Cross-flavor lever arm | $1565.32$ | $2095^{+17}_{-19}$ | $696.2$ | $2.5825$ | $0.3872$ |

---

## 2. Covariant Amplitude, Helicity Basis, and Exact Reciprocal Duality

### 2.1 General Covariant Amplitude and Helicity Projections

For a parity-conserving scalar decay $0^{++}(P) \to V_1(p_1, \varepsilon_1) V_2(p_2, \varepsilon_2)$ with $P = p_1 + p_2$ and on-shell transversality $p_i \cdot \varepsilon_i^* = 0$, there are exactly two independent Lorentz-invariant form factors $(g_S, g_D)$:
$$\mathcal{M}(0^{++} \to V_1 V_2) = g_S\, (\varepsilon_1^* \cdot \varepsilon_2^*) + \frac{g_D}{M_X^2} (\varepsilon_1^* \cdot p_2)(\varepsilon_2^* \cdot p_1).$$
(The pseudoscalar $i c\,\epsilon^{\mu\nu\alpha\beta} \varepsilon_{1\mu}^* \varepsilon_{2\nu}^* p_{1\alpha} p_{2\beta}$ term violates parity for $0^{++}$ and vanishes identically.)

Using metric $g_{\mu\nu} = \mathrm{diag}(+1,-1,-1,-1)$, we choose $V_1$ along $+\hat{z}$ and $V_2$ along $-\hat{z}$ in the $X$ rest frame:
$$p_1 = (E_1, 0, 0, +p), \qquad p_2 = (E_2, 0, 0, -p),$$
$$\varepsilon_1(0) = \left(\frac{p}{m_1}, 0, 0, \frac{E_1}{m_1}\right), \qquad \varepsilon_1(\pm 1) = \frac{1}{\sqrt{2}}(0, \mp 1, -i, 0).$$
Obtaining $V_2$'s polarization vectors by the pure rotation $R_y(\pi)$ (mapping $(t,x,y,z) \mapsto (t,-x,y,-z)$, **without** the extra Jacob–Wick particle-2 factor $(-1)^{s_2-\lambda_2}$):
$$\varepsilon_2(0) = \left(\frac{p}{m_2}, 0, 0, -\frac{E_2}{m_2}\right), \qquad \varepsilon_2(\pm 1) = \frac{1}{\sqrt{2}}(0, \pm 1, -i, 0).$$

**Basis Convention Note (Crucial for Magic $M_2$ and Azimuthal Sign):**  
In this pure-$R_y(\pi)$ helicity basis, the isotropic $L=0, S=0$ spin singlet is symmetric with all positive coefficients:
$$|L=0, S=0\rangle = \frac{1}{\sqrt{3}}\left(|+1,+1\rangle + |0,0\rangle + |-1,-1\rangle\right),$$
which is a canonical two-qutrit Weyl–Heisenberg stabilizer state ($M_2 = 0$). In the alternative Jacob–Wick convention (used in `2412.13455`, where $|\lambda_2\rangle_{\rm JW} = (-1)^{1-\lambda_2}|\lambda_2\rangle_{\rm rot}$), $\varepsilon_2^{\rm JW}(0) = -\varepsilon_2(0)$ flips the sign of $H_{00} \to F_{00} = -H_{00}$ (shifting $\delta \to \delta + \pi$). Because the decay vertex also flips $\vec{\varepsilon}_2^{\rm JW}(0)\cdot\hat{n}_2 = -\vec{\varepsilon}_2(0)\cdot\hat{n}_2$, **every physical angular distribution $W(\theta_1,\theta_2,\chi)$ is 100% convention-invariant**. However, since $\mathrm{diag}(1,-1,1)$ is **not** a qutrit Clifford gate, we fix the pure-$R_y(\pi)$ computational basis throughout so that the threshold $S$-wave singlet has $\delta = 0$ and $M_2 = 0$.

Direct contraction of the four-vectors yields the exact helicity amplitudes for arbitrary unequal masses $(m_1, m_2)$:
$$\varepsilon_1^*(\pm 1) \cdot \varepsilon_2^*(\pm 1) = +1, \qquad \varepsilon_1^*(0) \cdot \varepsilon_2^*(0) = \frac{E_1 E_2 + p^2}{m_1 m_2} = \frac{p_1 \cdot p_2}{m_1 m_2} = \kappa,$$
$$\varepsilon_1^*(\pm 1) \cdot p_2 = \varepsilon_2^*(\pm 1) \cdot p_1 = 0, \qquad (\varepsilon_1^*(0) \cdot p_2)(\varepsilon_2^*(0) \cdot p_1) = \frac{p(E_1+E_2)}{m_1}\frac{p(E_1+E_2)}{m_2} = \frac{M_X^2 p^2}{m_1 m_2}.$$
Hence, for any $0^{++} \to V_1 V_2$ transition:
$$H_{++} = H_{--} = g_S, \qquad H_{00} = \kappa\, g_S + \frac{p^2}{m_1 m_2}\, g_D = \kappa\, g_S + \frac{m_1 m_2 (\kappa^2 - 1)}{M_X^2}\, g_D,$$
and the complex helicity ratio $z \equiv H_{00}/H_{++}$ is:
$$z \equiv \frac{H_{00}}{H_{++}} = \kappa + \frac{p^2}{m_1 m_2} \frac{g_D}{g_S}, \qquad f_L = \frac{|z|^2}{|z|^2 + 2}, \qquad \delta = \arg(z) \in (-\pi, \pi].$$

### 2.2 Exact $L$-$S$ Partial-Wave Recoupling

Projecting onto the two parity-allowed partial waves $(L=0, S=0)$ and $(L=2, S=2)$ via Jacob–Wick recoupling (verified symbolically in SymPy) in the pure-$R_y(\pi)$ basis gives:
$$\begin{pmatrix} H_{00} \\ H_{++} \end{pmatrix} = \begin{pmatrix} \frac{1}{\sqrt{3}} & -\frac{2}{\sqrt{6}} \\ \frac{1}{\sqrt{3}} & \frac{1}{\sqrt{6}} \end{pmatrix} \begin{pmatrix} A_S \\ A_D \end{pmatrix}, \qquad \frac{A_D}{A_S} = \frac{\sqrt{2}(H_{++} - H_{00})}{H_{00} + 2 H_{++}} = \frac{\sqrt{2}(1 - z)}{z + 2}.$$
At kinematic threshold ($p \to 0$, $\kappa \to 1$), $z \to 1$ for any finite $g_D/g_S$, enforcing $A_D/A_S \to 0$ and $f_L \to 1/3$ (universal $S$-wave threshold theorem).

### 2.3 Two Zero-Parameter Reciprocal Benchmarks

1. **Pure Scalar Glueball Field-Strength Operator** $\mathcal{L}_G = \frac{g_G}{4} G V_{1,\mu\nu} V_2^{\mu\nu}$:
   $$\mathcal{M}_G = c_G \left[(p_1 \cdot p_2)(\varepsilon_1^* \cdot \varepsilon_2^*) - (\varepsilon_1^* \cdot p_2)(\varepsilon_2^* \cdot p_1)\right] \implies \frac{g_D}{g_S} = -\frac{M_X^2}{p_1 \cdot p_2}.$$
   Using $(p_1\cdot p_2)^2 - M_X^2 p^2 = m_1^2 m_2^2$:
   $$H_{++}^{(G)} = c_G (p_1 \cdot p_2), \qquad H_{00}^{(G)} = c_G m_1 m_2 \implies \frac{H_{00}^{(G)}}{H_{++}^{(G)}} = \frac{1}{\kappa} = \frac{2 m_1 m_2}{M_X^2 - m_1^2 - m_2^2}, \qquad f_L^{(G)} = \frac{1}{1 + 2\kappa^2}.$$
   In the equal-mass case, $|H_{00}/H_{++}| = \frac{2 m_V^2}{M_X^2 - 2 m_V^2}$. As $M_X \gg 2 m_V$ ($\kappa \to \infty$), $f_L^{(G)} \to 0$, $|\psi\rangle \to \frac{1}{\sqrt{2}}(|++\rangle + |--\rangle)$ (transverse Bell state), so $S(\rho_V) \to \ln 2$ and $\mathcal{N} \to 1/2$.

2. **Vector-Molecule Non-Derivative Contact Operator** $\mathcal{L}_{\rm mol} = g_S\, X V_{1,\mu} V_2^\mu$:
   $$g_D = 0 \implies \frac{H_{00}^{(\rm mol)}}{H_{++}^{(\rm mol)}} = \kappa = \frac{M_X^2 - m_1^2 - m_2^2}{2 m_1 m_2}, \qquad f_L^{(\rm mol)} = \frac{\kappa^2}{\kappa^2 + 2}.$$
   In the equal-mass case, $|H_{00}/H_{++}| = \frac{M_X^2 - 2 m_V^2}{2 m_V^2}$ — the **exact reciprocal** of the glueball operator! As $M_X \gg 2 m_V$ ($\kappa \to \infty$), $f_L^{(\rm mol)} \to 1$, $|\psi\rangle \to |00\rangle$ (separable longitudinal product state), so $S(\rho_V) \to 0$ and $\mathcal{N} \to 0$.

---

## 3. Exact Non-Redundancy, Phase-Blindness, Cubic Mirror Degeneracy, and Magic Theorems

For a single pure $0^{++} \to V_1 V_2$ resonance, factoring out the unobservable global phase of $H_{00}$ leaves the normalized $3 \otimes 3$ bipartite pure state:
$$|\psi(f_L, \delta)\rangle = \sqrt{f_L}\,|0,0\rangle + \sqrt{\frac{1 - f_L}{2}}\, e^{-i\delta}\left(|+1,+1\rangle + |-1,-1\rangle\right), \qquad \rho = |\psi\rangle\langle\psi|.$$

### Theorem 1 (Exact Non-Redundancy & Phase-Blindness of LU-Invariant Observables)

Define the local diagonal unitary $U_A(\delta) = \mathrm{diag}(e^{+i\delta}, 1, e^{+i\delta}) \in U(3)$ acting in the $\{|+1\rangle, |0\rangle, |-1\rangle\}$ basis on $V_1$. Then:
$$(U_A(\delta) \otimes I_3)\, |\psi(f_L, \delta)\rangle = \sqrt{f_L}\,|0,0\rangle + \sqrt{\frac{1 - f_L}{2}}\left(|+1,+1\rangle + |-1,-1\rangle\right) = |\psi(f_L, 0)\rangle.$$
Therefore $|\psi(f_L, \delta)\rangle$ and $|\psi(f_L, 0)\rangle$ are **locally unitarily equivalent**. Consequently, **every** local-unitary-invariant functional $\mathcal{F}(\rho) = \mathcal{F}((U_A \otimes U_B)\rho(U_A \otimes U_B)^\dagger)$ satisfies:
1. **Complete Phase-Blindness:** $\dfrac{\partial \mathcal{F}}{\partial \delta} \equiv 0$.
2. **Exact 1D Collapse:** $\mathcal{F}$ depends exclusively on the Schmidt eigenvalues $\left\{f_L, \frac{1-f_L}{2}, \frac{1-f_L}{2}\right\}$, i.e. a single real parameter $f_L \in [0,1]$.

Closed-form expressions for the standard LU-invariant entanglement measures:
- **Von Neumann Entanglement Entropy (nats):**
  $$S(\rho_V) = -f_L \ln f_L - (1 - f_L) \ln\!\left(\frac{1 - f_L}{2}\right), \qquad S(0) = \ln 2, \quad S\!\left(\tfrac{1}{3}\right) = \ln 3, \quad S(1) = 0.$$
- **Negativity:**
  $$\mathcal{N}(\rho) = \frac{\|\rho^{T_A}\|_1 - 1}{2} = \frac{1 - f_L}{2} + \sqrt{2 f_L (1 - f_L)}, \qquad \mathcal{N}(0) = \frac{1}{2}, \quad \mathcal{N}\!\left(\tfrac{1}{3}\right) = 1, \quad \mathcal{N}(1) = 0.$$
- **Two-Qutrit Concurrence (`2412.13455`):**
  $$\mathcal{C}_3(\rho) = \sqrt{2(1 - \mathrm{Tr}\,\rho_V^2)} = \sqrt{1 + 2 f_L - 3 f_L^2}, \qquad \mathcal{C}_3(0) = 1, \quad \mathcal{C}_3\!\left(\tfrac{1}{3}\right) = \frac{2}{\sqrt{3}}, \quad \mathcal{C}_3(1) = 0.$$

All three are **non-monotonic** on $[0,1]$, strictly increasing on $[0, 1/3]$ and strictly decreasing on $[1/3, 1]$, with zero independent discriminating dimension beyond $f_L$.

### Theorem 2 (Near-Threshold Cubic Mirror Degeneracy of Dim I)

Write $\kappa = 1 + \epsilon$ ($\epsilon \ll 1$ near threshold). The two reciprocal benchmarks expand as:
$$f_L^{(G)}(\kappa) = \frac{1}{1 + 2(1+\epsilon)^2} = \frac{1}{3} - \frac{4}{9}\epsilon + \frac{10}{27}\epsilon^2 + \mathcal{O}(\epsilon^3), \qquad f_L^{(\rm mol)}(\kappa) = \frac{(1+\epsilon)^2}{(1+\epsilon)^2 + 2} = \frac{1}{3} + \frac{4}{9}\epsilon - \frac{2}{27}\epsilon^2 + \mathcal{O}(\epsilon^3).$$
They lie **symmetrically on opposite sides** of the flat maximum $f_L = 1/3$, where the exact Taylor expansions are $\mathcal{N}(1/3 + \Delta) = 1 - \frac{27}{16}\Delta^2 + \frac{81}{64}\Delta^3 + \mathcal{O}(\Delta^4)$ and $S(1/3 + \Delta) = \ln 3 - \frac{9}{4}\Delta^2 + \frac{9}{8}\Delta^3 + \mathcal{O}(\Delta^4)$. Substituting $\Delta = \mp \frac{4}{9}\epsilon + \mathcal{O}(\epsilon^2)$ cancels **both** the $\mathcal{O}(\epsilon)$ and $\mathcal{O}(\epsilon^2)$ terms:
$$\mathcal{N}\!\left(f_L^{(G)}\right) - \mathcal{N}\!\left(f_L^{(\rm mol)}\right) = \frac{2}{9}\epsilon^3 + \mathcal{O}(\epsilon^4), \qquad S\!\left(f_L^{(G)}\right) - S\!\left(f_L^{(\rm mol)}\right) = \frac{32}{81}\epsilon^3 + \mathcal{O}(\epsilon^4).$$
**Physical Consequence:** Near threshold at $f_0(2100) \to \phi\phi$ ($\kappa = 1.1115$, $\epsilon = 0.1115$), the cubic cancellation makes $\Delta\mathcal{N} = 0.0002$ ($0.9964$ vs $0.9962$ for contact) completely unresolvable. At $f_0(1710) \to \omega\omega$ ($\epsilon = 0.4514$), the small-$\epsilon$ asymptotic series is no longer strictly converged, yet the reciprocal symmetry across $f_L = 1/3$ still compresses the contact-limit gap to $\Delta\mathcal{N} = 0.0105$ ($\mathcal{N}_{\rm gb} = 0.9609$ vs $\mathcal{N}_{\rm mol} = 0.9504$ despite $\Delta f_L = 0.321$), and the near-exact coincidence $0.9609$ vs $0.9610$ in the full $H_{B2}$ benchmark is further aided by the $t$-channel loop shift of $f_L$ from $0.5130$ to $0.4921$.

### Theorem 3 (3D CGLMP Bell Operator $I_3$: Fixed-Basis vs Full $SU(3) \otimes SU(3)$ Maximization)

Constructing the exact Collins–Gisin–Linden–Massar–Popescu operator $\mathcal{B}_{\rm CGLMP}$ (PRL 88, 040404 (2002); $\alpha_1=0, \alpha_2=1/2, \beta_1=1/4, \beta_2=-1/4$; classical bound $I_3 \le 2$), its $3\times 3$ block in the correlated helicity subspace $\mathrm{span}\{|+1,+1\rangle, |0,0\rangle, |-1,-1\rangle\}$ is:
$$B_{\rm corr} = \begin{pmatrix} 0 & \frac{2}{\sqrt{3}} & 2 \\ \frac{2}{\sqrt{3}} & 0 & \frac{2}{\sqrt{3}} \\ 2 & \frac{2}{\sqrt{3}} & 0 \end{pmatrix}.$$
1. **Fixed Physical Helicity Basis $I_3^{\rm fixed}(f_L, \delta) = \mathrm{Tr}(\rho\,\mathcal{B}_{\rm CGLMP})$:**
   $$I_3^{\rm fixed}(f_L, \delta) = 2(1 - f_L) + 4\sqrt{\frac{2}{3}\, f_L(1 - f_L)}\,\cos\delta.$$
   Crucially, $I_3^{\rm fixed}$ **breaks both degeneracies**: (i) it is directly sensitive to $\cos\delta$, and (ii) because its maximum $1 + \sqrt{11/3} \approx 2.9149$ sits at $f_L^{\star} = \frac{14 - 2\sqrt{33}}{22 - 2\sqrt{33}} \approx 0.2391 \ne 1/3$, its slope at $f_L = 1/3$ is **non-zero** ($\left.\partial I_3^{\rm fixed}/\partial f_L\right|_{1/3,0} = -2 + \frac{2}{\sqrt{3}} \approx -0.8453$), giving **first-order $\mathcal{O}(\kappa - 1)$ sensitivity** between glueball and molecule!
2. **Local-Unitary Optimal $I_3^{\max}(f_L) = \max_{U_A, U_B \in SU(3)} \mathrm{Tr}(\rho (U_A \otimes U_B)^\dagger \mathcal{B}_{\rm CGLMP} (U_A \otimes U_B))$:**
   Phase-blind by Theorem 1, and **strictly exceeds** Schmidt-basis permutations whenever $f_L \notin \{0.2391, 1/3\}$ because $\mathcal{B}_{\rm CGLMP}$ contains non-zero off-diagonal blocks outside $\mathrm{span}\{|++\rangle, |00\rangle, |--\rangle\}$: e.g., for the transverse Bell state ($f_L = 0$), permutation gives $2.0000$ while full $SU(3)\otimes SU(3)$ optimization yields $I_3^{\max}(0) = 2.2962 > 2$; for $f_L = 0.85$, permutation gives $1.7663 < 2$ while full $SU(3)\otimes SU(3)$ yields $2.2915 > 2$; for separable $|00\rangle$ ($f_L = 1$), $I_3^{\max}(1) = 1.4738 < 2$.

### Theorem 4 (Exact Closed-Form Two-Qutrit Weyl–Heisenberg Magic $M_2(f_L, \delta)$)

For the bipartite Weyl–Heisenberg group $\mathcal{G}_3^{\otimes 2} = \{X^{r_1} Z^{s_1} \otimes X^{r_2} Z^{s_2}\}$ ($\omega = e^{2\pi i/3}$, $|\mathcal{G}_3^{\otimes 2}| = 81$) with the standard mixed-state normalized Leone–Oliviero–Hamma (PRL 128, 050402 (2022)) Stabilizer Rényi Entropy implemented in [`common/qi_observables.py`](file:///home/antigravity/phys_2026_001/common/qi_observables.py):
$$M_2(\rho) = -\ln\!\left(\frac{\sum_{P \in \mathcal{G}_3^{\otimes 2}} |\mathrm{Tr}(\rho P)|^4}{d\,\mathrm{Tr}(\rho^2)}\right) = -\ln\!\left(\frac{\sum_{P} |\mathrm{Tr}(\rho P)|^4}{\sum_{P} |\mathrm{Tr}(\rho P)|^2}\right) \ge 0 \qquad (d = 9).$$
*(Normalization Transparency Note: Using $d\,\mathrm{Tr}(\rho^2)$ in the denominator guarantees $M_2(\rho) \ge 0$ and $M_2(I_d/d) = 0$ for mixed states; an alternative expression writing $d\,\mathrm{Tr}(\rho^2)^2$ differs by $-S_2(\rho) = +\ln\mathrm{Tr}(\rho^2) \le 0$, giving $-\ln d < 0$ on $I_d/d$, while for all pure states $\mathrm{Tr}(\rho^2) = 1$ both expressions are identically $-\ln(\Sigma_4/9)$.)*
For $|\psi(f_L, \delta)\rangle = \sum_{k=0}^2 c_k |k,k\rangle$, $\langle \psi | X^{r_1} Z^{s_1} \otimes X^{r_2} Z^{s_2} | \psi \rangle$ vanishes unless $r_1 = r_2 \equiv r$, and depends only on $s \equiv s_1 + s_2 \pmod 3$ (multiplicity 3 each):
$$\Sigma_4 = 3 \sum_{r=0}^2 \sum_{s=0}^2 \left|\sum_{k=0}^2 c_{k+r}^* c_k\,\omega^{sk}\right|^4 = 3 + \frac{3}{8}(3f_L - 1)^4 + 6 \sum_{m=0}^2 \left(\frac{1-f_L}{2} + \sqrt{2f_L(1-f_L)}\cos\!\left(\delta + \frac{2\pi m}{3}\right)\right)^4.$$
Evaluating the cube-root-of-unity trigonometric sums ($\sum_m \cos^3(\delta + 2\pi m/3) = \frac{3}{4}\cos(3\delta)$) yields the **exact closed-form expression** (verified numerically to $< 10^{-12}$ against `common/qi_observables.stabilizer_renyi_entropy_M2` for all helicity orderings):
$$M_2(f_L, \delta) = -\ln\!\left[\frac{1}{2}\left(7 f_L^4 - 4 f_L^3 - 6 f_L^2 + 4 f_L + 1\right) + 2\sqrt{2}\, f_L^{3/2}(1 - f_L)^{5/2} \cos(3\delta)\right].$$

**Key Non-Clifford Physics:**
- **Permutation-invariant** under all 6 orderings of $\{|+1\rangle, |0\rangle, |-1\rangle\}$ (since $\mathcal{S}_3 \subset \mathcal{C}_3$).
- **Directly phase-sensitive via $\cos(3\delta)$!** Unlike $d=2$ qubits, the diagonal phase flip $\mathrm{diag}(1, -1, 1)$ is **not** a qutrit Clifford gate (diagonal $\mathcal{C}_3$ phases are cube roots of unity $\omega^k$, not $-1$). Hence at $f_L = 1/3$:
  - $\delta = 0$ (constructive $S$-wave singlet): $M_2(1/3, 0) = 0$ (exact stabilizer state),
  - $\delta = \pi$ (destructive sign flip, e.g. $D$-wave or tetraquark interference): $M_2(1/3, \pi) = \ln(81/49) \approx 0.5026\text{ nats}$!
- At $f_L = 0$ (transverse Bell state embedded in $3\otimes 3$), $M_2(0, \delta) = \ln 2 \approx 0.6931$ (non-stabilizer in $d=3$); at $f_L = 1$ ($|00\rangle$), $M_2(1, \delta) = 0$.

---

## 4. The Four Orthogonal Quantum Information Dimensions

| Dimension | Observables | Functional Dependence | Unique Structural / Physical Information |
| :--- | :--- | :--- | :--- |
| **Dim I** | Negativity $\mathcal{N}(\rho)$, Entropy $S(\rho_V)$ | 1D function of $f_L$ (phase-blind) | Global entanglement magnitude; subject to $\mathcal{O}((\kappa-1)^3)$ mirror degeneracy across $f_L=1/3$. |
| **Dim II** | CGLMP $I_3^{\rm fixed}(f_L, \delta)$ & $I_3^{\max}(f_L)$ | Asymmetric around $f_L=1/3$ ($I_3^{\rm fixed}$ linear in $\cos\delta$) | Genuine 3D Bell nonlocality ($I_3 > 2$); breaks Dim I mirror degeneracy at $\mathcal{O}(\kappa-1)$! |
| **Dim III** | Azimuthal witness $W_{\cos\chi}$, $\langle\cos 2\chi\rangle$, and Weyl–Heisenberg Magic $M_2(f_L, \delta)$ | Direct sensitivity to $\cos\delta$ and $\cos(3\delta)$ | Phase-sensitive interference ($W_{\cos\chi}$) & non-Clifford qutrit resource ($M_2$ jumps at $\delta=\pi$). |
| **Dim IV** | Cross-flavor scaling $\Delta\mathcal{N}_f$, $\Delta f_{L,f}$ & Background purity $\mathrm{Tr}(\rho^2)$ | Flavor/mass dependence ($\omega\omega, \phi\phi, \omega\phi, K^*\bar{K}^*$) + $p_{\rm sig}$ | Breaks single-channel parameter degeneracy via flavor boost $\kappa_f$; diagnoses incoherent/overlapping $0^{-+}, 2^{++}$ contamination. |

---

## 5. Exact Angular Tomography Map, Odd-Rank $T^1_M$ Blind Spot, and Parity Closure

### 5.1 Unified $V \to PP$ and $V \to 3\pi$ 3D Angular Distribution

In $0^{++} \to V_1 V_2$ followed by secondary strong decays:
- For $V \to PP$ ($\phi \to K^+ K^-$, $K^* \to K\pi$): the analyzer unit vector $\hat{n}_i$ is one pseudoscalar momentum in the $V_i$ rest frame, with decay amplitude $\propto \vec{\varepsilon}_i(\lambda_i)\cdot\hat{n}_i$.
- For $V \to 3\pi$ ($\omega \to \pi^+\pi^-\pi^0$): the Lorentz-invariant decay amplitude $\mathcal{M}(\omega \to 3\pi) \propto \epsilon_{\mu\nu\rho\sigma}\varepsilon_\omega^\mu p_{\pi^+}^\nu p_{\pi^-}^\rho p_{\pi^0}^\sigma = m_\omega\,\vec{\varepsilon}_\omega\cdot(\vec{p}_{\pi^+}\times\vec{p}_{\pi^-})$ implies that the **unit normal to the $3\pi$ Dalitz plane** $\hat{n}_\omega = (\vec{p}_{\pi^+}\times\vec{p}_{\pi^-})/|\vec{p}_{\pi^+}\times\vec{p}_{\pi^-}|$ has the **exact same** $P$-wave vector analyzing tensor (analyzing power $\alpha = +1$, purely rank-0 and rank-2) as $V \to PP$!

Let $\theta_1$ ($\theta_2$) be the polar angle of $\hat{n}_1$ ($\hat{n}_2$) relative to $\vec{p}_1$ ($\vec{p}_2$) in the $V_1$ ($V_2$) rest frame, and $\chi \equiv \phi_1 - \phi_2 \in [0, 2\pi)$ be the acoplanarity angle between the two decay planes around $\hat{p}_1$. Summing $\mathcal{A} = \sum_\lambda H_{\lambda\lambda} (\vec{\varepsilon}_1(\lambda)\cdot\hat{n}_1)(\vec{\varepsilon}_2(\lambda)\cdot\hat{n}_2)$ yields:
$$\mathcal{A}(\theta_1, \theta_2, \chi) = H_{00} \cos\theta_1 \cos\theta_2 - H_{++} \sin\theta_1 \sin\theta_2 \cos\chi.$$
Squaring and normalizing over $d\cos\theta_1\,d\cos\theta_2\,d\chi$ (normalization integral $\frac{8\pi}{9}(|H_{00}|^2 + 2|H_{++}|^2)$) gives the exact normalized 3D PDF (matching `2412.13455` Eq. (191)/(243) identically upon $F_{00} = -H_{00}$):
$$W(\theta_1, \theta_2, \chi;\, f_L, c_\delta) = \frac{9}{8\pi}\!\left[f_L \cos^2\theta_1 \cos^2\theta_2 + \frac{1 - f_L}{4} \sin^2\theta_1 \sin^2\theta_2 (1 + \cos 2\chi) - \frac{1}{4}\sqrt{2 f_L (1 - f_L)}\, c_\delta \sin 2\theta_1 \sin 2\theta_2 \cos\chi\right],$$
where $c_\delta \equiv \cos\delta$. (For $V \to \ell^+\ell^-$ with unpolarized leptons, the analyzing power flips from $+1$ to $-1/2$, reducing sensitivity by $4\times$ in the interference term per `2412.13455` Eq. (227).)

### 5.2 Method-of-Moments Reconstruction & Critical Zero-Average Warning

Integrating $W(\theta_1, \theta_2, \chi)$ directly yields:
1. **Unweighted azimuthal averages vanish identically:**
   $$\langle \cos\chi \rangle \equiv 0 \quad (\text{since } \sin 2\theta_i \text{ is odd in } \cos\theta_i), \qquad \langle \sin\chi \rangle \equiv 0 \quad (\text{by parity } \chi \to -\chi).$$
   Thus extracting $\cos\delta$ **requires** polar-weighted azimuthal witnesses!
2. **Exact Tomographic Map $(W) \mapsto (f_L, \cos\delta, p_{\rm sig})$:**
   $$\langle P_2(\cos\theta_1) \rangle = \langle P_2(\cos\theta_2) \rangle = p_{\rm sig}\,\frac{3 f_L - 1}{5}, \qquad \langle \cos 2\chi \rangle = p_{\rm sig}\,\frac{1 - f_L}{2},$$
   $$W_{\cos\chi} \equiv \langle \sin 2\theta_1 \sin 2\theta_2 \cos\chi \rangle = -p_{\rm sig}\,\frac{8}{25}\sqrt{2 f_L(1 - f_L)}\,\cos\delta,$$
   $$W_{\rm quad} \equiv \langle \mathrm{sgn}(\cos\theta_1 \cos\theta_2) \cos\chi \rangle = -p_{\rm sig}\,\sqrt{\frac{f_L(1-f_L)}{2}}\,\cos\delta.$$
   Note that comparing $\langle P_2(\cos\theta_1)\rangle$ with $\langle \cos 2\chi \rangle$ simultaneously measures BOTH $f_L$ and the isotropic-background signal purity $p_{\rm sig}$ (and separates $0^{++}$ with $\langle\cos 2\chi\rangle = +\frac{1-f_L}{2} \ge 0$ from $0^{-+}$ pseudoscalars like $\eta(2100)$ with $\langle\cos 2\chi\rangle = -\frac{1}{2}$!).

### 5.3 Exact Spherical-Tensor Decomposition, Odd-Rank $T^1_M$ Blind Spot, and Parity Closure

Expanding $\rho = \frac{1}{9}\sum_{L_1,M_1,L_2,M_2} \langle T^{L_1}_{M_1} \otimes T^{L_2}_{M_2} \rangle (T^{L_1}_{M_1} \otimes T^{L_2}_{M_2})^\dagger$ in the orthonormal spin-1 irreducible spherical tensors ($\mathrm{Tr}[T^L_M (T^{L'}_{M'})^\dagger] = 3\delta_{LL'}\delta_{MM'}$) yields **exactly 15 non-zero multipole moments** (verified symbolically in SymPy):

| Multipole $(L_1, M_1) \otimes (L_2, M_2)$ | Exact Expectation Value | Strong-Decay ($V\to PP/3\pi$) Visibility |
| :--- | :--- | :---: |
| $(0,0)\otimes(0,0)$ | $1$ | Visible (even–even) |
| $(0,0)\otimes(2,0),\; (2,0)\otimes(0,0)$ | $\frac{1 - 3 f_L}{\sqrt{2}}$ | Visible (even–even) |
| $(2,0)\otimes(2,0)$ | $\frac{1 + 3 f_L}{2}$ | Visible (even–even) |
| $(2,\pm 1)\otimes(2,\pm 1)$ | $\frac{3}{\sqrt{2}}\sqrt{f_L(1-f_L)}\,\cos\delta$ | Visible (even–even) |
| $(2,\pm 2)\otimes(2,\pm 2)$ | $\frac{3}{2}(1 - f_L)$ | Visible (even–even) |
| $(1,0)\otimes(1,0)$ | $\frac{3}{2}(1 - f_L)$ | **Blind spot** (odd–odd $T^1$) |
| $(1,\pm 1)\otimes(1,\pm 1)$ | $\frac{3}{\sqrt{2}}\sqrt{f_L(1-f_L)}\,\cos\delta$ | **Blind spot** (odd–odd $T^1$) |
| $(1,\pm 1)\otimes(2,\pm 1),\; (2,\pm 1)\otimes(1,\pm 1)$ | $\pm i\,\frac{3}{\sqrt{2}}\sqrt{f_L(1-f_L)}\,\sin\delta$ | **Blind spot** (odd–even $T^1\otimes T^2$) |

**Exact Parity Closure Theorem:**  
Because parity-conserving $V \to PP$ and $V \to 3\pi$ decays have zero analyzing power for the vector polarization $T^1_M$, all 7 odd-rank components — and in particular $\sin\delta$, which resides **exclusively** in $\langle T^1_{\pm 1}\otimes T^2_{\pm 1}\rangle$ and $\langle T^2_{\pm 1}\otimes T^1_{\pm 1}\rangle$ — are directly invisible. However, for a pure $0^{++} \to VV$ state:
1. The 8 visible even–even moments over-determine $(f_L, \cos\delta)$ (5 non-trivial visible moments for 2 real unknowns, leaving 3 purity/$0^{++}$ self-consistency checks).
2. Exact rank-1 purity + parity closure then fixes $|\sin\delta| = \sqrt{1 - \cos^2\delta}$, reconstructing all 7 blind-spot $T^1$ moments up to the discrete complex-conjugation symmetry $\delta \leftrightarrow -\delta$ ($\rho \leftrightarrow \rho^*$).
3. **Every Channel B QI observable** — $\mathcal{N}, S, I_3^{\max}, I_3^{\rm fixed}, W_{\cos\chi},$ AND $M_2(f_L, \delta)$ (which depends on $\cos 3\delta$, even in $\delta$!) — is **100% invariant under $\delta \to -\delta$**, so the $T^1_M$ blind spot introduces **zero ambiguity** for a pure $0^{++}$ state! (Direct extraction of $\mathrm{sgn}(\sin\delta)$ requires either $0^{++}$–$0^{-+}$ interference generating a $T$-odd $\sin\chi$ asymmetry in $J/\psi \to \gamma VV$, or spin-resolved weak/leptonic decays.)

### 5.4 Exact 3D Unbinned Fisher Information Matrix ($N_{\rm eff}$)

The Cramér–Rao covariance lower bound for unbinned maximum-likelihood estimation of $\boldsymbol{\theta} = (f_L, c_\delta)$ from $N_{\rm eff}$ events with isotropic background dilution $(1-p_{\rm sig})$ is $\mathbf{\Sigma} = \mathbf{F}^{-1}/N_{\rm eff}$, where:
$$F_{ab}(f_L, c_\delta; p_{\rm sig}) = \int_{-1}^{1} d\cos\theta_1 \int_{-1}^{1} d\cos\theta_2 \int_0^{2\pi} d\chi \, \frac{1}{W} \frac{\partial W}{\partial \theta_a} \frac{\partial W}{\partial \theta_b}.$$
For any derived QI observable $\mathcal{O}(f_L, c_\delta)$, the per-event variance is $\sigma_{\mathcal{O},1}^2 = (\nabla_{\boldsymbol{\theta}} \mathcal{O})^T \mathbf{F}^{-1} (\nabla_{\boldsymbol{\theta}} \mathcal{O})$, and the required event count for $n_\sigma$-level discrimination between two hypotheses $H_1, H_2$ is $N_{\rm eff} = n_\sigma^2 \bar{\sigma}_{\mathcal{O},1}^2 / (\mathcal{O}_1 - \mathcal{O}_2)^2$ (and $N_{\rm eff}^{\rm joint} = n_\sigma^2 / (\Delta\boldsymbol{\theta}^T \bar{\mathbf{\Sigma}}_1^{-1} \Delta\boldsymbol{\theta})$ in the joint 2D tomography plane).

---

## 6. First-Principles Formulas for the Four Competing Structural Hypotheses ($H_{B1}$–$H_{B4}$)

### 6.1 $H_{B1}$: Pure Scalar Glueball ($G V_{\mu\nu} V^{\mu\nu}$ + Subleading Operator Scan)

Including the leading dimension-5 trace-anomaly / VMD operator $G V_{\mu\nu} V^{\mu\nu}$ plus a subleading VMD-breaking / finite-size mass-term correction $\xi_G m_1 m_2 G V_{1,\mu} V_2^\mu$ and small unitarity rescattering phase $\phi_G$:
$$\frac{H_{00}^{(B1)}}{H_{++}^{(B1)}} = \frac{1 + \xi_G \kappa}{\kappa + \xi_G}\, e^{i\phi_G}, \qquad \xi_G \in [-0.25, +0.25], \quad \phi_G \in [-0.25, +0.25]\text{ rad}, \quad M_X \pm \Delta M_X.$$
At $\xi_G = 0, \phi_G = 0$, this reduces identically to $1/\kappa$; at threshold $\kappa = 1$, it satisfies $H_{00}/H_{++} = e^{i\phi_G}$ identically.

### 6.2 $H_{B2}$: Dynamically Generated Vector-Vector Molecule (Geng & Oset `0812.1199`)

In the hidden-gauge unitary approach (`0812.1199`, $g = M_\rho / (2 f_\pi) = 4.1693$), $f_0(1710)$ is dynamically generated as a $K^*\bar{K}^*$ molecule ($g_{K^*\bar{K}^*} = 7124 + 96i\text{ MeV}$ dominates over $g_{\omega\omega} = -1763+108i$, $g_{\omega\phi} = 3010-210i$, $g_{\phi\phi} = -2493-204i\text{ MeV}$). Because $\omega\omega, \omega\phi, \phi\phi$ have zero direct contact self-interaction (Table V of `0812.1199`), they couple via the $K^*\bar{K}^*$ constituent loop through two mechanisms:
1. **Four-Vector Contact Limit ($V_\mu V^\mu$, Table V):** $g_D = 0 \implies H_{00}/H_{++} = \kappa$.
2. **Covariant $t$-Channel $K^*$-Exchange Yang–Mills Triangle Loop (Table XVIII):**
   Contracting the $S$-wave $X \to K^*(k_1)\bar{K}^*(k_2)$ spin-sum $S^{\alpha\rho} = P_1^{\alpha\lambda} g_{\lambda\tau} P_2^{\tau\rho}$ ($P_i^{\mu\nu} = -g^{\mu\nu} + k_i^\mu k_i^\nu/m_{K^*}^2$) with the exact Yang–Mills 3-vector vertices $V^{\alpha\beta\mu}(k_1, p_1, q)$ and $t$-channel $K^*$ propagator $D_{\mu\nu}(q) = (-g_{\mu\nu} + q_\mu q_\nu/m_{K^*}^2)/(q^2 - m_{K^*}^2)$ ($q = k_1 - p_1$), integrated over $|\vec{k}| \le q_{\max} \in [0.85, 1.05]\text{ GeV}$ with finite $K^*$ width $\Gamma_{K^*} = 50.55\text{ MeV}$:
   $$H_{\lambda\lambda}^{(t)} = \int_{|\vec{k}| \le q_{\max}} \frac{d^3k}{(2\pi)^3} \frac{1}{\omega_k \left[s - (2\omega_k - i\Gamma_{K^*})^2\right]} S^{\alpha\rho} T_{1,\alpha\mu}^{(\lambda)} D^{\mu\nu}(q) T_{2,\rho\nu}^{(\lambda)}.$$
   This produces a **small negative** $g_D/g_S$ correction (shifting $H_{00}/H_{++}$ from $\kappa = 1.451$ down to $1.315$–$1.411$ across $q_{\max} \in [0.85, 1.05]\text{ GeV}$ at $f_0(1710) \to \omega\omega$) and a small calculable absorptive phase $\delta \approx -0.01\text{ to }-0.03\text{ rad}$ (plus coupled-channel pseudoscalar-box unitarity phase $|\phi_{\rm box}| \le 0.20\text{ rad}$). Thus **$H_{B2}$ remains robustly longitudinal ($f_L > 1/3$)** across the entire hidden-gauge scan!

### 6.3 $H_{B3}$: Glueball–$q\bar{q}$ Mixed State (`hep-ph/0607206`, `2103.09680`, and ${}^3P_0$ Model)

Writing $|f_0\rangle = \alpha_N |n\bar{n}\rangle + \alpha_S |s\bar{s}\rangle + \alpha_G |G\rangle$ using the four benchmark mixing matrices from `hep-ph/0607206` (CCL-2006: $(0.32, 0.18, 0.93)$; LW-1999: $(0.413, 0.302, 0.859)$; BP-1998: $(0.287, 0.493, 0.821)$; CZ-2005: $(0.09, 0.93, 0.36)$) and Sarantsev `2103.09680` for $f_0(2100)$:
- **Exact Non-Relativistic ${}^3P_0$ SHO Helicity Ratios** (derived symbolically by two independent methods — Pauli spin trace and explicit Clebsch–Gordan sum — with SHO parameter $\beta_{\rm HO} \in [0.35, 0.45]\text{ GeV}$):
  $$\left(\frac{H_{00}}{H_{++}}\right)_{1^3P_0 \to 1^3S_1 + 1^3S_1} = \frac{3\beta^2 + 2 p^2}{3\beta^2 - 2 p^2}, \qquad \left(\frac{H_{00}}{H_{++}}\right)_{2^3P_0 \to 1^3S_1 + 1^3S_1} = \frac{45\beta^4 + 36\beta^2 p^2 - 4 p^4}{45\beta^4 - 48\beta^2 p^2 + 4 p^4}.$$
  Both satisfy the threshold limit $+1$ as $p \to 0$ and predict **strong longitudinal enhancement** ($f_L \in [0.78, 0.96]$ for pure $1^3P_0 \to \omega\omega$ at $f_0(1710)$).
- **Gap-B Relativistic Matching Uncertainty:** In stark contrast to non-relativistic ${}^3P_0$, a **covariant quark-triangle loop** ($q\bar{q}(0^{++}) \to V_1 V_2$ preserving the vector Ward identity $p_1^\mu \mathcal{M}_{\mu\nu} = 0$) produces the transverse tensor $(p_1\cdot p_2)g_{\mu\nu} - p_{2\mu}p_{1\nu}$, i.e. $H_{00}/H_{++} = 1/\kappa$ (identical to a pure glueball!). Interpolating between these two matching schemes ($\lambda_{\rm rel} \in [0, 1]$) and scanning the unfixed glueball–$q\bar{q}$ strong interference phase $\phi_{Gq} \in [-\pi, \pi]$ (while enforcing a width-calibration cut rejecting $>85\%$ fine-tuned destructive cancellations) quantifies the exact Gap-B theoretical uncertainty of $H_{B3}$.

### 6.4 $H_{B4}$: Compact Diquark–Antidiquark Tetraquark ($[qs][\bar{q}\bar{s}]$)

For the mixed scalar/axial-vector diquark tetraquark $|T(0^{++})\rangle = \cos\theta_{\rm diq}|0_{[qs]} 0_{[\bar{q}\bar{s}]}\rangle + \sin\theta_{\rm diq}|1_{[qs]} 1_{[\bar{q}\bar{s}]}\rangle$, exact Dirac Fierz transformation (verified numerically to machine precision with $4\times 4$ Dirac matrices) yields:
$$J_0 = (q^T C\gamma_5 s)(\bar{q}\gamma_5 C\bar{s}^T) \supset -\frac{1}{4}(\bar{q}\gamma_\mu q)(\bar{s}\gamma^\mu s) + \frac{1}{8}(\bar{q}\sigma_{\mu\nu} q)(\bar{s}\sigma^{\mu\nu} s),$$
$$J_1 = (q^T C\gamma_\mu s)(\bar{q}\gamma^\mu C\bar{s}^T) \supset +\frac{1}{2}(\bar{q}\gamma_\mu q)(\bar{s}\gamma^\mu s) + 0\cdot (\bar{q}\sigma_{\mu\nu} q)(\bar{s}\sigma^{\mu\nu} s).$$
Contracting with $\langle V(p,\varepsilon)|\bar{q}\gamma_\mu q|0\rangle = f_V m_V \varepsilon_\mu^*$ and $\langle V(p,\varepsilon)|\bar{q}\sigma_{\mu\nu} q|0\rangle = i f_V^T (\varepsilon_\mu^* p_\nu - \varepsilon_\nu^* p_\mu)$, defining $r_T \equiv (f_1^T f_2^T)/(f_1 f_2) \in [0.50, 0.70]$ (lattice QCD: $f_V^T/f_V \approx 0.72\text{--}0.80$; NR limit $r_T = 1$), and normalizing the spin-1 diquark by $1/\sqrt{3}$ (matching the exact $9j$ spin-rearrangement ratio $\frac{\sqrt{3}}{2}\cos\theta_{\rm diq} - \frac{1}{2}\sin\theta_{\rm diq}$ at threshold!) gives the exact covariant Dirac–Fierz helicity amplitudes:
$$H_{++}^{(B4)}(\theta_{\rm diq}, r_T) = \frac{\sqrt{3}}{2}\cos\theta_{\rm diq}\,\frac{1 + r_T \kappa}{1 + r_T} - \frac{1}{2}\sin\theta_{\rm diq}, \qquad H_{00}^{(B4)}(\theta_{\rm diq}, r_T) = \frac{\sqrt{3}}{2}\cos\theta_{\rm diq}\,\frac{\kappa + r_T}{1 + r_T} - \frac{1}{2}\sin\theta_{\rm diq}\,\kappa.$$
Notably:
- Pure scalar diquark ($\theta_{\rm diq}=0$): $H_{00}/H_{++} = (\kappa + r_T)/(1 + r_T\kappa)$ ($= 1$ identically in the NR limit $r_T = 1$; $\approx 1.10$ for $r_T = 0.58$ at $f_0(1710)\to\omega\omega$).
- Pure axial-vector diquark ($\theta_{\rm diq}=\pi/2$): $H_{00}/H_{++} = \kappa$, **indistinguishable from the contact vector molecule $H_{B2}$**!
- Near $\theta_{\rm diq} \approx 60^\circ$, $H_{00}$ and $H_{++}$ cross zero at slightly different angles when $\kappa > 1$, flipping $\delta \to \pi$ (where Magic $M_2$ surges via $\cos 3\delta = -1$); imposing a width-calibration cut ($|H_{00}|^2 + 2|H_{++}|^2 \ge 0.15$) removes unphysically fine-tuned cancellations while still leaving a broad band overlapping $H_{B2}$ (and under non-factorizable matching corrections, extending into $H_{B1}$ as well).
