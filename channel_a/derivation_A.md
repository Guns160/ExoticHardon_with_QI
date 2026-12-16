# Channel A Analytical Derivation: $3 \otimes 2$ Spin-Density-Matrix Tomography, Quantum Information Non-Redundancy, and Hadronic Structure Models for $P_{cs}(4338)^0 / P_{cs}(4459)^0 \to J/\psi\,\Lambda$

---

## 1. Kinematics, Jacob–Wick Helicity Formalism, and Exact Parity Signs

Consider the strong two-body decay of a hidden-charm strange pentaquark candidate in its rest frame:
$$X(J^P) \longrightarrow V(s_V^{P_V}) + B(s_B^{P_B}), \qquad P_{cs}(J^P) \longrightarrow J/\psi(1^-) + \Lambda(1/2^+).$$
Let the decay axis $\hat{z}$ point along the $J/\psi$ three-momentum $\vec{p}_3 = (0,0,+p)$ and $\vec{p}_4 = (0,0,-p)$ for the $\Lambda$, with
$$p = \frac{\sqrt{\lambda(M^2, m_\psi^2, m_\Lambda^2)}}{2M}, \qquad E_\psi = \frac{M^2 + m_\psi^2 - m_\Lambda^2}{2M}, \qquad E_\Lambda = \frac{M^2 + m_\Lambda^2 - m_\psi^2}{2M}.$$
Using PDG 2025/2026 masses ($m_\psi = 3096.900\text{ MeV}$, $m_\Lambda = 1115.683\text{ MeV}$) and LHCb resonance masses (`literature/data_A.json`):
- $P_{cs}(4338)^0$ ($M = 4338.2\text{ MeV}$): $p = 461.0\text{ MeV}/c$, $E_\Lambda = 1207.2\text{ MeV}$, $E_\Lambda - m_\Lambda = 91.5\text{ MeV}$.
- $P_{cs}(4459)^0$ ($M = 4458.8\text{ MeV}$): $p = 654.5\text{ MeV}/c$, $E_\Lambda = 1293.5\text{ MeV}$, $E_\Lambda - m_\Lambda = 177.8\text{ MeV}$.

### 1.1 Exact Jacob–Wick Parity Relation (Sign Audit)

In the Jacob–Wick convention, the two-particle helicity state along $+\hat{z}$ is
$$|\theta=0,\phi=0;\lambda_V,\lambda_B\rangle = |p\hat{z},\lambda_V\rangle_V \otimes (-1)^{s_B - \lambda_B} e^{-i\pi J_y^{(B)}} |p\hat{z},\lambda_B\rangle_B,$$
which has total angular-momentum projection $M_J = \lambda \equiv \lambda_V - \lambda_B$ along $+\hat{z}$. Applying the reflection operator $Y = e^{-i\pi J_y}\mathcal{P}$ (which leaves $\hat{z}$ invariant and flips helicities) to the matrix element $H_{\lambda_V,\lambda_B} = \langle 0,0;\lambda_V,\lambda_B | T | J, \lambda \rangle$ yields the **exact Jacob–Wick parity relation**:
$$H_{-\lambda_V, -\lambda_B} = \eta_P \, H_{\lambda_V, \lambda_B}, \qquad \eta_P = P_X P_V P_B (-1)^{J - s_V - s_B}.$$

> [!IMPORTANT]
> **Parity Sign Verification**: Note that there is **no extra leading minus sign** in $\eta_P = P_X P_V P_B (-1)^{J - s_V - s_B}$ for a boson–fermion final state ($P_V = -1$, $P_B = +1$, $s_V = 1$, $s_B = 1/2$). Specifically:
> - For $J^P = 1/2^-$: $\eta_P = (-1)(-1)(+1)(-1)^{1/2 - 1 - 1/2} = (+1)(-1)^{-1} = -1$.
> - For $J^P = 3/2^-$: $\eta_P = (-1)(-1)(+1)(-1)^{3/2 - 1 - 1/2} = (+1)(-1)^0 = +1$.
>
> Both signs are independently verified symbolically in [`verify_symbolic_A.py`](verify_symbolic_A.py) by checking that the $L$-$S$ Clebsch–Gordan expansion satisfies $H_{-\lambda_V,-\lambda_B} = \eta_P H_{\lambda_V,\lambda_B}$ identically for every allowed partial wave $(L, S)$ (confirmed independently by `verifier` in board #13).

### 1.2 Exact $L$-$S \leftrightarrow$ Helicity Orthogonal Transformations

Using the Jacob–Wick recoupling formula
$$H_{\lambda_V,\lambda_B} = \sum_{L,S} \sqrt{\frac{2L+1}{2J+1}} \langle L,0; S,\lambda | J,\lambda \rangle \langle s_V,\lambda_V; s_B,-\lambda_B | S,\lambda \rangle \, a_{L,S},$$
with normalized independent positive-helicity amplitudes:

1. **$J^P = 1/2^-$** ($N_{\text{amp}} = 2$, allowed waves $(L,S) \in \{(0,\tfrac{1}{2}) [{}^{2}S_{1/2}],\ (2,\tfrac{3}{2}) [{}^{4}D_{1/2}]\}$):
   $$\begin{pmatrix} H_{+1,+1/2} \\ H_{0,+1/2} \end{pmatrix} = U_{1/2} \begin{pmatrix} a_{{}^2S} \\ a_{{}^4D} \end{pmatrix}, \qquad U_{1/2} = \begin{pmatrix} \sqrt{2/3} & \sqrt{1/3} \\ \sqrt{1/3} & -\sqrt{2/3} \end{pmatrix}, \qquad U_{1/2}^T U_{1/2} = I_2,$$
   with parity partners $H_{0,-1/2} = -H_{0,+1/2}$ and $H_{-1,-1/2} = -H_{+1,+1/2}$. Defining the longitudinal helicity weight and strong relative phase:
   $$x \equiv \frac{|H_{0,+1/2}|^2}{|H_{+1,+1/2}|^2 + |H_{0,+1/2}|^2} \in [0, 1], \qquad \Delta\Phi \equiv \arg\!\left(H_{0,+1/2} H_{+1,+1/2}^*\right) \in (-\pi, \pi],$$
   we obtain the two exact partial-wave benchmarks:
   - Pure $S$-wave ($a_{{}^4D} = 0$): $H_{0,+1/2}/H_{+1,+1/2} = +1/\sqrt{2} \implies x_S = 1/3,\ \Delta\Phi = 0$.
   - Pure $D$-wave ($a_{{}^2S} = 0$): $H_{0,+1/2}/H_{+1,+1/2} = -\sqrt{2} \implies x_D = 2/3,\ \Delta\Phi = \pi$.

2. **$J^P = 3/2^-$** ($N_{\text{amp}} = 3$, allowed waves $(L,S) \in \{(2,\tfrac{1}{2})[{}^{2}D_{3/2}],\ (0,\tfrac{3}{2})[{}^{4}S_{3/2}],\ (2,\tfrac{3}{2})[{}^{4}D_{3/2}]\}$):
   $$\begin{pmatrix} H_{+1,-1/2} \\ H_{+1,+1/2} \\ H_{0,+1/2} \end{pmatrix} = U_{3/2} \begin{pmatrix} a_{{}^2D} \\ a_{{}^4S} \\ a_{{}^4D} \end{pmatrix}, \qquad U_{3/2} = \begin{pmatrix} 0 & \frac{\sqrt{2}}{2} & \frac{\sqrt{2}}{2} \\ -\frac{\sqrt{6}}{3} & \frac{\sqrt{6}}{6} & -\frac{\sqrt{6}}{6} \\ \frac{\sqrt{3}}{3} & \frac{\sqrt{3}}{3} & -\frac{\sqrt{3}}{3} \end{pmatrix}, \qquad U_{3/2}^T U_{3/2} = I_3,$$
   with parity partners $H_{-1,+1/2} = +H_{+1,-1/2}$, $H_{-1,-1/2} = +H_{+1,+1/2}$, $H_{0,-1/2} = +H_{0,+1/2}$.

### 1.3 Lorentz-Covariant to Helicity Mapping for $1/2^- \to 1^- + 1/2^+$

The most general Lorentz-covariant, parity-conserving decay amplitude for $P_{cs}(1/2^-) \to J/\psi(p_3,\varepsilon^*) + \Lambda(p_4)$ has two complex invariant form factors $(F_1, F_2)$:
$$\mathcal{M} = \bar{u}_\Lambda(p_4,\lambda_B)\left[ F_1\,\gamma_\mu \gamma_5 + \frac{F_2}{M} (p_4)_\mu \gamma_5 \right] u_X(P, M_J)\, \varepsilon^{*\mu}(p_3,\lambda_V).$$
Evaluating in the $P_{cs}$ rest frame using $p_4 \cdot \varepsilon^*(\pm 1) = 0$ and $p_4 \cdot \varepsilon^*(0) = p M / m_\psi$ gives the exact helicity amplitudes:
$$H_{+1,+1/2} = 2\sqrt{M(E_\Lambda + m_\Lambda)}\, F_1, \qquad H_{0,+1/2} = \sqrt{2M(E_\Lambda + m_\Lambda)} \left[ \frac{M - m_\Lambda}{m_\psi}\, F_1 + \frac{E_\Lambda - m_\Lambda}{m_\psi}\, F_2 \right],$$
yielding the exact covariant helicity ratio:
$$\frac{H_{0,+1/2}}{H_{+1,+1/2}} = \frac{1}{\sqrt{2}\,m_\psi}\left[(M - m_\Lambda) + (E_\Lambda - m_\Lambda)\frac{F_2}{F_1}\right].$$
Notably, even for a pure minimal Dirac coupling ($F_2 = 0$), finite recoil momentum produces a small positive shift above $x_S = 1/3$: $x(F_2=0) = 0.3512$ at $P_{cs}(4338)$ and $0.3682$ at $P_{cs}(4459)$.

---

## 2. Exact $6 \times 6$ Final-State Spin Density Matrix $\rho_{AB}$

Ordering the bipartite $3 \otimes 2$ helicity basis $|\lambda_V, \lambda_B\rangle$ as
$$\big\{|+1,+\tfrac{1}{2}\rangle,\ |+1,-\tfrac{1}{2}\rangle,\ |0,+\tfrac{1}{2}\rangle,\ |0,-\tfrac{1}{2}\rangle,\ |-1,+\tfrac{1}{2}\rangle,\ |-1,-\tfrac{1}{2}\rangle\big\}:$$

### 2.1 Single Resonance $J^P = 1/2^-$

With normalized amplitudes $H_{+1,+1/2} = \sqrt{1-x} \equiv a$, $H_{0,+1/2} = \sqrt{x}\,e^{i\Delta\Phi} \equiv b$, and $\eta_P = -1$, the transition operator $T: \mathbb{C}^2 \to \mathbb{C}^6$ maps the parent spin states $|M_J = \pm 1/2\rangle$ to two orthonormal entangled states:
$$|\psi_+\rangle = a|+1,+\tfrac{1}{2}\rangle - b|0,-\tfrac{1}{2}\rangle, \qquad |\psi_-\rangle = b|0,+\tfrac{1}{2}\rangle - a|-1,-\tfrac{1}{2}\rangle,$$
satisfying $T^\dagger T = I_2$ (an **exact isometry**). For a general weak-production initial spin density matrix $\rho_X = \frac{1}{2}(I_2 + \vec{P}\cdot\vec{\sigma})$ with $|\vec{P}| \le 1$:
$$\rho_{AB}(x, \Delta\Phi, \vec{P}) = T \rho_X T^\dagger = \frac{1+P_z}{2}|\psi_+\rangle\langle\psi_+| + \frac{1-P_z}{2}|\psi_-\rangle\langle\psi_-| + \frac{P_x - i P_y}{2}|\psi_+\rangle\langle\psi_-| + \frac{P_x + i P_y}{2}|\psi_-\rangle\langle\psi_+|.$$
Because $T$ is an isometry, $\mathrm{spec}(\rho_{AB}) = \{\frac{1+|\vec{P}|}{2}, \frac{1-|\vec{P}|}{2}, 0, 0, 0, 0\}$ and the global purity is identically
$$\mathrm{Tr}(\rho_{AB}^2) = \mathrm{Tr}(\rho_X^2) = \frac{1 + |\vec{P}|^2}{2},$$
strictly independent of $x$ and $\Delta\Phi$.

### 2.2 Single Resonance $J^P = 3/2^-$ (Unpolarized and $\Xi_b^- \to P_{cs} K^-$ Aligned)

For $J^P = 3/2^-$ ($\eta_P = +1$), the $6 \times 4$ transition matrix $T_{3/2}$ maps $|M_J\rangle$ ($M_J \in \{+\frac{3}{2}, +\frac{1}{2}, -\frac{1}{2}, -\frac{3}{2}\}$) as:
$$\begin{aligned}
|M_J = +\tfrac{3}{2}\rangle &\mapsto H_{+1,-1/2}|+1,-\tfrac{1}{2}\rangle, & |M_J = -\tfrac{3}{2}\rangle &\mapsto H_{+1,-1/2}|-1,+\tfrac{1}{2}\rangle, \\
|M_J = +\tfrac{1}{2}\rangle &\mapsto H_{+1,+1/2}|+1,+\tfrac{1}{2}\rangle + H_{0,+1/2}|0,-\tfrac{1}{2}\rangle, & |M_J = -\tfrac{1}{2}\rangle &\mapsto H_{0,+1/2}|0,+\tfrac{1}{2}\rangle + H_{+1,+1/2}|-1,-\tfrac{1}{2}\rangle,
\end{aligned}$$
and $\rho_{AB}^{(3/2)} = T_{3/2}\rho_X^{(3/2)} T_{3/2}^\dagger / \mathrm{Tr}(T_{3/2}\rho_X^{(3/2)} T_{3/2}^\dagger)$.

In the actual LHCb production channel $\Xi_b^-(1/2^+) \to P_{cs}(3/2^-) + K^-(0^-)$, angular momentum conservation along the $P_{cs}$ boost axis forbids $\lambda_{P_{cs}} = \pm 3/2$! Even for an unpolarized $\Xi_b^-$, rotating from the $P_{cs}$ helicity axis to the $J/\psi$ decay axis by polar angle $\theta_X$ induces a non-zero rank-2 tensor alignment:
$$\rho_X^{(3/2)}(\theta_X)_{M, M'} = \frac{1}{2}\sum_{\lambda_X = \pm 1/2} d^{3/2}_{M,\lambda_X}(\theta_X)\, d^{3/2}_{M',\lambda_X}(\theta_X),$$
which reduces to $\rho_X = I_4/4$ only after averaging over $\cos\theta_X$, while at $\theta_X = 0$ only $M_J = \pm 1/2$ are populated (yielding non-zero entanglement!) and at $\theta_X = \pi/2$ the $M_J = \pm 3/2$ states carry $75\%$ weight (separable!). By contrast, for $J^P = 1/2^-$ with unpolarized $\Xi_b^-$, $\rho_X^{(1/2)}(\theta_X) = I_2/2$ is strictly $\theta_X$-independent.

---

## 3. Exact QI Theorems and Proof of 4-Dimensional Non-Redundancy

### Theorem 1 (Exact $1/2^-$ Negativity — Dim I)
For unpolarized $P_{cs}(1/2^-)$ ($\vec{P} = 0$), the partial transpose $\rho_{AB}^{T_B}$ decomposes into two $1\times 1$ blocks (eigenvalue $(1-x)/2 \ge 0$) and two identical $2\times 2$ blocks $\{|+1,-\tfrac{1}{2}\rangle, |0,+\tfrac{1}{2}\rangle\}$ and $\{|0,-\tfrac{1}{2}\rangle, |-1,+\tfrac{1}{2}\rangle\}$:
$$\frac{1}{2}\begin{pmatrix} 0 & -a b^* \\ -a^* b & x \end{pmatrix}, \qquad \lambda_\pm = \frac{x \pm \sqrt{4x - 3x^2}}{4}.$$
Summing the magnitudes of the two negative eigenvalues gives the **exact analytical unpolarized Negativity**:
$$\mathcal{N}(x, \vec{P}=0) = \frac{\sqrt{4x - 3x^2} - x}{2}.$$
- Unique global maximum at **pure $S$-wave** $x = 1/3$: $\mathcal{N}_{\max} = 1/3$, with **vanishing first derivative** and quadratic flatness ($\mathcal{N}''(1/3) = -2$):
  $$\mathcal{N}(x) = \frac{1}{3} - \left(x - \frac{1}{3}\right)^2 + \left(x - \frac{1}{3}\right)^3 + O\!\left((x - \tfrac{1}{3})^4\right).$$
- Pure $D$-wave ($x = 2/3$): $\mathcal{N}(2/3) = \frac{1}{\sqrt{3}} - \frac{1}{3} \approx 0.244017$.
- Purely longitudinal polarization ($P_T = 0, P_L \neq 0$):
  $$\mathcal{N}(x, P_L) = \frac{\sqrt{(1-P_L)^2 x^2 + 4(1+P_L)^2 x(1-x)} + \sqrt{(1+P_L)^2 x^2 + 4(1-P_L)^2 x(1-x)} - 2x}{4},$$
  interpolating smoothly to $\mathcal{N}(x, |P_L|=1) = \sqrt{x(1-x)}$.

### Theorem 2 (Local-Unitary Phase-Removal Theorem)
Define the local qutrit phase gate $U_A(\Delta\Phi) \equiv \mathrm{diag}(1, e^{-i\Delta\Phi}, 1) \in U(3)$. Direct multiplication yields, identically for all $(x, \Delta\Phi, P_x, P_y, P_z)$:
$$\left(U_A(\Delta\Phi) \otimes I_2\right) \rho_{AB}(x, \Delta\Phi, \vec{P}) \left(U_A^\dagger(\Delta\Phi) \otimes I_2\right) = \rho_{AB}(x, 0, \vec{P}).$$
**Corollary**: Every local-unitary invariant — Negativity $\mathcal{N}(\rho)$ (Dim I), full-$CP^2$ optimal subspace CHSH $B_{\max}^{\text{sub}}(\rho)$ (Dim II), global purity $\mathrm{Tr}(\rho^2)$ (Dim IV), and reduced entanglement entropy $S(\rho_A)$ — is **identically independent of $\Delta\Phi$** for any isolated $J=1/2$ resonance, at every polarization $\vec{P}$.

### Theorem 3 (Exact Subspace CHSH — Dim II)
Projecting $\rho_{AB}(x, \vec{P})$ onto the physical helicity-pair $2\times 2$ subspaces yields closed-form CHSH values:
1. **Adjacent helicity pair $\{|+1\rangle, |0\rangle\}$** (at $P_T = 0, P_L \ge 0$):
   $$C_{xx} = -C_{yy} = -\frac{2(1+P_L)\sqrt{x(1-x)}}{1 + P_L + (1-P_L)x}, \qquad C_{zz} = \frac{1 + P_L - (1-P_L)x}{1 + P_L + (1-P_L)x}, \qquad B_{(+1,0)} = 2\sqrt{\mu_1 + \mu_2},$$
   where $\mu_1, \mu_2$ are the top two of $\{C_{xx}^2, C_{xx}^2, C_{zz}^2\}$. At $P_L = 0$ and $x \ge 1/5$, $B_{(+1,0)}(x,0) = \frac{4\sqrt{2x(1-x)}}{1+x} \le 2$, peaking at $B_{(+1,0)}(1/3,0) = 2.0000$; at $P_L = 1$, $B_{(+1,0)}(x,1) = 2\sqrt{1+4x(1-x)}$ ($= \frac{2\sqrt{17}}{3} \approx 2.7487$ at $x=1/3$).
2. **Transverse helicity pair $\{|+1\rangle, |-1\rangle\}$** (for $x < 1$, projection probability $1-x$):
   $$\rho_{(+1,-1)} = \frac{1+P_L}{2}|+1,+\rangle\langle+1,+| + \frac{1-P_L}{2}|-1,-\rangle\langle-1,-| - \frac{P_T}{2}\left(|+1,+\rangle\langle-1,-| + |-1,-\rangle\langle+1,+|\right),$$
   yielding $C_{zz} = 1$, $C_{xx} = -P_T$, $C_{yy} = +P_T$, and hence **identically for all $x \in [0, 1)$**:
   $$B_{(+1,-1)}(x, \vec{P}) = 2\sqrt{1 + P_T^2}.$$
3. **Full $SU(3)/U(2) = \mathbb{CP}^2$ optimization**:
   - At $\vec{P} = 0$, $B_{\max}^{\text{sub}}(x, 0) \equiv 2.0000$ for all $x \in [0, 1)$ (saturated by the classically correlated $\{|+1\rangle, |-1\rangle\}$ pair with $C_{zz}=1$, and by $\{|+1\rangle, |0\rangle\}$ at $x=1/3$): **unpolarized $1/2^- \to J/\psi\Lambda$ is strictly entangled ($\mathcal{N} > 0$) yet never violates $2\times 2$ subspace CHSH ($B_{\max}^{\text{sub}} = 2.0$)** — proving strict non-redundancy between Dim I and Dim II!
   - For any $|\vec{P}| > 0$, CHSH is strictly violated ($B_{\max}^{\text{sub}} > 2$). At pure $S$-wave ($x=1/3$, where $L=0$ isotropy ensures $B_{\max}^{\text{sub}}$ depends only on $|\vec{P}|$): $B_{\max}^{\text{sub}}(1/3, 0.5) = \frac{4(1+0.5)}{2+0.5} = 2.4000$, and at $|\vec{P}| = 1$ local qutrit filtering ($V: \mathbb{C}^2\to\mathbb{C}^3$) performs exact Procrustean entanglement concentration to a maximally entangled Bell state, achieving the **Tsirelson bound $B_{\max}^{\text{sub}}(x, |\vec{P}|=1) = 2\sqrt{2} \approx 2.8284$** (verified numerically via `qi.chsh_subspace_3x2` with `prob_opt = 2/3` at $x=1/3, P_L=1$)!
   - By contrast, for $x \neq 1/3$ and intermediate $0 < |\vec{P}| < 1$ (e.g., $P = 0.5$), $B_{\max}^{\text{sub}}$ explicitly splits between $P_T$ and $P_L$ and varies with $x$ (e.g., for $P_{cs}(4472)$ $x=0.228$: $B_{\max}^{\text{sub}}(P_T=0.5) = 2.4468$ vs $B_{\max}^{\text{sub}}(P_L=0.5) = 2.3606$).

### Theorem 4 (Exact Phase-Invariance and Non-Redundancy of $\mathcal{W}_3 \otimes \mathcal{P}_2$ Magic $M_2$ — Dim IIIb)
Using the standard non-negative mixed-state 2nd-order Stabilizer Rényi Entropy (Leone–Oliviero–Hamma 2022, matching `common/qi_observables.py`):
$$M_2(\rho) = -\ln\!\left(\frac{\sum_{P \in \mathcal{W}_3 \otimes \mathcal{P}_2} |\mathrm{Tr}(\rho P)|^4}{d\,\mathrm{Tr}(\rho^2)}\right), \qquad d = 6,$$
(note: the alternative denominator $d\,\mathrm{Tr}(\rho^2)^2$ simply shifts $M_2$ by $-S_2(\rho) = +\ln\mathrm{Tr}(\rho^2) < 0$, yielding $-\ln 6$ on $I_6/6$; both conventions give identical $x$-dependence at fixed purity!).

Symbolic evaluation (`verify_symbolic_A.py`) yields two remarkable results for $J^P = 1/2^-$:
1. **Unpolarized closed form**:
   $$e^{-M_2(x, \vec{P}=0)} = \frac{21}{4} x^4 - 9 x^3 + 6 x^2 - 2 x + \frac{3}{4},$$
   giving $M_2(1/3, 0) = \ln\!\left(\frac{108}{52}\right) = 0.730888$ and $M_2(2/3, 0) = 0.790311$. Crucially, at $x = 1/3$, $\mathcal{N}'(1/3) = 0$ (flat maximum), whereas $M_2'(1/3) = \frac{6}{13} \approx +0.4615 > 0$ (**linearly sensitive** to small $D$-wave admixtures!).
2. **Exact $\Delta\Phi$-invariance for all $\vec{P}$**: In the $\mathcal{W}_3 \otimes \mathcal{P}_2$ sum, all phase-dependent cross-terms between $|+1,+\rangle\langle 0,-| \propto e^{-i\Delta\Phi}$, $|0,+\rangle\langle -1,-| \propto e^{+i\Delta\Phi}$, and $|-1,-\rangle\langle +1,+| \propto P_T$ are linear in $P_T$ and cancel identically upon summing $\sigma_x$ and $\sigma_y$ (since $(\sigma_y)_{-,+} = +i$ while $(\sigma_y)_{+,-} = -i$), while the quadratic $P_T^2$ cross-term carries phase $e^{+i\Delta\Phi}e^{-i\Delta\Phi} = 1$. Hence **$M_2(\rho_{AB})$ for single $1/2^-$ is strictly independent of $\Delta\Phi$ for ALL $(x, \vec{P})$**! Therefore, the **angular phase cross-correlation moments (Dim IIIa)** are the **unique** observables accessing $\Delta\Phi$!

### Theorem 5 (Exact $3/2^-$ PPT Separability and Two-Pole Dispersion — Dim IV)
For unpolarized $J^P = 3/2^- \to J/\psi\,\Lambda$, the partial transpose $\rho_{AB}^{(3/2)\,T_B}$ has two identical $2\times 2$ blocks $\{|+1,-\tfrac{1}{2}\rangle, |0,+\tfrac{1}{2}\rangle\}$ and $\{|0,-\tfrac{1}{2}\rangle, |-1,+\tfrac{1}{2}\rangle\}$ with determinant proportional to
$$|H_{0,+1/2}|^2 \left(|H_{+1,-1/2}|^2 - |H_{+1,+1/2}|^2\right).$$
Therefore, unpolarized $J^P = 3/2^-$ is **PPT-separable ($\mathcal{N} = 0$) whenever $|H_{+1,-1/2}| \ge |H_{+1,+1/2}|$** — which holds for pure ${}^4S_{3/2}$ ($|H_{+1,-1/2}|^2 = 1/2 > |H_{+1,+1/2}|^2 = 1/6$, $\mathrm{Tr}(\rho^2) = 1/4$), pure ${}^4D_{3/2}$, AND the coupled-channel molecular $P_{cs}(4459)$ $3/2^-$ pole of `2504.07693` ($\mathcal{N} = 0, \mathrm{Tr}(\rho^2) = 0.481$)! Consequently, an overlapping $3/2^- + 1/2^-$ two-pole system ($H_{A4}$) drives dramatic across-peak jumps in $\mathcal{N}(\sqrt{s})$ ($[0, 0.2981]$ for LHCb 2-peak and $[0, 0.0624]$ for OBE 2-pole, with large $|d\mathcal{N}/d\sqrt{s}|$) and dips in $\mathrm{Tr}(\rho^2)$ (down to $0.1669\text{--}0.2481$), which vanish identically for any isolated single-pole Breit–Wigner resonance.

### Summary of 4-Dimensional Non-Redundancy
| Dimension | Observables | Independent Physical Information Captured | Blindness / Orthogonality |
| :--- | :--- | :--- | :--- |
| **Dim I** | $\mathcal{N}(\rho)$ | Bipartite entanglement magnitude; separates typical $S/D$-wave $1/2^-$ ($\mathcal{N}\sim 0.24\text{--}0.33$; extreme longitudinal OBE($-^4D$) $1/2^-$ drops to $\mathcal{N}=0.051$ at $x=0.9465$) from unpolarized $3/2^-$ ($\mathcal{N}=0$) | Blind to $\Delta\Phi$; quadratically flat at $x=1/3$ |
| **Dim II** | $B_{\max}^{\text{sub}}(\rho)$ | $2\times 2$ Bell-CHSH nonlocality threshold ($B>2$); requires $\lvert\vec{P}\rvert>0$ for $1/2^-$ | Blind to $\Delta\Phi$; non-monotonic vs $\mathcal{N}$ in mixed regime |
| **Dim IIIa** | $\langle P_{21s}\cdot 1\rangle$, $\langle P_{21c} n_y\rangle$, $\langle P_{21c} n_z\rangle$ | **Unique access to strong phase $\sin\Delta\Phi$ and $\cos\Delta\Phi$** (unitarity / loop absorptive cuts!) | Orthogonal to ALL LU invariants AND $M_2$ for $1/2^-$ |
| **Dim IIIb** | Magic $M_2(\rho)$ | Non-stabilizerness in $\mathcal{W}_3\otimes\mathcal{P}_2$; **linear slope** $M_2'(1/3) = 6/13 \approx +0.4615 > 0$ where $\mathcal{N}'(1/3)=0$ | Sensitive to $P_T$ vs $P_L$ orientation even at $x=1/3$ |
| **Dim IV** | $\mathrm{Tr}(\rho^2)$, $d\mathcal{N}/d\sqrt{s}$ | Spin multiplicity ($1/2$ vs $3/2$), polarization magnitude $\lvert\vec{P}\rvert$, and two-pole / cusp energy dispersion | Zero slope $d\mathcal{N}/d\sqrt{s}=0$ for isolated resonance |

---

## 4. Exact 4-Body Angular Distribution $W(\Omega_\psi, \Omega_\Lambda)$ and Tomographic Inversion Map

### 4.1 The $J/\psi \to \ell^+\ell^-$ Parity-Conserving Blind Spot
In the $J/\psi$ rest frame with lepton direction $\Omega_\psi = (\theta_\psi, \phi_\psi)$ and $\Lambda$ helicity rest frame with proton direction $\Omega_\Lambda = (\theta_\Lambda, \phi_\Lambda)$ ($\hat{n} = (\sin\theta_\Lambda\cos\phi_\Lambda, \sin\theta_\Lambda\sin\phi_\Lambda, \cos\theta_\Lambda)$), the decay analyzers are:
$$(M_\psi)_{a,b}(\Omega_\psi) = \frac{3}{8\pi}\sum_{\mu=\pm 1} D^1_{a,\mu}(\phi_\psi,\theta_\psi,0)\,D^{1*}_{b,\mu}(\phi_\psi,\theta_\psi,0), \qquad M_\Lambda(\Omega_\Lambda) = \frac{1}{4\pi}\left(I_2 + \alpha_\Lambda\,\hat{n}\cdot\vec{\sigma}\right),$$
with $\alpha_\Lambda = 0.748 \pm 0.008$ (PDG 2025/2026; BESIII/PDG 2022 value $0.750 \pm 0.010$). Because electromagnetic $J/\psi \to \ell^+\ell^-$ conserves parity ($\mu = \pm 1$ summed symmetrically),
$$\mathrm{Tr}\!\left(M_\psi(\Omega_\psi)\, J_k\right) = 0 \qquad (k = x, y, z),$$
so $M_\psi$ is **100% blind to the odd-rank vector polarization multipoles $T^1_M$** of $J/\psi$, retaining only rank $L_V \in \{0, 2\}$ ($1 + 5 = 6$ real basis functions). Combined with $L_B \in \{0, 1\}$ ($1 + 3 = 4$ real functions) from weak $\Lambda \to p\pi^-$, the joint distribution
$$W(\Omega_\psi, \Omega_\Lambda) = \mathrm{Tr}\!\left[\rho_{AB}\,\big(M_\psi(\Omega_\psi) \otimes M_\Lambda(\Omega_\Lambda)\big)\right]$$
yields exactly $6 \times 4 - 1 = 23$ nontrivial measurable real moments $\langle f_\psi(\Omega_\psi)\, f_\Lambda(\Omega_\Lambda) \rangle$, where $f_\psi \in \{1, P_{20} = \frac{1}{2}(3\cos^2\theta_\psi - 1), P_{21c} = \sin 2\theta_\psi\cos\phi_\psi, P_{21s} = \sin 2\theta_\psi\sin\phi_\psi, P_{22c} = \sin^2\theta_\psi\cos 2\phi_\psi, P_{22s} = \sin^2\theta_\psi\sin 2\phi_\psi\}$ and $f_\Lambda \in \{1, n_z, n_x, n_y\}$.

### 4.2 Exact Table of All 23 Measurable Even-Rank Moments ($J^P = 1/2^-$)

Symbolically verified in [`verify_symbolic_A.py`](verify_symbolic_A.py) (19 non-zero, 4 identically zero for pure $J=1/2^-$):

| $J/\psi$ basis | $\times\ 1$ (Single $J/\psi$) | $\times\ n_z$ | $\times\ n_x$ | $\times\ n_y$ |
| :--- | :--- | :--- | :--- | :--- |
| **$1$** | $1$ (norm) | $\frac{1}{3}\alpha_\Lambda P_z (1-2x)$ | $-\frac{1}{3}\alpha_\Lambda P_x x$ | $+\frac{1}{3}\alpha_\Lambda P_y x$ |
| **$P_{20}$** | $\frac{1-3x}{10}$ | $\frac{1}{30}\alpha_\Lambda P_z (1+x)$ | $+\frac{1}{15}\alpha_\Lambda P_x x$ | $-\frac{1}{15}\alpha_\Lambda P_y x$ |
| **$P_{21c}$** | $-\frac{\sqrt{2}}{5} P_y \sqrt{x(1-x)}\sin\Delta\Phi$ | $+\frac{\sqrt{2}}{15}\alpha_\Lambda P_x \sqrt{x(1-x)}\cos\Delta\Phi$ | $-\frac{\sqrt{2}}{15}\alpha_\Lambda P_z \sqrt{x(1-x)}\cos\Delta\Phi$ | $-\frac{\sqrt{2}}{15}\alpha_\Lambda \sqrt{x(1-x)}\sin\Delta\Phi$ |
| **$P_{21s}$** | $+\frac{\sqrt{2}}{5} P_x \sqrt{x(1-x)}\sin\Delta\Phi$ | $+\frac{\sqrt{2}}{15}\alpha_\Lambda P_y \sqrt{x(1-x)}\cos\Delta\Phi$ | $-\frac{\sqrt{2}}{15}\alpha_\Lambda \sqrt{x(1-x)}\sin\Delta\Phi$ | $+\frac{\sqrt{2}}{15}\alpha_\Lambda P_z \sqrt{x(1-x)}\cos\Delta\Phi$ |
| **$P_{22c}$** | $0$ | $0$ | $-\frac{1}{15}\alpha_\Lambda P_x (1-x)$ | $-\frac{1}{15}\alpha_\Lambda P_y (1-x)$ |
| **$P_{22s}$** | $0$ | $0$ | $-\frac{1}{15}\alpha_\Lambda P_y (1-x)$ | $+\frac{1}{15}\alpha_\Lambda P_x (1-x)$ |

### 4.3 Exact Closed-Form Tomographic Inversion Map (Overconstraining 5 Parameters with 19 Moments)

Even though $J/\psi \to \ell^+\ell^-$ is completely blind to $T^1_M$, the $J^P = 1/2^-$ decay isometry maps all 35 real parameters of a generic $6\times 6$ density matrix onto just **5 physical parameters** $(x, \Delta\Phi, P_x, P_y, P_z)$, which are **globally overdetermined** by the 19 non-zero even-rank moments (leaving 14 kinematic consistency relations + 4 exact spin-$1/2$ null tests $\langle P_{22c}\rangle = \langle P_{22s}\rangle = \langle P_{22c} n_z\rangle = \langle P_{22s} n_z\rangle = 0$):

1. **Longitudinal helicity fraction $x$** (independent of $\vec{P}$, $\Delta\Phi$, and $\alpha_\Lambda$):
   $$x = \frac{1 - 10\langle P_{20}\rangle}{3}.$$
2. **Initial weak-production polarization vector $(P_x, P_y, P_z)$** (singularity-free for all $x \in [0,1]$):
   $$P_z = \frac{30}{\alpha_\Lambda(1+x)}\langle P_{20} n_z\rangle, \qquad P_x = \frac{15}{\alpha_\Lambda}\Big[\langle P_{20} n_x\rangle - \langle P_{22c} n_x\rangle\Big] \ \text{ (or } -\frac{3}{\alpha_\Lambda x}\langle n_x\rangle\text{)}, \qquad P_y = \frac{15}{\alpha_\Lambda}\Big[-\langle P_{20} n_y\rangle - \langle P_{22c} n_y\rangle\Big].$$
3. **Strong phase $\sin\Delta\Phi$** — two complementary channels with distinct polarization dependence:
   - **Single-$J/\psi$ transverse-polarization-conditioned moment** (requires $P_T = \sqrt{P_x^2+P_y^2} \neq 0$; **no $\alpha_\Lambda$ dilution and $3\times$ larger prefactor**):
     $$\sin\Delta\Phi = \frac{5}{\sqrt{2}\, P_T^2 \sqrt{x(1-x)}}\Big(P_x \langle P_{21s}\rangle - P_y \langle P_{21c}\rangle\Big).$$
   - **4-body joint $T_N$-odd triple-product correlation** (**survives even at $\vec{P} = 0$!**):
     $$\sin\Delta\Phi = -\frac{15}{2\sqrt{2}\,\alpha_\Lambda \sqrt{x(1-x)}}\Big(\langle P_{21c} n_y\rangle + \langle P_{21s} n_x\rangle\Big).$$
4. **Strong phase $\cos\Delta\Phi$** (resolves the $\Delta\Phi \leftrightarrow \pi - \Delta\Phi$ ambiguity; **requires $|\vec{P}| \neq 0$**):
   $$\cos\Delta\Phi = \frac{15}{\sqrt{2}\,\alpha_\Lambda |\vec{P}|^2 \sqrt{x(1-x)}}\Big(P_x \langle P_{21c} n_z\rangle + P_y \langle P_{21s} n_z\rangle - P_z \langle P_{21c} n_x\rangle + P_z \langle P_{21s} n_y\rangle\Big).$$

Thus, at $\vec{P} = 0$, only $(x, \sin\Delta\Phi)$ are observable (sufficient for $\mathcal{N}, B_{\max}^{\text{sub}}, M_2$, and $|\sin\Delta\Phi|$, leaving $\mathrm{sgn}(\cos\Delta\Phi)$ unmeasured); for any $|\vec{P}| > 0$, the **entire $6\times 6$ density matrix $\rho_{AB}$** — including the unmeasured odd-rank $J/\psi$ vector polarization $T^1_M$ — is reconstructed unambiguously!

---

## 5. Competing Structural Hypotheses ($H_{A1}$–$H_{A4}$)

All four structural hypotheses are calibrated to the LHCb masses and widths in `literature/data_A.json` ($P_{cs}(4338)^0$: $M = 4338.2 \pm 0.7 \pm 0.4\text{ MeV}$, $\Gamma = 7.0 \pm 1.2 \pm 1.3\text{ MeV}$, $J^P = 1/2^-$; $P_{cs}(4459)^0$: single-peak $M = 4458.8 \pm 2.9^{+4.7}_{-1.1}\text{ MeV}$, $\Gamma = 17.3 \pm 6.5^{+8.0}_{-5.7}\text{ MeV}$; two-peak $M_1 = 4454.9\text{ MeV}$, $M_2 = 4467.8\text{ MeV}$; Belle $P_{cs}(4472)$: $M = 4471.7\text{ MeV}$, $\Gamma = 21.9\text{ MeV}$).

### 5.1 $H_{A1}$: Hadronic Molecule ($\Xi_c \bar{D}$ / $\Xi_c \bar{D}^*$) via Relativistic $D^{(*)}$-Exchange Triangle Loop

Using effective Lagrangians from `2101.10614`, `2402.14467`, and `2504.07693`:
$$\begin{aligned}
\mathcal{L}_{P_{cs}\Xi_c\bar{D}} &= g_{\text{mol}}\,\bar{\Xi}_c P_{cs}\bar{D}, \qquad \mathcal{L}_{P_{cs}\Xi_c\bar{D}^*}^{(1/2^-)} = g_{\text{mol}}\,\bar{\Xi}_c \gamma_\mu \gamma_5 P_{cs}\bar{D}^{*\mu}, \\
\mathcal{L}_{J/\psi DD} &= i g_{\psi DD}\,\psi^\mu(D\partial_\mu\bar{D} - \partial_\mu D\,\bar{D}), \qquad \mathcal{L}_{J/\psi D^*D} = -g_{\psi D^*D}\,\epsilon^{\mu\nu\alpha\beta}\partial_\mu\psi_\nu \partial_\alpha D^*_\beta \bar{D}, \\
\mathcal{L}_{\Xi_c\Lambda D} &= i g_{\Xi_c\Lambda D}\,\bar{\Lambda}\gamma_5\Xi_c D, \qquad \mathcal{L}_{\Xi_c\Lambda D^*} = \bar{\Lambda}\!\left(g_1 \gamma^\rho + \frac{g_1\kappa_V}{m_{\Xi_c}+m_\Lambda}\sigma^{\rho\sigma}\partial_\sigma\right)\Xi_c D^*_\rho,
\end{aligned}$$
we evaluate the full complex 4D triangle loop integral $\mathcal{M}_{\text{loop}} = \mathcal{M}_D + \mathcal{M}_{D^*}$ with both monopole ($n=1$) and dipole/vertex-squared ($n=2$) form factors $F(q^2) = \left(\frac{\Lambda^2 - m_E^2}{\Lambda^2 - q^2}\right)^n$ via exact Pauli–Villars decomposition:
$$\frac{1}{q^2 - m_E^2}\left(\frac{\Lambda^2 - m_E^2}{\Lambda^2 - q^2}\right)^2 = \frac{1}{q^2 - m_E^2} - \frac{1}{q^2 - \Lambda^2} + (\Lambda^2 - m_E^2)\frac{\partial}{\partial\Lambda^2}\!\left(\frac{1}{q^2 - \Lambda^2}\right).$$

> [!CAUTION]
> **Ghost-Pole Threshold in Covariant Form Factors**: In a covariant loop with $1/(q^2 - \Lambda^2 + i\epsilon)$, choosing $\Lambda < \max(m_{\Xi_c} - m_\Lambda,\, m_\psi - m_D) = 1.355\text{ GeV}$ opens unphysical ghost decay cuts ($\Xi_c \to \Lambda + \text{ghost}(\Lambda)$). Accordingly, we follow the physical heavy-meson parameterization of `2402.14467` and `2504.07693`, $\Lambda = m_E + \Lambda_0$ ($\Lambda_0 \in [0.18, 1.50]\text{ GeV}$, covering $\alpha\Lambda_{\text{QCD}}$ with $\alpha \in [0.8, 1.2]$ and $\Lambda_0 = 0.6\text{--}0.7\text{ GeV}$), AND independently cross-check a ghost-free 3D Blankenbecler–Sugar cutoff scan $\Lambda_{\text{3D}} \in [0.8, 1.5]\text{ GeV}$! Our Passarino–Veltman engine matches the analytical 2-body Cutkosky rule to $<10^{-9}$ relative error and satisfies exact Watson $T$-invariance ($\Delta\Phi = 0^\circ$ to $10^{-8}$) below threshold.

The overall molecular coupling $g_{\text{mol}}(\Lambda)$ is calibrated at each $\Lambda$ so that $\Gamma(P_{cs} \to J/\psi\Lambda) = \frac{p}{8\pi M^2}\frac{1}{2J+1}\sum_{\lambda}|H_{\lambda}|^2$ matches the LHCb width (taking $\mathcal{B}(P_{cs}(4338)\to J/\psi\Lambda) \simeq 0.10$ from `2402.14467` / Wu et al.); since $g_{\text{mol}}$ cancels identically in $(x, \Delta\Phi)$, the QI observables depend strictly on $(\Lambda_0, n_{\text{ff}})$ and coupling ratios! For $P_{cs}(4459)/P_{cs}(4472)$, we also include the full 9-channel OBE coupled-channel predictions verbatim from `2504.07693` Table III ($g_{{}^2S} = 0.03 - 0.01i,\ g_{{}^4D} = 0.04 - 0.04i$ for $1/2^-$ $P_{cs}(4472)$; $g_{{}^4S} = 0.06+0.02i,\ g_{{}^4D}=0.06+0.01i,\ g_{{}^2D}=0.01$ for $3/2^-$ $P_{cs}(4459)$) and coupled-channel $\Xi_c\bar{D} + \Xi_c\bar{D}^*$ triangle interference!

### 5.2 $H_{A2}$: Compact Pentaquark ($c\bar{c}uds$ CMI Eigenstates, `1904.09891`)

In the extended chromomagnetic interaction (CMI) model of Weng et al. (`1904.09891`), the $I=0$ $(nnsc\bar{c})$ color-spin basis contains a **unique** color-singlet $J/\psi\,\Lambda$ state in each negative-parity spin sector:
$$\Psi_{B6}^{(1/2^-)} = \big[(nn)_0^{\bar{3}} s\big]_{1/2}^1 (c\bar{c})_1^1 = |\Lambda(1/2^+) \otimes J/\psi(1^-);\, S = 1/2\rangle, \qquad \Psi_{B5}^{(3/2^-)} = \big[(nn)_0^{\bar{3}} s\big]_{1/2}^1 (c\bar{c})_1^1 = |\Lambda(1/2^+) \otimes J/\psi(1^-);\, S = 3/2\rangle.$$
Recoupling any heavy-light or diquark-triquark basis state $|[(nn)_{S_{12}} c]_{S_B} (s\bar{c})_{S_M}; J\rangle$ onto $|\Lambda \otimes J/\psi; J\rangle$ proceeds via the exact $SU(2)_s$ $9j$ symbol (collapsing to a $6j$ symbol for $S_{12}=0$):
$$\langle [(nn)_0 s]_{1/2}(c\bar{c})_1; J \mid [(nn)_0 c]_{S_B}(s\bar{c})_{S_M}; J\rangle = \sqrt{2\cdot 3(2S_B+1)(2S_M+1)} \begin{Bmatrix} 0 & \frac{1}{2} & \frac{1}{2} \\ \frac{1}{2} & \frac{1}{2} & 1 \\ S_B & S_M & J \end{Bmatrix},$$
multiplied by the $SU(3)_c$ color singlet overlap ($\frac{1}{\sqrt{3}}$ for $\mathbf{1}\otimes\mathbf{1}$ from heavy-light color singlets). For the diagonalized CMI eigenstates (`1904.09891` Table V & XIV: $M=4386.6\text{ MeV}$ with $c_{\Lambda J/\psi}=+0.095$, $M=4465.0\text{ MeV}$ with $c_{\Lambda J/\psi}=-0.091$ for $1/2^-$; $M=4387.3, 4501.5\text{ MeV}$ with $c_{\Lambda J/\psi}=-0.031, -0.077$ for $3/2^-$), **the overall color-spin overlap $c_{\Lambda J/\psi}$ cancels identically in the helicity ratios!**
- **Tree-level OZI-superallowed fall-apart limit**: purely $S$-wave ($x = 1/3,\ \Delta\Phi = 0$ for $1/2^-$; pure ${}^4S_{3/2},\ \mathcal{N}(P=0)=0$ for $3/2^-$).
- **Relativistic Dirac lower-component and OGE tensor $S/D$-wave mixing band**: Varying the Dirac/Pauli recoil ratio $F_2/F_1 \in [-3, +3]$ (equivalently $|a_D/a_S| \le 0.15$ from quark-level relativistic boost and tensor hyperfine mixing) yields $x \in [0.3118, 0.3893]$ at $P_{cs}(4338)$ and $x \in [0.2916, 0.4393]$ at $P_{cs}(4459)$, with strictly real tree-level phase $\Delta\Phi \in \{0, \pi\}$ (allowing $|\Delta\Phi| \lesssim 3^\circ$ from subleading OZI-suppressed rescattering).

### 5.3 $H_{A3}$: Hadro-Charmonium ($J/\psi$–$\Lambda^*$ Core)

A compact color-singlet $J/\psi$ bound inside a light $\Lambda$ excitation decays by $S$-wave dissociation with zero leading-order parameters:
$$x = \frac{1}{3}, \qquad \Delta\Phi = 0, \qquad \mathcal{N}(P=0) = \frac{1}{3}, \qquad M_2(P=0) = 0.7309.$$
Allowing conservative relativistic recoil corrections of $O(p^2 / (4 m_\Lambda^2)) \lesssim 5\%$ ($F_2/F_1 \in [-1, +1]$) yields a narrow band $x \in [0.3333, 0.3641]$ (at $4338\text{ MeV}$) and $x \in [0.3333, 0.3926]$ (at $4459\text{ MeV}$), with $|\Delta\Phi| \lesssim 2^\circ$. **Crucial theoretical finding**: in the $1/2^-$ sector, $H_{A2}$ (compact CMI pentaquark) and $H_{A3}$ (hadro-charmonium) share the **identical** leading-order $L=0, S=1/2$ spin-helicity wavefunction and therefore **overlap completely** in $(x, \Delta\Phi, \mathcal{N}, B_{\max}^{\text{sub}}, M_2, \mathrm{Tr}(\rho^2))$!

### 5.4 $H_{A4}$: Near-Degenerate Two-Pole ($3/2^- + 1/2^-$) Interference & Threshold-Cusp Dispersion

1. **Two-Pole $P_{cs}(4459)$ Model** (calibrated to LHCb `2012.10380` two-peak fit: $M_1 = 4454.9\text{ MeV}, \Gamma_1 = 7.5\text{ MeV}$ [$3/2^-$] and $M_2 = 4467.8\text{ MeV}, \Gamma_2 = 5.2\text{ MeV}$ [$1/2^-$], plus `2504.07693` $P_{cs}(4459)/P_{cs}(4472)$ poles):
   Since $J=3/2$ and $J=1/2$ are orthogonal when integrated over the production/decay polar angle $\theta_X$, the angle-averaged $J/\psi\,\Lambda$ spin density matrix across invariant mass $m = \sqrt{s}$ is the incoherent Breit–Wigner-weighted convex combination:
   $$\rho_{AB}(\sqrt{s}) = w_{3/2}(\sqrt{s})\,\rho_{AB}^{(3/2)} + w_{1/2}(\sqrt{s})\,\rho_{AB}^{(1/2)}, \qquad w_k(\sqrt{s}) = \frac{r_k\,|\mathrm{BW}_k(\sqrt{s})|^2}{\sum_j r_j\,|\mathrm{BW}_j(\sqrt{s})|^2}.$$
   As $\sqrt{s}$ scans across $[4442, 4482]\text{ MeV}$, $\mathcal{N}(\sqrt{s})$ jumps across $[0, 0.2981]$ with $|d\mathcal{N}/d\sqrt{s}|_{\max} = 103.95\text{ GeV}^{-1}$ and $\mathrm{Tr}(\rho^2)_{\min} = 0.1669$ for the LHCb two-peak $S$-wave scenario, and across $[0, 0.0624]$ with $|d\mathcal{N}/d\sqrt{s}|_{\max} = 12.38\text{ GeV}^{-1}$ and $\mathrm{Tr}(\rho^2)_{\min} = 0.2481$ for the `2504.07693` OBE two-pole scenario!
2. **Near-Threshold $\Xi_c\bar{D}$ Cusp ($P_{cs}(4338)$)**: Scanning $\sqrt{s} \in [4328, 4348]\text{ MeV}$ across the $\Xi_c^0\bar{D}^0$ ($4335.28\text{ MeV}$) and $\Xi_c^+ D^-$ ($4337.37\text{ MeV}$) thresholds in our relativistic triangle loop directly evaluates the physical cusp slope $d\mathcal{N}/d\sqrt{s}$ and $d(\Delta\Phi)/d\sqrt{s}$!

---

## 6. 4D Cramér–Rao Fisher Information and Minimum Effective Yield $N_{\text{eff}}^{3\sigma}$

For $N_{\text{eff}}$ signal events distributed according to $W(\Omega_\psi, \Omega_\Lambda; \vec{\theta})$ with $\vec{\theta} = (x, \Delta\Phi, P_x, P_y, P_z)$, the exact per-event $5\times 5$ Fisher information matrix is
$$\mathcal{I}_{ab}(\vec{\theta}) = \int d\Omega_\psi\, d\Omega_\Lambda\, \frac{1}{W(\Omega_\psi,\Omega_\Lambda;\vec{\theta})} \frac{\partial W}{\partial \theta_a}\frac{\partial W}{\partial \theta_b}.$$
For the 1D $J/\psi$ polar distribution alone at $x=1/3$, $\mathcal{I}_{xx}^{(1\text{D})} = 9/20 = 0.45$, yielding $\sigma_x^{(1\text{D})} = 1.491/\sqrt{N_{\text{eff}}}$. Evaluating the full 4D Fisher matrix on an exact Gauss–Legendre spherical quadrature grid and inverting $\Sigma = (N_{\text{eff}}\,\mathcal{I})^{-1}$ yields the exact Cramér–Rao bounds on $(x, \Delta\Phi, \vec{P})$ and — via Jacobian propagation and unbinned 4-body Monte Carlo verification — the minimum effective event count $N_{\text{eff}}^{3\sigma}$ needed for $3\sigma$ separation between competing models in LHCb Run 3 / Upgrade II.
