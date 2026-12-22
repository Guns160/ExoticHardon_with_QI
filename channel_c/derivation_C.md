# Channel C Analytical Derivation: $e^+e^- \to \gamma^*/\psi(4660)/Y(1^{--}) \to \Lambda_c^+\bar{\Lambda}_c^-$ ($2 \otimes 2$ Angle-Conditioned Mixed State)

## 1. Kinematics, Form-Factor Parameterization, and Sign Conventions

Consider exclusive charmed-baryon pair production in unpolarized $e^+e^-$ annihilation via a single timelike virtual photon / $J^{PC} = 1^{--}$ vector current:
$$e^+(p_+) + e^-(p_-) \to \gamma^*(q) \to \Lambda_c^+(p_1, s_1) + \bar{\Lambda}_c^-(p_2, s_2), \qquad q = p_1 + p_2, \quad s = q^2 \ge 4m_{\Lambda_c}^2.$$
In the center-of-mass (CM) frame, $p_1 = (E, \vec{p})$, $p_2 = (E, -\vec{p})$ with $E = \sqrt{s}/2$, $|\vec{p}| = E\beta$, $\beta = \sqrt{1 - 1/\tau}$, and dimensionless threshold ratio
$$\tau \equiv \frac{s}{4m_{\Lambda_c}^2} = \frac{E^2}{m_{\Lambda_c}^2} = \frac{1}{1-\beta^2} = \frac{1}{\kappa}, \qquad \kappa \equiv \frac{4m_{\Lambda_c}^2}{s} = 1 - \beta^2.$$

### 1.1 Hadronic Vector Current and Sachs Form Factors
The general Lorentz-covariant, $P$- and $C$-conserving electromagnetic / $1^{--}$ transition current for spin-$1/2$ baryons is
$$J^\mu(s_1, s_2) = \bar{u}(p_1, s_1) \left[ F_1(s)\gamma^\mu + \frac{i\sigma^{\mu\nu}q_\nu}{2m_{\Lambda_c}} F_2(s) \right] v(p_2, s_2), \qquad \sigma^{\mu\nu} = \frac{i}{2}[\gamma^\mu, \gamma^\nu].$$
Defining the complex Sachs electric and magnetic form factors
$$G_M(s) = F_1(s) + F_2(s), \qquad G_E(s) = F_1(s) + \tau F_2(s),$$
their inverse relations (for $\tau>1$) and threshold relation for finite $F_1,F_2$ are
$$F_1(s) = \frac{\tau G_M(s) - G_E(s)}{\tau - 1}, \qquad F_2(s) = \frac{G_E(s) - G_M(s)}{\tau - 1}, \qquad G_E(4m_{\Lambda_c}^2) = G_M(4m_{\Lambda_c}^2).$$
Equivalently, in terms of the total Pauli-to-Dirac ratio (distinct from a single pole residue ratio below) $\kappa_{\rm tot}(s) \equiv F_2(s)/F_1(s)$:
$$\frac{G_E(s)}{G_M(s)} = \frac{1 + \tau\,\kappa_{\rm tot}(s)}{1 + \kappa_{\rm tot}(s)} \equiv R(s)\,e^{i\Delta\Phi(s)}, \qquad R(s) \equiv \left|\frac{G_E(s)}{G_M(s)}\right|, \qquad \Delta\Phi(s) \equiv \arg\!\left(\frac{G_E(s)}{G_M(s)}\right).$$
The polar-angle distribution parameter $\alpha_\psi(s) \in [-1, 1]$ is defined by
$$\alpha_\psi(s) \equiv \frac{s|G_M(s)|^2 - 4m_{\Lambda_c}^2 |G_E(s)|^2}{s|G_M(s)|^2 + 4m_{\Lambda_c}^2 |G_E(s)|^2} = \frac{\tau - R(s)^2}{\tau + R(s)^2} = \frac{1 - \kappa R(s)^2}{1 + \kappa R(s)^2} = \frac{1 - r(s)^2}{1 + r(s)^2},$$
where the dimensionless amplitude ratio is
$$r(s) \equiv \frac{|G_E(s)|}{\sqrt{\tau}\,|G_M(s)|} = \frac{R(s)}{\sqrt{\tau}} = \sqrt{\frac{1 - \alpha_\psi(s)}{1 + \alpha_\psi(s)}}, \qquad \frac{2r(s)}{1+r(s)^2} = \sqrt{1 - \alpha_\psi(s)^2}.$$
The total Born cross section (including the Sommerfeld-Gamow-Sakharov Coulomb enhancement factor $C = y/(1-e^{-y})$ with $y = 2\pi\alpha_{\text{em}} m_{\Lambda_c}/(\beta\sqrt{s}) = \pi\alpha_{\text{em}}\sqrt{1-\beta^2}/\beta$) is
$$\sigma_{\text{Born}}(s) = \frac{4\pi\alpha_{\text{em}}^2 \beta C}{3s}\left( |G_M(s)|^2 + \frac{|G_E(s)|^2}{2\tau} \right) = \frac{4\pi\alpha_{\text{em}}^2 \beta C}{3s}\left(1 + \frac{1}{2\tau}\right) |G_{\text{eff}}(s)|^2.$$

### 1.2 Coordinate System and Reconciliation of Literature Conventions
We adopt the standard Fäldt-Kupsc / Perotti / Chen et al. (`arXiv:2407.19445`) CM helicity coordinate frame:
$$\hat{z} = \hat{p}_{\Lambda_c}, \qquad \hat{y} = \frac{\hat{p}_{\Lambda_c} \times \hat{p}_{e^-}}{|\hat{p}_{\Lambda_c} \times \hat{p}_{e^-}|}, \qquad \hat{x} = \hat{y} \times \hat{z},$$
where $\Theta \in (0, \pi)$ is the polar angle between $\hat{p}_{e^-}$ and $\hat{p}_{\Lambda_c}$, so $\hat{k} \equiv \hat{p}_{e^-} = (\sin\Theta, 0, \cos\Theta)$.

**Critical Sign-Convention Reconciliation across Papers (`literature/data_C.json`):**
1. **Relative phase $\Delta\Phi$ sign:** Chen et al. (`arXiv:2407.19445`, line 153) define $\Delta\Phi_{\text{Chen}} = \arg(G_E) - \arg(G_M)$, whereas BESIII PRX 2026 (`arXiv:2508.11400`, line 81) defines $\Delta\Phi_{\text{BESIII}} = \arg(G_M) - \arg(G_E) = -\Delta\Phi_{\text{Chen}}$, while simultaneously defining $\theta_0$ relative to the *positron* ($e^+$) beam rather than the electron ($e^-$) beam ($\theta_0 = \pi - \Theta \implies \sin\theta_0\cos\theta_0 = -\sin\Theta\cos\Theta$). In our unified convention ($\Delta\Phi = \arg(G_E/G_M)$, $\Theta = \angle(\hat{p}_{e^-}, \hat{p}_{\Lambda_c})$), the experimental BESIII `2508.11400` values satisfy:
   $$\sin\Delta\Phi_{\text{Chen}} = -\sin\Delta\Phi_{\text{BESIII}}, \qquad \text{so } \sin\Delta\Phi_{\text{BESIII}} < 0 \iff \sin(\arg G_E - \arg G_M) > 0.$$
   Crucially, as proved in Section 4, the following QI scalars ($\mathcal{N}, \mathcal{C}, m_{12}, \Delta\Theta_{\text{Bell}}, M_2$) depend on the phase only through $\sin^2\Delta\Phi$, so they are strictly invariant under the sign flip $\Delta\Phi \to -\Delta\Phi$ as well as under $\Delta\Phi \to \pi - \Delta\Phi$! When comparing $\sin\Delta\Phi$ directly against BESIII `2508.11400v4` Table III, we always match the exact BESIII sign convention $\sin\Delta\Phi_{\text{BESIII}} = \sin(\arg G_M - \arg G_E)$.
2. **Prose typo in `2508.11400`:** Lines 81 and 131 of `2508.11400` `draft.tex` inadvertently print $\alpha_0$ with an inverted numerator $(|G_E|^2(1-v^2) - |G_M|^2)/(\dots)$, whereas their tabulated numerical $\alpha_0$ values in v4 Table III (`-0.226` at 4600 MeV rising to `+0.746` at 4951 MeV) match the standard convention $\alpha_\psi = (1 - \kappa R^2)/(1 + \kappa R^2)$ of BESIII PRL 131, 191901 (`2307.07316`). We use the true tabulated $\alpha_0$ matching $\alpha_\psi = (1 - \kappa R^2)/(1 + \kappa R^2)$.
3. **Antibaryon rest-frame spin axes:** Using common CM-boosted axes $(\hat{x}_2, \hat{y}_2, \hat{z}_2) = (\hat{x}, \hat{y}, \hat{z})$ for both $\Lambda_c^+$ and $\bar{\Lambda}_c^-$ vs. the Perotti/Fäldt-Kupsc antibaryon frame $(\hat{x}, -\hat{y}, -\hat{z})$ differs only by a local Pauli rotation $I \otimes \sigma_x$ on $\bar{\Lambda}_c^-$ (which flips $P_y^{(2)}, C_{yy}, C_{zz}, C_{xz}$ signs). Because $I \otimes \sigma_x$ is a local single-qubit Clifford unitary, each listed QI observable ($\mathcal{N}, \mathcal{C}, m_{12}, \Delta\Theta_{\text{Bell}}, M_2$) is identically invariant between the two frames.

---

## 2. Exact Construction of the Angle-Conditioned $4 \times 4$ Spin Density Matrix $\rho(\sqrt{s}, \Theta)$

In the Dirac representation, boosting rest-frame spin eigenstates $\chi_{s_1}$ along $+\hat{z}$ for $\Lambda_c^+$ gives $u(p_1, s_1)$, and charge-conjugating rest-frame spin eigenstates boosted along $-\hat{z}$ gives $v(p_2, s_2) = i\gamma^2 u^*(p_2, s_2)$, which carries physical antiparticle spin $s_2$ along the common CM axes $(\hat{x}, \hat{y}, \hat{z})$ (verified symbolically: $-v^\dagger(0,s)\frac{\vec{\Sigma}}{2}v(0,s)/(v^\dagger v) = \vec{s}$).

Evaluating the spatial current vector $\vec{J}(s_1, s_2)$ in the two-qubit computational basis $\{|\uparrow\uparrow\rangle, |\uparrow\downarrow\rangle, |\downarrow\uparrow\rangle, |\downarrow\downarrow\rangle\}$ (quantized along $\hat{z}$) yields exactly:
$$J^x = 2E G_M \begin{pmatrix} 1 \\ 0 \\ 0 \\ -1 \end{pmatrix}, \qquad J^y = -2i E G_M \begin{pmatrix} 1 \\ 0 \\ 0 \\ 1 \end{pmatrix}, \qquad J^z = -2m_{\Lambda_c} G_E \begin{pmatrix} 0 \\ 1 \\ 1 \\ 0 \end{pmatrix}.$$
Notice that the spin-singlet state $|\Psi^-\rangle = \frac{1}{\sqrt{2}}(|\uparrow\downarrow\rangle - |\downarrow\uparrow\rangle)$ decouples identically ($J^\mu(\Psi^-) = 0$) by $C$-parity ($J^{PC} = 1^{--}$ couples purely to the $S=1$ spin-triplet subspace $\text{span}\{|\Phi^+\rangle, |\Phi^-\rangle, |\Psi^+\rangle\}$).

### 2.1 Contraction with the Ultrarelativistic $e^+e^-$ Leptonic Tensor (Rank-2 Decomposition)
For unpolarized ultrarelativistic $e^+e^-$ beams ($m_e \to 0$), helicity conservation forces the virtual photon into the incoherent $M_J = \pm 1$ tensor-aligned mixture orthogonal to $\hat{k} = (\sin\Theta, 0, \cos\Theta)$:
$$L_{ij}(\Theta) \propto \delta_{ij} - \hat{k}_i \hat{k}_j = \epsilon_{\perp,i}\epsilon_{\perp,j} + \epsilon_{\parallel,i}(\Theta)\epsilon_{\parallel,j}(\Theta),$$
with orthonormal linear polarization vectors $\vec{\epsilon}_\perp = (0, 1, 0)$ and $\vec{\epsilon}_\parallel(\Theta) = (\cos\Theta, 0, -\sin\Theta)$. Contracting $\rho_{\text{un}}(\Theta) = \sum_{i,j} L_{ij}(\Theta) |J^i\rangle\langle J^j|$ immediately exposes the **spectral decomposition of rank at most two** of the normalized $\Lambda_c^+\bar{\Lambda}_c^-$ spin density matrix:
$$\rho(\alpha_\psi, \Delta\Phi, \Theta) = w_\perp(\Theta)\,|\Phi^+\rangle\langle\Phi^+| + w_\parallel(\Theta)\,|\chi_\parallel(\Theta)\rangle\langle\chi_\parallel(\Theta)|,$$
where the two mutually orthogonal pure states ($\langle\Phi^+|\chi_\parallel(\Theta)\rangle = 0$) are
$$|\Phi^+\rangle = \frac{|\uparrow\uparrow\rangle + |\downarrow\downarrow\rangle}{\sqrt{2}}, \qquad |\chi_\parallel(\Theta)\rangle = \frac{\cos\Theta\,|\Phi^-\rangle + r\,e^{i\Delta\Phi}\sin\Theta\,|\Psi^+\rangle}{\sqrt{\cos^2\Theta + r^2\sin^2\Theta}},$$
with exact normalized eigenvalues (weights)
$$w_\perp(\Theta) = \frac{1 + \alpha_\psi}{2(1 + \alpha_\psi\cos^2\Theta)}, \qquad w_\parallel(\Theta) = \frac{1 + \alpha_\psi\cos 2\Theta}{2(1 + \alpha_\psi\cos^2\Theta)} = 1 - w_\perp(\Theta).$$
These ratios assume nonzero denominators. If one form factor vanishes, the relative phase is undefined; the state follows by continuity in the Pauli coefficients below. A zero-weight ket need not be normalized. At $\alpha_\psi=-1$ and $\Theta=0,\pi$ the rate vanishes, so there is **no conditional state**. At nonzero rate the collinear formulas describe limits in the chosen axes. The state has rank at most two, and purity
$$\mathrm{Tr}(\rho^2) = w_\perp^2 + w_\parallel^2 = \frac{(1 + \alpha_\psi)^2 + (1 + \alpha_\psi\cos 2\Theta)^2}{4(1 + \alpha_\psi\cos^2\Theta)^2}.$$

### 2.2 Exact Bloch-Fano Decomposition ($P_y$ and $C_{ij}$)
Expanding $\rho(\Theta) = \frac{1}{4}\left(I\otimes I + \sum_i P_i^{(1)}\sigma_i\otimes I + \sum_j P_j^{(2)}I\otimes\sigma_j + \sum_{i,j} C_{ij}\,\sigma_i\otimes\sigma_j\right)$ with $I_0(\Theta) \equiv 1 + \alpha_\psi\cos^2\Theta$, every non-vanishing coefficient is exact:
$$P_y^{(1)}(\Theta) = P_y^{(2)}(\Theta) = P_y(\Theta) = \frac{\sqrt{1 - \alpha_\psi^2}\,\sin\Delta\Phi\,\sin\Theta\cos\Theta}{1 + \alpha_\psi\cos^2\Theta},$$
$$C_{xx}(\Theta) = \frac{\sin^2\Theta}{1 + \alpha_\psi\cos^2\Theta}, \qquad C_{yy}(\Theta) = \frac{-\alpha_\psi\sin^2\Theta}{1 + \alpha_\psi\cos^2\Theta}, \qquad C_{zz}(\Theta) = \frac{\alpha_\psi + \cos^2\Theta}{1 + \alpha_\psi\cos^2\Theta},$$
$$C_{xz}(\Theta) = C_{zx}(\Theta) = \frac{\sqrt{1 - \alpha_\psi^2}\,\cos\Delta\Phi\,\sin\Theta\cos\Theta}{1 + \alpha_\psi\cos^2\Theta},$$
with $P_x = P_z = C_{xy} = C_{yx} = C_{yz} = C_{zy} = 0$ identically by parity conservation in strong/EM production.
*(In the Perotti/Fäldt-Kupsc antibaryon frame $(\hat{x}, -\hat{y}, -\hat{z})$, $P_y^{(2)} = -P_y$, $C_{yy} = +\alpha_\psi\sin^2\Theta/I_0$, $C_{zz} = -(\alpha_\psi+\cos^2\Theta)/I_0$, $C_{xz} = -C_{zx} = -\sqrt{1-\alpha_\psi^2}\cos\Delta\Phi\sin\Theta\cos\Theta/I_0$.)*

### 2.3 Full-angle averaging with uniform or efficiency-corrected acceptance

In the event-defined axes of §1.2, average the **state** with weight $I_0(\Theta)\sin\Theta\,d\Theta$, not the nonlinear QI scalars. Forward–backward symmetry alone cancels $P_y$ and $C_{xz}$, removing the phase dependence. The following even moments additionally assume **uniform or efficiency-corrected acceptance**. Writing $a=\alpha_\psi$, the diagonal correlations and Bell probabilities are

$$
\begin{aligned}
(\langle C_{xx}\rangle,\langle C_{yy}\rangle,\langle C_{zz}\rangle)&=\frac{(2,-2a,1+3a)}{3+a},\\
(p_{\Phi^+},p_{\Phi^-},p_{\Psi^+},p_{\Psi^-})&=\frac{(3(1+a),1+a,2(1-a),0)}{2(3+a)}.
\end{aligned}
$$

Thus the averaged state is separable **only** for $-1/3\le a\le 0$ (all Bell weights at most $1/2$). The sum of the two largest squared correlations is at most 1 for $1-\sqrt{8/3}\le a\le 1/\sqrt{2}$. The intervals need not hold even for symmetric but nonuniform acceptance. For example, weighting by an additional $\sin^2\Theta$ gives diagonal correlations $(4,-4a,1+5a)/(5+a)$ and separability only for $-1/5\le a\le 0$. At $a=-0.226$ the uniform average is separable, the latter weighted average has $\mathcal C\simeq0.02723$, and $\mathcal C(\pi/2)=0.226$.

---

## 3. Exact Closed-Form Quantum Information Observables for Arbitrary $(\alpha_\psi, \Delta\Phi, \Theta)$

### 3.1 Wootters Concurrence $\mathcal{C}(\alpha_\psi, \Delta\Phi, \Theta)$
Under the Wootters spin-flip $\tilde{\rho} = (\sigma_y\otimes\sigma_y)\rho^*(\sigma_y\otimes\sigma_y)$, the Bell states satisfy $(\sigma_y\otimes\sigma_y)|\Phi^+\rangle = -|\Phi^+\rangle$, $(\sigma_y\otimes\sigma_y)|\Phi^-\rangle = +|\Phi^-\rangle$, $(\sigma_y\otimes\sigma_y)|\Psi^+\rangle = +|\Psi^+\rangle$. The range of $R=\rho\tilde\rho$ is contained in the support of $\rho$. Its restriction to that support is diagonal in the two indicated kets when both weights are nonzero. Write $|\chi_\parallel\rangle=c_1|\Phi^-\rangle+c_2 e^{i\Delta\Phi}|\Psi^+\rangle$ with real $c_1,c_2$ from §2.1. Label the square roots of the eigenvalues of $R$ without ordering:
- On $|\Phi^+\rangle$: $R|\Phi^+\rangle = w_\perp^2 |\Phi^+\rangle \implies \lambda_1 = w_\perp(\Theta) = \frac{1 + \alpha_\psi}{2 I_0(\Theta)}$.
- On $|\chi_\parallel(\Theta)\rangle$: $|\tilde{\chi}_\parallel\rangle = (\sigma_y\otimes\sigma_y)|\chi_\parallel^*\rangle$ satisfies $|\langle\chi_\parallel|\tilde{\chi}_\parallel\rangle|^2 = 1 - 4 c_1^2 c_2^2 \sin^2\Delta\Phi$, giving
$$\lambda_2 = \frac{\sqrt{(1 + \alpha_\psi\cos 2\Theta)^2 - (1 - \alpha_\psi^2)\sin^2(2\Theta)\sin^2\Delta\Phi}}{2 I_0(\Theta)}, \qquad \lambda_3 = \lambda_4 = 0.$$
Where $I_0>0$, the Wootters concurrence follows (including rank-one limits):
$$\mathcal{C}(\alpha_\psi, \Delta\Phi, \Theta) = |\lambda_1 - \lambda_2| = \frac{\left|\, (1 + \alpha_\psi) - \sqrt{(1 + \alpha_\psi\cos 2\Theta)^2 - (1 - \alpha_\psi^2)\sin^2(2\Theta)\sin^2\Delta\Phi}\, \right|}{2(1 + \alpha_\psi\cos^2\Theta)}.$$

### 3.2 Negativity $\mathcal{N}(\alpha_\psi, \Delta\Phi, \Theta)$ and Exact Separability Locus
Taking the partial transpose $\rho^{T_A}$ flips $\sigma_y \otimes I \to -\sigma_y \otimes I$ and $\sigma_y \otimes \sigma_y \to -\sigma_y \otimes \sigma_y$. Symbolic factorization of the characteristic polynomial of $4I_0(\Theta)\rho^{T_A}(\Theta)$ yields an **exact product of two quadratics**:
$$\det\!\left(4I_0\rho^{T_A} - \lambda I_4\right) = \Big[\lambda^2 - 2(1+\alpha_\psi)\lambda + K\Big]\Big[\lambda^2 - 2(1+\alpha_\psi\cos 2\Theta)\lambda - K\Big],$$
where the exact separability discriminant is
$$K(\alpha_\psi, \Delta\Phi, \Theta) \equiv 4\sin^2\Theta\Big[\alpha_\psi + \cos^2\Theta\big(\sin^2\Delta\Phi + \alpha_\psi^2\cos^2\Delta\Phi\big)\Big].$$
Since $1+\alpha_\psi \ge 0$ and $1+\alpha_\psi\cos 2\Theta \ge 0$, at most one eigenvalue of $\rho^{T_A}$ can be negative, determined uniquely by the sign of $K$:
$$\mathcal{N}(\alpha_\psi, \Delta\Phi, \Theta) = \begin{cases} \displaystyle\frac{\sqrt{(1 + \alpha_\psi\cos 2\Theta)^2 + K} - (1 + \alpha_\psi\cos 2\Theta)}{4(1 + \alpha_\psi\cos^2\Theta)}, & K \ge 0, \\[10pt] \displaystyle\frac{\sqrt{(1 + \alpha_\psi)^2 + |K|} - (1 + \alpha_\psi)}{4(1 + \alpha_\psi\cos^2\Theta)}, & K < 0. \end{cases}$$
**Exact Separability Condition:** For $\Theta \in (0, \pi)$, $\mathcal{N} = \mathcal{C} = 0 \iff K = 0 \iff \alpha_\psi + \cos^2\Theta(\sin^2\Delta\Phi + \alpha_\psi^2\cos^2\Delta\Phi) = 0$.
- For $\alpha_\psi > 0$: $K > 0$ everywhere on $(0, \pi)$ — the state is strictly entangled at every non-collinear scattering angle.
- At $a=0$, $K=\sin^2(2\Theta)\sin^2\Delta\Phi$. The state is separable at $\pi/2$, and entangled at $\pi/4$ if $\sin\Delta\Phi\ne 0$. This is a limiting case, **not** the measured value $a=+0.008$ at 4.6612 GeV.
- For $-1<a<0$, write $q=\sin^2\Delta\Phi$. The two interior solutions require

$$
0<\cos^2\Theta_0=\frac{-a}{a^2+(1-a^2)q}<1
\quad\Longleftrightarrow\quad (1-a^2)q>-a(1+a)
\quad\Longleftrightarrow\quad q>\frac{-a}{1-a}.
$$

Equality places the solutions at the excluded collinear endpoints. At $a=-1$, $K=-4\sin^4\Theta$ and the positive-rate state is $|\Psi^+\rangle$; there is no interior separable angle.

### 3.3 Horodecki $m_{12}(\alpha_\psi, \Delta\Phi, \Theta)$ and Bell Nonlocality Angular Window $\Delta\Theta_{\text{Bell}}$
The correlation matrix $C$ is block-diagonal with $C_{yy}$ isolated and a $2 \times 2$ symmetric block $M = \begin{pmatrix} C_{xx} & C_{xz} \\ C_{xz} & C_{zz} \end{pmatrix}$ whose eigenvalues are
$$e_\pm(\Theta) = \frac{1 + \alpha_\psi \pm \sqrt{(\cos 2\Theta + \alpha_\psi)^2 + (1-\alpha_\psi^2)\sin^2(2\Theta)\cos^2\Delta\Phi}}{2(1 + \alpha_\psi\cos^2\Theta)}.$$
The eigenvalues of $C^T C$ are $\mu_+ = e_+^2$, $\mu_- = e_-^2$, and $\mu_y = C_{yy}^2 = \frac{\alpha_\psi^2\sin^4\Theta}{I_0^2}$. The nonnegative trace of the $xz$ block implies $e_+\ge |e_-|$; the Rayleigh bound $e_+\ge C_{xx}\ge |C_{yy}|$ gives the other ordering. Thus

$$
m_{12}=e_+^2+\max(e_-^2,C_{yy}^2).
$$

Set $x=\sin^2\Theta/I_0$, $y=(1+a)\cos^2\Theta/I_0=1-x$ and $p=P_y^2=(1-a)xyq$. Then $\operatorname{tr}M=1+ax$ and $D=\det M=ax+p=K/(4I_0^2)$. For all signs of $a$,

$$
e_+^2+e_-^2=1+a^2 x^2-2p.
$$

For $a\ge 0$, $e_+\le 1$ (the characteristic polynomial at 1 equals $p\ge0$ and the trace is at most 2), so $e_-\ge ax$. The window is the width of $\{\Theta\in(0,\pi):m_{12}>1\}$, i.e. a property of the reconstructed state, not a Bell experiment. For $a>0$,

$$
\Delta\Theta_{\rm Bell}=2\operatorname{atan2}\big(a,\sqrt{2(1-a^2)}\,|\sin\Delta\Phi|\big).
$$

At $a=0$ the strict violation window is empty even if $q=0$. For $a\ne0$ and $q=0$ or for $|a|=1$, its width is $\pi$.

For $-1<a<0$ and $q>0$, put $b=-a$, $t=bx$, $w=\sqrt{1-t^2}$. The second candidate $e_+^2+t^2$ exceeds 1 iff $e_+>w$. Since $w\ge (1-t)/2$, evaluating the characteristic polynomial at $w$ yields

$$
p<t^2h(t),\qquad h(t)=\frac{t+w}{1+w}.
$$

Here $1/2\le h(t)\le 1$, so this includes the other candidate's condition $p<t^2/2$. For $u=|\Theta-\pi/2|$ set $z=\sqrt{(1-b^2)q}\tan u/b$. Then $p/t^2=z^2$ and

$$
t=\frac{b(1+b)q}{(1+b)q+b^2z^2}.
$$

The boundary is unique: $z^2$ increases while $h(t(z))$ decreases. The code bisects $z\in[1/\sqrt{2},1]$ for 52 iterations and returns twice the boundary angle $u$, avoiding cancellation in $m_{12}-1$ and an artificial lower angular cutoff. The scalar and array APIs use the same solver.

### 3.4 Mixed-state Pauli-moment diagnostic $M_2$
We use the Pauli basis and normalization of `common/qi_observables.py`, with $\sum_{P \in \mathcal{G}_2 \otimes \mathcal{G}_2} |\mathrm{Tr}(\rho P)|^2 = 4\mathrm{Tr}(\rho^2)$:
$$M_2(\rho) = -\ln\!\left(\frac{\sum_{P \in \mathcal{G}_2 \otimes \mathcal{G}_2} |\mathrm{Tr}(\rho P)|^4}{4\,\mathrm{Tr}(\rho^2)}\right) = -\ln\!\left(\frac{1 + 2P_y^4 + C_{xx}^4 + C_{yy}^4 + C_{zz}^4 + 2C_{xz}^4}{1 + 2P_y^2 + C_{xx}^2 + C_{yy}^2 + C_{zz}^2 + 2C_{xz}^2}\right) \ge 0.$$
Because $P_y^4 + C_{xz}^4 = \frac{(1-\alpha_\psi^2)^2 \sin^4(2\Theta)}{16 I_0^4}\big(\sin^4\Delta\Phi + \cos^4\Delta\Phi\big)$ and $\sin^4\Delta\Phi + \cos^4\Delta\Phi = 1 - 2\sin^2\Delta\Phi(1-\sin^2\Delta\Phi)$, $M_2$ is also a pure algebraic function of $(\alpha_\psi, \sin^2\Delta\Phi, \Theta)$, vanishing iff $|\mathrm{Tr}(\rho P)| \in \{0,1\}\,\forall P$.

> For mixed states this is a diagnostic in the chosen Pauli axes, not a faithful magic monotone. In particular, mixtures of stabilizer states need not yield zero. Replacing the denominator by $d\,\mathrm{Tr}(\rho^2)^2$ would add $\ln\mathrm{Tr}(\rho^2)\le0$ to the reported quantity.

### 3.5 Specializations at $\Theta = \pi/2$ and $\Theta = \pi/4$, and Energy Dispersion Slopes
**At $\Theta = \pi/2$** ($\cos\Theta = 0, \sin\Theta = 1, I_0 = 1$):
$$\rho(\pi/2) = \frac{1+\alpha_\psi}{2}|\Phi^+\rangle\langle\Phi^+| + \frac{1-\alpha_\psi}{2}|\Psi^+\rangle\langle\Psi^+|,$$
which is a **Bell-diagonal mixture completely independent of $\Delta\Phi$**, yielding:
$$\mathcal{N}(\pi/2) = \frac{|\alpha_\psi|}{2}, \qquad \mathcal{C}(\pi/2) = |\alpha_\psi|, \qquad m_{12}(\pi/2) = 1 + \alpha_\psi^2, \qquad M_2(\pi/2) = \ln\!\left(\frac{1 + \alpha_\psi^2}{1 + \alpha_\psi^4}\right).$$
Consequently, the $\Theta = \pi/2$ energy dispersion slopes are simply:
$$\frac{d\mathcal{C}(\pi/2)}{d\sqrt{s}} = \mathrm{sgn}(\alpha_\psi)\,\frac{d\alpha_\psi}{d\sqrt{s}}, \qquad \frac{d\mathcal{N}(\pi/2)}{d\sqrt{s}} = \frac{1}{2}\,\mathrm{sgn}(\alpha_\psi)\,\frac{d\alpha_\psi}{d\sqrt{s}} \qquad (\alpha_\psi \neq 0),$$
so a smooth $\alpha_\psi(\sqrt{s})$ crossing zero with nonzero slope gives a cusp in the concurrence. A data point consistent with zero does not locate an exact crossing.

**At $\Theta = \pi/4$** ($\sin\Theta = \cos\Theta = 1/\sqrt{2}$, $\cos 2\Theta = 0$, $\sin 2\Theta = 1$, $I_0 = 1 + \alpha_\psi/2$, an angle with nonzero $\sin\Theta\cos\Theta$):
$$\mathcal{C}(\pi/4) = \frac{\left|(1 + \alpha_\psi) - \sqrt{1 - (1-\alpha_\psi^2)\sin^2\Delta\Phi}\right|}{2 + \alpha_\psi},$$
$$K(\pi/4) = 2\alpha_\psi + \sin^2\Delta\Phi + \alpha_\psi^2(1 - \sin^2\Delta\Phi), \qquad \mathcal{N}(\pi/4) = \begin{cases} \dfrac{\sqrt{1 + K(\pi/4)} - 1}{4 + 2\alpha_\psi}, & K(\pi/4) \ge 0, \\[8pt] \dfrac{\sqrt{(1+\alpha_\psi)^2 + |K(\pi/4)|} - (1+\alpha_\psi)}{4 + 2\alpha_\psi}, & K(\pi/4) < 0. \end{cases}$$
The $\Theta = \pi/4$ energy dispersion slopes $d\mathcal{C}(\pi/4)/d\sqrt{s}$ and $d\mathcal{N}(\pi/4)/d\sqrt{s}$ where differentiable combine $d\alpha_\psi/d\sqrt{s}$ and $d(\sin^2\Delta\Phi)/d\sqrt{s}$:
$$\frac{d\mathcal{C}(\pi/4)}{d\sqrt{s}} = \frac{\partial\mathcal{C}(\pi/4)}{\partial\alpha_\psi}\frac{d\alpha_\psi}{d\sqrt{s}} + \frac{\partial\mathcal{C}(\pi/4)}{\partial(\sin^2\Delta\Phi)}\frac{d(\sin^2\Delta\Phi)}{d\sqrt{s}},$$
with $\dfrac{\partial\mathcal{C}(\pi/4)}{\partial(\sin^2\Delta\Phi)} = \mathrm{sgn}(\lambda_1 - \lambda_2)\,\dfrac{1-\alpha_\psi^2}{2(2+\alpha_\psi)\sqrt{1-(1-\alpha_\psi^2)\sin^2\Delta\Phi}}$, away from zeros of the square root and the cusp. The code reports finite differences between energies, not point derivatives.

---

## 4. Gap-C Branch Degeneracy Theorem ($\Delta\Phi \leftrightarrow \pi - \Delta\Phi$, Sign of $\cos\Delta\Phi$)

BESIII `2508.11400` supplies single-tag estimates of $(\alpha_0,\sin\Delta\Phi_{\rm BESIII})$ at 13 energies. These do not determine the sign of $\cos\Delta\Phi$ when the two branches are distinct.

### Theorem C.1 (Complete $\Delta\Phi$-Blindness at $\Theta = \pi/2$)
*At $\Theta = \pi/2$, the leptonic tensor $L_{ij}(\pi/2) = \mathrm{diag}(0, 1, 1)$ has $L_{xz} = L_{yz} = 0$, eliminating all interference between $J^y \propto G_M$ and $J^z \propto G_E$. Consequently, $\rho(\pi/2)$ is identically independent of $\Delta\Phi$ (both $\sin\Delta\Phi$ and $\cos\Delta\Phi$), and the four angle-local scalars in §3.5 at $\Theta = \pi/2$ are single-parameter functions of $|\alpha_\psi|$ alone.*

### Theorem C.2 (Exact $\cos\Delta\Phi$-Sign Invariance where the conditional state exists)
*For every $(\alpha_\psi, \Delta\Phi, \Theta) \in [-1,1] \times [-\pi,\pi] \times [0,\pi]$ with $I_0>0$, the two quadrant branches $\Delta\Phi$ and $\pi - \Delta\Phi$ (which share identical $\sin\Delta\Phi$ and opposite $\cos\Delta\Phi$) are related by the exact anti-unitary local-Clifford equivalence:*
$$\rho(\alpha_\psi, \pi - \Delta\Phi, \Theta) = (\sigma_x \otimes \sigma_x)\,\rho(\alpha_\psi, \Delta\Phi, \Theta)^T\,(\sigma_x \otimes \sigma_x).$$
**Proof:** In the $\sigma_z$ computational basis, $\sigma_x^T = +\sigma_x$, $\sigma_y^T = -\sigma_y$, $\sigma_z^T = +\sigma_z$. Conjugating by $\sigma_x$ yields $\sigma_x \sigma_x^T \sigma_x = +\sigma_x$, $\sigma_x \sigma_y^T \sigma_x = +\sigma_y$, and $\sigma_x \sigma_z^T \sigma_x = -\sigma_z$. Acting on the Bloch-Fano expansion of $\rho(\Theta)$ preserves $P_y$, $C_{xx}$, $C_{yy}$, $C_{zz}$ identically and flips only $C_{xz} \to -C_{xz}$, $C_{zx} \to -C_{zx}$, which is precisely the transformation $\cos\Delta\Phi \to -\cos\Delta\Phi$ at fixed $\sin\Delta\Phi$. $\blacksquare$

The transpose followed by the local Clifford conjugation preserves the spectra relevant to negativity and concurrence, the singular values of $C$ and the absolute Pauli moments. Thus $\mathcal N$, $\mathcal C$, $m_{12}$, the CHSH window and $M_2$ are invariant. This is a statement about the given production model, not about experimental uncertainty. For nonzero $C_{xz}$ the sign flip changes the state and can affect optimal measurement axes. Double-tag correlations could then select a branch. At zero interference the branches are indistinguishable in this state, and at $|\sin\Delta\Phi|=1$ there are not two distinct branches.

---

## 5. Parameterizations in $(G_E,G_M)$ space

The names $H_{C1}$–$H_{C4}$ label phenomenological parameterizations, not unique microscopic predictions. Each fit includes a continuum. We use the 16 cross sections in `2307.07316` and the 13 pairs in `2508.11400`, not additional ratios derived from the same angular coefficients.

### 5.1 Partial-Wave ($^3S_1, ^3D_1$) Mapping to the Pauli/Dirac Ratio $\kappa_R = F_2/F_1$
In Jacob-Wick $LS$ recoupling for $1^{--} \to \Lambda_c^+\bar{\Lambda}_c^-$, the Sachs form factors decompose into $^3S_1$ ($A_S$) and $^3D_1$ ($A_D$) partial waves as
$$\sqrt{\tau}\,G_M(s) = \frac{A_S + A_D/\sqrt{2}}{\sqrt{3}}, \qquad G_E(s) = \frac{A_S - \sqrt{2}\,A_D}{\sqrt{3}}.$$
This yields three sharp partial-wave benchmarks for a resonant vertex $\kappa_R \equiv F_2^{\text{res}}/F_1^{\text{res}}$ (evaluated at $\sqrt{s} = 4.6612\text{ GeV}$, where $\tau = 1.03898$):
- **Pure $^3S_1$ ($A_D = 0$):** $G_E = +\sqrt{\tau}\,G_M \implies \alpha_\psi = 0$ (isotropic), $\kappa_R(^3S_1) = +\frac{1}{\sqrt{\tau}} = +0.9811$.
- **Pure Dirac $\gamma^\mu$ reference:** $\kappa_R = 0 \implies G_E = G_M$, $\alpha_\psi = (\tau-1)/(\tau+1) > 0$.
- **Pure $^3D_1$ ($A_S = 0$):** $G_E = -2\sqrt{\tau}\,G_M \implies \alpha_\psi = -3/5$, $\kappa_R(^3D_1) = -\frac{1 + 2\sqrt{\tau}}{\tau + 2\sqrt{\tau}} = -0.9873$.

### 5.2 Models, identifiable directions and bounds

1. **$H_{C1}$, extended VMD.** `model_H_C1_vmd` implements the four propagators and dipole $g=(1-\gamma s)^{-2}$ from `2407.19445`. In the zero-width normalization convention $f_1=1-\sum_i\beta_i$, $f_2=\hat\mu_{\Lambda_c}-1-\sum_{i=2}^4\alpha_i$, with $\hat\mu_{\Lambda_c}=0.24 M_{\Lambda_c}/m_p\simeq0.584852$. $H_{C1a}$ uses the nine rounded published constants, fitting **zero** parameters here. $H_{C1b}$ refits all nine. In all VMD-based searches, $0.05\le\gamma\le0.50$ GeV$^{-2}$ keeps the intrinsic dipole pole below threshold on the branch containing the published point: $1/(4M_{\Lambda_c}^2)\simeq0.04782$ GeV$^{-2}$. Further bounds are $0\le g_{\Lambda_c}\le5$ and $[-10,10]$ on independently varied real pole coefficients.
2. **$H_{C2}$, Flatté plus FSI.** Replace the second pole by the coupled-channel template in `_molecule_amplitudes` with $D_s^*\bar D_{s1}(2536)$ threshold 4.64731 GeV, $g_{D_s}^2\in[0.05,3]$ GeV and $M_{\rm mol}\in[4.61,4.70]$ GeV. The additional real $c_{\rm FSI}\in[-3,3]$ enters only via

$$
\begin{aligned}
G_E&=G_E^{(0)}e^{i c_{\rm FSI}\beta},\qquad G_M=G_M^{(0)},\\
|G_E|^2&=|G_E^{(0)}|^2,\quad
\partial_{c_{\rm FSI}}(\sigma_{\rm Born},\alpha_0)=0,\\
\sin\Delta\Phi_{\rm BESIII}&=\sin(\Delta\Phi_{\rm BESIII}^{(0)}-c_{\rm FSI}\beta).
\end{aligned}
$$

   Thus the 29-component objective is exactly flat in this direction. Its residuals are computed directly from the two moduli with **11** parameters, omitting the phase before differentiation or generating starts. There is no estimate, prediction of a phase-dependent quantity or assigned significance from this calibration. The 42-component fit retains **12** parameters. This is a phenomenological phase prescription, not an analytic continuation of the same finite $F_1,F_2$ through threshold.
3. **$H_{C3,\mathrm{1res}}$**, a single pole with smooth dipole background. The dipole scale is $0.5$–$10$ GeV, $c_1\in[0,200]$, $c_2\in[-200,200]$, $\phi_{\rm bg}\in[-\pi/2,\pi/2]$, $c_R\in[0,100]$, $\phi_R\in[-\pi,\pi]$, $\kappa_R\in[-2,2]$, $M_R\in[4.60,4.72]$ GeV and $\Gamma_R\in[0.03,0.25]$ GeV. Fixing the common sign by $c_1\ge0$ and removing a redundant half-period of $\phi_{\rm bg}$ with signed $c_2$ leaves the observable family unchanged. Phase coordinates lose meaning at zero amplitude.
4. **Matched-baseline hypotheses.** Set $\alpha_2=\kappa_R\beta_2$. $H_{C3b}$ fits the real and imaginary parts in $[-5,5]$ each. Its $f_2$ uses $\operatorname{Re}\alpha_2$ only; this is a timelike ansatz, not an exact complex zero-momentum normalization. The real slice reproduces $H_{C1b}$ when $\beta_2\ne0$ and the ratio lies inside the bounds. At $\beta_2=0$ the ratio is unidentified. For $H_{C4}$ we **assume** real $|\kappa_R|\le0.35$; this bound does not follow from HQSS alone. The separate profile fixes real $\kappa_R$ at 19 grid values from $-1.5$ to $1.5$ and refits eight nuisance parameters. A grid minimum is neither a continuous optimum nor a confidence interval. The reference ratios in §5.1 concern a single vertex, not the full interfering amplitude.

### 5.3 Objectives and interpretation

Write $r_i=(f_i-y_i)/\sqrt{u_{i,\mathrm{stat}}^2+u_{i,\mathrm{syst}}^2}$. `cal29` minimizes $\sum r_i^2$ for the cross sections and angular asymmetries only. Its starting points never use the phase measurements or 42-component fit. `glo42` adds the 13 sine measurements. Experimental correlations between the two angular estimates, between energies and between analyses are unknown, not established to vanish. The fixed published benchmark also reuses earlier data. The count $n-p$ is nominal bookkeeping on the scored subset, not a calibrated reference distribution for data reuse, constrained fits, model selection or partial sums.

Bounded SciPy least squares uses Jacobian scaling, starts exploring different interference branches and checks successful termination, finite output and bounds at **each** start. Some initial branches were identified in exploratory refits of the corresponding data. Perturbations preserve approximate cancellations in $G_M$ initially, not as fit constraints. We report the smallest objective found with no guarantee of global optimality. Different basins, weak directions and active bounds preclude interpreting an inverse Hessian with clipped draws as a confidence region. The full Chen covariance is unavailable; no rescaled substitute is used.

For descriptive QI propagation, perturb each measured pair independently 10,000 times with Gaussian errors as above, projecting each draw to $[-1,1]$ before transformation. Projection creates boundary masses. The JSON includes projection counts, plug-in values, moments and quantiles. At each energy $i$ let $Q_i=(\mathcal C(\pi/4),m_{12}(\pi/4))$, $\bar Q_i$ the propagated mean and $S_i$ the sample covariance. The diagnostic

$$
D^2=\sum_i (Q_i^{\rm model}-\bar Q_i)^T S_i^{-1}(Q_i^{\rm model}-\bar Q_i)
$$

uses the per-energy covariance without an added ridge. Singular covariance is an error. The individual standardized squared distances use propagated standard deviations. Neither these nonlinear distances nor the finite-difference slopes are extra independent measurements. They are **not** added to the raw objective or converted to significance. A separate null-based calibration uses its own metric; see `verification/calibrate_channel_c.py`.

The numerical checks in `verify_analytical_vs_qi_core` compare 200 sampled triples to `common/qi_observables.py` with a $10^{-11}$ absolute tolerance, not a uniform error bound over parameter space. `test_channel_c.py` also checks limiting cases and the blind-fit null direction.
