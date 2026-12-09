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
their inverse relations and threshold analyticity constraint are
$$F_1(s) = \frac{\tau G_M(s) - G_E(s)}{\tau - 1}, \qquad F_2(s) = \frac{G_E(s) - G_M(s)}{\tau - 1}, \qquad G_E(4m_{\Lambda_c}^2) = G_M(4m_{\Lambda_c}^2).$$
Equivalently, in terms of the effective Pauli-to-Dirac vertex ratio $\kappa_R(s) \equiv F_2(s)/F_1(s)$:
$$\frac{G_E(s)}{G_M(s)} = \frac{1 + \tau\,\kappa_R(s)}{1 + \kappa_R(s)} \equiv R(s)\,e^{i\Delta\Phi(s)}, \qquad R(s) \equiv \left|\frac{G_E(s)}{G_M(s)}\right|, \qquad \Delta\Phi(s) \equiv \arg\!\left(\frac{G_E(s)}{G_M(s)}\right).$$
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
   Crucially, as proved in Section 4, all 4 QI observables ($\mathcal{N}, \mathcal{C}, m_{12}, \Delta\Theta_{\text{Bell}}, M_2$) depend **only on $\sin^2\Delta\Phi$**, so they are strictly invariant under the sign flip $\Delta\Phi \to -\Delta\Phi$ as well as under $\Delta\Phi \to \pi - \Delta\Phi$! When comparing $\sin\Delta\Phi$ directly against BESIII Table II, we always match the exact BESIII sign convention $\sin\Delta\Phi_{\text{BESIII}} = \sin(\arg G_M - \arg G_E)$.
2. **Prose typo in `2508.11400`:** Lines 81 and 131 of `2508.11400` `draft.tex` inadvertently print $\alpha_0$ with an inverted numerator $(|G_E|^2(1-v^2) - |G_M|^2)/(\dots)$, whereas their tabulated numerical $\alpha_0$ values in Table II (`-0.226` at 4600 MeV rising to `+0.746` at 4951 MeV) match the standard convention $\alpha_\psi = (1 - \kappa R^2)/(1 + \kappa R^2)$ of BESIII PRL 131, 191901 (`2307.07316`). We use the true tabulated $\alpha_0$ matching $\alpha_\psi = (1 - \kappa R^2)/(1 + \kappa R^2)$.
3. **Antibaryon rest-frame spin axes:** Using common CM-boosted axes $(\hat{x}_2, \hat{y}_2, \hat{z}_2) = (\hat{x}, \hat{y}, \hat{z})$ for both $\Lambda_c^+$ and $\bar{\Lambda}_c^-$ vs. the Perotti/Fäldt-Kupsc antibaryon frame $(\hat{x}, -\hat{y}, -\hat{z})$ differs only by a local Pauli rotation $I \otimes \sigma_x$ on $\bar{\Lambda}_c^-$ (which flips $P_y^{(2)}, C_{yy}, C_{zz}, C_{xz}$ signs). Because $I \otimes \sigma_x$ is a local single-qubit Clifford unitary, **every** QI observable ($\mathcal{N}, \mathcal{C}, m_{12}, \Delta\Theta_{\text{Bell}}, M_2$) is identically invariant between the two frames.

---

## 2. Exact Construction of the Angle-Conditioned $4 \times 4$ Spin Density Matrix $\rho(\sqrt{s}, \Theta)$

In the Dirac representation, boosting rest-frame spin eigenstates $\chi_{s_1}$ along $+\hat{z}$ for $\Lambda_c^+$ gives $u(p_1, s_1)$, and charge-conjugating rest-frame spin eigenstates boosted along $-\hat{z}$ gives $v(p_2, s_2) = i\gamma^2 u^*(p_2, s_2)$, which carries physical antiparticle spin $s_2$ along the common CM axes $(\hat{x}, \hat{y}, \hat{z})$ (verified symbolically: $-v^\dagger(0,s)\frac{\vec{\Sigma}}{2}v(0,s)/(v^\dagger v) = \vec{s}$).

Evaluating the spatial current vector $\vec{J}(s_1, s_2)$ in the two-qubit computational basis $\{|\uparrow\uparrow\rangle, |\uparrow\downarrow\rangle, |\downarrow\uparrow\rangle, |\downarrow\downarrow\rangle\}$ (quantized along $\hat{z}$) yields exactly:
$$J^x = 2E G_M \begin{pmatrix} 1 \\ 0 \\ 0 \\ -1 \end{pmatrix}, \qquad J^y = -2i E G_M \begin{pmatrix} 1 \\ 0 \\ 0 \\ 1 \end{pmatrix}, \qquad J^z = -2m_{\Lambda_c} G_E \begin{pmatrix} 0 \\ 1 \\ 1 \\ 0 \end{pmatrix}.$$
Notice that the spin-singlet state $|\Psi^-\rangle = \frac{1}{\sqrt{2}}(|\uparrow\downarrow\rangle - |\downarrow\uparrow\rangle)$ decouples identically ($J^\mu(\Psi^-) = 0$) by $C$-parity ($J^{PC} = 1^{--}$ couples purely to the $S=1$ spin-triplet subspace $\text{span}\{|\Phi^+\rangle, |\Phi^-\rangle, |\Psi^+\rangle\}$).

### 2.1 Contraction with the Ultrarelativistic $e^+e^-$ Leptonic Tensor (Rank-2 Decomposition)
For unpolarized ultrarelativistic $e^+e^-$ beams ($m_e \to 0$), helicity conservation forces the virtual photon into the incoherent $M_J = \pm 1$ tensor-aligned mixture orthogonal to $\hat{k} = (\sin\Theta, 0, \cos\Theta)$:
$$L_{ij}(\Theta) \propto \delta_{ij} - \hat{k}_i \hat{k}_j = \epsilon_{\perp,i}\epsilon_{\perp,j} + \epsilon_{\parallel,i}(\Theta)\epsilon_{\parallel,j}(\Theta),$$
with orthonormal linear polarization vectors $\vec{\epsilon}_\perp = (0, 1, 0)$ and $\vec{\epsilon}_\parallel(\Theta) = (\cos\Theta, 0, -\sin\Theta)$. Contracting $\rho_{\text{un}}(\Theta) = \sum_{i,j} L_{ij}(\Theta) |J^i\rangle\langle J^j|$ immediately exposes the **exact rank-2 spectral decomposition** of the normalized $\Lambda_c^+\bar{\Lambda}_c^-$ spin density matrix:
$$\rho(\alpha_\psi, \Delta\Phi, \Theta) = w_\perp(\Theta)\,|\Phi^+\rangle\langle\Phi^+| + w_\parallel(\Theta)\,|\chi_\parallel(\Theta)\rangle\langle\chi_\parallel(\Theta)|,$$
where the two mutually orthogonal pure states ($\langle\Phi^+|\chi_\parallel(\Theta)\rangle = 0$) are
$$|\Phi^+\rangle = \frac{|\uparrow\uparrow\rangle + |\downarrow\downarrow\rangle}{\sqrt{2}}, \qquad |\chi_\parallel(\Theta)\rangle = \frac{\cos\Theta\,|\Phi^-\rangle + r\,e^{i\Delta\Phi}\sin\Theta\,|\Psi^+\rangle}{\sqrt{\cos^2\Theta + r^2\sin^2\Theta}},$$
with exact normalized eigenvalues (weights)
$$w_\perp(\Theta) = \frac{1 + \alpha_\psi}{2(1 + \alpha_\psi\cos^2\Theta)}, \qquad w_\parallel(\Theta) = \frac{1 + \alpha_\psi\cos 2\Theta}{2(1 + \alpha_\psi\cos^2\Theta)} = 1 - w_\perp(\Theta).$$
Hence $\rho(\Theta)$ has rank $\le 2$ for all $(\alpha_\psi, \Delta\Phi, \Theta)$, and purity
$$\mathrm{Tr}(\rho^2) = w_\perp^2 + w_\parallel^2 = \frac{(1 + \alpha_\psi)^2 + (1 + \alpha_\psi\cos 2\Theta)^2}{4(1 + \alpha_\psi\cos^2\Theta)^2}.$$

### 2.2 Exact Bloch-Fano Decomposition ($P_y$ and $C_{ij}$)
Expanding $\rho(\Theta) = \frac{1}{4}\left(I\otimes I + \sum_i P_i^{(1)}\sigma_i\otimes I + \sum_j P_j^{(2)}I\otimes\sigma_j + \sum_{i,j} C_{ij}\,\sigma_i\otimes\sigma_j\right)$ with $I_0(\Theta) \equiv 1 + \alpha_\psi\cos^2\Theta$, every non-vanishing coefficient is exact:
$$P_y^{(1)}(\Theta) = P_y^{(2)}(\Theta) = P_y(\Theta) = \frac{\sqrt{1 - \alpha_\psi^2}\,\sin\Delta\Phi\,\sin\Theta\cos\Theta}{1 + \alpha_\psi\cos^2\Theta},$$
$$C_{xx}(\Theta) = \frac{\sin^2\Theta}{1 + \alpha_\psi\cos^2\Theta}, \qquad C_{yy}(\Theta) = \frac{-\alpha_\psi\sin^2\Theta}{1 + \alpha_\psi\cos^2\Theta}, \qquad C_{zz}(\Theta) = \frac{\alpha_\psi + \cos^2\Theta}{1 + \alpha_\psi\cos^2\Theta},$$
$$C_{xz}(\Theta) = C_{zx}(\Theta) = \frac{\sqrt{1 - \alpha_\psi^2}\,\cos\Delta\Phi\,\sin\Theta\cos\Theta}{1 + \alpha_\psi\cos^2\Theta},$$
with $P_x = P_z = C_{xy} = C_{yx} = C_{yz} = C_{zy} = 0$ identically by parity conservation in strong/EM production.
*(In the Perotti/Fäldt-Kupsc antibaryon frame $(\hat{x}, -\hat{y}, -\hat{z})$, $P_y^{(2)} = -P_y$, $C_{yy} = +\alpha_\psi\sin^2\Theta/I_0$, $C_{zz} = -(\alpha_\psi+\cos^2\Theta)/I_0$, $C_{xz} = -C_{zx} = -\sqrt{1-\alpha_\psi^2}\cos\Delta\Phi\sin\Theta\cos\Theta/I_0$.)*

### 2.3 Proof That Full-$\Theta$ Averaging Destroys Polarization, Phase, and Entanglement
If one illicitly integrates $\rho(\Theta)$ over $\Theta \in [0, \pi]$ weighted by $I_0(\Theta)\sin\Theta\,d\Theta$:
1. Because $\sin\Theta\cos\Theta$ is odd in $\cos\Theta$, $\langle P_y \rangle_\Theta = 0$ and $\langle C_{xz} \rangle_\Theta = 0$ identically — **100% of $\Delta\Phi$ phase information is erased**.
2. The remaining diagonal correlations average to $\langle C_{xx}\rangle = \frac{2}{3+\alpha_\psi}$, $\langle C_{yy}\rangle = \frac{-2\alpha_\psi}{3+\alpha_\psi}$, $\langle C_{zz}\rangle = \frac{1+3\alpha_\psi}{3+\alpha_\psi}$, giving Bell weights $p(\Phi^+) = \frac{3(1+\alpha_\psi)}{2(3+\alpha_\psi)}$ and $p(\Psi^+) = \frac{1-\alpha_\psi}{3+\alpha_\psi}$.
3. For all $\alpha_\psi \in [-1/3, 0]$ (covering the BESIII near-threshold plateau $4.575\text{--}4.641\text{ GeV}$; note $\sqrt{s}=4.6612\text{ GeV}$ sits just outside at $\alpha_0 = +0.008$), $\max p \le 1/2$, so **$\mathcal{C}(\langle\rho\rangle_\Theta) = \mathcal{N}(\langle\rho\rangle_\Theta) = 0$ (complete entanglement death)**! Moreover, $m_{12}(\langle\rho\rangle_\Theta) \le 1$ across $\alpha_\psi \in [1-\sqrt{8/3},\, 1/\sqrt{2}] = [-0.633, +0.707]$, destroying CHSH Bell violation at 12 of the 13 BESIII energy points. Therefore, angle-conditioned tomography ($\Theta = \pi/2$, $\Theta = \pi/4$, and the full $\Theta \in [0,\pi]$ profile) is mandatory.

---

## 3. Exact Closed-Form Quantum Information Observables for Arbitrary $(\alpha_\psi, \Delta\Phi, \Theta)$

### 3.1 Wootters Concurrence $\mathcal{C}(\alpha_\psi, \Delta\Phi, \Theta)$
Under the Wootters spin-flip $\tilde{\rho} = (\sigma_y\otimes\sigma_y)\rho^*(\sigma_y\otimes\sigma_y)$, the Bell states satisfy $(\sigma_y\otimes\sigma_y)|\Phi^+\rangle = -|\Phi^+\rangle$, $(\sigma_y\otimes\sigma_y)|\Phi^-\rangle = +|\Phi^-\rangle$, $(\sigma_y\otimes\sigma_y)|\Psi^+\rangle = +|\Psi^+\rangle$. Consequently, $R = \rho\tilde{\rho}$ is **exact block-diagonal** in the 2D support $\{|\Phi^+\rangle, |\chi_\parallel(\Theta)\rangle\}$:
- On $|\Phi^+\rangle$: $R|\Phi^+\rangle = w_\perp^2 |\Phi^+\rangle \implies \lambda_1 = w_\perp(\Theta) = \frac{1 + \alpha_\psi}{2 I_0(\Theta)}$.
- On $|\chi_\parallel(\Theta)\rangle$: $|\tilde{\chi}_\parallel\rangle = (\sigma_y\otimes\sigma_y)|\chi_\parallel^*\rangle$ satisfies $|\langle\chi_\parallel|\tilde{\chi}_\parallel\rangle|^2 = 1 - 4 c_1^2 c_2^2 \sin^2\Delta\Phi$, giving
$$\lambda_2 = \frac{\sqrt{(1 + \alpha_\psi\cos 2\Theta)^2 - (1 - \alpha_\psi^2)\sin^2(2\Theta)\sin^2\Delta\Phi}}{2 I_0(\Theta)}, \qquad \lambda_3 = \lambda_4 = 0.$$
Therefore, the **exact closed-form Wootters concurrence** for all $(\alpha_\psi, \Delta\Phi, \Theta)$ is:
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
- For $\alpha_\psi = 0$ (which occurs right at $\sqrt{s} = 4.6612\text{ GeV}$ in BESIII `2508.11400`!): $K = \sin^2(2\Theta)\sin^2\Delta\Phi \ge 0$, so entanglement **vanishes at $\Theta = \pi/2$** yet becomes **strictly positive at $\Theta = \pi/4$ purely from the phase $\sin\Delta\Phi \neq 0$**!
- For $\alpha_\psi < 0$: $K$ vanishes along a critical zero-entanglement angle $\cos^2\Theta_0 = -\alpha_\psi / (\sin^2\Delta\Phi + \alpha_\psi^2\cos^2\Delta\Phi)$ whenever $\sin^2\Delta\Phi \ge -\alpha_\psi/(1+\alpha_\psi)$.

### 3.3 Horodecki $m_{12}(\alpha_\psi, \Delta\Phi, \Theta)$ and Bell Nonlocality Angular Window $\Delta\Theta_{\text{Bell}}$
The correlation matrix $C$ is block-diagonal with $C_{yy}$ isolated and a $2 \times 2$ symmetric block $M = \begin{pmatrix} C_{xx} & C_{xz} \\ C_{xz} & C_{zz} \end{pmatrix}$ whose eigenvalues are
$$e_\pm(\Theta) = \frac{1 + \alpha_\psi \pm \sqrt{(\cos 2\Theta + \alpha_\psi)^2 + (1-\alpha_\psi^2)\sin^2(2\Theta)\cos^2\Delta\Phi}}{2(1 + \alpha_\psi\cos^2\Theta)}.$$
The eigenvalues of $C^T C$ are $\mu_+ = e_+^2$, $\mu_- = e_-^2$, and $\mu_y = C_{yy}^2 = \frac{\alpha_\psi^2\sin^4\Theta}{I_0^2}$. Because $e_+ + e_- = (1+\alpha_\psi)/I_0 \ge 0$, one has $\mu_+ \ge \mu_-$ and $\mu_+ \ge \mu_y$ identically throughout $(\alpha_\psi, \Delta\Phi, \Theta)$, so:
$$m_{12}(\alpha_\psi, \Delta\Phi, \Theta) = e_+^2(\Theta) + \max\!\big(e_-^2(\Theta),\, C_{yy}^2(\Theta)\big).$$
- For **all $\alpha_\psi \ge 0$**, $e_-^2 \ge C_{yy}^2$ everywhere, yielding the exact closed form:
  $$m_{12}(\alpha_\psi \ge 0, \Delta\Phi, \Theta) = e_+^2 + e_-^2 = 1 + \frac{\alpha_\psi^2\sin^4\Theta - 2(1-\alpha_\psi^2)\sin^2\Theta\cos^2\Theta\sin^2\Delta\Phi}{(1 + \alpha_\psi\cos^2\Theta)^2}.$$
  Setting $m_{12}(\Theta_c) = 1$ gives the **exact Bell nonlocality angular window** ($\Delta\Theta_{\text{Bell}} = \pi - 2\Theta_c$, i.e. the width of $\{\Theta \in (0,\pi) : m_{12}(\Theta) > 1\}$) for $\alpha_\psi > 0$:
  $$\Delta\Theta_{\text{Bell}}(\alpha_\psi > 0, \Delta\Phi) = 2\arctan\!\left(\frac{\alpha_\psi}{\sqrt{2(1-\alpha_\psi^2)}\,|\sin\Delta\Phi|}\right).$$
  Notice the remarkable physical consequence: if $\sin\Delta\Phi = 0$ (real form factors), $\Delta\Theta_{\text{Bell}} = \pi$ ($180^\circ$) for any $\alpha_\psi \neq 0$; turning on a non-zero relative phase $\sin\Delta\Phi \neq 0$ **contracts** the Bell nonlocality window around $\Theta = \pi/2$!
- For **$\alpha_\psi < 0$**, $C_{yy}^2$ can exceed $e_-^2$ near the Bell boundary, widening $\Delta\Theta_{\text{Bell}}$ slightly above the $\alpha_\psi > 0$ formula; $m_{12}(\Theta) > 1$ remains a single contiguous interval $(\Theta_c, \pi - \Theta_c)$ centered at $\Theta = \pi/2$, solved numerically to machine precision ($10^{-12}$) from $e_+^2 + \max(e_-^2, C_{yy}^2) = 1$.

### 3.4 Mixed-State Two-Qubit Stabilizer Rényi Entropy (Magic $M_2$)
Using the Leone-Oliviero-Hamma (PRL 128, 050402, 2022) / White-White (PRD 110, 116016, 2024) mixed-state normalization with $\sum_{P \in \mathcal{G}_2 \otimes \mathcal{G}_2} |\mathrm{Tr}(\rho P)|^2 = 4\mathrm{Tr}(\rho^2)$:
$$M_2(\rho) = -\ln\!\left(\frac{\sum_{P \in \mathcal{G}_2 \otimes \mathcal{G}_2} |\mathrm{Tr}(\rho P)|^4}{4\,\mathrm{Tr}(\rho^2)}\right) = -\ln\!\left(\frac{1 + 2P_y^4 + C_{xx}^4 + C_{yy}^4 + C_{zz}^4 + 2C_{xz}^4}{1 + 2P_y^2 + C_{xx}^2 + C_{yy}^2 + C_{zz}^2 + 2C_{xz}^2}\right) \ge 0.$$
Because $P_y^4 + C_{xz}^4 = \frac{(1-\alpha_\psi^2)^2 \sin^4(2\Theta)}{16 I_0^4}\big(\sin^4\Delta\Phi + \cos^4\Delta\Phi\big)$ and $\sin^4\Delta\Phi + \cos^4\Delta\Phi = 1 - 2\sin^2\Delta\Phi(1-\sin^2\Delta\Phi)$, $M_2$ is also a pure algebraic function of $(\alpha_\psi, \sin^2\Delta\Phi, \Theta)$, vanishing iff $|\mathrm{Tr}(\rho P)| \in \{0,1\}\,\forall P$.

> **Normalization Transparency Note:** The standard Leone-Oliviero-Hamma mixed-state SRE uses $d\,\mathrm{Tr}(\rho^2) = \sum_P |\mathrm{Tr}(\rho P)|^2$ in the denominator, guaranteeing $M_2(\rho) \ge 0$ and $M_2(I/d) = 0$. The alternative expression with $d\,\mathrm{Tr}(\rho^2)^2$ in the denominator differs identically by $-S_2(\rho) = +\ln\mathrm{Tr}(\rho^2) \le 0$ (yielding $-\ln 4 < 0$ for $\rho = I/4$ and negative values for rank-2 Bell-diagonal states at $\Theta = \pi/2$). All numerical results use the non-negative LOH normalization implemented in `common/qi_observables.py`.

### 3.5 Specializations at $\Theta = \pi/2$ and $\Theta = \pi/4$, and Energy Dispersion Slopes
**At $\Theta = \pi/2$** ($\cos\Theta = 0, \sin\Theta = 1, I_0 = 1$):
$$\rho(\pi/2) = \frac{1+\alpha_\psi}{2}|\Phi^+\rangle\langle\Phi^+| + \frac{1-\alpha_\psi}{2}|\Psi^+\rangle\langle\Psi^+|,$$
which is a **Bell-diagonal mixture completely independent of $\Delta\Phi$**, yielding:
$$\mathcal{N}(\pi/2) = \frac{|\alpha_\psi|}{2}, \qquad \mathcal{C}(\pi/2) = |\alpha_\psi|, \qquad m_{12}(\pi/2) = 1 + \alpha_\psi^2, \qquad M_2(\pi/2) = \ln\!\left(\frac{1 + \alpha_\psi^2}{1 + \alpha_\psi^4}\right).$$
Consequently, the $\Theta = \pi/2$ energy dispersion slopes are simply:
$$\frac{d\mathcal{C}(\pi/2)}{d\sqrt{s}} = \mathrm{sgn}(\alpha_\psi)\,\frac{d\alpha_\psi}{d\sqrt{s}}, \qquad \frac{d\mathcal{N}(\pi/2)}{d\sqrt{s}} = \frac{1}{2}\,\mathrm{sgn}(\alpha_\psi)\,\frac{d\alpha_\psi}{d\sqrt{s}} \qquad (\alpha_\psi \neq 0),$$
exhibiting a V-shaped cusp zero at $\alpha_\psi(\sqrt{s}) = 0$ (observed right at $\sqrt{s} \approx 4.661\text{ GeV}$ in BESIII data!).

**At $\Theta = \pi/4$** ($\sin\Theta = \cos\Theta = 1/\sqrt{2}$, $\cos 2\Theta = 0$, $\sin 2\Theta = 1$, $I_0 = 1 + \alpha_\psi/2$, where $|P_y|$ reaches its near-maximum):
$$\mathcal{C}(\pi/4) = \frac{\left|(1 + \alpha_\psi) - \sqrt{1 - (1-\alpha_\psi^2)\sin^2\Delta\Phi}\right|}{2 + \alpha_\psi},$$
$$K(\pi/4) = 2\alpha_\psi + \sin^2\Delta\Phi + \alpha_\psi^2(1 - \sin^2\Delta\Phi), \qquad \mathcal{N}(\pi/4) = \begin{cases} \dfrac{\sqrt{1 + K(\pi/4)} - 1}{4 + 2\alpha_\psi}, & K(\pi/4) \ge 0, \\[8pt] \dfrac{\sqrt{(1+\alpha_\psi)^2 + |K(\pi/4)|} - (1+\alpha_\psi)}{4 + 2\alpha_\psi}, & K(\pi/4) < 0. \end{cases}$$
The $\Theta = \pi/4$ energy dispersion slopes $d\mathcal{C}(\pi/4)/d\sqrt{s}$ and $d\mathcal{N}(\pi/4)/d\sqrt{s}$ directly combine **both** $d\alpha_\psi/d\sqrt{s}$ and $d(\sin^2\Delta\Phi)/d\sqrt{s}$:
$$\frac{d\mathcal{C}(\pi/4)}{d\sqrt{s}} = \frac{\partial\mathcal{C}(\pi/4)}{\partial\alpha_\psi}\frac{d\alpha_\psi}{d\sqrt{s}} + \frac{\partial\mathcal{C}(\pi/4)}{\partial(\sin^2\Delta\Phi)}\frac{d(\sin^2\Delta\Phi)}{d\sqrt{s}},$$
with $\dfrac{\partial\mathcal{C}(\pi/4)}{\partial(\sin^2\Delta\Phi)} = \mathrm{sgn}(\lambda_1 - \lambda_2)\,\dfrac{1-\alpha_\psi^2}{2(2+\alpha_\psi)\sqrt{1-(1-\alpha_\psi^2)\sin^2\Delta\Phi}}$, providing direct sensitivity to rapid phase rotation $d\Delta\Phi/d\sqrt{s}$!

---

## 4. Gap-C Branch Degeneracy Theorem ($\Delta\Phi \leftrightarrow \pi - \Delta\Phi$, Sign of $\cos\Delta\Phi$)

BESIII PRX 2026 (`arXiv:2508.11400`) uses single-tag $\Lambda_c^+$ decays, which determine $(\alpha_0, \sin\Delta\Phi)$ across 13 energies in $[4.60, 4.951]\text{ GeV}$ with $>10\sigma$ polarization significance, while leaving $\mathrm{sgn}(\cos\Delta\Phi) = \pm 1$ (the quadrant ambiguity $\Delta\Phi \leftrightarrow \pi - \Delta\Phi$) unmeasured. We prove two exact theorems governing its impact on Channel C QI observables:

### Theorem C.1 (Complete $\Delta\Phi$-Blindness at $\Theta = \pi/2$)
*At $\Theta = \pi/2$, the leptonic tensor $L_{ij}(\pi/2) = \mathrm{diag}(0, 1, 1)$ has $L_{xz} = L_{yz} = 0$, eliminating all interference between $J^y \propto G_M$ and $J^z \propto G_E$. Consequently, $\rho(\pi/2)$ is identically independent of $\Delta\Phi$ (both $\sin\Delta\Phi$ and $\cos\Delta\Phi$), and all QI observables at $\Theta = \pi/2$ are single-parameter functions of $|\alpha_\psi|$ alone.*

### Theorem C.2 (Exact $\cos\Delta\Phi$-Sign Invariance across ALL $\Theta \in [0, \pi]$)
*For every $(\alpha_\psi, \Delta\Phi, \Theta) \in [-1,1] \times [-\pi,\pi] \times [0,\pi]$, the two quadrant branches $\Delta\Phi$ and $\pi - \Delta\Phi$ (which share identical $\sin\Delta\Phi$ and opposite $\cos\Delta\Phi$) are related by the exact anti-unitary local-Clifford equivalence:*
$$\rho(\alpha_\psi, \pi - \Delta\Phi, \Theta) = (\sigma_x \otimes \sigma_x)\,\rho(\alpha_\psi, \Delta\Phi, \Theta)^T\,(\sigma_x \otimes \sigma_x).$$
**Proof:** In the $\sigma_z$ computational basis, $\sigma_x^T = +\sigma_x$, $\sigma_y^T = -\sigma_y$, $\sigma_z^T = +\sigma_z$. Conjugating by $\sigma_x$ yields $\sigma_x \sigma_x^T \sigma_x = +\sigma_x$, $\sigma_x \sigma_y^T \sigma_x = +\sigma_y$, and $\sigma_x \sigma_z^T \sigma_x = -\sigma_z$. Acting on the Bloch-Fano expansion of $\rho(\Theta)$ preserves $P_y$, $C_{xx}$, $C_{yy}$, $C_{zz}$ identically and flips only $C_{xz} \to -C_{xz}$, $C_{zx} \to -C_{zx}$, which is precisely the transformation $\cos\Delta\Phi \to -\cos\Delta\Phi$ at fixed $\sin\Delta\Phi$. $\blacksquare$

**Corollary C.2 (Exact Consequences for All 4 QI Dimensions vs. Full State Tomography):**
1. **Strict Invariance of All 4 QI Dimensions:** Because global transposition composed with the local Clifford unitary $\sigma_x \otimes \sigma_x$ preserves $\mathrm{spec}(\rho)$, $\mathrm{spec}(\rho^{T_A})$ (since $(U_1\otimes U_2 \rho^T U_1^\dagger\otimes U_2^\dagger)^{T_A}$ is unitarily equivalent to $(\rho^{T_A})^T$), the Wootters spectrum of $\rho\tilde{\rho}$, the singular values of $C_{ij}$ ($C' = D C D$ with $D = \mathrm{diag}(1,1,-1)$), and the set $\{|\mathrm{Tr}(\rho P)| : P \in \mathcal{G}_2\otimes\mathcal{G}_2\}$, **ALL FIVE QI OBSERVABLES**
   $$\mathcal{N}(\Theta), \quad \mathcal{C}(\Theta), \quad m_{12}(\Theta), \quad \Delta\Theta_{\text{Bell}}, \quad M_2(\Theta)$$
   **are 100% identically invariant under $\cos\Delta\Phi \leftrightarrow -\cos\Delta\Phi$ at EVERY scattering angle $\Theta \in [0,\pi]$!** (Verified numerically to $< 10^{-16}$ across all $(\alpha_\psi, \Delta\Phi, \Theta)$.)
2. **Exact Reconstruction from BESIII `2508.11400`:** Because every QI observable depends strictly on $(\alpha_\psi, \sin^2\Delta\Phi)$ — both of which ARE directly measured by BESIII `2508.11400` at all 13 energies — the experimental single-tag $\cos\Delta\Phi$ ambiguity **does NOT obstruct** unique experimental reconstruction of the 4D QI observables!
3. **What $\mathrm{sgn}(\cos\Delta\Phi)$ DOES Affect:**
   - **Full state tomography ($C_{xz}$):** $C_{xz}(\Theta) = C_{zx}(\Theta)$ flips sign between the two branches, requiring double-tag $\Lambda_c^+\bar{\Lambda}_c^-$ angular correlations to distinguish $\Delta\Phi \in (-\pi/2, 0)$ from $(-\pi, -\pi/2)$.
   - **Optimal CHSH measurement axes:** The eigenvectors of $M = \begin{pmatrix} C_{xx} & C_{xz} \\ C_{xz} & C_{zz} \end{pmatrix}$ tilt by $\phi_M \to -\phi_M$ in the $xz$-plane when $C_{xz} \to -C_{xz}$.
   - **Complex-plane analytic continuation:** Distinguishing a smooth phase trajectory $\Delta\Phi(\sqrt{s})$ that stays in $(-\pi/2, 0)$ from one that winds past $-\pi/2$ into $(-\pi, -\pi/2)$ requires $C_{xz}$ (and directly impacts model discrimination when $|\sin\Delta\Phi|$ approaches $1$).

---

## 5. Competing Structural Hypotheses ($H_{C1}$–$H_{C4}$) in $(G_E, G_M)$ Space

All four hypotheses strictly forbid an isolated single $Y(4630)$ resonance and explicitly include a non-resonant continuum EM background interfering with $1^{--}$ resonant/FSI dynamics in complex $(G_E(s), G_M(s))$, calibrated to the **exact same** BESIII Born cross section $\sigma_{\text{Born}}(\sqrt{s})$ (`2307.07316`, 16 energy points) and $|G_E/G_M|$ / $\alpha_0(\sqrt{s})$ constraints (`2307.07316` + `2508.11400`).

### 5.1 Partial-Wave ($^3S_1, ^3D_1$) Mapping to the Pauli/Dirac Ratio $\kappa_R = F_2/F_1$
In Jacob-Wick $LS$ recoupling for $1^{--} \to \Lambda_c^+\bar{\Lambda}_c^-$, the Sachs form factors decompose into $^3S_1$ ($A_S$) and $^3D_1$ ($A_D$) partial waves as
$$\sqrt{\tau}\,G_M(s) = \frac{A_S + A_D/\sqrt{2}}{\sqrt{3}}, \qquad G_E(s) = \frac{A_S - \sqrt{2}\,A_D}{\sqrt{3}}.$$
This yields three sharp partial-wave benchmarks for a resonant vertex $\kappa_R \equiv F_2^{\text{res}}/F_1^{\text{res}}$ (evaluated at $\sqrt{s} = 4.6612\text{ GeV}$, where $\tau = 1.03898$):
- **Pure $^3S_1$ ($A_D = 0$):** $G_E = +\sqrt{\tau}\,G_M \implies \alpha_\psi = 0$ (isotropic), $\kappa_R(^3S_1) = +\frac{1}{\sqrt{\tau}} = +0.9811$.
- **Pure Dirac $\gamma^\mu$ (HQSS hadro-charmonium leading order):** $\kappa_R = 0 \implies G_E = G_M$, $\alpha_\psi = (\tau-1)/(\tau+1) > 0$.
- **Pure $^3D_1$ ($A_S = 0$):** $G_E = -2\sqrt{\tau}\,G_M \implies \alpha_\psi = -3/5$, $\kappa_R(^3D_1) = -\frac{1 + 2\sqrt{\tau}}{\tau + 2\sqrt{\tau}} = -0.9873$.

### 5.2 Explicit Model Definitions
1. **$H_{C1}$ (Extended VMD + Conventional Excited Charmonia $\psi(4500), \psi(4660), \psi(4790), \psi(4900)$):**
   Following Chen, Yan & Xie (`arXiv:2407.19445`, CPC 49, 023102 (2025)), both Dirac $F_1(s)$ and Pauli $F_2(s)$ form factors combine a dipole intrinsic continuum factor $g(s) = (1-\gamma s)^{-2}$ with coherent Breit-Wigner / Flatté resonances $\psi(4500), \psi(4660), \psi(4790), \psi(4900)$ constrained at $s=0$ by $G_E(0)=1$ and $G_M(0)=\hat{\mu}_{\Lambda_c} = 0.24\,(M_{\Lambda_c^+}/m_p) = 0.58485$ (converting the nuclear-magneton value $0.24\,\mu_N$ to natural $\Lambda_c^+$ magnetons $e/(2M_{\Lambda_c^+})$, yielding $f_2 = -2.07515$ and reproducing `2407.19445` verbatim). We evaluate both the published `2407.19445` benchmark ($H_{C1a}$) and refitted VMD calibrations ($H_{C1b}$) with full covariance bands.
2. **$H_{C2}$ (Heavy Hadronic Molecule $D_s^*\bar{D}_{s1}(2536)$ + Near-Threshold $\Lambda_c\bar{\Lambda}_c$ Coupled-Channel FSI):**
   The $S$-wave $D_s^*\bar{D}_{s1}(2536)$ molecular threshold sits at $M_{D_s^*} + M_{D_{s1}(2536)} = 2.1122 + 2.53511 = 4.64731\text{ GeV}$ — right between the flat threshold plateau ($4.575\text{--}4.641\text{ GeV}$) and the dramatic $\alpha_0 = 0$ crossing / $\sin\Delta\Phi$ surge at $4.661\text{--}4.699\text{ GeV}$. Replacing the Breit-Wigner $\psi(4660)$ in the matched VMD baseline with a coupled-channel Flatté propagator for $[D_s^*\bar{D}_{s1}(2536), \Lambda_c\bar{\Lambda}_c]$ plus an elastic $\Lambda_c\bar{\Lambda}_c$ $S/D$-wave FSI relative phase $e^{i c_{\text{FSI}}\beta(s)}$ produces cusp-driven phase rotation near $4.647\text{ GeV}$ and steep dispersion slopes $d\mathcal{N}/d\sqrt{s}, d\mathcal{C}/d\sqrt{s}$.
3. **$H_{C3}$ (Compact Diquark Tetraquark $[cq][\bar{c}\bar{q}]$):**
   A compact $1^{--}$ tetraquark couples to $\Lambda_c^+\bar{\Lambda}_c^-$ via an effective Dirac + Pauli vertex with ratio $\kappa_R \equiv F_2^{\text{res}}/F_1^{\text{res}}$ interfering with a continuum EM background:
   - **$H_{C3,\text{1res}}$ (Single compact tetraquark + smooth dipole continuum):** tests whether a single $Y(4660)$ compact state + monotonic continuum can explain the BESIII data.
   - **$H_{C3a}$ (Profile scan over real tree-level $\kappa_R \in [-1.5, +1.5]$ in matched baseline):** maps the exact $\chi^2(\kappa_R)$ landscape across the $^3D_1$, Dirac, and $^3S_1$ benchmarks.
   - **$H_{C3b}$ (Gap-C Audit — unconstrained complex $\kappa_R \in \mathbb{C}$ in matched baseline):** quantifies the exact degeneracy with $H_{C1b}$ when first-principles QCD does not fix $\kappa_R$.
4. **$H_{C4}$ (Hadro-Charmonium $f_0(980)\psi(2S)$ Core Benchmark):**
   In the hadro-charmonium picture of $\psi(4660)$ (Dubynskiy & Voloshin, PLB 666, 344 (2008)), the heavy $c\bar{c}$ pair forms a compact $S$-wave $\psi(2S)$ core embedded in a light scalar $f_0(980)$ cloud. Heavy-quark spin symmetry (HQSS) fixes the leading $c\bar{c} \to \Lambda_c\bar{\Lambda}_c$ transition to a pure Dirac $\gamma^\mu$ structure $\kappa_R^{\text{HC}} = 0 + O(\Lambda_{\text{QCD}}/m_c) \in [-0.35, +0.35]$ in the matched VMD baseline.

---
*All symbolic identities in Sections 2–4 have been independently verified numerically against `common/qi_observables.py` across 200+ random parameter triples $(\alpha_\psi, \Delta\Phi, \Theta)$ to machine precision ($<10^{-11}$ for $\mathcal{N}, m_{12}, M_2, \text{purity}$, and $<10^{-7}$ for rank-2 Wootters $\mathcal{C}$).*
