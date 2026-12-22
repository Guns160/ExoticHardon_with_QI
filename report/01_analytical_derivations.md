# 三条基准衰变通道：解析推导、可辨识条件与数值方法

**项目代号：** PHYS-2026-001（*Final-State Quantum Information Observables as Structural Discriminants for Exotic Hadrons across Three Benchmark Decay Channels*）
**计算入口：** [共享库](../common/qi_observables.py) · [独立交叉检验](../verification/verify_foundations.py) · [输入来源及版本](../literature/sources_index.md) · [数值结果与限制](02_verdict_and_gap_audit.md)

**分通道解析原文：** [`channel_a/derivation_A.md`](../channel_a/derivation_A.md) · [`channel_b/derivation_B.md`](../channel_b/derivation_B.md) · [`channel_c/derivation_C.md`](../channel_c/derivation_C.md)

---

## 第一章 统一理论框架：自旋密度矩阵与四组诊断量

### 1.1 广义二体自旋密度矩阵 $\rho_{AB}(\sqrt{s}, \Omega)$ 与张量约定

对于任意奇特强子候选态的二体强/电磁产生与衰变过程 $X \to A(s_A) + B(s_B)$，其终态自旋希尔伯特空间为 $\mathcal{H}_{AB} = \mathbb{C}^{d_A} \otimes \mathbb{C}^{d_B}$（$d_k = 2s_k + 1$）。本文统一采用标准 Kronecker 张量积指标序 $|i\rangle_A \otimes |j\rangle_B \leftrightarrow i \cdot d_B + j$（与 `numpy.kron(A, B)` 完全一致）：
- **通道 A（$3 \otimes 2$ 混合态）：** $P_{cs}(4338)^0 / P_{cs}(4459)^0 \to J/\psi(1^-) + \Lambda(1/2^+)$，$d = 6$；$J/\psi$ 螺旋度基序 $\{|+1\rangle, |0\rangle, |-1\rangle\}$，$\Lambda$ 螺旋度基序 $\{|+1/2\rangle, |-1/2\rangle\}$。
- **通道 B（$3 \otimes 3$ 双 qutrit 纯态及本底混合态）：** $f_0(1710) \to \omega\omega$ 与 $f_0(2100) \to \phi\phi$（附加近阈上尾 $\omega\phi, K^*\bar{K}^*$ 与跨味杠杆臂 $f_0(2100)\to\omega\omega$），$d = 9$；双矢量介子采用纯旋转 $R_y(\pi)$ 螺旋度基序 $\{|+1\rangle, |0\rangle, |-1\rangle\}^{\otimes 2}$。
- **通道 C（$2 \otimes 2$ 角度条件化混合态）：** $e^+e^- \to \gamma^*/\psi(4660)/Y(1^{--}) \to \Lambda_c^+(1/2^+)\bar{\Lambda}_c^-(1/2^-)$，$d = 4$；自旋基序 $\{|\uparrow\uparrow\rangle, |\uparrow\downarrow\rangle, |\downarrow\uparrow\rangle, |\downarrow\downarrow\rangle\}$（沿 $\hat{z} = \hat{p}_{\Lambda_c}$ 量子化）。

给定初态自旋密度矩阵 $\rho_X(\sqrt{s}, \Omega)$ 与跃迁振幅算符 $T(\sqrt{s}, \Omega): \mathcal{H}_X \to \mathcal{H}_{AB}$，归一化终态自旋密度矩阵由下式唯一给出：
$$\rho_{AB}(\sqrt{s}, \Omega) = \frac{T(\sqrt{s}, \Omega)\,\rho_X(\sqrt{s}, \Omega)\,T^\dagger(\sqrt{s}, \Omega)}{\mathrm{Tr}\!\left[T(\sqrt{s}, \Omega)\,\rho_X(\sqrt{s}, \Omega)\,T^\dagger(\sqrt{s}, \Omega)\right]},$$
满足厄米性 $\rho_{AB} = \rho_{AB}^\dagger$、单位迹 $\mathrm{Tr}\,\rho_{AB} = 1$ 与半正定性 $\rho_{AB} \succeq 0$（由 `qi_observables.validate_rho` 在容差 $10^{-9}$ 内强制校验）。

---

### 1.2 量子信息（QI）可观测量与混合态 $M_2$

同一组振幅可以映射为多种诊断量。以下分组按物理含义划分，不表示四组独立数据，也不表明它们对所有参数都敏感。

1. **维度 I — 二体纠缠强度（Entanglement Magnitude）：**
   - **Negativity（负性度）：**
     $$\mathcal{N}(\rho) \equiv \frac{\|\rho^{T_A}\|_1 - 1}{2} = \sum_{\lambda_i(\rho^{T_A}) < 0} |\lambda_i|,$$
     对 $2\otimes2$ 和 $3\otimes2$，负性为零等价于可分；对 $3\otimes3$ 纯态也成立，但不能照搬到一般双 qutrit 混合态。
   - **Wootters Concurrence（并发度，适用于 $2\otimes 2$）：**
     $$\mathcal{C}(\rho) = \max\!\left(0,\, \lambda_1 - \lambda_2 - \lambda_3 - \lambda_4\right), \qquad \lambda_k = \sqrt{\mathrm{eig}_k^{\downarrow}\!\left(\sqrt{\rho}\,\tilde{\rho}\,\sqrt{\rho}\right)}, \quad \tilde{\rho} = (\sigma_y \otimes \sigma_y)\rho^*(\sigma_y \otimes \sigma_y).$$
   - **约化冯·诺依曼纠缠熵（自然对数，单位 nats）：**
     $$S(\rho_A) = -\mathrm{Tr}\!\left(\rho_A \ln \rho_A\right), \qquad \rho_A = \mathrm{Tr}_B(\rho),$$
     $S(I_2/2)=\ln 2$，$S(I_3/3)=\ln 3$。只有整体为纯态时才直接将约化熵解释为纠缠熵。

2. **维度 II — 贝尔非定域性（Bell Nonlocality）：**
   - **$2\otimes 2$ Horodecki 参数与 CHSH 极值：** 构造实关联张量 $C_{ij} = \mathrm{Tr}[\rho(\sigma_i \otimes \sigma_j)]$（$i,j \in \{x,y,z\}$），设 $\mu_1 \ge \mu_2 \ge \mu_3$ 为 $C^T C$ 的本征值，则
     $$m_{12}(\rho) = \mu_1 + \mu_2, \qquad B_{\max}^{\text{CHSH}}(\rho) = 2\sqrt{m_{12}(\rho)},$$
     经典局域隐变量（LHV）上界 $m_{12} \le 1$（$B_{\max} \le 2$），量子 Tsirelson 上界 $m_{12} = 2$（$B_{\max} = 2\sqrt{2}$）。对通道 C 定义角向违背窗口 $\Delta\Theta_{\text{Bell}} \equiv \mathrm{meas}\{\Theta \in (0,\pi) : m_{12}(\Theta) > 1\}$。
   - **$3\otimes 2$ 最优 $2\otimes 2$ 子空间 CHSH 违背度：**
     $$B_{\max}^{\text{sub}}(\rho) = \max_{V: \mathbb{C}^2 \to \mathbb{C}^3,\, V^\dagger V = I_2} 2\sqrt{m_{12}(\rho_V)}, \qquad \rho_V = \frac{(V^\dagger \otimes I_2)\rho(V \otimes I_2)}{\mathrm{Tr}\!\left[(V V^\dagger \otimes I_2)\rho\right]}.$$
     $V\to VU$ 不改变 $m_{12}$，故可在 $\mathbb{CP}^2$ 上搜索二维子空间。坐标对是确定的投影；连续优化只给出已找到的可达值，还需报告后选择概率，不能由搜索未发现违背来证明不存在违背。
   - **$3\otimes 3$ 三维 CGLMP 贝尔算符 $I_3$（Collins–Gisin–Linden–Massar–Popescu, PRL 88, 040404 (2002)）：**
     采用标准最优傅里叶位移测量基 $|k\rangle_{A,a} = \frac{1}{\sqrt{3}}\sum_{j=0}^2 e^{\frac{2\pi i}{3}j(k+\alpha_a)}|j\rangle$ 与 $|l\rangle_{B,b} = \frac{1}{\sqrt{3}}\sum_{j=0}^2 e^{\frac{2\pi i}{3}j(-l+\beta_b)}|j\rangle$（$\alpha_1=0, \alpha_2=\frac{1}{2}, \beta_1=\frac{1}{4}, \beta_2=-\frac{1}{4}$），构造厄米 $9\times 9$ 贝尔算符 $\mathcal{B}_{\text{CGLMP}}$：
     $$I_3 = \big[P(A_1=B_1)+P(B_1=A_2+1)+P(A_2=B_2)+P(B_2=A_1)\big] - \big[P(A_1=B_1-1)+P(B_1=A_2)+P(A_2=B_2-1)+P(B_2=A_1-1)\big] \pmod 3.$$
     其经典上界为 $I_3 \le 2$；在关联螺旋度子空间 $\mathrm{span}\{|+1,+1\rangle, |0,0\rangle, |-1,-1\rangle\}$ 上的限制矩阵为
     $$B_{\text{corr}} = \begin{pmatrix} 0 & 2/\sqrt{3} & 2 \\ 2/\sqrt{3} & 0 & 2/\sqrt{3} \\ 2 & 2/\sqrt{3} & 0 \end{pmatrix},$$
     最大纠缠态给出 $4(3+2\sqrt{3})/9\approx2.87293405$。此算符的谱上界是 $1+\sqrt{11/3}\approx2.91485422$。固定基直接算迹，局部幺正搜索值 `I3_max` 是可达下界，不附带全局最优证书。

   > [!NOTE]
   > 这些期望值来自模型或角分布重构的密度矩阵，并非主动自由选基、满足类空间隔条件的无漏洞贝尔实验。

3. **维度 III — 相位敏感量子相干见证与非稳定子魔性（Phase Witness & Stabilizer Rényi Entropy Magic $M_2$）：**
   - 包括通道 A 的横极化条件化及四体联合 $T_N$-odd 相位交叉矩、通道 B 的极角加权方位角见证 $W_{\cos\chi}$、以及基于广义泡利 / Weyl–Heisenberg 群 $\mathcal{G} = \mathcal{G}_{d_A} \otimes \mathcal{G}_{d_B}$（$d=2$ 取 $\{I, \sigma_x, \sigma_y, \sigma_z\}$；$d=3$ 取 $\{X^a Z^b : a,b\in\{0,1,2\},\, \omega=e^{2\pi i/3}\}$）的二阶稳定子 Rényi 熵（Magic $M_2$）：
     $$M_2(\rho) = -\ln\!\left(\frac{\sum_{P \in \mathcal{G}} |\mathrm{Tr}(\rho P)|^4}{d\,\mathrm{Tr}(\rho^2)}\right) = -\ln\!\left(\frac{\sum_{P \in \mathcal{G}} |\mathrm{Tr}(\rho P)|^4}{\sum_{P \in \mathcal{G}} |\mathrm{Tr}(\rho P)|^2}\right).$$

   > [!IMPORTANT]
   > **混合态归一化：**
   > 由算符基的 Parseval 恒等式 $\sum_P|\mathrm{Tr}(\rho P)|^2=d\,\mathrm{Tr}(\rho^2)$ 和 $|\mathrm{Tr}(\rho P)|\le1$ 可得：
   > 1. 对任意物理密度矩阵 $M_2(\rho) \ge 0$；
   > 2. 对所有纯稳定子态（如计算基、贝尔态、$|\Phi_3^+\rangle$）与最大混态 $I_d/d$ 均严格满足 $M_2 = 0$；
   > 3. 对纯态（$\mathrm{Tr}(\rho^2)=1$）精确退化为 $-\ln(\frac{1}{d}\sum_P |\langle\psi|P|\psi\rangle|^4)$；
   > 4. 满足局域/全局 Clifford 不变性与张量积严格可加性 $M_2(\rho_A \otimes \rho_B) = M_2(\rho_A) + M_2(\rho_B)$。
   >
   > 分母若使用 $d\,\mathrm{Tr}(\rho^2)^2$，所得量会多出 $\ln\mathrm{Tr}(\rho^2)$。本文使用一次幂；该混合态诊断量依赖算符基。例如 $\rho=\mathrm{diag}(3/4,0,1/4,0)$ 是计算基稳定子态的凸组合，却有 $M_2=\ln(20/17)>0$，因此不能把它当作任意混合态的忠实魔性单调量。

4. **维度 IV — 全局纯度、跨味标度与跨峰能量色散（Purity, Cross-Flavor Scaling & Dispersion）：**
   - 纯度 $\mathrm{Tr}(\rho^2)\in[1/d,1]$ 受取向、极化和本底等共同影响，不能在没有模型约束时反推出自旋或信号比例；
   - 跨峰斜率 $d\mathcal N/d\sqrt{s},d\mathcal C/d\sqrt{s}$ 是模型描述量，需先检验角分析器是否能区分所设态；
   - 跨味比较依赖质量分布、振幅假设及本底处理。

---

## 第二章 通道 A 解析推导：$P_{cs}(4338)^0 / P_{cs}(4459)^0 \to J/\psi\,\Lambda$（$3 \otimes 2$ 混合态）

*(符号验证脚本：[`channel_a/verify_symbolic_A.py`](../channel_a/verify_symbolic_A.py)；相对论三角圈引擎：[`channel_a/triangle_loop_A.py`](../channel_a/triangle_loop_A.py))*

### 2.1 Jacob–Wick 螺旋度振幅、宇称相位审计与 $L$-$S$ 正交变换

在母粒子 $P_{cs}(J^P)$ 静止系取 $\hat{z} = \hat{p}_{J/\psi}$。采用 PDG 2025/2026 质量（$m_\psi = 3096.900\text{ MeV}, m_\Lambda = 1115.683\text{ MeV}$），$P_{cs}(4338)^0$（$M = 4338.2\text{ MeV}$）的末态动量 $p = 461.0\text{ MeV}/c$，$P_{cs}(4459)^0$（$M = 4458.8\text{ MeV}$）的末态动量 $p = 654.5\text{ MeV}/c$。

按这里的 Jacob–Wick 约定，衰变 $P_{cs}\to J/\psi\,\Lambda$ 的宇称关系为：
$$H_{-\lambda_V, -\lambda_B} = \eta_P\, H_{\lambda_V, \lambda_B}, \qquad \eta_P = P_X P_V P_B (-1)^{J - s_V - s_B} = \begin{cases} -1, & J^P = 1/2^-, \\ +1, & J^P = 3/2^-. \end{cases}$$

1. **$J^P = 1/2^-$（$N_{\text{amp}} = 2$，允许分波 ${}^2S_{1/2}, {}^4D_{1/2}$）：**
   $$\begin{pmatrix} H_{+1,+1/2} \\ H_{0,+1/2} \end{pmatrix} = \begin{pmatrix} \sqrt{2/3} & \sqrt{1/3} \\ \sqrt{1/3} & -\sqrt{2/3} \end{pmatrix} \begin{pmatrix} a_{{}^2S} \\ a_{{}^4D} \end{pmatrix}, \qquad x \equiv \frac{|H_{0,+1/2}|^2}{|H_{+1,+1/2}|^2 + |H_{0,+1/2}|^2}, \quad \Delta\Phi \equiv \arg\!\left(H_{0,+1/2}H_{+1,+1/2}^*\right).$$
   - 纯 $S$ 波（$a_{{}^4D} = 0$）：$H_{0,+1/2}/H_{+1,+1/2} = +1/\sqrt{2} \implies x_S = 1/3,\, \Delta\Phi = 0$。
   - 纯 $D$ 波（$a_{{}^2S} = 0$）：$H_{0,+1/2}/H_{+1,+1/2} = -\sqrt{2} \implies x_D = 2/3,\, \Delta\Phi = \pi$。
   - 洛伦兹协变形式 $\mathcal{M} = \bar{u}_\Lambda\!\left[F_1\gamma_\mu\gamma_5 + \frac{F_2}{M}(p_4)_\mu\gamma_5\right]u_X\varepsilon^{*\mu}$ 给出精确映射：
     $$\frac{H_{0,+1/2}}{H_{+1,+1/2}} = \frac{1}{\sqrt{2}\,m_\psi}\left[(M - m_\Lambda) + (E_\Lambda - m_\Lambda)\frac{F_2}{F_1}\right],$$
     故即使极小 Dirac 耦合（$F_2 = 0$），有限反冲也会使 $x$ 略高于 $1/3$（$P_{cs}(4338)$ 处 $x=0.3512$；$P_{cs}(4459)$ 处 $x=0.3682$）。

2. **$J^P = 3/2^-$（$N_{\text{amp}} = 3$，允许分波 ${}^2D_{3/2}, {}^4S_{3/2}, {}^4D_{3/2}$）：**
   $$\begin{pmatrix} H_{+1,-1/2} \\ H_{+1,+1/2} \\ H_{0,+1/2} \end{pmatrix} = \begin{pmatrix} 0 & \frac{\sqrt{2}}{2} & \frac{\sqrt{2}}{2} \\ -\frac{\sqrt{6}}{3} & \frac{\sqrt{6}}{6} & -\frac{\sqrt{6}}{6} \\ \frac{\sqrt{3}}{3} & \frac{\sqrt{3}}{3} & -\frac{\sqrt{3}}{3} \end{pmatrix} \begin{pmatrix} a_{{}^2D} \\ a_{{}^4S} \\ a_{{}^4D} \end{pmatrix}.$$

### 2.2 $6\times6$ 密度矩阵及其可观测量

对于单共振 $J^P = 1/2^-$，记 $a = \sqrt{1-x}, b = \sqrt{x}e^{i\Delta\Phi}$，跃迁算符 $T: \mathbb{C}^2 \to \mathbb{C}^6$ 将 $|M_J = \pm 1/2\rangle$ 映射为一对正交归一化态
$$|\psi_+\rangle = a|+1,+\tfrac{1}{2}\rangle - b|0,-\tfrac{1}{2}\rangle, \qquad |\psi_-\rangle = b|0,+\tfrac{1}{2}\rangle - a|-1,-\tfrac{1}{2}\rangle,$$
满足精确等距条件 $T^\dagger T = I_2$。对一般弱产生初态极化 $\rho_X = \frac{1}{2}(I_2 + \vec{P}\cdot\vec{\sigma})$（$|\vec{P}| \le 1$），$\rho_{AB} = T \rho_X T^\dagger$ 具有严格不变的全局纯度 $\mathrm{Tr}(\rho_{AB}^2) = \frac{1+|\vec{P}|^2}{2}$。

- **定理 A.1（非极化与纵极化精确 Negativity — 维度 I）：**
  对 $\vec{P}=0$，$\rho_{AB}^{T_B}$ 块对角化为两个正本征值 $(1-x)/2$ 与两个全等 $2\times 2$ 块 $\frac{1}{2}\begin{pmatrix} 0 & -ab^* \\ -a^*b & x \end{pmatrix}$，求和负本征值绝对值得
  $$\mathcal{N}(x, \vec{P}=0) = \frac{\sqrt{4x - 3x^2} - x}{2}.$$
  其在纯 $S$ 波 $x = 1/3$ 处取唯一全局极大 $\mathcal{N}_{\max} = 1/3$，且**一阶导数严格为零**（$\mathcal{N}''(1/3) = -2$，二次平坦展开 $\mathcal{N}(x) = \frac{1}{3} - (x-\frac{1}{3})^2 + \mathcal{O}((x-\frac{1}{3})^3)$）；纯 $D$ 波 $x=2/3$ 处 $\mathcal{N}(2/3) = \frac{1}{\sqrt{3}} - \frac{1}{3} \approx 0.244017$。纯纵极化 $P_L$ 下，
  $$\mathcal{N}(x, P_L) = \frac{\sqrt{(1-P_L)^2 x^2 + 4(1+P_L)^2 x(1-x)} + \sqrt{(1+P_L)^2 x^2 + 4(1-P_L)^2 x(1-x)} - 2x}{4},$$
  在 $|P_L|=1$ 时退化为纯态纠缠 $\sqrt{x(1-x)}$。

- **定理 A.2（局部幺正去相定理）：**
  局域 qutrit 相位门 $U_A(\Delta\Phi) = \mathrm{diag}(1, e^{-i\Delta\Phi}, 1)$ 满足 $(U_A(\Delta\Phi)\otimes I_2)\rho_{AB}(x,\Delta\Phi,\vec{P})(U_A^\dagger(\Delta\Phi)\otimes I_2) = \rho_{AB}(x,0,\vec{P})$。因此对任意孤立 $1/2^-$ 共振及任意极化 $\vec{P}$，所有局部幺正不变量（$\mathcal{N}, B_{\max}^{\text{sub}}, \mathrm{Tr}\rho^2, S(\rho_A)$）**严格不依赖 $\Delta\Phi$**。

- **A.3：子空间 CHSH 的限定。** 当 $x<1$，投影到横螺旋度对成功的概率为 $1-x$，条件值 $B_{(+1,-1)}=2\sqrt{1+P_T^2}$。纯纵极化不能由这个公式推出违背。$x=1$ 时该投影概率为零，态可分；$x=0$ 且 $P_T=0$ 时也是可分混合态。因此非零极化并非无条件的充分条件。对 $x=1/3$ 且仅有纵极化 $p=P_z\ge0$ 的基准，投影到 $\{+1,0\}$ 后，置 $t=\sqrt2(1+p)/(2+p)$、$u=(1+2p)/(2+p)$，得到 $B=2\sqrt{t^2+\max(t^2,u^2)}$。只有 $p\le1/\sqrt2$ 时才简化为 $4(1+p)/(2+p)$。

- **定理 A.4（$\mathcal{W}_3 \otimes \mathcal{P}_2$ Magic $M_2$ 的闭式解与全极化相位不变性 — 维度 IIIb）：**
  对这里的单极点 $1/2^-$ 态，算符基第四矩求和消去相对相位。在非极化极限，
  $$e^{-M_2(x, \vec{P}=0)} = \frac{21}{4}x^4 - 9x^3 + 6x^2 - 2x + \frac{3}{4},$$
  故 $M_2(1/3,0)=\ln(27/13)\simeq0.730888$、$M_2(2/3,0)\simeq0.790311$，且 $M_2'(1/3)=6/13$。它对 $x$ 有一阶响应，却不提供独立相位测量。

- **A.5：母态、取向与分析器需分别指定。**
  对非极化 $J^P = 3/2^-$，$\rho_{AB}^{(3/2)\,T_B}$ 的两个非平凡 $2\times 2$ 块的行列式正比于 $|H_{0,+1/2}|^2(|H_{+1,-1/2}|^2 - |H_{+1,+1/2}|^2)$，因此只要 $|H_{+1,-1/2}| \ge |H_{+1,+1/2}|$（对纯 ${}^4S_{3/2}$、纯 ${}^4D_{3/2}$ 及 `2504.07693` 的 $P_{cs}(4459)$ $3/2^-$ 极点均成立），非极化 $3/2^-$ 即为**严格 PPT 可分态（$\mathcal{N}=0$）**。这结论以母态为 $I_4/4$ 为前提。
  1. 令 $w$ 为非极化纯 $S$ 波 $1/2^-$ 态的权重，$\rho=w\rho_{1/2}+(1-w)\rho_{3/2}$，$\rho_{3/2}=(I_6-2\rho_{1/2})/4$。则
     $$\mathcal N=\max(0,w-2/3),\qquad \mathrm{Tr}(\rho^2)=(1-2w+3w^2)/4.$$
     但两态之差只含 $J_i\otimes\sigma_i$ 型关联。轻子分析器对 $J_i$ 的迹为零，故全部 23 个非平凡矩对两态及混合均为零。即使按质量分箱，归一化角分布也不提供 $w$ 的信息。这不排除质量谱本身或额外产生角携带信息。
  2. 在 $\Xi_b$ 的等权 $\lambda=\pm1/2$ 取向模型下，纯 ${}^4S_{3/2}$ 的负性恒为 $1/\sqrt3-1/3$，并非在横向变为可分。特定 OBE 复分波耦合才产生明显的角依赖。只对极角取平均不等于将母态替换为 $I_4/4$，还要处理方位相干。

### 2.3 单个自旋 1/2 态的 23 矩反演及其盲区

由于电磁衰变 $J/\psi \to \ell^+\ell^-$ 宇称守恒，$\mathrm{Tr}(M_\psi(\Omega_\psi) J_k) = 0$，对 $J/\psi$ 奇阶矢量极化 $T^1_M$ 完全盲视，仅保留 $L_V \in \{0, 2\}$（6 项实基函数）。结合弱衰变 $\Lambda \to p\pi^-$（PDG 2025/2026 $\alpha_\Lambda = 0.748 \pm 0.008$，$L_B \in \{0,1\}$ 共 4 项），四体联合角分布 $W(\Omega_\psi, \Omega_\Lambda) = \mathrm{Tr}[\rho_{AB}(M_\psi \otimes M_\Lambda)]$ 共含 $6\times 4 - 1 = 23$ 个可测实角矩。对 $J^P = 1/2^-$，其中 **19 个一般非零矩 + 4 个精确自旋-$1/2$ 零检验**（$\langle P_{22c}\rangle = \langle P_{22s}\rangle = \langle P_{22c} n_z\rangle = \langle P_{22s} n_z\rangle = 0$）在非退化条件下约束 5 个参数 $(x, \Delta\Phi, P_x, P_y, P_z)$：

1. **纵向螺旋度权重 $x$**（不依赖 $\vec{P}, \Delta\Phi, \alpha_\Lambda$）：
   $$x = \frac{1 - 10\langle P_{20}\rangle}{3}.$$
2. **母粒子极化矢量**（已知 $\alpha_\Lambda\ne0$）：
   $$P_z = \frac{30}{\alpha_\Lambda(1+x)}\langle P_{20} n_z\rangle, \qquad P_x = \frac{15}{\alpha_\Lambda}\big[\langle P_{20} n_x\rangle - \langle P_{22c} n_x\rangle\big], \qquad P_y = \frac{15}{\alpha_\Lambda}\big[-\langle P_{20} n_y\rangle - \langle P_{22c} n_y\rangle\big].$$
3. **$0<x<1$ 时相位正弦的提取：**
   - **单 $J/\psi$ 横极化条件化相位矩**（需 $P_T \neq 0$，无 $\alpha_\Lambda$ 稀释且系数大 $3\times$）：
     $$\sin\Delta\Phi = \frac{5}{\sqrt{2}\,P_T^2\sqrt{x(1-x)}}\big(P_x\langle P_{21s}\rangle - P_y\langle P_{21c}\rangle\big).$$
   - **四体联合矩**（$\vec P=0$ 时仍有灵敏度）：
     $$\sin\Delta\Phi = -\frac{15}{2\sqrt{2}\,\alpha_\Lambda\sqrt{x(1-x)}}\big(\langle P_{21c} n_y\rangle + \langle P_{21s} n_x\rangle\big).$$
4. **强相位 $\cos\Delta\Phi$**（解除 $\Delta\Phi \leftrightarrow \pi - \Delta\Phi$ 象限简并，严格需要 $|\vec{P}| \neq 0$）：
   $$\cos\Delta\Phi = \frac{15}{\sqrt{2}\,\alpha_\Lambda (P_x^2+P_y^2+2P_z^2)\sqrt{x(1-x)}}\big(P_x\langle P_{21c} n_z\rangle + P_y\langle P_{21s} n_z\rangle - P_z\langle P_{21c} n_x\rangle + P_z\langle P_{21s} n_y\rangle\big).$$

分子中有两个纵向项，均正比于 $P_z^2\cos\Delta\Phi$。因此分母不能写成 $|\vec P|^2$；纯纵向反例 $\Delta\Phi=\pi/3$ 的旧值为 1，正确值为 $1/2$。在 $\vec P=0$ 时一般只剩正弦，$x=0,1$ 时相对相位没有定义。反演只对限定的单共振模型成立，不是对任意 $6\times6$ 密度矩阵的完整层析。

### 2.4 四类竞争结构假设（$H_{A1}$–$H_{A4}$）的动力学投影
- **$H_{A1}$：** 采用给定形状因子和截断的 $D,D^*$ 交换三角圈，另取 `2504.07693` 的复分波耦合。这里没有独立重解九通道 BbS 方程，也没有用宽度唯一固定螺旋度比。
- **$H_{A2}$（紧致五夸克 CMI 本征态，`1904.09891`）：** 通过精确 $SU(2)_s$ $9j$ 符号与 $SU(3)_c$ 色单态交叠将 $(nnsc\bar{c})^{I=0}$ 投影至 $|\Lambda\otimes J/\psi; J\rangle$；由于总交叠系数 $c_{\Lambda J/\psi}$ 在螺旋度比中精确消去，领头阶为纯 $S$ 波落散（$x=1/3, \Delta\Phi=0$），并计入相对论下分量与张量混合误差带 $F_2/F_1 \in [-3, +3]$（$|\Delta\Phi|\lesssim 3^\circ$）。
- **$H_{A3}$：** 纯 $S$ 波基准与 $H_{A2}$ 的领头阶相同。有限反冲带是对未定参数的敏感性扫描。
- **$H_{A4}$（双极点 $3/2^- + 1/2^-$ 重叠与近阈尖点）：** 按 LHCb `2012.10380` 双峰假设（$4454.9\text{ MeV}$ 与 $4467.8\text{ MeV}$）与 `2504.07693` 双极点按非相干模型构筑 $\rho_{AB}(\sqrt{s}) = w_{3/2}(\sqrt{s})\rho^{(3/2)} + w_{1/2}(\sqrt{s})\rho^{(1/2)}$，并在 $P_{cs}(4338)$ 扫描跨 $\Xi_c^0\bar{D}^0 / \Xi_c^+ D^-$ 阈值（$4335.28 / 4337.37\text{ MeV}$）尖点。 OBE 模型的窄峰在此取示例宽度 7.5 MeV，非原极点宽度 2.0 MeV。

---

## 第三章 通道 B 解析推导：$f_0(1710)\to\omega\omega$ 与 $f_0(2100)\to\phi\phi$（$3 \otimes 3$ 双 Qutrit 态）

*(数值与符号验证脚本：[`channel_b/run_channel_b.py`](../channel_b/run_channel_b.py)；文献库：[`literature/data_B.json`](../literature/data_B.json))*

### 3.1 硬运动学防线与相对论助推因子 $\kappa_{\text{kin}}$

*(符号消歧说明：为避免跨通道符号冲突，本章记双矢量相对论助推因子为 $\kappa_{\text{kin}} \equiv (p_1\cdot p_2)/(m_1 m_2)$，第四章通道 C 记无量纲阈值逆比为 $\kappa_C \equiv 4m_{\Lambda_c}^2/s = 1/\tau$，记共振 Pauli/Dirac 顶点比为 $\kappa_R \equiv F_2^{\text{res}}/F_1^{\text{res}}$。)*

依据 PDG 2025/2026 质量：$2m_\phi = 2038.92\text{ MeV} > M_{f_0(1710)} = 1733^{+8}_{-7}\text{ MeV}$（亏损 $-305.92\text{ MeV} \approx -2.0\,\Gamma_{f_0(1710)}$），故**在壳 $f_0(1710)\to\phi\phi$ 运动学严格禁戒**（由代码显式硬防线拦截）。基准在壳通道确定为：
- $f_0(1710)\to\omega\omega$：$\kappa_{\text{kin}} = \frac{M_X^2 - 2m_\omega^2}{2m_\omega^2} = 1.4514$（$p = 371.8\text{ MeV}$，$1/\kappa_{\text{kin}} = 0.6890$）；
- $f_0(2100)\to\phi\phi$：PDG 2025 $M = 2095^{+17}_{-19}\text{ MeV}$ 对应 $\kappa_{\text{kin}} = 1.1115$（$p = 240.7\text{ MeV}$，$1/\kappa_{\text{kin}} = 0.8997$；灵敏度检验覆盖 BESIII `1602.01523` $2101\text{ MeV}$ 与 Sarantsev `2103.09680` $2075\text{ MeV}$）；
- 辅以近阈 Breit–Wigner 上尾 $f_0(1710)\to\omega\phi$（$\kappa_{\text{eff}} = 1.272$）、双 $K^*$ 宽化涂抹尾 $f_0(1710)\to K^*\bar{K}^*$（$\kappa_{\text{eff}} = 1.287$）及大跨味杠杆臂 $f_0(2100)\to\omega\omega$（$\kappa_{\text{kin}} = 2.5825$）。

### 3.2 协变振幅、纯旋转基约定与精确倒数对偶基准

宇称守恒标量衰变 $0^{++} \to V_1(p_1,\varepsilon_1)V_2(p_2,\varepsilon_2)$ 的一般协变振幅仅含两个复形状因子：
$$\mathcal{M} = g_S(\varepsilon_1^*\cdot\varepsilon_2^*) + \frac{g_D}{M_X^2}(\varepsilon_1^*\cdot p_2)(\varepsilon_2^*\cdot p_1).$$
在纯旋转 $R_y(\pi)$ 螺旋度基中（使阈值 $L=0,S=0$ 单态成为全正系数稳定子态 $|\Phi_3^+\rangle = \frac{1}{\sqrt{3}}(|++\rangle+|00\rangle+|--\rangle)$，与 `2412.13455` 的 Jacob–Wick 符号差仅对应 $H_{00} = -F_{00}$ 且所有物理角分布严格不变），精确螺旋度比为
$$z \equiv \frac{H_{00}}{H_{++}} = \kappa_{\text{kin}} + \frac{p^2}{m_1 m_2}\frac{g_D}{g_S}, \qquad f_L = \frac{|z|^2}{|z|^2 + 2}, \qquad \delta = \arg(z), \qquad \frac{A_D}{A_S} = \frac{\sqrt{2}(1-z)}{z+2}.$$
由此得到两条零参数**精确倒数对偶基准**：
1. **纯标量胶球场强算符 $\mathcal{L}_G = \frac{g_G}{4}G V_{1,\mu\nu}V_2^{\mu\nu}$：**
   $$\frac{H_{00}^{(G)}}{H_{++}^{(G)}} = \frac{1}{\kappa_{\text{kin}}} = \frac{2 m_1 m_2}{M_X^2 - m_1^2 - m_2^2}, \qquad f_L^{(G)} = \frac{1}{1 + 2\kappa_{\text{kin}}^2} \xrightarrow{\kappa_{\text{kin}}\to\infty} 0 \quad (S\to\ln 2,\, \mathcal{N}\to 1/2).$$
2. **矢量分子非导数接触算符 $\mathcal{L}_{\text{mol}} = g_S X V_{1,\mu}V_2^\mu$（$g_D=0$）：**
   $$\frac{H_{00}^{(\text{mol})}}{H_{++}^{(\text{mol})}} = \kappa_{\text{kin}} = \frac{M_X^2 - m_1^2 - m_2^2}{2 m_1 m_2}, \qquad f_L^{(\text{mol})} = \frac{\kappa_{\text{kin}}^2}{\kappa_{\text{kin}}^2 + 2} \xrightarrow{\kappa_{\text{kin}}\to\infty} 1 \quad (S\to 0,\, \mathcal{N}\to 0).$$

### 3.3 四大核心解析定理：相位盲视、三次镜像简并、CGLMP 破简并与 $\cos(3\delta)$ 魔性

对于单共振纯态 $|\psi(f_L, \delta)\rangle = \sqrt{f_L}|00\rangle + \sqrt{\frac{1-f_L}{2}}e^{-i\delta}(|++\rangle+|--\rangle)$：

- **定理 B.1（LU 不变量的精确相位盲视与一维坍缩）：**
  局域对角幺正算符 $U_A(\delta) = \mathrm{diag}(e^{+i\delta}, 1, e^{+i\delta})$ 满足 $(U_A(\delta)\otimes I_3)|\psi(f_L,\delta)\rangle = |\psi(f_L,0)\rangle$。故**全部局域幺正不变量**（$S(\rho_V), \mathcal{N}(\rho), \mathcal{C}_3(\rho), I_3^{\max}(\rho)$）均严格满足 $\partial\mathcal{F}/\partial\delta \equiv 0$，且完全坍缩为单参数 $f_L$ 的非单调函数（不可作为独立维度叠加）：
  $$S(\rho_V) = -f_L\ln f_L - (1-f_L)\ln\!\left(\frac{1-f_L}{2}\right), \qquad \mathcal{N}(\rho) = \frac{1-f_L}{2} + \sqrt{2f_L(1-f_L)}, \qquad \mathcal{C}_3(\rho) = \sqrt{1 + 2f_L - 3f_L^2}.$$

- **定理 B.2（维度 I 的近阈三次镜像简并定理）：**
  令 $\kappa_{\text{kin}} = 1 + \epsilon$（$\epsilon \ll 1$）。倒数对偶双基准满足 $f_L^{(G)} = \frac{1}{3} - \frac{4}{9}\epsilon + \frac{10}{27}\epsilon^2 + \mathcal{O}(\epsilon^3)$ 与 $f_L^{(\text{mol})} = \frac{1}{3} + \frac{4}{9}\epsilon - \frac{2}{27}\epsilon^2 + \mathcal{O}(\epsilon^3)$，一阶近似下对称分布于纠缠极大值 $f_L = 1/3$ 两侧。代入精确泰勒展开 $\mathcal{N}(\frac{1}{3}+\Delta) = 1 - \frac{27}{16}\Delta^2 + \frac{81}{64}\Delta^3 + \mathcal{O}(\Delta^4)$ 与 $S(\frac{1}{3}+\Delta) = \ln 3 - \frac{9}{4}\Delta^2 + \frac{9}{8}\Delta^3 + \mathcal{O}(\Delta^4)$ 后，**一阶 $\mathcal{O}(\epsilon)$ 与二阶 $\mathcal{O}(\epsilon^2)$ 项同时精确相消**：
  $$\mathcal{N}\!\left(f_L^{(G)}\right) - \mathcal{N}\!\left(f_L^{(\text{mol})}\right) = \frac{2}{9}\epsilon^3 - \frac{1}{3}\epsilon^4 + \mathcal{O}(\epsilon^5), \qquad S\!\left(f_L^{(G)}\right) - S\!\left(f_L^{(\text{mol})}\right) = \frac{32}{81}\epsilon^3 + \mathcal{O}(\epsilon^4).$$
  三次抑制针对指定的两个倒数算符。加入交换项或其他振幅后不能直接沿用此级数估算统计需求。

- **定理 B.3（固定基 $I_3^{\text{fixed}}$ 破除镜像简并 vs 全局 $SU(3)\otimes SU(3)$ 优化 $I_3^{\max}$ — 维度 II）：**
  1. 物理螺旋度固定基 CGLMP 算符给出精确闭式：
     $$I_3^{\text{fixed}}(f_L, \delta) = 2(1 - f_L) + 4\sqrt{\frac{2}{3}f_L(1-f_L)}\,\cos\delta.$$
     $\delta=0$ 时，极大点为 $f_L^\star=(11-\sqrt{33})/22\simeq0.238883516$。在 $f_L=1/3$ 处斜率 $-2+2/\sqrt3$ 非零。
  2. 先用局部相位门去相，再在实际 $f_L$ 上逐一计算候选测量基的期望，不插值极值。取值至少达到固定基与 Schmidt 最优置换，且不超过谱上界。提升不一定严格：$f_L=1/4$ 时 Schmidt 值 $3/2+\sqrt2$ 已饱和上界，见 [B 推导第 3 节](../channel_b/derivation_B.md)。

- **定理 B.4（双 Qutrit Weyl–Heisenberg Magic $M_2(f_L, \delta)$ 精确闭式与 $\cos(3\delta)$ 非 Clifford 相位灵敏度 — 维度 III）：**
  对 81 个算符的期望取四次方求和可得
  $$M_2(f_L, \delta) = -\ln\!\left[\frac{1}{2}\left(7 f_L^4 - 4 f_L^3 - 6 f_L^2 + 4 f_L + 1\right) + 2\sqrt{2}\, f_L^{3/2}(1 - f_L)^{5/2} \cos(3\delta)\right].$$
  $f_L=1/3$ 时，$\delta=0$ 与 $2\pi/3$ 都有 $M_2=0$，但后一例 $\cos\delta<0$。$\delta=\pi$ 时 $M_2=\ln(81/49)$。仅从余弦符号不能推断魔性大小。

### 3.4 三维联合角分布、$T^1_M$ 奇阶盲区与宇称闭合定理

对于 $V \to PP$（$\phi\to K^+K^-, K^*\to K\pi$）与 $V \to 3\pi$（$\omega\to\pi^+\pi^-\pi^0$，以 Dalitz 平面法矢 $\hat{n}_\omega = (\vec{p}_{\pi^+}\times\vec{p}_{\pi^-})/|\vec{p}_{\pi^+}\times\vec{p}_{\pi^-}|$ 为分析矢量），二者具有完全相同的 $P$-波秩-0/秩-2 分析张量（分析本领 $\alpha=+1$），归一化三维角分布为（参见 `2412.13455v3` 的式 (17)、(23)、(30)，注意螺旋度约定）：
$$W(\theta_1, \theta_2, \chi;\, f_L, c_\delta) = \frac{9}{8\pi}\!\left[f_L \cos^2\theta_1\cos^2\theta_2 + \frac{1-f_L}{4}\sin^2\theta_1\sin^2\theta_2(1+\cos 2\chi) - \frac{1}{4}\sqrt{2f_L(1-f_L)}\,c_\delta\sin 2\theta_1\sin 2\theta_2\cos\chi\right],$$
其中 $c_\delta \equiv \cos\delta$。直接积分得出关键层析结论：
1. **无权重方位角平均恒为零：** $\langle\cos\chi\rangle \equiv 0$、$\langle\sin\chi\rangle \equiv 0$，提取 $\cos\delta$ 必须使用极角加权见证：
   $$\langle P_2(\cos\theta_1)\rangle = p_{\text{sig}}\frac{3f_L - 1}{5}, \qquad \langle\cos 2\chi\rangle = p_{\text{sig}}\frac{1-f_L}{2}, \qquad W_{\cos\chi} \equiv \langle\sin 2\theta_1\sin 2\theta_2\cos\chi\rangle = -p_{\text{sig}}\frac{8}{25}\sqrt{2f_L(1-f_L)}\cos\delta.$$
2. **宇称闭合的范围：** 强衰变分析器不测矢量的奇秩极化。单个纯 $0^{++}$ 态在 $0<f_L<1$ 时可由 $f_L,\cos\delta$ 重构到复共轭歧义；所列标量在该变换下不变。对任意本底混态不能沿用此结论。
3. **两种 Fisher 问题：** 令 $u_i=\cos\theta_i$，$p$ 为已知信号分数，均匀本底下对方位角积分得到
   $$W_{\rm pol}=\frac{9p}{4}\left[f_Lu_1^2u_2^2+\frac{1-f_L}{4}(1-u_1^2)(1-u_2^2)\right]+\frac{1-p}{4}.$$
   双极角仅估计 $f_L$；三角联合估计 $(f_L,\cos\delta)$。后者在 $p=1,|\cos\delta|=1$ 的节点不正则，不能用裁剪后的逆矩阵估算样本量。已知均匀本底能填平节点，但边界约束仍在。

### 3.5 四个模型及其先验
- **$H_{B1}$（纯标量胶球）：** $\frac{H_{00}}{H_{++}} = \frac{1+\xi_G\kappa_{\text{kin}}}{\kappa_{\text{kin}}+\xi_G}e^{i\phi_G}$，扫描次领头算符与重散射相位 $|\xi_G|\le 0.25, |\phi_G|\le 0.25\text{ rad}$ 及 PDG 质量误差。
- **$H_{B2}$：** 三维约化交换模型的分子取 $k_{1,2}=(M_X/2,\pm\vec k)$，故 $k_1-p_1=p_2-k_2$。标量权重中仍用 $\omega_k=\sqrt{m_{K^*}^2+\vec k^2}$；这不是完整协变三角圈。设接触和交换横向振幅的复比为 $a$，交换纵横比为 $r_t$，则 $z=(\kappa_{\rm kin}+a r_t)/(1+a)$。名义扫描仅取同相正权，再对总比值加相位。若允许 $a=(\kappa_{\rm kin}-z_G)/(z_G-r_t)$，在非退化时可以重现 $z_G=1/\kappa_{\rm kin}$，但会伴随强烈的速率相消。
- **$H_{B3}$：** 在非相对论 ${}^3P_0$ 和指定横向算符之间插值，并扫描混合相位。后者并非由 Ward 恒等式唯一决定。
- **$H_{B4}$：** 因子化双夸克模型采用下列 Fierz 投影基准：
  $$H_{++}^{(B4)} = \frac{\sqrt{3}}{2}\cos\theta_{\text{diq}}\frac{1+r_T\kappa_{\text{kin}}}{1+r_T} - \frac{1}{2}\sin\theta_{\text{diq}}, \qquad H_{00}^{(B4)} = \frac{\sqrt{3}}{2}\cos\theta_{\text{diq}}\frac{\kappa_{\text{kin}}+r_T}{1+r_T} - \frac{1}{2}\sin\theta_{\text{diq}}\kappa_{\text{kin}},$$
  当 $\theta_{\rm diq}=\pi/2$，纵横比等于接触项的 $\kappa_{\rm kin}$。$H_{B3}$ 与 $H_{B4}$ 均施加数值为 0.15、归一化不同的速率截断；这不是实验宽度拟合。

---

## 第四章 通道 C 解析推导：$e^+e^- \to \gamma^*/\psi(4660)/Y(1^{--}) \to \Lambda_c^+\bar{\Lambda}_c^-$（$2 \otimes 2$ 角度条件化混合态）

*(数值与符号验证脚本：[`channel_c/run_channel_c.py`](../channel_c/run_channel_c.py)；文献库：[`literature/data_C.json`](../literature/data_C.json))*

### 4.1 Sachs 形状因子、符号约定统一与秩-2 精确自旋密度矩阵

定义无量纲阈值比 $\tau = s/(4m_{\Lambda_c}^2) = 1/\kappa_C = 1/(1-\beta^2)$（其中 $\kappa_C \equiv 4m_{\Lambda_c}^2/s$），电磁/矢量流 Sachs 形状因子 $G_M = F_1 + F_2$、$G_E = F_1 + \tau F_2$ 及 Pauli/Dirac 顶点比 $\kappa_{\rm tot}\equiv F_2/F_1$ 满足
$$\frac{G_E(s)}{G_M(s)} = \frac{1 + \tau\kappa_{\rm tot}(s)}{1 + \kappa_{\rm tot}(s)} \equiv R(s)e^{i\Delta\Phi(s)}, \qquad \alpha_\psi(s) = \frac{1 - \kappa_C R^2}{1 + \kappa_C R^2} = \frac{1 - r^2}{1 + r^2}, \qquad r \equiv \frac{R}{\sqrt{\tau}} = \sqrt{\frac{1-\alpha_\psi}{1+\alpha_\psi}}.$$

这里 $\Delta\Phi=\arg G_E-\arg G_M$；和 `2508.11400v4` 表 III 比较时使用相反的 BESIII 定义 $\Delta\Phi_{\rm BESIII}=\arg G_M-\arg G_E$。$\alpha_0$ 采用与 `2307.07316` 一致的定义。核磁子 $0.24\,\mu_N$ 换成粲重子磁子为 $0.24 M_{\Lambda_c}/m_p\simeq0.58485$。

对单矢量交换和非极化束流，在 $I_0>0$ 的条件角上有秩至多为 2 的谱分解（下式取非退化参数，零权重项按连续极限处理）：
$$\rho(\alpha_\psi, \Delta\Phi, \Theta) = w_\perp(\Theta)|\Phi^+\rangle\langle\Phi^+| + w_\parallel(\Theta)|\chi_\parallel(\Theta)\rangle\langle\chi_\parallel(\Theta)|,$$
其中 $w_\perp(\Theta) = \frac{1+\alpha_\psi}{2I_0(\Theta)}$，$w_\parallel(\Theta) = \frac{1+\alpha_\psi\cos 2\Theta}{2I_0(\Theta)}$，$I_0(\Theta) \equiv 1 + \alpha_\psi\cos^2\Theta$，$|\chi_\parallel(\Theta)\rangle = \frac{\cos\Theta|\Phi^-\rangle + r e^{i\Delta\Phi}\sin\Theta|\Psi^+\rangle}{\sqrt{\cos^2\Theta + r^2\sin^2\Theta}}$。全部非零 Bloch–Fano 分量为：
$$P_y^{(1)} = P_y^{(2)} = \frac{\sqrt{1-\alpha_\psi^2}\sin\Delta\Phi\sin\Theta\cos\Theta}{I_0(\Theta)}, \qquad C_{xz} = C_{zx} = \frac{\sqrt{1-\alpha_\psi^2}\cos\Delta\Phi\sin\Theta\cos\Theta}{I_0(\Theta)},$$
$$C_{xx} = \frac{\sin^2\Theta}{I_0(\Theta)}, \qquad C_{yy} = \frac{-\alpha_\psi\sin^2\Theta}{I_0(\Theta)}, \qquad C_{zz} = \frac{\alpha_\psi + \cos^2\Theta}{I_0(\Theta)}.$$

### 4.2 任意 $(\alpha_\psi, \Delta\Phi, \Theta)$ 的全部精确闭式 QI 表达式

以下表达式与 [C 通道程序](../channel_c/run_channel_c.py) 的数值稳定实现等价；误差与取样范围见结果文件。

1. **Wootters Concurrence（维度 I）：**
   $$\mathcal{C}(\alpha_\psi, \Delta\Phi, \Theta) = \frac{\left|(1+\alpha_\psi) - \sqrt{(1+\alpha_\psi\cos 2\Theta)^2 - (1-\alpha_\psi^2)\sin^2(2\Theta)\sin^2\Delta\Phi}\right|}{2(1+\alpha_\psi\cos^2\Theta)}.$$
2. **Negativity 与精确可分轨迹（维度 I）：** 特征多项式精确分解为两二次因式之积，判别式为 $K \equiv 4\sin^2\Theta[\alpha_\psi + \cos^2\Theta(\sin^2\Delta\Phi + \alpha_\psi^2\cos^2\Delta\Phi)]$：
   $$\mathcal{N}(\alpha_\psi, \Delta\Phi, \Theta) = \begin{cases} \dfrac{\sqrt{(1+\alpha_\psi\cos 2\Theta)^2 + K} - (1+\alpha_\psi\cos 2\Theta)}{4(1+\alpha_\psi\cos^2\Theta)}, & K \ge 0, \\[8pt] \dfrac{\sqrt{(1+\alpha_\psi)^2 + |K|} - (1+\alpha_\psi)}{4(1+\alpha_\psi\cos^2\Theta)}, & K < 0, \end{cases}$$
   当 $I_0>0$ 时，$\mathcal N=\mathcal C=0\iff K=0$。对于 $-1<\alpha_\psi<0$，需使 $\cos^2\Theta=-\alpha_\psi/[\alpha_\psi^2+(1-\alpha_\psi^2)\sin^2\Delta\Phi]$ 严格小于 1，等价于 $\sin^2\Delta\Phi>-\alpha_\psi/(1-\alpha_\psi)$。等号仅给端点。例如 $\alpha_\psi=-1/2,\sin^2\Delta\Phi=1/2$ 时内角解为 $\cos^2\Theta=4/5$。
3. **Horodecki $m_{12}$ 与贝尔非定域角窗口 $\Delta\Theta_{\text{Bell}}$（维度 II）：**
   $$m_{12}(\Theta) = e_+^2(\Theta) + \max\!\big(e_-^2(\Theta), C_{yy}^2(\Theta)\big), \qquad e_\pm(\Theta) = \frac{1+\alpha_\psi \pm \sqrt{(\cos 2\Theta+\alpha_\psi)^2 + (1-\alpha_\psi^2)\sin^2(2\Theta)\cos^2\Delta\Phi}}{2I_0(\Theta)}.$$
   对 $0<\alpha_\psi<1,\sin\Delta\Phi\ne0$，角窗口为
   $$\Delta\Theta_{\text{Bell}}(\alpha_\psi > 0, \Delta\Phi) = 2\arctan\!\left(\frac{\alpha_\psi}{\sqrt{2(1-\alpha_\psi^2)}\,|\sin\Delta\Phi|}\right),$$
   $\alpha_\psi<0$ 的一般情形按 $m_{12}=1$ 边界数值求解。$\alpha_\psi=0$ 时无严格违背；$|\alpha_\psi|=1$ 或相位正弦为零而 $\alpha_\psi\ne0$ 时，窗口的测度为 $\pi$，不包括零产生率点。
4. **混合态 Magic $M_2$（维度 III）：**
   $$M_2(\rho) = -\ln\!\left(\frac{1 + 2P_y^4 + C_{xx}^4 + C_{yy}^4 + C_{zz}^4 + 2C_{xz}^4}{1 + 2P_y^2 + C_{xx}^2 + C_{yy}^2 + C_{zz}^2 + 2C_{xz}^2}\right),$$
   因 $P_y^4 + C_{xz}^4 \propto 1 - 2\sin^2\Delta\Phi(1-\sin^2\Delta\Phi)$，亦仅是 $(\alpha_\psi, \sin^2\Delta\Phi, \Theta)$ 的精确代数函数。
5. **特征角特化：**
   - $\Theta = \pi/2$：$\mathcal{C}(\pi/2)=|\alpha_\psi|$，$\mathcal{N}(\pi/2)=|\alpha_\psi|/2$，$m_{12}(\pi/2)=1+\alpha_\psi^2$，$M_2(\pi/2)=\ln\frac{1+\alpha_\psi^2}{1+\alpha_\psi^4}$，在 $\alpha_\psi\ne0$ 的可微区间斜率 $d\mathcal{C}(\pi/2)/d\sqrt{s} = \mathrm{sgn}(\alpha_\psi)\,d\alpha_\psi/d\sqrt{s}$。
   - $\Theta = \pi/4$：$\mathcal{C}(\pi/4) = \frac{|(1+\alpha_\psi)-\sqrt{1-(1-\alpha_\psi^2)\sin^2\Delta\Phi}|}{2+\alpha_\psi}$。

### 4.3 相位分支与散射角平均

- **定理 C.1（$\Theta=\pi/2$ 完全相位盲视）：** 在 $\Theta=\pi/2$ 处 $L_{xz}=L_{yz}=0$，消除一切 $G_E\text{--}G_M$ 干涉，故 $\rho(\pi/2)$ 严格独立于 $\Delta\Phi$；欲在 QI 空间探测相对相位，**必须**考察 $\Theta\neq\pi/2$（如 $\Theta=\pi/4$ 及 $\Delta\Theta_{\text{Bell}}$）。
- **定理 C.2（全域 $\cos\Delta\Phi$ 符号不变性定理 — Gap-C 关键突破）：** 对 $I_0>0$ 的 $(\alpha_\psi, \Delta\Phi, \Theta)$，两条象限分支 $\Delta\Phi$ 与 $\pi-\Delta\Phi$（同 $\sin\Delta\Phi$、反号 $\cos\Delta\Phi$）由精确反幺正局域 Clifford 等价相联系：
  $$\rho(\alpha_\psi, \pi - \Delta\Phi, \Theta) = (\sigma_x \otimes \sigma_x)\,\rho(\alpha_\psi, \Delta\Phi, \Theta)^T\,(\sigma_x \otimes \sigma_x).$$
  因此 $\mathcal N,\mathcal C,m_{12},\Delta\Theta_{\rm Bell},M_2$ 不受余弦分支影响；$C_{xz}$ 则会反号。分支不变性不消除输入误差。
- 对称全角接受度下若先按 $I_0\sin\Theta$ 加权平均密度矩阵，奇函数 $P_y,C_{xz}$ 的平均为零，因而丢失这些相位信息。这不意味着对称但非均匀的接受度保持同样的可分区间：均匀或已校正时为 $[-1/3,0]$，若额外乘以 $\sin^2\Theta$ 则为 $[-1/5,0]$。一般不能交换“对态取平均”和“计算非线性 QI 标量”的次序。

### 4.4 通道 C 四类结构假设（$H_{C1}$–$H_{C4}$）与 $^3S_1 / ^3D_1$ 顶点基准

以下是**孤立顶点**的基准，不是含背景及其他共振的总形状因子。由 $\sqrt\tau G_M=(A_S+A_D/\sqrt2)/\sqrt3,\ G_E=(A_S-\sqrt2 A_D)/\sqrt3$，在 $\sqrt s=4.6612$ GeV 处得到：
- **纯 ${}^3S_1$：** $\kappa_R({}^3S_1) = +1/\sqrt{\tau} = +0.9811$（$\alpha_\psi = 0$）；
- **纯 Dirac $\gamma^\mu$（HQSS 强子粲偶素 $H_{C4}$ 领头阶）：** $\kappa_R = 0$（重夸克自旋对称修正带 $|\kappa_R| \le 0.35$）；
- **纯 ${}^3D_1$：** $\kappa_R({}^3D_1) = -\frac{1+2\sqrt{\tau}}{\tau+2\sqrt{\tau}} = -0.9873$（$\alpha_\psi = -3/5$）。

具体四类假设为：$H_{C1}$（扩展 VMD + 常规激发粲偶素 $\psi(4500/4660/4790/4900)$，含原文基准 $H_{C1a}$ 与全局重拟合 $H_{C1b}$）、$H_{C2}$（$D_s^*\bar{D}_{s1}(2536)$ 耦合道 Flatté 分子态，阈值 $4.64731\text{ GeV}$ + 弹性 $\Lambda_c\bar{\Lambda}_c$ 末态相互作用相位 $e^{i c_{\text{FSI}}\beta}$）、$H_{C3}$（紧致四夸克 $[cq][\bar{c}\bar{q}]$，含单共振 $H_{C3,\text{1res}}$、实 $\kappa_R$ 剖面扫描 $H_{C3a}$ 与复自由 $\kappa_R$ 审计 $H_{C3b}$）、$H_{C4}$（强子粲偶素 $\psi(2S)f_0(980)$ 核，$|\kappa_R| \le 0.35$）。

对单个顶点，取 $u=G_E/(\sqrt\tau G_M)$，则 $A_D/A_S=\sqrt2(1-u)/(2+u)$。分母接近零时，$\kappa_R$ 的微小偏移可产生很大的分波变化，故数值接近纯 D 波点不等价于纯 D 波。

### 4.5 标定与检验

$H_{C2}$ 中 $G_E\mapsto e^{ic_{\rm FSI}\beta}G_E$。实参数下相位因子的模为 1，所以 16 个截面及 13 个 $\alpha_0$ 的残差不含 $c_{\rm FSI}$。这 29 个分量只拟合其余 11 个参数，未定相位不用于推断 QI。包含 13 个相位正弦的 42 分量拟合才释放该参数。

统计工作模型令每个误差为统计与系统误差的平方和开方，不推定真实协方差为对角阵。固定 Chen 点不扣拟合参数；重拟合考虑边界及局部解。条件自助校准的方法与结果见 [统一判定报告](02_verdict_and_gap_audit.md)。
