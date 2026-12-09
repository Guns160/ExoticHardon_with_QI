# PHYS-2026-001 统一解析推导文档：三大基准奇特强子衰变道中的终态量子信息可观测量体系与层析重构映射

**项目代号：** PHYS-2026-001（*Final-State Quantum Information Observables as Structural Discriminants for Exotic Hadrons across Three Benchmark Decay Channels*）  
**核心代码与独立验证：** 共享量子信息核心库 [`common/qi_observables.py`](file:///home/antigravity/phys_2026_001/common/qi_observables.py)（45/45 单元测试通过 [`test_qi_observables.py`](file:///home/antigravity/phys_2026_001/common/test_qi_observables.py)）、独立符号与数值交叉审计 [`verification/verify_foundations.py`](file:///home/antigravity/phys_2026_001/verification/verify_foundations.py) 及总审计报告 [`verification/final_audit_report.md`](file:///home/antigravity/phys_2026_001/verification/final_audit_report.md)  
**原始文献溯源：** [`literature/sources_index.md`](file:///home/antigravity/phys_2026_001/literature/sources_index.md)（全部 16 篇指定论文 + 1 篇伴随论文 `2312.16753` 均直接由 arXiv 官方 LaTeX 源码逐字抽取，并经 INSPIRE-HEP 与 PDG 2025/2026 校验）  
**分通道解析原文：** [`channel_a/derivation_A.md`](file:///home/antigravity/phys_2026_001/channel_a/derivation_A.md) · [`channel_b/derivation_B.md`](file:///home/antigravity/phys_2026_001/channel_b/derivation_B.md) · [`channel_c/derivation_C.md`](file:///home/antigravity/phys_2026_001/channel_c/derivation_C.md)

---

## 第一章 统一理论框架：二体终态自旋密度矩阵与四维正交量子信息可观测量

### 1.1 广义二体自旋密度矩阵 $\rho_{AB}(\sqrt{s}, \Omega)$ 与张量约定

对于任意奇特强子候选态的二体强/电磁产生与衰变过程 $X \to A(s_A) + B(s_B)$，其终态自旋希尔伯特空间为 $\mathcal{H}_{AB} = \mathbb{C}^{d_A} \otimes \mathbb{C}^{d_B}$（$d_k = 2s_k + 1$）。本文统一采用标准 Kronecker 张量积指标序 $|i\rangle_A \otimes |j\rangle_B \leftrightarrow i \cdot d_B + j$（与 `numpy.kron(A, B)` 完全一致）：
- **通道 A（$3 \otimes 2$ 混合态）：** $P_{cs}(4338)^0 / P_{cs}(4459)^0 \to J/\psi(1^-) + \Lambda(1/2^+)$，$d = 6$；$J/\psi$ 螺旋度基序 $\{|+1\rangle, |0\rangle, |-1\rangle\}$，$\Lambda$ 螺旋度基序 $\{|+1/2\rangle, |-1/2\rangle\}$。
- **通道 B（$3 \otimes 3$ 双 qutrit 纯态及本底混合态）：** $f_0(1710) \to \omega\omega$ 与 $f_0(2100) \to \phi\phi$（附加近阈上尾 $\omega\phi, K^*\bar{K}^*$ 与跨味杠杆臂 $f_0(2100)\to\omega\omega$），$d = 9$；双矢量介子采用纯旋转 $R_y(\pi)$ 螺旋度基序 $\{|+1\rangle, |0\rangle, |-1\rangle\}^{\otimes 2}$。
- **通道 C（$2 \otimes 2$ 角度条件化混合态）：** $e^+e^- \to \gamma^*/\psi(4660)/Y(1^{--}) \to \Lambda_c^+(1/2^+)\bar{\Lambda}_c^-(1/2^-)$，$d = 4$；自旋基序 $\{|\uparrow\uparrow\rangle, |\uparrow\downarrow\rangle, |\downarrow\uparrow\rangle, |\downarrow\downarrow\rangle\}$（沿 $\hat{z} = \hat{p}_{\Lambda_c}$ 量子化）。

给定初态自旋密度矩阵 $\rho_X(\sqrt{s}, \Omega)$ 与跃迁振幅算符 $T(\sqrt{s}, \Omega): \mathcal{H}_X \to \mathcal{H}_{AB}$，归一化终态自旋密度矩阵由下式唯一给出：
$$\rho_{AB}(\sqrt{s}, \Omega) = \frac{T(\sqrt{s}, \Omega)\,\rho_X(\sqrt{s}, \Omega)\,T^\dagger(\sqrt{s}, \Omega)}{\mathrm{Tr}\!\left[T(\sqrt{s}, \Omega)\,\rho_X(\sqrt{s}, \Omega)\,T^\dagger(\sqrt{s}, \Omega)\right]},$$
满足厄米性 $\rho_{AB} = \rho_{AB}^\dagger$、单位迹 $\mathrm{Tr}\,\rho_{AB} = 1$ 与半正定性 $\rho_{AB} \succeq 0$（由 `qi_observables.validate_rho` 在容差 $10^{-9}$ 内强制校验）。

---

### 1.2 四维正交量子信息（QI）可观测量体系与混合态 Magic $M_2$ 归一化透明说明

针对单一纠缠度量易出现动力学简并、相位盲区和混合度混淆的问题，本课题构建了四个物理含义互补、在理论与实验层面相互非冗余的量子信息维度：

1. **维度 I — 二体纠缠强度（Entanglement Magnitude）：**
   - **Negativity（负性度）：**
     $$\mathcal{N}(\rho) \equiv \frac{\|\rho^{T_A}\|_1 - 1}{2} = \sum_{\lambda_i(\rho^{T_A}) < 0} |\lambda_i|,$$
     对 $2\otimes 2$ 与 $3\otimes 2$ 系统是充要纠缠判据（Peres–Horodecki 定理），对 $3\otimes 3$ 纯态及单极点共振亦严格单调刻画可提纯纠缠。
   - **Wootters Concurrence（并发度，适用于 $2\otimes 2$）：**
     $$\mathcal{C}(\rho) = \max\!\left(0,\, \lambda_1 - \lambda_2 - \lambda_3 - \lambda_4\right), \qquad \lambda_k = \sqrt{\mathrm{eig}_k^{\downarrow}\!\left(\sqrt{\rho}\,\tilde{\rho}\,\sqrt{\rho}\right)}, \quad \tilde{\rho} = (\sigma_y \otimes \sigma_y)\rho^*(\sigma_y \otimes \sigma_y).$$
   - **约化冯·诺依曼纠缠熵（自然对数，单位 nats）：**
     $$S(\rho_A) = -\mathrm{Tr}\!\left(\rho_A \ln \rho_A\right), \qquad \rho_A = \mathrm{Tr}_B(\rho),$$
     对最大混态给出精确基准 $S(I_2/2) = \ln 2$ 与 $S(I_3/3) = \ln 3$。

2. **维度 II — 贝尔非定域性（Bell Nonlocality）：**
   - **$2\otimes 2$ Horodecki 参数与 CHSH 极值：** 构造实关联张量 $C_{ij} = \mathrm{Tr}[\rho(\sigma_i \otimes \sigma_j)]$（$i,j \in \{x,y,z\}$），设 $\mu_1 \ge \mu_2 \ge \mu_3$ 为 $C^T C$ 的本征值，则
     $$m_{12}(\rho) = \mu_1 + \mu_2, \qquad B_{\max}^{\text{CHSH}}(\rho) = 2\sqrt{m_{12}(\rho)},$$
     经典局域隐变量（LHV）上界 $m_{12} \le 1$（$B_{\max} \le 2$），量子 Tsirelson 上界 $m_{12} = 2$（$B_{\max} = 2\sqrt{2}$）。对通道 C 定义角向违背窗口 $\Delta\Theta_{\text{Bell}} \equiv \mathrm{meas}\{\Theta \in (0,\pi) : m_{12}(\Theta) > 1\}$。
   - **$3\otimes 2$ 最优 $2\otimes 2$ 子空间 CHSH 违背度：**
     $$B_{\max}^{\text{sub}}(\rho) = \max_{V: \mathbb{C}^2 \to \mathbb{C}^3,\, V^\dagger V = I_2} 2\sqrt{m_{12}(\rho_V)}, \qquad \rho_V = \frac{(V^\dagger \otimes I_2)\rho(V \otimes I_2)}{\mathrm{Tr}\!\left[(V V^\dagger \otimes I_2)\rho\right]}.$$
     因 $m_{12}(\rho_V)$ 在局部 $U(2)$ 变换 $V \to V U$ 下严格不变，优化流形精确约化至四实维复射影空间 $\mathbb{CP}^2 \cong SU(3)/U(2)$（由正交补单位法矢 $|n\rangle \in \mathbb{C}^3$ 唯一刻画），同时输出三条物理螺旋度坐标对 $(+1,0), (+1,-1), (0,-1)$ 的精确投影值与全局 $\mathbb{CP}^2$ 极值。
   - **$3\otimes 3$ 三维 CGLMP 贝尔算符 $I_3$（Collins–Gisin–Linden–Massar–Popescu, PRL 88, 040404 (2002)）：**
     采用标准最优傅里叶位移测量基 $|k\rangle_{A,a} = \frac{1}{\sqrt{3}}\sum_{j=0}^2 e^{\frac{2\pi i}{3}j(k+\alpha_a)}|j\rangle$ 与 $|l\rangle_{B,b} = \frac{1}{\sqrt{3}}\sum_{j=0}^2 e^{\frac{2\pi i}{3}j(-l+\beta_b)}|j\rangle$（$\alpha_1=0, \alpha_2=\frac{1}{2}, \beta_1=\frac{1}{4}, \beta_2=-\frac{1}{4}$），构造厄米 $9\times 9$ 贝尔算符 $\mathcal{B}_{\text{CGLMP}}$：
     $$I_3 = \big[P(A_1=B_1)+P(B_1=A_2+1)+P(A_2=B_2)+P(B_2=A_1)\big] - \big[P(A_1=B_1-1)+P(B_1=A_2)+P(A_2=B_2-1)+P(B_2=A_1-1)\big] \pmod 3.$$
     其经典上界为 $I_3 \le 2$；在关联螺旋度子空间 $\mathrm{span}\{|+1,+1\rangle, |0,0\rangle, |-1,-1\rangle\}$ 上的限制矩阵为
     $$B_{\text{corr}} = \begin{pmatrix} 0 & 2/\sqrt{3} & 2 \\ 2/\sqrt{3} & 0 & 2/\sqrt{3} \\ 2 & 2/\sqrt{3} & 0 \end{pmatrix},$$
     对最大纠缠态 $|\Phi_3^+\rangle$ 给出精确值 $I_3(|\Phi_3^+\rangle) = \frac{4(3+2\sqrt{3})}{9} \approx 2.87293335$，对 Acín–Durt–Gisin–Latorre 最优态（$\gamma = \frac{\sqrt{11}-\sqrt{3}}{2} \approx 0.792287$）达到量子全局上界 $\lambda_{\max}(\mathcal{B}_{\text{CGLMP}}) = 1 + \sqrt{11/3} \approx 2.91485422$。库函数同时计算物理螺旋度固定基期望 $I_3^{\text{fixed}} = \mathrm{Tr}(\rho \mathcal{B}_{\text{CGLMP}})$ 与连续局部幺正极值 $I_3^{\max} = \max_{U_A, U_B \in SU(3)} \mathrm{Tr}[\rho (U_A \otimes U_B)^\dagger \mathcal{B}_{\text{CGLMP}}(U_A \otimes U_B)]$（采用谱 Barzilai–Borwein 黎曼梯度上升 + 局部指数坐标 BFGS 精化，精度 $<10^{-8}$）。

3. **维度 III — 相位敏感量子相干见证与非稳定子魔性（Phase Witness & Stabilizer Rényi Entropy Magic $M_2$）：**
   - 包括通道 A 的横极化条件化及四体联合 $T_N$-odd 相位交叉矩、通道 B 的极角加权方位角见证 $W_{\cos\chi}$、以及基于广义泡利 / Weyl–Heisenberg 群 $\mathcal{G} = \mathcal{G}_{d_A} \otimes \mathcal{G}_{d_B}$（$d=2$ 取 $\{I, \sigma_x, \sigma_y, \sigma_z\}$；$d=3$ 取 $\{X^a Z^b : a,b\in\{0,1,2\},\, \omega=e^{2\pi i/3}\}$）的二阶稳定子 Rényi 熵（Magic $M_2$）：
     $$M_2(\rho) = -\ln\!\left(\frac{\sum_{P \in \mathcal{G}} |\mathrm{Tr}(\rho P)|^4}{d\,\mathrm{Tr}(\rho^2)}\right) = -\ln\!\left(\frac{\sum_{P \in \mathcal{G}} |\mathrm{Tr}(\rho P)|^4}{\sum_{P \in \mathcal{G}} |\mathrm{Tr}(\rho P)|^2}\right).$$

   > [!IMPORTANT]
   > **混合态 Magic $M_2$ 归一化透明说明（群内交叉审计一致确认）：**
   > 由 Weyl–Heisenberg 算符基的 Parseval 恒等式 $\sum_{P \in \mathcal{G}} |\mathrm{Tr}(\rho P)|^2 = d\,\mathrm{Tr}(\rho^2)$ 以及算符范数界 $|\mathrm{Tr}(\rho P)| \le 1$，上述标准 Leone–Oliviero–Hamma（PRL 128, 050402 (2022)）/ White–White（PRD 110, 116016 (2024)）混合态归一化（分母为一次幂 $d\,\mathrm{Tr}(\rho^2)$）严格保证：
   > 1. 对任意物理密度矩阵 $M_2(\rho) \ge 0$；
   > 2. 对所有纯稳定子态（如计算基、贝尔态、$|\Phi_3^+\rangle$）与最大混态 $I_d/d$ 均严格满足 $M_2 = 0$；
   > 3. 对纯态（$\mathrm{Tr}(\rho^2)=1$）精确退化为 $-\ln(\frac{1}{d}\sum_P |\langle\psi|P|\psi\rangle|^4)$；
   > 4. 满足局域/全局 Clifford 不变性与张量积严格可加性 $M_2(\rho_A \otimes \rho_B) = M_2(\rho_A) + M_2(\rho_B)$。
   >
   > 相比之下，若分母误写为二次幂 $d\,\mathrm{Tr}(\rho^2)^2$（任务书初稿排印笔误），所得量恒等于 $M_2^{\text{LOH}}(\rho) - S_2(\rho) = M_2^{\text{LOH}}(\rho) + \ln\mathrm{Tr}(\rho^2)$，会在最大混态给出 $-\ln d < 0$ 并在通道 C（$\Theta=\pi/2$）的秩-2 贝尔对角态上给出负值。本报告全部数值与代码（`common/qi_observables.py`）均采用严格非负的标准 LOH 归一化 $d\,\mathrm{Tr}(\rho^2)$，并在纯度固定的比较中与两式等价。

4. **维度 IV — 全局纯度、跨味标度与跨峰能量色散（Purity, Cross-Flavor Scaling & Dispersion）：**
   - 全局纯度 $\gamma(\rho) = \mathrm{Tr}(\rho^2) \in [1/d, 1]$，直接诊断自旋多重度（$J=1/2$ vs $3/2$）、初态极化度 $|\vec{P}|$ 以及非相干/重叠共振本底稀释 $p_{\text{sig}}$；
   - 跨共振峰色散斜率 $d\mathcal{N}/d\sqrt{s}, d\mathcal{C}/d\sqrt{s}$（诊断双极点干涉与近阈尖点）；
   - 跨味通道差值 $\Delta f_{L,f}, \Delta\mathcal{N}_f, \Delta I_{3,f}^{\text{fixed}}$（在通道 B 中利用 $\omega\omega, \phi\phi, \omega\phi, K^*\bar{K}^*$ 质量杠杆臂打破单通道参数简并）。

---

## 第二章 通道 A 解析推导：$P_{cs}(4338)^0 / P_{cs}(4459)^0 \to J/\psi\,\Lambda$（$3 \otimes 2$ 混合态）

*(符号验证脚本：[`channel_a/verify_symbolic_A.py`](file:///home/antigravity/phys_2026_001/channel_a/verify_symbolic_A.py)；相对论三角圈引擎：[`channel_a/triangle_loop_A.py`](file:///home/antigravity/phys_2026_001/channel_a/triangle_loop_A.py))*

### 2.1 Jacob–Wick 螺旋度振幅、宇称相位审计与 $L$-$S$ 正交变换

在母粒子 $P_{cs}(J^P)$ 静止系取 $\hat{z} = \hat{p}_{J/\psi}$。采用 PDG 2025/2026 质量（$m_\psi = 3096.900\text{ MeV}, m_\Lambda = 1115.683\text{ MeV}$），$P_{cs}(4338)^0$（$M = 4338.2\text{ MeV}$）的末态动量 $p = 461.0\text{ MeV}/c$，$P_{cs}(4459)^0$（$M = 4458.8\text{ MeV}$）的末态动量 $p = 654.5\text{ MeV}/c$。

经 SymPy Clebsch–Gordan 分解与 `verifier` 独立复核（群消息 #13），玻色子–费米子二体衰变 $P_{cs}(J^P) \to J/\psi(1^-) + \Lambda(1/2^+)$ 的精确 Jacob–Wick 宇称关系为（**无额外前导负号**）：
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

### 2.2 精确 $6\times 6$ 自旋密度矩阵与五大解析定理

对于单共振 $J^P = 1/2^-$，记 $a = \sqrt{1-x}, b = \sqrt{x}e^{i\Delta\Phi}$，跃迁算符 $T: \mathbb{C}^2 \to \mathbb{C}^6$ 将 $|M_J = \pm 1/2\rangle$ 映射为一对正交归一化纠缠态
$$|\psi_+\rangle = a|+1,+\tfrac{1}{2}\rangle - b|0,-\tfrac{1}{2}\rangle, \qquad |\psi_-\rangle = b|0,+\tfrac{1}{2}\rangle - a|-1,-\tfrac{1}{2}\rangle,$$
满足精确等距条件 $T^\dagger T = I_2$。对一般弱产生初态极化 $\rho_X = \frac{1}{2}(I_2 + \vec{P}\cdot\vec{\sigma})$（$|\vec{P}| \le 1$），$\rho_{AB} = T \rho_X T^\dagger$ 具有严格不变的全局纯度 $\mathrm{Tr}(\rho_{AB}^2) = \frac{1+|\vec{P}|^2}{2}$。由此严格导出以下五条核心定理（全部经 `verify_symbolic_A.py` 与 `verifier` 独立验证至 $\le 1.3\times 10^{-15}$）：

- **定理 A.1（非极化与纵极化精确 Negativity — 维度 I）：**
  对 $\vec{P}=0$，$\rho_{AB}^{T_B}$ 块对角化为两个正本征值 $(1-x)/2$ 与两个全等 $2\times 2$ 块 $\frac{1}{2}\begin{pmatrix} 0 & -ab^* \\ -a^*b & x \end{pmatrix}$，求和负本征值绝对值得
  $$\mathcal{N}(x, \vec{P}=0) = \frac{\sqrt{4x - 3x^2} - x}{2}.$$
  其在纯 $S$ 波 $x = 1/3$ 处取唯一全局极大 $\mathcal{N}_{\max} = 1/3$，且**一阶导数严格为零**（$\mathcal{N}''(1/3) = -2$，二次平坦展开 $\mathcal{N}(x) = \frac{1}{3} - (x-\frac{1}{3})^2 + \mathcal{O}((x-\frac{1}{3})^3)$）；纯 $D$ 波 $x=2/3$ 处 $\mathcal{N}(2/3) = \frac{1}{\sqrt{3}} - \frac{1}{3} \approx 0.244017$。纯纵极化 $P_L$ 下，
  $$\mathcal{N}(x, P_L) = \frac{\sqrt{(1-P_L)^2 x^2 + 4(1+P_L)^2 x(1-x)} + \sqrt{(1+P_L)^2 x^2 + 4(1-P_L)^2 x(1-x)} - 2x}{4},$$
  在 $|P_L|=1$ 时退化为纯态纠缠 $\sqrt{x(1-x)}$。

- **定理 A.2（局部幺正去相定理）：**
  局域 qutrit 相位门 $U_A(\Delta\Phi) = \mathrm{diag}(1, e^{-i\Delta\Phi}, 1)$ 满足 $(U_A(\Delta\Phi)\otimes I_2)\rho_{AB}(x,\Delta\Phi,\vec{P})(U_A^\dagger(\Delta\Phi)\otimes I_2) = \rho_{AB}(x,0,\vec{P})$。因此对任意孤立 $1/2^-$ 共振及任意极化 $\vec{P}$，所有局部幺正不变量（$\mathcal{N}, B_{\max}^{\text{sub}}, \mathrm{Tr}\rho^2, S(\rho_A)$）**严格不依赖 $\Delta\Phi$**。

- **定理 A.3（$3\otimes 2$ 子空间 CHSH 非定域性精确特征 — 维度 II）：**
  1. 横螺旋度坐标对 $\{|+1\rangle, |-1\rangle\}$ 在一切 $x\in[0,1)$ 处恒满足 $B_{(+1,-1)}(x,\vec{P}) = 2\sqrt{1+P_T^2}$；相邻对 $\{|+1\rangle, |0\rangle\}$ 在 $P=0$ 处最大仅达 $B_{(+1,0)}(1/3,0) = 2.0000$。
  2. 全 $\mathbb{CP}^2 = SU(3)/U(2)$ 全局优化给出：当 $\vec{P}=0$ 时，$B_{\max}^{\text{sub}}(x,0) \equiv 2.0000$（**严格纠缠却永不违背 $2\times 2$ 子空间 CHSH**，证明维度 I 与维度 II 非冗余）；一旦 $|\vec{P}|>0$ 即违背 CHSH，纯 $S$ 波处 $B_{\max}^{\text{sub}}(1/3, 0.5) = 2.4000$，而在 $|\vec{P}|=1$ 时通过 $\mathbb{CP}^2$ Procrustean 滤波可精确达到 Tsirelson 上界 $2\sqrt{2}$。

- **定理 A.4（$\mathcal{W}_3 \otimes \mathcal{P}_2$ Magic $M_2$ 的闭式解与全极化相位不变性 — 维度 IIIb）：**
  对单极点 $1/2^-$ 态，所有含 $\Delta\Phi$ 的交叉项在 $\sigma_x, \sigma_y$ 求和中精确相消，故 **$M_2(\rho_{AB})$ 对一切 $(x, \vec{P})$ 严格不依赖 $\Delta\Phi$**（数值验证误差 $\le 1.33\times 10^{-15}$）！在非极化极限下具有精确多项式闭式：
  $$e^{-M_2(x, \vec{P}=0)} = \frac{21}{4}x^4 - 9x^3 + 6x^2 - 2x + \frac{3}{4},$$
  给出 $M_2(1/3,0) = \ln(108/52) \approx 0.730888$、$M_2(2/3,0) \approx 0.790311$，且在 $x=1/3$ 处具有**非零线性斜率 $M_2'(1/3) = \frac{6}{13} \approx +0.4615 > 0$**，精确弥补了 $\mathcal{N}'(1/3)=0$ 的二次平坦盲区！同时，由于 $M_2$ 与全部 LU 不变量对 $\Delta\Phi$ 均不可见，**角分布相位交叉矩（维度 IIIa）成为唯一可观测量 $\Delta\Phi$ 的通道**。

- **定理 A.5（$3/2^-$ PPT 可分性定理与双极点色散跃变 — 维度 IV）：**
  对非极化 $J^P = 3/2^-$，$\rho_{AB}^{(3/2)\,T_B}$ 的两个非平凡 $2\times 2$ 块的行列式正比于 $|H_{0,+1/2}|^2(|H_{+1,-1/2}|^2 - |H_{+1,+1/2}|^2)$，因此只要 $|H_{+1,-1/2}| \ge |H_{+1,+1/2}|$（对纯 ${}^4S_{3/2}$、纯 ${}^4D_{3/2}$ 及 `2504.07693` 的 $P_{cs}(4459)$ $3/2^-$ 极点均成立），非极化 $3/2^-$ 即为**严格 PPT 可分态（$\mathcal{N}=0$）**！由此在 $\Xi_b^- \to P_{cs} K^-$ 中产生两大强判据：
  1. 双极点 $3/2^- + 1/2^-$ 叠加（$H_{A4}$）导致跨峰 $\mathcal{N}(\sqrt{s})$ 在 LHCb 双峰模型中跨越 $[0, 0.298]$（最大斜率 $|d\mathcal{N}/d\sqrt{s}|_{\max} = 103.95\text{ GeV}^{-1}$，最低纯度 $\mathrm{Tr}\rho^2_{\min} = 0.1669$），在 `2504.07693` OBE 双极点模型中跨越 $[0, 0.062]$（$|d\mathcal{N}/d\sqrt{s}|_{\max} = 12.38\text{ GeV}^{-1}$，$\mathrm{Tr}\rho^2_{\min} = 0.2481$）；
  2. $\Xi_b^-(1/2^+) \to P_{cs}(3/2^-)K^-(0^-)$ 沿助推轴禁止 $\lambda_{P_{cs}}=\pm 3/2$，从而随 $\theta_X$ 诱导出二阶张量取向 $\rho_X^{(3/2)}(\theta_X)_{M,M'} = \frac{1}{2}\sum_{\lambda=\pm 1/2} d^{3/2}_{M,\lambda}(\theta_X)d^{3/2}_{M',\lambda}(\theta_X)$，使 $3/2^-$ 的 $\mathcal{N}(\theta_X)$ 在 $\theta_X=0$ 非零而随 $\theta_X$ 剧烈变化，而 $1/2^-$ 恒平坦。

### 2.3 $J/\psi \to \ell^+\ell^-$ 盲区克服与 23 个偶阶四体角分布矩层析反演映射

由于电磁衰变 $J/\psi \to \ell^+\ell^-$ 宇称守恒，$\mathrm{Tr}(M_\psi(\Omega_\psi) J_k) = 0$，对 $J/\psi$ 奇阶矢量极化 $T^1_M$ 完全盲视，仅保留 $L_V \in \{0, 2\}$（6 项实基函数）。结合弱衰变 $\Lambda \to p\pi^-$（PDG 2025/2026 $\alpha_\Lambda = 0.748 \pm 0.008$，$L_B \in \{0,1\}$ 共 4 项），四体联合角分布 $W(\Omega_\psi, \Omega_\Lambda) = \mathrm{Tr}[\rho_{AB}(M_\psi \otimes M_\Lambda)]$ 共含 $6\times 4 - 1 = 23$ 个可测实角矩。对 $J^P = 1/2^-$，其中 **19 个非零矩 + 4 个精确自旋-$1/2$ 零检验**（$\langle P_{22c}\rangle = \langle P_{22s}\rangle = \langle P_{22c} n_z\rangle = \langle P_{22s} n_z\rangle = 0$）全局超定全部 5 个物理参数 $(x, \Delta\Phi, P_x, P_y, P_z)$：

1. **纵向螺旋度权重 $x$**（不依赖 $\vec{P}, \Delta\Phi, \alpha_\Lambda$）：
   $$x = \frac{1 - 10\langle P_{20}\rangle}{3}.$$
2. **母粒子弱产生极化矢量 $(P_x, P_y, P_z)$**（全域无奇点）：
   $$P_z = \frac{30}{\alpha_\Lambda(1+x)}\langle P_{20} n_z\rangle, \qquad P_x = \frac{15}{\alpha_\Lambda}\big[\langle P_{20} n_x\rangle - \langle P_{22c} n_x\rangle\big], \qquad P_y = \frac{15}{\alpha_\Lambda}\big[-\langle P_{20} n_y\rangle - \langle P_{22c} n_y\rangle\big].$$
3. **强相位 $\sin\Delta\Phi$ 的双通道提取（含 #13 独立审计关键修正）：**
   - **单 $J/\psi$ 横极化条件化相位矩**（需 $P_T \neq 0$，无 $\alpha_\Lambda$ 稀释且系数大 $3\times$）：
     $$\sin\Delta\Phi = \frac{5}{\sqrt{2}\,P_T^2\sqrt{x(1-x)}}\big(P_x\langle P_{21s}\rangle - P_y\langle P_{21c}\rangle\big).$$
   - **四体联合 $T_N$-odd 三重积关联矩**（**即使在 $\vec{P}=0$ 时依然非零存活！**）：
     $$\sin\Delta\Phi = -\frac{15}{2\sqrt{2}\,\alpha_\Lambda\sqrt{x(1-x)}}\big(\langle P_{21c} n_y\rangle + \langle P_{21s} n_x\rangle\big).$$
4. **强相位 $\cos\Delta\Phi$**（解除 $\Delta\Phi \leftrightarrow \pi - \Delta\Phi$ 象限简并，严格需要 $|\vec{P}| \neq 0$）：
   $$\cos\Delta\Phi = \frac{15}{\sqrt{2}\,\alpha_\Lambda |\vec{P}|^2\sqrt{x(1-x)}}\big(P_x\langle P_{21c} n_z\rangle + P_y\langle P_{21s} n_z\rangle - P_z\langle P_{21c} n_x\rangle + P_z\langle P_{21s} n_y\rangle\big).$$

因此，当 $|\vec{P}| > 0$ 时，尽管 $J/\psi\to\ell^+\ell^-$ 盲视 $T^1_M$，19 个偶阶矩仍可**无歧义重构完整 $6\times 6$ 密度矩阵 $\rho_{AB}$**（包括未直接测量的 $T^1_M$ 分量）；而在 $\vec{P}=0$ 时，亦可完整重建 $(x, \sin\Delta\Phi)$ 及全部维度 I–IV 观测量（仅余 $\mathrm{sgn}(\cos\Delta\Phi)$ 不可测）。

### 2.4 四类竞争结构假设（$H_{A1}$–$H_{A4}$）的动力学投影
- **$H_{A1}$（$\Xi_c\bar{D}^{(*)}$ 强子分子态）：** 基于 `2101.10614`、`2402.14467`、`2504.07693` 的有效拉氏量，通过精确 Pauli–Villars 分解与 Passarino–Veltman 约化计算完整相对论 $D+D^*$ 交换三角圈振幅 $\mathcal{M}_D + \mathcal{M}_{D^*}$（吸收部经解析 Cutkosky 规则验证精度 $<1.7\times 10^{-9}$，阈下满足精确 Watson 定理 $\Delta\Phi=0^\circ$），采用无鬼极点协变截断 $\Lambda = m_E + \Lambda_0$（$\Lambda_0 \in [0.18, 1.50]\text{ GeV}$，覆盖单极与双极形状因子）并在每个 $\Lambda_0$ 校准 $g_{\text{mol}}$ 至 LHCb 宽度；对 $P_{cs}(4459)/P_{cs}(4472)$ 并纳入 `2504.07693` 表 III 精确 9 通道 OBE 复极点耦合。
- **$H_{A2}$（紧致五夸克 CMI 本征态，`1904.09891`）：** 通过精确 $SU(2)_s$ $9j$ 符号与 $SU(3)_c$ 色单态交叠将 $(nnsc\bar{c})^{I=0}$ 投影至 $|\Lambda\otimes J/\psi; J\rangle$；由于总交叠系数 $c_{\Lambda J/\psi}$ 在螺旋度比中精确消去，领头阶为纯 $S$ 波落散（$x=1/3, \Delta\Phi=0$），并计入相对论下分量与张量混合误差带 $F_2/F_1 \in [-3, +3]$（$|\Delta\Phi|\lesssim 3^\circ$）。
- **$H_{A3}$（强子粲偶素 $J/\psi\text{--}\Lambda^*$）：** 零参数非相对论纯 $S$ 波基准（$x=1/3, \Delta\Phi=0, \mathcal{N}=1/3, M_2=0.7309$），并计入 $\mathcal{O}(p^2/(4m_\Lambda^2)) \lesssim 5\%$ 相对论反冲带（$F_2/F_1 \in [-1, +1]$）。**关键结论：$H_{A2}$ 与 $H_{A3}$ 在 $1/2^- \to J/\psi\,\Lambda$ 自旋–量子信息空间中严格领头阶简并且误差带完全重合。**
- **$H_{A4}$（双极点 $3/2^- + 1/2^-$ 重叠与近阈尖点）：** 按 LHCb `2012.10380` 双峰拟合（$4454.9\text{ MeV}$ 与 $4467.8\text{ MeV}$）与 `2504.07693` 双极点构筑 $\rho_{AB}(\sqrt{s}) = w_{3/2}(\sqrt{s})\rho^{(3/2)} + w_{1/2}(\sqrt{s})\rho^{(1/2)}$，并在 $P_{cs}(4338)$ 扫描跨 $\Xi_c^0\bar{D}^0 / \Xi_c^+ D^-$ 阈值（$4335.28 / 4337.37\text{ MeV}$）尖点。

---

## 第三章 通道 B 解析推导：$f_0(1710)\to\omega\omega$ 与 $f_0(2100)\to\phi\phi$（$3 \otimes 3$ 双 Qutrit 态）

*(数值与符号验证脚本：[`channel_b/run_channel_b.py`](file:///home/antigravity/phys_2026_001/channel_b/run_channel_b.py)；文献库：[`literature/data_B.json`](file:///home/antigravity/phys_2026_001/literature/data_B.json))*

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

对于单共振纯态 $|\psi(f_L, \delta)\rangle = \sqrt{f_L}|00\rangle + \sqrt{\frac{1-f_L}{2}}e^{-i\delta}(|++\rangle+|--\rangle)$（全部定理经 SymPy 及 `common/qi_observables.py` 验证至 $\le 2.7\times 10^{-15}$）：

- **定理 B.1（LU 不变量的精确相位盲视与一维坍缩）：**
  局域对角幺正算符 $U_A(\delta) = \mathrm{diag}(e^{+i\delta}, 1, e^{+i\delta})$ 满足 $(U_A(\delta)\otimes I_3)|\psi(f_L,\delta)\rangle = |\psi(f_L,0)\rangle$。故**全部局域幺正不变量**（$S(\rho_V), \mathcal{N}(\rho), \mathcal{C}_3(\rho), I_3^{\max}(\rho)$）均严格满足 $\partial\mathcal{F}/\partial\delta \equiv 0$，且完全坍缩为单参数 $f_L$ 的非单调函数（不可作为独立维度叠加）：
  $$S(\rho_V) = -f_L\ln f_L - (1-f_L)\ln\!\left(\frac{1-f_L}{2}\right), \qquad \mathcal{N}(\rho) = \frac{1-f_L}{2} + \sqrt{2f_L(1-f_L)}, \qquad \mathcal{C}_3(\rho) = \sqrt{1 + 2f_L - 3f_L^2}.$$

- **定理 B.2（维度 I 的近阈三次镜像简并定理）：**
  令 $\kappa_{\text{kin}} = 1 + \epsilon$（$\epsilon \ll 1$）。倒数对偶双基准满足 $f_L^{(G)} = \frac{1}{3} - \frac{4}{9}\epsilon + \frac{10}{27}\epsilon^2 + \mathcal{O}(\epsilon^3)$ 与 $f_L^{(\text{mol})} = \frac{1}{3} + \frac{4}{9}\epsilon - \frac{2}{27}\epsilon^2 + \mathcal{O}(\epsilon^3)$，对称分布于纠缠极大值 $f_L = 1/3$ 两侧。代入精确泰勒展开 $\mathcal{N}(\frac{1}{3}+\Delta) = 1 - \frac{27}{16}\Delta^2 + \frac{81}{64}\Delta^3 + \mathcal{O}(\Delta^4)$ 与 $S(\frac{1}{3}+\Delta) = \ln 3 - \frac{9}{4}\Delta^2 + \frac{9}{8}\Delta^3 + \mathcal{O}(\Delta^4)$ 后，**一阶 $\mathcal{O}(\epsilon)$ 与二阶 $\mathcal{O}(\epsilon^2)$ 项同时精确相消**：
  $$\mathcal{N}\!\left(f_L^{(G)}\right) - \mathcal{N}\!\left(f_L^{(\text{mol})}\right) = \frac{2}{9}\epsilon^3 - \frac{1}{3}\epsilon^4 + \mathcal{O}(\epsilon^5), \qquad S\!\left(f_L^{(G)}\right) - S\!\left(f_L^{(\text{mol})}\right) = \frac{32}{81}\epsilon^3 + \mathcal{O}(\epsilon^4).$$
  这一围绕 $f_L = 1/3$ 的镜像对称结构在近阈通道（如 $f_0(2100)\to\phi\phi$，$\epsilon=0.1115$）导致 $\Delta\mathcal{N}$ 被压低至 $10^{-3}$ 量级；在 $f_0(1710)\to\omega\omega$（$\epsilon = 0.4514$，级数尚未收敛）处，胶球（$f_L=0.1918, \mathcal{N}=0.9609$）与接触分子态（$f_L=0.5130, \mathcal{N}=0.9504$）原本已高度接近，而叠加 $t$-道 $K^*$ 交换圈将分子态 $f_L$ 下移至 $0.4921$ 后，恰好落到 $\mathcal{N}=0.9610$ 形成几乎完全重合（$\Delta\mathcal{N}\approx 10^{-4}$），致使仅靠维度 I 需 $2.4\times 10^8$ 事例方能区分！

- **定理 B.3（固定基 $I_3^{\text{fixed}}$ 破除镜像简并 vs 全局 $SU(3)\otimes SU(3)$ 优化 $I_3^{\max}$ — 维度 II）：**
  1. 物理螺旋度固定基 CGLMP 算符给出精确闭式：
     $$I_3^{\text{fixed}}(f_L, \delta) = 2(1 - f_L) + 4\sqrt{\frac{2}{3}f_L(1-f_L)}\,\cos\delta.$$
     因极大值 $1+\sqrt{11/3} \approx 2.9149$ 位于 $f_L^\star \approx 0.2391 \neq 1/3$，其在 $f_L = 1/3$ 处具有**非零一阶斜率** $\partial I_3^{\text{fixed}}/\partial f_L|_{1/3,0} = -2 + \frac{2}{\sqrt{3}} \approx -0.8453$，从而以 $\mathcal{O}(\kappa_{\text{kin}} - 1)$ 一阶灵敏度一举破除维度 I 的三次镜像简并（将 $3\sigma$ 事例需求压低 6 个数量级！），同时直接感知 $\cos\delta$。
  2. 全局 $SU(3)\otimes SU(3)$ 优化 $I_3^{\max}(f_L)$ 虽对 $\delta$ 盲视，但因 $\mathcal{B}_{\text{CGLMP}}$ 在 Schmidt 关联子空间外存在非零块，在 $f_L \notin \{0.2391, 1/3\}$ 处严格高于任何 Schmidt 置换值（例如 $f_L=0$ 时 $2.2962 > 2.0000$，$f_L=0.85$ 时 $2.2915 > 2 > 1.7663$，$f_L=1$ 时 $1.4738 < 2$）。

- **定理 B.4（双 Qutrit Weyl–Heisenberg Magic $M_2(f_L, \delta)$ 精确闭式与 $\cos(3\delta)$ 非 Clifford 相位灵敏度 — 维度 III）：**
  对 81 阶群 $\mathcal{G}_3^{\otimes 2}$ 求和并利用三次单位根三角恒等式，严格导出（与 `qi_observables.stabilizer_renyi_entropy_M2` 数值吻合至 $9.44\times 10^{-16}$）：
  $$M_2(f_L, \delta) = -\ln\!\left[\frac{1}{2}\left(7 f_L^4 - 4 f_L^3 - 6 f_L^2 + 4 f_L + 1\right) + 2\sqrt{2}\, f_L^{3/2}(1 - f_L)^{5/2} \cos(3\delta)\right].$$
  因为 $\mathrm{diag}(1,-1,1)$ **并非** qutrit Clifford 门（对角 Clifford 相位必为三次单位根 $\omega^k$），$M_2$ 在通道 B 中与通道 A 截然不同：**它通过 $\cos(3\delta)$ 直接感知强相位 $\delta$！** 例如在 $f_L = 1/3$ 处，$\delta=0$ 为精确稳定子态（$M_2=0$），而破坏性符号翻转 $\delta=\pi$ 使魔性骤增至 $M_2(1/3, \pi) = \ln(81/49) \approx 0.5026\text{ nats}$；同时 $M_2$ 在 6 种螺旋度基置换（$\mathcal{S}_3 \subset \mathcal{C}_3$）下严格不变。

### 3.4 三维联合角分布、$T^1_M$ 奇阶盲区与宇称闭合定理

对于 $V \to PP$（$\phi\to K^+K^-, K^*\to K\pi$）与 $V \to 3\pi$（$\omega\to\pi^+\pi^-\pi^0$，以 Dalitz 平面法矢 $\hat{n}_\omega = (\vec{p}_{\pi^+}\times\vec{p}_{\pi^-})/|\vec{p}_{\pi^+}\times\vec{p}_{\pi^-}|$ 为分析矢量），二者具有完全相同的 $P$-波秩-0/秩-2 分析张量（分析本领 $\alpha=+1$），归一化三维角分布为（与 `2412.13455` Eq. (191)/(243) 严格一致）：
$$W(\theta_1, \theta_2, \chi;\, f_L, c_\delta) = \frac{9}{8\pi}\!\left[f_L \cos^2\theta_1\cos^2\theta_2 + \frac{1-f_L}{4}\sin^2\theta_1\sin^2\theta_2(1+\cos 2\chi) - \frac{1}{4}\sqrt{2f_L(1-f_L)}\,c_\delta\sin 2\theta_1\sin 2\theta_2\cos\chi\right],$$
其中 $c_\delta \equiv \cos\delta$。直接积分得出关键层析结论：
1. **无权重方位角平均恒为零：** $\langle\cos\chi\rangle \equiv 0$、$\langle\sin\chi\rangle \equiv 0$，提取 $\cos\delta$ 必须使用极角加权见证：
   $$\langle P_2(\cos\theta_1)\rangle = p_{\text{sig}}\frac{3f_L - 1}{5}, \qquad \langle\cos 2\chi\rangle = p_{\text{sig}}\frac{1-f_L}{2}, \qquad W_{\cos\chi} \equiv \langle\sin 2\theta_1\sin 2\theta_2\cos\chi\rangle = -p_{\text{sig}}\frac{8}{25}\sqrt{2f_L(1-f_L)}\cos\delta.$$
2. **15 阶球张量分解与宇称闭合定理：** $\rho_{VV}$ 共含 15 个非零不可约球张量矩，其中 8 个偶–偶矩直接可见（以 5 个非平凡可见矩超定 2 个实未知数 $(f_L, \cos\delta)$），7 个奇阶矩（$T^1\otimes T^1$ 与 $T^1\otimes T^2$）落入强衰变宇称守恒盲区——特别是 $\sin\delta$ **排他性地**居住在 $\langle T^1_{\pm 1}\otimes T^2_{\pm 1}\rangle$ 中。然而对于纯 $0^{++}$ 态，秩-1 纯度与宇称闭合即可由 $(f_L, \cos\delta)$ 重构全部盲区矩直至离散复共轭对称 $\delta \leftrightarrow -\delta$，而**通道 B 全部四维 QI 可观测量（包括 $\cos 3\delta$ 偶函数 $M_2$）在 $\delta\leftrightarrow -\delta$ 下 100% 严格不变**，故 $T^1_M$ 盲区对纯 $0^{++}$ 态的 QI 判别引入零歧义！

### 3.5 四类竞争结构假设（$H_{B1}$–$H_{B4}$）与精确 Fierz / ${}^3P_0$ 投影
- **$H_{B1}$（纯标量胶球）：** $\frac{H_{00}}{H_{++}} = \frac{1+\xi_G\kappa_{\text{kin}}}{\kappa_{\text{kin}}+\xi_G}e^{i\phi_G}$，扫描次领头算符与重散射相位 $|\xi_G|\le 0.25, |\phi_G|\le 0.25\text{ rad}$ 及 PDG 质量误差。
- **$H_{B2}$（Geng–Oset `0812.1199` 隐规范 $K^*\bar{K}^*$ 分子态）：** 包含接触限 $H_{00}/H_{++} = \kappa_{\text{kin}}$ 及精确协变 $t$-道 $K^*$ 交换 Yang–Mills 三角圈（考虑有限 $K^*$ 宽度 $\Gamma_{K^*}=50.55\text{ MeV}$，扫描 $q_{\max}\in[0.85, 1.05]\text{ GeV}$ 与赝标盒图相位 $|\phi_{\text{box}}|\le 0.20\text{ rad}$），三角圈仅轻微拉低 $H_{00}/H_{++}$ 至 $1.315\text{--}1.411$（$f_0(1710)\to\omega\omega$），保持稳健纵向主导（$f_L \in [0.464, 0.513]$）。
- **$H_{B3}$（胶球–$q\bar{q}$ 混合态，`hep-ph/0607206` & `2103.09680`）：** 精确推导的非相对论 ${}^3P_0$ 谐振子振幅比 $(H_{00}/H_{++})_{1^3P_0} = \frac{3\beta^2+2p^2}{3\beta^2-2p^2}$ 与 $(H_{00}/H_{++})_{2^3P_0} = \frac{45\beta^4+36\beta^2 p^2-4p^4}{45\beta^4-48\beta^2 p^2+4p^4}$ 预言强烈纵向主导；而满足矢量 Ward 恒等式的协变夸克三角圈给出横向主导 $1/\kappa_{\text{kin}}$。两类匹配方案插值 $\lambda_{\text{rel}}\in[0,1]$ 与未定强干涉相位 $\phi_{Gq}\in[-\pi,\pi]$ 构成 Gap-B2a 核心理论不确定度。
- **$H_{B4}$（紧致双夸克四夸克 $[qs][\bar{q}\bar{s}]$）：** 经 $4\times 4$ 矩阵精确验证的 Dirac–Fierz 恒等式（$J_0 \supset -\frac{1}{4}V\cdot V + \frac{1}{8}T\cdot T$，$J_1 \supset +\frac{1}{2}V\cdot V + 0\cdot T\cdot T$）导出
  $$H_{++}^{(B4)} = \frac{\sqrt{3}}{2}\cos\theta_{\text{diq}}\frac{1+r_T\kappa_{\text{kin}}}{1+r_T} - \frac{1}{2}\sin\theta_{\text{diq}}, \qquad H_{00}^{(B4)} = \frac{\sqrt{3}}{2}\cos\theta_{\text{diq}}\frac{\kappa_{\text{kin}}+r_T}{1+r_T} - \frac{1}{2}\sin\theta_{\text{diq}}\kappa_{\text{kin}},$$
  揭示纯轴矢双夸克（$\theta_{\text{diq}}=\pi/2$）给出 $H_{00}/H_{++} = \kappa_{\text{kin}}$，与分子态接触限**代数完全简并**，且 $\theta_{\text{diq}}\approx 60^\circ$ 附近的符号翻转使 $\delta\to\pi$ 激发强非 Clifford 魔性 $M_2$。

---

## 第四章 通道 C 解析推导：$e^+e^- \to \gamma^*/\psi(4660)/Y(1^{--}) \to \Lambda_c^+\bar{\Lambda}_c^-$（$2 \otimes 2$ 角度条件化混合态）

*(数值与符号验证脚本：[`channel_c/run_channel_c.py`](file:///home/antigravity/phys_2026_001/channel_c/run_channel_c.py)；文献库：[`literature/data_C.json`](file:///home/antigravity/phys_2026_001/literature/data_C.json))*

### 4.1 Sachs 形状因子、符号约定统一与秩-2 精确自旋密度矩阵

定义无量纲阈值比 $\tau = s/(4m_{\Lambda_c}^2) = 1/\kappa_C = 1/(1-\beta^2)$（其中 $\kappa_C \equiv 4m_{\Lambda_c}^2/s$），电磁/矢量流 Sachs 形状因子 $G_M = F_1 + F_2$、$G_E = F_1 + \tau F_2$ 及 Pauli/Dirac 顶点比 $\kappa_R \equiv F_2/F_1$ 满足
$$\frac{G_E(s)}{G_M(s)} = \frac{1 + \tau\kappa_R(s)}{1 + \kappa_R(s)} \equiv R(s)e^{i\Delta\Phi(s)}, \qquad \alpha_\psi(s) = \frac{1 - \kappa_C R^2}{1 + \kappa_C R^2} = \frac{1 - r^2}{1 + r^2}, \qquad r \equiv \frac{R}{\sqrt{\tau}} = \sqrt{\frac{1-\alpha_\psi}{1+\alpha_\psi}}.$$

> [!NOTE]
> **通道 C 文献三处关键约定勘误（`lit-scout` 与 `verifier` 双重核验）：**
> 1. **BESIII `2508.11400` 正文排印符号笔误：** `draft.tex` 第 81/131 行正文将 $\alpha_0$ 分子误印为相反符号，但表 II 全部 13 个数值点严格服从标准定义 $\alpha_\psi = (1-\kappa_C R^2)/(1+\kappa_C R^2)$（与 `2307.07316` 一致）。
> 2. **相位 $\Delta\Phi$ 相反符号：** BESIII `2508.11400` 定义 $\Delta\Phi_{\text{BESIII}} = \arg G_M - \arg G_E$（极角 $\theta_0$ 相对 $e^+$，故 13 点全为 $\sin\Delta\Phi_{\text{BESIII}} < 0$），而 Chen–Yan–Xie `2407.19445` 定义 $\Delta\Phi_{\text{Chen}} = \arg G_E - \arg G_M = -\Delta\Phi_{\text{BESIII}}$（极角 $\Theta$ 相对 $e^-$）。拟合对比时严格统一至 BESIII 符号约定。
> 3. **`2407.19445`/`2312.16753` 磁矩单位换算：** 文中 $\mu_{\Lambda_c^+} = 0.24\,\hat{\mu}_N$ 为核磁子单位，换算为 $\Lambda_c^+$ 自然磁子得 $\hat{\mu}_{\Lambda_c} = 0.24(M_{\Lambda_c^+}/m_p) = 0.58485 \implies f_2 = -2.07515$（非 $-2.420$），由此精确复现原文 $G_E(0)=G_M(0)=0.913-0.707i$、$\sigma_{\text{thr}}=191.4\text{ pb}$ 及全部曲线。

在质心系螺旋度标架（$\hat{z}=\hat{p}_{\Lambda_c}, \hat{y}\propto \hat{p}_{\Lambda_c}\times\hat{p}_{e^-}$）中，由 $C$-宇称 $S=0$ 单态 $|\Psi^-\rangle$ 严格退耦；与超相对论非极化轻子张量 $L_{ij}(\Theta)\propto \delta_{ij}-\hat{k}_i\hat{k}_j$ 缩并后，得到**精确秩-2 谱分解**：
$$\rho(\alpha_\psi, \Delta\Phi, \Theta) = w_\perp(\Theta)|\Phi^+\rangle\langle\Phi^+| + w_\parallel(\Theta)|\chi_\parallel(\Theta)\rangle\langle\chi_\parallel(\Theta)|,$$
其中 $w_\perp(\Theta) = \frac{1+\alpha_\psi}{2I_0(\Theta)}$，$w_\parallel(\Theta) = \frac{1+\alpha_\psi\cos 2\Theta}{2I_0(\Theta)}$，$I_0(\Theta) \equiv 1 + \alpha_\psi\cos^2\Theta$，$|\chi_\parallel(\Theta)\rangle = \frac{\cos\Theta|\Phi^-\rangle + r e^{i\Delta\Phi}\sin\Theta|\Psi^+\rangle}{\sqrt{\cos^2\Theta + r^2\sin^2\Theta}}$。全部非零 Bloch–Fano 分量为：
$$P_y^{(1)} = P_y^{(2)} = \frac{\sqrt{1-\alpha_\psi^2}\sin\Delta\Phi\sin\Theta\cos\Theta}{I_0(\Theta)}, \qquad C_{xz} = C_{zx} = \frac{\sqrt{1-\alpha_\psi^2}\cos\Delta\Phi\sin\Theta\cos\Theta}{I_0(\Theta)},$$
$$C_{xx} = \frac{\sin^2\Theta}{I_0(\Theta)}, \qquad C_{yy} = \frac{-\alpha_\psi\sin^2\Theta}{I_0(\Theta)}, \qquad C_{zz} = \frac{\alpha_\psi + \cos^2\Theta}{I_0(\Theta)}.$$

### 4.2 任意 $(\alpha_\psi, \Delta\Phi, \Theta)$ 的全部精确闭式 QI 表达式

经 `channel_c/run_channel_c.py` 与 `verifier` 在 200+ 随机参数点上独立验证（与 `common/qi_observables.py` 误差 $\le 1.9\times 10^{-15}$，秩-2 Wootters $\mathcal{C}$ 达 $\sqrt{\epsilon_{\text{mach}}}$ 级 $1.7\times 10^{-8}$）：

1. **Wootters Concurrence（维度 I）：**
   $$\mathcal{C}(\alpha_\psi, \Delta\Phi, \Theta) = \frac{\left|(1+\alpha_\psi) - \sqrt{(1+\alpha_\psi\cos 2\Theta)^2 - (1-\alpha_\psi^2)\sin^2(2\Theta)\sin^2\Delta\Phi}\right|}{2(1+\alpha_\psi\cos^2\Theta)}.$$
2. **Negativity 与精确可分轨迹（维度 I）：** 特征多项式精确分解为两二次因式之积，判别式为 $K \equiv 4\sin^2\Theta[\alpha_\psi + \cos^2\Theta(\sin^2\Delta\Phi + \alpha_\psi^2\cos^2\Delta\Phi)]$：
   $$\mathcal{N}(\alpha_\psi, \Delta\Phi, \Theta) = \begin{cases} \dfrac{\sqrt{(1+\alpha_\psi\cos 2\Theta)^2 + K} - (1+\alpha_\psi\cos 2\Theta)}{4(1+\alpha_\psi\cos^2\Theta)}, & K \ge 0, \\[8pt] \dfrac{\sqrt{(1+\alpha_\psi)^2 + |K|} - (1+\alpha_\psi)}{4(1+\alpha_\psi\cos^2\Theta)}, & K < 0, \end{cases}$$
   精确可分条件 $\mathcal{N}=\mathcal{C}=0 \iff K=0$。特别地，在 $\alpha_\psi = 0$（BESIII $4.6612\text{ GeV}$ 处实测 $\alpha_0=+0.008$）处，$\Theta=\pi/2$ 纠缠坍缩为零，而 $\Theta=\pi/4$ 处因 $\sin\Delta\Phi\neq 0$ 涌现**纯粹相位驱动的量子纠缠**！
3. **Horodecki $m_{12}$ 与贝尔非定域角窗口 $\Delta\Theta_{\text{Bell}}$（维度 II）：**
   $$m_{12}(\Theta) = e_+^2(\Theta) + \max\!\big(e_-^2(\Theta), C_{yy}^2(\Theta)\big), \qquad e_\pm(\Theta) = \frac{1+\alpha_\psi \pm \sqrt{(\cos 2\Theta+\alpha_\psi)^2 + (1-\alpha_\psi^2)\sin^2(2\Theta)\cos^2\Delta\Phi}}{2I_0(\Theta)}.$$
   对一切 $\alpha_\psi > 0$，精确闭式角窗口为
   $$\Delta\Theta_{\text{Bell}}(\alpha_\psi > 0, \Delta\Phi) = 2\arctan\!\left(\frac{\alpha_\psi}{\sqrt{2(1-\alpha_\psi^2)}\,|\sin\Delta\Phi|}\right),$$
   表明非零强相位 $\sin\Delta\Phi$ 会显著**压缩**围绕 $\Theta=\pi/2$ 的贝尔违背角窗口；对 $\alpha_\psi < 0$ 则由 $e_+^2 + \max(e_-^2, C_{yy}^2) = 1$ 数值精确求根。
4. **混合态 Magic $M_2$（维度 III）：**
   $$M_2(\rho) = -\ln\!\left(\frac{1 + 2P_y^4 + C_{xx}^4 + C_{yy}^4 + C_{zz}^4 + 2C_{xz}^4}{1 + 2P_y^2 + C_{xx}^2 + C_{yy}^2 + C_{zz}^2 + 2C_{xz}^2}\right),$$
   因 $P_y^4 + C_{xz}^4 \propto 1 - 2\sin^2\Delta\Phi(1-\sin^2\Delta\Phi)$，亦仅是 $(\alpha_\psi, \sin^2\Delta\Phi, \Theta)$ 的精确代数函数。
5. **特征角特化：**
   - $\Theta = \pi/2$：$\mathcal{C}(\pi/2)=|\alpha_\psi|$，$\mathcal{N}(\pi/2)=|\alpha_\psi|/2$，$m_{12}(\pi/2)=1+\alpha_\psi^2$，$M_2(\pi/2)=\ln\frac{1+\alpha_\psi^2}{1+\alpha_\psi^4}$，斜率 $d\mathcal{C}(\pi/2)/d\sqrt{s} = \mathrm{sgn}(\alpha_\psi)\,d\alpha_\psi/d\sqrt{s}$。
   - $\Theta = \pi/4$：$\mathcal{C}(\pi/4) = \frac{|(1+\alpha_\psi)-\sqrt{1-(1-\alpha_\psi^2)\sin^2\Delta\Phi}|}{2+\alpha_\psi}$，其能量色散斜率 $d\mathcal{C}(\pi/4)/d\sqrt{s}$ 直接叠加 $d\alpha_\psi/d\sqrt{s}$ 与 $d(\sin^2\Delta\Phi)/d\sqrt{s}$。

### 4.3 定理 C.1、定理 C.2（$\cos\Delta\Phi$ 符号不变性）与全 $\Theta$ 平均毁灭证明

- **定理 C.1（$\Theta=\pi/2$ 完全相位盲视）：** 在 $\Theta=\pi/2$ 处 $L_{xz}=L_{yz}=0$，消除一切 $G_E\text{--}G_M$ 干涉，故 $\rho(\pi/2)$ 严格独立于 $\Delta\Phi$；欲在 QI 空间探测相对相位，**必须**考察 $\Theta\neq\pi/2$（如 $\Theta=\pi/4$ 及 $\Delta\Theta_{\text{Bell}}$）。
- **定理 C.2（全域 $\cos\Delta\Phi$ 符号不变性定理 — Gap-C 关键突破）：** 对一切 $(\alpha_\psi, \Delta\Phi, \Theta)$，两条象限分支 $\Delta\Phi$ 与 $\pi-\Delta\Phi$（同 $\sin\Delta\Phi$、反号 $\cos\Delta\Phi$）由精确反幺正局域 Clifford 等价相联系：
  $$\rho(\alpha_\psi, \pi - \Delta\Phi, \Theta) = (\sigma_x \otimes \sigma_x)\,\rho(\alpha_\psi, \Delta\Phi, \Theta)^T\,(\sigma_x \otimes \sigma_x).$$
  **推论：** 全部五项量子信息可观测量 $\mathcal{N}(\Theta), \mathcal{C}(\Theta), m_{12}(\Theta), \Delta\Theta_{\text{Bell}}, M_2(\Theta)$ 在**所有散射角 $\Theta\in[0,\pi]$ 上对 $\cos\Delta\Phi \leftrightarrow -\cos\Delta\Phi$ 严格 100% 不变**（数值验证至 $<2.2\times 10^{-14}$）！因此，BESIII `2508.11400` 单标记测量缺失 $\mathrm{sgn}(\cos\Delta\Phi)$ **完全不妨碍**全部四维实验 QI 观测量的唯一精确重构；它仅影响完整态层析的 $C_{xz} \to -C_{xz}$ 符号与 CHSH 最优测量轴在 $xz$ 平面内的倾角方向。
- **全 $\Theta$ 积分毁灭定理（严禁全角平均的定量证明）：** 若将 $\rho(\Theta)$ 按 $I_0(\Theta)\sin\Theta\,d\Theta$ 在 $[0,\pi]$ 全角平均，则 $\langle P_y\rangle_\Theta = \langle C_{xz}\rangle_\Theta \equiv 0$（**100% 抹除相位信息**），且在 $\alpha_\psi \in [-1/3, 0]$（覆盖整个 BESIII 近阈负 $\alpha_0$ 平台 $4.575\text{--}4.641\text{ GeV}$；而 $4.6612\text{ GeV}$ 处 $\alpha_0 = +0.008$ 紧邻边界外侧，平均并发度亦接近零）内出现**完全纠缠猝死**（$\mathcal{C}_{\text{avg}} = \mathcal{N}_{\text{avg}} = 0$），并在精确区间 $\alpha_\psi \in [1 - \sqrt{8/3},\, 1/\sqrt{2}] = [-0.633, +0.707]$（13 个 BESIII 能点中的 12 个）彻底摧毁 CHSH 违背（例如 $4.5995\text{ GeV}$ 处 $m_{12,\text{avg}}=0.546 \ll 1$ vs $m_{12}(\pi/2)=1.051>1$）。

### 4.4 通道 C 四类结构假设（$H_{C1}$–$H_{C4}$）与 $^3S_1 / ^3D_1$ 顶点基准

所有模型均严格禁止孤立单 $Y(4630)$，统一包含连续电磁背景与多共振/末态相互作用干涉，并校准至同一套 42 点 BESIII 数据。由 $1^{--}\to\Lambda_c^+\bar{\Lambda}_c^-$ 的 $L$-$S$ 分波分解 $\sqrt{\tau}G_M = (A_S + A_D/\sqrt{2})/\sqrt{3},\, G_E = (A_S - \sqrt{2}A_D)/\sqrt{3}$，在 $\sqrt{s}=4.6612\text{ GeV}$（$\tau = 1.03898$）给出三条极尖锐的共振顶点比 $\kappa_R \equiv F_2^{\text{res}}/F_1^{\text{res}}$ 基准：
- **纯 ${}^3S_1$：** $\kappa_R({}^3S_1) = +1/\sqrt{\tau} = +0.9811$（$\alpha_\psi = 0$）；
- **纯 Dirac $\gamma^\mu$（HQSS 强子粲偶素 $H_{C4}$ 领头阶）：** $\kappa_R = 0$（重夸克自旋对称修正带 $|\kappa_R| \le 0.35$）；
- **纯 ${}^3D_1$：** $\kappa_R({}^3D_1) = -\frac{1+2\sqrt{\tau}}{\tau+2\sqrt{\tau}} = -0.9873$（$\alpha_\psi = -3/5$）。

具体四类假设为：$H_{C1}$（扩展 VMD + 常规激发粲偶素 $\psi(4500/4660/4790/4900)$，含原文基准 $H_{C1a}$ 与全局重拟合 $H_{C1b}$）、$H_{C2}$（$D_s^*\bar{D}_{s1}(2536)$ 耦合道 Flatté 分子态，阈值 $4.64731\text{ GeV}$ + 弹性 $\Lambda_c\bar{\Lambda}_c$ 末态相互作用相位 $e^{i c_{\text{FSI}}\beta}$）、$H_{C3}$（紧致四夸克 $[cq][\bar{c}\bar{q}]$，含单共振 $H_{C3,\text{1res}}$、实 $\kappa_R$ 剖面扫描 $H_{C3a}$ 与复自由 $\kappa_R$ 审计 $H_{C3b}$）、$H_{C4}$（强子粲偶素 $\psi(2S)f_0(980)$ 核，$|\kappa_R| \le 0.35$）。

---

## 第五章 关键验证脚本与文献溯源索引

| 模块 | 文件路径 | 核心验证精度与结论 |
| :--- | :--- | :--- |
| 共享 QI 核心库 | [`common/qi_observables.py`](file:///home/antigravity/phys_2026_001/common/qi_observables.py) / [`test_qi_observables.py`](file:///home/antigravity/phys_2026_001/common/test_qi_observables.py) | 45/45 `pytest` 通过；代数精度 $\le 10^{-12}$，`SU(3)xSU(3)` CGLMP 与 `CP^2` CHSH 优化精度 $\le 10^{-8}$ |
| 独立基础交叉审计 | [`verification/verify_foundations.py`](file:///home/antigravity/phys_2026_001/verification/verify_foundations.py) | 全部 3 通道闭式定理、矩阵元与 `qi_observables.py` 独立交叉核验通过 |
| 通道 A 符号与数值 | [`channel_a/verify_symbolic_A.py`](file:///home/antigravity/phys_2026_001/channel_a/verify_symbolic_A.py) · [`triangle_loop_A.py`](file:///home/antigravity/phys_2026_001/channel_a/triangle_loop_A.py) · [`run_channel_a.py`](file:///home/antigravity/phys_2026_001/channel_a/run_channel_a.py) | 全部定理 $\le 1.3\times 10^{-15}$；Cutkosky 校验 $<1.7\times 10^{-9}$；4D Fisher 与无分箱 MC 吻合至 $0.04\%\text{--}1.3\%$ |
| 通道 B 解析与数值 | [`channel_b/run_channel_b.py`](file:///home/antigravity/phys_2026_001/channel_b/run_channel_b.py) | 闭式 $M_2, I_3^{\text{fixed}}$ 误差 $\le 2.7\times 10^{-15}$；Dirac–Fierz 精确验证；硬运动学防线生效 |
| 通道 C 解析与数值 | [`channel_c/run_channel_c.py`](file:///home/antigravity/phys_2026_001/channel_c/run_channel_c.py) | 6 项闭式公式及定理 C.1/C.2 误差 $\le 1.9\times 10^{-15}$；陈等 `2407.19445` $\chi^2$ 逐位复现 |
| 文献原始数据溯源 | [`literature/sources_index.md`](file:///home/antigravity/phys_2026_001/literature/sources_index.md) · [`data_A.json`](file:///home/antigravity/phys_2026_001/literature/data_A.json) · [`data_B.json`](file:///home/antigravity/phys_2026_001/literature/data_B.json) · [`data_C.json`](file:///home/antigravity/phys_2026_001/literature/data_C.json) | 17 篇 arXiv LaTeX 源码逐字抽取 + INSPIRE DOI + PDG 2025/2026，零编造数据 |
| 全流程一键复现 | [`run_all.py`](file:///home/antigravity/phys_2026_001/run_all.py) | 使用 `.venv/bin/python` 一键串行执行全部 6 项测试与管线并校验 6 份 JSON 及 13 张图件 |
