# 实验全层析校准解析推导：$0^{++}/1^{++}/2^{++} \to \phi\phi$ 与 $1^{--} \to \Lambda\bar{\Lambda}$

**模块归属：** PHYS-2026-001 — 实验校准模块（`calibration/`）  
**主数据源：** [`literature/data_cal.json`](../literature/data_cal.json)（逐字提取自 BESIII `arXiv:2301.12922v2` / `JHEP 05 (2023) 069`、BESIII `arXiv:2509.15276v2` 及其 `supplementary.pdf`、PDG 2025）  
**核心实现与检验：** [`calibration/run_calibration.py`](run_calibration.py) · [`calibration/test_calibration_module.py`](test_calibration_module.py) · [`common/qi_observables.py`](../common/qi_observables.py)

---

## 第一章 校准目标与实验锚点选取

在通道 A/B/C 的奇特强子结构分析中，由于关键螺旋度振幅比或双标记自旋关联尚未发表，结构判定均处于 `BLOCKED_BY_INPUT_GAP`。为了在没有目标奇特态全层析输入的前提下，独立验证本项目两套核心计算管线——即**双 qutrit（$3\otimes 3$）矢量对管线**（$J^{++}\to VV$）与**双 qubit（$2\otimes 2$）角度条件化重子对管线**（$1^{--}\to B\bar{B}$）——我们在本模块引入两组已发表的 BESIII 完整角分析 / 全自旋密度矩阵实验测量作为黄金校准锚点：

1. **锚点 1（$3\otimes 3$ 矢量介子对）：** BESIII $\psi(3686)\to\gamma\chi_{cJ},\,\chi_{cJ}\to\phi\phi$（$J=0,1,2$，`arXiv:2301.12922v2` / `JHEP 05 (2023) 069`，勘误 `JHEP 12 (2024) 173` 仅更正合作组排版名，不涉及任何数值变更）。该数据同时提供标量 $0^{++}$ 振幅模比 $x$、轴矢量 $1^{++}$ 全同玻色子零检验 $(u_1,u_2)$ 及张量 $2^{++}$ 三组振幅模比 $(\omega_1,\omega_2,\omega_4)$。
2. **锚点 2（$2\otimes 2$ 重子—反重子对）：** BESIII $\psi(3686)\to\Lambda\bar{\Lambda}$（`arXiv:2509.15276v2`，*Science Bulletin* 2026，附 `supplementary.pdf` 完整 10/8/12 分箱数据表 Tables S1–S4）。该数据同时给出全局联合拟合参数 $(\alpha_\psi,\Delta\Phi)$ 及其统计相关系数 $\rho=0.330$、极大横极化 $P_{y,\max}$（$6.3\sigma$）、全分箱自旋关联 $C_{ij}(\cos\theta_\Lambda)$、贝尔非定域性 $\bar{m}_{12}$（$3.7\sigma$）及 Wootters 并发度 $\mathcal{C}(\cos\theta_\Lambda)$。

---

## 第二章 $0^{++}/1^{++}/2^{++}\to\phi\phi$ 螺旋度—$L$-$S$ 映射与玻色对称性

### 2.1 Jacob–Wick 约定与纯旋转 $R_y(\pi)$ 计算基的精确关系

在母粒子 $\chi_{cJ}(J^{++})$ 静止系中，记两全同 $\phi(1^{--})$ 介子沿 $\pm\hat{z}$ 出射，螺旋度为 $\lambda_1,\lambda_2\in\{+1,0,-1\}$，总螺旋度差 $\lambda=\lambda_1-\lambda_2$。BESIII `2301.12922v2` Eq. (4.1) 采用标准 Jacob–Wick（JW）$L$-$S$ 展开：
$$F^{J,\mathrm{JW}}_{\lambda_1,\lambda_2} = \sum_{L,S} g_{LS}\sqrt{\frac{2L+1}{2J+1}}\,\langle L\,0\,S\,\lambda \mid J\,\lambda\rangle\,\langle 1\,\lambda_1\,1\,-\lambda_2 \mid S\,\lambda\rangle.$$
与通道 B（[`channel_b/derivation_B.md`](../channel_b/derivation_B.md) §2.1）统一，本项目在计算 $3\otimes 3$ 密度矩阵与 Weyl–Heisenberg 魔性 $M_2$ 时采用纯旋转 $R_y(\pi)$ 基，其与 JW 粒子-2 约定仅差对角符号因子：
$$|\lambda_2\rangle_{\mathrm{JW}} = (-1)^{1-\lambda_2}|\lambda_2\rangle_{\mathrm{rot}} \implies F^{J,\mathrm{rot}}_{\lambda_1,\lambda_2} = (-1)^{1-\lambda_2} F^{J,\mathrm{JW}}_{\lambda_1,\lambda_2}.$$
由于局部对角相位不改变任何角分布或局部幺正（LU）不变量（$\mathcal{N},S,\mathcal{C}_3,I_3^{\max},\mathrm{Tr}\,\rho^2$），两组基在所有物理观测量上严格等价，而在纯 $R_y(\pi)$ 基下阈上纯 $S$ 波单态 $\frac{1}{\sqrt{3}}(|++\rangle+|00\rangle+|--\rangle)$ 恰为典型双 qutrit 稳定子态（$M_2=0$）。

对于 $J^{++}\to\phi(1^{--})\phi(1^{--})$，强衰变宇称守恒与全同玻色子交换对称性（$1\leftrightarrow 2$）在 JW 约定下分别给出：
1. **宇称关系：** $P_{\chi_{cJ}} P_\phi^2 (-1)^{J-s_1-s_2} = (+1)(-1)^2(-1)^{J-2} = (-1)^J$，故
   $$F^{J,\mathrm{JW}}_{-\lambda_1,-\lambda_2} = (-1)^J F^{J,\mathrm{JW}}_{\lambda_1,\lambda_2}, \qquad (-1)^L = P_{\chi_{cJ}} P_\phi^2 = +1 \implies L\text{ 必为偶数}.$$
2. **全同玻色子对称性（Bose 对称）：** 在 $L$-$S$ 基下交换两全同自旋-1 玻色子产生相位 $(-1)^{L+S-s_1-s_2} = (-1)^{L+S} = +1$，即 **$L+S$ 必为偶数**；结合 $L$ 为偶数，强迫 **$S$ 亦必为偶数（$S\in\{0,2\}$）**。在螺旋度基下等价于
   $$F^{J,\mathrm{JW}}_{\lambda_2,\lambda_1} = (-1)^J F^{J,\mathrm{JW}}_{\lambda_1,\lambda_2}.$$

---

### 2.2 标量态 $\chi_{c0}(0^{++})\to\phi\phi$：正交变换、互逆基准与相位盲性

对 $J=0$，允许分波为 $(L,S)\in\{(0,0),(2,2)\}$（${}^1S_0, {}^5D_0$），宇称与玻色对称均满足 $F^0_{+1,+1}=F^0_{-1,-1}$。按归一化独立螺旋度向量 $(F^0_{0,0}, \sqrt{2}F^0_{1,1})^T$，精确 $2\times 2$ 正交变换为：
$$\begin{pmatrix} F^{0,\mathrm{JW}}_{0,0} \\ \sqrt{2}F^{0,\mathrm{JW}}_{1,1} \end{pmatrix} = \begin{pmatrix} -\frac{1}{\sqrt{3}} & \sqrt{\frac{2}{3}} \\ \sqrt{\frac{2}{3}} & \frac{1}{\sqrt{3}} \end{pmatrix} \begin{pmatrix} g_{00} \\ g_{22} \end{pmatrix}, \qquad \begin{pmatrix} F^{0,\mathrm{rot}}_{0,0} \\ \sqrt{2}F^{0,\mathrm{rot}}_{1,1} \end{pmatrix} = \begin{pmatrix} \frac{1}{\sqrt{3}} & -\sqrt{\frac{2}{3}} \\ \sqrt{\frac{2}{3}} & \frac{1}{\sqrt{3}} \end{pmatrix} \begin{pmatrix} g_{00} \\ g_{22} \end{pmatrix},$$
满足 $(U^{(0)})^T U^{(0)} = I_2$。BESIII `2301.12922v2` Eq. (6.2) 测量的是**横纵模比** $x \equiv |F^0_{1,1}/F^0_{0,0}|$（即通道 B 纵横比 $|z|=|H_{00}/H_{++}|$ 的倒数 $x=1/|z|$），故纵向极化分数为：
$$f_L = \frac{|F^0_{0,0}|^2}{|F^0_{0,0}|^2 + 2|F^0_{1,1}|^2} = \frac{1}{1 + 2x^2}, \qquad \left|\frac{\partial f_L}{\partial x}\right| = \frac{4x}{(1+2x^2)^2}.$$
在 $\chi_{c0}$ 运动学点（$M_{\chi_{c0}}=3.41471\text{ GeV},\,m_\phi=1.019460\text{ GeV}$），相对论推举因子 $\kappa = \frac{M_{\chi_{c0}}^2 - 2m_\phi^2}{2m_\phi^2} = 4.60967$（$1/\kappa = 0.21694$）。由此两个零参数互逆基准（通道 B §2.3）和纯分波基准给出清晰标尺：
- 接触算符 $V_\mu V^\mu$（$H_{B2}$）：$x = 1/\kappa = 0.2169 \implies f_L = \kappa^2/(\kappa^2+2) = 0.9140$；
- 场强算符 $G V_{\mu\nu}V^{\mu\nu}$（$H_{B1}$）：$x = \kappa = 4.6097 \implies f_L = (1+2\kappa^2)^{-1} = 0.0230$；
- 纯 $S$ 波 $(0,0)$：$x=1 \implies f_L = 1/3$；纯 $D$ 波 $(2,2)$：$x=1/2 \implies f_L = 2/3$。

**未发表相对相位 $\delta$ 的处理（通道 B 定理 1 应用）：** `2301.12922v2` 仅发表模比 $x$ 而未发表相对相位 $\delta = \arg(H_{00}/H_{++})$。由通道 B 定理 1，局域对角幺正 $U_A(\delta)\otimes I_3$ 精确消去 $\delta$，故所有 LU 不变 QI 量（$\mathcal{N}, S(\rho_\phi), \mathcal{C}_3, I_3^{\max}$）由 $x$ **唯一确定**；对相位敏感量（$I_3^{\rm fixed}, M_2, W_{\cos\chi}$），我们扫描 $\delta\in[-\pi,\pi]$ 给出严格包络区间。特别地，在 BESIII 测得的高纵极化点 $f_L\approx 0.848$ 处，固定基 $I_3^{\rm fixed}(\delta)\le 1.475 < 2$ 与 Schmidt 排列 $I_3^{\rm Schmidt}=1.776 < 2$ 均不违背经典界，但 `common/qi_observables.cglmp_I3` 的连续 $SU(3)\otimes SU(3)$ 局域幺正优化恢复出 $I_3^{\rm found} \approx 2.296 > 2$，在真实实验数据上直接验证了通道 B 定理 3。

---

### 2.3 轴矢量态 $\chi_{c1}(1^{++})\to\phi\phi$：全同玻色子零检验与零参数 ${}^5D_1$ 态

对 $J=1$，宇称允许的 $(L,S)$ 组合有 $(0,1),(2,1),(2,2)$（BESIII Table 3）。然而：
- $(0,1)$ 与 $(2,1)$ 满足 $L+S \in \{1,3\}$（奇数），在粒子交换下为反对称，**被全同玻色子对称性严格禁戒**（与 Landau–Yang 定理同源）；
- 唯一存活的分波是 $(L,S) = (2,2)$（即 ${}^5D_1 / B_{22}$），**不含任何自由形状参数**！

由 Clebsch–Gordan 系数直接展开 $(L=2,S=2)$ 可得：
$$F^{1,\mathrm{JW}}_{1,0} = -F^{1,\mathrm{JW}}_{0,1} = +F^{1,\mathrm{JW}}_{0,-1} = -F^{1,\mathrm{JW}}_{-1,0} = \frac{1}{2}g_{22}, \qquad F^{1,\mathrm{JW}}_{0,0} = F^{1,\mathrm{JW}}_{\pm 1,\pm 1} = F^{1,\mathrm{JW}}_{\pm 1,\mp 1} \equiv 0.$$
因此全同玻色子对称性给出两条无参数零检验预言：
$$u_1 \equiv \left|\frac{F^1_{1,0}}{F^1_{0,1}}\right| = 1, \qquad u_2 \equiv \left|\frac{F^1_{1,1}}{F^1_{1,0}}\right| = 0.$$
转换到纯 $R_y(\pi)$ 基，沿衰变轴 $\hat{p}_\phi$ 量子化的两个非零子态（$M=\pm 1$，而 $M=0$ 振幅恒为零）分别为一对正交的极大纠缠秩-2 贝尔态：
$$|\psi_{+1}\rangle = \frac{-|+1,0\rangle + |0,-1\rangle}{\sqrt{2}}, \qquad |\psi_{-1}\rangle = \frac{-|0,+1\rangle + |-1,0\rangle}{\sqrt{2}},$$
各自具有 $\mathcal{N}=1/2$、$S(\rho_\phi)=\ln 2$、$M_2=\ln 2$ 及 $I_3^{\max}\approx 2.2962 > 2$。对非极化 $\chi_{c1}$ 混合态 $\rho_{\chi_{c1}}^{\mathrm{unpol}} = \frac{1}{2}(|\psi_{+1}\rangle\langle\psi_{+1}| + |\psi_{-1}\rangle\langle\psi_{-1}|)$，所有 QI 观测量均为精确解析常数：
$$\mathcal{N} = \frac{1}{2\sqrt{2}} \approx 0.35355, \quad S(\rho_\phi) = \frac{3}{2}\ln 2 \approx 1.03972, \quad \mathrm{Tr}(\rho^2) = \frac{1}{2}, \quad I_3^{\max} = 1 + \frac{1}{\sqrt{3}} \approx 1.57735, \quad M_2 = \ln\frac{8}{3} \approx 0.98083.$$
进一步考虑 BESIII 实际产生链 $e^+e^-\to\psi(3686)(M_\psi=\pm 1)\to\gamma(\lambda_\gamma=\pm 1)\chi_{c1}(\lambda_R)$ 的纯 E1 跃迁（$|A_{1,1}|=|A_{1,0}|$，$A_{-\lambda_\gamma,-\lambda_R}=-A_{\lambda_\gamma,\lambda_R}$），按 Wigner $d^1$ 函数合成 $\rho_{\phi\phi}(\theta_0,\theta_1)$：
- 在 $(\theta_0,\theta_1)=(0,0)$ 处，E1 螺旋度守恒强迫 $\lambda_R=0$，而 Bose 对称禁止 $\lambda_R=0$ 沿 $\theta_1=0$ 衰变，出现**精确零速率节点**；
- 在 $\theta_0=0,\,\theta_1\in(0,\pi)$（纯 $\lambda_R=0$ 态），末态成为纯态 $\frac{1}{\sqrt{2}}(|\psi_{+1}\rangle - |\psi_{-1}\rangle)$，Schmidt 系数仍为 $(1/\sqrt{2}, 1/\sqrt{2}, 0)$，回复 $\mathrm{Tr}\,\rho^2=1$、$\mathcal{N}=1/2$、$I_3^{\max}=2.2962 > 2$！

---

### 2.4 张量态 $\chi_{c2}(2^{++})\to\phi\phi$：四波正交变换与非极化相位盲性定理

对 $J=2$，宇称允许五组 $(L,S)$，其中 $(2,1)$ 因 $L+S=3$ 被全同玻色子对称性禁戒，剩余 4 组允许分波 $\{(0,2),(2,0),(2,2),(4,2)\}$（${}^5S_2, {}^1D_2, {}^5D_2, {}^5G_2$）。在归一化独立螺旋度基 $(F^2_{0,0}, \sqrt{2}F^2_{1,1}, 2F^2_{0,1}, \sqrt{2}F^2_{1,-1})^T$ 下，JW 耦合矩阵 $U^{(2)}_{\mathrm{JW}}$ 为严格 $4\times 4$ 正交矩阵（$(U^{(2)})^T U^{(2)} = I_4$）：
$$U^{(2)}_{\mathrm{JW}} = \begin{pmatrix} \frac{\sqrt{30}}{15} & -\frac{\sqrt{3}}{3} & -\frac{2\sqrt{21}}{21} & \frac{2\sqrt{105}}{35} \\ \frac{\sqrt{15}}{15} & \frac{\sqrt{6}}{3} & -\frac{\sqrt{42}}{21} & \frac{\sqrt{210}}{35} \\ \frac{\sqrt{10}}{5} & 0 & -\frac{\sqrt{7}}{7} & -\frac{4\sqrt{35}}{35} \\ \frac{\sqrt{10}}{5} & 0 & \frac{2\sqrt{7}}{7} & \frac{\sqrt{35}}{35} \end{pmatrix}.$$
各纯分波基准模比 $(\omega_1,\omega_2,\omega_4) = (|F^2_{0,1}/F^2_{0,0}|, |F^2_{1,-1}/F^2_{0,0}|, |F^2_{1,1}/F^2_{0,0}|)$ 分别为：
- 纯 ${}^5S_2\,(0,2)$：$(\frac{\sqrt{3}}{2}, \frac{\sqrt{6}}{2}, \frac{1}{2})$；纯 ${}^1D_2\,(2,0)$：$(0, 0, 1)$；纯 ${}^5D_2\,(2,2)$：$(\frac{\sqrt{3}}{4}, \frac{\sqrt{6}}{2}, \frac{1}{2})$；纯 ${}^5G_2\,(4,2)$：$(\frac{\sqrt{3}}{3}, \frac{\sqrt{6}}{12}, \frac{1}{2})$。

沿衰变轴 $\hat{p}_\phi$，非极化 $\chi_{c2}$ 的 $9\times 9$ 密度矩阵是五个正交磁量子数子态 $M\in\{+2,+1,0,-1,-2\}$ 的非相干叠加（总权重 $D = 1 + 2\omega_4^2 + 4\omega_1^2 + 2\omega_2^2$）：
$$\rho_{\chi_{c2}}^{\mathrm{unpol}} = \frac{1}{D}\Big[\omega_2^2(|+1,-1\rangle\langle+1,-1| + |-1,+1\rangle\langle-1,+1|) + 2\omega_1^2(|\chi_{+1}\rangle\langle\chi_{+1}| + |\chi_{-1}\rangle\langle\chi_{-1}|) + (1+2\omega_4^2)|\chi_0(\delta_4)\rangle\langle\chi_0(\delta_4)|\Big],$$
其中 $|\chi_{+1}\rangle = \frac{-|+1,0\rangle+|0,-1\rangle}{\sqrt{2}}$、$|\chi_{-1}\rangle = \frac{|0,+1\rangle-|-1,0\rangle}{\sqrt{2}}$ 与相对相位完全无关，仅 $|\chi_0(\delta_4)\rangle \propto -|0,0\rangle + \omega_4 e^{-i\delta_4}(|+1,+1\rangle+|-1,-1\rangle)$ 含单一相对相位 $\delta_4 = \arg(F^2_{0,0}/F^2_{1,1})$。

> **定理 Cal.1（非极化 $\chi_{c2}\to\phi\phi$ 的全相位盲性定理）：** 构造局域对称对角幺正算符 $U(\alpha) = \mathrm{diag}(e^{i\alpha}, 1, e^{i\alpha}) \in U(3)$，取 $\alpha = \delta_4/2$。则 $U(\delta_4/2)\otimes U(\delta_4/2)$ 作用于各子态时：
> - 对 $|\chi_0(\delta_4)\rangle$：$|+1,+1\rangle,|-1,-1\rangle$ 同获相位 $e^{i\delta_4}$ 恰好抵消 $e^{-i\delta_4}$，映射为 $|\chi_0(0)\rangle$；
> - 对 $|\chi_{\pm 1}\rangle$：两项同时乘以共同全局相位 $e^{i\delta_4/2}$，投影算符 $|\chi_{\pm 1}\rangle\langle\chi_{\pm 1}|$ **严格不变**；
> - 对 $|\pm 1,\mp 1\rangle$：秩-1 投影算符同样**严格不变**。
>
> 因而 $(U(\delta_4/2)\otimes U(\delta_4/2))\,\rho_{\chi_{c2}}^{\mathrm{unpol}}(\delta_4)\,(U(\delta_4/2)\otimes U(\delta_4/2))^\dagger \equiv \rho_{\chi_{c2}}^{\mathrm{unpol}}(0)$。所有 LU 不变 QI 观测量（$\mathcal{N}, S(\rho_\phi), \mathrm{Tr}\,\rho^2, I_3^{\max}$）对未发表的 $\chi_{c2}$ 全部相对相位**严格盲视**，完全由 BESIII Eqs. (6.3)–(6.5) 测得的三个模比 $(\omega_1,\omega_2,\omega_4)$ 唯一确定！

---

## 第三章 $1^{--}\to\Lambda\bar{\Lambda}$ 自旋密度矩阵、坐标系审计与贝尔非定域性

### 3.1 共轴 CM 坐标系与 Perotti 螺旋度坐标系的局域 Clifford 等价

通道 C（[`channel_c/derivation_C.md`](../channel_c/derivation_C.md) §2.2）在共轴 CM 坐标系（$\hat{z}=\hat{p}_\Lambda,\,\hat{y}\propto \hat{p}_\Lambda\times\hat{p}_{e^-}$，极角 $\Theta = \angle(\hat{p}_{e^-},\hat{p}_\Lambda)$）中构造 $4\times 4$ 密度矩阵 $\rho^{\mathrm{com}}(\alpha_\psi,\Delta\Phi,\Theta)$，其非零 Bloch–Fano 分量为（记 $I_0(\Theta) = 1+\alpha_\psi\cos^2\Theta$）：
$$P_y^{(1)} = P_y^{(2)} = \frac{\sqrt{1-\alpha_\psi^2}\sin\Delta\Phi\sin\Theta\cos\Theta}{I_0}, \quad C_{xx}^{\mathrm{com}} = \frac{\sin^2\Theta}{I_0}, \quad C_{yy}^{\mathrm{com}} = \frac{-\alpha_\psi\sin^2\Theta}{I_0}, \quad C_{zz}^{\mathrm{com}} = \frac{\alpha_\psi+\cos^2\Theta}{I_0},$$
$$C_{xz}^{\mathrm{com}} = C_{zx}^{\mathrm{com}} = \frac{\sqrt{1-\alpha_\psi^2}\cos\Delta\Phi\sin\Theta\cos\Theta}{I_0}.$$

而 BESIII `2509.15276v2`（Fig. 1 与 Eq. (2)）采用 Perotti 约定：极角 $\theta_\Lambda = \pi - \Theta$ 相对正电子束 $\hat{z}_e = \hat{p}_{e^+}$ 定义，且反重子 $\bar{\Lambda}$ 自旋轴取 $\hat{z}_{\bar{\Lambda}} = -\hat{z}_\Lambda$、$\hat{y}_{\bar{\Lambda}} = -\hat{y}_\Lambda$、$\hat{x}_{\bar{\Lambda}} = +\hat{x}_\Lambda$，即对第二子系统作绕 $\hat{x}$ 轴的 $\pi$ 旋转（局域单比特 Clifford 门 $I\otimes\sigma_x$）：
$$\rho^{\mathrm{Per}}(\alpha_\psi,\Delta\Phi,\theta_\Lambda) = (I\otimes\sigma_x)\,\rho^{\mathrm{com}}(\alpha_\psi,\Delta\Phi,\pi-\theta_\Lambda)\,(I\otimes\sigma_x).$$
该局域幺正变换精确导出 `2509.15276v2` Eq. (2) 与 Table S1 的全部符号结构：
$$P_y^{(1),\mathrm{Per}} = -P_y^{(2),\mathrm{Per}}, \quad C_{xx}^{\mathrm{Per}} = \frac{\sin^2\theta_\Lambda}{I_0} > 0, \quad C_{yy}^{\mathrm{Per}} = +\frac{\alpha_\psi\sin^2\theta_\Lambda}{I_0} > 0, \quad C_{zz}^{\mathrm{Per}} = -\frac{\alpha_\psi+\cos^2\theta_\Lambda}{I_0} < 0, \quad C_{zx}^{\mathrm{Per}} = -C_{xz}^{\mathrm{Per}}.$$
因为 $I\otimes\sigma_x$ 属于局部双比特 Clifford 群，两个坐标系下的全部 QI 观测量——$\mathcal{C}(\Theta)$、$\mathcal{N}(\Theta)$、$m_{12}(\Theta)$、$\Delta\Theta_{\mathrm{Bell}}$ 及 $M_2(\Theta)$——**严格恒等**（数值交叉验证误差 $<10^{-14}$）。

### 3.2 极大横极化 $P_{y,\max}$、相关性误差传播与 $L$-$S$ 映射

对 $P_y(\theta_\Lambda) = \frac{\sqrt{1-\alpha_\psi^2}\sin\Delta\Phi\,\sin\theta_\Lambda\cos\theta_\Lambda}{1+\alpha_\psi\cos^2\theta_\Lambda}$ 求导 $\frac{d P_y}{d(\cos\theta_\Lambda)}=0$，得精确极值角与极大值：
$$\cos\theta_\star = \frac{1}{\sqrt{2+\alpha_\psi}}, \qquad P_{y,\max}(\alpha_\psi,\Delta\Phi) = \frac{1}{2}\sqrt{1-\alpha_\psi}\,\sin\Delta\Phi.$$
注意到两个偏导数符号相反：
$$\frac{\partial P_{y,\max}}{\partial \alpha_\psi} = -\frac{\sin\Delta\Phi}{4\sqrt{1-\alpha_\psi}} < 0, \qquad \frac{\partial P_{y,\max}}{\partial \Delta\Phi} = +\frac{1}{2}\sqrt{1-\alpha_\psi}\cos\Delta\Phi > 0.$$
因此 BESIII 拟合得到的正相关系数 $\rho(\alpha_\psi,\Delta\Phi) = +0.330$ 在协方差传播中引入负的交叉项，使 $P_{y,\max}$ 的相关统计误差严格小于非相关近似值。

在 $L$-$S$ 分波分解下，设 $z \equiv \sqrt{\frac{1-\alpha_\psi}{1+\alpha_\psi}}\,e^{i\Delta\Phi}$，则 $1^{--}\to\Lambda\bar{\Lambda}$ 的 $D/S$ 波复振幅比与 $S$ 波宽度占比由下式唯一给出：
$$\frac{A_D}{A_S} = \frac{\sqrt{2}(1 - z)}{2 + z}, \qquad \delta = \arg\!\left(\frac{A_D}{A_S}\right), \qquad \frac{\Gamma_S}{\Gamma_{\mathrm{total}}} = \frac{1}{1 + |A_D/A_S|^2}.$$

### 3.3 Horodecki $m_{12}$、分箱加权平均、似然比检验与符号约定审计

1. **共轴与 Perotti 约定的 $m_{12}$ / $\mathcal{C}$ 符号审计：**
   在 `2509.15276v2` 中，Table S1 与 Fig. S1 实测并列出了 **Perotti 坐标系**分量（$C_{yy}^{\rm Per}>0, C_{zz}^{\rm Per}<0, C_{zx}^{\rm Per}=-C_{xz}^{\rm Per}$），而正文 Eqs. (4), (6)–(7) 与 `supplementary.pdf` Eqs. (1)–(3) 写出了**对称 $C_{xz}=C_{zx}$ 约定**（即共轴坐标系）的解析式：
   $$u_\pm = \frac{1}{4}\!\left[C_{xx}+C_{zz} \pm \sqrt{4C_{xz}^2 + (C_{xx}-C_{zz})^2}\right]^2, \qquad m_{12} = u_+ + \max(u_-, C_{yy}^2),$$
   $$\mathcal{C} = \frac{1}{2}\max\!\left\{0,\;\sqrt{4C_{xz}^2+(C_{xx}-C_{zz})^2}-|1-C_{yy}|,\;|C_{xx}+C_{zz}|-\sqrt{(1+C_{yy})^2-4P_y^2}\right\}.$$
   而对于反对称 $C_{zx}^{\rm Per} = -C_{xz}^{\rm Per}$ 的真正 Perotti 矩阵，正确 $X$-态变换需将 $(C_{yy},C_{zz})\mapsto(-C_{yy},-C_{zz})$（等价于对 $C^{\rm Per}$ 直接求奇异值平方和）。值得指出：
   - 在 $\alpha_\psi>0$ 的**精确理论曲线**上，全角度满足 $u_- \ge C_{yy}^2$，故 $m_{12} = u_+ + u_- = C_{xx}^2 + C_{zz}^2 + 2C_{xz}^2$ 对 $C_{zz}$ 符号反转**代数不变**；
   - 在含统计涨落的 **Table S1 分箱数据**上，将 Table S1 直接代入补充材料 Eqs. (1)–(3) 可逐箱精确复现 Table S2 全部 10 个箱的 $m_{12}$ 与 $\mathcal{C}$（最大偏差 $<5\times 10^{-4}$，即 3 位小数舍入误差），而 `run_calibration.py` 同时独立计算了精确 Perotti 奇异值 $m_{12}^{\rm SVD}$ 作为审计对照。
2. **加权平均与似然比检验（`supplementary.pdf` Eqs. 7–8）：**
   按统计方差倒数加权 $w_i = \sigma_{i,\mathrm{stat}}^{-2}$ 得：
   $$\bar{m}_{12} = \frac{\sum_i w_i m_{12,i}}{\sum_i w_i}, \qquad \sigma_{\bar{m}_{12},\mathrm{stat}} = \frac{1}{\sqrt{\sum_i w_i}}, \qquad \sigma_{\bar{m}_{12},\mathrm{syst}}^{(10\text{-bin})} = \frac{\sum_i w_i \sigma_{i,\mathrm{syst}}}{\sum_i w_i},$$
   再与 8/12 分箱最大偏移 $\Delta_{\mathrm{bin}}$ 方和根合成总系统误差。对零假设 $H_0: m_{12}=1$ 与全局拟合备择假设 $H_1: m_{12} = m_{12}^{\mathrm{th}}(\theta_i)$，高斯似然比统计量满足精确解析分布：
   $$t = \sum_{i=1}^{10}\left[\left(\frac{m_{12,i}-1}{\sigma_i}\right)^2 - \left(\frac{m_{12,i}-m_{12,i}^{\mathrm{th}}}{\sigma_i}\right)^2\right], \qquad t\big|_{H_0} \sim \mathcal{N}\!\left(-D^2,\, 4 D^2\right), \quad D^2 = \sum_{i=1}^{10}\left(\frac{m_{12,i}^{\mathrm{th}}-1}{\sigma_i}\right)^2,$$
   单侧显著度 $Z = (t_{\mathrm{data}} + D^2)/(2D)$，并由 10,000 次确定性 toy MC 独立验证。
