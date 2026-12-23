# 通道 E（C09）第一性原理理论推导：$e^+e^- \to \gamma^*(1^{--}) \to D^{*+}(\lambda_1)\,D^{*-}(\lambda_2)$ 的 $3\otimes 3$ 双矢量介子自旋层析、分波代数界限与相位盲区定理

本文档给出通道 E（$e^+e^- \to D^{*+}D^{*-}$ 及其强衰变 $D^{*+} \to D^0\pi^+$、$D^{*-} \to \bar{D}^0\pi^-$）从第一性原理出发的完整解析推导。所有群论系数、对称性约束、电磁形状因子映射、$9\times 9$ 自旋密度矩阵解析谱分解、闭式负性（Negativity）以及五角分布投影矩均已由符号验证脚本 [`verify_symbolic_E.py`](verify_symbolic_E.py)（SymPy 零残差断言）与数值交叉校验 [`run_channel_e.py`](run_channel_e.py)（基于共享核心 [`common/qi_observables.py`](../common/qi_observables.py)）双重证实。

---

## 1. 运动学、$P/C$ 选择定则与分波—螺旋度精确幺正变换

考虑非极化正负电子对撞经单虚光子（或 $J^{PC} = 1^{--}$ 矢量流）产生一对自旋为 $1$ 的重矢量介子：
$$e^+(p_+) + e^-(p_-) \to \gamma^*(q) \to D^{*+}(p_1, \lambda_1) + D^{*-}(p_2, \lambda_2), \qquad q = p_1 + p_2, \quad s = q^2 \ge 4m_{D^{*+}}^2.$$
在质心系中，$E = \sqrt{s}/2$，$p = |\vec{p}_1| = \frac{1}{2}\sqrt{s - 4m_{D^{*+}}^2}$，无量纲阈值比与速度为
$$\tau \equiv \frac{s}{4m_{D^{*+}}^2} = \frac{E^2}{m_{D^{*+}}^2} = 1 + \frac{p^2}{m_{D^{*+}}^2} \ge 1, \qquad \beta = \frac{2p}{\sqrt{s}} = \sqrt{1 - \frac{1}{\tau}},$$
其中 PDG 荷电矢量介子质量 $m_{D^{*+}} = 2.01026~\mathrm{GeV}$，产生阈值为 $2m_{D^{*+}} = 4.02052~\mathrm{GeV}$（中性道 $2m_{D^{*0}} = 4.01370~\mathrm{GeV}$ 略低 $6.82~\mathrm{MeV}$）。

### 1.1 $L$-$S$ 分波选择定则（仅允许 $^1P_1,\,^5P_1,\,^5F_1$ 三个分波）
对于正反自旋-$1$ 玻色子对（$s_1 = s_2 = 1$，内禀宇称 $\eta_1 = \eta_2 = -1$），总自旋 $S \in \{0, 1, 2\}$，轨道角动量 $L$ 满足 $|L - S| \le J = 1 \le L + S$。空间宇称与电荷共轭宇称分别为
$$P = \eta_1 \eta_2 (-1)^L = (-1)^L, \qquad C = (-1)^{L+S}.$$
要求 $J^{PC} = 1^{--}$ 给出：
- $P = -1 \implies L$ 为奇数，故 $L \in \{1, 3\}$；
- $C = -1 \implies L + S$ 为奇数，结合 $L$ 为奇数得 $S$ 必为偶数，故 $S \in \{0, 2\}$（$S = 1$ 的 $^3P_1$ 分波因 $C = +1$ 被 $C$ 宇称严格禁戒）。

因此 $1^{--} \to D^{*+}D^{*-}$ 在任意动力学下**精确且唯一地包含三个独立分波**：
$$(^{2S+1}L_J) \in \big\{\,^1P_1\;(L=1,S=0),\quad ^5P_1\;(L=1,S=2),\quad ^5F_1\;(L=3,S=2)\,\big\}.$$

### 1.2 螺旋度振幅的 $P/C$ 约束与精确 $3\times 3$ 正交矩阵 $U$
设 $\lambda = \lambda_1 - \lambda_2$。由于 $J = 1$ 要求 $|\lambda| \le 1$，两个 $|\lambda|=2$ 的组合 $(+1,-1)$ 与 $(-1,+1)$ 恒为零：$H_{+1,-1} = H_{-1,+1} = 0$。在 Jacob–Wick 约定下，$D^{*-}$（沿 $-\hat{z}$ 运动）的螺旋度极化矢量带标准相位 $(-1)^{s_2-\lambda_2} e^{-i\pi J_y}\vec{e}_1(\lambda_2) = \vec{e}_1(-\lambda_2)$，从而 $L$-$S$ 到螺旋度的精确变换矩阵元为
$$H_{\lambda_1\lambda_2} = \sum_{(L,S)} \sqrt{\frac{2L+1}{2J+1}}\,\langle L\,0;\,S\,\lambda | 1\,\lambda\rangle\,\langle 1\,\lambda_1;\,1\,-\lambda_2 | S\,\lambda\rangle\,a_{LS}.$$
直接由 Clebsch–Gordan 系数验证（见 `verify_symbolic_E.py` 第 1 节），$P$ 与 $C$ 对称性自动强制其余 7 个非零螺旋度振幅缩减为 **3 个独立复振幅**：
- **$TT$（双横向，多重度 2，$\lambda = 0$）：** $H_{+1,+1} = H_{-1,-1} \equiv H_{++}$，定义归一化振幅 $\tilde{H}_{TT} = \sqrt{2}\,H_{++}$；
- **$TL$（横纵混合，多重度 4，$\lambda = \pm 1$）：** $H_{+1,0} = H_{0,+1} = H_{-1,0} = H_{0,-1} \equiv H_{+0}$，定义 $\tilde{H}_{TL} = 2\,H_{+0}$；
- **$LL$（双纵向，多重度 1，$\lambda = 0$）：** $H_{0,0} \equiv H_{00}$，定义 $\tilde{H}_{LL} = H_{00}$。

总截面满足 $\sigma_{\rm tot} = \sigma_{TT} + \sigma_{TL} + \sigma_{LL} \propto |\tilde{H}_{TT}|^2 + |\tilde{H}_{TL}|^2 + |\tilde{H}_{LL}|^2 = |a_{^1P_1}|^2 + |a_{^5P_1}|^2 + |a_{^5F_1}|^2$，且 $(a_{^1P_1}, a_{^5P_1}, a_{^5F_1})^T \mapsto (\tilde{H}_{TT}, \tilde{H}_{TL}, \tilde{H}_{LL})^T$ 由**精确 $3\times 3$ 实正交矩阵 $U$**（$U^T U = U U^T = I_3$）给出：
$$\begin{pmatrix} \tilde{H}_{TT} \\ \tilde{H}_{TL} \\ \tilde{H}_{LL} \end{pmatrix} = U \begin{pmatrix} a_{^1P_1} \\ a_{^5P_1} \\ a_{^5F_1} \end{pmatrix}, \qquad U = \begin{pmatrix} \dfrac{\sqrt{6}}{3} & -\dfrac{\sqrt{30}}{15} & \dfrac{\sqrt{5}}{5} \\[10pt] 0 & -\dfrac{\sqrt{15}}{5} & -\dfrac{\sqrt{10}}{5} \\[10pt] -\dfrac{\sqrt{3}}{3} & -\dfrac{2\sqrt{15}}{15} & \dfrac{\sqrt{10}}{5} \end{pmatrix}.$$

各纯分波对应的螺旋度截面分数 $(f_{TT}, f_{TL}, f_{LL}) \equiv (\sigma_{TT}, \sigma_{TL}, \sigma_{LL})/\sigma_{\rm tot}$ 如下：
- **纯 $^1P_1$**：$(f_{TT}, f_{TL}, f_{LL}) = \left(\dfrac{2}{3},\, 0,\, \dfrac{1}{3}\right)$；
- **纯 $^5P_1$**：$(f_{TT}, f_{TL}, f_{LL}) = \left(\dfrac{2}{15},\, \dfrac{3}{5},\, \dfrac{4}{15}\right) \approx (0.1333,\, 0.6000,\, 0.2667)$；
- **纯 $^5F_1$**：$(f_{TT}, f_{TL}, f_{LL}) = \left(\dfrac{1}{5},\, \dfrac{2}{5},\, \dfrac{2}{5}\right) = (0.2000,\, 0.4000,\, 0.4000)$。

---

## 2. 定理 E.1：纯 $P$ 波精确代数上界（$f_{TL} \le 3/5$）与椭圆约束

**定理 E.1（纯 $P$ 波精确代数界限）：** 设 $a_{^5F_1} = 0$，而 $a_{^1P_1}$ 与 $a_{^5P_1}$ 为**任意复数**（允许任意强作用相移、任意重夸克自旋对称性破缺与任意多共振相干叠加）。参数化归一化纯 $P$ 波态为 $a_{^1P_1} = \cos\chi$、$a_{^5P_1} = \sin\chi\,e^{i\varphi}$，则：
1. **硬上界**：
   $$f_{TL} = \frac{3}{5}\sin^2\chi \le \frac{3}{5} = 0.600.$$
   因为 $U_{TL,\,^1P_1} = 0$，$^1P_1$ 与 $^5P_1$ 在 $TL$ 通道中零干涉，故任何纯 $P$ 波态均不可能突破 $f_{TL} = 3/5$。唯有当 **$a_{^5F_1} \ne 0$** 且与 $a_{^5P_1}$ 相长干涉时，方可进入 $f_{TL} > 3/5$ 区域；当 $(a_{^1P_1}, a_{^5P_1}, a_{^5F_1}) = (0, \sqrt{3/5}, \sqrt{2/5})$ 时达到极大值 $(f_{TT}, f_{TL}, f_{LL}) = (0, 1, 0)$。
2. **精确代数椭圆**：$(f_{TT}, f_{TL})$ 严格位于二维椭圆区域内（边界对应实干涉 $\cos\varphi = \pm 1$）：
   $$\left(f_{TT} - \frac{2}{3} + \frac{8}{9} f_{TL}\right)^2 = \frac{16}{27} f_{TL}\left(1 - \frac{5}{3} f_{TL}\right)\cos^2\varphi \le \frac{16}{27} f_{TL}\left(1 - \frac{5}{3} f_{TL}\right), \qquad f_{LL} = 1 - f_{TL} - f_{TT}.$$
   该椭圆内精确极值为 $f_{TT} \in [0, 4/5]$（极大点 $4/5$ 恰为 $^3D_1$ 纯 $P$ 波点，极小点 $0$ 恰为 $\psi_{11}$ 点），$f_{LL} \in [0, 3/5]$。
3. **产生极角不对称度推论**：由第 5 节的角分布公式 $\frac{d\sigma}{d\cos\Theta} \propto 1 + \alpha_{D^*D^*}\cos^2\Theta$，
   $$\alpha_{D^*D^*} = \frac{f_{TL} - 2(f_{TT} + f_{LL})}{f_{TL} + 2(f_{TT} + f_{LL})} = \frac{3 f_{TL} - 2}{2 - f_{TL}} \in [-1, +1].$$
   由于 $d\alpha/df_{TL} = 4/(2-f_{TL})^2 > 0$，**任意纯 $P$ 波态必然满足 $\alpha_{D^*D^*} \le -1/7 \approx -0.1429$**（特例：纯 $^1P_1$ 得 $\alpha = -1$，纯 $^5P_1$ 得 $\alpha = -1/7$，与 Voloshin `arXiv:1201.1222` Eq. (10) 完全一致）。

---

## 3. 相对论电磁形状因子 $(G_C, G_M, G_Q)$ 与 Grozin–Neubert 极限

自旋-$1$ 粒子对最一般的洛伦兹协变、$P/C$ 守恒且流守恒（$q_\mu J^\mu = 0$）电磁跃迁流为（Arnold–Carlson–Gross 1980; Brodsky–Hiller, PRD 46, 2141 (1992)）：
$$J^\mu(\epsilon_1^*, \epsilon_2^*) = -G_1(s)(\epsilon_1^*\cdot\epsilon_2^*)(p_1 - p_2)^\mu - G_2(s)\big[(\epsilon_1^*\cdot q)\epsilon_2^{*\mu} - (\epsilon_2^*\cdot q)\epsilon_1^{*\mu}\big] + \frac{G_3(s)}{2m_{D^*}^2}(\epsilon_1^*\cdot q)(\epsilon_2^*\cdot q)(p_1 - p_2)^\mu.$$
定义类时区域（$\eta_{\rm spacelike} = -\tau$）的 Sachs 电荷、磁偶极、电四极形状因子：
$$G_M(s) = G_2(s), \qquad G_Q(s) = G_1(s) - G_2(s) + (1 - \tau) G_3(s), \qquad G_C(s) = G_1(s) - \frac{2}{3}\tau\,G_Q(s).$$
在质心系螺旋度基下直接收缩空间流与虚光子极化矢量（见 `verify_symbolic_E.py` 第 3 节），得到**精确关系**：
$$\frac{H_{++}}{2p} = -\left(G_C + \frac{2}{3}\tau\,G_Q\right), \qquad \frac{H_{+0}}{2p} = -\sqrt{\tau}\,G_M, \qquad \frac{H_{00}}{2p} = -\left(G_C - \frac{4}{3}\tau\,G_Q\right).$$
总 Born 截面严格对角化为三个多极形状因子的非相干和：
$$\sigma_{\rm Born}(s) = \frac{\pi\alpha_{\rm em}^2 \beta^3}{3s}\left(2\left|G_C + \frac{2}{3}\tau G_Q\right|^2 + 4\tau|G_M|^2 + \left|G_C - \frac{4}{3}\tau G_Q\right|^2\right) = \frac{\pi\alpha_{\rm em}^2 \beta^3}{s}\left(|G_C|^2 + \frac{4}{3}\tau|G_M|^2 + \frac{8}{9}\tau^2|G_Q|^2\right).$$
**重夸克流（Grozin–Neubert, PRD 55, 272 (1997)）极限**：当电磁流仅耦合重粲夸克（$g_{D^*} = 1$、零电四极矩，即 $G_C = G_M = 1,\,G_Q = 0$）时：
$$(f_{TT}, f_{TL}, f_{LL})_{\rm GN}(\tau) = \left(\frac{2}{3 + 4\tau},\; \frac{4\tau}{3 + 4\tau},\; \frac{1}{3 + 4\tau}\right), \qquad \frac{a_{^5F_1}}{2p} = \frac{2\sqrt{10}}{5}(\sqrt{\tau} - 1) = \mathcal{O}(p^2).$$
该式自动统一了两端极限：
- 阈值极限 $\tau \to 1$：$a_{^5F_1} \to 0$，精确回到非相对论 HQSS $^3S_1$ 的 $(2/7, 4/7, 1/7)$；
- 高能极限 $\tau \gg 1$：$f_{TL} \to 1$，解释 Belle 在 $\sqrt{s} \gtrsim 4.5~\mathrm{GeV}$ 观测到的 $TL$ 主导趋势。但需特别指出，在 $\sqrt{s} = 4.235~\mathrm{GeV}$ 处 $\tau = 1.1095$，Grozin–Neubert 仅给出 $f_{TL} = 0.5967$（仍低于 $0.600$！），远低于 Belle 在 $4.235~\mathrm{GeV}$ 测得的 $0.835$ 以及 $4.35$–$4.60~\mathrm{GeV}$ 区间持续高于 $0.72$ 的实测值。

---

## 4. 定理 E.2：精确重夸克自旋对称性（HQSS）的 Wigner 9j/6j 选择定则

在重夸克极限下，重夸克偶素自旋 $S_H \in \{0, 1\}$ 与轻自由度总角动量 $J_L$（由轻夸克对自旋 $S_q$ 与相对轨道角动量 $L$ 耦合而成）分别守恒。对于 $J^{PC} = 1^{--}$、$L$ 为奇数，电荷共轭 $C = (-1)^{S_H + S_q + L} = -1$ 要求 $S_H = S_q$。

在 $P$ 波（$L = 1$）中存在 4 个正交 HQSS 本征态（Voloshin, PRD 85, 034024 (2012), `arXiv:1201.1222`）：
$$\psi_{10} = 1^{--}_H \otimes 0^{++}_L\;(^3S_1\;c\bar{c}), \quad \psi_{11} = 1^{--}_H \otimes 1^{++}_L, \quad \psi_{12} = 1^{--}_H \otimes 2^{++}_L\;(^3D_1\;c\bar{c}), \quad \psi_{01} = 0^{-+}_H \otimes 1^{+-}_L\;(\text{自旋单态 }c\bar{c}g\text{ 混杂态}).$$
通过精确 Wigner $9j$ 与 $6j$ 重耦合系数（`verify_symbolic_E.py` 第 4 节完全验证）：
$$\langle (j_1 j_2) S;\, L;\, J=1 \mid S_H;\, (S_q L) J_L;\, J=1 \rangle = (-1)^{S_H + S_q + L + 1}\sqrt{(2j_1+1)(2j_2+1)(2S_H+1)(2S_q+1)(2S+1)(2J_L+1)}\begin{Bmatrix} \frac{1}{2} & \frac{1}{2} & j_1 \\ \frac{1}{2} & \frac{1}{2} & j_2 \\ S_H & S_q & S \end{Bmatrix}\begin{Bmatrix} S_H & S_q & S \\ L & 1 & J_L \end{Bmatrix},$$
导出**定理 E.2（精确 HQSS 分波与螺旋度选择定则）**：
1. **$\psi_{10}$（纯 $^3S_1$ 传统粲偶素，$1^{--}_H \otimes 0^{++}_L$）**：$L=3,\,S_q=1$ 无法耦合出 $J_L = 0$，故严格禁戒 $^5F_1$（$a_{^5F_1} \equiv 0$）；$P$ 波比例严格锁定为 $a_{^1P_1} : a_{^5P_1} = 1 : -2\sqrt{5}$（Li & Voloshin `1307.1072` Eq. (4)），七个允许螺旋度振幅全相等，给出
   $$(f_{TT}, f_{TL}, f_{LL})_{^3S_1} = \left(\frac{2}{7},\, \frac{4}{7},\, \frac{1}{7}\right) \approx (0.2857,\, 0.5714,\, 0.1429), \qquad \alpha = -\frac{1}{5}.$$
2. **$\psi_{12}$（纯 $^3D_1$ 传统粲偶素，$1^{--}_H \otimes 2^{++}_L$，如 $\psi(4160)$ 的 $2^3D_1$ 基准）**：$L=3,\,S_q=1$ 可以耦合出 $J_L = 2^{++}$（重耦合系数精确为 $1$），因此 **HQSS 允许 $^3D_1$ 具有自由复振幅 $a_{^5F_1}$**，而其 $P$ 波部分严格锁定为 $a_{^1P_1} : a_{^5P_1} = -\sqrt{5} : 1$。将该一般态 $c_P(-\sqrt{5}, 1, 0)^T/\sqrt{6} + c_F(0, 0, 1)^T$ 代入正交矩阵 $U$，得到一个**出人意料的精确恒等式**：
   $$\tilde{H}_{TL} = -\frac{c_P + 2 c_F}{\sqrt{10}} = -\tilde{H}_{LL} \implies f_{TL} \equiv f_{LL} = \frac{1 - f_{TT}}{2} \le \frac{1}{2} = 0.500\quad (\forall\, c_P, c_F \in \mathbb{C})!$$
   即使允许任意强度的复 $^5F_1$ 分波，纯 HQSS $^3D_1$ 态的 $f_{TL}$ 仍恒等于 $f_{LL}$ 且不可能超过 $0.5$（纯 $P$ 波极限下为 $(4/5, 1/10, 1/10)$）。
3. **$\psi_{11}$（$1^{--}_H \otimes 1^{++}_L$）**：$a_{^5F_1} \equiv 0$，$a_{^1P_1} : a_{^5P_1} = 1 : +\sqrt{5} \implies (f_{TT}, f_{TL}, f_{LL}) = \left(0,\, \dfrac{1}{2},\, \dfrac{1}{2}\right)$。
4. **$\psi_{01}$（$0^{-+}_H \otimes 1^{+-}_L$，HQSS 极限下自旋单态 $c\bar{c}g$ 混杂态 / $S_H=0$ 强子粲偶素）**：$a_{^5P_1} = a_{^5F_1} \equiv 0$，**严格退化为纯 $^1P_1$ 态**：
   $$(f_{TT}, f_{TL}, f_{LL})_{\psi_{01}} = \left(\frac{2}{3},\, 0,\, \frac{1}{3}\right), \qquad \alpha = -1.$$
5. **$S$ 波 $D_1(2420)\bar{D}$ 强子分子态（$Y(4230)$ 分子图像）**：由 Li & Voloshin `1307.1072` Eq. (2)，
   $$|D_1\bar{D} - \bar{D}_1 D\rangle_{S} = \frac{1}{2\sqrt{2}}\psi_{11} + \frac{\sqrt{5}}{2\sqrt{2}}\psi_{12} + \frac{1}{2}\psi_{01},$$
   其 $\psi_{10}$ 权重为零，而在 $\psi_{12}$（$J_L = 2^{++}$）上的概率高达 $5/8$。通过单 $\pi$ 交换（$D_1 \to D^*\pi$ 为 $D$ 波、$\bar{D}\pi \to \bar{D}^*$ 为 $P$ 波）或与传统 $^3S_1$ 粲偶素道耦合干涉时，三个分波 $(^1P_1, ^5P_1, ^5F_1)$ 全部对称性允许，从而可以突破纯 $P$ 波界限 $f_{TL} = 3/5$。同理，传统 $S$-$D$ 混合粲偶素（同时含 $\psi_{10}$ 与 $\psi_{12}$）或紧致四夸克态亦可同时激发 $^5P_1$ 与 $^5F_1$ 从而进入 $f_{TL} > 3/5$ 区域——因此**超出纯 $P$ 波界限本身确立了非零 $^5F_1$ 贡献与多结构/HQSS 破缺干涉，但不能单独区分分子态、$S$-$D$ 混合粲偶素或四夸克态**。

---

## 5. 定理 E.3：$9\times 9$ 角度条件化自旋密度矩阵、相位消除与闭式负性 $\mathcal{N}(\pi/2)$

在标准 Jacob–Wick 螺旋度标架（$\hat{z} = \hat{p}_{D^{*+}}$，$\hat{y} = (\hat{p}_{e^-}\times\hat{p}_{D^{*+}})/\sin\Theta$，$\hat{x} = \hat{y}\times\hat{z}$，其中产生极角 $\Theta = \angle(\hat{p}_{e^-}, \hat{p}_{D^{*+}})$、束流方向 $\hat{k}_{e^-} = (-\sin\Theta, 0, \cos\Theta)$）中，超相对论非极化 $e^+e^-$ 湮灭仅产生沿束流轴等权非相干的 $M = \pm 1$ 横向虚光子，故归一化 $9\times 9$ 自旋密度矩阵 $\rho(\Theta)$ 具有**严格不超过 2 的秩**：
$$\rho(\Theta) = \frac{|\Psi_+(\Theta)\rangle\langle\Psi_+(\Theta)| + |\Psi_-(\Theta)\rangle\langle\Psi_-(\Theta)|}{\langle\Psi_+|\Psi_+\rangle + \langle\Psi_-|\Psi_-\rangle} = \frac{|\chi_\perp\rangle\langle\chi_\perp| + |\chi_\parallel(\Theta)\rangle\langle\chi_\parallel(\Theta)|}{I(\Theta)}.$$
利用 $H_{++} = a e^{i\delta_2}$、$H_{+0} = b e^{i\delta_1}$、$H_{00} = c$（$a = \sqrt{f_{TT}/2},\; b = \sqrt{f_{TL}/4},\; c = \sqrt{f_{LL}}$，已扣除整体相位），两个严格正交的未归一化本征态（$\langle\chi_\perp|\chi_\parallel(\Theta)\rangle \equiv 0$）为：
$$|\chi_\perp\rangle = \frac{H_{+0}}{\sqrt{2}}\big(|+1,0\rangle + |0,-1\rangle + |0,+1\rangle + |-1,0\rangle\big),$$
$$|\chi_\parallel(\Theta)\rangle = \frac{\cos\Theta}{\sqrt{2}}H_{+0}\big(|+1,0\rangle + |0,-1\rangle - |0,+1\rangle - |-1,0\rangle\big) - \sin\Theta\big(H_{++}|+1,+1\rangle + H_{00}|0,0\rangle + H_{++}|-1,-1\rangle\big).$$
归一化因子给出精确极角分布：
$$I(\Theta) = \langle\chi_\perp|\chi_\perp\rangle + \langle\chi_\parallel(\Theta)|\chi_\parallel(\Theta)\rangle = \left(f_{TT} + f_{LL} + \frac{1}{2}f_{TL}\right)\left(1 + \alpha_{D^*D^*}\cos^2\Theta\right).$$

### 5.1 局域幺正规范约化定理（一般 $\Theta$）与 $\Theta = \pi/2$ 完全相位盲区定理
**定理 E.3（局域幺正相位约化与 $\Theta=\pi/2$ 闭式负性）：**
1. **一般极角 $\Theta \in (0, \pi)$ 的单相位约化**：施加对角局域幺正变换 $U_A = U_B = \mathrm{diag}(e^{-i\delta_1}, 1, e^{-i\delta_1})$，直接验证（`verify_symbolic_E.py` 第 5 节）
   $$(U_A \otimes U_B)\,\rho(\Theta; \delta_1, \delta_2)\,(U_A \otimes U_B)^\dagger = \rho(\Theta;\, 0,\, \Delta_\star), \qquad \Delta_\star \equiv \delta_2 - 2\delta_1 = \arg\!\left(\frac{H_{++} H_{00}}{H_{+0}^2}\right).$$
   进一步，复共轭 $\rho(\Theta; 0, -\Delta_\star) = \rho^*(\Theta; 0, \Delta_\star) = \rho^T(\Theta; 0, \Delta_\star)$ 保持所有纠缠与 Bell 非局域性标量不变。因此**任意极角 $\Theta$ 下的全部局域幺正 QI 不变量（$\mathcal{N}, E_N, I_3^{\max}, \mathrm{Tr}\rho^2$）仅依赖于单一规范不变量 $|\Delta_\star| \in [0, \pi]$**。
2. **垂直方向 $\Theta = \pi/2$ 的局域幺正相位消除**：当 $\Theta = \pi/2$ 时，$\cos\Theta = 0$，密度矩阵本身已严格不依赖 $\delta_1$（$e^{i\delta_1}$ 仅为 $|\chi_\perp\rangle$ 的全局相位），进一步施加 $U_A = U_B = \mathrm{diag}(e^{-i\delta_2/2}, 1, e^{-i\delta_2/2})$ 可消去 $\delta_2$：
   $$(U_A \otimes U_B)\,\rho(\pi/2; \delta_1, \delta_2)\,(U_A \otimes U_B)^\dagger = \rho(\pi/2;\, 0,\, 0).$$
   因此 **$\Theta = \pi/2$ 处的全部局域幺正（LU）不变量（$\mathcal{N}, E_N, I_3^{\max}, \mathrm{Tr}\,\rho^2$）严格相位无关**，是 $(f_{TT}, f_{TL}, f_{LL})$ 的确定性函数。**特别注意**：由于对角相移门 $\mathrm{diag}(e^{-i\delta_2/2}, 1, e^{-i\delta_2/2})$ 不是 qutrit Clifford 门，依赖计算基的 Weyl–Heisenberg 诊断量 $M_2$ 在 $\Theta=\pi/2$ 处虽不依赖 $\delta_1$，但仍随 $\delta_2\in[0,\pi]$ 变化（例如 Jacob–Wick 基下纯 $^1P_1$ 态对应 $\delta_2=\pi$，其 $M_2=\ln(81/49)\approx 0.5026$，而 $\delta_2=0$ 时为 $0$）。
3. **$\Theta = \pi/2$ 精确闭式负性公式**：部分转置 $I_{90}\rho^{T_A}(\pi/2)$（其中 $I_{90} = 2a^2 + 2b^2 + c^2 = 1 - \frac{1}{2}f_{TL}$）的特征多项式在 SymPy 中完全因式分解为线性因子与单个二次因子：
   $$\det\!\left(I_{90}\rho^{T_A}(\pi/2) - \lambda I_9\right) = (\lambda - a^2)^2(\lambda + a^2)(\lambda - ac)(\lambda + ac)(\lambda + ac - b^2)(\lambda - ac - b^2)\big[\lambda^2 - (a^2 + c^2)\lambda + a^2 c^2 - b^4\big].$$
   负本征值（$\lambda_3 = b^2 - ac < 0$ 与二次项负根 $\lambda_4 < 0$ 严格互斥）直接给出**无任何近似的闭式负性**：
   $$\mathcal{N}(\pi/2) = \frac{1}{2a^2 + 2b^2 + c^2}\begin{cases} a^2 + 2ac - b^2, & ac \ge b^2, \\[8pt] a^2 + ac + \dfrac{\sqrt{(a^2 - c^2)^2 + 4b^4} - (a^2 + c^2)}{2}, & b^2 > ac. \end{cases}$$
   重要特例：
   - **纯 $^1P_1$（$c\bar{c}g$ 混杂态 $\psi_{01}$）**：$b=0,\,a=c=1/\sqrt{3} \implies \rho(\Theta)$ 在**所有** $\Theta \in (0,\pi)$ 上均为最大纠缠纯 qutrit Bell 态 $\frac{1}{\sqrt{3}}(|+1,+1\rangle - |0,0\rangle + |-1,-1\rangle)$（$\delta_2=\pi$），故 $\mathcal{N} \equiv 1$，$I_3^{\max} = \frac{4(3+2\sqrt{3})}{9} \approx 2.8729$（而 Jacob–Wick 基下 $M_2(\delta_2=\pi) = \ln(81/49)\approx 0.5026$）；
   - **HQSS $^3S_1$**：$a=b=c=1/\sqrt{7} \implies \mathcal{N}(\pi/2) = 2/5 = 0.4000$，$I_3^{\max}(\pi/2) = 2.1856$；
   - **纯 $TL$（$f_{TL}=1$）**：$a=c=0 \implies \rho(\pi/2) = |\hat{\chi}_\perp\rangle\langle\hat{\chi}_\perp|$ 是嵌入 $3\otimes 3$ 中的最大纠缠两量子比特态，故 $\mathcal{N}(\pi/2) = 1/2$，$I_3^{\max}(\pi/2) = 2.2962$；
   - **可分性条件**：$\mathcal{N}(\pi/2) = 0 \iff a = b = 0 \iff f_{LL} = 1$（纯乘积态 $|0,0\rangle$）；其余一切 $(f_{TT}, f_{TL}, f_{LL})$ 在 $\Theta = \pi/2$ 处均严格纠缠。

---

## 6. 定理 E.4：精确笛卡尔五角双衰变分布 $W(\Theta, \theta_1, \phi_1, \theta_2, \phi_2)$ 与相位恢复方案

对于双侧强衰变 $D^{*+} \to D^0\pi^+$ 与 $D^{*-} \to \bar{D}^0\pi^-$，采用共享全局横向坐标轴 $(\hat{x}, \hat{y})$（$\hat{z}=\hat{p}_{D^{*+}}$，$\hat{y}=(\hat{p}_{e^-}\times\hat{p}_{D^{*+}})/\sin\Theta$）并在各自母介子静止系中定义与母介子运动方向夹角为螺旋度极角（$\theta_1 = \angle(\hat{n}_1, +\hat{z})$、$\theta_2 = \angle(\hat{n}_2, -\hat{z})$，与 Belle 定义完全一致；$\phi_1 - \phi_2$ 为两衰变平面的精确有符号二面角）：
$$\hat{n}_1 = (\sin\theta_1\cos\phi_1,\; \sin\theta_1\sin\phi_1,\; \cos\theta_1), \qquad \hat{n}_2 = (\sin\theta_2\cos\phi_2,\; \sin\theta_2\sin\phi_2,\; -\cos\theta_2).$$
以直接笛卡尔收缩 $(\vec{e}_1(\lambda_1)\cdot\hat{n}_1)(\vec{e}_2^{\rm JW}(\lambda_2)\cdot\hat{n}_2)$ 代入两个正交线极化振幅，得到（并已在 HQSS $^3S_1$ 点与 Li & Voloshin PRD 88, 034012 Eq. (5) 的直接张量形式 $j_i p_j(n_{1i}n_{2j}+n_{1j}n_{2i}-\delta_{ij}\hat{n}_1\cdot\hat{n}_2)$ 逐项等号核验，见 `verify_symbolic_E.py` 第 6 节）：
$$A_\perp = i\,H_{+0}\,\big(\sin\theta_1\sin\phi_1\cos\theta_2 - \sin\theta_2\sin\phi_2\cos\theta_1\big),$$
$$A_\parallel = \cos\Theta\,H_{+0}\,\big(\sin\theta_1\cos\phi_1\cos\theta_2 - \sin\theta_2\cos\phi_2\cos\theta_1\big) + \sin\Theta\,H_{++}\,\big(\sin\theta_1\sin\theta_2\cos(\phi_1 - \phi_2)\big) + \sin\Theta\,H_{00}\,\big(\cos\theta_1\cos\theta_2\big).$$
完整五角角分布为 $W(\Theta, \theta_1, \phi_1, \theta_2, \phi_2) = |A_\perp|^2 + |A_\parallel|^2$，满足以下精确性质（**定理 E.4**）：

1. **Belle 积分角分布的相位盲区**：对 $(\Theta, \phi_1, \phi_2)$ 积分后精确还原 Belle PRD 97, 012002 Eq. (8)（$c_k \equiv \cos\theta_k$）：
   $$\int_0^\pi \sin\Theta\,d\Theta \int_0^{2\pi}\frac{d\phi_1}{2\pi}\int_0^{2\pi}\frac{d\phi_2}{2\pi}\,W = \frac{2}{3}a^2(1-c_1^2)(1-c_2^2) + \frac{4}{3}b^2\big[(1-c_1^2)c_2^2 + c_1^2(1-c_2^2)\big] + \frac{4}{3}c^2 c_1^2 c_2^2,$$
   其中 $\partial/\partial\delta_1 \equiv \partial/\partial\delta_2 \equiv 0$，因此 Belle 现有数据对两个相对相位完全盲目。
2. **强衰变宇称守恒导致所有 $\sin\delta_i$ 恒零**：由于 $A_\parallel$ 中三个角函数系数全为实数，而 $A_\perp$ 仅含 $H_{+0}$，故 $W(\Theta, \theta_1, \phi_1, \theta_2, \phi_2)$ 严格满足 $W(-\delta_1, -\delta_2) \equiv W(\delta_1, \delta_2)$——强衰变 $D^* \to D\pi$ 仅能探测秩-$2$ 张量极化而对 $T$-奇矢量极化 $\langle S_y\rangle \propto \sin\delta_i$ 不可见。
3. **三个非奇异极角—方位角矩唯一确定全部三个相位余弦与 $|\Delta_\star|$**：定义五角相空间积分 $M[g] \equiv \frac{1}{4\pi^2}\int d\cos\Theta\,d\cos\theta_1\,d\cos\theta_2\,d\phi_1\,d\phi_2\,W\,g$（总积分 $I_{\rm tot} = \frac{16}{27}(2a^2 + 4b^2 + c^2)$），精确解析积分给出：
   $$\begin{aligned}
   M_1 &\equiv M\big[\sin 2\theta_1\,\sin 2\theta_2\,\cos(\phi_1 - \phi_2)\big] = \frac{256}{675}\big(a c \cos\delta_2 - b^2\big), \\
   M_2 &\equiv M\big[\sin 2\Theta\,\sin 2\theta_1\,\cos\phi_1\big] = \frac{128}{675}\,b\,\big(c\cos\delta_1 - a\cos(\delta_2 - \delta_1)\big), \\
   M_3 &\equiv M\big[\sin 2\Theta\,\sin^2\theta_1\,\sin 2\theta_2\,\cos\phi_1\cos(\phi_1 - \phi_2)\big] = \frac{128}{3375}\,b\,\big(4a\cos(\delta_2 - \delta_1) - c\cos\delta_1\big).
   \end{aligned}$$
   线性方程组 $(M_2, M_3)$ 的行列式为 $4 - 1 = 3 \ne 0$，**精确显式反演**为：
   $$a c\cos\delta_2 = \frac{675}{256} M_1 + b^2, \qquad b c\cos\delta_1 = \frac{675}{384}(4 M_2 + 5 M_3), \qquad a b\cos(\delta_2 - \delta_1) = \frac{675}{384}(M_2 + 5 M_3).$$
   注意 $M_1$ 对 $\Theta$ 全积分仍非零，而 $M_2$ 仅需单标记 $D^{*+}$ 即可测量！三者联合给出 $(\cos\delta_1, \cos\delta_2, \cos(\delta_2 - \delta_1))$，由 $\sin\delta_1\sin\delta_2 = \cos(\delta_2 - \delta_1) - \cos\delta_1\cos\delta_2$ 唯一确定相对符号 $\mathrm{sgn}(\sin\delta_1\sin\delta_2)$，进而**唯一确定 $|\Delta_\star| = |\delta_2 - 2\delta_1| \in [0, \pi]$**。结合定理 E.3，未来 BESIII / Belle II 测量完整五角矩 $(M_1, M_2, M_3)$ 即可**在不依赖弱衰变或宇称破坏的情况下，完整、无歧义地重建任意产生角 $\Theta$ 上的两 qutrit 纠缠 $\mathcal{N}(\Theta)$ 与 CGLMP Bell 违背 $I_3^{\max}(\Theta)$**！
