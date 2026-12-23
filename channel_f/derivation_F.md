# 通道 F 解析推导：自旋-2 全粲四夸克 $X(6600)/X(6900)/X(7100)\to J/\psi J/\psi, J/\psi\psi(2S)$ 与张量胶球 $f_2(2340)\to\phi\phi$ 的 $3\otimes 3$ 双三态层析与量子信息结构

**范围**：PHYS-2026-001 — 通道 F  
**基准衰变道**：
- 全同矢量介子道（4 独立复螺旋度振幅）：$X(2^{++})\to J/\psi(\mu^+\mu^-)\,J/\psi(\mu^+\mu^-)$（CMS `2506.07944` / `2306.07164` / `2602.02252`）
- 非全同矢量介子道（5 独立复螺旋度振幅）：$X(2^{++})\to J/\psi(\mu^+\mu^-)\,\psi(2S)(\mu^+\mu^-)$（CMS `2602.02252`）
- 洁净 $4\pi$ 双赝标量分析器对照道：$f_2(2340)(2^{++})\to \phi(K^+K^-)\,\phi(K^+K^-)$（BESIII `1602.01523`）

**原始数据表**：[`literature/data_F.json`](../literature/data_F.json)  
**符号验证脚本**：[`channel_f/verify_symbolic_F.py`](verify_symbolic_F.py)（全部定理经 SymPy 第一性原理严格断言通过）  
**数值分析与共享 QI 核心**：[`channel_f/run_channel_f.py`](run_channel_f.py)，[`common/qi_observables.py`](../common/qi_observables.py)

---

## 1. 物理基准与运动学参数

采用 [`literature/data_F.json`](../literature/data_F.json) 中原始文献逐字摘录的 PDG 2024/2025 与实验参数：
- $m_{J/\psi} = 3096.900 \pm 0.006\text{ MeV}$（$2 m_{J/\psi} = 6193.80\text{ MeV}$，CMS 约束值 $3096.9\text{ MeV}$）；
- $m_{\psi(2S)} = 3686.097 \pm 0.011\text{ MeV}$（阈值 $m_{J/\psi} + m_{\psi(2S)} = 6783.00\text{ MeV}$）；
- $m_\phi = 1019.460 \pm 0.016\text{ MeV}$（阈值 $2 m_\phi = 2038.92\text{ MeV}$）。

对任意在壳二体衰变 $X(M) \to V_1(m_1) V_2(m_2)$（$M > m_1 + m_2$），母态静止系中的动量、相对论洛伦兹因子、速度及无量纲推进因子为：
$$E_{1,2} = \frac{M^2 \pm (m_1^2 - m_2^2)}{2 M}, \qquad p = \sqrt{E_1^2 - m_1^2}, \qquad \kappa \equiv \frac{q_1\cdot q_2}{m_1 m_2} = \frac{M^2 - m_1^2 - m_2^2}{2 m_1 m_2}.$$
在等质量情形（$m_1 = m_2 = m_V$）下，$\beta = \sqrt{1 - 4m_V^2/M^2}$，$\gamma = M/(2m_V) = (1-\beta^2)^{-1/2}$，且 $\kappa = 2\gamma^2 - 1 = (1+\beta^2)/(1-\beta^2)$。

| 衰变基准 | 来源 | 质量 $M$ (MeV) | 阈值 (MeV) | 质心动量 $p$ (MeV) | $\beta$ | $\gamma$ | $\kappa$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $X(6600)\to J/\psi J/\psi$ | CMS `2602.02252` | $6593^{+15}_{-14}\pm 25$ | $6193.8$ | $1129.7$ | $0.3427$ | $1.0645$ | $1.2661$ |
| $X(6900)\to J/\psi J/\psi$ | CMS `2602.02252` | $6847\pm 10\pm 15$ | $6193.8$ | $1459.3$ | $0.4263$ | $1.1055$ | $1.4441$ |
| $X(6900)$ 参考点 | CMS `2506.07944` | $6900$ | $6193.8$ | $1520.4$ | $0.4407$ | $1.1140$ | $1.4821$ |
| $X(7100)\to J/\psi J/\psi$ | CMS `2602.02252` | $7173^{+9}_{-10}\pm 13$ | $6193.8$ | $1808.9$ | $0.5044$ | $1.1581$ | $1.6824$ |
| $X(6900)\to J/\psi\psi(2S)$ | CMS `2602.02252` | $6876^{+46+111}_{-29-112}$ | $6783.0$ | $561.5$ | $0.1633^*$ | $1.0137^*$ | $1.0556$ |
| $X(7100)\to J/\psi\psi(2S)$ | CMS `2602.02252` | $7169^{+26+80}_{-52-72}$ | $6783.0$ | $1156.4$ | $0.3226^*$ | $1.0569^*$ | $1.2359$ |
| $f_2(2340)\to \phi\phi$ | BESIII `1602.01523` | $2339$（固定） | $2038.9$ | $573.1$ | $0.4900$ | $1.1472$ | $1.6320$ |

（注：非等质量道中 $\beta^* \equiv 2p/M$，$\gamma^* \equiv M/(m_1+m_2)$。特别值得注意的是，$f_2(2340)\to\phi\phi$ 的末态速度 $\beta = 0.4900$ 与 $X(7100)\to J/\psi J/\psi$ 的 $\beta = 0.5044$ 几乎完全一致，因此两者的相对论效应量级相当，构成了检验双轻子 vs 双赝标量角分析器差异的理想对照。）

---

## 2. 螺旋度对称性、玻色选择定则与精确 $L$-$S$ 分波正交变换

对于 $J^{PC} = 2^{++}$ 共振态衰变至两个 $1^{--}$ 矢量介子（$s_1 = s_2 = 1$，$P_1 = P_2 = -1$），在 Jacob–Wick 螺旋度基下：

1. **宇称守恒**：
   $$A_{-\lambda_1, -\lambda_2} = \eta_P\, A_{\lambda_1, \lambda_2}, \qquad \eta_P \equiv P_X P_1 P_2 (-1)^{J - s_1 - s_2} = (+1)(-1)(-1)(-1)^{2-1-1} = +1.$$
   由此将 9 个一般复螺旋度振幅约化为 5 个独立复振幅：
   $$A_{00},\qquad A_{++} = A_{--},\qquad A_{+0} = A_{-0},\qquad A_{0+} = A_{0-},\qquad A_{+-} = A_{-+}.$$
   这恰对应非全同道 $2^{++} \to J/\psi\,\psi(2S)$ 的 5 个宇称允许 $L$-$S$ 分波（$(-1)^L = P_X P_1 P_2 = +1 \implies L \in \{0,2,4\}$）：
   $$(L, S) \in \left\{{}^5S_2,\ {}^1D_2,\ {}^3D_2,\ {}^5D_2,\ {}^5G_2\right\}.$$

2. **全同玻色子对称性（$J/\psi J/\psi$ 与 $\phi\phi$）**：
   $$A_{\lambda_2, \lambda_1} = (-1)^J A_{\lambda_1, \lambda_2} = +A_{\lambda_1, \lambda_2} \implies A_{+0} = A_{0+} = A_{-0} = A_{0-}.$$
   由于交换对称性对 $L$-$S$ 分波施加因子 $(-1)^{L+S}$，$L+S=3$ 的 **${}^3D_2$ 分波对全同玻色子严格禁戒**。全同道仅余 **4 个独立复螺旋度振幅** $(A_{00}, A_{++}, A_{+0}, A_{+-})$，归一化条件为：
   $$\mathcal{N}_2 \equiv \sum_{\lambda_1,\lambda_2} |A_{\lambda_1\lambda_2}|^2 = |A_{00}|^2 + 2|A_{++}|^2 + 4|A_{+0}|^2 + 2|A_{+-}|^2.$$

3. **精确 $L$-$S \leftrightarrow$ 螺旋度正交变换**（[`verify_symbolic_F.py`](verify_symbolic_F.py) 精确符号验证）：
   利用 Jacob–Wick 耦合系数 $M_{(\lambda_1\lambda_2),(LS)} = \sqrt{\frac{2L+1}{5}}\langle L 0; S \lambda | 2 \lambda\rangle \langle 1 \lambda_1; 1 (-\lambda_2) | S \lambda\rangle$（$\lambda \equiv \lambda_1 - \lambda_2$）：
   - 对非全同道 $J/\psi\,\psi(2S)$，定义归一化矢量 $\vec{h}_{\rm nonid} = (A_{00},\ \sqrt{2}A_{++},\ \sqrt{2}A_{+0},\ \sqrt{2}A_{0+},\ \sqrt{2}A_{+-})^T$，则 $\vec{h}_{\rm nonid} = U_{\rm nonid}\,(a_{{}^5S_2}, a_{{}^1D_2}, a_{{}^3D_2}, a_{{}^5D_2}, a_{{}^5G_2})^T$，其中 $U_{\rm nonid}^T U_{\rm nonid} = I_5$：
     $$U_{\rm nonid} = \begin{pmatrix}
     \frac{\sqrt{30}}{15} & -\frac{\sqrt{3}}{3} & 0 & -\frac{2\sqrt{21}}{21} & \frac{2\sqrt{105}}{35} \\[4pt]
     \frac{\sqrt{15}}{15} & \frac{\sqrt{6}}{3} & 0 & -\frac{\sqrt{42}}{21} & \frac{\sqrt{210}}{35} \\[4pt]
     \frac{\sqrt{5}}{5} & 0 & -\frac{\sqrt{2}}{2} & -\frac{\sqrt{14}}{14} & -\frac{2\sqrt{70}}{35} \\[4pt]
     \frac{\sqrt{5}}{5} & 0 & +\frac{\sqrt{2}}{2} & -\frac{\sqrt{14}}{14} & -\frac{2\sqrt{70}}{35} \\[4pt]
     \frac{\sqrt{10}}{5} & 0 & 0 & \frac{2\sqrt{7}}{7} & \frac{\sqrt{35}}{35}
     \end{pmatrix}.$$
     显然 **${}^3D_2$ 唯一耦合至反对称组合 $(A_{0+} - A_{+0})/\sqrt{2}$**，其余三个螺旋度分量不含任何 ${}^3D_2$ 贡献。
   - 对全同道 $J/\psi J/\psi$ 与 $\phi\phi$，定义 $\vec{h}_{\rm id} = (A_{00},\ \sqrt{2}A_{++},\ 2A_{+0},\ \sqrt{2}A_{+-})^T = U_{\rm id}\,(a_{{}^5S_2}, a_{{}^1D_2}, a_{{}^5D_2}, a_{{}^5G_2})^T$，满足 $U_{\rm id}^T U_{\rm id} = I_4$：
     $$U_{\rm id} = \begin{pmatrix}
     \frac{\sqrt{30}}{15} & -\frac{\sqrt{3}}{3} & -\frac{2\sqrt{21}}{21} & \frac{2\sqrt{105}}{35} \\[4pt]
     \frac{\sqrt{15}}{15} & \frac{\sqrt{6}}{3} & -\frac{\sqrt{42}}{21} & \frac{\sqrt{210}}{35} \\[4pt]
     \frac{\sqrt{10}}{5} & 0 & -\frac{\sqrt{7}}{7} & -\frac{4\sqrt{35}}{35} \\[4pt]
     \frac{\sqrt{10}}{5} & 0 & \frac{2\sqrt{7}}{7} & \frac{\sqrt{35}}{35}
     \end{pmatrix}.$$
   - **纯 ${}^5S_2$ 基准**：由 $U_{\rm id}$ 第一列直接得
     $$(A_{00} : A_{++} : A_{+0} : A_{+-})_{{}^5S_2} = \left(\sqrt{\frac{2}{3}} : \frac{1}{\sqrt{6}} : \frac{1}{\sqrt{2}} : 1\right),$$
     其平方份额严格为 $(|A_{00}|^2,\ 2|A_{++}|^2,\ 4|A_{+0}|^2,\ 2|A_{+-}|^2)/\mathcal{N}_2 = \left(\frac{2}{15},\ \frac{1}{15},\ \frac{6}{15},\ \frac{6}{15}\right) = (13.33\%, 6.67\%, 40.00\%, 40.00\%)$。

---

## 3. 协变 Lorentz 张量结构、零参数基准与 CMS `2506.07944` 正文数值审计

沿用 Gao 等（`1001.3396`）与 Bolognesi 等（`1208.4018`）的对称无迹张量振幅展开（在 Jacob–Wick 极化矢量约定下，$V_2$ 极化矢量含标准相位 $(-1)^{1-\lambda_2}$）：
$$\mathcal{M}(2^{++} \to VV) = \frac{1}{\Lambda}\left[2 g_1^{(2)} t_{\mu\nu} f^{*(1)\mu\alpha} f^{*(2)\nu}{}_\alpha + 2 g_5^{(2)} m_V^2 t_{\mu\nu} \varepsilon_1^{*\mu}\varepsilon_2^{*\nu} + g_4^{(2)}\frac{\tilde{q}^\mu\tilde{q}^\nu}{\Lambda^2} t_{\mu\nu} f^{*(1)\alpha\beta} f^{*(2)}_{\alpha\beta} + \cdots\right].$$
在 [`verify_symbolic_F.py`](verify_symbolic_F.py) 中直接完成显式四矢量与极化张量缩并，得到四类代表性协变算符的精确闭式螺旋度比（归一化至 $A_{+-}=1$，其中 $\gamma = (1-\beta^2)^{-1/2}$）：

1. **最小耦合张量 / 引力子 $2_m^+$（$g_1^{(2)} = g_5^{(2)} \neq 0$，CMS `2506.07944` 主基准）**：
   $$\left(A_{00},\ A_{++},\ A_{+0},\ A_{+-}\right)_{2_m^+} \propto \left(\frac{2-\beta^2}{\sqrt{6}},\ \frac{1-\beta^2}{\sqrt{6}},\ \frac{\sqrt{1-\beta^2}}{\sqrt{2}},\ 1\right).$$
2. **纯接触张量算符（$g_5^{(2)} \neq 0$，$X_{\mu\nu} V^\mu V^\nu$）**：
   $$\left(A_{00},\ A_{++},\ A_{+0},\ A_{+-}\right)_{\rm contact} \propto \left(\frac{2\gamma^2}{\sqrt{6}},\ \frac{1}{\sqrt{6}},\ \frac{\gamma}{\sqrt{2}},\ 1\right).$$
3. **纯场强张量算符 $F\cdot F$（$g_1^{(2)} \neq 0$，$t_{\mu\nu} f^{(1)\mu\alpha} f^{(2)\nu}{}_\alpha$）**：
   $$\left(A_{00},\ A_{++},\ A_{+0},\ A_{+-}\right)_{F\cdot F} \propto \left(\frac{2(1-\beta^2)}{\sqrt{6}(1+\beta^2)},\ \frac{1-\beta^2}{\sqrt{6}(1+\beta^2)},\ \frac{\sqrt{1-\beta^2}}{\sqrt{2}(1+\beta^2)},\ 1\right).$$
   在无质量极限 $\beta\to 1$ 下，仅 $A_{+-} = A_{-+}$ 存活（严格吻合引力子向无质量规范玻色子衰变的螺旋度选择定则）。
4. **高维张量算符 $2_h^+$（$g_4^{(2)} \neq 0$）**：
   $$A_{+-} = A_{+0} = 0, \qquad \frac{A_{00}}{A_{++}} = -\frac{1}{\kappa}.$$
   其全部 3D 衰变角分布与标量高维算符 $0_h^+$（$g_2^{(0)}\neq 0$）**完全等同**。

**普适 $S$-波阈值定理**：当 $\beta \to 0$（$M \to 2m_V$），$2_m^+$、纯接触算符与 $F\cdot F$ 算符的螺旋度比**全部精确收敛至纯 ${}^5S_2$**。在 $X(6900)$ 质量点 $M=6.847\text{ GeV}$（$\beta = 0.4263$）处，各紧致模型的 ${}^5S_2$ 分波权重均高达 $97.70\%\text{--}100.00\%$（见下表）。

> **重要文献审计（CMS `2506.07944` 第 645 行引述偏差）**：  
> CMS `2506.07944` 在正文第 645 行声称，在 $m_{4\mu} = 6.9\text{ GeV}$ 处模型 $2_m^+$ 给出 "$2|A_{++}|^2 = 9\%, |A_{00}|^2 = 21\%, 4|A_{+0}|^2 = 47\%, 2|A_{+-}|^2 = 23\%$"。然而，我们经四重完全独立计算——(1) Proca 能量动量张量 $t_{\mu\nu} T^{\mu\nu}_{\rm Proca}$ 直接四矢量缩并、(2) Gao `1001.3396` Eq. (35)、(3) Bolognesi `1208.4018` Eq. (20)–(24) 及 (4) CMS 所用生成器 JHUGenMELA 源码 `mod_Graviton.F90`（第 307–312 与 910–921 行）——在 15 位有效数字内一致得到：
> $$|A_{00}|^2 = 12.43\%,\quad 2|A_{++}|^2 = 4.95\%,\quad 4|A_{+0}|^2 = 36.87\%,\quad 2|A_{+-}|^2 = 45.75\% \qquad (M = 6.9\text{ GeV}).$$
> 更具决定性的是，直接检验 CMS `2506.07944` Fig. 6b/c（$\cos\theta_{1,2}$ 投影）可见，蓝色 $2^+$ MC 模拟曲线在 $\cos\theta_{1,2}=0$ 处为极小（约 180 例）而在 $|\cos\theta_{1,2}|\to 1$ 处升高（约 200 例），呈**向上凹**形状（$\alpha_{\theta_1} > 0$），与精确 $2_m^+$ 的 $\alpha_{\theta_1} = +0.0566$ 完全一致；而正文引述的 `(21%, 9%, 47%, 23%)` 对应 $P(\lambda_1=0) = 44.5\%$、$\alpha_{\theta_1} = -0.2318$（显著**向下凹**，与 $1^+$ 同号），与 CMS 自己的 MC 模拟曲线直接矛盾。由此确认 CMS 的实际 JHUGen/MELA 模拟与似然检验严格使用精确的 $2_m^+$（$g_1=g_5$）振幅，仅在正文描述性文字中存在一处百分比引述失准。

| 基准模型（$M = 6.847\text{ GeV}$） | $|A_{00}|^2$ | $2|A_{++}|^2$ | $4|A_{+0}|^2$ | $2|A_{+-}|^2$ | $f_{{}^5S_2}$ | $\xi^{\ell\ell}$ | $c_{\cos 2\Phi}^{\ell\ell}$ | $c_{\cos 2\Phi}^{PP}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 纯 ${}^5S_2$ | $0.1333$ | $0.0667$ | $0.4000$ | $0.4000$ | $1.0000$ | $+0.0000$ | $+0.0167$ | $+0.0667$ |
| 最小引力子 $2_m^+$（$g_1=g_5$） | $0.1249$ | $0.0506$ | $0.3710$ | $0.4534$ | $0.9965$ | $+0.0343$ | $+0.0127$ | $+0.0506$ |
| 纯接触张量（$g_5=1$） | $0.1725$ | $0.0577$ | $0.4234$ | $0.3464$ | $0.9949$ | $-0.0762$ | $+0.0144$ | $+0.0577$ |
| 纯场强 $F\cdot F$（$g_1=1$） | $0.0875$ | $0.0438$ | $0.3210$ | $0.5477$ | $0.9770$ | $+0.1280$ | $+0.0109$ | $+0.0438$ |
| `2412.13455` 模型 I（QM） | $0.1348$ | $0.0652$ | $0.4000$ | $0.4000$ | $1.0000$ | $-0.0022$ | $+0.0163$ | $+0.0652$ |
| `2412.13455` 模型 II（DQM 迹） | $0.1289$ | $0.0581$ | $0.3866$ | $0.4263$ | $0.9991$ | $+0.0167$ | $+0.0145$ | $+0.0581$ |
| 高维 $2_h^+$（$g_4=1$，模仿 $0_h^+$） | $0.1934$ | $0.8066$ | $0.0000$ | $0.0000$ | $0.0051$ | $+0.2099$ | $+0.2017$ | $+0.8066$ |
| 纯 ${}^1D_2$（模仿 $0^{++}$ 单态） | $0.3333$ | $0.6667$ | $0.0000$ | $0.0000$ | $0.0000$ | $+0.0000$ | $+0.1667$ | $+0.6667$ |
| 纯 $A_{+0}$（模仿 $1^{++}$） | $0.0000$ | $0.0000$ | $1.0000$ | $0.0000$ | $0.4000$ | $-0.2500$ | $+0.0000$ | $+0.0000$ |

---

## 4. 精确 5D 与 3D 联合角分布定理（定理 F1–F4）与 `2412.13455` 审计

设母态 $X(2^{++})$ 在产生坐标系中由 $5\times 5$ 自旋密度矩阵 $\rho_{\rm prod}$（$\mathrm{Tr}\,\rho_{\rm prod}=1$）描述，其二体衰变方向为 $(\theta^*, \phi^*)$，衰变平面方位角为 $\Phi_1$，两子矢量介子的次级衰变角为 $(\theta_1, \theta_2, \Phi)$。全 5D 角分布为：
$$W_5(\cos\theta^*, \Phi_1, \cos\theta_1, \cos\theta_2, \Phi) = \frac{5}{8\pi^2 \mathcal{N}_2} \sum_{\substack{M, M'\\ \lambda_1,\lambda_2,\lambda_1',\lambda_2'}} \rho^{\rm prod}_{M M'} D^{2*}_{M, \Delta\lambda}(\phi^*, \theta^*, \Phi_1) D^2_{M', \Delta\lambda'}(\phi^*, \theta^*, \Phi_1) A_{\lambda_1\lambda_2} A_{\lambda_1'\lambda_2'}^* M^{(1)}_{\lambda_1\lambda_1'}(\theta_1, 0) M^{(2)}_{\lambda_2\lambda_2'}(\theta_2, \Phi),$$
其中 $\Delta\lambda \equiv \lambda_1 - \lambda_2$，单矢量介子衰变张量 $M_{\lambda\lambda'}(\theta, \phi)$ 分别对应双轻子衰变 $V\to\mu^+\mu^-$（$\kappa = \pm 1$，因子 $\frac{3}{4}$）与双赝标量衰变 $V\to K^+K^-$（$\kappa = 0$，因子 $\frac{3}{2}$），且满足 $M^{PP}_{1,0} = -2 M^{\ell\ell}_{1,0}$、$M^{PP}_{1,-1} = -2 M^{\ell\ell}_{1,-1}$。全部符号约定已与直接四矢量 Lorentz 缩并在随机角点上验证至 $2.2\times 10^{-16}$ 相对精度（[`verify_symbolic_F.py`](verify_symbolic_F.py) 与 [`test_channel_f.py`](test_channel_f.py)）。

### 定理 F1（理想 $4\pi$ 积分下的产生极化无关性）
在理想 $4\pi$ 接受度下，对产生三欧拉角 $(\phi^*, \cos\theta^*, \Phi_1)$ 积分时：
1. 轴对称方位角 $\phi^* \in [0, 2\pi)$ 积分给出 $2\pi\delta_{M,M'}$，严格消去所有 $M\neq M'$ 非对角元；
2. 平面角 $\Phi_1 \in [0, 2\pi)$ 积分给出 $2\pi\delta_{\Delta\lambda,\Delta\lambda'}$，严格消去所有不同 $\Delta\lambda$ 扇区之间的干涉项；
3. 对全部 25 对 $(M, \Delta\lambda)$，$\int_0^\pi [d^2_{M,\Delta\lambda}(\theta^*)]^2 \sin\theta^*\,d\theta^* = \frac{2}{5}$ 与 $M$ 和 $\Delta\lambda$ 均无关。

因此 $\sum_M \rho^{\rm prod}_{MM}\cdot\frac{2}{5} = \frac{2}{5}\mathrm{Tr}\,\rho_{\rm prod} = \frac{2}{5}$，理想积分后的 3D 角分布 $W_3(\cos\theta_1, \cos\theta_2, \Phi)$ **完全独立于母态产生极化 $\rho_{\rm prod}$**。

### 定理 F2（精确 3D/1D 投影、普适方位角上界与双 $PP$ 灵敏度增益）
对全同 $2^{++}\to V(\ell^+\ell^-)V(\ell^+\ell^-)$（记 $A_{00} = r_{00} e^{i\delta_{00}}$, $A_{++}=r_{++}$, $A_{+0}=r_{+0}$, $A_{+-}=r_{+-}$）：
1. 3D 分布仅依赖于 3 个实振幅模比与**唯一**一个相对相位 $\cos\delta_{00}$（出现在 $\sin 2\theta_1\sin 2\theta_2\cos\Phi$ 项中）；$A_{+-}$ 不与任何其他振幅发生干涉；且在 $\delta_{00}=0$ 处 $\partial W_3/\partial\delta_{00} \equiv 0$（**精确局部相位盲区**，$I_{\delta\delta}|_{\delta=0} = 0$）。
2. 对 $\cos\theta_1, \cos\theta_2$ 积分得精确 1D 方位角分布：
   $$W^{\ell\ell}(\Phi) = \frac{1}{2\pi}\left(1 + c_{\cos 2\Phi}^{\ell\ell}\cos 2\Phi\right), \qquad c_{\cos\Phi}^{\ell\ell} \equiv 0, \qquad c_{\cos 2\Phi}^{\ell\ell} = \frac{\operatorname{Re}(A_{++}A_{--}^*)}{2\mathcal{N}_2} = \frac{|A_{++}|^2}{2\mathcal{N}_2} \in \left[0, \frac{1}{4}\right].$$
   对于任意 $P = \pm 1$ 态，普适严格上界为 $|c_{\cos 2\Phi}^{\ell\ell}| \le \frac{1}{4}$。而紧致 $S$-波主导的 $2^{++}$ 模型因 $|A_{++}|^2$ 占比极小，其理想调制幅度仅为 $+0.0124\text{--}+0.0167$（纯 ${}^5S_2$ 为精确 $1/60$）。
3. 精确 1D 极角分布 $W^{\ell\ell}(\cos\theta_1) = \frac{1}{2}\big[1 + \xi^{\ell\ell} P_2(\cos\theta_1)\big]$ 的系数为：
   $$\xi^{\ell\ell} = \frac{1 - 3 P_0}{2} = \frac{|A_{++}|^2 + |A_{+-}|^2 - |A_{00}|^2 - |A_{+0}|^2}{\mathcal{N}_2}, \qquad P_0 \equiv \frac{|A_{00}|^2 + 2|A_{+0}|^2}{\mathcal{N}_2}.$$
4. **双赝标量分析器（$\phi\to K^+K^-$）的严格增益**：由于每条矢量腿上赝标量衰变张量的无迹 2 阶部分相对轻子对翻转符号并放大 2 倍，两腿联合给出精确解析倍率：
   $$\xi^{PP} = -2\,\xi^{\ell\ell}\quad (2\times\text{极角增益}), \qquad c_{\cos 2\Phi}^{PP} = 4\,c_{\cos 2\Phi}^{\ell\ell}\quad (4\times\text{方位角增益}).$$
   数值上，在完全相同的 $2_m^+$ 振幅下，3D Fisher 信息矩阵行列式提升高达 $\det(I_{3D}^{PP})/\det(I_{3D}^{\ell\ell}) = 1067.9\times$（单参数 Cramér–Rao 方差缩减 $7.5\text{--}16.0\times$，成对区分所需事例数减少 $5.4\text{--}9.0\times$）。

> **对 Chen 等（`2412.13455` v2/v3）的三项严格方法学审计**：
> 1. **$0^{++}$ 方位角系数漏乘 4 倍**：`2412.13455` v3 Eq. (172)/(657)（及 v2 Eq. (167)）将 $0^{++}\to J/\psi J/\psi$ 的 $\cos 2\Phi$ 项错写为 $+\frac{1}{8}\sin^2\theta_1\sin^2\theta_2\cos 2\Phi\,h^{11}_{11}$（导出 $\beta_0 = |F_{11}|^2/(8\mathcal{N}_0)$），比精确 Wigner $d$-矩阵结果 $+\frac{1}{2}\sin^2\theta_1\sin^2\theta_2\cos 2\Phi\,h^{11}_{11}$（$\beta_0 = |F_{11}|^2/(2\mathcal{N}_0)$）小了整整 **4 倍**，与其自身 $2^{++}$ 公式中的 $\Delta\lambda=0$ 扇区自相矛盾；此外其 Eq. (665) 将 $\xi_2$ 分子错写了两遍 $|F_{11}|^2$ 而遗漏了 $|F_{1,-1}|^2$。
> 2. **对 CMS Fig. 6a 的无接受度盲拟合失效**：我们从 CMS `2506.07944` `Figure_006-a.pdf` 矢量图形直接提取了 4 条含 CMS 探测器接受度的 MC 模板直方图（y 轴标定残差 $5.7\times 10^{-14}$）：理想 $4\pi$ 下严格平直（$c_{\cos 2\Phi}=0, c_{\cos\Phi}=0$）的 $1^+$ 模板在 CMS Fig. 6a 中呈现出 **$c_{\cos 2\Phi}=+0.1523, c_{\cos\Phi}=-0.0857$**（纯探测器接受度伪影！）；$2_m^+$ 模板由理想 $+0.0124$ 被接受度放大 11 倍至 **$+0.1373$**；$0_{\rm mix}^+$ 模板甚至被推高至 **$+0.2752 > 0.25$**（超过精确 $4\pi$ 量子力学上界）。因此 `2412.13455v3` 直接用理想式 $\frac{1}{2\pi}(1+\beta\cos 2\Phi)$ 拟合 CMS Fig. 6a 得到的 $\beta = 0.174\pm 0.060$（$\chi^2/\mathrm{dof}=2.6$）本质上测出的是 CMS 探测器几何接受度，不能用于提取螺旋度振幅。
> 3. **非极化自旋-2 的非物理纯态纠缠公式**：见下文定理 F5–F7。

### 定理 F3（非均匀接受度诱导的极化泄漏）
在对撞机中，对称的中心/前向运动学截断可展开为 $\epsilon(\cos\theta^*) = 1 + a_2 P_2(\cos\theta^*)$。设宇称守恒产生密度矩阵为 $\rho_{\rm prod} = \mathrm{diag}(p_2/2,\ p_1/2,\ p_0,\ p_1/2,\ p_2/2)$（$p_0+p_1+p_2=1$）。符号积分 $\frac{5}{2}\int_0^\pi \epsilon(\theta^*)[d^2_{M,l}(\theta^*)]^2\sin\theta^*\,d\theta^*$ 给出各 $|\Delta\lambda|$ 扇区的有效权重：
$$W_{|\Delta\lambda|=2} = 1 + \frac{a_2}{7}(2 p_2 - p_1 - 2 p_0), \qquad W_{|\Delta\lambda|=1} = 1 + \frac{a_2}{7}\left(-p_2 + \frac{1}{2} p_1 + p_0\right), \qquad W_{|\Delta\lambda|=0} = 1 + \frac{a_2}{7}(-2 p_2 + p_1 + 2 p_0).$$
仅当母态严格非极化（$p_0=1/5, p_1=p_2=2/5$）时 $a_2$ 项精确抵消（$W_l \equiv 1$）；一旦存在母态自旋对齐（例如胶子融合 $|M|=2$ 即 $p_2=1$），扇区权重差为 $W_2 - W_0 = \frac{4}{7}a_2 \neq 0$，产生极化直接通过探测器接受度泄漏进 3D 衰变角分布。

### 定理 F4（一般 $2^{++}$ 在 3D 衰变角中对 $0^{++}$ 与 $1^{++}$ 的精确模仿）
在 [`verify_symbolic_F.py`](verify_symbolic_F.py) 中直接逐项相减验证：
1. 当 $A_{+0} = A_{+-} = 0$ 时，$W_3(2^{++}) \equiv W_3(0^{++})$ 对任意复比 $A_{00}/A_{++}$ 在三维全角域 $(\theta_1,\theta_2,\Phi)$ 内**恒等**（例如 $2_h^+ \equiv 0_h^+$）；
2. 当 $A_{00} = A_{++} = A_{+-} = 0$ 时，$W_3(2^{++}) \equiv W_3(1^{++})$ 在全三维角域内**恒等**；
3. 而在负宇称分支中，$W_3(2_h^-) \equiv W_3(1^{-+})$，但 $W_3(1^{++}) \neq W_3(1^{-+})$（二者 $\cos\Phi$ 关联项符号相反）。

这从数学上严格解释了 CMS `2506.07944` 的核心保留声明：仅靠单点模型 $2_m^+$ 胜出，虽排除了所有 $A_{+-}$-压低、模仿 $0^{++}$ 或 $1^{++}$ 的 $2^{++}$ 角落，却不能排除其他含显著 $A_{+-}$ 的一般 $2^{++}$ 振幅组合。

---

## 5. 精确 $9\times 9$ 自旋密度矩阵、PPT 充要判据（定理 F6）与非极化 $^5S_2$ 严格可分性（定理 F7）

### 定理 F5（非极化自旋-2 末态必为秩-5 混态）
对于固定产生态 $|J=2, M\rangle$ 与固定衰变角 $\theta^*$，双矢量介子末态为纯态 $|\Psi_M(\theta^*)\rangle \propto \sum_{\lambda_1,\lambda_2} d^2_{M, \lambda_1-\lambda_2}(\theta^*) A_{\lambda_1\lambda_2} |\lambda_1,\lambda_2\rangle$。当母态非极化（$\rho_{\rm prod} = I_5/5$）或对全立体角 $\Omega^*$ 平均时，由 Wigner $D$-矩阵正交性，不同 $\Delta\lambda = \lambda_1 - \lambda_2$ 扇区之间严格退相干，真实 $9\times 9$ 自旋密度矩阵为 **秩-5 分块对角混态**：
$$\rho_{VV}^{\rm unpol} = \frac{1}{\mathcal{N}_2}\bigoplus_{\Delta\lambda = -2}^{+2} |\psi_{\Delta\lambda}\rangle\langle\psi_{\Delta\lambda}|,$$
其中 $|\psi_{\pm 2}\rangle = A_{+-}|\pm 1,\mp 1\rangle$，$|\psi_{\pm 1}\rangle = A_{+0}(|\pm 1,0\rangle + |0,\mp 1\rangle)$，$|\psi_0\rangle = A_{++}|+1,+1\rangle + A_{00}|0,0\rangle + A_{++}|-1,-1\rangle$。对纯 ${}^5S_2$，5 个正交分块范数相等，故其纯度严格为 $\mathrm{Tr}\big[(\rho_{VV}^{\rm unpol})^2\big] = \frac{1}{5}$（冯·诺依曼熵 $S = \ln 5 = 1.6094$），绝非纯态。Chen 等（`2412.13455` Eq. (694)）将 5 个不同 $\Delta\lambda$ 扇区等权相干叠加为秩-1 纯态 $|\Psi_{\rm Chen}\rangle \propto \sum_{\lambda_1,\lambda_2} F^2_{\lambda_1\lambda_2}|\lambda_1,\lambda_2\rangle$ 并套用纯态公式 $\mathcal{C} = \sqrt{2(1-\mathrm{Tr}\rho_A^2)}$，违背了绕衰变轴的角动量守恒与混合态量子信息基本定义。

### 定理 F6（非极化 $2^{++}\to VV$ 的精确闭式 3 不等式 PPT 充要判据）
对 $\rho_{VV}^{\rm unpol}$ 施加子系统 $A$ 上的部分转置 $T_A$（$|\lambda_1,\lambda_2\rangle\langle\lambda_1',\lambda_2'| \mapsto |\lambda_1',\lambda_2\rangle\langle\lambda_1,\lambda_2'|$），$9\times 9$ 矩阵按 $\Sigma\lambda \equiv \lambda_1 + \lambda_2 \in \{+2,+1,0,-1,-2\}$ 精确分解为 5 个互不耦合的子块（[`verify_symbolic_F.py`](verify_symbolic_F.py) 精确验证）：
- $\Sigma\lambda = \pm 2$（各 $1\times 1$）：本征值 $|A_{++}|^2/\mathcal{N}_2 \ge 0$；
- $\Sigma\lambda = \pm 1$（各 $2\times 2$，基 $\{|+0\rangle,|0+\rangle\}$ 与 $\{|0-\rangle,|-0\rangle\}$）：本征值 $\left(|A_{+0}|^2 \pm |A_{++}||A_{00}|\right)/\mathcal{N}_2$；
- $\Sigma\lambda = 0$（$3\times 3$，基 $\{|+-\rangle,|00\rangle,|-+\rangle\}$）：反对称本征值 $\left(|A_{+-}|^2 - |A_{++}|^2\right)/\mathcal{N}_2$，其余 $2\times 2$ 对称块行列式 $\left[|A_{00}|^2(|A_{+-}|^2+|A_{++}|^2) - 2|A_{+0}|^4\right]/\mathcal{N}_2^2$。

全部 9 个部分转置本征值**完全独立于相对相位**。由此得到精确充要定理：$\rho_{VV}^{\rm unpol}$ 为正部分转置态（PPT，即负性 $\mathcal{N} \equiv 0$）**当且仅当同时满足**：
$$\text{(i)}\ |A_{+0}|^2 \ge |A_{++}|\,|A_{00}|, \qquad \text{(ii)}\ |A_{+-}| \ge |A_{++}|, \qquad \text{(iii)}\ |A_{00}|^2\!\left(|A_{+-}|^2 + |A_{++}|^2\right) \ge 2|A_{+0}|^4.$$

对全部物理速度 $0\le\beta<1$，符号代入验证得到三项裕量严格为正：
- 最小引力子 $2_m^+$：$\text{(i)} = \frac{(1-\beta^2)(1+\beta^2)}{6} > 0$，$\text{(ii)} = \frac{5+2\beta^2-\beta^4}{6} > 0$，$\text{(iii)} = \frac{10+\beta^4-6\beta^6+\beta^8}{36} > 0$；
- 纯接触算符 $g_5$：$\text{(i)} = \frac{1}{6(1-\beta^2)} > 0$，$\text{(ii)} = \frac{5}{6} > 0$，$\text{(iii)} = \frac{5}{18(1-\beta^2)^2} > 0$；
- 纯场强算符 $F\cdot F$：$\text{(i)} = \frac{(1-\beta^2)(1+2\beta^2)}{6(1+\beta^2)^2} > 0$，$\text{(ii)} = \frac{5+14\beta^2+5\beta^4}{6(1+\beta^2)^2} > 0$，$\text{(iii)} = \frac{(1-\beta^2)^2(5+20\beta^2+14\beta^4)}{18(1+\beta^2)^4} > 0$。

因此，**纯 ${}^5S_2$、$2_m^+$、接触算符、场强算符及模型 I/II 紧致四夸克在非极化衰变中全部严格满足 $\mathcal{N} = 0$（PPT）且 $\|\mathcal{R}(\rho)\|_1 = 1$，$I_3^{\max} \in [0.95, 1.03] \ll 2$**。只有当振幅偏离紧致 $S$-波核心并进入 $0^{++}$ 模仿区（破坏 (i),(ii)）或 $1^{++}$ 模仿区（破坏 (iii)）时，非极化负性才会变为正值。

### 定理 F7（非极化纯 ${}^5S_2$ 的严格可分性：十二面体球面 5-设计显式分解）
在螺旋度基中，对粒子 2 施加局域酉变换 $U_B = \mathrm{antidiag}(1,1,1)$（交换 $|+1\rangle\leftrightarrow|-1\rangle$），即把 $\rho_{VV}^{\rm unpol}({}^5S_2)$ 映射为 $SO(3)$ 不可约自旋-2 子空间上的最大混合投影态 $\frac{1}{5} P_{S=2}$。令 $|\!+\!1\rangle_{\hat{n}}$ 为沿单位矢量 $\hat{n}$ 的自旋-1 相干态，其投影算符满足无根式二次恒等式：
$$|\!+\!1\rangle_{\hat{n}}\langle+1|_{\hat{n}} = \frac{1}{2}(\hat{n}\cdot\vec{S})\big(I_3 + \hat{n}\cdot\vec{S}\big).$$
由于 $|\!+\!1\rangle_{\hat{n}}\otimes|\!+\!1\rangle_{\hat{n}}$ 的总自旋投影为 $+2$、完全落在 $S=2$ 不可约子空间内，且其密度矩阵是 $\hat{n}$ 的 4 次多项式，故由 Schur 引理及正十二面体 12 个顶点构成精确球面 5-设计的性质，在 [`verify_symbolic_F.py`](verify_symbolic_F.py) 中于数域 $\mathbb{Q}(\sqrt{5})$ 内精确证明：
$$\rho_{VV}^{\rm unpol}({}^5S_2) \equiv \frac{1}{12}\sum_{k=1}^{12} \Big(|\!+\!1\rangle_{\hat{n}_k}\langle+1|_{\hat{n}_k}\Big) \otimes \Big(U_B |\!+\!1\rangle_{\hat{n}_k}\langle+1|_{\hat{n}_k} U_B^\dagger\Big).$$
这构成了显式 12 项纯直积态凸分解，从而**严格证明非极化 ${}^5S_2 \to VV$ 具有精确为零的形成纠缠与并发度（$E_F = \mathcal{C} = \mathcal{N} = 0$）**——彻底推翻了 `2412.13455` 声称非极化自旋-2 四夸克衰变具有 $\mathcal{C}\approx 0.51\text{--}1.01$ 量子纠缠的结论。

### 极化产生下的纠缠与 CGLMP 贝尔违背复苏
在 $X(6900)$（$M = 6.847\text{ GeV}$）处，利用 `common/qi_observables.py` 对 $2_m^+$ 扫描母态极化与衰变角 $\theta^*$ 得到：
- **纯 $M=0$ 产生态**：末态保持纯态（$\mathrm{Tr}\rho^2=1$），在 $\theta^*=0, \pi/4, \pi/2$ 处分别给出 $\mathcal{N} = 0.7847, 0.8210, 0.8496$，**$I_3^{\max} = 2.592, 2.664, 2.718 > 2$**（全角度区间均实现显著 CGLMP 贝尔违背）；
- **$|M|=1$ 等权混态**：$\mathrm{Tr}\rho^2 \approx 0.50$，$\mathcal{N} \approx 0.354\text{--}0.356$，但 $I_3^{\max} \in [1.577, 1.663] < 2$（纠缠但无贝尔违背）；
- **$|M|=2$ 等权混态（胶子融合螺旋度-2 产生）**：在 $\theta^*=0$ 处为严格可分混态 $\frac{1}{2}(|+-\rangle\langle+-|+|-+\rangle\langle-+|)$（$\mathcal{N}=0$），即使在 $\theta^*=\pi/2$ 处负性也仅 $\mathcal{N}=0.0526$ 且 $I_3^{\max}=1.552 < 2$。

---

## 6. 3D/5D Fisher 信息层析框架与非重复计数原则

1. **全同道 3D 与 5D Fisher 信息矩阵**：
   选取实振幅比 $\vec{\theta} = (r_{00}, r_{++}, r_{+0}) = (|A_{00}|, |A_{++}|, |A_{+0}|)/|A_{+-}|$，信号纯度 $p_{\rm sig}$ 与各向同性本底混合为 $P = p_{\rm sig} W + (1-p_{\rm sig}) W_{\rm bkg}$，Fisher 矩阵为 $I_{ab} = \int \frac{1}{P}\frac{\partial P}{\partial\theta_a}\frac{\partial P}{\partial\theta_b}\,d\Omega$。数值高精度求积（`16x16x32` 3D 与 `8x12x8x8x12` 5D）证实：
   - 非极化 5D Fisher 矩阵与 3D Fisher 矩阵**完全重合**；
   - 在 $2_m^+$ 处，3D 纯信号 Cramér–Rao 标度 $\sigma\sqrt{N}$ 为：双轻子道 $[5.226, 13.058, 6.621]$，双赝标量 $\phi\phi$ 道 $[1.914, 3.260, 1.748]$（方差缩减 $7.5\text{--}16.0\times$，行列式增益 $1067.9\times$）；
   - 加入全部 3 个相对相位构成 6 参数系统时，非极化 5D 矩阵秩仅为 **4/6**（仅能触及 $\delta_{00}-\delta_{++}$），而极化 $M=0$ 5D 矩阵跃升至**满秩 6/6**（解锁全部 3 个相对相位），且 3 实比值行列式较 3D 提升 **$6054\times$**（$|M|=2$ 提升 $409\times$）。
2. **非全同道 $J/\psi\,\psi(2S)$ 4 实比值 Fisher 矩阵**：
   以 $(r_{00}, r_{++}, r_{+0}, r_{0+})$ 参数化纯 ${}^5S_2$ 基准，得 $\sigma\sqrt{N} = [5.585, 13.499, 7.703, 7.703]$，对应 ${}^3D_2$ 反对称组合 $(r_{+0}-r_{0+})/\sqrt{2}$ 的局域标度为 $\sigma_{\rm asym}\sqrt{N} = 2.622$。
3. **非重复计数与 QI 信息量退化**：
   所有量子信息标量（$\mathcal{N}, \mathcal{C}_{\rm LB}, I_3^{\max}, M_2$）均是同一 $9\times 9$ 密度矩阵 $\rho_{VV}$ 的非线性泛函，绝不构成独立于角分布似然的额外证据；尤其在紧致 $S$-波主导的 PPT 核心内，$\mathcal{N}(\rho_{VV}^{\rm unpol}) \equiv 0$ 恒为零，其对紧致模型间内部结构分辨的局部信息量为**精确零**。
