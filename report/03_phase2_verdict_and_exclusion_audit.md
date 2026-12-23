# Phase 2 总裁决与排除边界审计：实验全层析校准与通道 D、E、F

**项目代号：** PHYS-2026-001（Phase 2 扩展：黄金实验校准 + 真实角分布/极化数据奇特态通道 D、E、F）  
**核心前置报告：** [Phase 1 解析推导](01_analytical_derivations.md) · [Phase 1 修订结果与证据边界](02_verdict_and_gap_audit.md)  
**分模块裁决原文：** [`calibration/verdict_cal.md`](../calibration/verdict_cal.md) · [`channel_d/verdict_D.md`](../channel_d/verdict_D.md) · [`channel_e/verdict_E.md`](../channel_e/verdict_E.md) · [`channel_f/verdict_F.md`](../channel_f/verdict_F.md)  
**数据与数值结果：** [`literature/sources_index.md`](../literature/sources_index.md) · [`calibration/results_cal.json`](../calibration/results_cal.json) · [`channel_d/results_D.json`](../channel_d/results_D.json) · [`channel_e/results_E.json`](../channel_e/results_E.json) · [`channel_f/results_F.json`](../channel_f/results_F.json)

---

## 执行摘要：总裁决矩阵

在 Phase 1 确认三条基准通道（A/B/C）均处于 `BLOCKED_BY_INPUT_GAP` 之后，Phase 2 引入两条具有**已发表完整角分析/全自旋密度矩阵数据**的常规粲偶素黄金校准道（`calibration/`），以及三条涵盖 $1^{++}/0^{++}$ $B^+\to K^+V_1V_2$（**通道 D**）、$1^{--}$ $e^+e^-\to D^{*+}D^{*-}$（**通道 E**）与 $2^{++}$ 全粲四夸克 $X(6600/6900/7100)\to J/\psi J/\psi, J/\psi\psi(2S)$（**通道 F**）的奇特态通道。全阶段严格区分三类科学裁决标签，绝不将“特定参数化或特定对称性子类的排除”混同为“整类内部微观结构被排除”：

| 模块 / 子通道 | 真实实验数据来源 | 特定假设 / 参数化 / 量子数检验裁决 | 全类内部微观结构裁决 | 关键定量结果（逐字自 `results_*.json`） |
| :--- | :--- | :--- | :--- | :--- |
| **`calibration`（锚点 1）**<br>$\chi_{c0,1,2}\to\phi\phi$ | BESIII `2301.12922v2` / `JHEP 05 (2023) 069`（$447.9\times 10^6\ \psi(3686)$，$N_{\rm obs}=8664$） | **`CALIBRATION_PASS`** | —（常规粲偶素校准） | $\chi_{c0}$：$x=0.299\pm 0.003\pm 0.019 \Rightarrow f_L=0.8483\pm 0.0165$，$I_3^{\rm Schmidt}=1.7755<2 \to I_3^{\rm found}=2.2961\pm 0.0449>2$；$\chi_{c1}$ 玻色零检验 $\chi^2/2=4.063/2$（$p=0.1312$）；$\chi_{c2}$ 非极化 $\delta_4$ 漂移 $\le 1.2\times 10^{-14}$。 |
| **`calibration`（锚点 2）**<br>$\psi(3686)\to\Lambda\bar{\Lambda}$ | BESIII `2509.15276v2` + `supplementary.pdf` Tables S1–S4（23,560 候选例） | **`CALIBRATION_PASS`** | —（常规粲偶素校准） | $P_{y,\max}=0.0746\pm 0.0118_{\rm stat,corr}\pm 0.0029_{\rm syst}$（原文 $0.074\pm 0.013\pm 0.003$）；10/8/12 箱加权 $\bar{m}_{12}=1.266\pm 0.078\pm 0.049$（LRT $t_{\rm data}=12.308$，$Z=3.73\sigma$ vs $3.7\sigma$）；精确 Perotti SVD 审计得 $\bar{m}_{12}^{\rm SVD}=1.317$ vs 理论 $1.318\pm 0.017$。 |
| **通道 D1（A01）**<br>$X(3872)\to J/\psi\rho^0$ | LHCb `1504.06339v2`（真实 5D 拟合，$N_{\rm sig}=1011\pm 38$）、`2204.12597v2`、`2406.17006v2`、BESIII `1903.04695v2` | **`EXCLUSION_SUPPORTED_FOR_PARAMETRIZATION`**（$J^{PC}\ne 1^{++}$ 排除 $>16\sigma$；$f_D>4\%$ 在 95% C.L. 排除） | **`BLOCKED_BY_INPUT_GAP`**（仅凭 $J/\psi\rho^0$ 自旋关联无法区分分子态 / 四夸克 / $\chi_{c1}(2P)$ 混合） | 精确 $1/5$ 归一化给出中心 $f_D=9/5009=0.1797\%$；Bohr 秩-2 天花板 $\mathcal{N}(\theta_X)\le 1/2$，95% C.L. 仅允许 $\mathcal{N}(90^\circ)\in[0.4400,0.5000]$；跨道 $\mathcal{R}_{\psi\gamma}=1.67\pm 0.245$ 对未修正纯分子模型给 $5.8\text{--}6.8\sigma$ 拉力。 |
| **通道 D2 & D3（B04–B08）**<br>$X(4274/4685)$ ($1^{++}$) 与 $X(4500/4700)$ ($0^{++}$) $\to J/\psi\phi$ | LHCb `2103.01803v2`（$9\text{ fb}^{-1}, 24\,220\pm 170$ 事例）、`1606.07898v2`、`2407.14301v2` | **`BLOCKED_BY_INPUT_GAP`**（未公布 $f_L,\delta,B_{LS}$） | **`BLOCKED_BY_INPUT_GAP`** | $0^{++}$ 具全通道最高结构杠杆：$X(4500/4700)$ 场强 vs 接触 $\Delta f_L=0.340/0.487$，3D 联合仅需 $N_{\rm eff}^{3\sigma}=34.0/15.2$（$p_{\rm sig}=0.94$），而负性 $\mathcal{N}$ 因 $f_L=1/3$ 折叠暴涨至 $9209/2249$（损失 $271\times / 148\times$）。 |
| **通道 E（C09）**<br>$e^+e^-\to D^{*+}D^{*-}$（$Y(4230)$ 区） | Belle `1707.09167v2` Table II/III（$951\text{ fb}^{-1}$，58 bin $\times$ 3 极化）；BESIII `2112.06477v1` Table 1（28 能点 Born 截面） | **`EXCLUSION_SUPPORTED_FOR_PARAMETRIZATION`**（7 类单分波/精确 HQSS 假说全线 $p_{\rm MC}=0.0010$；纯 $P$ 波 $a_{{}^5F_1}=0$ 在 $>4.18$ GeV 排除 $p_{\rm MC}=0.001\text{--}0.023$；固定 PDG 三传统态 vs $+Y(4230)$ $\Delta\chi^2=102.51, p_{\rm MC}=0.0100$） | **`BLOCKED_BY_INPUT_GAP`**（单道极点漂移简并 `E2_Conv_FloatMG` $\chi^2=162.16/172$；bin 内协方差、相对相位 $(\delta_1,\delta_2)$ 与耦合道约束缺失） | 首次实证 Belle Table III 隐含强负 bin 内相关（统计方差比中位数 $1.693$）及 Belle/BESIII $2.68\sigma$ 标度差（$\hat{\kappa}=1.2225\pm 0.0355$）；$4.235$ GeV 谷底出现 CGLMP 违背坍塌（$I_3^{\max}(\pi/2)=1.8196<2$）。 |
| **通道 F（A02–A04, B10–B11）**<br>$X(6600/6900/7100)\to J/\psi J/\psi, J/\psi\psi(2S)$ + $f_2(2340)\to\phi\phi$ | CMS `2506.07944v2` / HEPData `158584`（Run 2，$135\text{ fb}^{-1}$）；CMS `2602.02252v1` / HEPData `167853`（Run 2+3，$315\text{ fb}^{-1}$）；BESIII `1602.01523` | **`EXCLUSION_SUPPORTED_FOR_PARAMETRIZATION`**（在共 $J^{PC}$ 与固定 $2_m^+$ 下排除 $0^-,1^-,2^-$ 达 $3.2\text{--}7.2\sigma$、$1^+$ $2.6\sigma$、$0^{++}$ $\ge 2.2\sigma$，以及 $A_{+-}$-压低的 $2^{++}$ 模仿角） | **`BLOCKED_BY_INPUT_GAP`**（紧致 $2^{++}$ 内部模型：纯 ${}^5S_2$、$2_m^+$、Contact、$F\cdot F$、QM/DQM 彼此不可区分，均处非极化 PPT 核心内） | 纠正 `2412.13455` 秩-1 误用：严格证明非极化 ${}^5S_2$ 12 项直积分解（$\mathcal{N}=E_F=0$），全部紧致 $S$-波 $2^{++}$ 均 PPT（$I_3^{\max}\le 1.03$），唯纯 $M=0$ 才违背贝尔不等式（$I_3^{\max}\in[2.59,2.72]$）；证明 Fig. 6a 由接受度主导（$2_m^+$ $c_{\cos 2\Phi}$ 放大 $11.1\times$）。 |

**核心总结论：**
1. **管线正确性已获黄金实验数据独立确证（`CALIBRATION_PASS`）：** 项目共享库 [`common/qi_observables.py`](../common/qi_observables.py) 及两套密度矩阵引擎（$3\otimes 3$ 矢量对与 $2\otimes 2$ 重子对）精确复现了 BESIII $\chi_{c0,1,2}\to\phi\phi$ 与 $\psi(3686)\to\Lambda\bar{\Lambda}$ 的全套实测观测量、对称性约束、相关性误差与 $3.7\sigma$ 贝尔非定域性检验，确证后续奇特态通道的 `BLOCKED_BY_INPUT_GAP` 源于实验与理论输入缺口，而非实现缺陷。
2. **真实数据下可成立的排除均限于“量子数、单分波/精确 HQSS 极限或固定参数化模型”：** 跨越通道 D、E、F，现有已发表角分布与极化数据已稳健排除 $X(3872)$ 非 $1^{++}$ 量子数及 $f_D>4\%$、$e^+e^-\to D^{*+}D^{*-}$ 的全部 7 类单分波/精确 HQSS 假说与 $>4.18\text{ GeV}$ 纯 $P$ 波界限、固定 PDG 极点三传统态模型，以及 $X(6600/6900/7100)$ 的负宇称/低自旋假设与 $A_{+-}$-压低 $2^{++}$ 模仿区。
3. **没有任何奇特强子的整类微观内部结构（分子态 vs 紧致四夸克 vs 混杂/常规粲偶素混合）仅凭现有末态自旋关联或量子信息（QI）观测量被排除。**
4. **“原始角分布/极化观测量 vs 派生 QI 泛函”的决定性方法学审计：** 在全部 4 个模块中，**原始螺旋度振幅、极化分数与联合角分布似然是唯一的充分统计量**；将它们非线性折叠为标量纠缠度或贝尔见证（$\mathcal{N}, \mathcal{C}, I_3^{\max}, M_2$）**绝不增加独立统计自由度**，反而会在对称点（$0^{++}$ $f_L=1/3$）、秩-2 边界（$1^{++}$ $M_X=0$）、PPT 死区（非极化 $2^{++}$ $\mathcal{N}\equiv 0$）及未知相位盲区（$D^{*+}D^{*-}$ $\Delta_\star$）造成 $18\times\text{--}271\times$ 乃至无穷大的判别力损失。QI 的真正物理价值在于刻画高能态的非经典相干机制与极化条件化结构，而非替代振幅似然。

---

## 第一章 四大模块的一手实验数据与约定审计

Phase 2 所有数据均直接提取自 arXiv LaTeX 源码、SCOAP3 开放获取 PDF、HEPData 记录或 PDG 2025 原始文件，无任何手绘估读或捏造，并捕获了 6 项关键文献约定与统计陷阱：

1. **实验校准模块（`literature/data_cal.json`）：**
   - **BESIII `2301.12922v2` / `JHEP 05 (2023) 069`**（勘误 `JHEP 12 (2024) 173` 仅更正合作组排版名）：$447.9\times 10^6\ \psi(3686)$，$N_{\rm obs}=8664$（$N_{\rm bkg}=166\pm 13$）。核查发现 arXiv v2 与正式发表 JHEP 版的全部螺旋度模比（$x, u_1, u_2, \omega_1, \omega_2, \omega_4$）与 Table 1 模型预言**逐位一致**，仅分支比因中间态 PDG 2020 $\to$ 2022 更新存在微调（两版均已完整收录）。相对相位与 MIGRAD 协方差未发表。
   - **BESIII `2509.15276v2` + `supplementary.pdf`**（$448.1\times 10^6\ \psi(3686)$，23,560 候选例）：全局联合拟合 $\alpha_\psi=0.82\pm 0.02\pm 0.01$、$\Delta\Phi=(20.6\pm 3.6\pm 0.6)^\circ$、$\rho=+0.330$，附 10/8/12 分箱完整 Tables S1–S4。**符号约定审计**：Table S1 给出的是 Perotti 螺旋度坐标系分量（$C_{yy}^{\rm Per}>0, C_{zz}^{\rm Per}<0, C_{zx}^{\rm Per}=-C_{xz}^{\rm Per}$，与通道 C 共轴系差局域 Clifford 门 $I\otimes\sigma_x$），而 Table S2 直接对 Table S1 套用了对称 $C_{xz}$ 形式的补充材料 Eqs. (1)–(3)；在理论曲线上两者对 $m_{12}$ 代数恒等，在含涨落分箱数据上精确 Perotti SVD 得 $\bar{m}_{12}^{\rm SVD}=1.317$（与全局拟合理论期望 $1.318\pm 0.017$ 高度吻合）。
2. **通道 D（`literature/data_D.json`）：**
   - **Part D1（真实 5D 数据）**：LHCb `1504.06339v2`（$3\text{ fb}^{-1}, 1011\pm 38$ 信号）、`2204.12597v2`（$9\text{ fb}^{-1}, 21.4\pm 2.3\pm 2.0\%\ \omega$ 干涉）、`2406.17006v2`（$9\text{ fb}^{-1}, \mathcal{R}_{\psi\gamma}=1.67\pm 0.21\pm 0.12\pm 0.04$）与 BESIII `1903.04695v2`（$\mathcal{R}=1.6^{+0.4}_{-0.3}\pm 0.2$）。**归一化陷阱**：LHCb `1504.06339` Eq. (2) 省略了 $\sqrt{(2L+1)/(2J_X+1)}$，精确 Gram 矩阵 $C^T C=\mathrm{diag}(3, 3/5, 3/5)$ 给出 $f_D=(|B_{21}|^2+|B_{22}|^2)/(5|B_{01}|^2+|B_{21}|^2+|B_{22}|^2) = 9/5009 = 0.1797\%$（而非漏除 5 的 $0.892\%$）。
   - **Parts D2–D3**：LHCb `2103.01803v2` Table 1（$9\text{ fb}^{-1}, 24\,220\pm 170$ 信号、19 个相干振幅）、`1606.07898v2`、`2407.14301v2`（衍射 $pp\to p+J/\psi\phi+p$）及理论基准 `1606.03179v3`/`1606.05872v4`/`1607.01385v1`。
3. **通道 E（`literature/data_E.json`）：**
   - **Belle `1707.09167v2` Table II/III**（$951\text{ fb}^{-1}$ ISR，核心矢量区 $[4.025, 4.600]\text{ GeV}$ 共 58 bin $\times$ 3 极化分量 = 174 观测量，公共归一化 $6.0\%$）与 **BESIII `2112.06477v1` Table 1**（$15.7\text{ fb}^{-1}$ 直接扫描，28 能点 Born 截面，公共归一化 $4.49\%$），辅以理论 `2402.03057v3` 与系统学文献 `2610.24634v2`。
   - **双项实验系统审计**：（1）Belle Table III 未公布 $3\times 3$ bin 内协方差，但由 Table III/Table II 统计方差比中位数 $1.693$ 直接证伪对角假设，故全部分析在 $\alpha\in\{0, 0.65, 1.0\}$ 三套相关模型下交叉校准；（2）28 点最近邻对比测得 $\hat{\kappa}_{\rm Belle/BESIII}=1.2225\pm 0.0355$（相对 $7.49\%$ 联合公共误差呈 $2.68\sigma$ 偏高，集中于 $4.2\text{--}4.4\text{ GeV}$），印证 `2610.24634v2` 的部分重建 ISR 辐射 $C=+1$ 混入风险。
4. **通道 F（`literature/data_F.json`）：**
   - **CMS `2506.07944v2` / HEPData `158584`**（Run 2，$135\text{ fb}^{-1}$，8651 候选例，6.2–8.0 GeV 扣本底后 1905.5 信号例，9 项 $J^{PC}$ 成对 2D $(m_{4\mu},\mathcal{D}_{ij})$ 检验）、**CMS `2602.02252v1` / HEPData `167853`**（Run 2+3，$315\text{ fb}^{-1}$，三峰干涉 + $J/\psi\psi(2S)$ $386\pm 26$ 信号例）、**BESIII `1602.01523`**（$f_2(2340)\to\phi\phi$，45,852 PWA 事例，FF $38.4\pm 2.8\%$）及 JHUGenMELA / `2412.13455v2/v3`。
   - **接受度与文献错误审计**：（1）CMS Fig. 6a 10-bin MC 模板直接证明大振幅 $\Phi$ 振荡由探测器接受度主导（理想平直的 $1^+$ 在 CMS MC 中呈 $c_{\cos 2\Phi}=+0.1523$，$2_m^+$ 从理想 $+0.0124$ 放大 $11.1\times$ 至 $+0.1373$，$0_{\rm mix}^+$ 达 $+0.2752 > 0.25$ 突破 $4\pi$ 上界），禁止无效率图拟合 Fig. 6，并揭示 `2412.13455v3` 盲拟合（$\beta=0.174\pm 0.060$）的失效根源；（2）四重独立核验识别出 CMS `2506.07944` L645 引述 $2_m^+$ 振幅份额 `(21%, 9%, 47%, 23%)` 相对实际精确值 `(12.43%, 4.95%, 36.87%, 45.75%)` 的失准。

---

## 第二章 经校准检验真正被排除的假设与参数化模型

以下各项排除均满足严格统计校准与显式前提边界（`EXCLUSION_SUPPORTED_FOR_PARAMETRIZATION`）：

### 2.1 通道 D1（$X(3872)\to J/\psi\rho^0$）
- **非 $1^{++}$ 量子数**：LHCb `1504.06339v2` 5D 拟合在不假设最小 $L$ 下以 $>16\sigma$ 排除全部 9 种备选 $J^{PC}$。
- **反常大 $D$ 波组分（$f_D > 4\%$）**：以 95% C.L. 排除（$D$ 波显著度仅 $0.8\sigma$，中心值 $f_D=0.1797\%$）。
- **纯常规 $c\bar{c}$ 与未修正小比值纯分子态（跨通道非自旋证据，非来自 $J/\psi\rho^0$ 极化）**：LHCb `2204.12597v2` 同位旋破缺 $g_\rho/g_\omega=0.29\pm 0.04$（约为 $\psi(2S)$ 的 $6.4\times$）排除纯同位旋单态 $c\bar{c}$；LHCb `2406.17006v2` 辐射衰变比 $\mathcal{R}_{\psi\gamma}=1.67\pm 0.245$ 对无额外短程/大 $g_2'/g_2$ 修正的纯 $D\bar{D}^*$ 分子预言（$0.0033\text{--}0.25$）产生 $5.8\sigma\text{--}6.8\sigma$ 偏离。

### 2.2 通道 E（$e^+e^-\to D^{*+}D^{*-}$，条件参数自助法校准）
- **全部 7 类单分波与精确 HQSS 单组分假说（999 次条件自助法，跨全部三套协方差 $\alpha\in\{0, 0.65, 1.0\}$ 稳健排除）**：在 $[4.025, 4.600]\text{ GeV}$（58 bin）中，纯 ${}^1P_1$/自旋单态 $c\bar{c}g$ 混杂态 $\psi_{01}$（$\chi^2=918.5\text{--}1031.5$）、纯 ${}^5P_1$（$399.5\text{--}410.4$）、纯 ${}^5F_1$（$543.9\text{--}603.8$）、非相对论精确 HQSS ${}^3S_1$（$193.8\text{--}240.5$）、Grozin–Neubert 相对论 ${}^3S_1$（$187.3\text{--}235.0$）、纯 $P$ 波精确 HQSS ${}^3D_1$（$926.6\text{--}1332.2$）以及允许任意复 ${}^5F_1$ 比例的精确 HQSS ${}^3D_1$（$f_{TL}\equiv f_{LL}\le 1/2$，$\chi^2=264.6\text{--}361.3$）全部录得 **$k=0/999$、$p_{\rm MC}=0.0010$（Clopper–Pearson 95% CI $[0.0000, 0.0037]$）**。
- **一般纯 $P$ 波代数上界（$a_{{}^5F_1}\equiv 0 \iff f_{TL}\le 3/5$，定理 E.1）**：在近阈区 $[4.025, 4.180)\text{ GeV}$（16 bin）与数据完全相容（$p_{\rm MC}=0.9360\text{--}0.9890$）；但在 $4.18\text{ GeV}$ 以上（$[4.180, 4.600]\text{ GeV}$，42 bin），即便逐 bin 允许任意复 $(a_{{}^1P_1}, a_{{}^5P_1})$，所有三套协方差仍一致排除纯 $P$ 波（$\alpha=0/0.65/1.0$ 分别给出 $\chi^2=59.02/40.57/34.75$，$p_{\rm MC}=0.0010/0.0110/0.0230$；在平滑多共振相干模型中，`E1c_Conv_GeneralP` vs `E2_Conv_FreePF` 给出 $\Delta\chi^2=140.03$，99 次条件嵌套自助法 $k=0/99, p_{\rm MC}=0.0100$，95% CI $[0.0000, 0.0366]$）。**审慎边界**：若仅限 17-bin 窄窗 $[4.180, 4.350]\text{ GeV}$，引入实测负相关 $\alpha=0.65\text{--}1.0$ 会使模型无关纯 $P$ 波 $p_{\rm MC}$ 放宽至 $0.1030\text{--}0.1370$，故不可仅靠窄窗对角检验夸大排除强度。
- **固定 PDG 极点的三传统粲偶素参数化（`E2_Conv_FreePF` vs `E3a_Conv_Y4230_Ponly`）**：在 Belle 极化 + BESIII Born 联合 203 观测量上，加入 `2402.03057` 的 $Y(4230)$ 极点 $(4.227, 0.050)\text{ GeV}$ 使 $\chi^2$ 从 $312.70/178$ 降至 $210.19/174$（$\Delta\chi^2=102.51$，99 次条件嵌套自助法 $k=0/99, p_{\rm MC}=0.0100$，主要由 BESIII $4.24\text{ GeV}$ 深谷贡献 $\Delta\chi^2_{\rm BESIII}=68.00$）。

### 2.3 通道 F（$X(6600)/X(6900)/X(7100)\to J/\psi J/\psi$）
- **在 CMS `2506.07944` 共 $J^{PC}$ 与最小耦合 $2_m^+$ 假设下**：排除 $0^-$ 达 $7.2\sigma$、$2_m^-$ $6.8\sigma$、$0_h^+$ $5.8\sigma$、$2_h^-$ $5.5\sigma$、$1^-$ $5.2\sigma$、$0_m^+$ $3.9\sigma$、$2_{\rm mix}^-$ $3.2\sigma$、$1^+$ $2.6\sigma$、$0_{\rm mix}^+$ $2.2\sigma$。
- **一般 4 振幅 $2^{++}$ 空间的实际排除区域**：在 $(a_{{}^1D_2}/a_{{}^5S_2}, a_{{}^5D_2}/a_{{}^5S_2})\in[-2,2]^2$ 扫描中，CMS Run 2（标定稀释中位数 $\eta_{\rm CMS}=0.364$）排除的是 $A_{+-}$-压低、在 3D 角分布上模仿 $0^{++}$ 或 $1^{++}$ 的高 NPT 纠缠区（标定 $<2\sigma / <3\sigma$ 允许区占该平面 $15.5\% / 35.0\%$）。

---

## 第三章 仍处 `BLOCKED_BY_INPUT_GAP` 的内部结构问题与实验解阻路线

| 通道 | 未解内部结构问题 | 阻断根因（`BLOCKED_BY_INPUT_GAP`） | 具体可执行的实验解阻交付物 |
| :--- | :--- | :--- | :--- |
| **D1** ($X(3872)$) | $D^0\bar{D}^{*0}$ 分子态 vs 紧致四夸克 vs $\chi_{c1}(2P)$ 混合 | 近阈 $S$ 波主导、Bohr 秩-2 简并（任意 $^3S_1+{}^3D_1$ 均 $\mathcal{N}\equiv 1/2$）、相位与 4D 协方差未发表、理论 $D$ 波定量预言缺失 | 须结合跨通道辐射比 $\mathcal{R}_{\psi\gamma}$、线形 Flatté 极点与同位旋耦合；$J/\psi\rho^0$ 自旋角分布不宜作为内部结构主判据。 |
| **D2–D3** ($X(4274/4685/4500/4700)$) | $0^{++}$ 场强 vs 接触/$2S$ 四夸克 vs $D$ 波四夸克 vs $\psi'\phi$ 再散射；$1^{++}$ 大相空间 $D$ 波结构 | LHCb `1606.07898v2` Table III 与 `2103.01803v2` Table 1 未发布任何 $X\to J/\psi\phi$ 态的 $(f_L,\cos\delta)$ 或 $(B_{21}/B_{01}, B_{22}/B_{01})$ 及协方差 | **LHCb Run 3（最高优先级）**：在 19 分量拟合中释放并发布 $X(4500), X(4700)$ 的 $(f_L,\cos\delta)$ 与协方差（$N_{\rm eff}^{3\sigma}=34/15$），发布 $X(4274/4685)$ 标准 JW 归一化 $B_{2S}/B_{01}$ 与 $A_L$，并附效率修正角矩及衍射道（`2407.14301` 升级）验证。 |
| **E** ($Y(4230)$ 区 $D^{*+}D^{*-}$) | $Y(4230)$ 作为 $D_1\bar{D}$ 分子态 vs $S$-$D$ 混合传统粲偶素 vs 四夸克，以及 $4.22\text{ GeV}$ 独立极点数 | **Gap E-1**：放开 3 个共振极点（`E2_Conv_FloatMG`）即可达 $\chi^2=162.16/172$（BESIII 仅 $15.85/28$），$\psi(4160)$ 漂移至 $4.218\text{ GeV}$ 与独立 $Y(4230)$ 极点简并；**Gap E-2**：Belle 缺 $3\times 3$ bin 内协方差且 ISR 存在 $2.68\sigma$ 偏高；**Gap E-3**：相对相位 $(\delta_1,\delta_2)$ 未测 | **BESIII / Belle II 直接扫描（$4.18\text{--}4.45\text{ GeV}$）**：（a）发布含完整 $3\times 3$ 协方差的 $(TT,TL,LL)$ Born 截面；（b）按定理 E.4 测量三个共享横向轴五角矩 $(M_1,M_2,M_3)$ 唯一反演 $(\cos\delta_1,\cos\delta_2,\cos(\delta_2-\delta_1))$ 与 $|\Delta_\star|$；（c）与 $D_1\bar{D}, D\bar{D}^*, J/\psi\pi^+\pi^-, h_c\pi^+\pi^-$ 联合耦合道分析。 |
| **F** ($X(6600/6900/7100)$ & $f_2(2340)$) | $2^{++}$ 内部紧致模型细分（${}^5S_2$、$2_m^+$、Contact、$F\cdot F$、QM vs DQM）及适度 $D$ 波/分子混合 | **Gap F1–F3**：CMS `2506.07944` 仅做固定 $2_m^+$ 模板检验且无公开效率图；`2602.02252`（$315\text{ fb}^{-1}, \sim 7.7\text{k}$ 信号）未做角分析；$J/\psi\psi(2S)$ 仅 $386\pm 26$ 事例（不足分辨 ${}^3D_2$ 的 1.2k–2.2k 门槛）；**Gap F4**：BESIII `1602.01523` 未发表 $f_2(2340)\to\phi\phi$ 的 4 螺旋度振幅 | **CMS Run 2+3（$315\text{ fb}^{-1}$）**：释放一般 4 振幅逐共振拟合（可触及 $10\text{--}20\%\ D$ 波混合，1.4k–4.0k 标定例）并发布 $\rho_{\rm prod}$ 与 HEPData 效率映射；**BESIII（13 亿/100 亿 $J/\psi$）**：公布 $f_2(2340)\to\phi\phi$ 的 4 振幅与协方差，兑现双赝标量分析器 **$5.4\text{--}8.9\times$ 事例数节省**（$1067.9\times$ 3D Fisher 行列式增益）。 |

---

## 第四章 跨模块“原始观测量 vs 角分布/极化 vs QI 泛函”附加价值审计

为杜绝高能物理量子信息文献中常见的“将同一角分布的非线性变换当作新证据”或“用标量纠缠度替代原始振幅检验”的误区，下表系统对比四个模块的三层信息结构：

| 模块 | Layer 1（质量谱 / 总截面 / 跨道宽度） | Layer 2（原始螺旋度模比 / 极化截面 / 3D–5D 似然） | Layer 3（派生 QI 泛函：$\mathcal{N}, \mathcal{C}, I_3^{\max}, M_2$） | QI 相对 Layer 2 的附加统计信息与已知陷阱 |
| :--- | :--- | :--- | :--- | :--- |
| **`calibration`**<br>$\chi_{c0,1,2}\to\phi\phi$ & $\psi'\to\Lambda\bar\Lambda$ | 分支比与产额确定共振归属 | $x, (u_1,u_2), (\omega_1,\omega_2,\omega_4)$ 与 $(\alpha_\psi,\Delta\Phi, C_{ij})$ 构成全部充分统计量 | $\chi_{c0}$ 实证 $SU(3)\otimes SU(3)$ LU 优化将 $I_3$ 从 $1.776$ 救至 $2.296>2$；$\psi'\to\Lambda\bar\Lambda$ 复现 $3.7\sigma$ CHSH 违背；$\chi_{c2}$ 展示自旋-2 五态混态将 $\mathcal{N}$ 从 $0.984$（$M=0$）压低至 $0.043$ | **零额外自由度**（不可与 Layer 2 叠加 $\chi^2$）；但作为诊断工具揭示了高能混态退相干、LU 基选择必要性与 Perotti 符号陷阱。 |
| **通道 D**<br>$B^+\to K^+V_1V_2$ | 质量、宽度、同位旋破缺与辐射比 $\mathcal{R}_{\psi\gamma}$（在 D1 上提供 $5.8\text{--}6.8\sigma$ 结构拉力） | $(f_L,\cos\delta)$ 与 $(B_{21}/B_{01}, B_{22}/B_{01}, A_L)$ 是全部角分布信息的充分统计量 | Bohr 秩-2 定理给出精确天花板 $\mathcal{N}\le 1/2$（$1^{++}$）；$0^{++}$ 场强与接触算符均可维持强 $I_3>2.7$ | **严重折叠损失**：D1 中心值 $|\Delta\mathcal{N}|=0.0022$ 比 $|A_L|=0.0619$ 弱 **$28.7\times$**；D2 $X(4685)$（$f_D=10\%$）$\mathcal{N}$ 需 $1834$ 例 vs 5D 振幅 $103$ 例（差 **$17.9\times$**）；D3 $X(4500/4700)$ $\mathcal{N}$ 因 $f_L=1/3$ 折叠需 $9209/2249$ 例 vs 3D 联合 $34.0/15.2$ 例（差 **$271\times / 148\times$**）。 |
| **通道 E**<br>$e^+e^-\to D^{*+}D^{*-}$ | 总截面与 BESIII 深谷线形（驱动固定极点 `E2` vs `E3a` $\Delta\chi^2_{\rm BESIII}=68.0$） | $(f_{TT}, f_{TL}, f_{LL})$ 极化截面决定全部 7 类模型无关排除（$p_{\rm MC}=0.0010$）与 $>4.18\text{ GeV}$ 纯 $P$ 波排除 | 揭示 $Y(4230)$ $4.235\text{ GeV}$ 谷底出现 CGLMP 贝尔违背坍塌（$I_3^{\max}(\pi/2)=1.8196<2$ vs 阈区 $2.33\text{--}2.40$）；$\Theta=\pi/2$ 处 LU 不变量严格相位无关，$M_2$ 仍依赖非 Clifford 相位 $\delta_2$ | **折叠与相位盲区退化**：$\Theta=\pi/2$ 处 Belle $4.235\text{ GeV}$ 的 $\mathcal{N}=0.3199$ 与纯 ${}^5P_1$（$0.3052$）几乎重合（尽管 $f_{TL}=0.835$ vs $0.600$）；$\Theta=\pi/4$ 处因未测 $\Delta_\star\in[0,\pi]$，Belle $4.235\text{ GeV}$ 的 $\mathcal{N}$ 与 $I_3^{\max}$ 区间与纯 ${}^5P_1$、HQSS ${}^3S_1$ **完全重叠**。 |
| **通道 F**<br>$2^{++}\to J/\psi J/\psi, \phi\phi$ | Run 2+3 质量谱、$9.7\sigma/6.5\sigma$ 三峰干涉与径向 Regge 规律 | 3D/5D 联合似然是确立 $2^{++}$、排除 $0^{++}/1^{++}$ 模仿区与提取 4 振幅的唯一工具 | 纠正 `2412.13455` 秩-1 误用，证明非极化 $S$-波 $2^{++}$ 严格 PPT/可分（$\mathcal{N}=0, I_3^{\max}\le 1.03$），与 $0^{++}$（$I_3\ge 2.84$）形成鲜明对比；纯 $M=0$ 极化态涌现强贝尔违背（$I_3^{\max}\in[2.59,2.72]$） | **PPT 死区零信息**：全部 5 类紧致 $2^{++}$ 模型均位于非极化 PPT 核心（$\mathcal{N}\equiv 0$）内，纠缠度对紧致模型间内部结构区分的 Fisher 信息量为**精确零**；必须依赖 Layer 2 的 3D/5D 振幅似然（及 BESIII $\phi\phi$ 分析器增益）。 |

---

## 第五章 全仓库统计纪律与复现口径声明

1. **严格零重复计数：** 任何报告的排除显著度均只来自原始角分布/截面似然（Layer 2）或明确标注的单一派生统计量，绝不将原始 $\chi^2$ 与 QI 距离相加。
2. **明确区分“统计标度”与“实验发现功效”：** 各模块给出的局部 Fisher $N_{\rm eff}^{3\sigma}$ 与 3D LLR 标度均明确标注为理想或本底稀释下的局部方差代理，不替代包含探测器接受度、质量分辨与多共振相干系统的完整实验模拟。
3. **贝尔与魔术度物理解读边界：** 所有 CHSH $m_{12}$ 与 CGLMP $I_3^{\max}$ 均为重构自旋密度矩阵上的可达算符期望（非自由选基、类空间隔的无漏洞贝尔实验）；混合态 Weyl–Heisenberg $M_2$ 依赖计算基（纯 $R_y(\pi)$ 基 vs Jacob–Wick 基相差非 Clifford 对角相移，跨通道比较须统一基约定），不作为一般混合态的忠实魔术单调量。
4. **全链路确定性复现：** Phase 2 全部 4 个模块（`calibration`, `channel_d`, `channel_e`, `channel_f`）均已接入统一入口 [`run_all.py`](../run_all.py)，支持隔离 `--check` 无修改复现、严格有限 JSON 校验与 PNG 解码核验；全部 165 项自动化测试与 4 份符号验证脚本均在 `.venv/bin/python -I` 下清洁通过（详见 [`verification/final_audit_report.md`](../verification/final_audit_report.md)）。
