# 修订版复现与核查记录

**范围：** 基于上游 `9bba99459a00f82bef9950519828bfc9fbb11958` 的本地修订。本记录区分可执行的数值检验、数学反例和仍缺少的实验输入，取代上游不符合本次复现结果的全面认证声明。

## 原版为什么未通过

同版本依赖下，上游 45 个测试及六个计算阶段均返回成功，但隔离 `--check` 对 C 报出 45 处差异并以 1 退出。差异集中于 `H_C2_molecule_FSI_cal29`。例如未辨识的 $c_{\rm FSI}$ 从 3.0000 变成 2.1285；把这个任意相位带入盲标定未使用的相位测量后，所谓 42 项目标从 467.305 变成 431.667。其他主要 42 项拟合没有同等级的复现偏差。

修订将这个平坦方向从 29 分量拟合中移除，并验证更改输入相位及初始化相位不会改变该拟合。29 分量结果只比较 29 项，不转写成 42 项显著性。使用相位测量的 42 分量分支则保留该参数。比较时没有跳过任何生成字段，也未放宽默认容差。

## 修订版执行结果（2026-12-23）

本地重新生成全部输出，随后在未复制旧输出的临时目录重跑。两次执行均退出 0。完整的[隔离重算日志](run_all-check.log)保留实际数值、断言和执行时间，仅隐去本机路径并清除行尾空格。

- 测试共 **123 项通过**：共享库 47，A 通道 23，B 通道 28，C 通道 13，统计校准与运行入口 12。
- 7 个阶段均通过：pytest、独立基础检查、A 符号验证、A/B/C 数值计算、C 条件自助校准。
- 3 份输入和 4 份新生成结果均为有效 JSON。4 份结果在默认容差下与参考文件逐项相符。13 张 PNG 均重新生成并解码；另逐图检查了图例、坐标和数值标注。
- 用修订后的比较器回放上游冻结 C 与原版重跑 C，仍检出原先全部 45 处差异。另核对了中文报告的 7 组 A 基准、B 双极角与联合尺度、13 个 C 能点及全部 10 行拟合表。

## 验证协议

- 环境：CPython 3.12.13，NumPy 2.5.5、SciPy 1.18.1、SymPy 1.14.0、Matplotlib 3.11.2、mpmath 1.3.0、pytest 9.2.0。PNG 解码使用 Matplotlib 依赖的 Pillow 13.0.0。
- [统一入口](../run_all.py) 在临时副本中省去所选生产阶段的原 JSON 与 PNG。测试与计算只读取随附的文献输入。JSON 逐层核对键、列表长度、布尔值、整数、字符串、空值及浮点数。浮点使用 `math.isclose`，默认 `rtol=1e-4, atol=1e-6`；非有限值不通过。图件检查覆盖文件格式、解码和非空白，不做跨平台像素一致性承诺。
- 回归测试另模拟生产脚本返回成功却没有写出任何文件，以及损坏或纯色的 PNG；这些场景必须报错。`--only` 仅验证被选阶段，不代表全套通过。
- 逐项范围见 [检查清单](audit_checklist.md)；数表、统计工作模型和解释见 [中文结果报告](../report/02_verdict_and_gap_audit.md)。

## 关键数值复核

| 对象 | 本地复核结果 | 适用范围 |
|---|---|---|
| 共享库 | 改用自旋翻转重叠矩阵的奇异值计算并发度；C 的 200 组固定种子取样中，闭式与共享库最大并发度差从约 $1.65\times10^{-8}$ 降至约 $1.67\times10^{-15}$。 | 样本误差，不是全参数空间精度定理。 |
| A | 从分析器独立积分得到 23 矩，再代回逆式。81 个非极化纯 S 波混合点中，最大角矩差约 $2.78\times10^{-17}$；符号检验覆盖任意权重。 | 仅指定分析器与非相干混合模型；不否定保留产生角的其他检验。 |
| A 三角圈 | 校正阈下积分分段与实根对数分支。在 4.3382 GeV 的带电道，裸、单极和双极标量吸收部的相对误差分别约 $1.04,1.29,1.66$ 乘 $10^{-9}$。 | 只检验该点的标量 $\operatorname{Im}C_0$，不认证全部张量或耦合。 |
| B | 两通道合计 9212 个保留的扫描点（含不同扫描间重复点）逐点检查固定基、Schmidt 下界和 CGLMP 谱上界。原来两个场强扫描的最大可达值低于最大固定值的问题消失。 | 候选测量基是可达下界；网格极值不是全局证明。 |
| C | 分子盲标定的雅可比为 $29\times11$，数值秩 11；全拟合为 $42\times12$，数值秩 12。固定 Chen 的参数扣除为 0。 | 触界和弱方向仍会影响推断。 |
| 条件统计校准 | 两个 VMD 零模型各完成 999 组模拟；有界重拟合的原始目标与另一套派生 QI 统计量分别为 3 和 35 次越界。 | 有限模拟只刻画工作模型；未估计实验未知相关性。 |

独立 Wolfram 计算核对了反演权重、非极化纯 S 波混合谱、$M_2$ 斜率、固定基 CGLMP 极值与 Schmidt 等号反例、极角边缘分布、可分内角条件、顶点分波关系和模拟尾概率区间。Wolfram 不参与 Python 管线。重点文献与表号说明见 [来源索引](../literature/sources_index.md)，不是对所有字段的逐字核验。

## 证据边界

三条通道均保留 `BLOCKED_BY_INPUT_GAP`。此核查不提供跨平台逐比特复现保证、不认证任意模型的全局最优、不把重构贝尔值视为无漏洞实验，也不把拟合优度或派生量的距离当作微观结构排除。

---

## Phase 2 扩展集成与复现核查记录（2026-12-23）

**范围：** 在保持 Phase 1 全部结论与代码原貌不变的前提下，接入黄金实验全层析校准模块（`calibration/`）与三条奇特态新通道（`channel_d/`、`channel_e/`、`channel_f/`），统一扩展 [`run_all.py`](../run_all.py)（14 个阶段、7 份输入 JSON、8 份结果 JSON、28 张 PNG）、[`verification/test_runner.py`](test_runner.py)、[`literature/sources_index.md`](../literature/sources_index.md)、[`report/03_phase2_verdict_and_exclusion_audit.md`](../report/03_phase2_verdict_and_exclusion_audit.md) 与 [`README.md`](../README.md)。

### 1. 环境与测试统计

- **Linux 复现环境：** CPython 3.12.16（x86_64 Linux，OpenBLAS），NumPy 2.5.5、SciPy 1.18.1、SymPy 1.14.0、Matplotlib 3.11.2、mpmath 1.3.0、Pillow 13.0.0、pytest 9.2.0。
- **全库自动化测试共 165 项通过（0 失败，0 跳过）：**
  - Phase 1（123 项）：`common` 47、`channel_a` 23、`channel_b` 28、`channel_c` 13、`verification` 12；
  - Phase 2（42 项）：`calibration` 7、`channel_d` 20、`channel_e` 6、`channel_f` 9。
- **运行入口顺序改进（[`run_all.py`](../run_all.py)）：** 将 `qi_core_pytest` 置于符号与数值生产阶段之后，确保隔离 `--check` 在剥离旧输出后先重新生成 `results_*.json` 与 PNG，再由全部 165 项测试校验全新产物（避免依赖产物文件的测试出现缺失失败或跳过）。

### 2. Phase 2 隔离 `--check` 复现结果（`.venv/bin/python -I`）

由于单次命令时长限制（10 分钟），Phase 2 全部 9 项核心与扩展阶段分两批在隔离临时副本中执行，**全部以退出码 0 通过且与冻结参考 JSON 零差异**（默认容差 `rtol=1e-4, atol=1e-6`）：

| 隔离 `--check` 批次与阶段 | 状态 | 耗时 | JSON 差异与产物校验 |
| :--- | :---: | :---: | :--- |
| **批次 1**（总计 `457.55s`）：`verify_foundations` (`16.26s`) · `calibration_run` (`63.40s`) · `channel_d_symbolic` (`10.80s`) · `channel_d_run` (`68.41s`) · `channel_f_symbolic` (`22.22s`) · `channel_f_run` (`184.58s`) · `qi_core_pytest` (`91.14s`, **165/165 passed**) | **PASS** | `457.55s` | `results_cal.json`、`results_D.json`、`results_F.json` 全部 `[OK]` 零差异；10 份 JSON 有限有效；11 张 PNG 解码非空白。 |
| **批次 2**（总计 `337.25s`）：`channel_e_symbolic` (`19.55s`) · `channel_e_run` (`317.20s`) | **PASS** | `337.25s` | `results_E.json` `[OK]` 零差异；8 份 JSON（7 份输入 + `results_E.json`）有限有效；4 张 PNG 解码非空白。 |

### 3. Phase 2 关键模块核查摘要

| 模块 | 复核结论 | 核心核查要点 |
| :--- | :--- | :--- |
| **`calibration/`** | **`CALIBRATION_PASS`** | 逐字复现 BESIII `2301.12922v2` / `JHEP 05 (2023) 069`（$\chi_{c0}$ LU 优化恢复 $I_3^{\rm found}=2.2961>2$；$\chi_{c1}$ 玻色零检验 $\chi^2/2=4.063/2, p=0.1312$；$\chi_{c2}$ 非极化全相位盲性 $\le 1.2\times 10^{-14}$）与 BESIII `2509.15276v2` Tables S1–S4（$\bar{m}_{12}=1.266\pm 0.078\pm 0.049$，LRT $t_{\rm data}=12.308$、$Z=3.73\sigma$；Perotti SVD 审计 $1.317$）。 |
| **`channel_d/`** | D1 参数化排除 / D1–D3 内部结构 `BLOCKED_BY_INPUT_GAP` | 符号与数值验证 LHCb Eq. (2) 精确 $1/5$ 因子（$f_D=0.1797\%$）、Bohr 秩-2 定理（$\mathcal{N}\le 1/2$）、$T$-偶共轭盲性、混合分析器 3D 余维-2 非正则节点及 $0^{++}$ 负性折叠 $271\times/148\times$ 灵敏度损失；20/20 测试通过。 |
| **`channel_e/`** | 7 类单分波/HQSS 及 $>4.18$ GeV 纯 $P$ 波排除 / $Y(4230)$ 结构 `BLOCKED_BY_INPUT_GAP` | 符号验证纯 $P$ 波 $f_{TL}\le 3/5$、HQSS 9j/6j、$\Theta=\pi/2$ 闭式 $\mathcal{N}$ 及五角矩 $(M_1,M_2,M_3)$ 可逆性；跨三套协方差完成 999 次模型无关自助法与 99 次嵌套相干自助法；明确分离非 Clifford $M_2$ 的 $\delta_2$ 相位依赖；6/6 测试通过。 |
| **`channel_f/`** | $J^{PC}$ 与 $2^{++}$ 模仿区排除 / $2^{++}$ 内部结构 `BLOCKED_BY_INPUT_GAP` | 符号与数值验证 $2_m^+$ 精确 JHUGen 约定、非极化 ${}^5S_2$ 正十二面体 12 项可分分解（$\mathcal{N}=E_F=0$）、PPT 核心三不等式、CMS Fig. 6a 接受度 $11.1\times$ 放大及 150 组 MC 玩具验证（经验/CR 比 $1.01\text{--}1.07$）；9/9 测试通过。 |

### 4. Phase 1 既有基线在 Linux/OpenBLAS 下的跨平台说明

在未修改 Phase 1 任何代码文件（`channel_a/`、`channel_b/`、`channel_c/`、`verification/calibrate_channel_c.py`）的前提下，本 Linux x86_64 / OpenBLAS 环境下对 Phase 1 既有阶段的重跑核查结果如下：
- `qi_core_pytest`（原 123 项，现并入 165 项）、`verify_foundations`、`channel_a_symbolic`、`channel_a_run`（`results_A.json` 零差异）及 `channel_b_run`（`results_B.json` 零差异）全部严格通过；
- `channel_c_run` 所有物理拟合 $\chi^2$、参数与派生 QI 观测量与 macOS/Accelerate 冻结参考一致，但 `results_C.json` 存在 58 处仅限于优化器迭代元信息（`optimizer.nfev`、`status`、`optimality`）的跨 BLAS 平台差异；
- 既有 `verification/calibrate_channel_c.py` 在 macOS/Accelerate 上完成 999/999 次自助重拟合（见 [Phase 1 校验日志](run_all-check.log)），而在 Linux/OpenBLAS 下（无论 SciPy 1.18.1 + NumPy 2.5.5 还是 SciPy 1.17.1 + NumPy 2.4.4）均于第 795 次抽样处触及 `max_nfev=15000` 上限。此现象已如实记录，未改动 Phase 1 冻结校准代码。

