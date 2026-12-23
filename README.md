# PHYS-2026-001：奇特强子末态量子信息的六通道检验与实验全层析校准

**核心结论：现有分析没有成功仅凭末态自旋关联或量子信息（QI）观测量排除任何候选奇特态的整类内部微观结构解释。**
- **Phase 1（通道 A/B/C）：** 三条基准通道的结构判定均为 `BLOCKED_BY_INPUT_GAP`。这不意味着所有模型都符合数据：实验可以约束特定振幅或参数组，但同一候选结构可以对应多种振幅。
- **Phase 2（黄金实验校准 + 通道 D/E/F）：**
  1. 两套核心密度矩阵与 QI 计算管线（$3\otimes 3$ 双矢量与 $2\otimes 2$ 重子对）已通过 BESIII $\chi_{c0,1,2}\to\phi\phi$ 与 $\psi(3686)\to\Lambda\bar{\Lambda}$ 全层析数据端到端校准（`CALIBRATION_PASS`）。
  2. 在真实角分布与极化数据上，通道 D1、E、F 分别确立了多项经校准的**特定量子数、单分波/精确 HQSS 极限或固定参数化模型排除**（`EXCLUSION_SUPPORTED_FOR_PARAMETRIZATION`），但**针对整类微观内部结构（分子态 vs 紧致四夸克 vs 混杂/常规粲偶素）的判定仍均为 `BLOCKED_BY_INPUT_GAP`**。

以 $\psi(4660)$ 为例，[通道 C 的重拟合](channel_c/verdict_C.md) 显示，Chen 已发表的固定 VMD 参数组主要在相位上与数据不符。允许重拟合后，相位项对 $\chi^2$ 的贡献从 187.19 降至 9.21。单共振加平滑背景和受限实顶点模型也有明显失配，但不能据此排除紧致四夸克或强子粲偶素。原版的排除显著度及撤回理由见[Phase 1 修订报告](report/02_verdict_and_gap_audit.md#why-no-exclusion)。

## Phase 1：三条基准通道（A / B / C）

| 通道 | 裁决 | 能从现有输入得到什么 | 仍然缺什么 |
|---|---|---|---|
| [A：五夸克衰变](channel_a/verdict_A.md) | `BLOCKED_BY_INPUT_GAP` | 在单个 $1/2^-$ 模型内反演 23 个可测矩；非极化时仍能测相位正弦。 | 该分析器区分不了所设非极化纯 S 波双峰的混合权重。需要螺旋度、产生角或其他自旋信息。 |
| [B：标量到双矢量](channel_b/verdict_B.md) | `BLOCKED_BY_INPUT_GAP` | 比较场强算符、接触项及三维约化交换核。局域幺正搜索给出可达值。 | 相对振幅先验能改变模型带的重叠，缺少目标分波的联合螺旋度拟合。 |
| [C：粲重子对](channel_c/verdict_C.md) | `BLOCKED_BY_INPUT_GAP` | 由 16 个截面和 13 对极化分量检验指定模型。相位余弦分支不影响研究的 QI 标量。 | 29 分量标定不识别分子模型的末态相位；缺少联合协方差和独立的共振顶点约束。 |

## Phase 2：实验全层析校准与通道 D / E / F

| 模块 / 通道 | 特定参数化 / 校准裁决 | 全类微观结构裁决 | 关键物理与统计结论（详见 [Phase 2 总裁决](report/03_phase2_verdict_and_exclusion_audit.md)） |
|---|---|---|---|
| [实验校准：`calibration/`](calibration/verdict_cal.md)<br>$\chi_{c0,1,2}\to\phi\phi$ & $\psi'\to\Lambda\bar{\Lambda}$ | **`CALIBRATION_PASS`** | —（常规粲偶素） | 逐位复现 BESIII `2301.12922v2`（$\chi_{c0}$ LU 优化将 $I_3$ 从 $1.776$ 救至 $2.296>2$；$\chi_{c1}$ 玻色零检验 $p=0.1312$；$\chi_{c2}$ 非极化全相位盲性）与 `2509.15276v2`（$\bar{m}_{12}=1.266\pm 0.078\pm 0.049$，LRT $3.73\sigma$ vs $3.7\sigma$；Perotti SVD 审计 $1.317$）。 |
| [D：$B^+\to K^+(V_1V_2)$](channel_d/verdict_D.md)<br>$X(3872)$、$X(4274/4685)$、$X(4500/4700)$ | D1：**`EXCLUSION_SUPPORTED_FOR_PARAMETRIZATION`**<br>D2–D3：`BLOCKED_BY_INPUT_GAP` | **`BLOCKED_BY_INPUT_GAP`** | LHCb `1504.06339v2` 排除 $X(3872)$ $J^{PC}\ne 1^{++}$（$>16\sigma$）及 $f_D>4\%$（95% CL；精确 $1/5$ 因子给出中心 $f_D=0.1797\%$）；Bohr 秩-2 约束使 $J/\psi\rho^0$ 自旋无法辨别内部结构。$0^{++}$ $X(4500/4700)$ 具最高杠杆（3D 联合 $N_{\rm eff}^{3\sigma}=34/15$），但误用 $\mathcal{N}$ 因 $f_L=1/3$ 折叠损失 $271\times/148\times$。 |
| [E：$e^+e^-\to D^{*+}D^{*-}$](channel_e/verdict_E.md)<br>$Y(4230)/\psi(4040,4160,4415)$ | **`EXCLUSION_SUPPORTED_FOR_PARAMETRIZATION`** | **`BLOCKED_BY_INPUT_GAP`** | Belle `1707.09167v2` + BESIII `2112.06477v1` 以 999 次条件自助法跨三套协方差模型排除全部 7 类单分波/精确 HQSS 假说（$p_{\rm MC}=0.0010$）及 $>4.18$ GeV 纯 $P$ 波界限（$p_{\rm MC}=0.001\text{--}0.023$）；固定 PDG 三态 vs $+Y(4230)$ 得 $\Delta\chi^2=102.51$（$p_{\rm MC}=0.0100$），但放开三极点（`E2_Conv_FloatMG`）即可达 $\chi^2=162.16/172$ 阻断单道极点计数。$4.235$ GeV 出现 CGLMP 违背坍塌（$I_3^{\max}=1.820<2$）。 |
| [F：$2^{++}\to J/\psi J/\psi, J/\psi\psi(2S)$](channel_f/verdict_F.md)<br>$X(6600/6900/7100)$ + $f_2(2340)\to\phi\phi$ | **`EXCLUSION_SUPPORTED_FOR_PARAMETRIZATION`** | **`BLOCKED_BY_INPUT_GAP`** | CMS `2506.07944v2`（固定 $2_m^+$）排除 $0^-/1^-/2^-$（$3.2\text{--}7.2\sigma$）、$1^+$（$2.6\sigma$）、$0^{++}$（$\ge 2.2\sigma$）及 $A_{+-}$-压低模仿区；纠正 `2412.13455` 秩-1 误用，证明非极化 ${}^5S_2$ 严格可分（$\mathcal{N}=E_F=0$）且全部紧致 $S$-波模型位于 PPT 死区（唯纯 $M=0$ 违背贝尔不等式 $I_3^{\max}\in[2.59,2.72]$）；揭示 Fig. 6a 由接受度主导（$11.1\times$ 放大）及 $\phi\phi$ 分析器 $5.4\text{--}8.9\times$ 事例数优势。 |

CHSH 与 CGLMP 是模型或重构态上的贝尔算符期望，不是无漏洞贝尔实验。原始观测与其量子信息（QI）变换不能作为两组独立数据叠加。混合态的 $M_2$ 是指定算符基下的诊断量（纯 $R_y(\pi)$ 基与 Jacob–Wick 基相差非 Clifford 对角相移，跨通道比较须统一基约定）。

## 复现

在本目录使用 CPython 3.12，按 [requirements.txt](requirements.txt) 安装依赖。复现不需要联网下载实验数据或使用 Wolfram。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

全仓库隔离复现（Phase 1 + Phase 2 共 14 个阶段，核验 7 份输入 JSON、8 份结果 JSON、28 张 PNG 与 165 项测试）：

```bash
.venv/bin/python -I run_all.py --check
```

仅运行 Phase 2 完整隔离复现（基础检查 + 校准 + D/E/F 符号与数值管线 + 全库 165 项 pytest）：

```bash
.venv/bin/python -I run_all.py --check --only verify_foundations calibration_run channel_d_symbolic channel_d_run channel_e_symbolic channel_e_run channel_f_symbolic channel_f_run qi_core_pytest
```

只跑全库 165 项测试可用：

```bash
.venv/bin/python -I run_all.py --check --only qi_core_pytest
```

`--check` 在临时副本中排除所选阶段的旧输出，按顺序先执行所选符号/数值生产阶段，再执行 `qi_core_pytest` 检验新生成的产物，随后解析 7 份输入 JSON，按默认容差（`rtol=1e-4, atol=1e-6`，整数与布尔值精确核对）比较新生成的结果 JSON，并验证、解码所选 PNG。此处不承诺跨系统逐字节相同或 PNG 像素级匹配（注：Phase 1 通道 C 参考日志于 macOS/Accelerate 冻结，在 Linux/OpenBLAS 环境下 `results_C.json` 的优化器步数元信息及 `calibrate_c` 第 795 次自助抽样存在跨 BLAS 平台敏感性，详见[复现记录](verification/final_audit_report.md)）。去掉 `--check` 会在本地重新生成并覆盖相应输出。

## 阅读顺序

- **总报告：** [Phase 1 中文解析推导](report/01_analytical_derivations.md) · [Phase 1 修订结果与证据边界](report/02_verdict_and_gap_audit.md) · [Phase 2 总裁决与排除边界审计](report/03_phase2_verdict_and_exclusion_audit.md)
- **溯源与审计：** [输入来源与版本](literature/sources_index.md) · [检查清单](verification/audit_checklist.md) · [复现记录](verification/final_audit_report.md) · [Phase 1 校验日志](verification/run_all-check.log)
- **Phase 1 结果：** [A 结果](channel_a/results_A.json) · [B 结果](channel_b/results_B.json) · [C 结果](channel_c/results_C.json) · [C 条件统计校准](verification/calibration_C.json)
- **Phase 2 推导与结果：** [校准推导](calibration/derivation_cal.md) / [校准结果](calibration/results_cal.json) · [D 推导](channel_d/derivation_D.md) / [D 结果](channel_d/results_D.json) · [E 推导](channel_e/derivation_E.md) / [E 结果](channel_e/results_E.json) · [F 推导](channel_f/derivation_F.md) / [F 结果](channel_f/results_F.json)
- **核心代码：** [共享库](common/qi_observables.py) · [统一入口](run_all.py) · [基础交叉检验](verification/verify_foundations.py) · [C 校准脚本](verification/calibrate_channel_c.py)

**与上游结果格式的差别：** `I3_max` 为兼容保留，表示找到的可达值。B 的 `polar_only_fL_N_eff` 单独计算双极角信息；在非正则节点，联合估计与其传播量为 `null`。C 的 `cal29` 只报告参与标定的 29 项，固定参数基准不扣除拟合参数。原始数据表和历史键名未改，修订说明优先于旧注释。
