# PHYS-2026-001：奇特强子末态量子信息的三通道检验

**核心结论：现有分析没有成功排除任何一个候选态的内部结构解释。** 三条通道的结构判定均为 `BLOCKED_BY_INPUT_GAP`。这不意味着所有模型都符合数据：实验可以约束特定振幅或参数组，但同一候选结构可以对应多种振幅。

以 $\psi(4660)$ 为例，[通道 C 的重拟合](channel_c/verdict_C.md) 显示，Chen 已发表的固定 VMD 参数组主要在相位上与数据不符。允许重拟合后，相位项对 $\chi^2$ 的贡献从 187.19 降至 9.21。单共振加平滑背景和受限实顶点模型也有明显失配，但不能据此排除紧致四夸克或强子粲偶素。原版的排除显著度及撤回理由见[修订报告](report/02_verdict_and_gap_audit.md#why-no-exclusion)。

| 通道 | 能从现有输入得到什么 | 仍然缺什么 |
|---|---|---|
| [A：五夸克衰变](channel_a/verdict_A.md) | 在单个 $1/2^-$ 模型内反演 23 个可测矩；非极化时仍能测相位正弦。 | 该分析器区分不了所设非极化纯 S 波双峰的混合权重。需要螺旋度、产生角或其他自旋信息。 |
| [B：标量到双矢量](channel_b/verdict_B.md) | 比较场强算符、接触项及三维约化交换核。局域幺正搜索给出可达值。 | 相对振幅先验能改变模型带的重叠，缺少目标分波的联合螺旋度拟合。 |
| [C：粲重子对](channel_c/verdict_C.md) | 由 16 个截面和 13 对极化分量检验指定模型。相位余弦分支不影响研究的 QI 标量。 | 29 分量标定不识别分子模型的末态相位；缺少联合协方差和独立的共振顶点约束。 |

CHSH 与 CGLMP 是模型或重构态上的贝尔算符期望，不是无漏洞贝尔实验。原始观测与其量子信息（QI）变换不能作为两组独立数据叠加。混合态的 $M_2$ 是指定算符基下的诊断量。

## 复现

在本目录使用 CPython 3.12，按 [requirements.txt](requirements.txt) 安装固定版本。复现不需要联网下载实验数据或使用 Wolfram。

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

```bash
.venv/bin/python -I run_all.py --check
```

`--check` 在临时副本中排除所选阶段的旧输出，运行测试、基础交叉检验、A 符号检验、A/B/C 三个计算阶段和 C 统计校准。随后解析三份输入，比较四份新生成的结果 JSON，并验证、解码 13 张新图。浮点默认容差为 `rtol=1e-4, atol=1e-6`，整数与布尔值按类型及取值核对。此处不承诺跨系统逐字节相同或 PNG 像素级匹配。去掉 `--check` 会在本地重新生成并覆盖相应输出。

只跑测试可用：

```bash
.venv/bin/python -I run_all.py --check --only qi_core_pytest
```

## 阅读顺序

- [中文解析推导](report/01_analytical_derivations.md) · [修订结果与证据边界](report/02_verdict_and_gap_audit.md)
- [输入来源与版本](literature/sources_index.md) · [检查清单](verification/audit_checklist.md) · [复现记录](verification/final_audit_report.md) · [完整校验日志](verification/run_all-check.log)
- [A 结果](channel_a/results_A.json) · [B 结果](channel_b/results_B.json) · [C 结果](channel_c/results_C.json) · [C 条件统计校准](verification/calibration_C.json)
- [共享库](common/qi_observables.py) · [统一入口](run_all.py) · [基础交叉检验](verification/verify_foundations.py) · [校准脚本](verification/calibrate_channel_c.py)

**与上游结果格式的差别：** `I3_max` 为兼容保留，表示找到的可达值。B 的 `polar_only_fL_N_eff` 单独计算双极角信息；在非正则节点，联合估计与其传播量为 `null`。C 的 `cal29` 只报告参与标定的 29 项，固定参数基准不扣除拟合参数。原始数据表和历史键名未改，修订说明优先于旧注释。
