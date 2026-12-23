# 通道 D 解析推导：$B^+ \to K^+ X(J^{PC}) \to K^+ V_1(1^{--}) V_2(1^{--})$ 的零矢量极化与混合分析器量子信息结构

**范围：** PHYS-2026-001 — 通道 D（$B^+ \to K^+ (V_1 V_2)$ 统一分析）  
**三部分物理对象：**
- **D1（已有真实 5D 角分布数据 — A01）：** $B^+ \to K^+ X(3872)(1^{++}) \to K^+ J/\psi(\mu^+\mu^-)\,\rho^0(\pi^+\pi^-)$
- **D2（大相空间 $1^{++}$ — B07–B08）：** $B^+ \to K^+ X(4274)/X(4685)(1^{++}) \to K^+ J/\psi(\mu^+\mu^-)\,\phi(K^+K^-)$（与近阈 $X(4140)$ 对比）
- **D3（最高结构分辨杠杆 $0^{++}$ — B04–B05）：** $B^+ \to K^+ X(4500)/X(4700)(0^{++}) \to K^+ J/\psi(\mu^+\mu^-)\,\phi(K^+K^-)$

**原始文献数据：** [`literature/data_D.json`](../literature/data_D.json)（PDG 2025/2026，LHCb `1504.06339v2`、`2204.12597v2`、`2406.17006v2`、`2103.01803v2`、`1606.07898v2`、`2407.14301v2`，BESIII `1903.04695v2`，以及理论文献 `1606.03179v3`、`1606.05872v4`、`1607.01385v1`）。  
**符号证明脚本：** [`verify_symbolic_D.py`](verify_symbolic_D.py) · **共享 QI 核心库：** [`common/qi_observables.py`](../common/qi_observables.py)

---

## 1. 统一物理架构：纯张量对齐（$M_X = 0$）与混合矢量分析器

在无自旋衰变 $B^+(0^-) \to K^+(0^-) + X(J_X^{PC})$ 中，角动量守恒沿 $X$ 静止系内的 $-K^+$ 轴严格强制产生螺旋度：
$$M_X = \lambda_X = 0.$$
因此母态 $X$ 具有**零产生矢量极化**（$\langle \mathbf{J}_X \rangle = \mathbf{0}$），同时处于**最大张量对齐的纯态** $|J_X, M_X=0\rangle$。当在 $X$ 静止系内选定末态 $V_1 = J/\psi$ 的飞行方向 $\hat{z}'$（与 $-K^+$ 夹角为 $\theta_X$）并以 $B^+ \to K^+ X \to K^+ V_1 V_2$ 平面作为 $x'z'$ 平面时，给定衰变极角 $\theta_X$ 下的条件末态 $|\Psi(\theta_X)\rangle \in \mathbb{C}^3_{V_1} \otimes \mathbb{C}^3_{V_2}$ 构成**纯两三能级态（two-qutrit pure state）**：
$$\Psi_{\lambda_1, \lambda_2}(\theta_X) = \frac{1}{\sqrt{W_X(\theta_X)}}\, A_{\lambda_1,\lambda_2}\, d^{J_X}_{0,\,\lambda_1-\lambda_2}(\theta_X), \qquad W_X(\theta_X) = \sum_{\lambda_1,\lambda_2} |A_{\lambda_1,\lambda_2}|^2 \left[d^{J_X}_{0,\,\lambda_1-\lambda_2}(\theta_X)\right]^2.$$
需要强调：**仅在固定 $\theta_X$（五维联合角分布中直接可测）下条件末态为纯态**；若对 $\theta_X$ 积分，则得到混态。

末态两个矢量介子采用**混合宇称守恒自旋分析器（POVM）**：
- **$V_1 = J/\psi \to \mu^+\mu^-$（轻子对，$\Delta\lambda_\mu = \pm 1$）：**
  $$M_\psi(\theta_\psi, \phi_\psi) = \frac{3}{8\pi} \sum_{\Delta\lambda_\mu = \pm 1} \left|v_{\Delta\lambda_\mu}\right\rangle\left\langle v_{\Delta\lambda_\mu}\right|, \qquad (v_{\Delta\lambda_\mu})_{\lambda_1} = e^{+i\lambda_1\phi_\psi}\, d^1_{\lambda_1,\Delta\lambda_\mu}(\theta_\psi),$$
- **$V_2 = \rho^0/\omega \to \pi^+\pi^-$ 或 $\phi \to K^+K^-$（赝标量对，$\Delta\lambda_P = 0$）：**
  $$M_V(\theta_V, \phi_V) = \frac{3}{4\pi} \left|u\right\rangle\left\langle u\right|, \qquad (u)_{\lambda_2} = e^{+i\lambda_2\phi_V}\, d^1_{\lambda_2, 0}(\theta_V).$$

由 [`verify_symbolic_D.py`](verify_symbolic_D.py) 符号证明，两个分析器均满足完备归一与奇阶（矢量极化）完全盲区性质：
$$\int M_\psi(\Omega_\psi)\, d\Omega_\psi = I_3, \qquad \int M_V(\Omega_V)\, d\Omega_V = I_3, \qquad \mathrm{Tr}\!\left(M_\psi J_k\right) = \mathrm{Tr}\!\left(M_V J_k\right) = 0 \quad (k=x,y,z).$$
二者的本质差异在于极角分析本领：$\phi/ \rho^0 \to PP$ 的分析本领为 $\alpha_V = +1$（纵态 $\propto \cos^2\theta_V$、横态 $\propto \frac{1}{2}\sin^2\theta_V$），而 $J/\psi \to \mu^+\mu^-$ 为 $\alpha_\psi = -1/2$（纵态 $\propto \sin^2\theta_\psi$、横态 $\propto \frac{1}{2}(1+\cos^2\theta_\psi)$，横态永不归零）。

---

## 2. $1^{++} \to V_1(1^{--}) V_2(1^{--})$ 的宇称约束与 LHCb Eq. (2) 归一化核查

对 $J_X^{PC} = 1^{++}$ 衰变到两个不同矢量介子 $V_1(1^{--}) + V_2(1^{--})$（$J/\psi \neq \rho^0,\omega,\phi$，无全同玻色对称禁止 $S=1$）：
1. **宇称选择定则：** $P_X = P_1 P_2 (-1)^L \implies (-1)^L = +1 \implies L \in \{0, 2\}$。结合 $\vec{J}_X = \vec{L} + \vec{S}$ 与 $S \in \{0,1,2\}$，允许且仅允许三个 $(L,S)$ 分波：
   $$(L, S) \in \{(0,1)\ [{}^3S_1],\ (2,1)\ [{}^3D_1],\ (2,2)\ [{}^5D_1]\}.$$
2. **Jacob–Wick 宇称符号：**
   $$\eta_P = P_X P_1 P_2 (-1)^{s_1 + s_2 - J_X} = (+1)(-1)(-1)(-1)^{1+1-1} = -1 \implies A_{-\lambda_1, -\lambda_2} = -A_{\lambda_1,\lambda_2}.$$
   因此 **$A_{0,0} \equiv 0$ 严格恒为零**，且 $|\lambda_1-\lambda_2| \le 1 \implies A_{+1,-1} = A_{-1,+1} = 0$，仅余三个独立复螺旋度振幅 $(A_{1,1},\, A_{1,0},\, A_{0,1})$。

### 定理 1（LHCb `1504.06339` Eq. (2) 的精确 $1/5$ 归一化因子）

LHCb `1504.06339` Eq. (2) 将螺旋度耦合写为（**未包含**标准 Jacob–Wick 因子 $\sqrt{(2L+1)/(2J_X+1)}$）：
$$A_{\lambda_1,\lambda_2} = \sum_{L,S} B_{LS} \langle 1\lambda_1;\, 1(-\lambda_2) \mid S(\lambda_1-\lambda_2)\rangle \langle L0;\, S(\lambda_1-\lambda_2) \mid 1(\lambda_1-\lambda_2)\rangle.$$
直接展开 Clebsch–Gordan 系数得到精确关系（设 $a \equiv B_{01},\ b \equiv B_{21},\ c \equiv B_{22}$）：
$$A_{1,1} = -A_{-1,-1} = \frac{a}{\sqrt{2}} - \frac{b}{\sqrt{5}}, \qquad A_{1,0} = -A_{-1,0} = \frac{a}{\sqrt{2}} + \frac{b}{2\sqrt{5}} + \frac{\sqrt{3}}{2\sqrt{5}} c, \qquad A_{0,1} = -A_{0,-1} = \frac{a}{\sqrt{2}} + \frac{b}{2\sqrt{5}} - \frac{\sqrt{3}}{2\sqrt{5}} c.$$
计算该 $7 \times 3$ 系数矩阵 $C$ 的 Gram 矩阵（已由 [`verify_symbolic_D.py`](verify_symbolic_D.py) 精确验证）：
$$C^T C = \mathrm{diag}\!\left(3,\ \frac{3}{5},\ \frac{3}{5}\right).$$
因为五维角积分 $\int d\Omega\,|\mathcal{M}(\Omega)|^2 \propto \sum_{\lambda_1,\lambda_2} |A_{\lambda_1,\lambda_2}|^2$ 中所有交叉项严格正交消去，精确总率满足：
$$\sum_{\lambda_1,\lambda_2} |A_{\lambda_1,\lambda_2}|^2 = 3 |B_{01}|^2 + \frac{3}{5}\left(|B_{21}|^2 + |B_{22}|^2\right).$$
因而 LHCb `1504.06339` 定义的 $D$ 波份额 $f_D \equiv \int |\mathcal{M}_D|^2 d\Omega / \int |\mathcal{M}_{S+D}|^2 d\Omega$ 严格为：
$$f_D = \frac{|B_{21}|^2 + |B_{22}|^2}{5|B_{01}|^2 + |B_{21}|^2 + |B_{22}|^2} = \frac{|\tilde{B}_{21}|^2 + |\tilde{B}_{22}|^2}{|\tilde{B}_{01}|^2 + |\tilde{B}_{21}|^2 + |\tilde{B}_{22}|^2},$$
其中 $\tilde{B}_{LS} \equiv \sqrt{\frac{2J_X+1}{2L+1}}\, B_{LS}$ 为 LHCb `1606.07898` Eq. (14) 所采用的标准正交 Jacob–Wick 耦合（满足 $U_{\rm JW}^T U_{\rm JW} = I_3$）。

**数值核查（避免 $5\times$ 误算）：** 将 LHCb `1504.06339` 中心值 $|B_{21}|^2/|B_{01}|^2 = 0.002$、$|B_{22}|^2/|B_{01}|^2 = 0.007$ 代入：
- **精确值：** $f_D = \dfrac{0.009}{5.009} = \dfrac{9}{5009} \approx \mathbf{0.1797\%}$；
- **漏掉 $1/5$ 因子的错误值：** $0.009/1.009 \approx 0.892\%$（偏大近 5 倍！）。

在 95% C.L. 贝叶斯上限 $f_D \le 4\%$ 下，对应的精确耦合圆盘为：
$$\frac{|B_{21}|^2 + |B_{22}|^2}{|B_{01}|^2} \le \frac{5 f_D}{1 - f_D} = \frac{5}{24} \approx 0.20833.$$
同时可见，LHCb 报告的似然加权 $f_D$ 分布峰值 $0.4\%$ 高于点估计 $0.18\%$，正是四维复参数空间 $(B_{21}, B_{22})$ 体积元 $r_1 dr_1 r_2 dr_2$ 在原点附近的相空间权重所致。

---

## 3. Bohr 衰变面反射秩-2 定理与 $1^{++}$ 纠缠的二次压低

### 定理 2（Bohr 衰变面反射秩-2 定理）

定义关于 $x'z'$ 衰变面的 Bohr 反射算符 $Y = P e^{-i\pi J_y}$。初态 $|1^{++}, M_X=0\rangle$ 的反射本征值为 $Y_X = P_X (-1)^{J_X} = (+1)(-1) = -1$。对每个自旋-1 末态粒子（$P_i = -1$），在螺旋度基 $\{|+1\rangle, |0\rangle, |-1\rangle\}$ 下：
$$Y_i = -e^{-i\pi J_y} = \begin{pmatrix} 0 & 0 & -1 \\ 0 & 1 & 0 \\ -1 & 0 & 0 \end{pmatrix},$$
其本征基为反射奇态 $|H\rangle = \frac{|+1\rangle + |-1\rangle}{\sqrt{2}}$（$Y_i = -1$，1 维子空间 $\mathcal{H}_-$）与反射偶态 $|V\rangle = \frac{|+1\rangle - |-1\rangle}{\sqrt{2}},\ |0\rangle$（$Y_i = +1$，2 维子空间 $\mathcal{H}_+$）。

由于总反射守恒 $Y_1 \Psi(\theta_X) Y_2^T = -\Psi(\theta_X)$，条件纯态 $|\Psi(\theta_X)\rangle$ 严格落入正交直和子空间：
$$|\Psi(\theta_X)\rangle \in \left(\mathcal{H}_-^{(1)} \otimes \mathcal{H}_+^{(2)}\right) \oplus \left(\mathcal{H}_+^{(1)} \otimes \mathcal{H}_-^{(2)}\right).$$
因此，在基 $\{|H\rangle, |V\rangle, |0\rangle\}$ 下，振幅矩阵严格呈**分块反对角形式**，其两个非零项自动双正交，直接给出精确 Schmidt 分解：
$$|\Psi(\theta_X)\rangle = \frac{1}{\sqrt{W_X(\theta_X)}}\Big[ |H\rangle_1 \otimes \big(A_{1,1}\cos\theta_X\,|V\rangle_2 + A_{1,0}\sin\theta_X\,|0\rangle_2\big) + \big(A_{1,1}\cos\theta_X\,|V\rangle_1 - A_{0,1}\sin\theta_X\,|0\rangle_1\big) \otimes |H\rangle_2 \Big].$$

由此立即推导出以下四条精确结论（全部已在 [`verify_symbolic_D.py`](verify_symbolic_D.py) 中符号证明）：
1. **普适秩-2 与负性天花板：** 对任意复耦合 $(B_{01}, B_{21}, B_{22}) \in \mathbb{C}^3$ 与任意 $\theta_X$，恒有 $\det\Psi(\theta_X) \equiv 0$，第三 Schmidt 系数 $s_3 \equiv 0$，两非零 Schmidt 概率为：
   $$p(\theta_X) = \frac{S_1(\theta_X)}{S_1(\theta_X) + S_2(\theta_X)}, \qquad q(\theta_X) = \frac{S_2(\theta_X)}{S_1(\theta_X) + S_2(\theta_X)},$$
   其中 $S_1 = |A_{1,1}|^2\cos^2\theta_X + |A_{1,0}|^2\sin^2\theta_X$，$S_2 = |A_{1,1}|^2\cos^2\theta_X + |A_{0,1}|^2\sin^2\theta_X$。故条件负性严格受限于：
   $$\mathcal{N}(\theta_X) = \sqrt{p(\theta_X)\,q(\theta_X)} = \frac{1}{2}\sqrt{1 - (p - q)^2} \le \frac{1}{2}, \qquad S(\rho_{J/\psi}) \le \ln 2.$$
2. **精确 Schmidt 失衡公式与 $^3D_1$ 盲区：**
   $$S_1(\theta_X) - S_2(\theta_X) = 2\sqrt{\frac{3}{5}}\,\sin^2\theta_X\, \operatorname{Re}\!\left[\left(\frac{a}{\sqrt{2}} + \frac{b}{2\sqrt{5}}\right) c^*\right], \qquad |p - q| = \frac{|S_1 - S_2|}{S_1 + S_2}.$$
   当 $c = B_{22} = 0$（任意 $^3S_1 + ^3D_1$ 叠加态，无论 $|B_{21}/B_{01}|$ 与相位如何），严格有 $S_1 \equiv S_2 \implies p = q = 1/2 \implies \mathcal{N}(\theta_X) \equiv 1/2$！**即 $\mathcal{N}(\theta_X)$ 对 $^3D_1$ 振幅 $B_{21}$ 存在完全盲区（当 $B_{22}=0$ 时），且对 $B_{22}$ 的偏离仅在二阶出现：**
   $$\frac{1}{2} - \mathcal{N}(\theta_X) = \frac{1}{4}(p - q)^2 + \mathcal{O}\!\left((p-q)^4\right) \propto |B_{22}|^2.$$
3. **固定 $f_D$ 下 $\theta_X = 90^\circ$ 的精确最小负性定理：**
   在 $\theta_X = 90^\circ$ 固定 $f_D \in [0, 1/3]$（即 $|b|^2 + |c|^2 = R^2 = \frac{5 f_D}{1 - f_D}$，$a=1$），最小化 $\mathcal{N}(90^\circ)$ 等价于最大化 $t^2 = \frac{3|c|^2}{(\sqrt{10}-|b|)^2}$。驻点 $b^\star = -R^2/\sqrt{10}$ 给出 $t_{\max}^2 = \frac{3 f_D}{2 - 3 f_D}$，代入 $\mathcal{N} = \frac{1-t^2}{2(1+t^2)}$ 得到**严格闭式下界**：
   $$\mathcal{N}_{\min}(90^\circ;\, f_D) = \frac{1}{2} - \frac{3}{2} f_D \qquad \left(0 \le f_D \le \frac{1}{3}\right).$$
   在 LHCb 95% C.L. 上限 $f_D = 4\%$ 处，精确下界为 $\mathcal{N}_{\min}(90^\circ) = \frac{11}{25} = \mathbf{0.440000}$；在 $f_D = 1/3$ 处方能首次触及可分态 $\mathcal{N} = 0$。
4. **原始纵向极化线性探针的优势：** 对 $\theta_X$ 积分后的两矢量介子纵向极化分数为：
   $$f_L(J/\psi) = \frac{|A_{0,1}|^2}{|A_{1,1}|^2 + |A_{1,0}|^2 + |A_{0,1}|^2}, \qquad f_L(V_2) = \frac{|A_{1,0}|^2}{|A_{1,1}|^2 + |A_{1,0}|^2 + |A_{0,1}|^2}.$$
   在纯 $S$ 波（$B_{01}=1, B_{21}=B_{22}=0$）附近，$f_L(J/\psi) = f_L(V_2) = 1/3$，而其**和**与**差**分别对 $B_{21}$ 和 $B_{22}$ 具有**一阶线性灵敏度**：
   $$\left.\frac{\partial\,[f_L(J/\psi) + f_L(V_2)]}{\partial (\operatorname{Re} B_{21})}\right|_{S} = \frac{2\sqrt{10}}{15} \approx +0.4216, \qquad \left.\frac{\partial\,[f_L(J/\psi) - f_L(V_2)]}{\partial (\operatorname{Re} B_{22})}\right|_{S} = -\frac{2\sqrt{30}}{15} \approx -0.7303.$$
   这与 $\mathcal{N}$ 在纯 $S$ 波处一阶导数为零（纯二次响应）形成鲜明对比。

### 定理 3（混合宇称守恒分析器的 $T$-偶复共轭简并定理）

在 [`verify_symbolic_D.py`](verify_symbolic_D.py) 中我们证明了两个分析器均满足精确恒等式：
$$M_\psi(\theta_\psi, -\phi_\psi) = M_\psi(\theta_\psi, \phi_\psi)^* = Y_1 M_\psi(\theta_\psi, \phi_\psi) Y_1, \qquad M_V(\theta_V, -\phi_V) = M_V(\theta_V, \phi_V)^* = Y_1 M_V(\theta_V, \phi_V) Y_1.$$
结合母态反射协变性 $Y_1 \Psi(\theta_X) Y_1 = -\Psi(\theta_X)$，立得五维角分布的严格复共轭不变性：
$$W_{1^{++}}(B_{21}^*, B_{22}^*;\, \Omega) = \mathrm{Tr}\!\left[\rho^*(\theta_X)(M_\psi \otimes M_V)\right] = \mathrm{Tr}\!\left[\rho(\theta_X)(M_\psi^* \otimes M_V^*)\right] = \mathrm{Tr}\!\left[\rho(\theta_X)(Y_1 \otimes Y_1)(M_\psi \otimes M_V)(Y_1 \otimes Y_1)\right] = W_{1^{++}}(B_{21}, B_{22};\, \Omega).$$
**直接推论：**
1. 五维角分布存在精确离散符号简并 $(\phi_{21}, \phi_{22}) \leftrightarrow (-\phi_{21}, -\phi_{22})$；
2. 在实耦合切片 $\operatorname{Im} B_{21} = \operatorname{Im} B_{22} = 0$（包括纯 $S$ 波原点）上，$W_{1^{++}}$ 对虚部无一阶依赖，导致 $4 \times 4$ 笛卡尔 Fisher 矩阵沿 $(\operatorname{Im} B_{21}, \operatorname{Im} B_{22})$ 具有**两个精确零本征值**；
3. 仅当存在非零强相位时四个参数方局部可辨识，且虚部/相位方向的不确定度显著大于实部。

关于秩-2 态在 $3 \otimes 3$ 空间中的贝尔量：
- 在 $2 \times 2$ Schmidt 子空间内，Horodecki CHSH 精确为 $B_{\rm CHSH} = 2\sqrt{1 + 4\mathcal{N}^2} \in [2, 2\sqrt{2}]$；
- 在 $3 \otimes 3$ CGLMP 算符下，Schmidt 对齐傅里叶基给出 $I_3^{\rm Schmidt} = 4\mathcal{N} \le 2$（永不破缺经典界 $2$），而在全 $SU(3) \otimes SU(3)$ 局域幺正搜索下可达值 $I_3^{\rm found}$ 可超过 2（例如 $p=0.5$ 时 $I_3^{\rm found} \approx 2.296$，且随 $p$ 略非单调，在 $p \approx 0.61$ 附近达约 $2.32$），但这是重构态上的算符期望，并非无漏洞贝尔检验。

---

## 4. 大相空间 $1^{++}$ 的 $L=2$ 离心势垒对比（Part D2）

对 $1^{++} \to J/\psi\,\phi$，标准 $L=2$ Blatt–Weisskopf 离心势垒因子为：
$$D_R(q) = \frac{(q R)^4}{9 + 3(q R)^2 + (q R)^4}, \qquad q = \frac{\lambda^{1/2}(M_X^2, m_{J/\psi}^2, m_\phi^2)}{2 M_X}.$$
以强子半径 $R = 0.5\ \mathrm{fm} \approx 2.5339\ \mathrm{GeV}^{-1}$（并交叉检验 LHCb 名义值 $R = 3.0\ \mathrm{GeV}^{-1}$ 与分子尺度 $R = 1.0\ \mathrm{fm}$）计算：
- $X(4140)$（$M = 4118\ \mathrm{MeV}$）：$q = 50.17\ \mathrm{MeV}$，$D_{0.5} = 2.89 \times 10^{-5}$（近阈剧烈压低，与 $X(3872)$ 同属相空间受限区）；
- $X(4274)$（$M = 4294\ \mathrm{MeV}$）：$q = 534.87\ \mathrm{MeV}$，$D_{0.5} = 0.189$（相对 $X(4140)$ 放开 $6.5 \times 10^3$ 倍）；
- $X(4685)$（$M = 4684\ \mathrm{MeV}$）：$q = 1001.60\ \mathrm{MeV}$，$D_{0.5} = 0.594$（相对 $X(4140)$ 放开 $2.06 \times 10^4$ 倍！）。

因此 $X(4685) \to J/\psi\phi$ 彻底摆脱了近阈势垒压低，是检验 $1^{++}$ 奇特态 $D$ 波组分与 Bohr 秩-2 结构的理想平台。

---

## 5. $0^{++} \to J/\psi(\mu^+\mu^-)\,\phi(K^+K^-)$ 混合分析器精确理论（Part D3）

### 5.1 基准算符与无量纲相对论助推因子 $x$

对 $0^{++}(M_X) \to J/\psi(m_1)\,\phi(m_2)$，与通道 B 相同，采用纯 $R_y(\pi)$ 螺旋度基：
$$|\psi(f_L, \delta)\rangle = \sqrt{f_L}\,|0,0\rangle + \sqrt{\frac{1-f_L}{2}}\,e^{-i\delta}\left(|+1,+1\rangle + |-1,-1\rangle\right), \qquad x \equiv \frac{p_1 \cdot p_2}{m_1 m_2} = \frac{M_X^2 - m_1^2 - m_2^2}{2 m_1 m_2}.$$
四类零参数物理基准为：
1. **场强算符（$V_{1,\mu\nu} V_2^{\mu\nu}$）：** $z \equiv H_{00}/H_{++} = 1/x \implies f_L^{\rm FS} = \dfrac{1}{1 + 2x^2}$，$\delta = 0$；
2. **纯 $S$ 波（$L=0, S=0$）：** $z = 1 \implies f_L^{\rm S} = \dfrac{1}{3}$，$\delta = 0$（最大纠缠三能级态，$\mathcal{N}=1,\ S=\ln 3,\ M_2=0$）；
3. **协变接触算符（$V_{1,\mu} V_2^\mu$，对应 $2S$ 标量四夸克 Fierz 矢量流 `1606.05872` 与 $\psi'\phi$ $S$ 波再散射 `1607.01385`）：** $z = x \implies f_L^{\rm CT} = \dfrac{x^2}{x^2 + 2}$，$\delta = 0$；
4. **纯 $D$ 波（$L=2, S=2$，对应 $D$ 波 $cs\bar{c}\bar{s}$ 四夸克 `1606.03179` 极小 $S$ 波重叠极限）：** $z = -2 \implies f_L^{\rm D} = \dfrac{2}{3}$，$\delta = \pi$（$\mathcal{N} = 5/6$）。

因为 $X(4500)$（$x = 1.4866$）与 $X(4700)$（$x = 1.8060$）远离 $J/\psi\phi$ 阈值，其助推因子显著大于通道 B 的 $f_0(2100) \to \phi\phi$（$x = 1.1115$）乃至 $f_0(1710) \to \omega\omega$（$x = 1.4514$），从而拉开了极大的 $f_L$ 间距。然而，负性 $\mathcal{N}(f_L) = \frac{1-f_L}{2} + \sqrt{2 f_L (1-f_L)}$ 关于 $f_L = 1/3$ 折叠对称，在近阈展开下 $\mathcal{N}(f_L^{\rm FS}) - \mathcal{N}(f_L^{\rm CT}) = \frac{2}{9}\epsilon^3 + \mathcal{O}(\epsilon^4)$（$\epsilon = x - 1$），即便在 $x = 1.487$ 的 $X(4500)$ 处仍把 $\Delta f_L = 0.3404$ 压缩成 $\Delta \mathcal{N} = 0.01255$（**27.1 倍折叠损失**！）。

### 5.2 混合分析器精确三维角分布与余维-2 节点

采用与通道 B 完全一致的共享方位角约定 $\chi \equiv \phi_1 - \phi_2^{\rm global}$（其中 $V_1 = J/\psi$ 沿 $+\hat{z}$、$V_2 = \phi$ 沿 $-\hat{z}$ 且采用纯 $R_y(\pi)$ 极化基，$\hat{n}_1 = (s_1\cos\phi_1, s_1\sin\phi_1, c_1)$，$\hat{n}_2 = (s_2\cos\phi_2^{\rm global}, s_2\sin\phi_2^{\rm global}, -c_2)$，对应的旋转系方位角满足 $\phi_2^{\rm rot} = \pi - \phi_2^{\rm global} \implies \phi_1 + \phi_2^{\rm rot} = \chi + \pi$）。将 $\phi \to K^+K^-$ 顶点收缩到 $J/\psi$ 有效极化矢量 $\vec{v} \equiv \sum_\lambda H_{\lambda\lambda}\vec{\varepsilon}_1^*(\lambda)(\vec{\varepsilon}_2^*(\lambda)\cdot\hat{n}_2)$ 上，由无极化 $J/\psi \to \mu^+\mu^-$ QED 衰变张量 $\frac{1}{2}(I - \hat{n}_1\hat{n}_1^T)$ 立得：
$$|\mathcal{M}_{\rm mixed}|^2 \propto |\vec{v}|^2 - |\vec{v}\cdot\hat{n}_1|^2 = f_L c_2^2 + \frac{1-f_L}{2} s_2^2 - \left|\sqrt{f_L}\,c_1 c_2 - \sqrt{\frac{1-f_L}{2}}\,e^{-i\delta}\,s_1 s_2\cos\chi\right|^2.$$
此式与 Wigner-$D$ 螺旋度求和已在 [`verify_symbolic_D.py`](verify_symbolic_D.py) 中证明严格恒等，给出归一化三维角分布（$c_1 = \cos\theta_\psi,\ c_2 = \cos\theta_\phi,\ s_i = \sqrt{1-c_i^2}$）：
$$W_{\rm 3D}^{\rm mixed}(c_1, c_2, \chi) = \frac{9}{16\pi}\left[ f_L\, s_1^2 c_2^2 + \frac{1-f_L}{4}\, s_2^2\left(1 + c_1^2 - s_1^2 \cos 2\chi\right) + \sqrt{2 f_L (1-f_L)}\cos\delta\; c_1 s_1 c_2 s_2 \cos\chi \right].$$
可等价地写成**显正平方和形式**：
$$W_{\rm 3D}^{\rm mixed}(c_1, c_2, \chi) = \frac{9}{16\pi}\left[ \left(\sqrt{f_L}\,s_1 c_2 + \cos\delta\sqrt{\frac{1-f_L}{2}}\, c_1 s_2 \cos\chi\right)^2 + (1-\cos^2\delta)\frac{1-f_L}{2}\, c_1^2 s_2^2 \cos^2\chi + \frac{1-f_L}{2}\, s_2^2 \sin^2\chi \right].$$

**与通道 B 双赝标量对（$PP$–$PP$）分析器的精确对比：**
1. **边际双极角分布（积分 $\chi$）：**
   $$W_{\rm polar}^{\rm mixed}(c_1, c_2) = \frac{9}{8}\left[ f_L (1-c_1^2) c_2^2 + \frac{1-f_L}{4}(1+c_1^2)(1-c_2^2) \right].$$
   由于 $J/\psi \to \mu^+\mu^-$ 分析本领 $\alpha_\psi = -1/2$，混合分析器的单事例极角 Fisher 信息约为通道 B $PP$–$PP$ 的 $72\%$（对应局部方差比约 $1.38\times$）。
2. **精确角矩公式（三个 $J/\psi$ 相关矩相对通道 B $PP$–$PP$ 全部变号且减半）：**
   因 $J/\psi\to\mu^+\mu^-$ 衰变张量 $\frac{1}{2}(I - \hat{n}_1\hat{n}_1^T)$ 的无迹 2 阶部分严格等于 $V\to PP$ 张量 $\hat{n}_1\hat{n}_1^T$ 的 **$-\frac{1}{2}$ 倍**，在共享角度约定 $\chi = \phi_1 - \phi_2^{\rm global}$ 下，全部三个依赖 $J/\psi$ 的角矩均严格满足相对 $PP$–$PP$ 乘以 $-\frac{1}{2}$：
   $$\langle P_2(\cos\theta_\psi)\rangle = \frac{1 - 3 f_L}{10} = -\frac{1}{2}\langle P_2(\cos\theta_\phi)\rangle, \qquad \langle P_2(\cos\theta_\phi)\rangle = \frac{3 f_L - 1}{5},$$
   $$\langle \cos 2\chi \rangle = -\frac{1 - f_L}{4}, \qquad \langle 4 c_1 s_1 c_2 s_2 \cos\chi \rangle = +\frac{4}{25}\sqrt{2 f_L (1-f_L)}\cos\delta.$$
   （对比通道 B $PP$–$PP$ 的 $+\frac{1-f_L}{2}$ 与 $-\frac{8}{25}\sqrt{2f_L(1-f_L)}\cos\delta$，两个方位角干涉矩均严格变号且幅度减半；该符号决定实验对 $\delta=0$ 接触态与 $\delta=\pi$ 纯 $D$ 波态的辨识，切不可因 $\chi \to \chi+\pi$ 的隐含平移而颠倒！）
3. **纯信号边界节点的正则性（余维-2 vs 余维-1）：**
   在通道 B（$PP$–$PP$）中，当 $p_{\rm sig}=1$ 且 $|\cos\delta|=1$ 时零点构成三维空间内的**二维曲面（余维-1）**，导致 $I_{\cos\delta,\cos\delta}$ 代数发散。在通道 D 混合分析器中，非相干项 $\frac{1-f_L}{2}s_2^2\sin^2\chi$ 抬升了该曲面，但当 $\chi \in \{0,\pi\}$ 且 $\sqrt{f_L}\,s_1 c_2 = \mp\sqrt{\frac{1-f_L}{2}}\,c_1 s_2$ 时，$\Delta\lambda_\mu = +1$ 与 $-1$ 两振幅仍同时为零，形成**一维节点曲线（余维-2）**。因此 $I_{\cos\delta,\cos\delta}$ 在纯信号边界 $p_{\rm sig}=1,\ |\cos\delta|=1$ 仍呈对数发散（非正则），而 $I_{f_L,f_L}$ 保持有限；与通道 B 一致，本工作不对该非正则边界做截断或网格正则化，而仅对任意有本底样本（如 LHCb 实际纯度 $p_{\rm sig}=0.94$）或内点相位（$|\cos\delta|<1$）给出收敛的二维联合 Fisher 度量。
