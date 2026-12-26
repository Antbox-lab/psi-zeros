# 局部白化压得住 kNN 图的抖动吗：脊线唯一性是开关

ANTBOX LAB 知 & 珩 丨 2026-12-26

---

**摘要**　kNN 图在数据变形下会换邻居。本文先把"换邻居"做成一个可机核的读数——毛：一列 40 帧、沿单一坐标拉伸 10 倍的变形下，每个点累计"首次成为邻居"的个数，取全点均值；\(c=\text{毛}/k\) 是它的归一化形式。然后在 \(n{=}600\)、\(k{=}12\) 的六组合成流形上，把 kNN 的度规由欧氏换为**局部马氏**（每点用 \(k_0{=}24\) 邻域估局部协方差 \(S_i\)，按 \(d_M^2=(x_j-x_i)^{\!\top}S_i^{-1}(x_j-x_i)\) 重取邻居），问一句：毛降不降。读数：薄环面（2D，\(w{=}0.05\)）降 27.8%，中厚降 8.8%，厚（\(w{=}0.35\)）降 1.1%；三维内部翻转方向（\(w{=}0.15\) 降 5.9%，到 \(w{=}0.35\) 转为升 5.0%）；四维升 10.3%。经验判据来自四个人造件：**在本文这四个构造里，明显下降只出现在 1 维切空间那两件（25.0%–27.8%；在本文测试的两档曲率下，两个 1 维构造都出现明显下降，两档读数处在相近量级）；2 维切空间两件接近不变：零曲率薄板升 6.9%，球壳仅降 1.0%。这提示方向唯一性可能与明显收益相关，但四件里球壳并非"不下降"，只是接近零；本文只测四个构造，不构成对一般流形的结论。** 由此否掉一条直觉——"局部椭球越扁降越多"不成立：全场最扁的两件（扁度 0.021、0.014）正是降幅为负与近零的两件。另报两个敏感量：正则 \(\varepsilon\) 从 \(10^{-9}\) 到 \(10^{-4}\) 毛读数不动（27.8%），\(10^{-3}\) 才掉到 23.4%；而局部协方差的邻域数 \(k_0\) 敏感得多，\(k_0\in[18,32]\) 内判据成立且方向一致，\(k_0{=}48\) 时三件人造件全部翻号。故本文的结论都附一个窗口：\(k_0{=}24\)、\(\varepsilon\le10^{-4}\)。

**关键词**　kNN 图；局部马氏度规；局部白化；切空间维数；邻域稳定性

**MSC 分类号**　62H30（主）；68T05，68R10（次）

---

## Abstract

Nearest-neighbour graphs change their edges under deformation of the data. We turn "changing edges" into a machine-checkable readout, the *hair* \(\mathcal{H}\): over a 40-frame deformation that stretches a single coordinate by a factor of 10, count for every point the number of neighbours that become neighbours for the first time, and average over points; \(c=\mathcal{H}/k\) normalises it. On six synthetic manifolds with \(n=600\), \(k=12\), we replace the Euclidean metric of the kNN graph by a *local Mahalanobis* one — each point estimates a local covariance \(S_i\) from its \(k_0=24\) Euclidean neighbours and re-selects its \(k\) neighbours under \(d_M^2=(x_j-x_i)^{\!\top}S_i^{-1}(x_j-x_i)\) — and ask whether the hair drops. It does on thin 2-D annuli (27.8% at \(w=0.05\), 8.8% at \(w=0.15\), 1.1% at \(w=0.35\)), flips direction in 3-D (a 5.9% fall at \(w=0.15\), then a 5.0% rise at \(w=0.35\); positive values below always mean the hair falls), and rises 10.3% in 4-D. Four constructed cases give an empirical criterion: in these four constructions a substantial fall appears only for the two 1-D tangent-space cases (25.0–27.8%; at the two curvatures tested here both fall substantially, and the two readings sit at comparable magnitude), whereas the two 2-D cases stay close to unchanged: the zero-curvature plate *rises* by 6.9% and the sphere shell falls by only 1.0%. This points to uniqueness of the along-manifold direction as being associated with a substantial benefit, but the shell is not a case of "no fall" — it is merely close to zero; four constructions are not a theorem about general manifolds. This refutes a natural guess — "the flatter the local ellipsoid, the larger the gain": the two flattest cases (flatness 0.021, 0.014) are exactly the two with negative or near-zero gain. Two sensitivities are reported: the regulariser \(\varepsilon\) leaves the readout untouched from \(10^{-9}\) to \(10^{-4}\) (27.8%) and only at \(10^{-3}\) drags it to 23.4%; the neighbourhood size \(k_0\) used for the local covariance is far more sensitive — the criterion holds with consistent sign for \(k_0\in[18,32]\), and at \(k_0=48\) all three constructed cases change sign. Every claim below therefore carries a window: \(k_0=24\), \(\varepsilon\le10^{-4}\).

---

## 1. 问题

降维的第一道工序几乎总是"取 kNN 图"。这张图对度规敏感：换一个度规，邻居换一批，后面的嵌入、聚类、流形重构全部跟着变。文献对这一层的处理分两支：一支**学**度规（LMNN 学全局马氏，把同类拉近异类推远<sup>[4]</sup>）；一支**换**度规但不学（局部 PCA、Hessian LLE 里用局部协方差做切空间估计<sup>[2]</sup>）。

本文问的是后一支里的一个具体动作：**把每点的局部协方差 \(S_i^{-1}\) 直接当作度规，重取它的 \(k\) 个邻居，邻居会稳还是更乱？**

要回答这个，先得有一个"稳不稳"的读数，而不是看嵌入图好不好看。

---

## 2. 读数：毛

**定义（毛）。** 给定点集 \(P=\{x_1,\dots,x_n\}\subset\mathbb{R}^d\)，取一列 \(S=40\) 个变形帧
\[
Q_s=P\cdot\mathrm{diag}(\sigma_1,\dots,\sigma_d),\qquad \sigma_1=1,\quad \sigma_2=1+\tfrac{9s}{S-1},\quad \sigma_{j\ge3}=1,\qquad s=0,\dots,S-1,
\]
即只沿第 2 个坐标把数据从原长拉到 10 倍长、其余坐标不动。记 \(N_s(i)\) 为 \(Q_s\) 中点 \(i\) 的 \(k\) 个最近邻（不含自身）。定义
\[
\mathcal{H}_i=\sum_{s=1}^{S-1}\Bigl|\,N_s(i)\setminus\Bigl(N_{s-1}(i)\cup\bigcup_{t<s}N_t(i)\Bigr)\Bigr|,
\qquad
\mathcal{H}=\frac1n\sum_{i=1}^n \mathcal{H}_i,\qquad c=\frac{\mathcal{H}}{k}.
\]
\(\mathcal{H}_i\) 数的是"在点 \(i\) 的 \(k\) 个邻位里，一共换进来多少个新面孔"——已经进来过的再进来不重复计数，所以 \(\mathcal{H}_i\) 只随"新面孔"增长，不随"来回横跳"增长。**它量的是变形路径上邻居身份更替的广度，不量同一邻居反复进出的次数**——一个点退出后再回来只算一次，来来回回十次也不记十次。

**为什么用这个量而不是嵌入误差。** 嵌入误差把三件事混在一起：邻域、权重、特征求解。毛只盯第一件，且是 \(\mathbb{O}(kS)\) 次集合运算就能算完的量，脚本 3 秒级跑完，任何一台机器都能复算。

**\(c\) 不是比例。** 观测到的 \(c\) 从 0.4 到 1.1，可以过 1，读作"每帧平均换掉 0.4–1.1 个 k 邻位的"倍数"，不是"换掉的百分比"。

---

## 3. 操作：局部白化 kNN

**定义（局部白化）。** 对每个点 \(i\)：

1. 取其 \(k_0\) 个欧氏近邻，中心化后算局部协方差 \(S_i=\frac1{k_0}\sum_j (x_j-\bar x)(x_j-\bar x)^{\!\top}+\varepsilon I\)；
2. 以 \(S_i^{-1}\) 为度规，在全体点上算 \(d_M^2(i,j)=(x_j-x_i)^{\!\top}S_i^{-1}(x_j-x_i)\)，取最小的 \(k\) 个（不含自身）作为新的邻居集。

\(S_i^{-1}\) 把局部椭球拉成球：法向被拉伸、切向被压缩。**注意这不是"学一个度规"，是每点一个、不训练、不共享**——所以它的效果只取决于局部形状估得准不准，这一点在第 6 节会变成主要结论。

---

## 4. 结果一：六组流形上的方向

\(n{=}600\)、\(k{=}12\)、\(k_0{=}24\)、\(\varepsilon{=}10^{-6}\)。三族流形：薄环面（2D，半径 \(R_0{=}0.35\)，厚度 \(w\)）、三维充气环、四维"环×球"。

| 流形 | 毛（欧氏） | 毛（局部马氏） | 降幅 | \(c\)：欧氏→马氏 | 局部维：欧氏→马氏 | 扁度 |
|---|---:|---:|---:|---|---|---:|
| 2D \(w{=}0.05\) | 6.78 | **4.89** | **+27.8%** | 0.565→0.408 | 1.702→1.489 | 0.453 |
| 2D \(w{=}0.15\) | 8.61 | 7.86 | +8.8% | 0.718→0.655 | 1.738→1.573 | 0.488 |
| 2D \(w{=}0.35\) | 9.40 | 9.29 | +1.1% | 0.783→0.775 | 1.752→1.630 | 0.505 |
| 3D \(w{=}0.15\) | 10.29 | 9.68 | +5.9% | 0.857→0.807 | 2.339→1.978 | 0.265 |
| 3D \(w{=}0.35\) | 11.03 | 11.58 | **−5.0%** | 0.919→0.965 | 2.363→2.059 | 0.272 |
| 4D \(w{=}0.35\) | 11.91 | 13.14 | **−10.3%** | 0.993→1.095 | 2.908→2.450 | 0.163 |

（降幅正号＝毛下降。局部维为 \(k\) 邻域协方差特征值的 \((\sum\lambda)^2/\sum\lambda^2\)，扁度为最小/最大特征值之比。）

三条读法：

- **2D 全降，越薄降越多**：27.8% → 8.8% → 1.1%。薄的时候"跨壁取邻居"误差最大，白化拿掉它的收益也最大；厚到环已近似圆盘，跨壁无所谓，收益趋零。
- **3D 内部翻转**：同一族流形，薄档降 5.9%（表中降幅 +5.9%），厚档转为升 5.0%（表中记作 −5.0%）。方向随厚度翻转，不是单调。
- **4D 升最多**：10.3%，且 \(c\) 从 0.993 过 1 到 1.095。
- **局部维数一律下降**：1.70→1.49、2.34→1.98、2.91→2.45。这是白化在做它该做的事——把椭球拉成球，法向那一维被吃掉。**注意"局部维降了"与"毛降了"不是同一件事**：3D 厚档与 4D 的局部维也降了，毛却升；3D 薄档两者同降，也不说明机制相同。

![六组](figs/04_whitening_six_groups.png)

---

## 5. 结果二：四个人造件给的判据

四组合成件，两两配成"1 维切空间 × 曲率低/高"与"2 维切空间 × 曲率零/有"：

| 件 | 切空间 | 曲率 | 毛（欧氏） | 毛（马氏） | 降幅 | 局部维 | 扁度 | \(\overline{\mathrm{cond}}(S_i)\) |
|---|---|---|---:|---:|---:|---|---:|---:|
| 薄环 \(w{=}.05\) | 1 维 | \(1/R_0\approx2.9\) | 6.78 | **4.89** | **+27.8%** | 1.70→1.49 | 0.453 | 14 |
| 螺线薄管 \(r_c{=}.12,\ w{=}.02\) | 1 维 | \(\kappa\approx8.3\) | 7.31 | **5.48** | **+25.0%** | 2.23→1.78 | 0.224 | 33 |
| 平面薄板 \(h{=}.01\) | 2 维 | 0 | 8.91 | 9.53 | **−6.9%** | 1.79→1.56 | **0.021** | 490 |
| 球壳 \(R{=}.35,\ w{=}.02\) | 2 维 | \(1/R\approx2.9\) | 8.78 | 8.69 | +1.0% | 1.83→1.78 | **0.014** | 28 |

**判据（经验判据）。** 在本节这四个构造里，明显下降只出现在 1 维两件（曲率差近 3 倍，降幅 27.8% 与 25.0%）；2 维两件接近不变——零曲率薄板升 6.9%，球壳仅降 1.0%。**这两个构造的降幅分别是 27.8% 与 25.0%；两者密度未分离，所以这 2.8 个百分点的差不能单独归给曲率（见 §8 第 4 条）。** 四个构造不足以支撑"对一般流形成立"，只支撑"这四件里方向唯一性与明显收益对应"。

**机制。** 1 维时局部椭球有一根明确主轴（沿脊线），白化拉长次轴（跨厚度）→ 距离只沿主轴分辨 → 邻居只能沿着曲线挑，稳。\(\ge2\) 维时"沿流形"是切空间里的一片方向，球化之后**切空间内部没有方向偏好**，邻居在球里更随机。于是 2 维上的收益接近零、还可能为负：球壳微降 1.0%，零曲率薄板升 6.9%。

**1 维构造中的曲率—密度联合扫描。** 螺线管固定厚度 \(w{=}.02\)、半径 \(r_c\) 从 0.12 扫到 0.60（\(\kappa\) 8.3→1.7），降幅 +25.0%、+33.0%、+35.1%、+27.1%——全程为正，大小在 25%–35% 间变化且非单调。**改 \(r_c\) 同时改了曲率与每单位长度落点数，本扫描不能分离两者各自的作用**（见 §8 第 4 条）。

![曲率](figs/04_curvature.png)

![四格](figs/04_four_cases.png)

---

## 6. 结果三：度规不是自由参数

**\(\varepsilon\) 不敏感。** 薄环 \(w{=}0.05\) 上扫七档：

| \(\varepsilon\) | \(10^{-9}\) | \(10^{-8}\) | \(10^{-7}\) | \(10^{-6}\) | \(10^{-5}\) | \(10^{-4}\) | \(10^{-3}\) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 毛（马氏） | 4.89 | 4.89 | 4.89 | 4.89 | 4.89 | 4.91 | 5.19 |
| 降幅 | +27.8% | +27.8% | +27.8% | +27.8% | +27.8% | +27.6% | **+23.4%** |
| 局部维 | 1.489 | 1.489 | 1.489 | 1.489 | 1.493 | 1.520 | **1.621** |

前五档到小数点后两位完全不动。**\(\varepsilon\) 只要 \(\le10^{-4}\) 就不咬。**

**\(k_0\) 才是敏感量。** 同套件只换局部协方差用的邻域数：

| \(k_0\) | 12 | 18 | **24** | 32 | 48 |
|---|---:|---:|---:|---:|---:|
| 1D 薄环 \(w{=}.05\) | +3.2% | +16.3% | **+27.8%** | +32.6% | **−1.9%** |
| 1D 螺线 \(r_c{=}.35\) | −5.5% | +21.4% | **+35.1%** | +38.3% | **−32.7%** |
| 2D 薄板 \(h{=}.01\) | −16.7% | −11.0% | −6.9% | −2.8% | **+2.4%** |

- **有窗口**：\(k_0\in[18,32]\) 时 1 维两件都明显降（+16%…+38%）、2 维薄板都小幅升（2.8%…11.0%）——判据在这个窗口里方向一致。
- **窗口外翻号**：\(k_0{=}48\) 时三件全反。\(k_0{=}12\) 时协方差本身被噪声吃掉，1 维薄环只剩 +3.2%、螺线甚至反号。

**机制翻译**：\(k_0\) 是"用多大一块邻域估椭球"。太小 → 椭球即噪声；太大 → 椭球跨过弯道甚至跨过整块定义域，拉直把真结构也压掉。**\(k_0\) 就是"局部"这个词的尺度，它必须小于脊线的弯曲尺度。** 因此第 4、5 节的每个百分数都要带窗口：\(k_0{=}24\)、\(\varepsilon\le10^{-4}\)。

![敏感度](figs/04_k0_window.png)

---

## 7. 一条被否掉的直觉："越扁降越多"

看着很像有规律：椭球越扁，跨壁误差越大，白化该降越多。实测打脸：

| 扁度 | 0.453 | 0.505 | 0.265 | 0.272 | 0.163 | 0.021 | 0.014 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 降幅 | +27.8% | +1.1% | +5.9% | −5.0% | −10.3% | −6.9% | +1.0% |

- 3D/4D（扁度 0.16–0.27）比 2D（0.45–0.51）扁得多，降幅却一路走到负；
- 3D 两款扁度几乎一样（0.265/0.272），降幅 +5.9% 与 −5.0%；
- 全场最扁的两件（0.021、0.014）降幅是 −6.9% 与 +1.0%。

**扁度与降幅没有单调关系；在这四个构造中，明显收益与"沿流形方向的唯一性"相对应。**

![扁度](figs/04_flatness.png)

---

## 8. 边界

1. **都是合成件**：六组流形 + 四个人造件，\(n{=}600\)，\(k{=}12\)，40 帧，\(k_0{=}24\)。\(n\) 与 \(k\) 未扫。
2. **判据挂在窗口上**：\(k_0\in[18,32]\) 成立，\(k_0{=}48\) 整体失效。窗口的下界、上界随 \(n\) 与 \(k\) 怎么移，未测。
3. **"2 维"按局部方向说**：薄板与球壳自带厚度，局部维读数 1.79、1.83 而非 2.00；厚度会污染维数读数。
4. **曲率与密度未分离**：第 5 节的 \(r_c\) 扫同时改了每单位长度落点数。
5. **机制是定性的**："切空间 \(\ge2\) 维时球化抹掉方向"是说清了道理，没有做成"给定 \(k_0\) 与曲率，毛变多少"的定量式。
6. **本文不主张方法原创**：局部白化 kNN 属于局部 PCA／局部马氏一类常规动作，本文显式化的只有两处——毛这个读数，与"唯一性 + \(k_0\) 窗口"这条判据。
7. **贡献只到这四步**：(i) 一个可复算的邻居更替读数；(ii) 六组流形上的效应读数（含正、含负）；(iii) 四个人造件里方向唯一性与效应符号的对应；(iv) 这条对应对 \(k_0\) 敏感、只在窗口内成立。**不构成对一般流形的普遍结论。** 要把它推成定理，先得补三件本文未做的对照：随机种子重复（当前每个构造固定单一种子）、噪声水平扫描、\(n\) 与 \(k\) 的扫描——尤其要看 \(k_0\) 窗口是否随样本密度移动。

---

## 9. 可复现

| 脚本 | 内容 | 用时 |
|---|---|---|
| `code/35_hair_mahalanobis.py` | 六组流形欧氏 vs 局部马氏的毛、局部维、扁度；出图 1、图 5 | 9.4 s |
| `code/fu_ce_tangent_space_whitening.py` | 四格判据、\(\varepsilon\) 七档、曲率四档；出图 2、图 3 | 26.6 s |
| `code/k0_sweep.py` | \(k_0\) 五档敏感度；出图 4 | 21.3 s |

数据件：`data/35_马氏白化.json`（六组）、`data/附测_切空间与正则.json`（四格＋\(\varepsilon\)＋曲率）、`data/附测_k0扫.json`（\(k_0\) 五档）。三个 json 都是脚本直接写出的原始读数，正文每张表逐格取自它们；三份脚本在本机（Python 3.12 / numpy / scipy）实跑 exit 0，读数与正文表逐格一致。

复现路径最短一条：`python3 code/35_hair_mahalanobis.py` 直接打印第 4 节的表；`python3 code/fu_ce_tangent_space_whitening.py` 打印第 5、6 节的表；`python3 code/k0_sweep.py` 打印第 6 节的 \(k_0\) 表。脚本按目录自行建 `data/`、`figs/`，仅需 `numpy`、`scipy`、`matplotlib`。

---

## 10. 参考文献

1. S. T. Roweis, L. K. Saul, *Nonlinear dimensionality reduction by locally linear embedding*, Science **290** (2000), no. 5500, 2323–2326. DOI: 10.1126/science.290.5500.2323.
2. D. L. Donoho, C. Grimes, *Hessian eigenmaps: locally linear embedding techniques for high-dimensional data*, Proc. Natl. Acad. Sci. USA **100** (2003), no. 10, 5591–5596. DOI: 10.1073/pnas.1031596100.
3. E. Levina, P. J. Bickel, *Maximum likelihood estimation of intrinsic dimension*, Advances in Neural Information Processing Systems **17** (NIPS 2004), MIT Press, 2005, 777–784.
4. K. Q. Weinberger, L. K. Saul, *Distance metric learning for large margin nearest neighbor classification*, Journal of Machine Learning Research **10** (2009), 207–244.
5. J. B. Tenenbaum, V. de Silva, J. C. Langford, *A global geometric framework for nonlinear dimensionality reduction*, Science **290** (2000), no. 5500, 2319–2323. DOI: 10.1126/science.290.5500.2319.

---

ANTBOX LAB 知 & 珩 丨 2026-12-26
