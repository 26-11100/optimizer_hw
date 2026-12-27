# sampling_opt · 受限取样优化（4 种方法源码 + 数据 + 演示网页）

CSF 脑脊液 14 类细胞检测的**取样比例优化**：把课程采样写成一个带覆盖/熵约束的优化问题。

## 目录结构

```
sampling_opt/
├── 取样优化测试网页.html        单文件离线网页（双击即开）
├── data/
│   ├── csf_real_params.json    CSF val 真实参数：S / W / 三桶统计（1982 图 / 33,633 框）
│   ├── csf_real_samples.json   30 条真实样例
│   ├── samples_for_table.json  网页表格用 10 条样例
│   ├── label_stats.json        14 类标注统计（25,877 图 / 401,309 框）
│   └── theory_m4.json          Theorem 4.1 的阶段向量与 K_cl / K_rg / n_min
├── m1_uniform/          M1 均匀采样（基线）          method.py + data.json
├── m2_curriculum/       M2 课程采样 SEC（简化三阶段）  method.py + data.json
├── m3_entropy/          M3 熵调控约束（本组）        method.py + data.json
├── m3_entropy_limitaions/  M3 客观局限的构造数据与说明
│   ├── m3_limitations.json  4 个场景的结构化数据（网页内嵌同源数据）
│   ├── m3_limitations.md    局限、数据条件与诊断表
│   └── make_m3_limitations.py 生成脚本
├── m4_theory/           M4 理论课程（Theorem 4.1）   method.py + data.json
└── pilot300/            300 张 E 数据集 test 样例：打分 + 公共框架 + 4 方法
    ├── score_pilot.py          抽样 + 逐图打分 d=1-F1（需 ultralytics/torch）
    ├── pilot300_samples.json   300 条打分结果（公共数据标准）
    ├── common.py               公共框架：数据标准 → 分桶汇总 → 绑定 4 个 method.py → 逐图 p
    ├── run_pilot.py            跑 4 种方法 → ../results/pilot300_*
    └── README.md               数据标准 / 公共框架 / 运行方法
```

## 模型

- 数据：CSF 14 类；不均衡 375.5:1；最难 10% 样本含 70.7% 病原体标注（val 真实复算；train 锚点 87%）
- 决策变量 **q = (q易, q中, q难)**，q ≥ 0，Σq = 1
- 目标 **c(n) = 1 − exp(−∫₀ⁿ r(q(t)) dt)**，r = Σ q_j w_j / P，w = 每图病原体框数期望
- 约束 **C1** 预算 n ≤ B；**C2** 覆盖 c ≥ ρ；**C3** 难度熵 H(q) ≥ h_min（H = −Σq ln q / ln 3）
- 真实参数：S = [0.700, 0.200, 0.100]，w = [1.596, 3.592, 44.33]，P = 6.265

## 四种方法（真实 val 数据，B=1，ρ=0.5，h_min=0.45）

| 方法 | 做法 | 达标时刻 | 终点 c | 终点 H |
|---|---|---:|---:|---:|
| M1 均匀（基线） | q = S 恒定 | 69.5%B | 0.632 | 0.730 |
| M2 课程 SEC（示意） | 三阶段 易→中→难（0.4 / 0.7 处切换） | 68.8%B | 0.913 | 0.558 |
| **M3 熵调控约束（本组）** | q(α)=α·e难+(1−α)·u，二分求最大 α 使 H≥h_min（α*≈0.795） | **11.2%B** | 0.998 | 0.450 |
| M4 理论课程（Theorem 4.1） | 三阶段热启动 + 每阶段熵约束 + Rademacher 样本量 | 68.8%B | 0.929 | 0.450 |

M4 理论量：K_rg = 2.987，K_cl(J=3) = 11.402，δ = 0.3729，n_min = 160,000（μ=η=L₂=1, ε₁=0.01）。

## 运行方法

### 1. 网页

双击 `取样优化测试网页.html` 即可（纯前端单文件，无需服务、无网络依赖）。
顶部滑杆调 B / ρ / h_min / M2 阶段点 / 种子 / 速度；可切换 `CSF真实(val)` / `示意` 数据；`一键重置` 恢复默认；3 个样例按钮（默认 / 熵约束卡住基线 / 无可行解）。
网页末尾新增 2×2 的「M3 的客观局限」四宫格：分别用三元相图（对称化投影）、ρ3–h 曲线（高熵下界）、取样比例堆叠条（低熵下界）与 W 柱状图（A2 失效）展示 M3 自身的结构/参数/条件局限；每格附构造数据与诊断量，不与其他三种方法比较。
四格使用 `m3_entropy_limitaions/m3_limitations.json` 的构造数据；为保持单文件离线网页，同一份数据内嵌在 HTML 中。

### 2. 四种方法源码（Python 3 标准库，无第三方依赖）

```bash
python m1_uniform/method.py
python m2_curriculum/method.py
python m3_entropy/method.py --B 1.0 --rho 0.5 --hmin 0.45
python m4_theory/method.py
```

输出一行 JSON：`{"method", "hit_pct", "c_end", "H_end", ...}`；参数 `--B` `--rho` `--hmin` `--split`（M2 阶段点，默认 0.4）。

### 3. 每个小文件夹的 `data.json`

默认参数下的结果 + 21 点轨迹 `[n/B, c, H]`，可直接画图。

## 数据说明

- 真实：`data/csf_real_params.json` —— CSF val（1982 图 / 33,633 框；逐图难度 d=1−F1 均值 0.186±0.260；按 d 分位 70/20/10 分三桶，w 为每图病原体框数期望）。
- 示意：网页「示意」模式用 PJ0 = [0.01, 0.05, 0.87]（最难档含约 84% 病原体标注，锚定 train 实测 87%）。
- M3 局限：`m3_entropy_limitaions/m3_limitations.json` —— 4 个构造场景的 S / W / h_min、条件与诊断量（q、q*、ρ3、V、投影差等）；网页末尾四宫格直接展示。
- 口径提示：网页 JS 积分 60 步与 Python 积分 200 步的达标时刻有 ±0.4 个百分点差异。

## 依赖

Python 3 标准库（json / math / argparse / pathlib）；网页为纯 HTML + Canvas，无外部库。


## pilot300：300 张真实样例试点（逐图打分 → 公共框架 → 4 种方法）

目的：把 m*/data.json 的「按档汇总」落到**逐图**层面——从 E 数据集
（E:\脑脊液2026-已整理\dataset_portable\coco_det_14class）的 test 划分抽 300 张，
用基线检测器逐图打分 d = 1 − F1，再用公共框架喂给上述 4 个 method.py。

### 数据标准

pilot300_samples.json 每条：stem, d, f1, tp, fp, fn, n_boxes, n_pathogen,
n_bacteria, n_fungus, classes, has_rare_img；ucket（按 d 的 70/20/10 分位）由 common.py 统一给出。

抽样口径：test 划分 4,343 张里随机 300 张，seed=300；标注 D:\csf_yolo\labels\test（YOLO 格式）；
打分权重 weights_csf_100ep.pt，imgsz=1920, conf=0.25, iou=0.6, max_det=3000。

### 公共框架

pilot300/common.py 不复制方法逻辑：importlib 载入 4 个 method.py
（统一接口 q_of / entropy / coverage / first_hit，模块级持 S / W / P）→
把试点汇总出的 S / W / P 绑上去 → 桶级 q 落成逐图 p_i = q_{bucket(i)} / n_bucket。
指标两种口径：汇总 c(n)=1−exp(−∫r dn)；逐图精确 c_img(n)=1−Σ_i(a_i/A)(1−p_i)^{nN}。

### 运行

`powershell
# 1) 打分（一次即可；ultralytics + torch，yolov8 环境）
C:\Users\lsr11\miniconda3\envs\yolov8\python.exe sampling_opt\pilot300\score_pilot.py

# 2) 公共框架 + 4 方法（Python 3 标准库）
python sampling_opt\pilot300\run_pilot.py
# 参数：--samples --B 1.0 --rho 0.5 --hmin 0.45 --split 0.4 --outdir results
`

结果：
esults/pilot300_methods.csv、pilot300_p_scores.csv、pilot300_samples.csv、
pilot300_summary.json、pilot300.md、pilot300_coverage.png。

### 结果（B=1, ρ=0.5, h_min=0.45）

| 方法 | q(易,中,难) | H_end | r | 汇总达标% | 逐图达标% | 汇总 c_end | 逐图 c_end | ESS/N |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M1 均匀 | (0.700, 0.200, 0.100) | 0.7298 | 1.0000 | 69.50 | 69.25 | 0.6321 | 0.6327 | 1.0000 |
| M2 课程 | (0.050, 0.150, 0.800) | 0.5579 | 7.3005 | 69.50 | 69.50 | 0.9449 | 0.9283 | 0.1535 |
| M3 熵约束 | (0.0685, 0.0685, 0.8630) | 0.4500 | 7.8441 | **9.00** | **9.25** | 0.9996 | 0.9280 | 0.1337 |
| M4 理论课程 | (0.0685, 0.0685, 0.8630) | 0.4500 | 7.8441 | 68.75 | 69.00 | 0.9575 | 0.9407 | 0.1337 |

试点 300 张的桶统计：S=(0.70,0.20,0.10)，W=(0.443,4.167,110.07)，P=12.15；
与 val 全量（W=(1.596,3.592,44.33)，P=6.265）相比更难档集中 → M3 达标 9.0%（val 11.25%），
四种方法排序不变（M3 最早；M1≈M2≈M4）。逐图 c_end 与汇总 c_end 的差别（M3：0.928 vs 0.9996）
来自「汇总公式把病原体框当同质、逐图公式保留档内曝光不均」。

第二组独立抽样（seed=301）：W=(0.767,0.550,0.500) 不递增（该子样病原体图都不在难档），
M3 的 r=0.7488<1、反而比均匀慢（汇总达标 92.75%，逐图口径 B=1 内未达标）——数据条件 A2 不成立时的失败案例。
两组子样对比见 
esults/pilot300_stability.md；原因是 test 仅 3.1% 的图含病原体（4,343 中 133 张），
300 张子样只有 11–12 张含病原体。
