# pilot300 · 300 张真实样例试点（打分 → 公共框架 → 4 种方法）

> 目的：把「按档汇总」的 4 种取样方法落到**逐图**层面：从 E 数据集(CSF 14 类)的 test 划分抽 300 张，
> 用基线检测器逐图打分 `d = 1 − F1`，再用一套公共框架把同一份样例喂给 `sampling_opt` 的 4 个方法文件。

## 目录

```
pilot300/
├── score_pilot.py        抽样 + 逐图打分（需 ultralytics/torch，yolov8 环境）
├── pilot300_samples.json 打分结果 = 公共数据标准（300 条）
├── common.py             公共框架：数据标准 → 分桶汇总 → 绑定 4 个 method.py → 逐图 p_i / 指标
├── run_pilot.py          跑 4 种方法 → ../results/pilot300_*
└── README.md
```

## 数据标准（每条 sample）

| 字段 | 含义 |
|---|---|
| `stem` | 图片名（无扩展名），与 `csf_real_params.json` 同口径 |
| `d` | 难度分 `1 − F1`（预测框 vs GT 框，IoU≥0.5、类别一致、贪心匹配） |
| `f1`, `tp`, `fp`, `fn` | 打分细节 |
| `n_boxes` / `n_pathogen` | GT 框数 / 病原体框数（类 9 细菌、10 隐球菌、11 真菌） |
| `n_bacteria` / `n_fungus` | 细菌 / 真菌框数 |
| `classes` / `has_rare_img` | 出现类别 / 是否含稀有类（9,11,6,12） |
| `bucket`（框架算） | 按 d 的 70/20/10 分位分桶：0 易、1 中、2 难 |

`score_pilot.py` 抽样口径：从 `E:\脑脊液2026-已整理\dataset_portable\coco_det_14class\images\test`
（4,343 张）随机抽 300 张，`seed = 300`；标注取 `D:\csf_yolo\labels\test`（YOLO 格式，同一批图）；
打分权重为基线 `weights_csf_100ep.pt`，`imgsz=1920, conf=0.25, iou=0.6, max_det=3000`。

## 公共框架（衔接 4 个 method.py）

`common.py` 不复制方法逻辑：
1. `importlib` 载入 `../m1_uniform/method.py`、`../m2_curriculum/method.py`、
   `../m3_entropy/method.py`、`../m4_theory/method.py`；
2. 4 个模块都暴露 `q_of(n,B,split,hmin)`、`entropy(q)`、`coverage(n,B,split,hmin)`、
   `first_hit(B,rho,hmin,split)`，并在模块级持有 `S / W / P`；
3. 把试点 300 张汇总出的 `S / W / P` 绑定到模块的 `S / W / P`（同一接口，不改方法）；
4. 桶级 `q` 落到逐图 `p_i = q_{bucket(i)} / n_bucket`（桶内均匀）；
5. 两种覆盖率口径：
   - **汇总口径**（报告/原公式）：`c(n) = 1 − exp(−∫ r dn)`，`r = Σ q_j W_j / P`；
   - **逐图精确口径**（离散有放回）：`c_img(n) = 1 − Σ_i (a_i/A)·(1 − p_i)^{n·N}`。

## 运行

```powershell
# 1) 打分（只需跑一次；需要 ultralytics + torch，yolov8 环境）
C:\Users\lsr11\miniconda3\envs\yolov8\python.exe sampling_opt\pilot300\score_pilot.py

# 2) 公共框架 + 4 方法（Python 3 标准库）
python sampling_opt\pilot300\run_pilot.py
# 参数：--samples --B 1.0 --rho 0.5 --hmin 0.45 --split 0.4 --outdir results
```

结果写到 `results/`：`pilot300_methods.csv`、`pilot300_p_scores.csv`（逐图 p）、`pilot300_samples.csv`、
`pilot300_summary.json`、`pilot300.md`、`pilot300_coverage.png`（matplotlib 可选）。

## 局限

- 300 张来自 test 划分、单一随机种子；d 来自一个 100-epoch 基线（1920 推理），不是最终检测器的成绩；
- 逐图 `p_i` 只在桶间不同（方法本身按档定义）；逐图精确覆盖率与汇总口径的差别，主要来自「档内曝光不均」的离散效应；
- 本试点是对 4 种取样规则的**样本级复算**，不包含重新训练检测器（四臂训练未完成）。
