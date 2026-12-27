# optimizer_hw · 最优化方法小组项目

脑脊液（CSF）细胞学 14 类检测 · 多智能体框架（DAGCL-MADS）
课题：**把课程采样写成一个带覆盖约束的分配问题**

> 仓库只放代码、文档与结果文件；数据集（25,877 图 / 401,309 框）与模型权重不进仓库。

## 目录结构

```
src/
├── agents/           10 个智能体（质量/标准化/课程/检测/图/聚类/专家/融合/异质/不确定）
├── sec/              课程学习：难度探测、5 种采样模式、自进化闭环、难度—覆盖扫描
├── cytofm_helper/    CytoFM 权重加载、裁块、特征提取、线性探针
├── tools/            文档抽取、PPT 生成、模型自检
└── requirements.txt
docs/
├── 熵调控取样的一般数据条件最优性证明.md   M3 相对 M1/M2/M4 的一般条件最优性证明
├── 汇报材料/
│   ├── 汇报.pptx                         小组汇报幻灯片（含证明介绍）
│   ├── 汇报.pdf                          汇报 PDF
│   └── 课堂讲稿.pdf                      课堂讲稿
├── 源码汇总.md                          每个文件的职责、接口与依赖矩阵
├── 锚点_CSF.md                          项目上下文速查（环境 / 已测数字 / 待办）
├── 实验计划报告_1117-1130_详细版.md      阶段计划与验收口径
├── 小组Project说明_最优化方法.docx      项目说明
└── 总报告_代码可用性与实验计划_合并版.md
results/
├── sweep.csv         难度—覆盖扫描的逐点结果
├── sweep.png         三联图：对偶解精度 / ESS / 稀有类曝光
├── pilot300_methods.csv   300 张试点：4 方法汇总（汇总口径 + 逐图口径）
├── pilot300_p_scores.csv  300 张试点：逐图 p（4 方法在预算末端）
├── pilot300_samples.csv   300 张试点的逐图打分 d=1-F1 与标注统计
├── pilot300_summary.json  300 张试点全量结果
├── pilot300.md            300 张试点汇总表（Markdown）
├── pilot300_coverage.png  300 张试点：汇总 vs 逐图覆盖率曲线
├── pilot300_seed301_*     第二个独立 300 张子样（seed=301）的同套结果
└── pilot300_stability.md  两个子样的对比（seed 301 不满足 W 递增 → M3 失败案例）
sampling_opt/         取样优化演示：4 种方法源码 + 真实数据 + 单文件网页
├── 取样优化测试网页.html   双击即开（4 方法窗口 + 几何体 + 统计向量 + Theorem 4.1 面板）
├── README.md          取样优化说明（见 sampling_opt/README.md）
├── data/                     CSF val 真实参数与样例（见 sampling_opt/README.md）
├── m1_uniform/          M1 均匀（基线）          method.py + data.json
├── m2_curriculum/       M2 课程 SEC（简化三阶段）  method.py + data.json
├── m3_entropy/          M3 熵调控约束（本组）     method.py + data.json
├── m3_entropy_limitaions/  M3 客观局限的构造数据与说明（见 sampling_opt/README.md）
├── m4_theory/          M4 理论课程（Theorem 4.1） method.py + data.json
└── pilot300/           300 张 E 数据集 test 样例：打分 + 公共框架 + 4 方法
    ├── score_pilot.py          抽样+逐图打分 d=1-F1（需 ultralytics）
    ├── pilot300_samples.json   打分结果（公共数据标准，300 条）
    ├── common.py               公共框架：数据标准 → 分桶汇总 → 绑定 4 个 method.py → 逐图 p
    ├── run_pilot.py            跑 4 种方法 → ../results/pilot300_*
    ├── pilot300_samples_seed301.json  第二组 300 张（seed=301）打分结果
    └── README.md               运行方法与数据标准
```

## 环境（两套，按任务选）

| 用途 | 解释器 | 关键版本 |
|---|---|---|
| 训练与评测 | `/data/<USER>/anaconda3/envs/yolov8/bin/python` | torch 2.5.1+cu124, ultralytics 8.4.202 |
| 特征与校准（需 sklearn） | `/data/<USER>/anaconda3/envs/cytofm/bin/python` | torch 2.5.1+cu124, timm, scikit-learn |
| 本地离线 | `python`（Windows） | torch 2.8.0+cu129 |

依赖原则：**没有硬依赖**。缺 torch / scikit-learn / POT / MAPIE 时，各模块自动退化为 numpy 实现（见 `docs/源码汇总.md` §5）。

## 快速开始

```bash
# 8 个智能体的合成数据自测（不需要数据集与权重）
python src/agents/_selftest_all.py

# 本地离线全链路（需 CytoFM 权重）
python src/agents/run_offline.py --data <数据集根目录> --limit 5 \
    --ibot <ibot_min 路径> --weights <cytofm_weights.pth>

# 难度—覆盖扫描（无难度分数时按已测分布模拟）
python src/sec/sweep_difficulty.py --labels <labels 根目录> --synthetic --out sweep

# 用真实难度分数重跑
python src/sec/sweep_difficulty.py --scores sec/scores_s1.npy \
    --labels <labels 根目录> --out sweep

# 取样优化（4 种方法，Python 3 标准库，无第三方依赖）
python sampling_opt/m1_uniform/method.py
python sampling_opt/m2_curriculum/method.py
python sampling_opt/m3_entropy/method.py
python sampling_opt/m4_theory/method.py
# 或直接双击 sampling_opt/取样优化测试网页.html

# 300 张真实样例试点：打分（只需一次；需 ultralytics）→ 公共框架 + 4 方法
#   score_pilot.py 用 yolov8 环境；run_pilot.py 只用 Python 3 标准库
C:\Users\lsr11\miniconda3\envs\yolov8\python.exe sampling_opt/pilot300/score_pilot.py
python sampling_opt/pilot300/run_pilot.py
# 可选参数：--samples --B 1.0 --rho 0.5 --hmin 0.45 --split 0.4 --outdir results
```

## 当前状态（已实测，非设计值）

| 项 | 值 |
|---|---|
| 检测 mAP50 @1280 / @1920 / @2560 | 0.661 / **0.686** / 0.618 |
| CytoFM 线性探针 top-1 / macro-F1 | 0.9542 / 0.8328 |
| 四专家 AUC | 0.9954 – 0.9998 |
| abnormal F1（阈值校准后） | 0.611 → 0.872 |
| 逐图难度分 d | 0.143 ± 0.147，ρ(框数) = 0.153 |
| 难度—覆盖扫描（模拟 d） | 满足 ρ=0.5 的最低目标难度 **d\* = 0.120** |
| 取样优化 M3（真实 val，B=1, ρ=0.5, h_min=0.45） | 达标 **11.2%B**（M1 69.5% / M2 68.8% / M4 68.8%） |
| pilot300（300 张 E test 样例逐图打分，B=1, ρ=0.5, h=0.45） | 汇总口径达标：M1 69.5% / M2 69.5% / **M3 9.0%** / M4 68.75%；逐图口径：69.25 / 69.50 / **9.25** / 69.00；逐图 c_end：M3 0.928（汇总口径 0.9996） |

## 下一步计划

1. **主线**：把 `curriculum.py` 的采样分布从「β 日程」改写为「目标平均难度 + 覆盖约束」的最大熵问题，闭式解与 KKT 乘子一并给出。
2. 在服务器上用真实 `scores_s1.npy` 重跑 `sweep_difficulty.py`，替换当前的模拟结果。
3. 修 `fusion.py` 两处偏离：类别先验从代价项移到边缘约束 `b`；Sinkhorn 改对数域。
4. 补患者级切分（当前 197/304 目录跨拆分），使保形校准的覆盖率结论成立。

待办与阻塞详见 `docs/锚点_CSF.md` §5。

## 协作约定

- 改完代码请同步更新 `docs/源码汇总.md` 的文件数与行数。
- 临时文件统一放在 `.temp/`，该目录已在 `.gitignore` 中忽略。
- 模型权重、数据集、`__pycache__` 已在 `.gitignore` 中排除，不要强推。
- 提交信息用中文简述改动点即可。
