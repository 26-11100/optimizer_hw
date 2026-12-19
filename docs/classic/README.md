# 经典课程学习与覆盖约束

[打开课程采样实验室](https://curriculum-lab-2611.craftygeranium128.chatgpt.site) 即可查看两个手算示例和全量实验，无需登录。离线展示可下载并双击 [index.html](../../demo/classic/index.html)。网站使用保存的概率和指标，不依赖网络计算。

[查看手算推导 PDF](经典课程学习与覆盖约束.pdf) · [下载可用 XeLaTeX 编译的 TeX 源码](main.tex)

## 运行

在仓库根目录或解压目录执行下面的命令。对照实验仅需 Python 3.10+ 和 NumPy。本次使用 Python 3.14.6、NumPy 2.5.0。

```bash
python -m pip install "numpy>=1.24"
python src/sec/compare_classic.py --out results/replay
python -m unittest discover -s tests -p test_classic.py -v
python demo/classic/build.py
```

脚本默认在内存中重建三组输入，使用固定种子 0、1、2 和仓库已有的 `sweep_difficulty.synth_d`。无需下载数据或模型。每个种子生成一份 14 类计数矩阵，并复用相同的难度值，通过改变排列构造四个场景。若已有同格式的数据，可用 `--data <目录>` 读取 `seed_0.npz` 至 `seed_2.npz`，每个文件包含 `M`、`random`、`correlated`、`hard` 和 `easy`。

上述命令将复算结果写入 `results/replay/`，不覆盖原始计时。网站生成器从 `results/classic/` 读取随附的结果，输出 `demo/classic/index.html`。若要把复算结果用于网站，请先用默认输出目录运行 `python src/sec/compare_classic.py`，再运行生成器。图文解读适用于固定的输入和目标网格。

## 接口

```python
import numpy as np
from src.sec import classic_solver, classic_reference
from src.sec.compare_classic import inputs
from src.sec.sweep_difficulty import RARE

M, cases = inputs(seed=0)
d = cases["correlated"]
masks = M[:, RARE] > 0
for method in (classic_solver, classic_reference):
    sol = method.solve(d, masks, target=0.10, rho=0.5)
    print(sol.p @ d, (sol.p @ masks) / masks.mean(axis=0))

for r in range(1, 6):
    sol = classic_solver.at_round(d, masks, r, rounds=5, frac=0.6)
    print(r, np.count_nonzero(sol.p), sol.p @ d)
```

两种求解器的 `solve(d, masks, target, rho=0.5)` 返回同一 `Solution` 类型。概率 `p` 与原样本顺序一致，输入要求目标严格位于难度最小值和最大值之间，各被评估类别至少出现一次。经典方法没有对偶乘子，故 `lam` 为 NaN，`mu` 全零。其 `evaluations` 记录比较的合法前缀数，`sweeps` 为零。两个方法的迭代计数含义不同，计时字段均只包含单次求解。

- 按轮次调用 `at_round` 使用原项目 `easy2hard` 的线性比例日程。按难度从小到大排序，开放最容易的一部分并均匀采样，难度相同的样本一并开放。
- 按目标调用 `solve` 时，为适配项目接口，选择均值与目标最接近的合法阶段。相同误差时选较短前缀。排序占用 O(n log n) 时间，前缀扫描占用 O(n) 时间。每个目标独立求解。
- 经典方法用类别标签和 ρ 评估覆盖，不改变采样权重。没有复用原训练列表生成器的稀有图强制追加步骤，便于比较纯课程规则。两种方法均输出单次抽样分布，未做检测器训练。
- `classic_reference.py` 提供独立的最大熵对照实现。内层逐类更新非负乘子，外层二分搜索难度乘子。返回前检查平均难度、逐类下限和互补松弛条件。
- 课程进度的相关文献为 [Platanios 等，NAACL 2019](https://aclanthology.org/N19-1119/)。最接近目标均值的前缀选择是本项目的适配规则。

## 两个独立手算值

| 算例 | 输入 | 经典课程 | 带覆盖约束的最大熵 |
|---|---|---|---|
| A | 难度 (0, 0.20, 0.40)，第 3 项稀有，目标 0.10 | (1/2, 1/2, 0) | (2/3, 1/6, 1/6) |
| B | 难度 (0, 0.16, 0.32, 0.32)，第 1 项稀有，目标 0.26 | (1/4, 1/4, 1/4, 1/4) | (1/8, 1/8, 3/8, 3/8) |

手算值写在 `src/sec/compare_classic.py` 的 `HAND` 中。测试独立比对概率、实际难度、最低相对曝光和有效样本量。A 的滑块范围为 0.07–0.38，B 为 0.01–0.27，步长 0.01，选择了两种方法都可以返回分布的内部目标。示例数据保存在 [examples.json](../../results/classic/examples.json)。

## 同数据复核

共 4 种场景、3 个种子、40 个难度点、2 种方法，产生 960 条记录。每组是 19,552 个合成样本、317,906 个标注框。示例只用于核对数学结论，未替代原有的合成数据。

| 场景 | 经典课程曝光达标 | 覆盖约束曝光达标 |
|---|---:|---:|
| 随机关联 | 115 / 120 | 120 / 120 |
| 模拟项目关联 | 78 / 120 | 120 / 120 |
| 稀有类集中于难例 | 78 / 120 | 120 / 120 |
| 稀有类集中于易例 | 120 / 120 | 120 / 120 |

[逐点记录](../../results/classic/paired.csv)里的 `covered` 只检查最低相对曝光 ≥ 0.5，`joint` 还要求平均难度误差 ≤ 1e-8。曝光下限的数值容差为 1e-8。由于经典方法只有离散阶段，本次严格联合达标为 0 / 480，带覆盖约束为 480 / 480。另按网格半步 0.005 衡量，经典方法有 168 个点达到难度要求，其中 79 个同时满足曝光要求。其余 312 个目标超过均匀全量采样的均值上限。

[汇总](../../results/classic/summary.csv)按种子内平均、种子间样本标准差统计。经典方法的平均有效样本量占比为 90.49%，带覆盖约束为 62.22%。前者在高目标点上大量退回全量均匀采样，解释多样性时须同时看难度误差。
