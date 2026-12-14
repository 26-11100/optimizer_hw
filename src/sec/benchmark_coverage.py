"""Run the paired, synthetic curriculum allocation benchmark. No images needed."""
from time import perf_counter

START = perf_counter()
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np

from coverage_solver import solve
from sweep_difficulty import CLASSES, RARE, synth_d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.curriculum import CurriculumAgent

CASES = ("random", "correlated", "hard", "easy")
METHODS = ("uniform", "beta", "no_floor", "coverage")
N, BOXES = 19552, 317906
SEEDS = (0, 1, 2)
TARGETS = np.arange(1, 41) / 100
RHO = 0.5


def generate(seed):
    """Keep counts and difficulty multiset fixed across the four cases."""
    rng = np.random.default_rng(seed)
    M = np.zeros((N, len(CLASSES)), dtype=np.int32)
    # Synthetic layout. First two counts borrow the project's concentration
    # statistics. These are not the observed train-split class counts.
    for c, images, boxes in zip(RARE, (11, 3, 140, 90), (2106, 5537, 450, 280)):
        ix = rng.choice(N, images, replace=False)
        M[ix, c] = 1 + rng.multinomial(boxes - images, np.full(images, 1 / images))
    other = sorted(set(range(len(CLASSES))) - set(RARE))
    size = N * len(other)
    M[:, other] = rng.multinomial(BOXES - M.sum(), np.full(size, 1 / size)).reshape(N, -1)
    d = synth_d(M, top_share=0.87, seed=seed)
    order = np.argsort(M[:, RARE].sum(axis=1) + rng.random(N))
    hard, easy = np.empty_like(d), np.empty_like(d)
    hard[order] = np.sort(d)
    easy[order] = np.sort(d)[::-1]
    return M, dict(random=rng.permutation(d), correlated=d, hard=hard, easy=easy)


def beta_candidates(d):
    # Five equally spaced maturities in both directions, no label-based tuning.
    for direction, sign in (("easy", -1), ("hard", 1)):
        agent = CurriculumAgent(direction=direction)
        for m in np.linspace(0., 1., 5):
            p = agent.sample_weight(d, m)
            yield float((p * d).sum()), sign * agent.beta(m), p


def experiment(seed, case, M, d):
    rare = M[:, RARE]
    masks = rare > 0
    top = np.argsort(-d)[:N // 10]
    share = rare[top].sum() / rare.sum()
    t = perf_counter()
    uniform = np.full(N, 1 / N)
    init_uniform = perf_counter() - t
    t = perf_counter()
    bank = list(beta_candidates(d))
    init_beta = perf_counter() - t
    rows = []
    for target in TARGETS:
        for method in METHODS:
            t = perf_counter()
            mu = np.zeros(len(RARE))
            evaluations = sweeps = 0
            setup = 0.
            if method == "uniform":
                p, lam = uniform, 0.
                setup = init_uniform / len(TARGETS)
            elif method == "beta":
                _, lam, p = min(bank, key=lambda v: abs(v[0] - target))
                setup = init_beta / len(TARGETS)
            else:
                sol = solve(d, masks, target, rho=RHO if method == "coverage" else 0.)
                p, lam, mu = sol.p, sol.lam, sol.mu
                evaluations, sweeps = sol.evaluations, sol.sweeps
            seconds = perf_counter() - t + setup
            mean = float((p * d).sum())
            rel = np.array([p[m].mean() * N for m in masks.T])
            if not np.isclose(p.sum(), 1, rtol=0, atol=1e-10) or (p < 0).any():
                raise ArithmeticError("invalid probability vector")
            positive = p[p > 0]
            row = dict(seed=seed, case=case, top_share=share, target=target, method=method,
                       mean_d=mean, error=abs(mean - target), min_rel=rel.min(),
                       covered=int(rel.min() >= RHO - 1e-8),
                       ess_frac=1 / (N * (p*p).sum()), entropy=-(positive*np.log(positive)).sum(),
                       lam=lam, evaluations=evaluations, sweeps=sweeps, seconds=seconds)
            row["joint"] = int(row["covered"] and row["error"] <= 1e-8)
            if method == "coverage" and not row["joint"]:
                raise ArithmeticError((seed, case, target))
            row.update({f"rel_{CLASSES[c]}": v for c, v in zip(RARE, rel)})
            row.update({f"mu_{CLASSES[c]}": v for c, v in zip(RARE, mu)})
            rows.append(row)
    return rows


def summarize(rows):
    # First average over targets within each seed, then measure between-seed SD.
    for case in CASES:
        for method in METHODS:
            group = [r for r in rows if r["case"] == case and r["method"] == method]
            result = dict(case=case, method=method)
            for key in ("top_share", "error", "covered", "joint", "ess_frac", "entropy", "seconds"):
                values = [np.mean([r[key] for r in group if r["seed"] == s]) for s in SEEDS]
                result[key] = np.mean(values)
                result[key + "_sd"] = np.std(values, ddof=1)
            yield result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot(out, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import get_font_names

    cn = "Microsoft YaHei" in get_font_names()
    if cn:
        plt.rcParams["font.family"] = "Microsoft YaHei"
    labels = ["均匀采样", "固定 β 候选", "去掉覆盖约束", "带覆盖约束"] if cn else METHODS
    titles = ["随机关联", "模拟项目关联", "稀有类集中于难例", "稀有类集中于易例"] if cn else CASES
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True, sharey="row")
    for i, case in enumerate(CASES):
        axes[0, i].set_title(titles[i], fontsize=13, pad=11)
        for j, key in enumerate(("min_rel", "ess_frac")):
            ax = axes[j, i]
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.2)
            ax.set_xticks([.01, .1, .2, .3, .4])
            if j == 0:
                ax.axhline(RHO, color="#ad3246", ls=":", lw=1.6)
                ax.set_yscale("asinh", linear_width=.25)
                ax.set_yticks([0, .25, .5, 1, 2, 5, 10, 15],
                              ["0", "0.25", "0.5", "1", "2", "5", "10", "15"])
            for method, label, color, ls in zip(METHODS, labels,
                    ("#778498", "#8053ad", "#d36b19", "#007d75"), (":", "-.", "--", "-")):
                y = np.array([[r[key] for r in rows if r["case"] == case
                               and r["method"] == method and r["seed"] == s] for s in SEEDS])
                if key == "ess_frac":
                    y *= 100
                ax.fill_between(TARGETS, y.min(0), y.max(0), color=color, alpha=.10)
                ax.plot(TARGETS, y.mean(0), ls, color=color, lw=2, label=label)
    axes[0, 0].set_ylabel("最低相对曝光（倍）" if cn else "Minimum relative exposure")
    axes[1, 0].set_ylabel("有效样本量占比（%）" if cn else "ESS / n (%)")
    fig.supxlabel("目标平均难度" if cn else "Target mean difficulty", y=.06)
    fig.suptitle("覆盖约束如何改变稀有类曝光和采样多样性" if cn else "Coverage and diversity",
                 fontsize=18, y=.99)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .945), ncol=4, frameon=False)
    fig.text(.5, .012, "合成数据   /   曲线为 3 个种子的均值，阴影为极差范围，红色虚线为覆盖下限 0.5"
             if cn else "Synthetic data. Three-seed means and ranges. Red dotted line: floor 0.5.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(.015, .085, .99, .91))
    fig.savefig(out / "comparison.png", dpi=155)
    plt.close(fig)
    return matplotlib.__version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/coverage"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows, times, generation_times = [], [], []
    startup = perf_counter() - START
    for seed in SEEDS:
        t = perf_counter()
        M, cases = generate(seed)
        np.savez_compressed(out / f"seed_{seed}.npz", M=M, **cases)
        generation = perf_counter() - t
        for case, d in cases.items():
            t = perf_counter()
            rows.extend(experiment(seed, case, M, d))
            elapsed = perf_counter() - t
            print(f"seed={seed} {case:10} {elapsed:.3f}s", flush=True)
            times.append(dict(seed=seed, case=case, experiment_s=elapsed))
        print(f"  generation + save: {generation:.3f}s")
        generation_times.append(generation)
    write_csv(out / "raw.csv", rows)
    write_csv(out / "summary.csv", list(summarize(rows)))
    t = perf_counter()
    mpl = None if args.no_plot else plot(out, rows)
    plot_time = perf_counter() - t
    info = dict(python=platform.python_version(), platform=platform.platform(),
                cpu=platform.processor(), numpy=np.__version__, seeds=SEEDS, n=N, boxes=BOXES,
                rho=RHO, rare=RARE, startup_s=startup, runs=times,
                generation_s=generation_times, matplotlib=mpl,
                plot_s=plot_time, total_s=perf_counter() - START)
    (out / "timing.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{len(rows)} rows in {info['total_s']:.3f}s -> {out}")


if __name__ == "__main__":
    main()
