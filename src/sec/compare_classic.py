"""Compare two schedules on reproducible inputs and two analytical examples."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from . import classic_solver, classic_reference
    from .sweep_difficulty import CLASSES, RARE, synth_d
else:
    import classic_solver, classic_reference
    from sweep_difficulty import CLASSES, RARE, synth_d

CASES = ("random", "correlated", "hard", "easy")
METHODS = {"classic": classic_solver.solve, "coverage": classic_reference.solve}
RHO = .5
HAND = [
    dict(d=[0., .2, .4], rare=2, target=.10, classic=[1/2, 1/2, 0],
         coverage=[2/3, 1/6, 1/6], bounds=[7, 38]),
    dict(d=[0., .16, .32, .32], rare=0, target=.26, classic=[1/4]*4,
         coverage=[1/8, 1/8, 3/8, 3/8], bounds=[1, 27]),
]


def metrics(d, masks, target, p):
    if not (np.all(p >= 0) and abs(p.sum() - 1) < 1e-10):
        raise AssertionError("invalid sampling probabilities")
    mean = float(np.sum(p * d))
    exposure = min(float(p[m].mean() * len(p)) for m in masks.T)
    covered = int(exposure >= RHO - 1e-8)
    error = abs(mean - target)
    return dict(mean_d=mean, error=error, min_rel=exposure,
                covered=covered, joint=int(covered and error <= 1e-8),
                ess_frac=float(1 / (len(p) * np.sum(p**2))),
                support=int(np.count_nonzero(p)))


def examples():
    out = []
    for case in HAND:
        d = np.array(case["d"])
        masks = (np.arange(len(d)) == case["rare"])[:, None]
        first, last = case["bounds"]
        grid = []
        for j in range(first, last + 1):
            t = j / 100
            pair = {"target": t}
            for key, method in METHODS.items():
                sol = method(d, masks, t, RHO)
                if t == case["target"]:
                    np.testing.assert_allclose(sol.p, case[key], atol=1e-9, rtol=0)
                pair[key] = dict(p=sol.p.tolist(), **metrics(d, masks, t, sol.p))
                if key == "coverage" and not pair[key]["joint"]:
                    raise AssertionError((case, t))
            grid.append(pair)
        out.append(dict(**case, grid=grid))
    return out


def inputs(seed, directory=None):
    """Rebuild the fixed data in memory, or load equivalent user-supplied NPZs."""
    if directory is not None:
        with np.load(Path(directory) / f"seed_{seed}.npz", allow_pickle=False) as data:
            return data["M"], {case: data[case] for case in CASES}
    rng = np.random.default_rng(seed)
    n = 19552
    M = np.zeros((n, len(CLASSES)), dtype=np.int32)
    # Each pair specifies the image and box counts in RARE order.
    rare_counts = [(11, 2106), (3, 5537), (140, 450), (90, 280)]
    for c, (images, boxes) in zip(RARE, rare_counts):
        ids = rng.choice(n, images, replace=False)
        M[ids, c] = 1 + rng.multinomial(boxes - images, np.full(images, 1 / images))
    common = np.setdiff1d(np.arange(len(CLASSES)), RARE)
    cells = n * len(common)
    M[:, common] = rng.multinomial(317906 - M.sum(), np.full(cells, 1 / cells)).reshape(n, -1)
    d = synth_d(M, top_share=.87, seed=seed)
    order = np.argsort(M[:, RARE].sum(axis=1) + rng.random(n))
    rank = np.empty_like(order)
    rank[order] = np.arange(n)
    levels = np.sort(d)
    return M, dict(random=rng.permutation(d), correlated=d,
                   hard=levels[rank], easy=levels[::-1][rank])


def paired(directory=None):
    for seed in range(3):
        M, cases = inputs(seed, directory)
        if M.shape != (19552, 14) or M.sum() != 317906:
            raise ValueError(f"unexpected counts for seed {seed}")
        masks = M[:, RARE] > 0
        for case, d in cases.items():
            for j in range(1, 41):
                t = j / 100
                for name, method in METHODS.items():
                    start = perf_counter()
                    sol = method(d, masks, t, RHO)
                    elapsed = perf_counter() - start
                    row = metrics(d, masks, t, sol.p)
                    if name == "coverage" and not row["joint"]:
                        raise AssertionError((seed, case, t))
                    yield dict(seed=seed, case=case, target=t, method=name,
                               **row, seconds=elapsed)


def summary(rows):
    for case in (*CASES, "all"):
        for name in METHODS:
            group = [r for r in rows if r["method"] == name and case in ("all", r["case"])]
            result = dict(case=case, method=name, n=len(group),
                          covered_count=sum(r["covered"] for r in group),
                          joint_count=sum(r["joint"] for r in group))
            for field in ("error", "covered", "joint", "ess_frac", "seconds"):
                seeds = [np.mean([r[field] for r in group if r["seed"] == s]) for s in range(3)]
                result[field] = float(np.mean(seeds))
                result[field + "_sd"] = float(np.std(seeds, ddof=1))
            yield result


def main():
    root = Path(__file__).resolve().parents[2] / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Optional directory of seed_0.npz to seed_2.npz")
    parser.add_argument("--out", type=Path, default=root / "classic")
    args = parser.parse_args()
    start = perf_counter()
    hand = examples()
    rows = list(paired(args.data))
    stats = list(summary(rows))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("paired", rows), ("summary", stats)):
        with (args.out / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
    (args.out / "examples.json").write_text(json.dumps(hand, indent=2, allow_nan=False),
                                            encoding="utf-8")
    print(f"Verified 2 examples, wrote {len(rows)} rows in {perf_counter() - start:.3f}s")
    for row in stats:
        print(row["case"], row["method"], row["covered_count"], row["joint_count"],
              *(round(row[k], 6) for k in ("error", "ess_frac", "covered_sd", "seconds")))


if __name__ == "__main__":
    main()
