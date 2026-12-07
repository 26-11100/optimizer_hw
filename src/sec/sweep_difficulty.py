# -*- coding: utf-8 -*-
"""难度—覆盖 Pareto 扫描（v2）。

修正两点：
  1. solve_lambda 在 λ<0 时以 d.min() 为中心，避免 exp 溢出导致二分失效；
  2. 覆盖约束改为「相对均匀曝光比」rel_c = (Σ_{i∈c} p_i) / (|c|/n)，
     即该类图像获得的采样概率相对均匀采样的倍率。ρ=0.5 表示"至少拿到均匀的一半"。

真实运行（服务器）:
    python sec/sweep_difficulty.py --scores sec/scores_s1.npy \
        --labels /data/zhangyan/csf_yolo/labels --split train --out sec/sweep
本地演练（无 scores 时按已测分布模拟 d，类别结构取真实标签）:
    python sec/sweep_difficulty.py --labels D:/csf_yolo/labels --synthetic --out sweep
"""
import argparse
import csv
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CLASSES = ["中性粒", "淋巴", "单核", "嗜酸", "嗜碱", "反应性淋巴", "浆细胞", "核固缩",
           "涂抹", "细菌", "隐球菌", "真菌", "核分裂象", "肿瘤"]
RARE = [9, 11, 6, 12]          # 与 curriculum_sampler.py 的 RARE 一致


def _parse_one(path):
    cnt = np.zeros(len(CLASSES), dtype=np.int32)
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                a = ln.split()
                if a:
                    c = int(a[0])
                    if 0 <= c < len(CLASSES):
                        cnt[c] += 1
    except Exception:
        pass
    return cnt


def load_box_matrix(labels_dir, split, cache=None, workers=32):
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        print(f"[cache] {cache}  ({len(z['stems'])} 张)", flush=True)
        return list(z["stems"]), z["M"]
    files = sorted(glob.glob(os.path.join(labels_dir, split, "*.txt")))
    if not files:
        raise SystemExit(f"no labels under {labels_dir}/{split}")
    print(f"[io] 解析 {len(files)} 个标签文件…", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_parse_one, files))
    stems = [os.path.splitext(os.path.basename(f))[0] for f in files]
    M = np.vstack(rows)
    if cache:
        np.savez_compressed(cache, stems=np.array(stems, dtype=object), M=M)
        print(f"[cache] 已写 {cache}", flush=True)
    return stems, M


def load_scores(path):
    rec = np.load(path, allow_pickle=True)
    if rec.ndim == 1 and rec.dtype == object:
        stems = [str(r[0]) for r in rec]
        d = np.array([float(r[1]) for r in rec], dtype=float)
        return stems, d
    return None, np.asarray(rec, dtype=float).ravel()


def synth_d(M, top_share=0.87, seed=0):
    """边际按已测分布 Beta(0.6,3.6)（均值 0.143、标准差 0.153），
    再用真实稀有框密度排序，使「最难 10% 占 top_share 的稀有框」。"""
    rng = np.random.default_rng(seed)
    n = len(M)
    base = np.sort(rng.beta(0.6, 3.6, size=n))
    rare_boxes = M[:, RARE].sum(1).astype(float)
    denom = rare_boxes.max() + 1e-9
    noise = rng.normal(0, 1, size=n)

    def assign(sigma):
        score = rare_boxes / denom + sigma * noise
        order = np.argsort(-score)
        d = np.empty(n)
        d[order] = base[::-1]
        return d

    def share(d):
        k = max(1, int(0.1 * n))
        top = np.argsort(-d)[:k]
        return rare_boxes[top].sum() / max(rare_boxes.sum(), 1e-9)

    lo, hi = 1e-3, 3.0
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if share(assign(mid)) > top_share:
            lo = mid
        else:
            hi = mid
    return assign(0.5 * (lo + hi))


def _mean_d(d, lam, dmax, dmin):
    c = dmax if lam >= 0 else dmin          # 以近端为中心，避免 exp 上溢
    z = np.clip(lam * (d - c), -700, 0)
    w = np.exp(z)
    return float((w * d).sum() / w.sum())


def solve_lambda(d, target, iters=120):
    d = np.asarray(d, float)
    dmax, dmin = d.max(), d.min()
    if target <= dmin:
        return -np.inf
    if target >= dmax:
        return np.inf
    lo, hi = -80.0, 80.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _mean_d(d, mid, dmax, dmin) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=None)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="sweep")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--rho", type=float, default=0.5, help="相对均匀曝光的下限倍率")
    ap.add_argument("--grid", type=int, default=40)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    cache = args.out + ".boxmatrix.npz"
    stems, M = load_box_matrix(args.labels, args.split, cache=cache, workers=args.workers)
    n = len(stems)
    print(f"[data] {n} 张图, {int(M.sum())} 个框", flush=True)

    if args.scores and not args.synthetic:
        s2, d = load_scores(args.scores)
        if s2 is not None and len(s2) == n:
            idx = {s: i for i, s in enumerate(stems)}
            keep = [i for i, s in enumerate(s2) if s in idx]
            d = np.array([d[i] for i in keep], float)
            M = M[[idx[s2[i]] for i in keep]]
            n = len(d)
        print(f"[data] 真实 d: mean={d.mean():.4f} std={d.std():.4f}", flush=True)
    else:
        d = synth_d(M)
        print(f"[data] 模拟 d: mean={d.mean():.4f} std={d.std():.4f}", flush=True)

    k = max(1, int(0.1 * n))
    rare_boxes = M[:, RARE].sum(1).astype(float)
    top = np.argsort(-d)[:k]
    print(f"[check] 最难 10% 稀有框占比 = "
          f"{rare_boxes[top].sum() / max(rare_boxes.sum(), 1e-9):.3f}（实测 0.87）", flush=True)

    # 每类的图像数与标注量（决定约束是否可能满足）
    for c in RARE:
        nimg = int((M[:, c] > 0).sum())
        print(f"       {CLASSES[c]:6s} {nimg:5d} 张图 / {int(M[:, c].sum()):6d} 框",
              flush=True)

    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    targets = np.linspace(lo, hi, args.grid)
    rows = []
    for t in targets:
        lam = solve_lambda(d, t)
        c0 = d.max() if lam >= 0 else d.min()
        z = np.clip(lam * (d - c0), -700, 0)
        p = np.exp(z)
        p /= p.sum()
        ess = 1.0 / np.sum(p ** 2)
        row = {"target_d": round(float(t), 5), "lambda": round(float(lam), 3),
               "mean_d": round(float((p * d).sum()), 5),
               "ess": round(float(ess), 1), "ess_frac": round(float(ess / n), 4)}
        rels = []
        for c in RARE:
            mask = M[:, c] > 0
            if mask.any():
                rel = float(p[mask].sum() / (mask.sum() / n))
            else:
                rel = float("nan")
            row["rel_" + CLASSES[c]] = round(rel, 4)
            rels.append(rel)
        row["min_rel"] = round(float(np.nanmin(rels)), 4)
        row["bind"] = int(row["min_rel"] < args.rho)
        rows.append(row)

    csv_path = args.out + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[out] {csv_path}", flush=True)

    ok = [r for r in rows if not r["bind"]]
    if ok:
        print(f"[kkt] 满足 ρ={args.rho} 的最低目标难度 d* = {ok[0]['target_d']:.3f}"
              f"（再低就有类被挤出）", flush=True)
    binds = [r for r in rows if r["bind"]]
    if binds:
        print(f"[kkt] 覆盖约束自 target_d={binds[0]['target_d']:.3f} 起变紧"
              f"（min 相对曝光 {binds[0]['min_rel']:.3f} < ρ={args.rho}）", flush=True)
    else:
        print("[kkt] 全区间覆盖约束不紧", flush=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False
        td = [r["target_d"] for r in rows]
        fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))

        ax[0].plot(td, [r["mean_d"] for r in rows], lw=2, label="实际 Ē[d]")
        ax[0].plot(td, td, "k--", lw=1, alpha=.55, label="目标 d*")
        ax[0].set_xlabel("目标平均难度 d*"); ax[0].set_ylabel("平均难度")
        ax[0].set_title("(a) 对偶解精度"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

        ax[1].plot(td, [r["ess_frac"] for r in rows], lw=2, color="#C55A11")
        ax[1].set_xlabel("目标平均难度 d*"); ax[1].set_ylabel("ESS / n")
        ax[1].set_title("(b) 有效样本量（多样性代价）"); ax[1].grid(alpha=.3)

        for c in RARE:
            ax[2].plot(td, [r["rel_" + CLASSES[c]] for r in rows], lw=1.8, label=CLASSES[c])
        ax[2].axhline(args.rho, color="r", ls="--", lw=1.2, label=f"约束 ρ={args.rho}")
        ax[2].set_yscale("log")
        ax[2].set_xlabel("目标平均难度 d*"); ax[2].set_ylabel("相对均匀曝光倍率（log）")
        ax[2].set_title("(c) 稀有类曝光 vs 课程难度"); ax[2].legend(fontsize=7)
        ax[2].grid(alpha=.3)

        fig.suptitle("课程采样：目标难度 ↑ → 多样性 ↓ → 稀有类被挤出（约束开始变紧的位置即乘子非零之处）",
                     fontsize=10.5)
        fig.tight_layout()
        png = args.out + ".png"
        fig.savefig(png, dpi=150)
        print(f"[out] {png}", flush=True)
    except Exception as e:
        print("[warn] 绘图失败:", e, flush=True)


if __name__ == "__main__":
    main()
