# -*- coding: utf-8 -*-
"""在验证集上评估 4 个专家头：AUC / F1 / 准确率，并给出多数类基线"""
import os, argparse
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

GROUPS = {
    "tumor":    [13],
    "pathogen": [9, 10, 11],
    "wbc":      [0, 1, 2, 3, 4, 5, 6],
    "abnormal": [7, 8, 12],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default="/data/zhangyan/feats/val")
    ap.add_argument("--w", default="/data/zhangyan/feats/experts.npz")
    args = ap.parse_args()

    z = np.load(args.w)
    mu, sd = z["mu"], z["sd"]
    X = np.load(os.path.join(args.val, "feats.npy"))
    y = np.load(os.path.join(args.val, "labels.npy"))
    Xn = (X - mu) / sd
    print("[i] val", Xn.shape)

    print(f"{'group':10s}{'pos%':>7s}{'base_acc':>10s}{'AUC':>8s}{'F1@0':>7s}{'thr*':>7s}{'F1*':>7s}")
    for name, cls in GROUPS.items():
        t = np.isin(y, cls).astype(int)
        s = (Xn @ z[name + "_coef"].T + z[name + "_bias"]).reshape(-1)
        p = (s > 0).astype(int)
        base = max(t.mean(), 1 - t.mean())
        # 最优 F1 阈值（在验证集上扫）
        # 全范围搜索，并把 0（默认决策边界）强制纳入候选
        qs = np.concatenate([[0.0],
                             np.quantile(s, np.linspace(0.001, 0.999, 400))])
        best = max(((f1_score(t, (s > q).astype(int)), q) for q in qs),
                   key=lambda x: x[0])
        print(f"{name:10s}{t.mean()*100:>6.1f}%{base:>10.4f}"
              f"{roc_auc_score(t, s):>8.4f}{f1_score(t, p):>7.4f}"
              f"{best[1]:>7.3f}{best[0]:>7.4f}")

    print("\n判据：AUC > 0.95 即有判别力；F1@0 与 F1* 差距大说明是阈值问题而非模型问题")


if __name__ == "__main__":
    main()
