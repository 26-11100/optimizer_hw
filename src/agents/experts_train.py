# -*- coding: utf-8 -*-
"""给智能体⑦训练 4 个二分类专家头（CPU，约 5-10 分钟）
4 个专家按临床语义划分：
  E0 肿瘤 vs 其余
  E1 病原体（细菌/真菌/隐球菌）vs 其余
  E2 白细胞（中性/淋巴/单核/嗜酸/嗜碱/反应性/浆）vs 其余
  E3 非肿瘤性异常形态（核固缩/涂抹/核分裂象）vs 其余
"""
import os, argparse
import numpy as np
from sklearn.linear_model import LogisticRegression

GROUPS = {
    "tumor":  [13],
    "pathogen": [9, 10, 11],
    "wbc": [0, 1, 2, 3, 4, 5, 6],
    "abnormal": [7, 8, 12],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/data/zhangyan/feats/train")
    ap.add_argument("--out", default="/data/zhangyan/feats/experts.npz")
    ap.add_argument("--max-iter", type=int, default=300)
    args = ap.parse_args()

    X = np.load(os.path.join(args.train, "feats.npy"))
    y = np.load(os.path.join(args.train, "labels.npy"))
    mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-8
    Xn = (X - mu) / sd
    print("[i] train", Xn.shape)

    out = {"mu": mu, "sd": sd}
    for name, cls in GROUPS.items():
        t = np.isin(y, cls).astype(int)
        clf = LogisticRegression(max_iter=args.max_iter, class_weight="balanced", n_jobs=-1)
        clf.fit(Xn, t)
        out[name + "_coef"] = clf.coef_.astype(np.float32)
        out[name + "_bias"] = clf.intercept_.astype(np.float32)
        acc = clf.score(Xn, t)
        print(f"  {name:9s} pos={t.sum():6d} ({t.mean()*100:.1f}%)  train_acc={acc:.4f}")

    np.savez(args.out, **out)
    print("[ok] ->", args.out)


if __name__ == "__main__":
    main()
