# -*- coding: utf-8 -*-
"""智能体⑩ 的真正验证：保形预测的覆盖率与集合大小
协议：val 对半分成 calibration / test，绝不在同一批数据上既校准又评估。
用法: python agents/calibrate.py [--alpha 0.1]
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.linear_model import LogisticRegression
from agents.uncertainty import UncertaintyAgent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/data/zhangyan/feats/train")
    ap.add_argument("--val", default="/data/zhangyan/feats/val")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--max-iter", type=int, default=500)
    args = ap.parse_args()

    Xtr = np.load(os.path.join(args.train, "feats.npy"))
    ytr = np.load(os.path.join(args.train, "labels.npy"))
    Xva = np.load(os.path.join(args.val, "feats.npy"))
    yva = np.load(os.path.join(args.val, "labels.npy"))
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-8
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    print("[i] train", Xtr.shape, "val", Xva.shape)

    clf = LogisticRegression(max_iter=args.max_iter, class_weight="balanced", n_jobs=-1)
    clf.fit(Xtr, ytr)
    P = clf.predict_proba(Xva)
    print("[i] val top-1 acc = %.4f" % (P.argmax(1) == yva).mean())

    # 对半切：前一半校准，后一半评估
    n = len(P)
    half = n // 2
    ua = UncertaintyAgent(alpha=args.alpha).fit(P[:half], yva[:half])

    cover = ua.predict_set(P[half:])
    y = yva[half:]
    hits = cover[np.arange(len(y)), y]
    size = cover.sum(1)
    n_in = size

    print("\n===== 保形预测（alpha=%.2f）=====" % args.alpha)
    print("经验覆盖率      : %.4f   (目标 >= %.2f)" % (hits.mean(), 1 - args.alpha))
    print("平均集合大小    : %.2f / %d" % (size.mean(), P.shape[1]))
    print("单元素集合占比  : %.3f  (确定)" % (n_in == 1).mean())
    print("多元素集合占比  : %.3f  (可疑)" % (n_in > 1).mean())
    print("空集合占比      : %.3f  (不确定)" % (n_in == 0).mean())

    print("\n逐类覆盖率（只列样本多的几类）:")
    names = ['中性粒','淋巴','单核','嗜酸','嗜碱','反应性','浆细胞','核固缩',
             '涂抹','细菌','隐球菌','真菌','核分裂象','肿瘤']
    for c in range(P.shape[1]):
        m = y == c
        if m.sum() < 30:
            continue
        print(f"  {names[c]:6s} n={m.sum():5d}  覆盖 {hits[m].mean():.3f}  "
              f"平均集合 {size[m].mean():.2f}")

    print("\n判据：经验覆盖率应 >= 1-alpha = %.2f；集合越小越好" % (1 - args.alpha))


if __name__ == "__main__":
    main()
