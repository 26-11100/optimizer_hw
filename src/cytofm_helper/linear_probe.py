# -*- coding: utf-8 -*-
"""CytoFM 特征上的线性探针（14 类细胞分类）"""
import argparse, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report


def load(d):
    return np.load(os.path.join(d, "feats.npy")), np.load(os.path.join(d, "labels.npy"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", default=None)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--max-iter", type=int, default=2000)
    args = ap.parse_args()

    Xtr, ytr = load(args.train)
    Xva, yva = load(args.val)
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-8
    Xtr = (Xtr - mu) / sd; Xva = (Xva - mu) / sd
    print("train", Xtr.shape, "val", Xva.shape)

    clf = LogisticRegression(max_iter=args.max_iter, C=args.C,
                             class_weight="balanced", n_jobs=-1,
                             multi_class="multinomial")
    clf.fit(Xtr, ytr)

    for tag, X, y in [("validation", Xva, yva)]:
        p = clf.predict(X)
        print("== %s ==" % tag)
        print("top-1 acc : %.4f" % accuracy_score(y, p))
        print("macro F1  : %.4f" % f1_score(y, p, average="macro", zero_division=0))
        print(classification_report(y, p, zero_division=0))

    if args.test:
        Xte, yte = load(args.test)
        Xte = (Xte - mu) / sd
        p = clf.predict(Xte)
        print("== test ==")
        print("top-1 acc : %.4f" % accuracy_score(yte, p))
        print("macro F1  : %.4f" % f1_score(yte, p, average="macro", zero_division=0))
        print(classification_report(yte, p, zero_division=0))


if __name__ == "__main__":
    main()
