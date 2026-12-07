# -*- coding: utf-8 -*-
"""S2/S3: 按难度分生成某一轮的 data.yaml（train 列表不同，不改编 ultralytics）
模式:
  uniform     全量随机（对照）
  easy2hard   静态课程：第 r 轮只取最容易的 q 比例，q 随轮次增长
  selfevolve  自进化：p ∝ exp(-beta * d)，beta 随轮次增长；稀有类图像全量保留
用法:
  python curriculum_sampler.py --scores sec/scores_s1.npy --mode easy2hard \
     --round 1 --rounds 5 --data /data/zhangyan/csf_yolo --out sec/data_r1
"""
import os, sys, glob, json, argparse
import numpy as np

# 让 sec/ 下的脚本能 import 上层的 agents 包
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents.curriculum import CurriculumAgent   # 公式唯一来源，勿在本文件重写

RARE = {9, 11, 6, 12}   # 细菌 / 真菌 / 浆细胞 / 核分裂象（按 data.yaml 顺序）


def rare_images(data, split):
    out = set()
    for p in glob.glob(os.path.join(data, "labels", split, "*.txt")):
        cls = set()
        for ln in open(p, encoding="utf-8"):
            a = ln.split()
            if a:
                cls.add(int(a[0]))
        if cls & RARE:
            out.add(os.path.splitext(os.path.basename(p))[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--mode", required=True,
                    choices=["uniform", "easy2hard", "stratified", "selfevolve", "domain"])
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--data", default="/data/zhangyan/csf_yolo")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.6, help="本轮采样比例（三臂统一，保证可比）")
    ap.add_argument("--weight-direction", choices=["easy", "hard"], default="easy",
                    help="selfevolve 的权重方向：easy=后期收敛高置信；hard=后期攻难例")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rec = np.load(args.scores, allow_pickle=True)
    stems = [str(r[0]) for r in rec]
    d = np.array([float(r[1]) for r in rec])
    rng = np.random.default_rng(args.seed + args.round)
    rare = rare_images(args.data, args.split)
    n = len(stems)
    r = args.round

    if args.mode == "uniform":
        idx = rng.choice(n, size=int(n * args.frac), replace=False)

    elif args.mode == "stratified":
        # 按 d 分 4 档，每档等量采样（合计 60%），稀有类图像另行全保留
        order = np.argsort(d)
        bins = np.array_split(order, 4)
        per = max(1, int(n * args.frac) // 4)
        idx = np.concatenate([rng.choice(b, size=min(per, len(b)), replace=False)
                              for b in bins])

    elif args.mode == "easy2hard":
        # 第 1 轮取最容易 30%，最后一轮全量
        if args.rounds <= 1:
            q = args.frac                 # 单轮对照：固定取最容易的 frac 比例
        else:
            q = min(1.0, args.frac + (1.0 - args.frac) * (r - 1) / (args.rounds - 1))
        k = max(1, int(n * q))
        idx = np.argsort(d)[:k]          # d 小 = 容易

    elif args.mode == "selfevolve":
        # 公式唯一来源：CurriculumAgent（勿在本文件重写 beta / 权重）
        ca = CurriculumAgent(direction=args.weight_direction)
        m = (r - 1) / (args.rounds - 1) if args.rounds > 1 else 0.0
        p = ca.sample_weight(d, m)
        k = max(1, int(n * args.frac))
        idx = rng.choice(n, size=k, replace=False, p=p)
        print(f"     [selfevolve] m={m:.2f} beta={ca.beta(m):.2f} direction={args.weight_direction}")

    else:  # domain
        idx = np.arange(n)

    picked = set(stems[i] for i in idx) | rare     # 稀有类图像强行全保留
    picked = sorted(picked)

    os.makedirs(args.out, exist_ok=True)
    list_txt = os.path.join(args.out, "train.txt")
    with open(list_txt, "w", encoding="utf-8") as f:
        for s in picked:
            for ext in (".jpg", ".jpeg", ".png"):
                p = os.path.join(args.data, "images", args.split, s + ext)
                if os.path.exists(p):
                    f.write(p + "\n"); break

    y = os.path.join(args.out, "data.yaml")
    src = open(os.path.join(args.data, "data.yaml"), encoding="utf-8").read()
    lines = []
    for ln in src.splitlines():
        if ln.startswith("train:"):
            lines.append(f"train: {list_txt}")
        elif ln.startswith("val:"):
            lines.append(ln)
        else:
            lines.append(ln)
    open(y, "w", encoding="utf-8").write("\n".join(lines) + "\n")

    dmap = dict(zip(stems, d))
    vals = [dmap[s] for s in picked if s in dmap]
    print(f"[ok] round {r} mode {args.mode}: {len(picked)} / {n} 张 -> {y}")
    if vals:
        print(f"     本轮平均难度 {np.mean(vals):.3f}  (全体 {d.mean():.3f})")


if __name__ == "__main__":
    main()