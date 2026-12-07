# -*- coding: utf-8 -*-
"""真数据驱动：对一张 val 图跑 ①②⑤⑥⑦⑧⑨⑩（CPU 可跑）
用法:
  python agents/run_pipeline.py --stem 006618_focus_30_47_164065_411435 \
      --img /data/zhangyan/csf_yolo/images/val/006618_focus_30_47_164065_411435.jpg
"""
import os, sys, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents import (Ctx, QualityAgent, NormAgent, GraphAgent, ClusterAgent,
                    ExpertsAgent, FusionAgent, HeteroAgent, UncertaintyAgent)

DATA = "/data/zhangyan/csf_yolo"
PATCH = "/data/zhangyan/cytofm_patches/val"
FEAT = "/data/zhangyan/feats/val"


def load_cells(stem):
    """按 label 行序对齐 patch：patch 文件名 {stem}_{i}.jpg，i = label 行号"""
    lp = os.path.join(DATA, "labels", "val", stem + ".txt")
    rows = []
    if os.path.exists(lp):
        for ln in open(lp):
            a = ln.split()
            if len(a) >= 5:
                rows.append((int(a[0]), float(a[1]), float(a[2])))
    paths = open(os.path.join(FEAT, "paths.txt")).read().split("\n")
    feats = np.load(os.path.join(FEAT, "feats.npy"))
    labels = np.load(os.path.join(FEAT, "labels.npy"))
    idx = {}
    for i, p in enumerate(paths):
        b = os.path.basename(p)
        if b.startswith(stem + "_"):
            try:
                j = int(b.rsplit("_", 1)[1].split(".")[0])
            except Exception:
                continue
            idx[j] = i
    keep = sorted(idx)
    if not keep:
        return None
    F = feats[[idx[j] for j in keep]]
    y = labels[[idx[j] for j in keep]]
    cxy = np.array([[rows[j][1], rows[j][2]] for j in keep if j < len(rows)])
    if len(cxy) != len(keep):
        cxy = np.stack([np.arange(len(keep)), np.zeros(len(keep))], 1)
    return F, y, cxy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--k", type=int, default=6)
    args = ap.parse_args()

    ctx = Ctx()
    # ① 质量
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    rgb = np.asarray(Image.open(args.img).convert("RGB").resize((512, 512)))
    qa = QualityAgent(); o = qa({"rgb": rgb}, ctx); ctx.update(o)
    print("[1] quality  Q=%.3f  comp=%s" % (o["Q"], np.round(o["Q_comp"], 3)))

    # ② 标准化
    na = NormAgent(); o = na({"rgb": rgb}, ctx); ctx.update(o)
    print("[2] normalize s_dom=%.3f  out=%s" % (o["s_dom"], o["rgb_norm"].shape))

    cells = load_cells(args.stem)
    if cells is None:
        print("[!] 该图没有 patch 特征，跳过 ⑤-⑩")
        return
    F, y, cxy = cells
    print("[i] cells=%d  feat=%s" % (len(F), F.shape))

    # ⑤ 图
    ga = GraphAgent(k=args.k, dim=64)
    o = ga({"feats": F, "coords": cxy}, ctx); ctx.update(o)
    print("[5] graph    H=%s edges=%d" % (o["H"].shape, o["edge_index"].shape[1]))

    # ⑥ 聚类
    ca = ClusterAgent(k=min(6, max(2, len(F) // 5)))
    o = ca({"H": ctx["H"]}, ctx); ctx.update(o)
    print("[6] cluster  sizes=%s  anomaly=%.3f" % (np.bincount(o["cluster"]), o["anomaly"].mean()))

    # ⑦ 专家（有训练好的权重就用，否则退化为随机头）
    EW = "/data/zhangyan/feats/experts.npz"
    ea = ExpertsAgent(dim=768, weights=EW if os.path.exists(EW) else None)
    o = ea({"feats": F}, ctx); ctx.update(o)   # 专家头训练在 768 维原始特征上
    print("[7] experts  p=%s gate_mean=%s %s" % (
        o["expert_p"].shape, np.round(o["gate"].mean(0), 3),
        "(loaded)" if os.path.exists(EW) else "(RANDOM - 请先跑 experts_train.py)"))

    # ⑧ 融合
    fa = FusionAgent()
    o = fa({"expert_p": ctx["expert_p"], "H": ctx["H"],
            "cluster_centers": ctx["cluster_centers"]}, ctx); ctx.update(o)
    print("[8] fusion   P=%s  ent=%.3f" % (o["P"].shape, o["sinkhorn_entropy"].mean()))

    # ⑨ 异质性
    ha = HeteroAgent()
    o = ha({"H": ctx["H"], "cluster": ctx["cluster"],
            "cluster_centers": ctx["cluster_centers"]}, ctx); ctx.update(o)
    print("[9] hetero   phenotypes=%d emb=%s" % (len(o["phenotypes"]), o["embedding_2d"].shape))

    # ⑩ 不确定性（用真实标签校准，演示用）
    ua = UncertaintyAgent(alpha=0.1).fit(ctx["P"], y % ctx["P"].shape[1])
    o = ua({}, ctx); ctx.update(o)
    print("[10] uncert  qhat=%s u=%.3f triage=%s" %
          (round(ua.qhat, 3) if ua.qhat else None, o["u_total"], dict(zip(*np.unique(o["triage"], return_counts=True)))))
    print("[10] shapley", np.round(ua.shapley(o["u_sources"]), 3))


if __name__ == "__main__":
    main()
