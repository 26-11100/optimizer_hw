# -*- coding: utf-8 -*-
"""离线全链路：不依赖服务器、不联网，本地跑 ①②⑤⑥⑦⑧⑨⑩
特征在本地用 CytoFM 现算（不需要预提取的 feats.npy）

用法（Windows 本地，yolov8 环境即可）:
  python agents/run_offline.py --data D:\csf_yolo --limit 3
"""
import os, sys, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

from agents import (Ctx, QualityAgent, NormAgent, GraphAgent, ClusterAgent,
                    ExpertsAgent, FusionAgent, HeteroAgent, UncertaintyAgent)


# ---------- 本地 CytoFM 特征 ----------
def load_cytofm(ibot_path, weights_path, device="cuda"):
    os.environ["IBOT_PATH"] = ibot_path
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "cytofm_helper"))
    from cytofm_model import build_cytofm, encode
    return build_cytofm(device, weights=weights_path), encode


def crop_cells(img, labels, margin=0.15, size=224, min_side=8):
    """按标注框裁细胞块，返回 [N,224,224,3] float 与 (cls, cx, cy)"""
    W, H = img.size
    out, meta = [], []
    for c, cx, cy, w, h in labels:
        bw, bh = w * W, h * H
        if bw < min_side or bh < min_side:
            continue
        mx, my = bw * margin, bh * margin
        x1 = max(0, cx * W - bw / 2 - mx); x2 = min(W, cx * W + bw / 2 + mx)
        y1 = max(0, cy * H - bh / 2 - my); y2 = min(H, cy * H + bh / 2 + my)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        p = img.crop((int(x1), int(y1), int(x2), int(y2))).resize((size, size), Image.BICUBIC)
        out.append(np.asarray(p, dtype=np.float32))
        meta.append((c, cx, cy))
    if not out:
        return np.zeros((0, size, size, 3), np.float32), []
    return np.stack(out), meta


def read_labels(path):
    rows = []
    if os.path.exists(path):
        for ln in open(path):
            a = ln.split()
            if len(a) >= 5:
                rows.append((int(a[0]), *map(float, a[1:5])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="csf_yolo 根目录")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--ibot", default=r"D:\LeStoreDownload\DSHarness_workspace\ibot_min")
    ap.add_argument("--weights", default=r"D:\A_脑脊液形态识别\A项目环境\cytofm\weight\cytofm_weights.pth")
    ap.add_argument("--experts", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--k", type=int, default=6)
    args = ap.parse_args()

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    files = sorted(glob.glob(os.path.join(args.data, "images", args.split, "*")))[: args.limit]
    print("[i] 图像 %d 张" % len(files))
    for f in files:
        print("    ", os.path.basename(f))

    vit = enc = None
    try:
        vit, enc = load_cytofm(args.ibot, args.weights, args.device)
        print("[i] CytoFM 已加载")
    except Exception as e:
        print("[!] CytoFM 加载失败（%s），改用随机特征跑结构验证" % e)

    import torch
    import torch.nn.functional as Fn

    summary = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        img = Image.open(f).convert("RGB")
        labels = read_labels(os.path.join(args.data, "labels", args.split, stem + ".txt"))
        if not labels:
            print("[skip] %s 无标注" % stem); continue

        ctx = Ctx()
        small = np.asarray(img.resize((512, 512)))
        # ① ②
        ctx.update(QualityAgent()({"rgb": small}, ctx))
        ctx.update(NormAgent()({"rgb": small}, ctx))

        cells, meta = crop_cells(img, labels)
        if len(cells) < 4:
            print("[skip] %s 细胞数不足" % stem); continue

        # 特征
        if vit is not None:
            x = torch.from_numpy(((cells / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2)).float()
            feats = []
            with torch.no_grad():
                for i in range(0, len(x), 64):
                    feats.append(enc(vit, x[i:i + 64].to(args.device)).float().cpu().numpy())
            F = np.concatenate(feats)
        else:
            F = np.random.RandomState(0).randn(len(cells), 768).astype(np.float32)

        coords = np.array([[m[1], m[2]] for m in meta])
        y = np.array([m[0] for m in meta])

        # ⑤-⑩
        ctx.update(GraphAgent(k=args.k, dim=64)({"feats": F, "coords": coords}, ctx))
        k = min(6, max(2, len(F) // 5))
        ctx.update(ClusterAgent(k=k)({"H": ctx["H"]}, ctx))
        ctx.update(ExpertsAgent(dim=F.shape[1],
                                weights=args.experts if args.experts and os.path.exists(args.experts) else None)
                   ({"feats": F}, ctx))
        ctx.update(FusionAgent()({"expert_p": ctx["expert_p"], "H": ctx["H"],
                                  "cluster_centers": ctx["cluster_centers"]}, ctx))
        ctx.update(HeteroAgent()({"H": ctx["H"], "cluster": ctx["cluster"],
                                  "cluster_centers": ctx["cluster_centers"]}, ctx))
        ua = UncertaintyAgent(alpha=0.1).fit(ctx["P"], y % ctx["P"].shape[1])
        ctx.update(ua({}, ctx))

        tri = ctx["triage"]
        uniq, cnts = np.unique(tri, return_counts=True)
        print(f"\n== {stem}")
        print(f"   cells={len(F):3d}  Q={ctx['Q']:.3f}  edges={ctx['edge_index'].shape[1]}")
        print(f"   clusters={np.bincount(ctx['cluster'])}  phenotypes={len(ctx['phenotypes'])}")
        print(f"   gate={np.round(ctx['gate'].mean(0), 3)}  fusion_ent={ctx['sinkhorn_entropy'].mean():.3f}")
        print(f"   triage={dict(zip(uniq, cnts))}  qhat={ua.qhat:.3f}")
        summary.append((stem, len(F), ctx["Q"], ua.qhat))

    print("\n===== 汇总 =====")
    for s in summary:
        print(f"  {s[0]:40s} cells={s[1]:3d}  Q={s[2]:.3f}  qhat={s[3]:.3f}")
    print("\nOFFLINE PIPELINE OK")


if __name__ == "__main__":
    main()
