# -*- coding: utf-8 -*-
"""S1: 给训练样本打难度分 d_i（可验证奖励 r_i 的补）
d_i = 1 - F1_i，F1_i 由「预测框 vs GT」在 IoU 0.5 下逐图统计
用法:
  CUDA_VISIBLE_DEVICES=2 python difficulty_probe.py \
     --weights runs/csf_100ep/weights/best.pt --data /data/zhangyan/csf_yolo \
     --split train --limit 3000 --imgsz 1920 --out sec/scores_s1.npy
"""
import os, glob, argparse
import numpy as np
from ultralytics import YOLO


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, x2 - x1), max(0, y2 - y1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(path, W, H):
    out = []
    if os.path.exists(path):
        for ln in open(path):
            p = ln.split()
            if len(p) >= 5:
                c = int(p[0]); cx, cy, w, h = map(float, p[1:5])
                out.append((c, ((cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--probe", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    files = sorted(glob.glob(os.path.join(args.data, "images", args.split, "*")))
    if args.probe:
        keep = set(open(args.probe).read().split())
        files = [f for f in files if os.path.basename(f) in keep or
                 os.path.splitext(os.path.basename(f))[0] in keep]
    if args.limit:
        files = files[: args.limit]
    print(f"[i] 图像 {len(files)}", flush=True)

    m = YOLO(args.weights)
    rows = []
    for k, f in enumerate(files, 1):
        stem = os.path.splitext(os.path.basename(f))[0]
        try:
            im = Image.open(f); W, H = im.size; im.close()
        except Exception:
            continue
        gt = load_gt(os.path.join(args.data, "labels", args.split, stem + ".txt"), W, H)
        r = m.predict(f, imgsz=args.imgsz, conf=args.conf, iou=0.6,
                      max_det=3000, verbose=False)[0]
        preds = [] if r.boxes is None else list(zip(
            r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)))
        used = set(); tp = 0
        for b, c in preds:
            best, bi = 0.0, -1
            for gi, (gc, gb) in enumerate(gt):
                if gc != c:
                    continue
                v = iou(b, gb)
                if v > best:
                    best, bi = v, gi
            if best >= 0.5 and bi not in used:
                used.add(bi); tp += 1
        fp = len(preds) - tp
        fn = len(gt) - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        rows.append((stem, 1.0 - f1, len(gt), tp, fp, fn))
        if k % 200 == 0:
            print(f"  {k}/{len(files)}", flush=True)

    arr = np.array(rows, dtype=object)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, arr, allow_pickle=True)
    d = np.array([r[1] for r in rows], dtype=float)
    print(f"\n[ok] {len(rows)} 样本 -> {args.out}")
    print(f"d 均值 {d.mean():.3f} 标准差 {d.std():.3f} "
          f"分位 10/50/90 = {np.percentile(d,10):.3f}/{np.percentile(d,50):.3f}/{np.percentile(d,90):.3f}")
    hard = d >= np.percentile(d, 90)
    print(f"最难 10% 的平均 GT 框数: {np.mean([rows[i][2] for i in range(len(rows)) if hard[i]]):.1f}  "
          f"全体: {np.mean([r[2] for r in rows]):.1f}")


if __name__ == "__main__":
    main()
