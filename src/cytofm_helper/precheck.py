# -*- coding: utf-8 -*-
"""预检：把 CytoFM 分类器作用在 YOLO 的【预测框】上，看能不能纠正错判
用法:
  CUDA_VISIBLE_DEVICES=2 python precheck.py --limit 400
"""
import os, sys, glob, json, argparse
import numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from ultralytics import YOLO

sys.path.insert(0, "/data/zhangyan/cytofm_helper2")
from cytofm_model import build_cytofm, encode

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TF = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

VAL_IMG = "/data/zhangyan/csf_yolo/images/val"
VAL_LBL = "/data/zhangyan/csf_yolo/labels/val"
WEIGHT  = "/data/zhangyan/runs/csf_100ep/weights/best.pt"
OUT     = "/data/zhangyan/precheck"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, x2 - x1), max(0, y2 - y1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(stem):
    p = os.path.join(VAL_LBL, stem + ".txt")
    out = []
    if os.path.exists(p):
        for ln in open(p):
            a = ln.split()
            if len(a) >= 5:
                out.append((int(a[0]), *map(float, a[1:5])))
    return out


class Crops(Dataset):
    def __init__(self, recs):
        self.recs = recs
    def __len__(self):
        return len(self.recs)
    def __getitem__(self, i):
        p = self.recs[i][0]
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            im = Image.new("RGB", (224, 224))
        return TF(im), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    os.makedirs(os.path.join(OUT, "crops"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(VAL_IMG, "*")))
    if args.limit:
        files = files[: args.limit]
    print(f"[i] 待推理图像: {len(files)}", flush=True)

    m = YOLO(WEIGHT)
    recs = []
    for k, f in enumerate(files, 1):
        stem = os.path.splitext(os.path.basename(f))[0]
        gt = load_gt(stem)
        if not gt:
            continue
        try:
            im = Image.open(f).convert("RGB")
        except Exception:
            continue
        Wd, Ht = im.size
        gts = [(c, ((cx-w/2)*Wd, (cy-h/2)*Ht, (cx+w/2)*Wd, (cy+h/2)*Ht))
               for c, cx, cy, w, h in gt]
        r = m.predict(f, imgsz=args.imgsz, conf=args.conf, iou=0.6,
                      max_det=3000, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        for j, (b, cf, cl) in enumerate(zip(xyxy, confs, clss)):
            best, bi = 0.0, -1
            for gi, (_, gb) in enumerate(gts):
                v = iou(b, gb)
                if v > best:
                    best, bi = v, gi
            gt_cls = gts[bi][0] if (best >= 0.5 and bi >= 0) else -1
            x1, y1, x2, y2 = b
            mw, mh = (x2-x1)*0.1, (y2-y1)*0.1
            box = (int(max(0, x1-mw)), int(max(0, y1-mh)),
                   int(min(Wd, x2+mw)), int(min(Ht, y2+mh)))
            if box[2]-box[0] < 4 or box[3]-box[1] < 4:
                continue
            cp = os.path.join(OUT, "crops", f"{stem}_{j}.jpg")
            im.crop(box).resize((224, 224), Image.BICUBIC).save(cp, quality=90)
            recs.append((cp, int(cl), float(cf), int(gt_cls)))
        if k % 100 == 0:
            print(f"  {k}/{len(files)} imgs, {len(recs)} boxes", flush=True)

    print(f"[i] 共 {len(recs)} 个预测框", flush=True)
    json.dump(recs, open(os.path.join(OUT, "records.json"), "w"))

    # ---- 提特征 ----
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vit = build_cytofm(dev)
    dl = DataLoader(Crops(recs), batch_size=128, num_workers=8, pin_memory=True)
    feats, idxs = [], []
    with torch.no_grad():
        for n, (x, ii) in enumerate(dl, 1):
            feats.append(encode(vit, x.to(dev, non_blocking=True)).float().cpu().numpy())
            idxs.append(ii.numpy())
            if n % 40 == 0:
                print(f"  feat batch {n}/{len(dl)}", flush=True)
    F = np.concatenate(feats)

    # ---- 用训练集特征重训线性分类器 ----
    from sklearn.linear_model import LogisticRegression
    Xtr = np.load("/data/zhangyan/feats/train/feats.npy")
    ytr = np.load("/data/zhangyan/feats/train/labels.npy")
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-8
    print("[i] 训练线性分类器 ...", flush=True)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)
    clf.fit((Xtr - mu) / sd, ytr)
    pred2 = clf.predict((F - mu) / sd)

    # ---- 评估：只看匹配上的框 ----
    yolo_cls = np.array([r[1] for r in recs])
    gt_cls   = np.array([r[3] for r in recs])
    ok = gt_cls >= 0
    y_gt, p1, p2 = gt_cls[ok], yolo_cls[ok], pred2[ok]
    a1 = (p1 == y_gt); a2 = (p2 == y_gt)
    print("\n================ 预检结果 ================")
    print(f"匹配上的预测框: {ok.sum()}  (未匹配/假阳性: {(~ok).sum()})")
    print(f"YOLO  分类正确率: {a1.mean():.4f}  ({a1.sum()})")
    print(f"CytoFM 分类正确率: {a2.mean():.4f}  ({a2.sum()})")
    fix = int((~a1 & a2).sum()); brk = int((a1 & ~a2).sum())
    print(f"YOLO 判错 → CytoFM 纠正: {fix}")
    print(f"YOLO 判对 → CytoFM 弄错: {brk}")
    print(f"净收益: {fix - brk:+d}  ({(fix-brk)/max(1,a1.sum()):+.2%})")

    print("\n逐类（CytoFM 重判 vs YOLO 原判，按真实类别）:")
    names = m.names
    for c in range(len(names)):
        s = y_gt == c
        if s.sum() == 0:
            continue
        print(f"  {names[c]:16s} n={s.sum():6d}  YOLO {a1[s].mean():.3f}  CytoFM {a2[s].mean():.3f}")


if __name__ == "__main__":
    main()
