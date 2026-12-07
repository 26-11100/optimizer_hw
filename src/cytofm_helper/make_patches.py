# -*- coding: utf-8 -*-
"""YOLO 标注框 -> 224x224 细胞块"""
import argparse, os, glob
from multiprocessing import Pool
from PIL import Image


def crop_one(job):
    img_path, lines, out_dir, imgsz, margin, min_side = job
    stem = os.path.splitext(os.path.basename(img_path))[0]
    n = 0
    try:
        im = Image.open(img_path).convert("RGB")
    except Exception:
        return 0
    W, H = im.size
    for i, ln in enumerate(lines):
        p = ln.split()
        if len(p) < 5:
            continue
        c = int(p[0]); cx, cy, w, h = map(float, p[1:5])
        bw, bh = w * W, h * H
        if bw < min_side or bh < min_side:
            continue
        mx, my = bw * margin, bh * margin
        x1 = max(0, cx * W - bw / 2 - mx); x2 = min(W, cx * W + bw / 2 + mx)
        y1 = max(0, cy * H - bh / 2 - my); y2 = min(H, cy * H + bh / 2 + my)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        patch = im.crop((int(x1), int(y1), int(x2), int(y2))).resize((imgsz, imgsz), Image.BICUBIC)
        d = os.path.join(out_dir, "%02d" % c)
        os.makedirs(d, exist_ok=True)
        patch.save(os.path.join(d, "%s_%d.jpg" % (stem, i)), quality=92)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--min-side", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    jobs = []
    for lp in glob.glob(os.path.join(args.data, "labels", args.split, "*.txt")):
        stem = os.path.splitext(os.path.basename(lp))[0]
        img = None
        for ext in (".jpg", ".jpeg", ".png"):
            q = os.path.join(args.data, "images", args.split, stem + ext)
            if os.path.exists(q):
                img = q; break
        if img is None:
            continue
        with open(lp) as f:
            lines = [x.strip() for x in f if x.strip()]
        if lines:
            jobs.append((img, lines, args.out, args.imgsz, args.margin, args.min_side))

    print("[i] images:", len(jobs), "workers:", args.workers)
    done = 0
    with Pool(args.workers) as pool:
        for k, n in enumerate(pool.imap_unordered(crop_one, jobs, chunksize=8), 1):
            done += n
            if k % 500 == 0:
                print("  %d/%d images, %d patches" % (k, len(jobs), done), flush=True)
    print("[ok] patches:", done, "->", args.out)


if __name__ == "__main__":
    main()
