# -*- coding: utf-8 -*-
"""300 张样例试点：从 E 数据集(CSF 14 类)的 test 划分抽 n 张，用基线检测器逐图打分。

定义（与 src/sec/difficulty_probe.py 一致）:
  d_i = 1 - F1_i, F1 由「预测框 vs GT」在 IoU >= 0.5、类别一致的贪心匹配下统计。
  记录: tp / fp / fn / n_boxes / n_pathogen / n_bacteria / n_fungus / classes / has_rare_img

运行（需要 ultralytics + torch，即本机 yolov8 环境）:
  python score_pilot.py --images "E:\\脑脊液2026-已整理\\dataset_portable\\coco_det_14class\\images\\test" \
      --labels "D:\\csf_yolo\\labels\\test" \
      --weights "D:\\A_脑脊液形态识别\\A项目环境\\yolov8\\100epoch_res\\weights_csf_100ep.pt" \
      --out pilot300_samples.json --n 300 --seed 300 --imgsz 1920

输出 JSON = 公共数据标准（见 common.py 的 STANDARD_FIELDS）:
  {"desc", "source", "params", "samples": [{"stem","d","f1","tp","fp","fn",
   "n_boxes","n_pathogen","n_bacteria","n_fungus","classes","has_rare_img"}, ...]}
"""
import argparse
import glob
import json
import os
import random
import time

PATHOGEN = {9, 10, 11}       # 细菌 / 隐球菌 / 真菌孢子及菌丝
RARE = {9, 11, 6, 12}        # 细菌 / 真菌 / 浆细胞 / 核分裂象（稀有类，图像级）
BACTERIA, FUNGUS = 9, 11
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, x2 - x1), max(0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(path, W, H):
    out = []
    if os.path.exists(path):
        for ln in open(path, encoding='utf-8'):
            p = ln.split()
            if len(p) >= 5:
                c = int(p[0])
                cx, cy, w, h = map(float, p[1:5])
                out.append((c, ((cx - w / 2) * W, (cy - h / 2) * H,
                                (cx + w / 2) * W, (cy + h / 2) * H)))
    return out


def list_images(images_dir):
    files = {}
    for ext in IMG_EXT:
        for fp in glob.glob(os.path.join(images_dir, '*' + ext)):
            stem = os.path.splitext(os.path.basename(fp))[0]
            files[stem] = fp
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=r'E:\脑脊液2026-已整理\dataset_portable\coco_det_14class\images\test')
    ap.add_argument('--labels', default=r'D:\csf_yolo\labels\test')
    ap.add_argument('--weights', default=r'D:\A_脑脊液形态识别\A项目环境\yolov8\100epoch_res\weights_csf_100ep.pt')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pilot300_samples.json'))
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--seed', type=int, default=300)
    ap.add_argument('--imgsz', type=int, default=1920)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--miou', type=float, default=0.6)
    ap.add_argument('--max-det', type=int, default=3000)
    args = ap.parse_args()

    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    from ultralytics import YOLO

    files = list_images(args.images)
    stems = sorted(files)
    if args.n > len(stems):
        raise SystemExit('图片数 %d < n=%d' % (len(stems), args.n))
    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(stems, args.n))
    print('[i] 候选图片 %d, 抽取 %d (seed=%d)' % (len(stems), len(chosen), args.seed), flush=True)

    model = YOLO(args.weights)
    rows = []
    t0 = time.time()
    for k, stem in enumerate(chosen, 1):
        fp = files[stem]
        im = Image.open(fp)
        W, H = im.size
        im.close()
        gt = load_gt(os.path.join(args.labels, stem + '.txt'), W, H)
        r = model.predict(fp, imgsz=args.imgsz, conf=args.conf, iou=args.miou,
                          max_det=args.max_det, verbose=False)[0]
        preds = [] if r.boxes is None else list(zip(
            r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)))
        used = set()
        tp = 0
        for b, c in preds:
            best, bi = 0.0, -1
            for gi, (gc, gb) in enumerate(gt):
                if gc != c:
                    continue
                v = iou(b, gb)
                if v > best:
                    best, bi = v, gi
            if best >= 0.5 and bi not in used:
                used.add(bi)
                tp += 1
        fp_n = len(preds) - tp
        fn_n = len(gt) - tp
        den = 2 * tp + fp_n + fn_n
        f1 = 2 * tp / den if den > 0 else 0.0
        cls = [c for c, _ in gt]
        rows.append({
            'stem': stem,
            'd': round(1.0 - f1, 6),
            'f1': round(f1, 6),
            'tp': tp, 'fp': fp_n, 'fn': fn_n,
            'n_boxes': len(gt),
            'n_pathogen': sum(1 for c in cls if c in PATHOGEN),
            'n_bacteria': sum(1 for c in cls if c == BACTERIA),
            'n_fungus': sum(1 for c in cls if c == FUNGUS),
            'classes': sorted(set(cls)),
            'has_rare_img': bool(set(cls) & RARE),
        })
        if k % 25 == 0 or k == len(chosen):
            print('  %d/%d  %.0fs' % (k, len(chosen), time.time() - t0), flush=True)

    out = {
        'desc': 'CSF 难度试点：从 E 数据集 14 类 test 划分随机抽 %d 张，用基线检测器逐图打分 d=1-F1 '
                '(类别一致、IoU>=0.5 贪心匹配)' % args.n,
        'source': {'images': args.images, 'labels': args.labels, 'weights': args.weights},
        'params': {'n': args.n, 'seed': args.seed, 'imgsz': args.imgsz, 'conf': args.conf,
                   'iou': args.miou, 'max_det': args.max_det, 'match_iou': 0.5, 'class_aware': True},
        'fields': ['stem', 'd', 'f1', 'tp', 'fp', 'fn', 'n_boxes', 'n_pathogen',
                   'n_bacteria', 'n_fungus', 'classes', 'has_rare_img'],
        'samples': rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    ds = [r['d'] for r in rows]
    print('[ok] %d 张 -> %s  ( %.0fs )' % (len(rows), args.out, time.time() - t0))
    print('[i] d 均值 %.3f 标准差 %.3f 最小 %.3f 最大 %.3f  |  病原体框 %d / 总框 %d' % (
        sum(ds) / len(ds), (sum((x - sum(ds) / len(ds)) ** 2 for x in ds) / len(ds)) ** 0.5,
        min(ds), max(ds), sum(r['n_pathogen'] for r in rows), sum(r['n_boxes'] for r in rows)))


if __name__ == '__main__':
    main()
