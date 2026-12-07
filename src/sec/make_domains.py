# -*- coding: utf-8 -*-
"""S4: 用「图像分辨率」作为域代理，切 4 个伪域"""
import os, glob, json, argparse, collections
import PIL
PIL.Image.MAX_IMAGE_PIXELS = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/zhangyan/csf_yolo")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cnt = collections.Counter()
    files = sorted(glob.glob(os.path.join(args.data, "images", args.split, "*")))
    sizes = {}
    for f in files:
        try:
            with PIL.Image.open(f) as im:
                s = im.size
        except Exception:
            continue
        sizes[os.path.basename(f)] = s
        cnt[s] += 1

    top = [s for s, _ in cnt.most_common(4)]
    dom = {str(i): [] for i in range(4)}
    dom["other"] = []
    for f, s in sizes.items():
        key = str(top.index(s)) if s in top else "other"
        dom[key].append(f)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"top_sizes": [list(s) for s in top],
               "domains": dom},
              open(args.out, "w"), indent=1)
    print("[ok] 域大小:", {k: len(v) for k, v in dom.items()})
    print("     分辨率:", [list(s) for s in top])


if __name__ == "__main__":
    main()