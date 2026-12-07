# -*- coding: utf-8 -*-
"""patch -> CytoFM 特征"""
import argparse, os, glob, sys
import numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cytofm_model import build_cytofm, encode

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TF = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class PatchDS(Dataset):
    def __init__(self, root):
        self.items = []
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            if os.path.isdir(d):
                c = int(os.path.basename(d))
                for p in glob.glob(os.path.join(d, "*.jpg")):
                    self.items.append((p, c))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, c = self.items[i]
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            im = Image.new("RGB", (224, 224))
        return TF(im), c, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    ds = PatchDS(args.root)
    print("[i] patches:", len(ds))
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers, pin_memory=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vit = build_cytofm(dev)

    feats, labels, paths = [], [], []
    with torch.no_grad():
        for k, (x, y, p) in enumerate(dl, 1):
            f = encode(vit, x.to(dev, non_blocking=True))
            feats.append(f.float().cpu().numpy())
            labels.append(y.numpy())
            paths.extend(p)
            if k % 100 == 0:
                print("  batch %d/%d" % (k, len(dl)), flush=True)

    F = np.concatenate(feats); L = np.concatenate(labels)
    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "feats.npy"), F)
    np.save(os.path.join(args.out, "labels.npy"), L)
    open(os.path.join(args.out, "paths.txt"), "w").write("\n".join(paths))
    print("[ok] feats", F.shape, "->", args.out)


if __name__ == "__main__":
    main()
