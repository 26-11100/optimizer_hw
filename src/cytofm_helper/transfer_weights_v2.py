# -*- coding: utf-8 -*-
"""v2: 按「语义位置」迁移 COCO 权重，把 Detect 头也接上
旧 head: 15(C2f P3) 16(Conv) 17(Cat) 18(C2f P4) 19(Conv) 20(Cat) 21(C2f P5) 22(Detect)
新 head: 15(C2f P3) ... 18(C2f P2) 19(Conv) 20(Cat) 21(C2f P3') 22(Conv) 23(Cat) 24(C2f P4') 25(Conv) 26(Cat) 27(C2f P5') 28(Detect)
"""
import re, torch
from ultralytics import YOLO

SRC   = r"D:\A_脑脊液形态识别\A项目环境\yolov8\yolov8n.pt"
YAML  = r"D:\LeStoreDownload\DSHarness_workspace\cytofm_helper\yolov8n-p2.yaml"
OUT   = r"D:\LeStoreDownload\DSHarness_workspace\cytofm_helper\yolov8n-p2-init-v2.pt"

OLD_LAYER_MAP = {15: 15, 18: 24, 19: 25, 21: 27}   # 有参数的层
OLD_DETECT, NEW_DETECT = 22, 28

src_model = YOLO(SRC).model.float()
dst_model = YOLO(YAML).model.float()
src, dst = src_model.state_dict(), dst_model.state_dict()


def remap(k):
    m = re.match(r"model\.(\d+)\.(.*)", k)
    if not m:
        return None
    i, rest = int(m.group(1)), m.group(2)
    if i == OLD_DETECT:
        # cv2.{0,1,2} -> cv2.{1,2,3}
        n = re.match(r"(cv[23])\.(\d)(\..*)", rest)
        if not n:
            return None
        return f"model.{NEW_DETECT}.{n.group(1)}.{int(n.group(2)) + 1}{n.group(3)}"
    if i in OLD_LAYER_MAP:
        return f"model.{OLD_LAYER_MAP[i]}.{rest}"
    return k          # backbone / 0-15 原样


hit, miss = {}, []
for k, v in src.items():
    nk = remap(k)
    if nk and nk in dst and dst[nk].shape == v.shape:
        hit[nk] = v
    else:
        miss.append(k)

dst_model.load_state_dict(hit, strict=False)
total = sum(v.numel() for v in dst.values())
got = sum(v.numel() for v in hit.values())
print(f"迁移张量: {len(hit)}/{len(dst)}")
print(f"参数覆盖率: {got/total*100:.1f}%  ({got:,}/{total:,})")

# 检查检测头是否接上
d = dst_model.model[-1]
for i in range(4):
    k = f"model.{NEW_DETECT}.cv2.{i}.0.conv.weight"
    print("  level", i, "stride", int(d.stride[i]), "loaded:", k in hit)

torch.save({"model": dst_model.half(), "epoch": -1, "best_fitness": None,
            "optimizer": None, "train_args": {}, "date": ""}, OUT)
print("saved:", OUT)
