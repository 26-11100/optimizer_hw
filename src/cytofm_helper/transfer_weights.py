# -*- coding: utf-8 -*-
"""把 yolov8n.pt 的 COCO 权重按「同名同形状」迁移到 P2 模型，得到热启动权重"""
import torch
from ultralytics import YOLO

SRC = r"D:\A_脑脊液形态识别\A项目环境\yolov8\yolov8n.pt"
YAML = r"D:\LeStoreDownload\DSHarness_workspace\cytofm_helper\yolov8n-p2.yaml"
OUT = r"D:\LeStoreDownload\DSHarness_workspace\cytofm_helper\yolov8n-p2-init.pt"

src = YOLO(SRC).model.float().state_dict()
dst_model = YOLO(YAML).model.float()
dst = dst_model.state_dict()

hit, skipped = {}, []
for k, v in dst.items():
    if k in src and src[k].shape == v.shape:
        hit[k] = src[k]
    else:
        skipped.append(k)

dst_model.load_state_dict(hit, strict=False)
print("transferred:", len(hit), "of", len(dst))
print("skipped (shape/name mismatch):", len(skipped))
print("skipped sample:", skipped[:6])

total = sum(v.numel() for v in dst.values())
got = sum(v.numel() for v in hit.values())
print(f"参数覆盖率: {got/total*100:.1f}%  ({got:,}/{total:,})")

ckpt = {"model": dst_model.half(), "epoch": -1, "best_fitness": None,
        "optimizer": None, "train_args": {}, "date": ""}
torch.save(ckpt, OUT)
print("saved:", OUT)
