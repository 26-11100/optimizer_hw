#!/bin/bash
# S3: 自进化课程 5 轮闭环
# 用法: cd /data/zhangyan && bash sec/run_sec.sh
set -e
DATA=/data/zhangyan/csf_yolo
SEC=/data/zhangyan/sec
PY=/data/zhangyan/anaconda3/envs/yolov8/bin/python
YOLO=/data/zhangyan/anaconda3/envs/yolov8/bin/yolo
DEV=${DEV:-2}
mkdir -p $SEC

SCORES=$SEC/scores_s1.npy
PREV=""

for r in 1 2 3 4 5; do
  echo "=========== ROUND $r ==========="
  $PY sec/curriculum_sampler.py --scores $SCORES --mode selfevolve \
      --round $r --rounds 5 --data $DATA --out $SEC/data_r$r

  MODEL=${PREV:-/data/zhangyan/runs/csf_100ep/weights/best.pt}
  CUDA_VISIBLE_DEVICES=$DEV $YOLO detect train \
      data=$SEC/data_r$r/data.yaml model=$MODEL \
      imgsz=1280 batch=8 epochs=20 patience=100 \
      project=$SEC runs name=r$r exist_ok=True

  PREV=$SEC/r$r/weights/last.pt

  CUDA_VISIBLE_DEVICES=$DEV $YOLO detect val \
      model=$SEC/r$r/weights/best.pt data=$DATA/data.yaml \
      imgsz=1920 batch=1 max_det=3000 > $SEC/r$r.val.txt 2>&1

  CUDA_VISIBLE_DEVICES=$DEV $PY sec/difficulty_probe.py \
      --weights $SEC/r$r/weights/best.pt --data $DATA --split train \
      --probe $SEC/probe500.txt --out $SEC/scores_round$r.npy

  SCORES=$SEC/scores_round$r.npy
  echo "round $r done"
done
echo "ALL DONE"