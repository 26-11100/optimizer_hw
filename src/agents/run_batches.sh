#!/bin/bash
# 四批复现。不指定 stem 时自动挑一张真实的 val 图。
# 用法: bash agents/run_batches.sh {1|2|3|4} [stem]
set -e
# cytofm 环境同时有 sklearn 与 ultralytics，pipeline 全部步骤都能跑
PY=/data/zhangyan/anaconda3/envs/cytofm/bin/python
VAL=/data/zhangyan/csf_yolo/images/val

if [ -n "$2" ]; then
  STEM="$2"
else
  STEM=$(ls "$VAL" | head -1)
  STEM=${STEM%.*}
fi
IMG=$(ls "$VAL/$STEM".* 2>/dev/null | head -1)
if [ -z "$IMG" ]; then echo "[X] 找不到图像: $STEM (在 $VAL 下)"; exit 1; fi
echo "[i] 使用图像: $IMG"

case "$1" in
1) echo "== 批次1: ③课程 + ④检测 + ⑦专家 ==" ;;
2) echo "== 批次2: ⑤图 + ⑥聚类 + ⑧融合 ==" ;;
3) echo "== 批次3: ①质量 + ②标准化 ==" ;;
4) echo "== 批次4: ⑨异质 + ⑩不确定 ==" ;;
*) echo "用法: bash agents/run_batches.sh {1|2|3|4} [stem]"; exit 1 ;;
esac

$PY agents/run_pipeline.py --stem "$STEM" --img "$IMG"

if [ "$1" = "1" ]; then
  echo ""
  echo "-- ④ 检测需 GPU；恢复后执行： --"
  echo "CUDA_VISIBLE_DEVICES=2 $PY -c \"from ultralytics import YOLO; r=YOLO('/data/zhangyan/runs/csf_100ep/weights/best.pt').predict('$IMG', imgsz=1920, max_det=3000)[0]; print(len(r.boxes),'boxes')\""
fi