# -*- coding: utf-8 -*-
from ultralytics import YOLO

YAML = r"D:\LeStoreDownload\DSHarness_workspace\cytofm_helper\yolov8n-p2.yaml"
DATA = r"D:\A_脑脊液形态识别\A项目环境\yolov8\data_toy.yaml"
PROJ = r"D:\A_脑脊液形态识别\A项目环境\yolov8\runs\p2test"

m = YOLO(YAML)
m.train(data=DATA, epochs=3, imgsz=320, batch=8, device=0,
        project=PROJ, name="smoke", exist_ok=True, plots=False,
        workers=0, val=True, verbose=True)
print("SMOKE OK")
