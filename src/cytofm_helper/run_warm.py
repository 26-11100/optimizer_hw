# -*- coding: utf-8 -*-
from ultralytics import YOLO
DATA = r"D:\A_脑脊液形态识别\A项目环境\yolov8\data_toy.yaml"
PROJ = r"D:\A_脑脊液形态识别\A项目环境\yolov8\runs\p2test"
m = YOLO(r"D:\LeStoreDownload\DSHarness_workspace\cytofm_helper\yolov8n-p2-init.pt")
m.train(data=DATA, epochs=2, imgsz=320, batch=8, device=0,
        project=PROJ, name="warm", exist_ok=True, plots=False, workers=0)
print("WARM OK")
