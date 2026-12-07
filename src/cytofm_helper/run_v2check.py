from ultralytics import YOLO
DATA = r"D:\A_脑脊液形态识别\A项目环境\yolov8\data_toy.yaml"
m = YOLO(r"D:\LeStoreDownload\DSHarness_workspace\cytofm_helper\yolov8n-p2-init-v2.pt")
m.train(data=DATA, epochs=1, imgsz=320, batch=8, device=0,
        project=r"D:\A_脑脊液形态识别\A项目环境\yolov8\runs\p2test", name="v2check",
        exist_ok=True, plots=False, workers=0)
print("V2 OK")
