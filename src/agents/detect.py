# -*- coding: utf-8 -*-
"""智能体④：检测与分割
优先 ultralytics（已在服务器跑通 mAP 0.686），可选 skimage 分水岭拆重叠。
"""
import numpy as np
from .base import Agent


class DetectAgent(Agent):
    name = "detect"

    def __init__(self, weights=None, imgsz=1920, conf=0.25, max_det=3000):
        super().__init__(weights=weights, imgsz=imgsz, conf=conf, max_det=max_det)
        self.model = None
        self.args = dict(imgsz=imgsz, conf=conf, iou=0.6, max_det=max_det, verbose=False)

    def load(self):
        from ultralytics import YOLO
        self.model = YOLO(self.cfg["weights"])
        return self

    def __call__(self, inp, ctx):
        if self.model is None:
            self.load()
        r = self.model.predict(inp["path"], **self.args)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "cls": np.zeros(0, int)}
        return {
            "boxes": r.boxes.xyxy.cpu().numpy(),
            "scores": r.boxes.conf.cpu().numpy(),
            "cls": r.boxes.cls.cpu().numpy().astype(int),
        }


def watershed_split(mask, min_area=30):
    """把粘连的实例掩膜拆开（需 scikit-image）"""
    from skimage.segmentation import watershed
    from skimage.feature import peak_local_max
    from scipy import ndimage as ndi
    dist = ndi.distance_transform_edt(mask)
    coords = peak_local_max(dist, min_distance=3, labels=mask)
    markers = np.zeros_like(dist, dtype=int)
    for i, (y, x) in enumerate(coords, 1):
        markers[y, x] = i
    lab = watershed(-dist, markers, mask=mask)
    areas = ndi.sum(mask, lab, range(1, lab.max() + 1))
    keep = [i + 1 for i, a in enumerate(areas) if a >= min_area]
    out = np.zeros_like(lab)
    for i, k in enumerate(keep, 1):
        out[lab == k] = i
    return out
