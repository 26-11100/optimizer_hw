# -*- coding: utf-8 -*-
"""智能体①：质量域识别
输出四项质量分量 + 综合分 Q + 域嵌入 z_dom。零硬依赖（numpy + opencv 可选）。
"""
import numpy as np
from .base import Agent

try:
    import cv2
except Exception:
    cv2 = None


def _sharpness(gray):
    g32 = np.ascontiguousarray(gray, dtype=np.float32)
    if cv2 is not None:
        try:
            return float(cv2.Laplacian(g32, cv2.CV_32F).var())
        except Exception:
            pass
    g = g32.astype(np.float64)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def _stain_uniformity(rgb):
    """MGG 双染的通道比稳定性：R/G、B/G 的标准差越小越均匀"""
    r, g, b = [rgb[..., i].astype(np.float64) + 1.0 for i in range(3)]
    rg, bg = r / g, b / g
    return float(1.0 / (1.0 + rg.std() + bg.std()))


def _noise(rgb):
    """高频残差能量估计"""
    g = rgb.mean(-1).astype(np.float64)
    k = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]) / 4.0
    return float(np.abs(g[1:-1, 1:-1] - k).mean())


def _artifact(rgb):
    """近白/近黑像素比例，近似碎屑与空玻片"""
    g = rgb.mean(-1)
    return float(((g > 245) | (g < 15)).mean())


class QualityAgent(Agent):
    name = "quality"

    def __init__(self, w=(0.35, 0.25, 0.20, 0.20)):
        super().__init__(w=w)
        self.w = np.array(w, float)
        self.mu = self.sd = None

    def components(self, rgb):
        g = rgb.mean(-1)
        s = _sharpness(g); u = _stain_uniformity(rgb)
        n = _noise(rgb);   a = _artifact(rgb)
        # 归一化到 [0,1] 的粗尺度
        s_n = s / (s + 200.0)
        n_n = 1.0 / (1.0 + n)
        a_n = 1.0 - min(1.0, a * 5)
        return np.array([s_n, u, n_n, a_n], float)

    def __call__(self, inp, ctx):
        rgb = np.asarray(inp["rgb"], dtype=np.float32)
        c = self.components(rgb)
        Q = float(np.dot(self.w, c))
        z = inp.get("feat")  # 可选：主干特征，用 PCA 降维后作域嵌入
        if z is not None:
            z = np.asarray(z, float)
            if self.mu is not None:
                z = (z - self.mu) / (self.sd + 1e-8)
            z = z[:32]
        return {"Q": Q, "Q_comp": c, "z_dom": z}

    def fit(self, feats, ctx=None):
        F = np.asarray(feats, float)
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-8
        self.fitted = True
        return self
