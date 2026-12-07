# -*- coding: utf-8 -*-
"""智能体②：标准化与域适配
Macenko（优先 torchstain，缺失时用内置 SVD 版）+ 梯度反转层 GRL
"""
import numpy as np
from .base import Agent

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None


def macenko_np(rgb, beta=0.15, alpha=1.0):
    """简化 Macenko：光密度分解 + SVD 取主方向。输入 uint8 RGB [H,W,3]"""
    img = rgb.astype(np.float32) + 1.0
    od = -np.log10(img / 255.0)
    m = od.reshape(-1, 3)
    m = m[np.all(m > beta, 1)]
    if len(m) < 100:
        return rgb
    cov = np.cov(m.T)
    _, vecs = np.linalg.eigh(cov)
    v = vecs[:, [1, 2]]                      # 取前两个非平凡方向
    proj = m @ v
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = v @ np.array([np.cos(lo), np.sin(lo)])
    v2 = v @ np.array([np.cos(hi), np.sin(hi)])
    V = np.stack([v1, v2], 1)
    C_sub = np.clip(np.linalg.lstsq(V, m.T, rcond=None)[0], 0, None)
    scale = np.percentile(C_sub, 95, axis=1, keepdims=True) + 1e-6

    # 对全图求浓度（不是只对过滤后的像素）
    od_flat = od.reshape(-1, 3)
    C_all = np.clip(np.linalg.lstsq(V, od_flat.T, rcond=None)[0], 0, None)
    Cn = C_all / scale * 0.8
    od_new = (V @ Cn).T.reshape(od.shape)
    out = np.clip(255.0 * np.power(10.0, -od_new), 0, 255)
    return out.astype(np.uint8)


class NormAgent(Agent):
    name = "normalize"

    def __init__(self, mode="macenko"):
        super().__init__(mode=mode)
        self.mode = mode
        self._tt = None
        if mode == "torchstain":
            try:
                from torchstain.torch.normalizers import MacenkoNormalizer  # noqa
                self._tt = MacenkoNormalizer()
            except Exception:
                self.mode = "macenko"

    def __call__(self, inp, ctx):
        rgb = np.asarray(inp["rgb"])
        if self.mode == "torchstain" and self._tt is not None:
            import torch as T
            x = T.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            try:
                _, _, out = self._tt.normalize(x)
                rgb_n = (out.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            except Exception:
                rgb_n = macenko_np(rgb)
        else:
            rgb_n = macenko_np(rgb)
        # 域匹配得分：与参考均值的 MMD 的粗替代（协方差距离）
        ref = ctx.get("stain_ref")
        s_dom = 1.0
        if ref is not None:
            a = rgb_n.reshape(-1, 3).mean(0)
            s_dom = float(1.0 / (1.0 + np.abs(a - ref).mean()))
        return {"rgb_norm": rgb_n, "s_dom": s_dom}


if torch is not None:
    class GradReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lam):
            ctx.lam = lam
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -ctx.lam * g, None

    class DomainDiscriminator(nn.Module):
        """域对抗：输入特征，输出域 logits"""
        def __init__(self, dim=768, n_dom=2):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(0.2),
                                     nn.Linear(256, n_dom))

        def forward(self, x, lam=1.0):
            return self.net(GradReverse.apply(x, lam))
