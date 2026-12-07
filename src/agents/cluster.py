# -*- coding: utf-8 -*-
"""智能体⑥：两阶段聚类（粗聚类 + 自训练精修 + 异常性评分）"""
import numpy as np
from .base import Agent

try:
    from sklearn.cluster import KMeans
    HAS_SK = True
except Exception:
    HAS_SK = False


def _kmeans(X, k, iters=40, seed=0):
    """无 sklearn 时的 numpy k-means++"""
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = [rng.integers(n)]
    for _ in range(k - 1):
        d = np.min(((X[:, None, :] - X[idx][None]) ** 2).sum(-1), 1)
        p = d / (d.sum() + 1e-12)
        idx.append(rng.choice(n, p=p))
    C = X[idx].copy()
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), 1)
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = X[m].mean(0)
    return C, lab


class ClusterAgent(Agent):
    name = "cluster"

    def __init__(self, k=8, refine_iters=10, nu=1.0):
        super().__init__(k=k, refine_iters=refine_iters, nu=nu)
        self.centers = None
        self.cov_inv = None

    def _soft(self, H, centers):
        d = ((H[:, None, :] - centers[None]) ** 2).sum(-1)
        q = (1 + d / self.cfg["nu"]) ** (-(self.cfg["nu"] + 1) / 2)
        return q / (q.sum(1, keepdims=True) + 1e-12)

    def __call__(self, inp, ctx):
        H = np.asarray(inp["H"], float)
        k = min(self.cfg["k"], max(2, len(H) // 3))
        if HAS_SK:
            centers = KMeans(n_clusters=k, n_init=10, random_state=0).fit(H).cluster_centers_
        else:
            centers, _ = _kmeans(H, k)
            centers = np.asarray(centers, float)

        # 自训练精修（DEC 的简化）：锐化目标分布 p，再最小二乘更新中心
        q = self._soft(H, centers)
        for _ in range(self.cfg["refine_iters"]):
            f = q.sum(0) + 1e-9
            p = (q ** 2 / f) / (q ** 2 / f).sum(1, keepdims=True)
            centers = (p.T @ H) / (p.sum(0)[:, None] + 1e-9)
            q = self._soft(H, centers)

        # 异常性：到最近中心的马氏距离
        dif = H - centers[q.argmax(1)]
        cov = np.cov(H.T) + 1e-6 * np.eye(H.shape[1])
        inv = np.linalg.pinv(cov)
        maha = np.sqrt(np.einsum("ni,ij,nj->n", dif, inv, dif))
        anomaly = (maha - maha.min()) / (np.ptp(maha) + 1e-9)

        self.centers = centers
        return {"cluster": q.argmax(1), "q_soft": q, "anomaly": anomaly,
                "cluster_centers": centers}
