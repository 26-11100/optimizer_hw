# -*- coding: utf-8 -*-
"""智能体⑧：均衡融合（熵正则最优传输 / Sinkhorn）
优先 POT，缺失时用内置 Sinkhorn（20 行，零依赖）。
"""
import numpy as np
from .base import Agent

try:
    import ot
    HAS_POT = True
except Exception:
    HAS_POT = False


def sinkhorn(C, a=None, b=None, eps=0.05, iters=200):
    """C: [N,K] 代价；返回传输计划 P [N,K]"""
    C = np.asarray(C, float)
    N, K = C.shape
    a = np.full(N, 1.0 / N) if a is None else np.asarray(a, float)
    b = np.full(K, 1.0 / K) if b is None else np.asarray(b, float)
    Kmat = np.exp(-C / max(eps, 1e-9))
    u = np.ones(N); v = np.ones(K)
    for _ in range(iters):
        u = a / (Kmat @ v + 1e-12)
        v = b / (Kmat.T @ u + 1e-12)
    return u[:, None] * Kmat * v[None, :]


class FusionAgent(Agent):
    name = "fusion"

    def __init__(self, eps=0.05, gamma=0.3, delta=0.2, iters=200):
        super().__init__(eps=eps, gamma=gamma, delta=delta, iters=iters)

    def __call__(self, inp, ctx):
        P_expert = np.asarray(inp["expert_p"], float)        # [N,E,C] 或 [N,C]
        if P_expert.ndim == 3:
            pbar = P_expert.mean(1)
        else:
            pbar = P_expert
        C = -np.log(pbar + 1e-12)
        if "H" in inp and "cluster_centers" in inp:
            H = np.asarray(inp["H"], float)
            cc = np.asarray(inp["cluster_centers"], float)
            d = np.linalg.norm(H[:, None, :] - cc[None], axis=-1)
            d = d / (d.max() + 1e-9)
            k = min(d.shape[1], C.shape[1])   # 簇数可能 ≠ 类别数，按列对齐
            C = C.copy()
            C[:, :k] = C[:, :k] + self.cfg["gamma"] * d[:, :k]
        if "prior" in inp:
            C = C - self.cfg["delta"] * np.log(np.asarray(inp["prior"], float) + 1e-12)[None, :]

        if HAS_POT:
            import ot as _ot
            a = np.full(C.shape[0], 1.0 / C.shape[0])
            b = inp.get("b", np.full(C.shape[1], 1.0 / C.shape[1]))
            P = _ot.sinkhorn(a, b, C, self.cfg["eps"], numItermax=self.cfg["iters"])
        else:
            b = inp.get("b", None)
            P = sinkhorn(C, b=b, eps=self.cfg["eps"], iters=self.cfg["iters"])

        ent = -np.sum(P * np.log(P + 1e-12), 1)
        soft = P / (P.sum(1, keepdims=True) + 1e-12)
        return {"P": soft, "sinkhorn_entropy": ent, "cost": C}
