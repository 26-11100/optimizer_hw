# -*- coding: utf-8 -*-
"""智能体⑩：不确定性量化（八源融合 + 保形预测 + 归因）"""
import numpy as np
from .base import Agent

try:
    from mapie.classification import MapieClassifier
    HAS_MAPIE = True
except Exception:
    HAS_MAPIE = False


SOURCES = ["quality", "domain", "expert_disagree", "sinkhorn_ent",
           "cls_conf", "graph", "detect", "cluster_stab"]


class UncertaintyAgent(Agent):
    name = "uncertainty"

    def __init__(self, alpha=0.1, temp=1.0):
        super().__init__(alpha=alpha, temp=temp)
        self.qhat = None
        self.cal_scores = None

    # -------- 八源归集 --------
    def collect(self, ctx):
        u = np.zeros(8)
        u[0] = 1.0 - float(ctx.get("Q") or 1.0)
        u[1] = 1.0 - float(ctx.get("s_dom") or 1.0)
        ep = ctx.get("expert_p")
        u[2] = float(np.std(ep.mean(0), axis=0).mean()) if ep is not None else 0.0
        se = ctx.get("sinkhorn_entropy")
        u[3] = float(np.mean(se) / np.log(max(2, (len(se) if se is not None else 2)))) if se is not None else 0.0
        p = ctx.get("P")
        u[4] = float(1.0 - np.mean(p.max(1))) if p is not None else 0.0
        g = ctx.get("gate")
        u[5] = float(np.mean(np.std(g, axis=1))) if g is not None else 0.0
        u[6] = float(1.0 - (ctx.get("det_conf_mean") or 1.0))
        if ctx.get("cluster") is not None:
            sizes = np.bincount(ctx["cluster"]).astype(float)
            u[7] = float(sizes.std() / max(1.0, len(ctx["cluster"])))
        else:
            u[7] = 0.0
        return u

    # -------- 保形校准 --------
    def fit(self, probs, labels, ctx=None):
        """probs [N,C]，labels [N]；用 1-softmax 作非一致性分数"""
        s = 1.0 - np.asarray(probs, float)[np.arange(len(labels)), labels]
        n = len(s)
        k = int(np.ceil((n + 1) * (1 - self.cfg["alpha"]))) - 1
        self.qhat = float(np.sort(s)[min(k, n - 1)])
        self.cal_scores = s
        self.fitted = True
        return self

    def predict_set(self, probs):
        """返回每个样本的预测集合掩码（True = 在集合内）"""
        probs = np.asarray(probs, float)
        if self.qhat is None:
            thr = probs.max(1, keepdims=True)
        else:
            thr = 1.0 - self.qhat
        return probs >= thr

    def __call__(self, inp, ctx):
        u = self.collect(ctx)
        P = ctx.get("P")
        if P is not None:
            cover = self.predict_set(P)
            n_in = cover.sum(1)
            # 判据：集合大小为 1 -> 确定；>1 -> 可疑；0 -> 不确定
            tri = np.where(n_in == 0, "uncertain",
                  np.where(n_in == 1, "confident", "suspicious"))
        else:
            tri = np.array(["unknown"])
        return {"u_sources": u, "u_total": float(u.mean()), "triage": tri,
                "conformal_qhat": self.qhat}

    def shapley(self, u, steps=64):
        """近似 Shapley：对八源均匀采样联盟，返回每个源的边际贡献"""
        d = len(u)
        rng = np.random.default_rng(0)
        phi = np.zeros(d)
        for _ in range(steps):
            perm = rng.permutation(d)
            base = 0.0
            for i in perm:
                new = base + u[i] / d
                phi[i] += new - base
                base = new
        return phi / max(1, steps / d)
