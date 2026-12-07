# -*- coding: utf-8 -*-
"""智能体⑨：异质性建模（亚群表型 + 代表性细胞）"""
import numpy as np
from .base import Agent

try:
    import umap
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False


class HeteroAgent(Agent):
    name = "hetero"

    def __init__(self, topk=3, proj_dim=2):
        super().__init__(topk=topk, proj_dim=proj_dim)

    def __call__(self, inp, ctx):
        H = np.asarray(inp["H"], float)
        cl = np.asarray(inp["cluster"])
        centers = np.asarray(inp["cluster_centers"], float)

        # 每簇的紧致度与代表样本（离簇心最近）
        stats = []
        for c in range(len(centers)):
            idx = np.where(cl == c)[0]
            if len(idx) == 0:
                continue
            dist = np.linalg.norm(H[idx] - centers[c], axis=1)
            rep = idx[np.argsort(dist)[: self.cfg["topk"]]]
            stats.append({
                "cluster": int(c),
                "size": int(len(idx)),
                "compactness": float(dist.mean()),
                "representatives": rep.tolist(),
            })

        # 2D 投影（有 umap 用 umap，否则用 PCA）
        if len(H) > 5:
            if HAS_UMAP and len(H) > 30:
                emb = umap.UMAP(n_components=self.cfg["proj_dim"],
                                n_neighbors=min(15, len(H) - 1),
                                random_state=0).fit_transform(H)
            else:
                Xc = H - H.mean(0)
                _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
                emb = Xc @ Vt[: self.cfg["proj_dim"]].T
        else:
            emb = np.zeros((len(H), self.cfg["proj_dim"]))

        return {"phenotypes": stats, "embedding_2d": emb}
