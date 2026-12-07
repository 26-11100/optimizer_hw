# -*- coding: utf-8 -*-
"""智能体⑦：多专家分型 + 门控 + 开放集分数
4 个专家对应：淋巴造血肿瘤 / CNS外实体瘤 / CNS原发瘤 / 非肿瘤性异常形态
"""
import numpy as np
from .base import Agent

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None

GROUPS = {
    "heme":  [13],         # 肿瘤细胞（在 14 类里只有一类，实际部署可细分）
    "solid": [13],
    "cns":   [13],
    "nonneoplastic": [7, 8, 12],   # 核固缩 / 涂抹 / 核分裂象
}


class ExpertsAgent(Agent):
    name = "experts"

    def __init__(self, n_experts=4, n_cls=14, dim=768, temp=1.0, weights=None):
        super().__init__(n_experts=n_experts, n_cls=n_cls, dim=dim, temp=temp)
        self.heads = None
        self.gate = None
        self.w = None
        if weights:
            z = np.load(weights)
            self.w = {k: z[k] for k in z.files}

    def _build(self, dim):
        self.heads = nn.ModuleList([nn.Linear(dim, self.cfg["n_cls"])
                                    for _ in range(self.cfg["n_experts"])])
        self.gate = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(),
                                  nn.Linear(64, self.cfg["n_experts"]))

    def _binary_logits(self, F_):
        """用训练好的 4 个二分类器给出「该细胞属于该组」的分数，再映射成 14 类 logits"""
        mu, sd = self.w["mu"], self.w["sd"]
        if F_.shape[1] != mu.shape[1]:
            raise ValueError(
                f"ExpertsAgent 期望 {mu.shape[1]} 维特征（CytoFM 原始特征），"
                f"收到 {F_.shape[1]} 维。若传入的是图嵌入 H，请改为传 F。")
        Xn = (F_ - mu) / sd
        E = []
        for name in ("tumor", "pathogen", "wbc", "abnormal"):
            s = Xn @ self.w[name + "_coef"].T + self.w[name + "_bias"]
            s = s.reshape(-1)
            E.append(s)
        E = np.stack(E, 1)                      # [N,4]
        # 组->类别的映射矩阵 M[r, c] = 1 表示类 c 属于组 r
        from .experts_train import GROUPS  # noqa
        M = np.zeros((4, self.cfg["n_cls"]), float)
        for r, name in enumerate(("tumor", "pathogen", "wbc", "abnormal")):
            for c in GROUPS[name]:
                if c < self.cfg["n_cls"]:
                    M[r, c] = 1.0
        logits = E @ M                          # [N, C]
        return logits, E

    def __call__(self, inp, ctx):
        F_ = np.asarray(inp["feats"], float)
        if self.w is not None:
            logits, E = self._binary_logits(F_)
            p = np.exp(E - E.max(1, keepdims=True))
            pe = p / p.sum(1, keepdims=True)
            gate = np.tile(pe, (1, 1))[:, : self.cfg["n_experts"]]
            P = np.exp(logits - logits.max(1, keepdims=True))
            P = P / P.sum(1, keepdims=True)
            return {"expert_p": np.repeat(P[:, None], self.cfg["n_experts"], 1),
                    "gate": gate,
                    "open_set": -np.log(np.sort(P, 1)[:, -2:].sum(1) + 1e-12)}
        if torch is None:
            # 无 torch：均匀门控 + softmax 线性
            logits = F_ @ np.random.RandomState(0).randn(F_.shape[1], self.cfg["n_cls"]) * 0.01
            p = np.exp(logits - logits.max(1, keepdims=True))
            return {"expert_p": np.repeat((p / p.sum(1, keepdims=True))[:, None], 4, 1),
                    "gate": np.full((len(F_), 4), 0.25), "open_set": np.zeros(len(F_))}

        x = torch.tensor(F_, dtype=torch.float32)
        if self.heads is None:
            self._build(x.size(1))
        logits = torch.stack([h(x) for h in self.heads], 0)        # [E,N,C]
        w = torch.softmax(self.gate(x), -1).T                      # [E,N]
        p = torch.softmax(logits / self.cfg["temp"], -1)
        mixed = (w[..., None] * p).sum(0)
        # 开放集：Energy = -T log sum exp(logits/T)
        energy = -self.cfg["temp"] * torch.logsumexp(mixed / self.cfg["temp"], -1)
        return {"expert_p": p.permute(1, 0, 2).detach().numpy(),
                "gate": w.T.detach().numpy(),
                "open_set": energy.detach().numpy()}
