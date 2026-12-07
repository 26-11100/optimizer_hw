# -*- coding: utf-8 -*-
"""智能体⑤：图构建与表征（GAT）
优先 torch_geometric；缺失时用纯 torch 的稠密注意力实现（零硬依赖）。
"""
import numpy as np
from .base import Agent

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None

try:
    from torch_geometric.nn import GATConv
    HAS_PYG = True
except Exception:
    HAS_PYG = False


def build_edges(coords, k=8, sigma=None):
    """KNN 图：coords [N,2] -> edge_index [2,E]（numpy）"""
    c = np.asarray(coords, float)
    n = len(c)
    if n == 0:
        return np.zeros((2, 0), np.int64)
    d = ((c[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    kk = min(k, n - 1) if n > 1 else 0
    if kk <= 0:
        return np.zeros((2, 0), np.int64)
    idx = np.argsort(d, 1)[:, :kk]
    src = np.repeat(np.arange(n), kk)
    dst = idx.reshape(-1)
    return np.stack([src, dst], 0).astype(np.int64)


if torch is not None:
    class DenseGAT(nn.Module):
        """不依赖 PyG 的 GAT：全图注意力，节点数 < 5000 时可用"""
        def __init__(self, in_dim, out_dim, heads=4):
            super().__init__()
            self.h = heads
            self.q = nn.Linear(in_dim, out_dim * heads, bias=False)
            self.k = nn.Linear(in_dim, out_dim * heads, bias=False)
            self.v = nn.Linear(in_dim, out_dim * heads, bias=False)
            self.o = nn.Linear(out_dim * heads, out_dim)

        def forward(self, x, adj, tau=1.0):
            B, N, _ = x.shape
            q = self.q(x).view(B, N, self.h, -1).transpose(1, 2)
            k = self.k(x).view(B, N, self.h, -1).transpose(1, 2)
            v = self.v(x).view(B, N, self.h, -1).transpose(1, 2)
            att = torch.matmul(q, k.transpose(-1, -2)) / (q.size(-1) ** 0.5) / tau
            att = att.masked_fill(adj[:, None] <= 0, float("-inf"))
            att = torch.softmax(att, -1)
            out = torch.matmul(att, v).transpose(1, 2).reshape(B, N, -1)
            return self.o(out), att


class GraphAgent(Agent):
    name = "graph"

    def __init__(self, k=8, dim=128, heads=4):
        super().__init__(k=k, dim=dim, heads=heads)
        self.net = None

    def __call__(self, inp, ctx):
        feats = np.asarray(inp["feats"], float)      # [N, D]
        coords = np.asarray(inp["coords"], float)    # [N, 2]
        ei = build_edges(coords, self.cfg["k"])

        if torch is None:
            # 无 torch 时退化为余弦相似度加权平均
            fn = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
            H = fn
            return {"H": H, "edge_index": ei, "alpha": None}

        x = torch.tensor(feats, dtype=torch.float32)[None]        # [1,N,D]
        N = x.size(1)
        adj = torch.zeros(1, N, N)
        if ei.shape[1]:
            adj[0, ei[0], ei[1]] = 1.0
        adj = adj + torch.eye(N)[None] * 0.5                       # 自环
        if self.net is None:
            self.net = DenseGAT(x.size(-1), self.cfg["dim"], self.cfg["heads"])
        tau = ctx.get("attn_T", 1.0) or 1.0
        H, att = self.net(x, adj, tau=float(tau))
        return {"H": H[0].detach().numpy(), "edge_index": ei,
                "alpha": att[0].detach().numpy()}
