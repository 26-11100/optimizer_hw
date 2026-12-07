# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from agents import (Ctx, CurriculumAgent, QualityAgent, NormAgent,
                    GraphAgent, ClusterAgent, ExpertsAgent, FusionAgent,
                    HeteroAgent, UncertaintyAgent)

rng = np.random.default_rng(0)
ctx = Ctx()

# ① 质量
qa = QualityAgent()
rgb = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
o1 = qa({"rgb": rgb}, ctx); ctx.update(o1)
print("① quality  Q=%.3f comp=%s" % (o1["Q"], np.round(o1["Q_comp"], 2)))

# ② 标准化
na = NormAgent(mode="macenko")
o2 = na({"rgb": rgb}, ctx); ctx.update(o2)
print("② normalize out shape", o2["rgb_norm"].shape, "s_dom=%.3f" % o2["s_dom"])

# ⑤ 图
N, D = 60, 32
H0 = rng.normal(size=(N, D)).astype(np.float32)
coords = rng.uniform(0, 500, (N, 2))
ga = GraphAgent(k=6, dim=16)
o5 = ga({"feats": H0, "coords": coords}, ctx); ctx.update(o5)
print("⑤ graph    H", o5["H"].shape, "edges", o5["edge_index"].shape[1])

# ⑥ 聚类
ca = ClusterAgent(k=4)
o6 = ca({"H": o5["H"]}, ctx); ctx.update(o6)
print("⑥ cluster  labels", np.bincount(o6["cluster"]), "anomaly mean %.3f" % o6["anomaly"].mean())

# ⑦ 专家
ea = ExpertsAgent(dim=o5["H"].shape[1])
o7 = ea({"feats": o5["H"]}, ctx); ctx.update(o7)
print("⑦ experts  p", o7["expert_p"].shape, "gate", o7["gate"].shape)

# ⑧ 融合
fa = FusionAgent()
o8 = fa({"expert_p": o7["expert_p"], "H": o5["H"],
         "cluster_centers": o6["cluster_centers"]}, ctx); ctx.update(o8)
print("⑧ fusion   P", o8["P"].shape, "ent mean %.3f" % o8["sinkhorn_entropy"].mean())

# ⑨ 异质性
ha = HeteroAgent()
o9 = ha({"H": o5["H"], "cluster": o6["cluster"],
         "cluster_centers": o6["cluster_centers"]}, ctx); ctx.update(o9)
print("⑨ hetero   phenotypes", len(o9["phenotypes"]), "emb", o9["embedding_2d"].shape)

# ⑩ 不确定性
# 用融合后的 P 当作 probs，先校准再预测
labels = rng.integers(0, o8["P"].shape[1], len(o8["P"]))
ua = UncertaintyAgent(alpha=0.1).fit(o8["P"], labels)
o10 = ua({}, ctx); ctx.update(o10)
print("⑩ uncert   qhat=%s u_total=%.3f triage=%s" %
      (round(ua.qhat, 3) if ua.qhat else None, o10["u_total"], set(o10["triage"])))
print("   shapley ", np.round(ua.shapley(o10["u_sources"]), 3))

print("\nALL 8 AGENTS OK")
