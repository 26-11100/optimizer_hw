# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from agents import CurriculumAgent, Ctx

ca = CurriculumAgent()
ctx = Ctx()
for t in (0, 250, 500, 750, 1000):
    out = ca({"t": t, "T": 1000, "sep": 0.6, "unc": 0.4, "drift": 0.1}, ctx)
    print(f"t={t:5d}  m={out['m']:.3f}  beta={out['beta']:.2f}  stage={out['stage']}  "
          f"attnT={out['c']['attn_T']:.2f}  supW={out['c']['sup_w']:.2f}")

d = np.array([0.0, 0.1, 0.3, 0.6, 0.9])
p = ca.sample_weight(d, m=0.5)
print("\n难度->权重:", np.round(p / p.max(), 3))
d2 = ca.update_difficulty(d, r=np.array([1, 1, 0, 0, 0]))
print("更新后 d   :", np.round(d2, 3))
print("OK")
