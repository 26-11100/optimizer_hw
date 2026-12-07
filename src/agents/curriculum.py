# -*- coding: utf-8 -*-
"""智能体③：课程编排（本项目核心，自写；无现成库）

职责：读上一轮的统计量，输出成熟度 m(t)、课程向量 c(t)、采样权重。
与方案 2.3 节公式一一对应。
"""
import numpy as np
from .base import Agent


class CurriculumAgent(Agent):
    name = "curriculum"

    def __init__(self, a=(0.40, 0.30, 0.20, 0.10),
                 beta=(1.0, 5.0),
                 hysteresis=(0.70, 0.60),
                 direction="easy"):
        """direction: "easy" -> p ∝ exp(-β·d)（后期收敛到高置信样本）
                      "hard" -> p ∝ exp(+β·d)（后期攻难例，经典课程）"""
        super().__init__(a=a, beta=beta, hysteresis=hysteresis, direction=direction)
        if direction not in ("easy", "hard"):
            raise ValueError(f"direction must be 'easy' or 'hard', got {direction!r}")
        self.a = np.array(a, dtype=float)
        self.beta_range = beta
        self.hy = hysteresis
        self.direction = direction
        self._stage = 0

    # ---------- 2.3 节的核心公式 ----------
    def maturity(self, t, T, sep, unc, drift):
        """m(t) = clip(a1*t/T + a2*Sep + a3*(1-U) - a4*Drift, 0, 1)"""
        a1, a2, a3, a4 = self.a
        m = a1 * (t / max(1, T)) + a2 * sep + a3 * (1.0 - unc) - a4 * drift
        return float(np.clip(m, 0.0, 1.0))

    def beta(self, m):
        """推进系数：早期小（宽容），后期大（严格）"""
        b0, b1 = self.beta_range
        return float(b0 + (b1 - b0) * m)

    def schedule(self, m):
        """课程向量 c(t)：四个调度量方向统一为「由宽容到严格」"""
        return {
            "attn_T": 2.0 - 1.7 * m,     # 注意力温度 2.0 -> 0.3
            "ent_reg": 0.5 - 0.48 * m,   # 熵正则 0.5 -> 0.02
            "div_w":   0.05 + 0.75 * m,  # 聚类发散权重 0.05 -> 0.8
            "sup_w":   0.10 + 0.90 * m,  # 监督压力 0.1 -> 1.0
            "adv_w":   0.00 + 1.00 * m,  # 域对抗强度 0 -> 1
        }

    # ---------- 阶段判定（带迟滞带，防止超参跳变） ----------
    def stage(self, m):
        enter, exit_ = self.hy
        if self._stage == 0 and m >= enter:
            self._stage = 1
        elif self._stage == 1 and m <= exit_:
            self._stage = 0
        return self._stage

    # ---------- 采样分布 ----------
    def sample_weight(self, d, m, class_w=None):
        """p_i ∝ exp(sign*β*d_i) * w(class_i)，sign 由 direction 决定

        easy: exp(-β·d)，β 越大越偏向易样本（高置信收敛）
        hard: exp(+β·d)，β 越大越偏向难样本（经典课程）；用 β(d-1) 等价且数值稳定
        """
        d = np.asarray(d, dtype=float)
        b = self.beta(m)
        z = -b * d if self.direction == "easy" else b * (d - 1.0)
        w = np.exp(z)
        if class_w is not None:
            w = w * np.asarray(class_w, dtype=float)
        s = w.sum()
        return w / s if s > 0 else np.full_like(w, 1.0 / len(w))

    def update_difficulty(self, d_prev, r, alpha=0.3):
        """d_i <- (1-alpha)*d_i + alpha*(1-r_i)"""
        d_prev = np.asarray(d_prev, dtype=float)
        r = np.asarray(r, dtype=float)
        return (1 - alpha) * d_prev + alpha * (1.0 - r)

    # ---------- 统一入口 ----------
    def __call__(self, inp, ctx):
        t = inp["t"]; T = inp["T"]
        sep = inp.get("sep", 0.5)
        unc = inp.get("unc", 0.5)
        drift = inp.get("drift", 0.0)
        m = self.maturity(t, T, sep, unc, drift)
        st = self.stage(m)
        return {
            "m": m,
            "beta": self.beta(m),
            "stage": st,
            "c": self.schedule(m),
        }
