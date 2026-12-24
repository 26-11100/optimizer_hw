import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE.parent / "data" / "csf_real_params.json").read_text(encoding="utf-8"))
THEORY = json.loads((HERE.parent / "data" / "theory_m4.json").read_text(encoding="utf-8"))
S = DATA["S"]
W = DATA["W"]
P = sum(s * w for s, w in zip(S, W))


def entropy(q):
    return -sum(v * math.log(v) for v in q if v > 0) / math.log(3)


def alpha_star(hmin):
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = (lo + hi) / 2
        q = [(1 - mid) / 3, (1 - mid) / 3, mid + (1 - mid) / 3]
        if entropy(q) >= hmin:
            lo = mid
        else:
            hi = mid
    return lo


def q_of(n, B, split, hmin):
    stage = min(2, int(3 * n / B))
    a = alpha_star(hmin)
    q = [(1 - a) / 3, (1 - a) / 3, (1 - a) / 3]
    q[stage] += a
    return q


def coverage(n, B, split, hmin, steps=200):
    dt = n / steps
    acc = 0.0
    for i in range(steps):
        t = (i + 0.5) * dt
        qv = q_of(t, B, split, hmin)
        acc += sum(qj * wj for qj, wj in zip(qv, W)) / P * dt
    return 1.0 - math.exp(-acc)


def first_hit(B, rho, hmin, split, steps=400):
    for i in range(1, steps + 1):
        n = B * i / steps
        if coverage(n, B, split, hmin) >= rho and entropy(q_of(n, B, split, hmin)) >= hmin:
            return n / B * 100
    return None


def theory_numbers():
    rg = THEORY["theta_rg"]
    target = THEORY["stage_vecs"]["3"][-1]
    delta = math.sqrt(sum((a - b) ** 2 for a, b in zip(rg, target)))
    return {
        "K_rg": round(THEORY["K_rg"], 3),
        "K_cl_J3": round(THEORY["K_cl"]["3"], 3),
        "delta": round(delta, 4),
        "n_min": THEORY["n_min"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--hmin", type=float, default=0.45)
    ap.add_argument("--split", type=float, default=0.4)
    a = ap.parse_args()
    hit = first_hit(a.B, a.rho, a.hmin, a.split)
    out = {
        "method": "M4_theory",
        "hit_pct": None if hit is None else round(hit, 1),
        "c_end": round(coverage(a.B, a.B, a.split, a.hmin), 4),
        "H_end": round(entropy(q_of(a.B, a.B, a.split, a.hmin)), 4),
        "theory": theory_numbers(),
    }
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
