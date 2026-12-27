# -*- coding: utf-8 -*-
"""公共框架：把 300 张试点样例（E 数据集 test 划分，见 score_pilot.py）接进
sampling_opt 的 4 个方法文件（m1_uniform / m2_curriculum / m3_entropy / m4_theory）。

数据标准（pilot300_samples.json 的 samples 每条）:
    stem, d, f1, tp, fp, fn, n_boxes, n_pathogen, n_bacteria, n_fungus,
    classes, has_rare_img
  + 本模块统一算出的 bucket（0=易 / 1=中 / 2=难，按 d 的 70/20/10 分位，
    与 data/csf_real_params.json 的分桶口径一致）

衔接方式（不复制方法逻辑）:
  1. importlib 载入 ../m*/method.py；4 个模块都暴露 q_of(n,B,split,hmin)、entropy(q)、
     coverage(n,B,split,hmin)、first_hit(B,rho,hmin,split)，并在模块级持有 S / W / P。
  2. 把试点样例汇总出的 S / W / P 绑定到模块的 S / W / P 上（同一接口）。
  3. 桶级 q -> 逐图 p:  p_i = q_{bucket(i)} / n_bucket（桶内均匀——各方法隐含的假设）。
  4. 指标:
     汇总口径（原报告/原公式）: c(n) = 1 - exp(-∫ r dn)，r = Σ q_j W_j / P
     逐图精确口径（离散有放回）: c_img(n) = 1 - Σ_i (a_i/A)·(1 - p_i)^{n·N}
        a_i = 样例 i 的病原体框数，A = Σ a_i，N = 样例数；n∈[0,B] 为预算占比。
"""
import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLING_OPT = HERE.parent
REPO = SAMPLING_OPT.parent
DEFAULT_SAMPLES = HERE / 'pilot300_samples.json'

STANDARD_FIELDS = ('stem', 'd', 'n_boxes', 'n_pathogen', 'n_bacteria',
                   'n_fungus', 'classes', 'has_rare_img')
METHODS = [
    ('M1_uniform', 'm1_uniform'),
    ('M2_curriculum', 'm2_curriculum'),
    ('M3_entropy', 'm3_entropy'),
    ('M4_theory', 'm4_theory'),
]


def load_pilot(path=None):
    p = Path(path) if path else DEFAULT_SAMPLES
    j = json.loads(p.read_text(encoding='utf-8'))
    for i, r in enumerate(j['samples']):
        miss = [k for k in STANDARD_FIELDS if k not in r]
        if miss:
            raise ValueError('sample %d 缺字段 %s' % (i, miss))
    return j


def bucketize(samples, cuts=(0.70, 0.90)):
    """按 d 升序切分位：前 70% 易 / 70–90% 中 / 最后 10% 难。返回 bucket 下标(0/1/2)。"""
    order = sorted(range(len(samples)), key=lambda i: samples[i]['d'])
    n = len(samples)
    c1, c2 = int(round(n * cuts[0])), int(round(n * cuts[1]))
    b = [0] * n
    for k, i in enumerate(order):
        b[i] = 0 if k < c1 else (1 if k < c2 else 2)
    return b


def summarize(samples, buckets):
    """按桶汇总 S(占比) / W(每图病原体框数期望) / P = Σ S_j W_j。"""
    n = len(samples)
    stats, S, W = [], [], []
    for j in range(3):
        idx = [i for i in range(n) if buckets[i] == j]
        ni = len(idx)
        n_path = sum(samples[i]['n_pathogen'] for i in idx)
        n_box = sum(samples[i]['n_boxes'] for i in idx)
        s = ni / n if n else 0.0
        w = n_path / ni if ni else 0.0
        stats.append({
            'bucket': j,
            'n_images': ni,
            's': s,
            'w': w,
            'mean_d': (sum(samples[i]['d'] for i in idx) / ni) if ni else 0.0,
            'n_boxes': n_box,
            'n_pathogen': n_path,
            'pathogen_density': (n_path / n_box) if n_box else 0.0,
            'rare_img_frac': (sum(1 for i in idx if samples[i]['has_rare_img']) / ni) if ni else 0.0,
        })
        S.append(s)
        W.append(w)
    P = sum(a * b for a, b in zip(S, W))
    return {
        'S': S, 'W': W, 'P': P, 'n': n, 'buckets': stats,
        'n_boxes': sum(s['n_boxes'] for s in samples),
        'n_pathogen': sum(s['n_pathogen'] for s in samples),
    }


def load_method(dirname):
    fp = SAMPLING_OPT / dirname / 'method.py'
    spec = importlib.util.spec_from_file_location('pilot_' + dirname, str(fp))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bind_stats(mod, stats):
    """把试点汇总出的 S/W/P 绑定到方法模块（方法自带 q_of/coverage/first_hit/entropy 接口不变）。"""
    mod.S = list(stats['S'])
    mod.W = list(stats['W'])
    mod.P = stats['P']


def per_image_p(q, buckets, counts):
    """桶级 q -> 逐图 p: p_i = q_{bucket(i)} / n_bucket；返回长度 N 的列表。"""
    return [float(q[buckets[i]]) / counts[buckets[i]] for i in range(len(buckets))]


def image_coverage(n, p_of_n, a, A, steps=200):
    """逐图精确覆盖率（时间相关的 p_i(t) 也适用）:
    已用预算占比 n（预算 B=1 时 n∈[0,1]），总抽样 k = n*N（有放回）。
    逐图不发生未命中:  1 - p_i(t) 每步连乘 -> 对数累计
      log_un_i(n) = ∫_0^n N·log(1 - p_i(t)) dt
      c_img(n) = 1 - Σ_i (a_i/A)·exp(log_un_i)
    其中 N = 样例数, a_i = 样例 i 的病原体框数, A = Σ a_i。
    """
    if A <= 0:
        return 0.0
    N = len(a)
    dt = n / steps
    log_un = [0.0] * N
    for k in range(steps):
        t = (k + 0.5) * dt
        p = p_of_n(t)
        for i in range(N):
            if a[i] > 0 and p[i] > 0:
                log_un[i] += N * dt * math.log1p(-p[i])
    s = 0.0
    for i in range(N):
        if a[i] > 0:
            s += a[i] * math.exp(log_un[i])
    return 1.0 - s / A


def first_hit_image(B, rho, hmin, p_of_n, entropy_of_n, a, A, steps=400):
    """在逐图精确口径下找首次达标预算占比（c_img>=rho 且 H>=hmin）。"""
    for i in range(1, steps + 1):
        n = B * i / steps
        if image_coverage(n, p_of_n, a, A) >= rho and entropy_of_n(n) >= hmin:
            return n / B * 100
    return None


def evaluate(samples, buckets, params):
    """对 4 个方法各算一份结果（汇总口径 + 逐图口径 + 逐图 p 汇总）。"""
    B = params.get('B', 1.0)
    rho = params.get('rho', 0.5)
    hmin = params.get('hmin', 0.45)
    split = params.get('split', 0.4)
    stats = summarize(samples, buckets)
    counts = [sum(1 for b in buckets if b == j) for j in range(3)]
    a = [s['n_pathogen'] for s in samples]
    A = float(sum(a))
    mean_a = A / len(samples) if samples else 0.0
    out = {'params': {'B': B, 'rho': rho, 'hmin': hmin, 'split': split},
           'stats': stats, 'counts': counts, 'methods': []}
    for name, dirname in METHODS:
        mod = load_method(dirname)
        bind_stats(mod, stats)
        q_end = mod.q_of(B, B, split, hmin)
        H_end = mod.entropy(q_end)
        r_end = sum(qj * wj for qj, wj in zip(q_end, stats['W'])) / stats['P']
        hit_agg = mod.first_hit(B, rho, hmin, split)
        c_end_agg = mod.coverage(B, B, split, hmin)
        p_end = per_image_p(q_end, buckets, counts)
        hit_img = first_hit_image(
            B, rho, hmin,
            lambda n: per_image_p(mod.q_of(n, B, split, hmin), buckets, counts),
            lambda n: mod.entropy(mod.q_of(n, B, split, hmin)),
            a, A)
        c_end_img = image_coverage(B, lambda n: per_image_p(mod.q_of(n, B, split, hmin), buckets, counts), a, A)
        ess = 1.0 / (len(p_end) * sum(pi * pi for pi in p_end)) if len(p_end) else 0.0
        out['methods'].append({
            'method': name,
            'q_end': [round(x, 6) for x in q_end],
            'H_end': round(H_end, 4),
            'r_end': round(r_end, 4),
            'hit_pct': None if hit_agg is None else round(hit_agg, 2),
            'hit_img_pct': None if hit_img is None else round(hit_img, 2),
            'c_end': round(c_end_agg, 4),
            'c_end_img': round(c_end_img, 4),
            'p_max': round(max(p_end), 6),
            'p_min': round(min(p_end), 8),
            'E_pathogen_per_draw': round(sum(pi * ai for pi, ai in zip(p_end, a)), 4),
            'rel_exposure': round(sum(pi * ai for pi, ai in zip(p_end, a)) / mean_a, 4) if mean_a else 0.0,
            'ess_n': round(ess, 4),
        })
    return out


def run(samples_path=None, params=None):
    params = dict(params or {})
    j = load_pilot(samples_path)
    samples = j['samples']
    buckets = bucketize(samples)
    for i, r in enumerate(samples):
        r['bucket'] = buckets[i]
    ev = evaluate(samples, buckets, params)
    ev['meta'] = {k: j.get(k) for k in ('desc', 'source', 'params') if k in j}
    ev['samples_path'] = str(samples_path or DEFAULT_SAMPLES)
    return ev


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', default=None)
    ap.add_argument('--B', type=float, default=1.0)
    ap.add_argument('--rho', type=float, default=0.5)
    ap.add_argument('--hmin', type=float, default=0.45)
    ap.add_argument('--split', type=float, default=0.4)
    a = ap.parse_args()
    ev = run(a.samples, {'B': a.B, 'rho': a.rho, 'hmin': a.hmin, 'split': a.split})
    print(json.dumps(ev, ensure_ascii=False, indent=1)[:4000])
