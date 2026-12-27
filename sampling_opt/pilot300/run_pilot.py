# -*- coding: utf-8 -*-
"""运行 300 张样例试点：common.py 的公共框架 -> results/pilot300_* 。

只用 Python 3 标准库（matplotlib 可选，仅用于画覆盖率曲线）:
  python run_pilot.py
  python run_pilot.py --samples pilot300_samples.json --B 1.0 --rho 0.5 --hmin 0.45 --split 0.4
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

REPO = HERE.parent.parent
RESULTS = REPO / 'results'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', default=str(HERE / 'pilot300_samples.json'))
    ap.add_argument('--outdir', default=str(RESULTS))
    ap.add_argument('--B', type=float, default=1.0)
    ap.add_argument('--rho', type=float, default=0.5)
    ap.add_argument('--hmin', type=float, default=0.45)
    ap.add_argument('--split', type=float, default=0.4)
    ap.add_argument('--prefix', default='pilot300')
    a = ap.parse_args()

    params = {'B': a.B, 'rho': a.rho, 'hmin': a.hmin, 'split': a.split}
    j = common.load_pilot(a.samples)
    samples = j['samples']
    buckets = common.bucketize(samples)
    for i, r in enumerate(samples):
        r['bucket'] = buckets[i]
    ev = common.evaluate(samples, buckets, params)
    ev['meta'] = {k: j.get(k) for k in ('desc', 'source', 'params') if k in j}
    ev['samples_path'] = a.samples

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 1) 汇总表
    cols = ['method', 'q_end', 'H_end', 'r_end', 'hit_pct', 'hit_img_pct',
            'c_end', 'c_end_img', 'p_max', 'p_min', 'E_pathogen_per_draw',
            'rel_exposure', 'ess_n']
    with open(outdir / ('%s_methods.csv' % a.prefix), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for m in ev['methods']:
            w.writerow([m.get(c) for c in cols])

    # 2) 逐图 p（4 种方法在预算末端的逐图“打分”）
    stats = ev['stats']
    counts = ev['counts']
    q_end = {}
    for name, dirname in common.METHODS:
        mod = common.load_method(dirname)
        common.bind_stats(mod, stats)
        q_end[name] = mod.q_of(a.B, a.B, a.split, a.hmin)
    with open(outdir / ('%s_p_scores.csv' % a.prefix), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['stem', 'd', 'bucket', 'n_boxes', 'n_pathogen',
                    'p_M1_uniform', 'p_M2_curriculum', 'p_M3_entropy', 'p_M4_theory'])
        for i, r in enumerate(samples):
            w.writerow([r['stem'], r['d'], r['bucket'], r['n_boxes'], r['n_pathogen']] +
                       ['%.8f' % (q_end[name][buckets[i]] / counts[buckets[i]])
                        for name, _ in common.METHODS])

    # 3) 样例表（打分结果）
    with open(outdir / ('%s_samples.csv' % a.prefix), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['stem', 'd', 'f1', 'tp', 'fp', 'fn', 'bucket', 'n_boxes', 'n_pathogen',
                    'n_bacteria', 'n_fungus', 'has_rare_img'])
        for i, r in enumerate(samples):
            w.writerow([r['stem'], r['d'], r.get('f1'), r.get('tp'), r.get('fp'), r.get('fn'),
                        r['bucket'], r['n_boxes'], r['n_pathogen'], r.get('n_bacteria'),
                        r.get('n_fungus'), r['has_rare_img']])

    # 4) 全量 JSON + Markdown
    json.dump(ev, open(outdir / ('%s_summary.json' % a.prefix), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    md = []
    md.append('# pilot300 · E 数据集 300 张样例试点\n')
    md.append('数据：`%s`\n' % a.samples)
    md.append('参数：B=%g, rho=%g, hmin=%g, split=%g\n' % (a.B, a.rho, a.hmin, a.split))
    md.append('## 桶统计（按 d 的 70/20/10 分位）\n')
    md.append('| 桶 | 图片数 | 占比 S | 每图病原体框 W | 平均 d | 框数 | 病原体框 |\n')
    md.append('|---|---:|---:|---:|---:|---:|---:|\n')
    for st in stats['buckets']:
        md.append('| %d | %d | %.4f | %.4f | %.4f | %d | %d |\n' % (
            st['bucket'], st['n_images'], st['s'], st['w'], st['mean_d'],
            st['n_boxes'], st['n_pathogen']))
    md.append('\nP = Σ S_j W_j = %.4f；病原体框合计 %d / 框合计 %d\n' % (
        stats['P'], stats['n_pathogen'], stats['n_boxes']))
    md.append('\n## 4 种方法结果\n')
    md.append('| 方法 | q(易,中,难) | H_end | r | 汇总达标% | 逐图达标% | 汇总 c_end | 逐图 c_end | '
              'max p | E[病原体框/次] | 相对曝光 | ESS/N |\n')
    md.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n')
    for m in ev['methods']:
        md.append('| %s | (%.4f, %.4f, %.4f) | %.4f | %.4f | %s | %s | %.4f | %.4f | %.5f | %.3f | %.3f | %.4f |\n' % (
            m['method'], m['q_end'][0], m['q_end'][1], m['q_end'][2], m['H_end'], m['r_end'],
            ('%.2f' % m['hit_pct']) if m['hit_pct'] is not None else 'None',
            ('%.2f' % m['hit_img_pct']) if m['hit_img_pct'] is not None else 'None',
            m['c_end'], m['c_end_img'], m['p_max'], m['E_pathogen_per_draw'],
            m['rel_exposure'], m['ess_n']))
    open(outdir / ('%s.md' % a.prefix), 'w', encoding='utf-8').write(''.join(md))

    # 5) 可选：覆盖率曲线图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ns = [i / 100.0 for i in range(0, 101)]
        a_path = [s['n_pathogen'] for s in samples]
        A = float(sum(a_path))
        plt.figure(figsize=(7.2, 4.2))
        colors = ['#7A8699', '#E2B33C', '#C0392B', '#2E86C1']
        for k, (name, dirname) in enumerate(common.METHODS):
            mod = common.load_method(dirname)
            common.bind_stats(mod, stats)
            agg = [mod.coverage(n, a.B, a.split, a.hmin) for n in ns]
            img = []
            p_of_n = lambda n, mod=mod: common.per_image_p(mod.q_of(n, a.B, a.split, a.hmin), buckets, counts)
            for n in ns:
                img.append(common.image_coverage(n, p_of_n, a_path, A))
            plt.plot(ns, agg, color=colors[k], lw=2, label=name + ' (aggregate)')
            plt.plot(ns, img, color=colors[k], lw=1.4, ls='--', label=name + ' (per-image)')
        plt.axhline(a.rho, color='#888', lw=1, ls=':')
        plt.xlabel('budget fraction n/B')
        plt.ylabel('coverage c')
        plt.title('pilot300: aggregate vs per-image coverage')
        plt.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(outdir / ('%s_coverage.png' % a.prefix), dpi=150)
        plt.close()
        print('saved coverage png')
    except Exception as e:  # matplotlib 不存在时跳过
        print('skip png:', e)

    print(json.dumps({k: v for k, v in ev.items() if k != 'stats'}, ensure_ascii=False, indent=1)[:3000])
    print('written to', outdir)


if __name__ == '__main__':
    main()
