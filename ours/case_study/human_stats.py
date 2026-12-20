"""Statistics on the human labels: agreement (Krippendorff's alpha), the majority verdict with a
sign test, per-annotator results, and a paired test on plausibility. Needs numpy, scipy and
krippendorff (pip install krippendorff).

  python ours/case_study/human_stats.py --dir ours/results/case_study

Writes <dir>/human_stats.txt.
"""
import argparse, csv, os
from collections import Counter

import krippendorff
import numpy as np
from scipy import stats


def num(x):
    x = str(x).strip().replace(',', '.')
    return float(x) if x else np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='ours/results/case_study')
    a = p.parse_args()
    key = {r['case_id']: r for r in csv.DictReader(open(os.path.join(a.dir, 'key.csv')))}
    hdir = os.path.join(a.dir, 'humans')
    anns = sorted(d for d in os.listdir(hdir) if os.path.isdir(os.path.join(hdir, d)))
    cases = {x: {r['case_id']: r for r in csv.DictReader(open(os.path.join(hdir, x, 'annotation_cases.csv')))} for x in anns}
    items = {x: list(csv.DictReader(open(os.path.join(hdir, x, 'annotation_items.csv')))) for x in anns}
    cids = sorted(key)
    method = lambda cid, lab: key[cid][lab.strip()] if lab.strip() in ('A', 'B') else 'tie'
    out = [f'{len(anns)} annotators, {len(cids)} cases']

    out.append("\nAgreement between annotators (Krippendorff's alpha)")
    code = {'TRACE': 0, 'Greedy': 1, 'tie': 2}
    for crit in ('relevance', 'simplicity', 'overall'):
        data = [[code[method(c, cases[x][c][f'{crit}_A_B_tie'])] for c in cids] for x in anns]
        out.append(f'  {crit:<13} nominal   {krippendorff.alpha(reliability_data=data, level_of_measurement="nominal"):.2f}')
    pl = [[num(r['plausibility_1to5']) for r in items[x]] for x in anns]
    out.append(f'  {"plausibility":<13} interval  {krippendorff.alpha(reliability_data=pl, level_of_measurement="interval"):.2f}'
               f'  ({len(pl[0])} movies)')

    out.append('\nPer annotator: overall verdicts and mean plausibility')
    for x in anns:
        c = Counter(method(cid, cases[x][cid]['overall_A_B_tie']) for cid in cids)
        mp = {m: np.nanmean([num(r['plausibility_1to5']) for r in items[x] if key[r['case_id']][r['explanation']] == m])
              for m in ('TRACE', 'Greedy')}
        out.append(f'  {x}: TRACE {c["TRACE"]}, Greedy {c["Greedy"]}, tie {c["tie"]} | '
                   f'plausibility TRACE {mp["TRACE"]:.2f}, Greedy {mp["Greedy"]:.2f}')

    out.append('\nMajority verdict (label chosen by at least two annotators, otherwise tie)')
    for crit in ('relevance', 'simplicity', 'overall'):
        maj = []
        for cid in cids:
            v = Counter(method(cid, cases[x][cid][f'{crit}_A_B_tie']) for x in anns).most_common()
            maj.append(v[0][0] if v[0][1] >= 2 else 'tie')
        m = Counter(maj)
        n = m['TRACE'] + m['Greedy']
        pval = stats.binomtest(m['TRACE'], n, 0.5).pvalue if n else float('nan')
        out.append(f'  {crit:<11} TRACE {m["TRACE"]}, Greedy {m["Greedy"]}, tie {m["tie"]}   sign test p = {pval:.3f}')
    unanimous = sum(len({method(c, cases[x][c]['overall_A_B_tie']) for x in anns}) == 1 for c in cids)
    out.append(f'  overall: all annotators agree in {unanimous} of {len(cids)} cases')

    pt, pg = [], []
    for cid in cids:
        for m, lst in (('TRACE', pt), ('Greedy', pg)):
            lst.append(np.nanmean([num(r['plausibility_1to5']) for x in anns for r in items[x]
                                   if r['case_id'] == cid and key[cid][r['explanation']] == m]))
    w = stats.wilcoxon(pt, pg)
    out.append('\nPlausibility per case (mean over annotators and inserted movies)')
    out.append(f'  TRACE {np.mean(pt):.2f}, Greedy {np.mean(pg):.2f}; TRACE higher in {sum(a > b for a, b in zip(pt, pg))}, '
               f'lower in {sum(a < b for a, b in zip(pt, pg))} cases; Wilcoxon signed-rank p = {w.pvalue:.3f}')
    for name, lo, hi in (('near (rank 2-10)', 2, 10), ('far (rank 11-50)', 11, 50)):
        idx = [i for i, c in enumerate(cids) if lo <= int(key[c]['target_rank']) <= hi]
        out.append(f'  {name}: TRACE {np.mean([pt[i] for i in idx]):.2f}, Greedy {np.mean([pg[i] for i in idx]):.2f} ({len(idx)} cases)')

    text = '\n'.join(out)
    print(text)
    with open(os.path.join(a.dir, 'human_stats.txt'), 'w') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
