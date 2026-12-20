"""Summarise how often the ORIGINAL-code explanations rely on the loophole, over all five datasets.

Reads the saved counts in ours/results/:
  bring-in  (post-hoc referee: the explanation only hides a competitor)
            ml100k_posthoc_referee.txt, loophole_counts_bringin_4datasets.txt
  push-out  (count_loophole.py: the explanation inserts the item it should push out)
            loophole_counts_pushout_ml100k.txt, loophole_counts_pushout_4datasets.txt

  python ours/analysis/loophole_summary.py        # writes ours/results/loophole_summary.txt
"""
import os
import re
from collections import defaultdict

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
REFEREE = re.compile(r"^(\S+)\s+(\S+)\s+(TRACE|GECE)\s+solved\s+\d+\s+hid:\s+(\d+)/(\d+)")
PUSHOUT = re.compile(r"^(\S+)\s+(\S+)\s+push-out\s+.*?(\d+)/(\d+)\s+\(")


def read(name, pattern):
    rows = []
    with open(os.path.join(RESULTS, name)) as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                rows.append(m.groups())
    return rows


def main():
    out = []
    bring = defaultdict(dict)                      # method -> (dataset, model) -> (hidden, valid)
    for name in ("ml100k_posthoc_referee.txt", "loophole_counts_bringin_4datasets.txt"):
        for ds, model, method, hid, valid in read(name, REFEREE):
            bring[method][(ds, model)] = (int(hid), int(valid))
    trace = bring["TRACE"]
    out.append("Bring-in, original code: valid TRACE explanations that only hide a competitor (post-hoc referee)")
    per_ds = defaultdict(lambda: [0, 0])
    for (ds, model), (h, v) in sorted(trace.items()):
        per_ds[ds][0] += h
        per_ds[ds][1] += v
        out.append(f"  {ds:<8} {model:<9} {h:>5} / {v:<5} {100 * h / v:5.1f}%")
    out.append("  per dataset:")
    for ds, (h, v) in sorted(per_ds.items()):
        out.append(f"    {ds:<8} {h:>5} / {v:<5} {100 * h / v:5.1f}%")
    H = sum(h for h, _ in trace.values())
    V = sum(v for _, v in trace.values())
    shares = [h / v for h, v in trace.values()]
    out.append(f"  pooled over {len(trace)} settings: {H} / {V} = {100 * H / V:.1f}%")
    out.append(f"  plain average of the settings: {100 * sum(shares) / len(shares):.1f}% "
               f"(range {100 * min(shares):.0f}-{100 * max(shares):.0f}%)")
    if bring["GECE"]:
        g = [h / v for h, v in bring["GECE"].values()]
        out.append(f"  GECE for comparison: {100 * min(g):.0f}-{100 * max(g):.0f}% per setting")

    push = {}
    for name in ("loophole_counts_pushout_ml100k.txt", "loophole_counts_pushout_4datasets.txt"):
        for ds, model, c, v in read(name, PUSHOUT):
            push[(ds, model)] = (int(c), int(v))
    C = sum(c for c, _ in push.values())
    V2 = sum(v for _, v in push.values())
    out.append("\nPush-out, original code: valid TRACE explanations that insert the item they should push out")
    out.append(f"  {len(push)} settings: {C} / {V2} = {100 * C / V2:.1f}%")

    text = "\n".join(out)
    print(text)
    with open(os.path.join(RESULTS, "loophole_summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
