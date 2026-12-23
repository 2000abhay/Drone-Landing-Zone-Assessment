#!/usr/bin/env python3
"""Compare the pipeline's displacement telemetry with simulation ground truth.

  python3 scripts/eval_landing_telemetry.py output/landing_sim/landing_telemetry.csv \
          data/landing_sim.avi.truth.csv

For every frame with a target, the target is matched to the nearest true pad
(A or B) and the body-frame error |(fwd, right) - truth| is reported per
flight phase, together with how often each landing state occurred.
"""
import csv
import math
import sys
from collections import Counter, defaultdict

tel = list(csv.DictReader(open(sys.argv[1])))
truth = {int(r["frame"]): r for r in csv.DictReader(open(sys.argv[2]))}

errs = defaultdict(list)
which = Counter()
states = defaultdict(Counter)
for r in tel:
    f = int(r["frame"])
    t = truth.get(f)
    if not t:
        continue
    states[t["phase"]][r["state"]] += 1
    if int(r["target_id"]) == 0 or float(r["alt_m"]) <= 0:
        continue
    if r["target_src"] != "HELIPAD":
        which["flat-area target"] += 1
        continue
    fwd, right = float(r["fwd_m"]), float(r["right_m"])
    da = math.hypot(fwd - float(t["padA_fwd_m"]), right - float(t["padA_right_m"]))
    db = math.hypot(fwd - float(t["padB_fwd_m"]), right - float(t["padB_right_m"]))
    pad, e = ("A", da) if da <= db else ("B", db)
    which[pad] += 1
    errs[(t["phase"], pad)].append(e)

print(f"frames: telemetry {len(tel)}, truth {len(truth)}; target frames: {dict(which)}")
print("error = |telemetry (fwd, right) - true offset of the nearest pad|, helipad targets only")
print(f"{'phase':<10}{'pad':>4}{'n':>6}{'mean m':>9}{'median':>9}{'p90':>9}")
for (phase, pad), v in sorted(errs.items(), key=lambda kv: (["APPROACH", "ALIGN", "DESCENT", "HOVER"].index(kv[0][0])
                                                               if kv[0][0] in ["APPROACH", "ALIGN", "DESCENT", "HOVER"] else 9, kv[0][1])):
    v = sorted(v)
    print(f"{phase:<10}{pad:>4}{len(v):>6}{sum(v) / len(v):>9.2f}{v[len(v) // 2]:>9.2f}{v[int(0.9 * (len(v) - 1))]:>9.2f}")
print("\nlanding state per flight phase:")
for phase, c in states.items():
    print(f"  {phase:<10} " + "  ".join(f"{k}={n}" for k, n in c.most_common()))
