"""
Compare saved benchmark results on their shared seeds. The first is the reference:

    python scripts/compare_policies.py results/sector_cr/ma_base_v1_check.json results/sector_cr/weights_base_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np

results = {Path(p).stem: {r["seed"]: r for r in json.loads(Path(p).read_text())} for p in sys.argv[1:]}
seeds = sorted(set.intersection(*(set(r) for r in results.values())))
names = list(results)
print(f"{len(seeds)} shared seeds, mean per episode, difference to {names[0]} +- standard error")
for key in [k for k in next(iter(results[names[0]].values())) if k != "seed"]:
    ref = np.array([results[names[0]][s][key] for s in seeds])
    line = f"{key:16s} {ref.mean():9.3f}"
    for name in names[1:]:
        x = np.array([results[name][s][key] for s in seeds])
        d = x - ref
        line += f" | {name}: {x.mean():8.3f} ({d.mean():+.3f} +- {d.std(ddof=1) / len(d) ** 0.5:.3f})"
    print(line)
