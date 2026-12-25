"""
Score one policy folder, or 'straight', on a fixed seed set:

    python scripts/evaluate_policy.py policies/sector_cr/ma_base_v1 --seeds check --jobs 4

Results go to results/sector_cr/<name>_<seeds>.json. Compare saved results with
scripts/compare_policies.py.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def work(folder, seeds):
    import torch
    torch.set_num_threads(1)
    from bluesky_zoo import sector_cr_v0
    from policies.sector_cr.loader import load_policy
    from sac_cr_v2 import benchmark
    policy = benchmark.Straight() if folder == "straight" else load_policy(folder)
    return benchmark.evaluate(policy, sector_cr_v0.SectorCR_ATT_alt(), seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("policy")
    parser.add_argument("--name", help="default: folder name")
    parser.add_argument("--seeds", default="check", help="select, check, final or first:last")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    from sac_cr_v2.benchmark import SEEDS
    if args.seeds in SEEDS:
        seeds = list(SEEDS[args.seeds])
    else:
        first, last = map(int, args.seeds.split(":"))
        seeds = list(range(first, last))
    with ProcessPoolExecutor(args.jobs) as pool:
        parts = pool.map(work, [args.policy] * args.jobs, [seeds[i::args.jobs] for i in range(args.jobs)])
        rows = sorted((r for part in parts for r in part), key=lambda r: r["seed"])

    name = args.name or Path(args.policy).name
    out = ROOT / "results" / "sector_cr" / f"{name}_{args.seeds.replace(':', '-')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"{name}: reward {sum(r['reward'] for r in rows) / len(rows):.3f} over {len(rows)} seeds -> {out}")
