"""
Export a trained run to policies/sector_cr/<name>/, ready to copy to BlueSkyHRL:

    python scripts/export_policy.py A_seed0 ma_v2
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from policies.sector_cr.loader import load_policy

parser = argparse.ArgumentParser()
parser.add_argument("run")
parser.add_argument("name")
parser.add_argument("--checkpoint", default="best", choices=["best", "latest"])
args = parser.parse_args()

source = ROOT / "models" / "sac_cr_v2" / args.run / args.checkpoint
target = ROOT / "policies" / "sector_cr" / args.name
config = json.loads((source / "config.json").read_text())
config.update(name=args.name, origin=f"{config['origin']}/{args.checkpoint}",
              md5=hashlib.md5((source / "actor.pt").read_bytes()).hexdigest())

target.mkdir(parents=True)  # fails if the name exists, so nothing is ever overwritten
shutil.copy(source / "policy.py", target / "policy.py")
shutil.copy(source / "actor.pt", target / "actor.pt")
(target / "config.json").write_text(json.dumps(config, indent=2))

rng = np.random.default_rng(0)
original, exported = load_policy(source), load_policy(target)
for n in (1, 2, 10, 30):
    traffic = dict(lat=rng.uniform(51.5, 52.5, n), lon=rng.uniform(3.5, 5.5, n), hdg=rng.uniform(0, 360, n),
                   target_hdg=rng.uniform(0, 360, n), cas=rng.uniform(70, 170, n), gs=rng.uniform(70, 240, n),
                   alt=rng.uniform(1000, 10000, n), cas_min=rng.uniform(60, 120, n), cas_max=rng.uniform(120, 180, n))
    if not np.array_equal(original.act(traffic), exported.act(traffic)):
        shutil.rmtree(target)
        sys.exit("exported policy gives different actions, nothing exported")
print(f"exported {source} -> {target}")
