"""Load a self-contained policy folder (policy.py + config.json + actor.pt)."""
import importlib.util
import json
from pathlib import Path


def load_policy(folder, center=None):
    """
    folder: path to the policy folder
    center: optional (lat, lon) of the local projection, defaults to the one in config.json

    Returns an object with act(traffic) -> (heading change [deg], speed change [m/s, CAS])
    """
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    if center is not None:
        config["center"] = list(center)

    # A unique module name per folder keeps the code of different policies apart
    name = "policy_" + "_".join(folder.resolve().parts[-3:]).replace("-", "_").replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, folder / "policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Policy.load(folder / "actor.pt", config)
