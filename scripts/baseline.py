"""Check that sysid still gives the recorded losses on a real bag.

    python scripts/baseline.py            # compare with scripts/baseline.json
    python scripts/baseline.py --write    # record a new baseline, after an intended change

Uses only the v2 tire covers' 1-normal bag. It covers slip angles up to about 50 degrees, and with both parameter sets it reacts to
every parameter that matters. Don't add their 2-drift: one of its windows is so sensitive that rounding changes the loss.

Each channel's MSE must match within a relative 1e-5. The loss is a sum of logs, so it gets the matching absolute
tolerance instead. Whether the replay still matches Gym-Khana's environment is checked in
tests/test_fast_rollout.py.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from gymkhana.envs.gymkhana_env import GKEnv

from gymkhana_sysid.dataset import load_datasets
from gymkhana_sysid.env import GYMKHANA_VERSION, SYSID_PARAMS
from gymkhana_sysid.fast_rollout import FastRollout
from gymkhana_sysid.loss import CHANNEL_PRIORITIES, dataset_loss

REPO_ROOT = Path(__file__).resolve().parents[1]
BAG = REPO_ROOT / "bags" / "f1tenth_std_covers_v2_params" / "normal_driving_low_fric" / "1-normal_100Hz.npz"
BASELINE = Path(__file__).with_name("baseline.json")
PARAM_SETS = {"f1tenth_std": SYSID_PARAMS, "covers_v2": GKEnv.f1tenth_std_covers_v2_params()}
REL_TOL = 1e-5


def compute() -> dict:
    dataset = load_datasets([str(BAG)])
    runs = {}
    for name, params in PARAM_SETS.items():
        rollout = FastRollout(params, dataset.dt)
        loss, mse = dataset_loss(rollout.run_all(dataset.windows), dataset)
        runs[name] = {"windows": len(dataset.windows), "loss": loss, "mse": mse}
    return runs


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare sysid losses with the recorded baseline")
    parser.add_argument("--write", action="store_true", help="Overwrite baseline.json with the current results")
    args = parser.parse_args()

    runs = compute()
    if args.write:
        BASELINE.write_text(json.dumps({"gymkhana": GYMKHANA_VERSION, "bag": BAG.name, "runs": runs}, indent=1) + "\n")
        print(f"Wrote {BASELINE}")
        return 0

    expected = json.loads(BASELINE.read_text())["runs"]
    failed = expected.keys() != runs.keys()
    if failed:
        print(f"FAIL: missing or extra runs: {sorted(expected.keys() ^ runs.keys())}")
    for key in sorted(expected.keys() & runs.keys()):
        old, new = expected[key], runs[key]
        # A relative change of REL_TOL in every MSE moves the loss by REL_TOL times the sum of the priorities.
        loss_tol = REL_TOL * sum(CHANNEL_PRIORITIES.values())
        ok = old["windows"] == new["windows"] and math.isclose(old["loss"], new["loss"], rel_tol=0, abs_tol=loss_tol)
        ok &= all(math.isclose(v, new["mse"][c], rel_tol=REL_TOL) for c, v in old["mse"].items())
        print(f"{'ok  ' if ok else 'FAIL'} {key:12s} loss {new['loss']:.9f} (expected {old['loss']:.9f})")
        failed |= not ok
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
