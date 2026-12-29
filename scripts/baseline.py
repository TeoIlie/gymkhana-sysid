"""Check that sysid still gives the recorded losses on real bags.

    python scripts/baseline.py            # compare with scripts/baseline.json
    python scripts/baseline.py --write    # record a new baseline, after an intended change

Needs the bags listed in bags/may26_set{1..4}.txt, which are not in git. Losses must match within a relative
1e-6. Trajectory hashes only match with the same numpy/numba/CPU, so a hash mismatch alone is not a failure.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import yaml

from gymkhana_sysid.dataset import load_datasets
from gymkhana_sysid.env import GYMKHANA_VERSION, PARAMS_DIR
from gymkhana_sysid.loss import dataset_loss
from gymkhana_sysid.rollout import Rollout

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("baseline.json")
PARAM_SETS = {"f1tenth_std": "f1tenth_std.yaml", "new_tire_covers": "f1tenth_std_new_tire_covers.yaml"}
REL_TOL = 1e-6


def compute() -> dict:
    runs = {}
    for list_file in sorted((REPO_ROOT / "bags").glob("may26_set*.txt")):
        bags = sorted(str(list_file.parent / b) for b in list_file.read_text().split())
        dataset = load_datasets(bags)
        with Rollout() as rollout:  # hot-swap params on one env, as a study does
            for name, filename in PARAM_SETS.items():
                rollout.set_params(yaml.safe_load((PARAMS_DIR / filename).read_text()))
                trace_hash, debug_hash = hashlib.sha256(), hashlib.sha256()

                def run(window):
                    sim = rollout.run(window)
                    for channel in sorted(sim):
                        trace_hash.update(sim[channel].tobytes())
                    return sim

                loss, per_channel = dataset_loss(run, dataset)
                for window in dataset.windows[:10]:
                    traces = rollout.run_debug(window)
                    for key in sorted(traces):
                        debug_hash.update(traces[key].tobytes())
                runs[f"{list_file.stem.removeprefix('may26_')}/{name}"] = {
                    "windows": len(dataset.windows),
                    "loss": loss,
                    "per_channel": per_channel,
                    "trace_sha": trace_hash.hexdigest(),
                    "debug_sha": debug_hash.hexdigest(),
                }
    return runs


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare sysid losses with the recorded baseline")
    parser.add_argument("--write", action="store_true", help="Overwrite baseline.json with the current results")
    args = parser.parse_args()

    runs = compute()
    if args.write:
        BASELINE.write_text(json.dumps({"gymkhana": GYMKHANA_VERSION, "runs": runs}, indent=1) + "\n")
        print(f"Wrote {BASELINE}")
        return 0

    expected = json.loads(BASELINE.read_text())["runs"]
    failed = expected.keys() != runs.keys()
    if failed:
        print(f"FAIL: missing or extra runs: {sorted(expected.keys() ^ runs.keys())}")
    for key in sorted(expected.keys() & runs.keys()):
        old, new = expected[key], runs[key]
        ok = old["windows"] == new["windows"] and math.isclose(old["loss"], new["loss"], rel_tol=REL_TOL)
        ok &= all(math.isclose(v, new["per_channel"][c], rel_tol=REL_TOL) for c, v in old["per_channel"].items())
        exact = old["trace_sha"] == new["trace_sha"] and old["debug_sha"] == new["debug_sha"]
        note = "exact" if exact else "hashes differ"
        print(f"{'ok  ' if ok else 'FAIL'} {key:22s} loss {new['loss']:.9f} (expected {old['loss']:.9f}, {note})")
        failed |= not ok
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
