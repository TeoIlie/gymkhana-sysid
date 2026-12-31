"""Optuna study driver for STD system identification.

CLI::

    python -m gymkhana_sysid.study \\
        --bag <path> [--bag <path2> ...] --stage <name> --n-trials 500 \\
        [--base-params <yaml>] [--study-name <name>] [--start center|base]   # default base: SYSID_PARAMS

Stage names come from ``STAGE_SPACES`` in ``search_spaces.py``.

Trial 0 of a new study scores the base params, so the log and the output YAML can
show how far the stage improved on them. If nothing beats them, they are written unchanged.

Multi-bag: ``--bag`` is repeatable. Bags are sorted by resolved path and their
windows concatenated into one Dataset (equal-per-window weighting). With N>1
bags, ``--study-name`` is required (single-bag still auto-derives from the bag
stem). Provenance is stamped in three places: the output YAML header (one
``# bag:`` line per bag), ``study.user_attrs["bags"]`` (persists in
JournalStorage), and the wandb run config (``bags``, ``n_bags``,
``bag_window_counts``).

Re-running with the same study-name continues an existing study. For
parallelism, launch the same CLI N times in separate shells with the same
study-name + journal path; ``JournalStorage`` is race-free for concurrent
workers. CMA-ES degrades past ~4 workers.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import logging
import math
import sys
from collections import Counter
from pathlib import Path

import optuna
import wandb
import yaml
from optuna.distributions import BaseDistribution, FloatDistribution
from optuna.exceptions import DuplicatedStudyError
from optuna.samplers import CmaEsSampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

from gymkhana_sysid.dataset import Dataset, load_datasets
from gymkhana_sysid.env import GYMKHANA_VERSION, SYSID_PARAMS
from gymkhana_sysid.fast_rollout import FastRollout
from gymkhana_sysid.loss import LOSS_ID, dataset_loss, loss_settings, relative_error
from gymkhana_sysid.search_spaces import STAGE_SPACES, apply_trial_params

_LOG = logging.getLogger("sysid.study")
REPO_ROOT = Path(__file__).resolve().parents[1]

# Fixed seed for reproducibility. Same seed across parallel workers is fine —
# Optuna's storage assigns distinct trial numbers atomically, so each worker
# steps the sampler from a different point.
SEED = 42

WANDB_PROJECT = "f1tenth-sysid"

START_MODES = ("center", "base")

# User attribute marking the trial that scores the base params, clipped to the bounds.
BASE_TRIAL_ATTR = "base_trial"


class Objective:
    """Optuna objective: suggest, hot-swap params, score with dataset_loss.

    On integrator divergence (``FloatingPointError`` from
    ``FastRollout.run_all``) the trial is marked PRUNED via
    ``optuna.TrialPruned``. Returning ``inf`` from the objective trips Optuna's
    CMA-ES sampler (cannot update covariance from non-finite values) and was
    raising ``AssertionError: Should not reach.`` in ``_run_trial`` — pruning is
    the correct signal for a degenerate trial.

    If ``wandb_run`` is provided, logs per-trial value + per-channel MSE
    (``mse/<ch>``) + suggested params keyed by trial number. Diverged trials log ``value=inf``
    so they show up in the wandb chart, but Optuna records them as PRUNED.
    """

    def __init__(
        self,
        dataset: Dataset,
        rollout: FastRollout,
        base_params: dict,
        space: dict[str, BaseDistribution],
        wandb_run=None,
    ) -> None:
        self.dataset = dataset
        self.rollout = rollout
        self.base_params = base_params
        self.space = space
        self.wandb_run = wandb_run

    def __call__(self, trial: optuna.Trial) -> float:
        values: dict[str, float] = {}
        for name, dist in self.space.items():
            if not isinstance(dist, FloatDistribution):
                raise TypeError(f"Unsupported distribution {type(dist).__name__} for {name!r}")
            values[name] = trial.suggest_float(name, dist.low, dist.high, log=dist.log)

        self.rollout.set_params(apply_trial_params(self.base_params, values))
        diverged = False
        try:
            total, mse = dataset_loss(self.rollout.run_all(self.dataset.windows), self.dataset)
        except FloatingPointError:
            diverged = True
            total = math.inf
            mse = {}

        if self.wandb_run is not None:
            log_dict: dict = {"trial": trial.number, "value": total, "diverged": int(diverged)}
            for ch, v in mse.items():
                log_dict[f"mse/{ch}"] = v
            for k, v in values.items():
                log_dict[f"param/{k}"] = v
            self.wandb_run.log(log_dict, step=trial.number)

        if diverged:
            raise optuna.TrialPruned("Integrator diverged on this parameter set.")
        return float(total)


def base_point(base_params: dict, space: dict[str, BaseDistribution]) -> dict[str, float]:
    """Return the base value of each searched param, clipped to its bounds.

    Warns about every param a trial at this point would change, including partners
    that ``apply_trial_params`` overwrites.
    """
    point = {name: min(max(float(base_params[name]), dist.low), dist.high) for name, dist in space.items()}
    scored = apply_trial_params(base_params, point)
    for name, value in scored.items():
        if value != base_params[name]:
            _LOG.warning("Base %s=%g doesn't fit the search space; trial 0 uses %g", name, base_params[name], value)
    return point


def score_params(rollout: FastRollout, params: dict, dataset: Dataset) -> float | None:
    """Return the loss of ``params`` exactly as given, or None if the replay diverges."""
    rollout.set_params(params)
    try:
        total, _ = dataset_loss(rollout.run_all(dataset.windows), dataset)
    except FloatingPointError:
        return None
    return float(total)


def build_study(
    study_name: str,
    journal_path: Path,
    seed: int,
    base_params: dict | None = None,
    space: dict[str, BaseDistribution] | None = None,
    start: str = "center",
) -> optuna.Study:
    """Open or create a CMA-ES study backed by a JournalStorage file.

    JournalStorage is Optuna's append-only log backend, race-free for parallel
    workers (no schema, no DDL, no alembic). Re-running with the same name +
    journal_path resumes the study.

    With ``base_params`` and ``space``, a new study gets the base params queued as its
    first trial. Storage lets only one worker create a study, and only that worker
    queues the trial, so it is scored once (``enqueue_trial(skip_if_exists=True)`` can race).

    ``start="base"`` centres CMA-ES on the base params instead of the middle of the bounds.
    A resumed study keeps the start it was created with. It raises ``ValueError`` if it was
    created from other base params or with another loss (including studies from before the
    loss was recorded), because its trials wouldn't be comparable.
    """
    if start not in START_MODES:
        raise ValueError(f"start must be one of {START_MODES}, got {start!r}")
    point = None
    if base_params is not None and space is not None:
        point = base_point(base_params, space)
    elif start == "base":
        raise ValueError("start='base' needs base_params and space")

    journal_path.parent.mkdir(parents=True, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(str(journal_path)))
    try:
        study = optuna.create_study(study_name=study_name, storage=storage, direction="minimize")
        created = True
    except DuplicatedStudyError:
        study = optuna.load_study(study_name=study_name, storage=storage)
        created = False

    if created:
        if point is not None:
            study.set_user_attr("base_params", {k: base_params[k] for k in SYSID_PARAMS})
        study.set_user_attr("start", start)
        study.set_user_attr("loss", loss_settings())
        if point is not None:
            study.enqueue_trial(point, user_attrs={BASE_TRIAL_ATTR: True})
    else:
        # The creator records the attributes before adding any trial, so trials without them mean
        # the study is older. Read the trials first to keep that true while the creator is starting.
        has_trials = bool(study.get_trials(deepcopy=False))
        attrs = study.user_attrs
        recorded_loss, current_loss = attrs.get("loss"), loss_settings()
        if recorded_loss != current_loss and (recorded_loss is not None or has_trials):
            if recorded_loss is None:
                what = "before the loss was recorded"
            else:
                what = "with a different loss: " + ", ".join(
                    k for k, v in current_loss.items() if recorded_loss.get(k) != v
                )
            raise ValueError(
                f"Study {study_name!r} was run {what}. Use a new study name, or move {journal_path} away first."
            )
        if recorded_loss is None:
            # No trials yet: an interrupted creation. Record the loss now, or the first trial would lock the study.
            study.set_user_attr("loss", current_loss)
        if base_params is not None and "base_params" in attrs:
            changed = [k for k, v in attrs["base_params"].items() if base_params[k] != v]
            if changed:
                raise ValueError(
                    f"Study {study_name!r} was created from different base params ({', '.join(changed)}). "
                    f"Use a new study name, or move {journal_path} away first."
                )
        if "start" not in attrs:
            study.set_user_attr("start", start)
        recorded = study.user_attrs["start"]
        if recorded != start:
            _LOG.warning("Study %s already started from %r; --start %s has no effect", study_name, recorded, start)
            start = recorded

    # Set last, from the recorded start: until CMA-ES has saved its state (after its first
    # generation), every worker and every resume initialises it again from x0.
    study.sampler = CmaEsSampler(x0=point if start == "base" else None, seed=seed)
    return study


def dump_best_params(
    study: optuna.Study, base_params: dict, out_yaml_path: Path, header: str, keep_base: bool = False
) -> None:
    """Write full SYSID_PARAMS dict with best_params overlaid (unless ``keep_base``) + comment header."""
    merged = base_params if keep_base else apply_trial_params(base_params, study.best_params)
    out_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with out_yaml_path.open("w") as f:
        f.write(header)
        yaml.safe_dump(merged, f, sort_keys=True)


# ----- CLI ------------------------------------------------------------------


def _load_base_params(override: str | None) -> dict:
    if override is None:
        return dict(SYSID_PARAMS)
    with Path(override).open("r") as f:
        return yaml.safe_load(f)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m gymkhana_sysid.study")
    p.add_argument(
        "--bag",
        action="append",
        required=True,
        help="Path to a 100Hz NPZ bag. Repeat for multi-bag mode (e.g. --bag A.npz --bag B.npz).",
    )
    p.add_argument("--stage", required=True, choices=tuple(STAGE_SPACES.keys()))
    p.add_argument("--n-trials", type=int, default=500)
    p.add_argument("--base-params", default=None, help="YAML to load (default: SYSID_PARAMS)")
    p.add_argument(
        "--study-name",
        default=None,
        help="Default: <bag_stem>_<stage> (single-bag only); required when multiple --bag are given.",
    )
    p.add_argument(
        "--storage", default=None, help="Path to the Optuna journal file. Default: <repo>/studies/<study_name>.journal"
    )
    p.add_argument("--out-yaml", default=None, help="Default: <repo>/results/<study_name>.yaml")
    p.add_argument(
        "--start",
        choices=START_MODES,
        default="center",
        help="Where CMA-ES starts: the centre of the search bounds, or the base params, "
        "e.g. to refine an earlier fit (default: center). Only affects new studies.",
    )
    p.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="L/R-mirror windows to symmetrize a single-handed bag (default: off).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    args = parse_args(argv)

    # Sort + dedup so CLI argument order doesn't change behavior (CMA-ES is seed-driven;
    # floating-point reductions aren't associative, so window order matters in the low bits).
    bags = sorted({Path(b).resolve() for b in args.bag})
    for b in bags:
        if not b.exists():
            raise SystemExit(f"Bag not found: {b}")

    if len(bags) > 1 and args.study_name is None:
        raise SystemExit("--study-name is required when multiple --bag are given")
    name = args.study_name or f"{bags[0].stem}_{args.stage}"

    journal_path = (
        Path(args.storage).resolve()
        if args.storage is not None
        else (REPO_ROOT / "studies" / f"{name}.journal").resolve()
    )
    out_yaml = Path(args.out_yaml).resolve() if args.out_yaml else REPO_ROOT / "results" / f"{name}.yaml"

    space = STAGE_SPACES[args.stage]
    base_params = _load_base_params(args.base_params)

    _LOG.info("Loading %d bag(s) (mirror=%s)", len(bags), args.mirror)
    for b in bags:
        _LOG.info("  bag: %s", b)
    dataset = load_datasets([str(b) for b in bags], mirror=args.mirror)
    # Built before the study is opened, so an incomplete base params file fails without touching the journal.
    rollout = FastRollout(base_params, dt=dataset.dt)
    # Each window carries source_bag (stamped by load_datasets) — group for per-bag visibility.
    bag_window_counts = {b.stem: 0 for b in bags}
    for path, count in Counter(w.source_bag for w in dataset.windows).items():
        bag_window_counts[Path(path).stem] = count
    for stem, count in bag_window_counts.items():
        _LOG.info("  bag %s: %d windows", stem, count)
    _LOG.info("Dataset: %d windows total across %d bag(s)", len(dataset.windows), len(bags))
    _LOG.info("Study: name=%s journal=%s", name, journal_path)
    try:
        study = build_study(name, journal_path, SEED, base_params, space, args.start)
    except ValueError as e:
        raise SystemExit(f"Error: {e}") from e
    start = study.user_attrs["start"]  # a resumed study keeps the mode it was created with
    # Stamp provenance into the journal so the study is self-describing even
    # without the wandb run or the output YAML alongside.
    study.set_user_attr("bags", [str(b) for b in bags])
    study.set_user_attr("stage", args.stage)
    study.set_user_attr("gymkhana_version", GYMKHANA_VERSION)

    wandb_init_kwargs = dict(
        project=WANDB_PROJECT,
        group=name,  # workers in the same study share this group
        job_type=f"stage{args.stage}",
        dir=str(REPO_ROOT),  # write wandb/ at repo root, not CWD
        config={
            "bags": [b.stem for b in bags],
            "n_bags": len(bags),
            "bag_window_counts": bag_window_counts,
            "stage": args.stage,
            "n_trials": args.n_trials,
            "seed": SEED,
            "mirror": args.mirror,
            "start": start,
            "loss": loss_settings(),
            "gymkhana_version": GYMKHANA_VERSION,
            "search_space": {k: [d.low, d.high] for k, d in space.items()},
        },
    )
    # Scored outside the study too: trial 0 differs from the base if a value had to be clipped.
    base_value = score_params(rollout, base_params, dataset)
    base_label = "diverged" if base_value is None else f"{base_value:.6f}"

    with wandb.init(**wandb_init_kwargs) as wandb_run:
        objective = Objective(dataset, rollout, base_params, space, wandb_run=wandb_run)
        _LOG.info("Running %d trials (stage=%s, |space|=%d, seed=%d)", args.n_trials, args.stage, len(space), SEED)
        study.optimize(objective, n_trials=args.n_trials)
        # Objective maps divergence to TrialPruned; if every trial pruned, best_value/best_params raise.
        has_completed = any(t.state == TrialState.COMPLETE for t in study.trials)
        keep_base = has_completed and base_value is not None and study.best_value >= base_value
        # The loss is a sum of logs, so compare two values through relative_error, not their ratio.
        relative = relative_error(study.best_value, base_value) if has_completed and base_value is not None else None
        wandb_run.summary["base_value"] = base_value
        wandb_run.summary["relative_error"] = relative
        wandb_run.summary["kept_base_params"] = keep_base
        wandb_run.summary["best_value"] = study.best_value if has_completed else None
        wandb_run.summary["best_params"] = study.best_params if has_completed else None
        wandb_run.summary["n_trials_total"] = len(study.trials)
        wandb_run.summary["all_trials_pruned"] = not has_completed

    if not has_completed:
        _LOG.error(
            "All %d trials pruned; skipping dump_best_params. Inspect journal: %s", len(study.trials), journal_path
        )
        return 1

    relative_label = "n/a" if relative is None else f"{relative:.4f} (typical channel MSE, best relative to base)"
    timestamp = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    # One `# bag:` line per bag — six-month-from-now-you finds this YAML and
    # immediately knows what produced it without needing wandb or the journal.
    bag_header_lines = "".join(f"# bag: {b}\n" for b in bags)
    # Stage 2 typically loads Stage 1's YAML — record which one so the chain is auditable.
    base_params_label = str(Path(args.base_params).resolve()) if args.base_params else "SYSID_PARAMS (env.py default)"
    header = (
        f"# Generated by gymkhana_sysid/study.py @ {timestamp}\n"
        f"{bag_header_lines}"
        f"# stage: {args.stage}\n"
        f"# base_params: {base_params_label}\n"
        f"# study: {name} (journal: {journal_path})\n"
        f"# gymkhana: {GYMKHANA_VERSION}\n"
        f"# seed: {SEED}\n"
        f"# n_trials: {len(study.trials)}\n"
        f"# start: {start}\n"
        f"# loss: {LOSS_ID}\n"
        f"# base_value: {base_label}\n"
        f"# best_value: {study.best_value}\n"
        f"# relative_error: {relative_label}\n"
        f"# best_params: {study.best_params}\n"
        + ("# No trial beat the base params, so this file keeps them.\n" if keep_base else "")
        + "\n"
    )
    dump_best_params(study, base_params, out_yaml, header, keep_base)
    change = "" if relative is None else f" (typical channel MSE {relative - 1:+.1%})"
    _LOG.info("Loss: base %s -> best %.6f%s", base_label, study.best_value, change)
    if keep_base:
        _LOG.warning("No trial improved on the base params; keeping them")
    _LOG.info("Wrote %s", out_yaml)
    return 0


if __name__ == "__main__":
    sys.exit(main())
