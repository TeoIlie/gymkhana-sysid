"""Tests for gymkhana_sysid.study (Phase 3).

Smoke tests:
  1. 2-trial study runs end-to-end on a synthetic bag; journal file persists.
  2. Diverged trial maps to PRUNED state (not COMPLETE-with-inf).
  3. dump_best_params YAML round-trip preserves SYSID_PARAMS shape.
  4. Enqueue equivalence: midpoint trial matches direct dataset_loss call.
  5. New studies score the base params once, and --start sets where CMA-ES begins.
"""

from __future__ import annotations

import logging
import math
import multiprocessing
from unittest.mock import patch

import optuna  # noqa: E402
import pytest
import yaml

from gymkhana_sysid.env import SYSID_PARAMS
from gymkhana_sysid.fast_rollout import FastRollout, to_loss_channels
from gymkhana_sysid.loss import LOSS_ID, loss_settings, relative_error
from gymkhana_sysid.search_spaces import STEER_LAG, SYMMETRIC_PAIRS, VEHICLE_DYN
from gymkhana_sysid.study import (
    BASE_TRIAL_ATTR,
    Objective,
    base_point,
    build_study,
    dump_best_params,
    score_params,
)

from .gkenv_rollout import GKEnvRollout


@pytest.fixture(scope="module")
def dataset(synthetic_dataset):
    return synthetic_dataset


@pytest.fixture(scope="module")
def rollout():
    return FastRollout()


# ---------- smoke: 2-trial study runs and persists ----------


def test_study_smoke_runs_and_persists(tmp_path, dataset, rollout):
    journal_path = tmp_path / "smoke.journal"
    study = build_study("smoke_test", journal_path, seed=42)

    obj = Objective(dataset, rollout, dict(SYSID_PARAMS), VEHICLE_DYN)
    study.optimize(obj, n_trials=2)

    assert journal_path.exists() and journal_path.stat().st_size > 0
    assert len(study.trials) == 2
    assert math.isfinite(study.best_value)
    # Sanity: with this small a budget, best_value won't necessarily beat
    # the YAML default; we just need it to be a real number, not inf/nan.


# ---------- diverged trial → state PRUNED (avoids Optuna's "Should not reach" assert) ----------


def test_diverged_trial_is_pruned(tmp_path, dataset, rollout):
    """Returning inf from the objective trips Optuna's CMA-ES sampler with
    "AssertionError: Should not reach." The objective must instead raise
    optuna.TrialPruned on integrator divergence.
    """
    journal_path = tmp_path / "div.journal"
    study = build_study("div_test", journal_path, seed=0)

    obj = Objective(dataset, rollout, dict(SYSID_PARAMS), VEHICLE_DYN)

    # Patch FastRollout.run_all to raise FloatingPointError every call.
    with patch.object(FastRollout, "run_all", side_effect=FloatingPointError("synthetic divergence")):
        study.optimize(obj, n_trials=1)

    trial = study.trials[0]
    assert trial.state == optuna.trial.TrialState.PRUNED, (
        f"Expected PRUNED (objective raises TrialPruned on divergence), got {trial.state}"
    )
    assert trial.value is None


# ---------- incomplete base params fail the study instead of pruning every trial ----------


def test_incomplete_base_params_raise(tmp_path, dataset, rollout):
    study = build_study("incomplete_test", tmp_path / "incomplete.journal", seed=0)
    # Not a searched key: the trial's own values would fill in a searched one.
    base = {k: v for k, v in SYSID_PARAMS.items() if k != "s_max"}

    with pytest.raises(ValueError, match="'s_max'"):
        study.optimize(Objective(dataset, rollout, base, VEHICLE_DYN), n_trials=1)

    assert study.trials[0].state == optuna.trial.TrialState.FAIL


# ---------- dump_best_params round-trip ----------


def test_dump_best_params_round_trip(tmp_path, dataset, rollout):
    journal_path = tmp_path / "dump.journal"
    study = build_study("dump_test", journal_path, seed=7)

    obj = Objective(dataset, rollout, dict(SYSID_PARAMS), VEHICLE_DYN)
    study.optimize(obj, n_trials=2)

    out_yaml = tmp_path / "out.yaml"
    dump_best_params(study, dict(SYSID_PARAMS), out_yaml, header="# test\n\n")

    assert out_yaml.exists()
    with out_yaml.open("r") as f:
        loaded = yaml.safe_load(f)

    # All SYSID_PARAMS keys present.
    assert set(loaded.keys()) == set(SYSID_PARAMS.keys())
    # Search-space keys equal study.best_params.
    for k, v in study.best_params.items():
        assert loaded[k] == pytest.approx(v)
    # Symmetric-pair partners are derived (negated) from their search-space key,
    # not preserved from SYSID_PARAMS. Verify the symmetry constraint holds.
    for src, partner in SYMMETRIC_PAIRS.items():
        if src in study.best_params:
            assert loaded[partner] == pytest.approx(-study.best_params[src])
    # Remaining (truly untouched) keys equal SYSID_PARAMS.
    overlaid = set(VEHICLE_DYN) | {p for s, p in SYMMETRIC_PAIRS.items() if s in study.best_params}
    for k, v in SYSID_PARAMS.items():
        if k not in overlaid:
            assert loaded[k] == v


# ---------- enqueue equivalence (catches silent-noop bugs in apply_trial_params / set_params) ----------


def test_enqueue_trial_matches_direct_rollout(tmp_path, dataset, rollout):
    """Enqueue a trial at a known in-bounds point; the returned loss must
    match what a direct ``dataset_loss`` call gives for the same param dict.
    Catches bugs where apply_trial_params or set_params silently no-op
    (e.g. wrong key, value not propagated to the replay).

    NOTE: cannot use YAML defaults — Phase-2 deliberately set the vehicle_dyn
    lower bound for ``I_z`` to 0.05 (above the YAML default of 0.047)
    because the default is wrong. Pick a point inside every search bound.
    """
    from gymkhana_sysid.loss import dataset_loss
    from gymkhana_sysid.search_spaces import apply_trial_params

    # Midpoint of every vehicle_dyn bound — guaranteed in-bounds.
    point = {name: 0.5 * (dist.low + dist.high) for name, dist in VEHICLE_DYN.items()}

    # Direct path: overlay onto SYSID_PARAMS and score a replay through the real env.
    direct_params = apply_trial_params(dict(SYSID_PARAMS), point)
    with GKEnvRollout(direct_params) as reference:
        sims = [to_loss_channels(reference.run_debug(w)) for w in dataset.windows]
    direct_loss, _ = dataset_loss(sims, dataset)

    # Optuna path: enqueue same point, run one trial through Objective.
    journal_path = tmp_path / "enqueue.journal"
    study = build_study("enqueue_test", journal_path, seed=0)
    study.enqueue_trial(point)
    obj = Objective(dataset, rollout, dict(SYSID_PARAMS), VEHICLE_DYN)
    study.optimize(obj, n_trials=1)

    assert study.trials[0].value == pytest.approx(direct_loss, rel=1e-3), (
        f"Enqueued trial value {study.trials[0].value} differs from direct "
        f"dataset_loss {direct_loss} — apply_trial_params or set_params likely no-opped."
    )


# ---------- base params: scored once as trial 0, optionally the search start ----------


def test_first_trial_scores_base_params(tmp_path, dataset, rollout):
    from gymkhana_sysid.loss import dataset_loss

    base = dict(SYSID_PARAMS)
    direct_loss, _ = dataset_loss(FastRollout(base).run_all(dataset.windows), dataset)

    study = build_study("base", tmp_path / "base.journal", 0, base, VEHICLE_DYN)
    study.optimize(Objective(dataset, rollout, base, VEHICLE_DYN), n_trials=2)

    trial = study.trials[0]
    assert trial.user_attrs[BASE_TRIAL_ATTR]
    assert trial.params == pytest.approx({k: base[k] for k in VEHICLE_DYN})
    assert trial.value == pytest.approx(direct_loss)
    assert study.best_value <= trial.value


def _open_study(journal_path, barrier):
    barrier.wait()
    build_study("race", journal_path, 0, dict(SYSID_PARAMS), VEHICLE_DYN)


def test_base_trial_queued_once_across_workers(tmp_path):
    journal = tmp_path / "race.journal"
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(4)
    workers = [ctx.Process(target=_open_study, args=(journal, barrier)) for _ in range(4)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(timeout=120)
    assert [w.exitcode for w in workers] == [0] * 4

    # Opening it again, as a resume does, adds nothing either.
    study = build_study("race", journal, 0, dict(SYSID_PARAMS), VEHICLE_DYN)
    assert [BASE_TRIAL_ATTR in t.user_attrs for t in study.trials] == [True]


@pytest.mark.parametrize("start", ["center", "base"])
def test_start_sets_cma_mean(tmp_path, dataset, rollout, start):
    """CMA-ES is initialised at the chosen start."""
    base = dict(SYSID_PARAMS, sv_max=6.8, sv_min=-6.8, T_steer=0.09)
    study = build_study("s", tmp_path / "s.journal", 0, base, STEER_LAG, start)

    means = []
    original = optuna.samplers.CmaEsSampler._init_optimizer

    def spy(self, *args, **kwargs):
        optimizer = original(self, *args, **kwargs)
        means.append(optimizer.mean)
        return optimizer

    with patch.object(optuna.samplers.CmaEsSampler, "_init_optimizer", spy):
        study.optimize(Objective(dataset, rollout, base, STEER_LAG), n_trials=2)

    # Means are in the sampler's 0-1 scale, in sorted parameter order; T_steer is log-scaled.
    t_steer, sv_max = STEER_LAG["T_steer"], STEER_LAG["sv_max"]
    expected = {
        "center": [0.5, 0.5],
        "base": [
            math.log(0.09 / t_steer.low) / math.log(t_steer.high / t_steer.low),
            (6.8 - sv_max.low) / (sv_max.high - sv_max.low),
        ],
    }[start]
    assert means[0] == pytest.approx(expected)


def test_base_point_clips_and_warns(caplog):
    base = dict(SYSID_PARAMS, sv_max=9.0, sv_min=-8.0)
    with caplog.at_level(logging.WARNING, logger="sysid.study"):
        point = base_point(base, STEER_LAG)

    assert point == {"sv_max": STEER_LAG["sv_max"].high, "T_steer": base["T_steer"]}
    assert "Base sv_max=9 doesn't fit the search space; trial 0 uses 7" in caplog.text
    assert "Base sv_min=-8 doesn't fit the search space; trial 0 uses -7" in caplog.text


@pytest.mark.parametrize(("first", "second"), [("base", "center"), ("center", "base")])
def test_early_resume_keeps_recorded_start(tmp_path, caplog, first, second):
    """CMA-ES saves no state before its first generation ends, so an early resume builds it again."""
    args = ("s", tmp_path / "s.journal", 0, dict(SYSID_PARAMS), STEER_LAG)
    created_x0 = build_study(*args, first).sampler._x0
    with caplog.at_level(logging.WARNING, logger="sysid.study"):
        assert build_study(*args, first).sampler._x0 == created_x0
        assert "has no effect" not in caplog.text
        study = build_study(*args, second)
    assert "has no effect" in caplog.text
    assert study.user_attrs["start"] == first
    assert study.sampler._x0 == created_x0
    assert (created_x0 is None) == (first == "center")


def test_resume_with_other_base_params_raises(tmp_path):
    journal, base = tmp_path / "s.journal", dict(SYSID_PARAMS)
    build_study("s", journal, 0, base, STEER_LAG)
    build_study("s", journal, 0, base, STEER_LAG)
    with pytest.raises(ValueError, match=r"different base params \(R_w\)"):
        build_study("s", journal, 0, dict(base, R_w=0.05), STEER_LAG)


def test_new_study_records_its_loss(tmp_path):
    study = build_study("s", tmp_path / "s.journal", 0, dict(SYSID_PARAMS), STEER_LAG)
    assert study.user_attrs["loss"] == loss_settings()


def test_resume_with_other_loss_raises(tmp_path, monkeypatch):
    from gymkhana_sysid import loss as loss_module

    journal, base = tmp_path / "s.journal", dict(SYSID_PARAMS)
    build_study("s", journal, 0, base, STEER_LAG)
    build_study("s", journal, 0, base, STEER_LAG)
    monkeypatch.setitem(loss_module.CHANNEL_PRIORITIES, "beta", 2.0)
    with pytest.raises(ValueError, match="with a different loss: priorities. Use"):
        build_study("s", journal, 0, base, STEER_LAG)


def test_study_without_trials_or_recorded_loss_is_adopted(tmp_path):
    """A study whose creation was interrupted has no trials to protect, so it records the loss and carries on."""
    journal = tmp_path / "empty.journal"
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(journal)))
    optuna.create_study(study_name="empty", storage=storage)

    study = build_study("empty", journal, 0, dict(SYSID_PARAMS), STEER_LAG)
    assert study.user_attrs["loss"] == loss_settings()
    study.optimize(lambda trial: trial.suggest_float("sv_max", 3.0, 7.0), n_trials=1)
    build_study("empty", journal, 0, dict(SYSID_PARAMS), STEER_LAG)  # would raise without the record


def test_resume_of_study_without_recorded_loss_raises(tmp_path):
    """Studies from before the loss was recorded used the weighted MSE, so their trials aren't comparable."""
    journal = tmp_path / "old.journal"
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(journal)))
    old = optuna.create_study(study_name="old", storage=storage)
    old.optimize(lambda trial: trial.suggest_float("sv_max", 3.0, 7.0), n_trials=1)

    with pytest.raises(ValueError, match="before the loss was recorded"):
        build_study("old", journal, 0, dict(SYSID_PARAMS), STEER_LAG)


def test_score_params_reports_divergence(dataset, rollout):
    with patch.object(FastRollout, "run_all", side_effect=FloatingPointError("synthetic divergence")):
        assert score_params(rollout, dict(SYSID_PARAMS), dataset) is None


@pytest.mark.parametrize("base_loss", [0.10, 0.30])
def test_main_compares_with_unclipped_base(tmp_path, synthetic_bag_npz, monkeypatch, base_loss):
    """A base outside the bounds is kept if the search, which can't reach it, does worse."""
    from gymkhana_sysid import study as study_module

    monkeypatch.setenv("WANDB_MODE", "disabled")
    base = dict(SYSID_PARAMS, sv_max=9.0, sv_min=-9.0)
    base_yaml, out_yaml = tmp_path / "base.yaml", tmp_path / "out.yaml"
    base_yaml.write_text(yaml.safe_dump(base))

    # The first call scores the base itself, the second one trial 0.
    losses = iter([base_loss, 0.20])
    monkeypatch.setattr(study_module, "dataset_loss", lambda *_: (next(losses), {}))
    argv = ["--bag", synthetic_bag_npz, "--stage", "steer_lag", "--n-trials", "1", "--base-params", str(base_yaml)]
    assert study_module.main([*argv, "--storage", str(tmp_path / "s.journal"), "--out-yaml", str(out_yaml)]) == 0

    text = out_yaml.read_text()
    kept = base_loss < 0.20
    assert f"# loss: {LOSS_ID}\n# base_value: {base_loss:.6f}\n# best_value: 0.2\n" in text
    assert f"# relative_error: {relative_error(0.2, base_loss):.4f} (typical channel MSE" in text
    assert ("No trial beat the base params" in text) == kept
    assert yaml.safe_load(text)["sv_max"] == (9.0 if kept else STEER_LAG["sv_max"].high)


# ---------- multi-bag CLI contract: --study-name required when N>1 ----------


def test_main_requires_study_name_for_multi_bag(tmp_path, synthetic_bag_npz):
    """Multi-bag invocations must provide --study-name explicitly — auto-naming
    from a single bag stem is undefined for N>1. The error must surface BEFORE
    any heavy work (dataset load, wandb init, study build); we rely on this so
    misconfigured invocations fail fast.
    """
    from .conftest import make_npz

    second = tmp_path / "second.npz"
    make_npz(str(second), n=1000, speed=2.0, vy=0.1, yaw_rate=0.3, steer=0.15)

    from gymkhana_sysid.study import main

    with pytest.raises(SystemExit, match="study-name is required"):
        main(
            [
                "--bag",
                synthetic_bag_npz,
                "--bag",
                str(second),
                "--stage",
                "vehicle_dyn",
                "--n-trials",
                "1",
            ]
        )


# ---------- CLI end to end: outputs land where asked and carry provenance ----------


def test_main_writes_yaml_and_records_gymkhana_version(tmp_path, synthetic_bag_npz, monkeypatch):
    from gymkhana_sysid.env import GYMKHANA_VERSION
    from gymkhana_sysid.study import main

    monkeypatch.setenv("WANDB_MODE", "disabled")
    journal, out_yaml = tmp_path / "s.journal", tmp_path / "out.yaml"
    argv = ["--bag", synthetic_bag_npz, "--stage", "steer_lag", "--n-trials", "1", "--study-name", "s"]
    assert main([*argv, "--storage", str(journal), "--out-yaml", str(out_yaml)]) == 0

    assert f"# gymkhana: {GYMKHANA_VERSION}\n" in out_yaml.read_text()
    # The only trial is the base, so it is also the best.
    base_value = build_study("s", journal, seed=0).trials[0].value
    assert f"# base_value: {base_value:.6f}\n# best_value: {base_value}\n" in out_yaml.read_text()
    assert set(yaml.safe_load(out_yaml.read_text())) == set(SYSID_PARAMS)
    assert build_study("s", journal, seed=0).user_attrs["gymkhana_version"] == GYMKHANA_VERSION
