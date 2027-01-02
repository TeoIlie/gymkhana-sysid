# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Identifies parameters for Gym-Khana's STD (single-track drift) model from real F1TENTH driving data, by replaying
recorded commands through the simulator and minimizing the sim-vs-real loss with Optuna. `README.md` covers the bag
format, the user workflow and why the search is staged.

## Commands

```bash
uv sync --extra ros          # without the ros extra, tests/test_bag_to_npz.py is silently skipped
source .venv/bin/activate    # launch_study.sh calls plain `python`, so it needs the venv active

pytest -n logical                                             # all tests, ~20 s
pytest tests/test_loss.py -k beta                             # one file / matching tests
ruff check . && ruff format --check .                         # what the lint workflow runs
python scripts/baseline.py                                    # losses on the v2 1-normal bag, ~5 s, not run in CI

python -m gymkhana_sysid.validate --bag <bag.npz> [--params <yaml>]   # sim-vs-real plots and metrics in figures/
./gymkhana_sysid/launch_study.sh <bag.npz|bags.txt> <stage> [workers] [trials per worker] [base params] [center|base]
```

- Run `scripts/baseline.py` after touching the dataset, rollout, loss, starting parameters or the gymkhana version.
  Each channel's MSE must match within 1e-5 relative. Use `--write` only for an intended change in results.
- Don't use the v2 `2-drift` bag for baselines or consistency checks. One window (`t0_idx=2500`) is so sensitive that
  rounding differences between machines change its loss. It is fine for studies.
- `study.py` logs to wandb. Set `WANDB_MODE=offline` (or `disabled`) for trial runs.
- The ruff version is pinned in three places that must stay in step: `pyproject.toml`, `.pre-commit-config.yaml` and
  `.github/workflows/lint.yml`.

## Architecture

Data flow for one Optuna trial:

1. `dataset.py` cuts 100 Hz bags into overlapping `Window`s (default 1.5 s, every 0.5 s), each with a 9-element initial
   state, the N commands to replay, and N+1 real samples per channel. Slow and non-finite windows are dropped.
2. `search_spaces.py` overlays the trial's values on the base parameters (`apply_trial_params`).
3. `fast_rollout.py` replays all windows in one compiled call, using Gym-Khana's own dynamics functions. Non-finite
   results raise `FloatingPointError`, which `study.py` turns into a pruned trial (CMA-ES can't handle an infinite
   loss).
4. `loss.py` computes each channel's MSE after discarding a warm-up, averaged equally over windows, and returns
   `Σ CHANNEL_PRIORITIES[c] * log(MSE_c + CHANNEL_FLOORS[c])`.

`study.py` runs this for one stage; `launch_study.sh` starts several `study.py` workers on a shared journal file.
Stages run in the order `steer_lag`, `vehicle_dyn`, `fine_tune`, each taking the previous `results/*.yaml` as its base.
`validate.py` uses the same dataset, rollout and loss code outside Optuna.

`tests/gkenv_rollout.py` replays windows through the real `GKEnv`. It is about 700x slower and only used in tests, to
check that `FastRollout` still matches Gym-Khana.

The simulator is the external `gymkhana` package, so changes to vehicle dynamics belong in the Gym-Khana repo.

## Rejected approaches

- **One joint search over all parameters:** parameters that reduce the same residual trade off against each other, so
  the fit isn't physically right. It remains the fallback if staging fails.
- **Normalizing each channel by its variance in the dataset:** the variance collapses on steady-state bags.
- **Hand-tuned channel coefficients (`Σ coeff × MSE`, #5):** they had to be copied from `validate.py` and adjusted for
  each dataset. On held-out bags they predicted no better than the log loss or than plain `1 / MSE` at the start.
- **Taking the log per window and averaging:** slightly worse on held-out bags than one log over the whole dataset.
- **Unfreezing `tire_p_vx1` or `tire_p_hx1`:** they lower the loss only by absorbing a constant longitudinal offset in
  the data. Fix that offset outside the tire model.
- **Converting measured wheel speed with the `R_w` under test (#4, PR #6):** ERPM measures the real wheel's rotation,
  which no trial can change. Doing this hides the slip that identifies `R_w`, and a larger `R_w` lowers the `omega`
  loss just by shrinking the numbers.
- **Building the test env from Gym-Khana's training config:** `tests/gkenv_rollout.py` uses the public `drift_config()`
  preset and turns domain randomization off, so editing `gym_config.yaml` for an experiment can't change the reference.

## Things to know before changing code

- **`fast_rollout.py` repeats a little of `GKEnv`:** the 2-step steering delay, the steering lag and the replay loop. If
  Gym-Khana changes those, `test_fast_rollout.py` fails and the copy needs updating. Each window starts with 20 ms of
  zero steering because the delay buffer is empty after a reset, as in `GKEnv`. This is accepted.
- **Don't add `cache=True` to the compiled replay:** numba doesn't notice changes in imported functions, so a gymkhana
  upgrade could silently keep the old dynamics.
- **Starting parameters** are gymkhana's `f1tenth_std` set, loaded as `SYSID_PARAMS`. `gymkhana` is pinned to an exact
  version because both these and the dynamics set every study's baseline.
- **Upgrading gymkhana:** bump the pin, run `uv lock`, and diff `f1tenth_std` and `f1tenth_std_covers_v2` between the
  versions. Then run the tests and `scripts/baseline.py`, using `--write` only if the change in losses is intended.
  Start new studies under new names. To keep the old starting parameters, save them as a YAML and pass it with
  `--base-params`.
- **Parameter sets must be complete:** `FastRollout.set_params` raises `ValueError` unless every key in `SYSID_PARAMS`
  has a finite number. gymkhana's `to_named_tuple` would otherwise fill a missing key with NaN.
- **Two wheel radii, on purpose:** measured wheel speed is always converted to `omega` with the fixed
  `ERPM_WHEEL_RADIUS` in `env.py`, for both the initial state and the scored signal. The rollout uses the trial's or
  `--params` file's `R_w`, an effective value that `vehicle_dyn` tunes. They don't have to match.
- **Adding a loss channel** touches `CHANNELS`, a `real_<channel>` field on `Window`, and `mirror_window` in
  `dataset.py`; `to_loss_channels` in `fast_rollout.py`; and `CHANNEL_PRIORITIES`, `CHANNEL_FLOORS` (and
  `_ANGULAR_CHANNELS` for angles) in `loss.py`.
- **Loss values are sums of logs.** They can be negative, and their ratio means nothing. Compare two with
  `relative_error` in `loss.py`. Change `LOSS_ID` when the formula changes; `loss_settings()` records the rest.
- **`CHANNEL_FLOORS` are rough noise estimates**, not measurements. They only matter once a channel's MSE gets near
  its floor.
- **`FROZEN_PARAMS`** lives in `sensitivity.py`. Importing `search_spaces.py` fails if a stage searches one of these or
  a key missing from `SYSID_PARAMS`.
- **Search bounds** in `search_spaces.py` are authoritative. The sensitivity report linked from `sensitivity.py` is
  older, and its stage names and bounds no longer match.
- **A parameter may appear in several stages.** The later stage overwrites it, so stage order matters.
- **`sv_min`** is never searched; it is set to `-sv_max` through `SYMMETRIC_PAIRS`.
- **Studies resume by name** (`<bag or list stem>_<stage>`). Changing base parameters, bounds, bags or the
  gymkhana version and running again mixes incomparable trials into the old study. Use a new name or move the old
  `studies/<name>.journal` away first. `build_study` only refuses changed base parameters (for studies that recorded
  them) and a changed loss. Studies from before the loss was recorded used the old weighted MSE and are refused too.
- **Trial 0 scores the base parameters** in new studies, for the before/after loss in the log and YAML header. CMA-ES
  doesn't learn from it. Only the worker that creates the study queues it. Studies from before this have no base trial.
  `base_value` comes from scoring the unmodified base separately, since trial 0 is clipped to the search bounds.
- **`--start center|base`** sets where CMA-ES starts. `center` is the default because a base far from the optimum can
  hold the search near it; `base` is for refining a good fit. It uses `CmaEsSampler(x0=...)`, deprecated in Optuna 4.9.
- **Tests** use synthetic bags from `tests/conftest.py` (`make_npz`). The one exception compares `FastRollout` with
  `GKEnv` on the v2 `1-normal`.
- **Bags are sorted by the parameter set identified from them** (v1 or v2 tire covers, see "Example bags" in
  `README.md`). Both folders have a `1-normal` and a `2-drift`, so say which you mean. Fits on v2 bags need base
  parameters with the v2 mass.
- **Bag lists are named `<covers>_<purpose>.txt`**, such as `v2_train1.txt`. Studies take the name of the list or bag
  without its folder, so the same name in two folders would mix their trials. Single bags do clash (`1-normal` in v1 and
  v2), so pass `study.py` a `--study-name`. `validate.py`'s default output folder has the same problem: use `--out-dir`.
- **New files in `bags/` are gitignored** on purpose, as the repo is public. The exceptions are in `.gitignore`.
