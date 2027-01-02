# gymkhana-sysid

Identify vehicle and tire parameters for [Gym-Khana](https://github.com/TeoIlie/Gym-Khana)'s STD (single-track drift)
model from real driving data. It replays recorded commands through the simulator and uses
[Optuna](https://optuna.org/) to minimize the difference between the simulated and the real car.

## Install

Needs Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/TeoIlie/gymkhana-sysid.git
cd gymkhana-sysid
uv sync
source .venv/bin/activate
```

The simulator comes from the `gymkhana` PyPI package.

## Bags

A bag is an `.npz` file sampled at 100 Hz, with one array per signal:

| Array | Meaning |
|---|---|
| `t` | time (s) |
| `cmd_speed`, `cmd_steer` | commanded speed (m/s) and steering angle (rad) |
| `vicon_x`, `vicon_y`, `vicon_yaw` | motion-capture pose (m, m, unwrapped rad) |
| `vicon_body_vx`, `vicon_body_vy`, `vicon_r` | body-frame velocities (m/s) and yaw rate (rad/s) |
| `rs_core_speed` | wheel speed reported by the VESC (m/s) |

To use several bags in one study, list them in a `.txt` file, one path per line. Relative paths are resolved against
the folder of the list file. Other files you put in `bags/` are gitignored.

### Example bags

`bags/` has one folder per set of 3D-printed tire covers, recorded with a 1/10 scale F1TENTH car. Each folder is named
after the `GKEnv` method in Gym-Khana that returns the parameters identified from it:

| Folder in `bags/` | Parameter file in Gym-Khana | Tire covers | Car mass | Recorded | Bags |
|---|---|---|---|---|---|
| `f1tenth_std_vehicle_params` | `f1tenth_std.yaml` (the default) | v1 | 3.58 kg | 2026-05-12 | 4 steering lag, 6 normal, 6 drift |
| `f1tenth_std_covers_v2_params` | `f1tenth_std_covers_v2.yaml` | v2 | 3.633 kg | 2026-05-26 | 5 normal, 7 drift |

- **Steering lag** was only recorded with v1, on high-friction tires. All other bags use low-friction tires. The v2 set
  has the same `T_steer` and `sv_max`, so it probably reused the v1 steering fit.
- **Lists for studies:** `v1_steer.txt` for `steer_lag` and `v1_train.txt` for the other stages. For v2, `v2_train1.txt`
  to `v2_train4.txt` are alternatives that each pair a normal bag with a drift bag. They are suggestions: which bags the
  original fits used wasn't recorded.
- **Bags to hold out for checking a fit:** the `-short` ones, except v2's `5-drift-short` and `6-drift-short`.
- **Motion-capture errors:** v2's `1-drift`, `3-drift` (in `v2_train2.txt`), `5-drift-short` and `6-drift-short` have
  impossible speed peaks of 10 to 107 m/s.

Each example bag has a `_summary.png` next to it showing its path, speed, steering and heading. This is v2's `1-normal`:

![Path, speed, steering and heading of the 1-normal bag](bags/f1tenth_std_covers_v2_params/normal_driving_low_fric/1-normal_summary.png)

### Convert a ROS2 bag (optional)

Skip this if you already have `.npz` bags. To make them from raw recordings of the F1TENTH car with motion capture,
record these topics on the car (`/odom` is optional):

```bash
ros2 bag record /ackermann_cmd /vrpn_mocap/f110/pose /vrpn_mocap/f110/twist /sensors/core /odom
```

Then convert one bag, or every bag below a folder. This reads `.db3` and `.mcap` files and doesn't need ROS:

```bash
uv sync --extra ros
python -m gymkhana_sysid.bag_to_npz <bag folder> -o bags
```

Each bag gives `<bag>_100Hz.npz` and `<bag>_summary.png`. Look at the plot and any `WARN` lines before using the bag.
Wheel speed is only right if `SPEED_TO_ERPM_GAIN` in `bag_to_npz.py` matches the car's `vesc.yaml`.

### Trim a bag

`python -m gymkhana_sysid.trim_bag --bag <bag.npz> --trim-tail 100` cuts the ends off a bag, keeping a backup in
`pre-trim/`.

## Run a study

Check the data first. This plots simulated against real signals for each window and writes each signal's error to
`metrics.txt`:

```bash
python -m gymkhana_sysid.validate --bag bags/f1tenth_std_covers_v2_params/normal_driving_low_fric/1-normal_100Hz.npz
```

Then run the three stages in order. Each one starts from the previous stage's result:

```bash
# launch_study.sh <bag.npz|bags.txt> <stage> [workers] [trials per worker] [base params] [center|base]
BAGS=bags/f1tenth_std_vehicle_params
./gymkhana_sysid/launch_study.sh $BAGS/v1_steer.txt steer_lag   4 125
./gymkhana_sysid/launch_study.sh $BAGS/v1_train.txt vehicle_dyn 4 125 results/v1_steer_steer_lag.yaml
./gymkhana_sysid/launch_study.sh $BAGS/v1_train.txt fine_tune   4 500 results/v1_train_vehicle_dyn.yaml
```

Mass is never searched, so the base params must have the right one. For the v2 bags, skip `steer_lag` and give
`vehicle_dyn` Gym-Khana's `f1tenth_std_covers_v2.yaml` as base params.

| Output | Where |
|---|---|
| Best parameters, with the bags, seed, gymkhana version and the loss before and after in the header | `results/<study>.yaml` |
| Optuna journal and worker logs | `studies/` |
| Plots and metrics | `figures/` |
| Live progress | Optuna dashboard at http://127.0.0.1:8080, and the `f1tenth-sysid` wandb project |

Running a study again with the same bags and stage continues it, but stops with an error if the base params or the
loss changed. Set `WANDB_MODE=offline` to run without a wandb
account.

Studies start from the `f1tenth_std` parameters in the pinned gymkhana version unless you pass base params. A params
file, for a study or for `validate`, must have a finite number for every key in that set. To use a finished set in the
simulator, copy it to `gymkhana/envs/params/` in Gym-Khana and open a PR there. Give it a new name: overwriting
`f1tenth_std` would move the starting point here at the next gymkhana upgrade.

The first trial of a new study scores the base params. The log and the YAML header show that loss (`base_value`) next to
the best one, and if nothing beats it, the file keeps the base values. Loss values are sums of logs, so they can be
negative. Read `relative_error` instead: 0.20 means the typical signal's squared error is 80% lower than with the base
params. By default the search itself starts at the centre of the search ranges. To refine an earlier fit instead, start from its values by adding `base` as the last argument
(`--start base` in `study.py`), under a new study name or with the old journal moved away.

### How the search works

The tire parameters can't be measured on a 1/10 scale car, and the original defaults came from a full-size vehicle, so
they are fitted to the driving data.

- **Three stages:** `steer_lag` fits the steering actuator, `vehicle_dyn` the chassis and main tire terms, and
  `fine_tune` the tire shape and combined-slip terms. Chassis parameters dominate the loss. If they are wrong in a
  joint search, the tire friction terms move to non-physical values to absorb the error.
- **Terms that are never searched:** eight camber and pure-shift tire terms (`FROZEN_PARAMS` in `sensitivity.py`).
  The shift terms break left/right symmetry, so the model can only fit the symmetric part of the data.
- **Loss:** the sum over signals of the log of the mean squared error. The log makes halving the error count the same
  for every signal, whatever its units, so there are no weights to tune for a dataset. Errors are averaged over short
  overlapping windows, and the start of each window is not scored. Every window counts equally, so longer bags weigh
  more. `CHANNEL_PRIORITIES` in `loss.py` makes a signal count more, and `CHANNEL_FLOORS` stops a signal that already
  fits to within sensor noise from dominating.
- **Bags driven mostly one way:** `--mirror` on `study.py` and `validate.py` adds left/right-mirrored windows. It is
  off by default.

If a stage ends at the edge of its search range, or doesn't improve on its base params, suspect the earlier stage
before widening the range.

## Development

```bash
pre-commit install
pytest -n logical             # the first run downloads a map to ~/.gymkhana/maps/
python scripts/baseline.py   # losses on a real bag are unchanged
```
