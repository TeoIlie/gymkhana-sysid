"""Convert raw ROS2 bags from the F1TENTH car into the 100 Hz NPZ bags the pipeline uses.

Optional: only needed for new recordings. Reads .db3 and .mcap bags without a ROS
install, through the `rosbags` package (`uv sync --extra ros`). Record with:

    ros2 bag record /ackermann_cmd /vrpn_mocap/f110/pose /vrpn_mocap/f110/twist /sensors/core /odom

`ros2 bag record -a` also works; other topics are ignored. /odom is optional.

Usage:
    python -m gymkhana_sysid.bag_to_npz ~/bags/rosbag2_2026_04_03-16_18_43
    python -m gymkhana_sysid.bag_to_npz ~/bags -o bags/session_a    # every bag below ~/bags

Writes, for each bag:
    <out-dir>/<bag name>_100Hz.npz     every signal on one 100 Hz time axis starting at 0
    <out-dir>/<bag name>_summary.png   recorded against resampled signals, to check by eye

Arrays in the NPZ:
    t                             time [s]
    cmd_speed, cmd_steer          commanded speed [m/s] and steering angle [rad, positive = left]
    vicon_x, vicon_y, vicon_yaw   mocap pose in the world frame [m, m, unwrapped rad]
    vicon_body_vx, vicon_body_vy  mocap velocity rotated into the body frame [m/s]
    vicon_r                       yaw rate [rad/s]
    rs_core_speed                 wheel speed from the VESC's motor ERPM [m/s]
    rs_odom_x, rs_odom_y, rs_odom_vx   wheel odometry [m, m, m/s], if /odom was recorded

Commands and VESC speed hold their last value; everything else is linearly interpolated.
Messages with NaN or infinite values are dropped. Odometry is NaN outside the time it was recorded.
Times are when the recorder received each message, not the header stamps.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Must match speed_to_erpm_gain in the car's vesc.yaml.
SPEED_TO_ERPM_GAIN = 4600.0

DT = 0.01
MAX_GAP_S = 0.1  # warn above this: resampling silently fills gaps such as mocap dropouts

CMD_TOPIC = "/ackermann_cmd"
POSE_TOPIC = "/vrpn_mocap/f110/pose"
TWIST_TOPIC = "/vrpn_mocap/f110/twist"
CORE_TOPIC = "/sensors/core"
ODOM_TOPIC = "/odom"

# topic -> (message type, {signal name: how to read it from a message})
_TOPICS = {
    CMD_TOPIC: (
        "ackermann_msgs/msg/AckermannDriveStamped",
        {"speed": lambda m: m.drive.speed, "steer": lambda m: m.drive.steering_angle},
    ),
    POSE_TOPIC: (
        "geometry_msgs/msg/PoseStamped",
        {
            "x": lambda m: m.pose.position.x,
            "y": lambda m: m.pose.position.y,
            "yaw": lambda m: yaw_from_quat(m.pose.orientation),
        },
    ),
    TWIST_TOPIC: (
        "geometry_msgs/msg/TwistStamped",
        {
            "world_vx": lambda m: m.twist.linear.x,
            "world_vy": lambda m: m.twist.linear.y,
            "r": lambda m: m.twist.angular.z,
        },
    ),
    CORE_TOPIC: (
        "vesc_msgs/msg/VescStateStamped",
        {"speed": lambda m: m.state.speed / SPEED_TO_ERPM_GAIN},
    ),
    ODOM_TOPIC: (
        "nav_msgs/msg/Odometry",
        {
            "x": lambda m: m.pose.pose.position.x,
            "y": lambda m: m.pose.pose.position.y,
            "vx": lambda m: m.twist.twist.linear.x,
        },
    ),
}
# load_dataset needs rs_core_speed, so /sensors/core is required too.
REQUIRED_TOPICS = (CMD_TOPIC, POSE_TOPIC, TWIST_TOPIC, CORE_TOPIC)

# ROS2 Humble does not store message definitions in .db3 bags, and rosbags does not ship these two
# packages. The VESC ones are from https://github.com/TeoIlie/vesc (humble branch).
_MSG_DEFS = {
    "ackermann_msgs/msg/AckermannDrive": """
float32 steering_angle
float32 steering_angle_velocity
float32 speed
float32 acceleration
float32 jerk
""",
    "ackermann_msgs/msg/AckermannDriveStamped": """
std_msgs/Header header
ackermann_msgs/AckermannDrive drive
""",
    "vesc_msgs/msg/VescState": """
int32 FAULT_CODE_NONE=0
int32 FAULT_CODE_OVER_VOLTAGE=1
int32 FAULT_CODE_UNDER_VOLTAGE=2
int32 FAULT_CODE_DRV8302=3
int32 FAULT_CODE_ABS_OVER_CURRENT=4
int32 FAULT_CODE_OVER_TEMP_FET=5
int32 FAULT_CODE_OVER_TEMP_MOTOR=6
float64 temp_fet
float64 temp_motor
float64 current_motor
float64 current_input
float64 avg_id
float64 avg_iq
float64 duty_cycle
float64 speed
float64 voltage_input
float64 charge_drawn
float64 charge_regen
float64 energy_drawn
float64 energy_regen
int32 displacement
int32 distance_traveled
int32 fault_code
float64 pid_pos_now
int32 controller_id
float64 ntc_temp_mos1
float64 ntc_temp_mos2
float64 ntc_temp_mos3
float64 avg_vd
float64 avg_vq
""",
    "vesc_msgs/msg/VescStateStamped": """
std_msgs/Header header
vesc_msgs/VescState state
""",
}

# {topic: {"t": receive times [s], signal name: values}}; topics without messages are left out
Signals = dict[str, dict[str, np.ndarray]]


def yaw_from_quat(q) -> float:
    return np.arctan2(2.0 * (q.w * q.z + q.x * q.y), q.w**2 + q.x**2 - q.y**2 - q.z**2)


def humble_typestore():
    """ROS2 Humble message types plus the Ackermann and VESC ones."""
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    types = {}
    for name, text in _MSG_DEFS.items():
        types.update(get_types_from_msg(text, name))
    typestore.register(types)
    return typestore


def find_bags(root: Path) -> list[Path]:
    """Every ROS2 bag folder at or below ``root``."""
    if not root.is_dir():
        raise FileNotFoundError(f"Not a folder: {root}")
    # The storage file check skips unrelated metadata.yaml files.
    storage_dirs = {p.parent for pattern in ("*.db3*", "*.mcap*") for p in root.rglob(pattern)}
    bags = sorted(d for d in storage_dirs if (d / "metadata.yaml").is_file())
    for d in sorted(storage_dirs.difference(bags)):
        print(f"WARN: skipping {d}: no metadata.yaml. `ros2 bag reindex {d}` can rebuild it.")
    if not bags:
        raise FileNotFoundError(f"No ROS2 bags (a metadata.yaml next to .db3 or .mcap files) under {root}")
    return bags


def read_bag(bag_dir: Path) -> Signals:
    from rosbags.highlevel import AnyReader

    rows: dict[str, list[list[float]]] = {}
    with AnyReader([bag_dir], default_typestore=humble_typestore()) as reader:
        connections = [c for c in reader.connections if c.topic in _TOPICS]
        for c in connections:
            expected = _TOPICS[c.topic][0]
            if c.msgtype != expected:
                raise ValueError(f"{c.topic} has type {c.msgtype}, expected {expected}")
        # An empty connection list would mean "every topic" to rosbags.
        for c, timestamp, raw in reader.messages(connections) if connections else ():
            msg = reader.deserialize(raw, c.msgtype)
            values = [get(msg) for get in _TOPICS[c.topic][1].values()]
            rows.setdefault(c.topic, []).append([timestamp * 1e-9, *values])

    signals: Signals = {}
    for topic, topic_rows in rows.items():
        table = np.array(topic_rows, dtype=float)
        # One NaN yaw would make every later yaw NaN when unwrapped.
        finite = np.isfinite(table).all(axis=1)
        if not finite.all():
            print(f"  WARN: dropped {(~finite).sum()} {topic} message(s) with NaN or infinite values")
        if finite.any():
            signals[topic] = dict(zip(["t", *_TOPICS[topic][1]], table[finite].T))
    return signals


def derive(signals: Signals) -> Signals:
    """Check the required topics, unwrap yaw and rotate mocap velocities into the body frame."""
    missing = [topic for topic in REQUIRED_TOPICS if topic not in signals]
    if missing:
        raise ValueError(f"Required topics have no messages: {', '.join(missing)}")

    pose = signals[POSE_TOPIC]
    pose = {**pose, "yaw": np.unwrap(pose["yaw"])}
    twist = signals[TWIST_TOPIC]
    yaw = np.interp(twist["t"], pose["t"], pose["yaw"])
    cos, sin = np.cos(yaw), np.sin(yaw)
    twist = {
        "t": twist["t"],
        "body_vx": twist["world_vx"] * cos + twist["world_vy"] * sin,
        "body_vy": -twist["world_vx"] * sin + twist["world_vy"] * cos,
        "r": twist["r"],
    }
    return {**signals, POSE_TOPIC: pose, TWIST_TOPIC: twist}


def resample(signals: Signals) -> tuple[dict[str, np.ndarray], float]:
    """Put the output of ``derive`` on one 100 Hz axis covering the time all required topics share.

    Returns the NPZ arrays and the receive time that became t = 0.
    """
    t_start = max(signals[topic]["t"][0] for topic in REQUIRED_TOPICS)
    t_end = min(signals[topic]["t"][-1] for topic in REQUIRED_TOPICS)
    grid = np.arange(t_start, t_end, DT)
    if len(grid) < 2:
        raise ValueError("The required topics do not overlap in time")

    def hold(topic: str, name: str) -> np.ndarray:
        t = signals[topic]["t"]
        return signals[topic][name][np.searchsorted(t, grid, side="right") - 1]

    def interp(topic: str, name: str) -> np.ndarray:
        # Only the optional /odom can miss part of the grid; do not make up values there.
        return np.interp(grid, signals[topic]["t"], signals[topic][name], left=np.nan, right=np.nan)

    arrays = {
        "t": grid - grid[0],
        "cmd_speed": hold(CMD_TOPIC, "speed"),
        "cmd_steer": hold(CMD_TOPIC, "steer"),
        "vicon_x": interp(POSE_TOPIC, "x"),
        "vicon_y": interp(POSE_TOPIC, "y"),
        "vicon_yaw": interp(POSE_TOPIC, "yaw"),
        "vicon_body_vx": interp(TWIST_TOPIC, "body_vx"),
        "vicon_body_vy": interp(TWIST_TOPIC, "body_vy"),
        "vicon_r": interp(TWIST_TOPIC, "r"),
        "rs_core_speed": hold(CORE_TOPIC, "speed"),
    }
    if ODOM_TOPIC in signals:
        arrays["rs_odom_x"] = interp(ODOM_TOPIC, "x")
        arrays["rs_odom_y"] = interp(ODOM_TOPIC, "y")
        arrays["rs_odom_vx"] = interp(ODOM_TOPIC, "vx")
    return arrays, float(grid[0])


def check(signals: Signals, arrays: dict[str, np.ndarray], t0: float) -> list[str]:
    """Print topic rates and return a warning for each sign of a bad recording."""
    warnings = []
    duration = arrays["t"][-1]
    for topic, columns in signals.items():
        t = columns["t"]
        span = t[-1] - t[0]
        rate = (len(t) - 1) / span if span > 0 else 0.0
        print(f"  {topic}: {len(t)} messages, {rate:.1f} Hz")
        if topic not in REQUIRED_TOPICS:
            continue
        if duration < 0.5 * span:
            warnings.append(f"only {duration:.2f} s of the {span:.2f} s of {topic} overlaps the other topics")
        # Every gap that overlaps the output, including one that starts before it or ends after it.
        overlaps = (t[1:] > t0) & (t[:-1] < t0 + duration)
        gaps = np.where(overlaps, np.diff(t), 0.0)
        if len(gaps) and gaps.max() > MAX_GAP_S:
            at = max(t[np.argmax(gaps)] - t0, 0.0)
            warnings.append(f"{topic} has a {gaps.max():.2f} s gap at t = {at:.2f} s, filled by resampling")

    pose = signals[POSE_TOPIC]
    rel_t = pose["t"] - t0
    inside = (rel_t >= 0) & (rel_t <= duration)
    for name, limit, unit in (("x", 0.01, "m"), ("y", 0.01, "m"), ("yaw", 0.02, "rad")):
        error = np.abs(np.interp(rel_t[inside], arrays["t"], arrays[f"vicon_{name}"]) - pose[name][inside])
        if len(error) and error.max() > limit:
            warnings.append(f"resampled vicon_{name} is up to {error.max():.4f} {unit} off the recording")

    peak_cmd = np.abs(arrays["cmd_speed"]).max()
    peak_vx = np.abs(arrays["vicon_body_vx"]).max()
    if peak_cmd > 0.1 and peak_vx < 0.3 * peak_cmd:
        warnings.append(f"the car barely moved: peak speed {peak_vx:.2f} m/s for a {peak_cmd:.2f} m/s command")

    # Mocap velocities spike when tracking jumps, and the pipeline would fit the spike.
    speed = np.hypot(arrays["vicon_body_vx"], arrays["vicon_body_vy"])
    plausible = 2.0 * max(peak_cmd, np.abs(arrays["rs_core_speed"]).max(), 1.0)
    if speed.max() > plausible:
        at = arrays["t"][np.argmax(speed)]
        warnings.append(f"mocap speed spikes to {speed.max():.1f} m/s at t = {at:.2f} s, likely a tracking jump")

    for warning in warnings:
        print(f"  WARN: {warning}")
    if not warnings:
        print("  PASS: no gaps, resampling errors, speed spikes or missing motion")
    return warnings


def plot_summary(signals: Signals, arrays: dict[str, np.ndarray], t0: float, title: str, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = arrays["t"]
    cmd, pose, twist, core = (signals[topic] for topic in REQUIRED_TOPICS)
    dots = dict(s=4, alpha=0.35, linewidths=0)
    fig, (ax_xy, ax_v, ax_steer, ax_yaw) = plt.subplots(4, 1, figsize=(14, 16), height_ratios=[2, 1, 1, 1])

    ax_xy.scatter(pose["x"], pose["y"], color="C0", label="mocap, recorded", **dots)
    ax_xy.plot(arrays["vicon_x"], arrays["vicon_y"], color="C0", lw=1, label="mocap, 100 Hz")
    if "rs_odom_x" in arrays:
        ax_xy.plot(arrays["rs_odom_x"], arrays["rs_odom_y"], color="C7", lw=1, ls="--", label="odometry, 100 Hz")
    ax_xy.set(title="Path", xlabel="x (m)", ylabel="y (m)")
    ax_xy.set_aspect("equal", adjustable="datalim")

    ax_v.scatter(cmd["t"] - t0, cmd["speed"], color="C0", **dots)
    ax_v.plot(t, arrays["cmd_speed"], color="C0", lw=1, label="command")
    ax_v.scatter(twist["t"] - t0, twist["body_vx"], color="C1", **dots)
    ax_v.plot(t, arrays["vicon_body_vx"], color="C1", lw=1, label="mocap, body x")
    ax_v.scatter(core["t"] - t0, core["speed"], color="C2", **dots)
    ax_v.plot(t, arrays["rs_core_speed"], color="C2", lw=1, label="VESC wheel speed")
    ax_v.set(title="Speed (dots: recorded, lines: 100 Hz)", ylabel="speed (m/s)")

    ax_steer.scatter(cmd["t"] - t0, np.degrees(cmd["steer"]), color="C4", **dots)
    ax_steer.plot(t, np.degrees(arrays["cmd_steer"]), color="C4", lw=1, label="command")
    ax_steer.set(title="Steering", ylabel="angle (deg)")

    ax_yaw.scatter(pose["t"] - t0, np.degrees(pose["yaw"]), color="C3", **dots)
    ax_yaw.plot(t, np.degrees(arrays["vicon_yaw"]), color="C3", lw=1, label="mocap, unwrapped")
    ax_yaw.set(title="Heading", xlabel="time (s)", ylabel="yaw (deg)")

    for ax in (ax_v, ax_steer, ax_yaw):
        ax.set_xlim(t[0], t[-1])
    for ax in (ax_xy, ax_v, ax_steer, ax_yaw):
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def convert(bag_dir: Path, out_dir: Path, plot: bool = True, force: bool = False) -> Path:
    """Convert one bag and return the path of its NPZ."""
    name = bag_dir.resolve().name
    npz_path = out_dir / f"{name}_100Hz.npz"
    if npz_path.exists() and not force:
        raise FileExistsError(f"{npz_path} exists and may have been trimmed. Pass --force to replace it.")

    signals = derive(read_bag(bag_dir))
    arrays, t0 = resample(signals)
    check(signals, arrays, t0)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, **arrays)
    print(f"  Wrote {npz_path} ({len(arrays['t'])} steps, {arrays['t'][-1]:.2f} s)")
    if plot:
        plot_path = out_dir / f"{name}_summary.png"
        plot_summary(signals, arrays, t0, name, plot_path)
        print(f"  Wrote {plot_path}")
    return npz_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert raw ROS2 bags into 100 Hz NPZ bags")
    parser.add_argument("bag", type=Path, help="A ROS2 bag folder, or a folder to search for them")
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("bags"), help="Output folder. Default: bags")
    parser.add_argument("--no-plot", action="store_true", help="Skip the summary plot")
    parser.add_argument("--force", action="store_true", help="Replace NPZ files that already exist")
    args = parser.parse_args(argv)

    try:
        import rosbags  # noqa: F401
    except ImportError:
        sys.exit("Reading ROS2 bags needs the `rosbags` package. Install it with `uv sync --extra ros`.")

    try:
        bags = find_bags(args.bag)
    except FileNotFoundError as e:
        sys.exit(str(e))

    failed = []
    written: set[Path] = set()
    for bag in bags:
        print(bag)
        try:
            # --force must not let two bags of the same name in one run replace each other
            target = args.out_dir / f"{bag.resolve().name}_100Hz.npz"
            if target in written:
                raise FileExistsError(f"Another bag in this run already wrote {target}")
            written.add(convert(bag, args.out_dir, plot=not args.no_plot, force=args.force))
        except Exception as e:  # one unreadable bag must not stop the rest
            print(f"  ERROR: {e}")
            failed.append(bag)

    if failed:
        sys.exit(f"{len(failed)} of {len(bags)} bag(s) failed: {', '.join(map(str, failed))}")


if __name__ == "__main__":
    main()
