"""Tests for gymkhana_sysid.bag_to_npz, on small ROS2 bags with known motion.

The car circles at constant body-frame velocity, starting at a heading just below pi so
that the recorded yaw wraps. Needs the `ros` extra; skipped without it.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rosbags")

from rosbags.rosbag2 import StoragePlugin, Writer

from gymkhana_sysid.bag_to_npz import (
    _TOPICS,
    CMD_TOPIC,
    CORE_TOPIC,
    ODOM_TOPIC,
    POSE_TOPIC,
    SPEED_TO_ERPM_GAIN,
    TWIST_TOPIC,
    check,
    convert,
    derive,
    find_bags,
    humble_typestore,
    main,
    read_bag,
    resample,
    yaw_from_quat,
)
from gymkhana_sysid.dataset import load_dataset

T0_NS = 1_780_000_000 * 10**9  # an epoch time, as in real bags
DURATION_S = 5.0
VX, VY, YAW_RATE, YAW0 = 2.0, 0.3, 0.8, 3.0
WHEEL_SPEED = 2.2
RATES = {CMD_TOPIC: 40, POSE_TOPIC: 120, TWIST_TOPIC: 120, CORE_TOPIC: 50, ODOM_TOPIC: 50}


def _yaw(t):
    return YAW0 + YAW_RATE * t


def _speed_command(t):
    return 1.0 if t < 2.5 else 3.0


def _message(store, topic, t):
    T = store.types
    header = T["std_msgs/msg/Header"](stamp=T["builtin_interfaces/msg/Time"](sec=0, nanosec=0), frame_id="")
    vector = T["geometry_msgs/msg/Vector3"]
    twist_type = T["geometry_msgs/msg/Twist"]
    yaw = _yaw(t)
    pose = T["geometry_msgs/msg/Pose"](
        position=T["geometry_msgs/msg/Point"](x=t, y=2 * t, z=0.0),
        orientation=T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=np.sin(yaw / 2), w=np.cos(yaw / 2)),
    )
    if topic == CMD_TOPIC:
        drive = T["ackermann_msgs/msg/AckermannDrive"](
            steering_angle=0.25, steering_angle_velocity=0.0, speed=_speed_command(t), acceleration=0.0, jerk=0.0
        )
        return T["ackermann_msgs/msg/AckermannDriveStamped"](header=header, drive=drive)
    if topic == POSE_TOPIC:
        return T["geometry_msgs/msg/PoseStamped"](header=header, pose=pose)
    if topic == TWIST_TOPIC:
        world = vector(x=VX * np.cos(yaw) - VY * np.sin(yaw), y=VX * np.sin(yaw) + VY * np.cos(yaw), z=0.0)
        twist = twist_type(linear=world, angular=vector(x=0.0, y=0.0, z=YAW_RATE))
        return T["geometry_msgs/msg/TwistStamped"](header=header, twist=twist)
    if topic == CORE_TOPIC:
        state_type = T["vesc_msgs/msg/VescState"]
        ints = {"displacement", "distance_traveled", "fault_code", "controller_id"}
        names = [f for f in state_type.__dataclass_fields__ if not f.startswith("FAULT_") and f != "__msgtype__"]
        # Every other field is nonzero, so reading the wrong one gives a wrong speed.
        fields = {f: 7 if f in ints else 7.0 for f in names}
        fields["speed"] = WHEEL_SPEED * SPEED_TO_ERPM_GAIN
        return T["vesc_msgs/msg/VescStateStamped"](header=header, state=state_type(**fields))
    twist = twist_type(linear=vector(x=VX, y=0.0, z=0.0), angular=vector(x=0.0, y=0.0, z=0.0))
    return T["nav_msgs/msg/Odometry"](
        header=header,
        child_frame_id="",
        pose=T["geometry_msgs/msg/PoseWithCovariance"](pose=pose, covariance=np.zeros(36)),
        twist=T["geometry_msgs/msg/TwistWithCovariance"](twist=twist, covariance=np.zeros(36)),
    )


def write_bag(path, *, skip=(), start=None, drop=None, nan_at=None, storage=StoragePlugin.SQLITE3):
    """Write a bag. ``start`` delays a topic; ``drop`` removes one between two times.

    ``nan_at`` makes the first pose and twist at or after that time NaN.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    store = humble_typestore()
    with Writer(path, version=9, storage_plugin=storage) as writer:
        for topic, rate in RATES.items():
            if topic in skip:
                continue
            msgtype = _TOPICS[topic][0]
            connection = writer.add_connection(topic, msgtype, typestore=store)
            for i in range(int(DURATION_S * rate) + 1):
                t = i / rate
                if t < (start or {}).get(topic, 0.0):
                    continue
                if drop and topic == drop[0] and drop[1] < t < drop[2]:
                    continue
                msg = _message(store, topic, t)
                if nan_at is not None and nan_at <= t < nan_at + 1 / rate:
                    if topic == POSE_TOPIC:
                        msg.pose.orientation.z = np.nan
                    elif topic == TWIST_TOPIC:
                        msg.twist.linear.x = np.nan
                data = store.serialize_cdr(msg, msgtype)
                writer.write(connection, T0_NS + round(t * 1e9), data)
    return path


def _convert_arrays(bag):
    return resample(derive(read_bag(bag)))


def test_signals_match_known_motion(tmp_path):
    arrays, _ = _convert_arrays(write_bag(tmp_path / "bag"))
    t = arrays["t"]

    assert t[0] == 0.0
    np.testing.assert_allclose(np.diff(t), 0.01, atol=1e-6)
    assert t[-1] == pytest.approx(DURATION_S, abs=0.011)
    assert {len(a) for a in arrays.values()} == {len(t)}

    np.testing.assert_allclose(arrays["vicon_body_vx"], VX, atol=1e-3)
    np.testing.assert_allclose(arrays["vicon_body_vy"], VY, atol=1e-3)
    np.testing.assert_allclose(arrays["vicon_r"], YAW_RATE)
    np.testing.assert_allclose(arrays["vicon_x"], t, atol=1e-5)
    np.testing.assert_allclose(arrays["vicon_y"], 2 * t, atol=1e-5)
    # Passes pi at t = 0.18 s, so this also checks the unwrapping.
    np.testing.assert_allclose(arrays["vicon_yaw"], _yaw(t), atol=1e-5)
    np.testing.assert_allclose(arrays["rs_core_speed"], WHEEL_SPEED)
    np.testing.assert_allclose(arrays["cmd_steer"], 0.25)
    np.testing.assert_allclose(arrays["rs_odom_vx"], VX)


def test_commands_are_held_not_interpolated(tmp_path):
    arrays, _ = _convert_arrays(write_bag(tmp_path / "bag"))
    assert set(arrays["cmd_speed"]) == {1.0, 3.0}
    switch = arrays["t"][np.argmax(arrays["cmd_speed"] == 3.0)]
    assert switch == pytest.approx(2.5, abs=0.011)


def test_yaw_from_tilted_quaternion():
    """Roll and pitch must not leak into yaw."""
    roll, pitch, yaw = 0.1, -0.2, 2.5
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    q = SimpleNamespace(
        w=cr * cp * cy + sr * sp * sy,
        x=sr * cp * cy - cr * sp * sy,
        y=cr * sp * cy + sr * cp * sy,
        z=cr * cp * sy - sr * sp * cy,
    )
    assert yaw_from_quat(q) == pytest.approx(yaw)


def test_mcap_matches_sqlite(tmp_path):
    a, _ = _convert_arrays(write_bag(tmp_path / "sqlite"))
    b, _ = _convert_arrays(write_bag(tmp_path / "mcap", storage=StoragePlugin.MCAP))
    assert a.keys() == b.keys()
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])


def test_bag_without_message_definitions(tmp_path):
    """Humble .db3 bags do not store them."""
    expected, _ = _convert_arrays(write_bag(tmp_path / "with"))
    bag = write_bag(tmp_path / "without")
    (db,) = bag.glob("*.db3")
    conn = sqlite3.connect(db)
    conn.execute("DELETE FROM message_definitions")
    conn.commit()
    conn.close()

    arrays, _ = _convert_arrays(bag)
    np.testing.assert_array_equal(arrays["rs_core_speed"], expected["rs_core_speed"])
    np.testing.assert_array_equal(arrays["cmd_speed"], expected["cmd_speed"])


def test_late_vesc_shortens_the_window(tmp_path):
    arrays, t0 = _convert_arrays(write_bag(tmp_path / "bag", start={CORE_TOPIC: 1.0}))
    assert t0 == pytest.approx(T0_NS * 1e-9 + 1.0)
    assert arrays["t"][-1] == pytest.approx(DURATION_S - 1.0, abs=0.011)


@pytest.mark.parametrize("topic", [CMD_TOPIC, POSE_TOPIC, TWIST_TOPIC, CORE_TOPIC])
def test_missing_required_topic(tmp_path, topic):
    with pytest.raises(ValueError, match=topic):
        convert(write_bag(tmp_path / "bag", skip=[topic]), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_odom_is_optional(tmp_path):
    arrays, _ = _convert_arrays(write_bag(tmp_path / "bag", skip=[ODOM_TOPIC]))
    assert not any(name.startswith("rs_odom") for name in arrays)


def test_check_reports_mocap_dropout(tmp_path):
    clean = derive(read_bag(write_bag(tmp_path / "clean")))
    assert check(clean, *resample(clean)) == []

    gappy = derive(read_bag(write_bag(tmp_path / "gappy", drop=(POSE_TOPIC, 1.0, 1.5))))
    (warning,) = check(gappy, *resample(gappy))
    assert POSE_TOPIC in warning and "gap at t = 1.00" in warning


@pytest.mark.parametrize("late, drop", [(1.2, (1.0, 1.5)), (None, (4.0, 4.9))])
def test_check_reports_dropout_across_the_window_edge(tmp_path, late, drop):
    """The gap starts before the output does, or ends after it."""
    start = {CMD_TOPIC: late} if late else None
    bag = write_bag(tmp_path / "bag", start=start, drop=(POSE_TOPIC, *drop))
    signals = derive(read_bag(bag))
    if not late:  # commands stop inside the gap
        cmd = signals[CMD_TOPIC]
        keep = cmd["t"] - T0_NS * 1e-9 < 4.5
        signals[CMD_TOPIC] = {name: column[keep] for name, column in cmd.items()}
    warnings = check(signals, *resample(signals))
    assert any(POSE_TOPIC in w and "gap at" in w for w in warnings)


def test_check_reports_mocap_speed_spike(tmp_path):
    signals = derive(read_bag(write_bag(tmp_path / "bag")))
    twist = signals[TWIST_TOPIC]
    twist["body_vx"][np.abs(twist["t"] - T0_NS * 1e-9 - 2.0) < 0.02] = 60.0
    (warning,) = check(signals, *resample(signals))
    assert "spikes to 60.0 m/s" in warning


def test_nan_messages_are_dropped(tmp_path, capsys):
    arrays, _ = _convert_arrays(write_bag(tmp_path / "bag", nan_at=2.0))
    out = capsys.readouterr().out
    assert f"dropped 1 {POSE_TOPIC}" in out and f"dropped 1 {TWIST_TOPIC}" in out
    np.testing.assert_allclose(arrays["vicon_yaw"], _yaw(arrays["t"]), atol=1e-5)
    np.testing.assert_allclose(arrays["vicon_body_vx"], VX, atol=1e-3)


def test_late_odom_is_nan_before_it_starts(tmp_path):
    arrays, _ = _convert_arrays(write_bag(tmp_path / "bag", start={ODOM_TOPIC: 2.0}))
    before = arrays["t"] < 1.99
    assert np.isnan(arrays["rs_odom_x"][before]).all()
    assert np.isfinite(arrays["rs_odom_x"][arrays["t"] > 2.01]).all()


def test_output_loads_in_the_pipeline(tmp_path):
    npz = convert(write_bag(tmp_path / "run1"), tmp_path / "out")
    assert npz == tmp_path / "out" / "run1_100Hz.npz"
    assert (tmp_path / "out" / "run1_summary.png").stat().st_size > 0
    assert load_dataset(str(npz)).windows


def test_batch_continues_past_a_bad_bag(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    write_bag(raw / "a_bad", skip=[CORE_TOPIC])
    write_bag(raw / "nested" / "b_good")
    with pytest.raises(SystemExit) as e:
        main([str(raw), "-o", str(out), "--no-plot"])
    assert "1 of 2" in e.value.code and "a_bad" in e.value.code  # a string code exits with status 1
    assert [p.name for p in out.iterdir()] == ["b_good_100Hz.npz"]


def test_existing_output_needs_force(tmp_path):
    out = tmp_path / "out"
    args = [str(write_bag(tmp_path / "run1")), "-o", str(out), "--no-plot"]
    main(args)
    npz = out / "run1_100Hz.npz"
    npz.write_bytes(b"trimmed")
    with pytest.raises(SystemExit):
        main(args)
    assert npz.read_bytes() == b"trimmed"
    main([*args, "--force"])
    assert npz.read_bytes() != b"trimmed"


def test_same_name_in_one_run_is_refused_even_with_force(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    write_bag(raw / "s1" / "run")
    write_bag(raw / "s2" / "run")
    with pytest.raises(SystemExit, match="1 of 2"):
        main([str(raw), "-o", str(out), "--no-plot", "--force"])


def test_missing_metadata_suggests_reindex(tmp_path, capsys):
    bag = write_bag(tmp_path / "bag")
    (bag / "metadata.yaml").unlink()
    with pytest.raises(FileNotFoundError):
        find_bags(tmp_path)
    assert "ros2 bag reindex" in capsys.readouterr().out
