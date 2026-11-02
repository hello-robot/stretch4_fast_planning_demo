"""Tests for get_points' sweeps (recent_points.py): cropping, base motion, self-filter, occlusion."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import stretch_obstacle_grid as og  # noqa: E402
from grid_setup import planar_pose  # noqa: E402
from recent_points import RecentSweeps, box_samples, occluded_fraction  # noqa: E402

# A LiDAR 1.4 m up, facing ahead (its frame = base_footprint's, raised).
MOUNT = np.eye(4)
MOUNT[2, 3] = 1.4


def lidar_points(base_points, mount=MOUNT):
    """base_footprint points (n, 3) as seen in the LiDAR's frame."""
    inv = np.linalg.inv(mount)
    return (np.asarray(base_points, float) @ inv[:3, :3].T + inv[:3, 3]).astype(np.float32)


def test_points_in_the_box_in_base_footprint():
    sweeps = RecentSweeps(["a"])
    inside = [[0.8, -0.1, 0.03], [0.82, -0.12, 0.05]]
    outside = [[0.3, 0.0, 0.5], [0.8, -0.1, 0.4]]
    sweeps.add("a", 10.0, lidar_points(inside + outside), np.eye(4), None)
    xyz, lidar, age = sweeps.points((0.7, -0.2, 0.0), (0.9, 0.0, 0.2), 0.3, {"a": MOUNT}, np.eye(4))
    assert np.allclose(np.sort(xyz, axis=0), np.sort(np.array(inside), axis=0), atol=1e-5)
    assert list(lidar) == [0, 0] and np.all(age == 0)


def test_older_sweeps_follow_the_base_and_the_duration_limits_them():
    sweeps = RecentSweeps(["a", "b"], keep=1.0)
    thing = np.array([[1.0, 0.0, 0.05]])  # in odom
    # At t=10 the base is at the origin; at t=10.2 it has driven 0.1 m ahead.
    sweeps.add("a", 10.0, lidar_points(thing), np.eye(4), None)
    moved = planar_pose(0.1, 0.0, 0.0)
    sweeps.add("b", 10.2, lidar_points(thing - [[0.1, 0, 0]]), moved, None)
    mounts = {"a": MOUNT, "b": MOUNT}
    xyz, lidar, age = sweeps.points((0.8, -0.1, 0.0), (1.0, 0.1, 0.2), 0.3, mounts, moved)
    assert len(xyz) == 2 and np.allclose(xyz, [[0.9, 0.0, 0.05]] * 2, atol=1e-5)  # both where it is now
    assert sorted(age.round(3)) == [0.0, 0.2] and sorted(lidar) == [0, 1]
    xyz, _, _ = sweeps.points((0.8, -0.1, 0.0), (1.0, 0.1, 0.2), 0.1, mounts, moved)
    assert len(xyz) == 1  # only the newest sweep
    sweeps.add("a", 11.5, lidar_points(thing), np.eye(4), None)
    assert len(sweeps.sweeps["a"]) == 1  # older than keep: gone


def test_robot_returns_are_dropped_and_max_points_subsamples():
    sweeps = RecentSweeps(["a"])
    pts = np.column_stack([np.linspace(0.5, 0.9, 41), np.zeros(41), np.full(41, 0.1)])
    sweeps.add("a", 1.0, lidar_points(pts), np.eye(4), "moving")
    is_robot = lambda p, moving: (p[:, 0] < 0.6) & (moving == "moving")  # noqa: E731
    xyz, _, _ = sweeps.points((0.0, -1, 0), (1.0, 1, 1), 0.3, {"a": MOUNT}, np.eye(4), is_robot)
    assert xyz[:, 0].min() >= 0.6 - 1e-6 and len(xyz) == 31
    xyz, _, _ = sweeps.points((0.0, -1, 0), (1.0, 1, 1), 0.3, {"a": MOUNT}, np.eye(4), None, max_points=5)
    assert len(xyz) == 5 and xyz[0, 0] == np.float32(0.5) and xyz[-1, 0] == np.float32(0.9)


def test_an_arm_between_the_lidar_and_the_box_hides_it():
    box_low, box_high = (0.75, -0.2, 0.0), (0.85, -0.05, 0.06)
    samples = box_samples(box_low, box_high)
    assert samples.shape == (15, 3)
    origin = MOUNT[:3, 3]
    # A box the size of the arm, halfway along the line from the LiDAR to the thing.
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = (origin + np.mean([box_low, box_high], axis=0)) / 2
    arm = og.SelfModel([og.SelfShape.box(pose, np.array([0.15, 0.15, 0.05], np.float32))])
    assert occluded_fraction(origin, samples, [arm]) > 0.9
    pose[:3, 3] = (0.2, 0.6, 1.0)  # off to the side
    clear = og.SelfModel([og.SelfShape.box(pose, np.array([0.15, 0.15, 0.05], np.float32))])
    assert occluded_fraction(origin, samples, [clear]) == 0.0
