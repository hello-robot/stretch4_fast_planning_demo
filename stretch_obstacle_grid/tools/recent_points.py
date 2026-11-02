"""The LiDARs' recent sweeps, kept for get_points (obstacle_monitor_node.py): the points in a
box, in base_footprint as it is now, without the robot's own returns, and how much of the box
the robot hides from each LiDAR. For measuring things off the robot (the raw clouds don't
stream over the wifi; a box around one object is a few KB).

Elaine, 2026-11-02: the wrist camera's stereo depth is unusable up close (the floor came out
as wavy sheets, a roll of tape as an arch above it), so pick_up measures the object from the
LiDAR points instead, with the arm out of the head's view of it.
"""

import collections
import threading

import numpy as np


class RecentSweeps:
    """Each LiDAR's sweeps of the last `keep` s: (stamp, LiDAR-frame xyz, base_footprint in
    odom then, the robot's moving parts then). The xyz arrays are kept as given (no copy)."""

    def __init__(self, lidars, keep=2.0):
        self.lidars = list(lidars)
        self.keep = keep
        self.sweeps = {name: collections.deque() for name in self.lidars}
        self.lock = threading.Lock()

    def add(self, lidar, stamp, xyz, world_from_base, moving):
        with self.lock:
            sweeps = self.sweeps[lidar]
            sweeps.append((stamp, xyz, np.asarray(world_from_base, np.float64), moving))
            while sweeps and stamp - sweeps[0][0] > self.keep:
                sweeps.popleft()

    def newest(self):
        with self.lock:
            stamps = [s[-1][0] for s in self.sweeps.values() if s]
        return max(stamps) if stamps else None

    def points(self, low, high, duration, mounts, world_from_base_now, is_robot=None, max_points=0):
        """The points within the box (low, high: xyz in base_footprint now) from each LiDAR's
        sweeps of the last `duration` s before the newest one. mounts: LiDAR -> 4x4
        base_footprint from that LiDAR's frame. is_robot(points, moving) -> bool mask of the
        robot's own returns (dropped), or None to keep them. Returns (xyz (n, 3) float32,
        LiDAR index (n,) uint8, age (n,) float32 s before the newest sweep)."""
        low, high = np.asarray(low, float), np.asarray(high, float)
        with self.lock:
            sweeps = {name: list(s) for name, s in self.sweeps.items()}
        stamps = [s[-1][0] for s in sweeps.values() if s]
        if not stamps:
            return np.zeros((0, 3), np.float32), np.zeros(0, np.uint8), np.zeros(0, np.float32)
        newest = max(stamps)
        now_from_world = np.linalg.inv(np.asarray(world_from_base_now, np.float64))
        corners = np.array([[x, y, z, 1.0] for x in (low[0], high[0]) for y in (low[1], high[1])
                            for z in (low[2], high[2])])
        out_xyz, out_lidar, out_age = [], [], []
        for index, name in enumerate(self.lidars):
            for stamp, xyz, world_from_base, moving in sweeps[name]:
                if newest - stamp > duration + 1e-6:
                    continue
                now_from_lidar = now_from_world @ world_from_base @ mounts[name]
                # The box's bounding box in the LiDAR's frame first (cheap), then exactly.
                lidar_from_now = np.linalg.inv(now_from_lidar)
                c = (corners @ lidar_from_now.T)[:, :3]
                rough = np.all((xyz >= c.min(axis=0)) & (xyz <= c.max(axis=0)), axis=1)
                if not rough.any():
                    continue
                p = xyz[rough].astype(np.float64) @ now_from_lidar[:3, :3].T + now_from_lidar[:3, 3]
                inside = np.all((p >= low) & (p <= high), axis=1)
                p = p[inside]
                if is_robot is not None and len(p):
                    p = p[~is_robot(p, moving)]
                out_xyz.append(p.astype(np.float32))
                out_lidar.append(np.full(len(p), index, np.uint8))
                out_age.append(np.full(len(p), newest - stamp, np.float32))
        xyz = np.concatenate(out_xyz) if out_xyz else np.zeros((0, 3), np.float32)
        lidar = np.concatenate(out_lidar) if out_lidar else np.zeros(0, np.uint8)
        age = np.concatenate(out_age) if out_age else np.zeros(0, np.float32)
        if max_points and len(xyz) > max_points:
            keep = np.linspace(0, len(xyz) - 1, max_points).round().astype(int)
            xyz, lidar, age = xyz[keep], lidar[keep], age[keep]
        return xyz, lidar, age


def box_samples(low, high):
    """The box's center, 8 corners and 6 face centers (15 x 3)."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    mid = (low + high) / 2
    points = [mid]
    points += [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    for axis in range(3):
        for end in (low, high):
            p = mid.copy()
            p[axis] = end[axis]
            points.append(p)
    return np.asarray(points)


def occluded_fraction(origin, samples, models, padding=0.0, end_margin=0.02):
    """The fraction of `samples` hidden from `origin` (a LiDAR's position) by the robot: the
    line to the sample enters one of `models` (og.SelfModel) more than end_margin before it."""
    origin = np.asarray(origin, np.float32)
    hidden = 0
    for p in np.asarray(samples, np.float32):
        d = p - origin
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            continue
        direction = (d / length).astype(np.float32)
        nearest = min(m.ray_distance(origin, direction, padding) for m in models)
        hidden += nearest < length - end_margin
    return hidden / len(samples)
