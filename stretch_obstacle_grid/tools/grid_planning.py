"""The obstacle grid as the motion planner sees it (no ROS).

GridObstacles is the planner's `obstacles` hook (stretch_motion_planning.planner): whether a
straight-line motion is clear of the grid's obstacles, and how long a path would take. It
checks motion exactly as the obstacle monitor checks the trajectory server's plans: the
planner's configurations, cut into steps at the planner's check resolution, posed as the
robot's planning body, through MotionCheck.

- Blocked: a step sweeps an obstacle (occupied or static voxel). Only obstacles are hard
  constraints, except that motion starting against one may withdraw from it, slowly
  (MotionCheck's escape steps; Elaine, 2026-10-23).
- Time: each step takes at least its nominal time (the slowest joint's change at that joint's
  top speed) and at least MotionCheck's minimum for it: contact speed through unsafe space
  (unknown, contaminated shadow), slower near obstacles. So a path through unknown space is
  allowed but costs what it would take, and clean shadow (the arm's own, below it) costs
  nothing extra (Elaine, 2026-10-23: the arm must still be able to move down).

Configurations are planner order (base rotation relative to base_footprint now, lift, arm,
wrist yaw, pitch, roll), as the monitor's check_motion uses.

Off the robot, the planner plans against a snapshot of the monitor's grid (its get_grid
service): encode_snapshot / decode_snapshot carry the three layers the checks use (obstacles,
the moving ones, unsafe space), cropped to the voxels within reach (crop_voxels), about 35 KB
compressed; a grid made with no LiDARs takes them with set_labels.
"""

import math
import time
import zlib

import numpy as np

import stretch_obstacle_grid as og
from grid_setup import HELD_SHAPES, FastPlanningBody, step_braking

# describe_blocked counts the obstacle voxels with centers this close to a blocked shape (m), to
# tell a stray voxel from a surface.
NEAR_VOXELS = 0.03
LABEL_NAMES = {int(og.OCCUPIED): "occupied", int(og.STATIC): "static"}


def box_distance(shape, points):
    """Distance (m) from each point (n, 3; base_footprint) to a box og.SelfShape, 0 inside it.
    (The planning body's shapes are all boxes.)"""
    pose = np.asarray(shape.pose, dtype=float)
    local = (np.asarray(points, dtype=float) - pose[:3, 3]) @ pose[:3, :3]
    return np.linalg.norm(np.maximum(np.abs(local) - np.asarray(shape.dims, dtype=float), 0.0), axis=1)


class GridObstacles:
    def __init__(self, grid, robot, resolution, max_velocity, limits=None, age=0.0, theta_slack=0.0, coarse=4.0,
                 margin=0.0):
        """grid: an og.ObstacleGrid with current labels and tables; robot: grid_setup.RobotShapes
        with the fingers set as they'll be (posed here through a FastPlanningBody, so not shared
        with another thread); resolution, max_velocity: per joint,
        planner order. age (s) and theta_slack (rad) as for MotionCheck.check. coarse: how many
        times the resolution motion_clear tries first (see there). margin (m): how close planned
        motion may come to an obstacle (paths right at check()'s blocked threshold go blocked
        with the least change in the grid); motion starting within it is held to the threshold
        only, so the robot can get out of a tight spot."""
        self.grid = grid
        self.robot = robot
        self.pose = FastPlanningBody(robot)
        self.resolution = np.asarray(resolution, dtype=float)
        self.max_velocity = np.asarray(max_velocity, dtype=float)
        self.checker = og.MotionCheck(limits or og.MotionLimits())
        self.age = age
        self.theta_slack = theta_slack
        self.coarse = coarse
        self.margin = margin
        self._bodies = {}  # posed planning bodies by configuration (RRT reuses its nodes)
        self._centers = None  # the grid's voxel centers, for describe_blocked
        self.stats = {"edges": 0, "steps": 0, "pose_s": 0.0, "check_s": 0.0}

    def _body(self, q):
        key = tuple(np.round(q, 6))
        body = self._bodies.get(key)
        if body is None:
            body = self._bodies[key] = self.pose(q)
        return body

    def samples(self, a, b, scale=1.0):
        """Configurations from a to b, at most scale times the check resolution apart."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        n = max(1, math.ceil(np.max(np.abs(b - a) / (scale * self.resolution))))
        return [a + (b - a) * (k / n) for k in range(n + 1)]

    def steps(self, a, b):
        """MotionCheck's StepLimits along the straight line from a to b, and the samples."""
        qs = self.samples(a, b)
        t0 = time.perf_counter()
        bodies = [self._body(q) for q in qs]
        t1 = time.perf_counter()
        steps = self.checker.check(self.grid, bodies, self.age, self.theta_slack, step_braking(qs))
        t2 = time.perf_counter()
        self.stats["edges"] += 1
        self.stats["steps"] += len(steps)
        self.stats["pose_s"] += t1 - t0
        self.stats["check_s"] += t2 - t1
        return steps, qs

    def motion_clear(self, a, b):
        """True if the straight line from a to b sweeps no obstacle (MotionCheck.first_blocked:
        check()'s blocked test alone, stopping at the first blocked step; withdrawing from one a
        touches is allowed). Most of the time goes to posing the robot at every sample, so it's
        checked at `coarse` times the resolution first (about 4 cm steps): MotionCheck bounds
        each step's whole sweep, larger for larger steps, so clear there is clear; only a coarse
        block is checked again at the resolution. (Coarse steps are too long to count as
        withdrawing, so that's left to the fine check.)"""
        margin = self.margin if self.margin > 0.0 and not self.blocked_at(a, self.margin) else 0.0
        return self._clear(a, b, self.coarse, margin) or (self.coarse > 1.0 and self._clear(a, b, 1.0, margin))

    def _clear(self, a, b, scale, margin=0.0):
        qs = self.samples(a, b, scale)
        t0 = time.perf_counter()
        bodies = [self._body(q) for q in qs]
        t1 = time.perf_counter()
        blocked = self.checker.first_blocked(self.grid, bodies, self.theta_slack, margin)
        self.stats["edges"] += 1
        self.stats["steps"] += len(qs) - 1
        self.stats["pose_s"] += t1 - t0
        self.stats["check_s"] += time.perf_counter() - t1
        return blocked < 0

    def blocked_at(self, q, margin=0.0):
        """True if configuration q is already as close to an obstacle as a step's blocked, or
        within margin."""
        return self.checker.blocked_at(self.grid, self._body(q), self.theta_slack, margin)

    def describe_blocked(self, q, margin=0.0, most=3):
        """What makes blocked_at(q, margin) true, for a planner's refusal (2026-11-19: goals
        refused as touching, and no way to tell what touched what). Each body shape blocked on
        its own (MotionCheck cuts every shape into pieces of its own, so these are exactly the
        shapes behind the block), nearest first, with its nearest obstacle voxel (center in
        base_footprint, label) and how far that center is outside the shape. The check counts
        every voxel its padded bounds overlap, so a shape can be blocked with that center a few
        cm out. Up to `most` shapes. Slower than blocked_at (it scans every obstacle voxel), so
        only for a q already found blocked."""
        if self._centers is None:
            self._centers = self.grid.grid.centers()
        labels = self.grid.labels()
        voxels = np.flatnonzero(np.isin(labels, OBSTACLE_LABELS))
        if len(voxels) == 0:
            return "the grid has no obstacle voxels"
        centers = self._centers[voxels]
        found = []  # (distance, name, voxel, voxels within NEAR_VOXELS)
        for name, shape in zip(self.robot.shape_names(), self._body(q).shapes()):
            if name in HELD_SHAPES and (self.robot.held is None or HELD_SHAPES.index(name) >= len(self.robot.held)):
                continue  # a copy of the gripper box
            if not self.checker.blocked_at(self.grid, og.SelfModel([shape]), self.theta_slack, margin):
                continue
            distance = box_distance(shape, centers)
            k = int(np.argmin(distance))
            found.append((distance[k], name, voxels[k], int(np.sum(distance <= NEAR_VOXELS))))
        if not found:
            return "no single shape is blocked on its own"
        found.sort(key=lambda f: f[0])
        parts = []
        for distance, name, voxel, near in found[:most]:
            x, y, z = self._centers[voxel]
            label = LABEL_NAMES[int(labels[voxel])]
            where = "inside it" if distance <= 0.0 else f"{100.0 * distance:.0f} cm outside it"
            parts.append(f"{name} at a voxel ({x:.2f}, {y:+.2f}, {z:.2f}) [{label}], {where} "
                         f"({near} obstacle voxels within {100.0 * NEAR_VOXELS:.0f} cm)")
        if len(found) > most:
            parts.append(f"and {', '.join(f[1] for f in found[most:])}")
        return "; ".join(parts)

    def path_time(self, path):
        """Predicted execution time (s) of a path of waypoints: per step, the larger of its
        nominal time and MotionCheck's minimum. Infinite if any step is blocked."""
        total = 0.0
        for a, b in zip(path[:-1], path[1:]):
            steps, qs = self.steps(a, b)
            for step, q0, q1 in zip(steps, qs[:-1], qs[1:]):
                if step.blocked:
                    return math.inf
                nominal = float(np.max(np.abs(q1 - q0) / self.max_velocity))
                total += max(nominal, step.min_duration)
        return total


# --- Grid snapshots ---------------------------------------------------------------------------

OBSTACLE_LABELS = (int(og.OCCUPIED), int(og.STATIC))
UNSAFE_LABELS = (int(og.UNKNOWN), int(og.CONTAMINATED_SHADOW))


def crop_voxels(grid, r_max):
    """How many of the grid's voxels (an og.CylindricalGrid; they're ordered by radial bin
    first) lie in radial bins starting within r_max of the axis."""
    config = grid.config
    first_outside = int(np.clip(np.ceil((r_max - config.r_min) / config.cell), 0, grid.radial_bins))
    return grid.size if first_outside >= grid.radial_bins else int(grid.index(first_outside, 0, 0))


def encode_snapshot(labels, voxels):
    """The first `voxels` labels as zlib-compressed bit layers: obstacles, moving obstacles,
    unsafe space."""
    labels = np.asarray(labels)[:voxels]
    layers = (np.isin(labels, OBSTACLE_LABELS), labels == int(og.OCCUPIED), np.isin(labels, UNSAFE_LABELS))
    return zlib.compress(b"".join(np.packbits(layer).tobytes() for layer in layers), 1)


def decode_snapshot(data, voxels, size):
    """Labels for a whole grid of `size` voxels from encode_snapshot's bytes: occupied, static,
    unknown (for all unsafe space) or free; voxels past the crop unknown."""
    bits = np.unpackbits(np.frombuffer(zlib.decompress(data), dtype=np.uint8))
    stride = (voxels + 7) // 8 * 8
    obstacle, moving, unsafe = (bits[k * stride:k * stride + voxels].astype(bool) for k in range(3))
    labels = np.full(size, int(og.UNKNOWN), dtype=np.uint8)
    head = np.full(voxels, int(og.FREE), dtype=np.uint8)
    head[unsafe] = int(og.UNKNOWN)
    head[obstacle] = int(og.STATIC)
    head[moving] = int(og.OCCUPIED)
    labels[:voxels] = head
    return labels

