#!/usr/bin/env python3
"""The obstacle monitor: keeps the obstacle grid up to date from the LiDARs and answers
CheckMotion requests from the trajectory server.

    ros2 run stretch_obstacle_grid obstacle_monitor_node.py [--ros-args -p publish_labels:=true]

Inputs: /lidar_points_left and /lidar_points_right (Hesai PointCloud2), /joint_states,
/wheel_odom (for telling static obstacles from moving ones while the base turns), TF for
the LiDAR mounts, and /held_object (latched moveit_msgs/AttachedCollisionObject: boxes around what the gripper holds, part
of the robot for the grid, get_points and check_motion; grid_setup.HELD_TOPIC).

Outputs:
  check_motion (stretch_motion_planning_interfaces/CheckMotion)
  get_grid (stretch_motion_planning_interfaces/GetGrid): a snapshot of the grid to plan
      against off the robot (grid_planning.py), cropped to planning_reach (1.15 m), about 35 KB
  get_points (stretch_motion_planning_interfaces/GetPoints): the LiDAR points in a box (the
      recent sweeps, in base_footprint now, without the robot's own returns) and how much of
      the box the robot hides from each LiDAR (recent_points.py); for measuring an object
      off the robot
  obstacle_grid/timing (diagnostic_msgs/DiagnosticArray, every report_period s): how long each
      step takes, from the end of a LiDAR sweep to the grid being ready, and per check
  obstacle_grid/{occupied,static,shadow,contaminated} with publish_labels, as grid_viz_node.py
      does, and obstacle_grid/robot_shapes (MarkerArray): the shapes the grid takes as the robot
      (for RViz; costs a few ms per frame)
  obstacle_grid/check_markers (MarkerArray, 10 Hz) with publish_checks: each check's path,
      what limits it and the voxels behind that, and the trajectory server's plan (from
      dynamic_trajectory_server_diagnostics/plan); see check_viz.py

Every frame from either LiDAR (each sweeps at 10 Hz, about 35 ms apart) goes into the grid as
it arrives. The labels and tables are rebuilt after every frame, or with
update_every_frame:=false once every LiDAR has sent a new frame (about half the work, but the
first LiDAR's frame waits for the second's). Each LiDAR's subscription keeps only its newest
frame, so frames that arrive while the grid is busy are dropped (and counted) rather than
queued behind it.

Parameters:
  latency (0.15): s from a check's answer to the robot starting to slow (the braking test
      measured under 0.14 s from the desktop, network included). The age of the LiDAR data
      is measured per check and added on top.
  obstacle_speed (1.5): m/s a moving obstacle is assumed to approach at.
  stale_after (0.5): s; a check fails if the oldest frame behind the grid is older than this
      (a LiDAR stopped), so the server treats everything as unknown.
  contamination_reach (0.2), static_after (3.0): see ObstacleGridParams.
  update_every_frame (true): see above.
  threads (0): OpenMP threads for the grid's parallel loops, 0 for every core. Idle threads
      sleep (OMP_WAIT_POLICY=passive), so they don't take CPU from the drivers between loops.
  publish_labels (false), report_period (5.0)
  publish_checks (true): see Outputs. fade_time (0.5): s an obstacle voxel takes to fade
      once checks stop showing it. plan_fade_time (10.0): likewise for a replaced plan.
  ring_elevations_file (""): a LiDAR calibration CSV (Elevation column, deg, one row per ring)
      to take ring elevations from instead of measuring them from the first frames. For the
      MuJoCo sim, whose upward rings return nothing in an open room:
      stretch4_mujoco/models/stretch_4/lidar_calibration.csv.
  azimuth_bins (720): range image columns per turn. The real Hesai fires 901 times a turn;
      the sim traces 250, so use 250 there (empty columns read as unseen space).
  calibration_file (""): a stretch_calibration_values.yaml with LiDAR joint origins to use
      instead of TF's mounts, for bags recorded before the robot was calibrated.
  points_keep (1.0): s of sweeps kept for get_points. points_duration (0.3): s of them a
      get_points request gets by default (3 sweeps per LiDAR). points_self_padding (0.03): m;
      get_points drops returns this close to the robot's shapes.
"""

import collections
import os
import threading
import time

# OpenMP's worker threads spin between parallel loops by default, taking CPU the LiDAR driver
# needs. Must be set before the grid module loads.
os.environ.setdefault("OMP_WAIT_POLICY", "passive")

import numpy as np
import rclpy
import tf2_ros
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from nav_msgs.msg import Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Header
from trajectory_msgs.msg import JointTrajectory
from moveit_msgs.msg import AttachedCollisionObject
from visualization_msgs.msg import Marker, MarkerArray

import check_viz
import grid_planning
import stretch_obstacle_grid as og
from grid_setup import (GRID_FRAME, HELD_TOPIC, LIDARS, RobotShapes, cloud_fields, joint_vector, load_calibration,
                        load_ring_elevations, make_grid, odom_pose, step_braking, transform_matrix)
from grid_viz_node import PUBLISHED_LABELS, xyz_cloud
from recent_points import RecentSweeps, box_samples, occluded_fraction
from stretch_motion_planning.collision_model import JOINT_NAMES
from stretch_motion_planning_interfaces.srv import CheckMotion, GetGrid, GetPoints

FRAME_DURATION = 0.1  # s per LiDAR sweep
# Only the newest frame: an old one is worth less than the time it takes.
NEWEST_FRAME_ONLY = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
DEBUG_LABELS = ("occupied", "static", "shadow", "contaminated")
ADD_FRAME_STEPS = ("bin_points", "nearest", "clusters", "classify", "veil", "empty_rays")


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class Stats:
    """Recent samples of named timings, summarized for the timing report."""

    def __init__(self):
        self.samples = collections.defaultdict(lambda: collections.deque(maxlen=500))
        self.counts = collections.Counter()
        self.lock = threading.Lock()  # added to from the cloud and service threads

    def add(self, **values):
        with self.lock:
            for name, value in values.items():
                self.samples[name].append(value)

    def count(self, name, n=1):
        with self.lock:
            self.counts[name] += n

    def summary(self):
        with self.lock:
            samples = {name: np.array(values) for name, values in self.samples.items()}
            counts = dict(self.counts)
        out = {}
        for name, values in samples.items():
            v = values * 1e3
            out[name] = f"median {np.median(v):.1f} ms, p95 {np.percentile(v, 95):.1f}, max {v.max():.1f} (n={len(v)})"
        out.update({name: str(count) for name, count in counts.items()})
        return out


class ObstacleMonitor(Node):
    def __init__(self):
        super().__init__("obstacle_monitor")
        self.reach = self.declare_parameter("contamination_reach", 0.2).value
        self.static_after = self.declare_parameter("static_after", 3.0).value
        self.threads = self.declare_parameter("threads", 0).value
        self.update_every_frame = self.declare_parameter("update_every_frame", True).value
        self.stale_after = self.declare_parameter("stale_after", 0.5).value
        self.publish_labels = self.declare_parameter("publish_labels", False).value
        self.publish_checks = self.declare_parameter("publish_checks", True).value
        self.fade_time = self.declare_parameter("fade_time", 0.5).value
        self.plan_fade_time = self.declare_parameter("plan_fade_time", 10.0).value
        self.planning_reach = self.declare_parameter("planning_reach", 1.15).value
        report_period = self.declare_parameter("report_period", 5.0).value
        calibration_file = self.declare_parameter("calibration_file", "").value
        ring_file = self.declare_parameter("ring_elevations_file", "").value
        self.ring_elevations = load_ring_elevations(ring_file) if ring_file else None
        self.azimuth_bins = self.declare_parameter("azimuth_bins", 720).value
        self.calibration = load_calibration(calibration_file) if calibration_file else {}
        self.points_duration = self.declare_parameter("points_duration", 0.3).value
        self.points_self_padding = self.declare_parameter("points_self_padding", 0.03).value
        points_keep = self.declare_parameter("points_keep", 1.0).value
        limits = og.MotionLimits()
        limits.latency = self.declare_parameter("latency", 0.15).value
        limits.obstacle_speed = self.declare_parameter("obstacle_speed", 1.5).value
        # m/s for motion that only withdraws from obstacles the robot touches (0: never allowed)
        limits.escape_speed = self.declare_parameter("escape_speed", 0.02).value
        self.checker = og.MotionCheck(limits)

        # Posing the shapes changes the model in place (the arm box stretches), so the cloud
        # thread and the check_motion thread each have their own.
        self.robot = RobotShapes()
        self.planned_robot = RobotShapes()
        self.viz_robot = RobotShapes()  # for drawing plans, on the viz thread
        self.points_robot = RobotShapes()  # for get_points, on its own thread
        self.points_static = self.points_robot.static_model()
        resolution = self.robot.config["planner"]["check_resolution"]
        self.resolution = np.array([resolution[name] for name in JOINT_NAMES])
        self.names = self.robot.shape_names()

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.topics = list(LIDARS)
        self.sweeps = RecentSweeps(self.topics, points_keep)
        self.mounts = {}  # LiDAR topic -> base_footprint from its frame, once the grid is up
        self.first_clouds = {}
        self.grid = None
        self.centers = None
        self.lock = threading.Lock()  # the grid: updates and checks take turns
        self.joint_state = None
        self.world_from_base = np.eye(4, dtype=np.float32)
        self.headings = collections.deque(maxlen=200)  # (stamp, yaw) from odometry, for theta slack
        self.last_stamp = {}
        self.pending = {}  # LiDAR topic -> sweep end of its frame added since the last update
        self.last_update = None  # sweep end of the newest frame in the last update
        self.stats = Stats()

        sensors = ReentrantCallbackGroup()
        self.create_subscription(JointState, "joint_states", self.on_joint_state, 10, callback_group=sensors)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(AttachedCollisionObject, HELD_TOPIC, self.on_held, latched, callback_group=sensors)
        self.create_subscription(Odometry, "wheel_odom", self.on_odom, 10, callback_group=sensors)
        clouds = MutuallyExclusiveCallbackGroup()
        for topic in self.topics:
            self.create_subscription(PointCloud2, topic, lambda msg, t=topic: self.on_cloud(t, msg),
                                     NEWEST_FRAME_ONLY, callback_group=clouds)
        self.create_service(CheckMotion, "check_motion", self.check_motion,
                            callback_group=MutuallyExclusiveCallbackGroup())
        self.create_service(GetGrid, "get_grid", self.get_grid, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_service(GetPoints, "get_points", self.get_points, callback_group=MutuallyExclusiveCallbackGroup())
        self.timing_pub = self.create_publisher(DiagnosticArray, "obstacle_grid/timing", 1)
        self.label_pubs = {name: self.create_publisher(PointCloud2, f"obstacle_grid/{name}", 1)
                           for name in DEBUG_LABELS} if self.publish_labels else {}
        self.shapes_pub = self.create_publisher(MarkerArray, "obstacle_grid/robot_shapes", 1) if self.publish_labels else None
        # Checks queue what to draw; the viz thread draws it (and plans) at 10 Hz, so checks
        # answer without waiting on markers.
        self.display = None  # check_viz.CheckDisplay, once the grid is up
        self.drawn_checks = collections.deque(maxlen=20)
        if self.publish_checks:
            viz = MutuallyExclusiveCallbackGroup()
            self.check_markers_pub = self.create_publisher(MarkerArray, "obstacle_grid/check_markers", 1)
            self.create_subscription(JointTrajectory, "dynamic_trajectory_server_diagnostics/plan", self.on_plan,
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                                     callback_group=viz)
            self.create_timer(0.1, self.draw_checks, callback_group=viz)
        self.static_shapes = self.robot.static_model().shapes()
        self.create_timer(report_period, self.report, callback_group=sensors)
        self.get_logger().info("Waiting for a frame from each LiDAR and their mounts in TF...")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # --- inputs ----------------------------------------------------------------------------

    def on_joint_state(self, msg):
        if "lift_joint" in msg.name:
            self.joint_state = msg

    def on_held(self, msg):
        """Something held in the gripper (or not): part of the robot for the grid and checks."""
        for robot in (self.robot, self.planned_robot, self.viz_robot, self.points_robot):
            robot.set_held(msg)
        held = self.robot.held
        self.get_logger().info("held object: " + ("none" if held is None else "; ".join(
            f"{np.round(2 * half, 3).tolist()} m box at {np.round(center, 3).tolist()}" for center, half, _ in held)
            + f" in {msg.object.header.frame_id}"))

    def on_odom(self, msg):
        self.world_from_base = odom_pose(msg).astype(np.float32)
        yaw = np.arctan2(self.world_from_base[1, 0], self.world_from_base[0, 0])
        self.headings.append((stamp_seconds(msg.header.stamp), float(yaw)))

    def heading_at(self, t):
        if not self.headings:
            return 0.0
        stamps, yaws = zip(*self.headings)
        return float(np.interp(t, stamps, np.unwrap(yaws)))

    def on_cloud(self, topic, msg):
        received = self.now()
        stamp = stamp_seconds(msg.header.stamp)
        if self.grid is None:
            self.set_up(topic, msg)
            return
        if self.joint_state is None:
            return
        previous = self.last_stamp.get(topic)
        if previous is not None and stamp - previous > 1.5 * FRAME_DURATION:
            self.stats.count(f"dropped frames {topic}", round((stamp - previous) / FRAME_DURATION) - 1)
        self.last_stamp[topic] = stamp

        start = time.perf_counter()
        xyz, ring = cloud_fields(msg)
        unpacked = time.perf_counter()
        moving, _, _ = self.robot.moving_model(self.joint_state)
        posed = time.perf_counter()
        self.sweeps.add(topic, stamp, xyz, self.world_from_base.copy(), moving)
        sweep_end = stamp + FRAME_DURATION
        self.pending[topic] = sweep_end
        relabel = (self.update_every_frame or len(self.pending) == len(self.topics) or
                   self.last_update is None or sweep_end - self.last_update > 1.5 * FRAME_DURATION)
        with self.lock:
            locked = time.perf_counter()
            self.grid.add_frame(self.topics.index(topic), xyz, ring, stamp, moving)
            if relabel:
                self.grid.update(moving, self.world_from_base)
            # update() leaves add_frame's timings alone; its own are stale unless it just ran.
            steps = {k: v for k, v in self.grid.timing().items() if relabel or k in ADD_FRAME_STEPS}
        done = self.now()
        self.stats.add(delivery=received - sweep_end, grid_update=time.perf_counter() - start,
                       update_unpack=unpacked - start, update_pose=posed - unpacked,
                       update_wait_for_check=locked - posed, **{f"update_{k}": v * 1e-3 for k, v in steps.items()})
        if relabel:
            # From the end of the oldest sweep not yet in the labels.
            self.stats.add(sweep_end_to_grid_ready=done - min(self.pending.values()))
            self.last_update = sweep_end
            self.pending.clear()
        if self.publish_labels:
            labels = self.grid.labels()
            header = Header(stamp=msg.header.stamp, frame_id=GRID_FRAME)
            for name, publisher in self.label_pubs.items():
                publisher.publish(xyz_cloud(header, self.centers[labels == int(PUBLISHED_LABELS[name])]))
            self.shapes_pub.publish(MarkerArray(markers=check_viz.shape_markers(header, self.static_shapes + moving.shapes())))

    def set_up(self, topic, msg):
        """Build the grid once there's a frame from every LiDAR and TF has their mounts."""
        self.first_clouds.setdefault(topic, [cloud_fields(msg)])
        if len(self.first_clouds) < len(self.topics):
            return
        try:
            mounts = [self.mount(LIDARS[t]) for t in self.topics]
        except tf2_ros.TransformException as e:
            self.get_logger().warn(f"No LiDAR mount in TF yet: {e}", throttle_duration_sec=2.0)
            return
        self.mounts = {t: np.asarray(m, np.float64) for t, m in zip(self.topics, mounts)}
        grid, _ = make_grid(mounts, [self.first_clouds[t] for t in self.topics], level=False,
                            contamination_reach=self.reach, log=self.get_logger().info,
                            overrides={"static_after": self.static_after, "threads": self.threads,
                                       **({"table_threads": self.threads} if self.threads else {})},
                            ring_elevations_table=self.ring_elevations, azimuth_bins=self.azimuth_bins)
        self.centers = grid.grid.centers() if self.publish_labels or self.publish_checks else None
        if self.publish_checks:
            self.display = check_viz.CheckDisplay(check_viz.mean_voxel_size(grid.grid), self.fade_time,
                                                  self.plan_fade_time)
        self.grid = grid
        self.get_logger().info(f"Grid ready ({grid.grid.size:,} voxels); serving check_motion")

    def mount(self, lidar_frame):
        """base_footprint from a LiDAR's frame: from TF, or its calibrated joint origin."""
        if lidar_frame in self.calibration:
            parent, parent_from_lidar = self.calibration[lidar_frame]
            return transform_matrix(self.tf_buffer.lookup_transform(GRID_FRAME, parent, Time()).transform) @ parent_from_lidar
        return transform_matrix(self.tf_buffer.lookup_transform(GRID_FRAME, lidar_frame, Time()).transform)

    # --- checks ------------------------------------------------------------------------------

    def check_motion(self, request, response):
        start = time.perf_counter()
        points = request.trajectory.points
        if self.grid is None or self.joint_state is None:
            response.success, response.message = False, "the grid isn't ready yet"
            return response
        if len(points) < 2:
            response.success, response.message = False, "a trajectory needs at least two points"
            return response

        # Each point as a planner configuration, filling in joints the trajectory leaves out;
        # the gripper box fits the fingers as they're open now.
        q_now = joint_vector(self.joint_state)
        self.planned_robot.set_fingers(self.joint_state)
        index = {name: i for i, name in enumerate(request.trajectory.joint_names)}
        configurations = []
        for point in points:
            q = q_now.copy()
            for j, name in enumerate(JOINT_NAMES):
                if name in index:
                    q[j] = point.positions[index[name]]
            configurations.append(q)

        # Steps of at most the planner's check resolution, each tagged with its segment, with
        # its planned start time and duration.
        samples, segment_of_step, step_starts, step_durations = [configurations[0]], [], [], []
        times = [stamp_seconds(p.time_from_start) for p in points]
        for segment, (a, b) in enumerate(zip(configurations[:-1], configurations[1:])):
            n = max(1, int(np.ceil(np.max(np.abs(b - a) / self.resolution))))
            duration = (times[segment + 1] - times[segment]) / n
            for k in range(1, n + 1):
                samples.append(a + (b - a) * (k / n))
                segment_of_step.append(segment)
                step_starts.append(times[segment] + (k - 1) * duration)
                step_durations.append(duration)
        bodies = [self.planned_robot.planning_body(q) for q in samples]
        braking = step_braking(samples)
        posed = time.perf_counter()

        with self.lock:
            oldest = self.grid.oldest_stamp()
            age = self.now() - oldest
            if age > self.stale_after:
                response.success = False
                response.message = f"the grid is {age:.2f} s old (a LiDAR may have stopped)"
                return response
            theta_slack = abs(self.heading_at(self.now()) - self.heading_at(oldest))
            steps = self.checker.check(self.grid, bodies, age, theta_slack, braking)
            checked = time.perf_counter()
            # The voxels behind a block (or unsafe space) have to come from this grid, before
            # the next update relabels it.
            drawn = self.check_to_draw(bodies, steps, step_starts, step_durations, theta_slack) \
                if self.display is not None else None
        hits_done = time.perf_counter()

        n_segments = len(points) - 1
        min_duration = np.zeros(n_segments)
        speed = np.full(n_segments, np.inf)
        shape = [""] * n_segments
        clear_occupied = np.full(n_segments, np.inf)
        clear_moving = np.full(n_segments, np.inf)
        clear_unsafe = np.full(n_segments, np.inf)
        blocked = [False] * n_segments
        unsafe = [False] * n_segments
        slowest_step = np.full(n_segments, -np.inf)
        for step, segment in zip(steps, segment_of_step):
            min_duration[segment] += step.min_duration
            clear_occupied[segment] = min(clear_occupied[segment], step.clearance_occupied)
            clear_moving[segment] = min(clear_moving[segment], step.clearance_moving)
            clear_unsafe[segment] = min(clear_unsafe[segment], step.clearance_unsafe)
            blocked[segment] |= step.blocked
            unsafe[segment] |= step.unsafe
            if step.shape >= 0 and step.min_duration > slowest_step[segment]:
                slowest_step[segment] = step.min_duration
                speed[segment] = step.speed
                shape[segment] = self.names[step.shape]

        response.success = True
        response.message = f"{len(steps)} steps, data age {age:.3f} s, theta slack {theta_slack:.4f} rad"
        response.min_duration = min_duration.tolist()
        response.limiting_speed = np.where(np.isfinite(speed), speed, 0.0).tolist()
        response.limiting_shape = shape
        response.clearance_occupied = clear_occupied.tolist()
        response.clearance_moving = clear_moving.tolist()
        response.clearance_unsafe = clear_unsafe.tolist()
        response.blocked = blocked
        response.unsafe = unsafe
        response.grid_stamp = Time(seconds=oldest).to_msg()
        response.grid_age = float(age)
        self.stats.add(check_posing=posed - start, check_grid=checked - posed,
                       check_total=time.perf_counter() - start, check_grid_age=age)
        if drawn is not None:
            self.stats.add(check_hits=hits_done - checked)
            self.drawn_checks.append(drawn)
        return response

    def get_grid(self, request, response):
        """A snapshot of the labels for a planner off the robot (grid_planning.py)."""
        if self.grid is None:
            response.success, response.message = False, "the grid isn't ready yet"
            return response
        start = time.perf_counter()
        r_max = request.r_max if request.r_max > 0.0 else self.planning_reach
        voxels = grid_planning.crop_voxels(self.grid.grid, r_max)
        with self.lock:
            labels = self.grid.labels()
            oldest = self.grid.oldest_stamp()
        config = self.grid.grid.config
        response.success = True
        response.grid_stamp = Time(seconds=oldest).to_msg()
        response.heading = self.heading_at(oldest)
        response.cell, response.grid_r_min, response.grid_r_max = config.cell, config.r_min, config.r_max
        response.z_min, response.z_max = config.z_min, config.z_max
        response.voxels = voxels
        response.layers = grid_planning.encode_snapshot(labels, voxels)
        response.message = f"{voxels} voxels, {len(response.layers)} bytes"
        self.stats.add(get_grid=time.perf_counter() - start)
        return response

    def get_points(self, request, response):
        """The LiDAR points in a box, for measuring a thing off the robot (recent_points.py)."""
        if self.grid is None or self.joint_state is None or not self.mounts:
            response.success, response.message = False, "the grid isn't ready yet"
            return response
        start = time.perf_counter()
        low = np.array([request.min.x, request.min.y, request.min.z])
        high = np.array([request.max.x, request.max.y, request.max.z])
        if np.any(high <= low):
            response.success, response.message = False, "the box is empty (max must be above min on every axis)"
            return response
        padding = self.points_self_padding

        def is_robot(points, moving):
            return np.fromiter((self.points_static.contains(p, padding) or moving.contains(p, padding)
                                for p in points.astype(np.float32)), bool, count=len(points))
        duration = request.duration if request.duration > 0.0 else self.points_duration
        xyz, lidar, age = self.sweeps.points(low, high, duration, self.mounts, self.world_from_base,
                                             None if request.keep_robot else is_robot, request.max_points)
        moving_now, _, _ = self.points_robot.moving_model(self.joint_state)
        samples = box_samples(low, high)
        response.occluded = [float(occluded_fraction(self.mounts[t][:3, 3], samples, [self.points_static, moving_now]))
                             for t in self.topics]
        newest = self.sweeps.newest()
        response.success = True
        response.stamp = Time(seconds=newest).to_msg()
        response.xyz = xyz.ravel().tolist()
        response.lidar = lidar.tolist()
        response.age = age.tolist()
        response.lidar_frames = [LIDARS[t] for t in self.topics]
        response.message = (f"{len(xyz)} points from {duration:.2f} s of sweeps; occluded "
                            + ", ".join(f"{LIDARS[t]} {o:.0%}" for t, o in zip(self.topics, response.occluded)))
        self.stats.add(get_points=time.perf_counter() - start)
        return response

    # --- check markers -----------------------------------------------------------------------

    def check_to_draw(self, bodies, steps, step_starts, step_durations, theta_slack):
        """What draw_checks needs about a check, with the voxels behind its focus (call with
        the grid locked): a blocked step's obstacle voxels, or an unsafe step's unsafe voxels
        and the obstacles within contamination reach of its contaminated ones."""
        statuses = check_viz.step_statuses(steps, step_durations)
        focus = check_viz.choose_focus(statuses, steps, step_durations)
        hits, sources = [], np.zeros(0, dtype=np.int64)
        if focus is not None and focus[1] in (check_viz.BLOCKED, check_viz.UNSAFE):
            kind = og.HitKind.OBSTACLES if focus[1] == check_viz.BLOCKED else og.HitKind.UNSAFE
            hits = self.checker.step_hits(self.grid, bodies, focus[0], kind, theta_slack)
            if kind == og.HitKind.UNSAFE:
                labels = self.grid.labels()
                voxels = np.array([h.voxel for h in hits], dtype=np.int64)
                contaminated = voxels[labels[voxels] == int(og.CONTAMINATED_SHADOW)]
                obstacles = np.flatnonzero((labels == int(og.OCCUPIED)) | (labels == int(og.STATIC)))
                found = check_viz.contamination_sources(self.centers[contaminated], self.centers[obstacles],
                                                        self.reach + self.grid.grid.config.cell)
                sources = obstacles[found]
        now = self.now()
        return dict(stamp=now, heading=self.heading_at(now), bodies=bodies, steps=steps, statuses=statuses,
                    focus=focus, starts=step_starts, hits=hits, sources=sources)

    def draw_checks(self):
        if self.display is None:
            return
        start = time.perf_counter()
        while self.drawn_checks:
            c = self.drawn_checks.popleft()
            wrist, tip = check_viz.path_points(c["bodies"], self.names)
            focus = None
            if c["focus"] is not None:
                k, status = c["focus"]
                focus = check_viz.make_focus(k, status, c["bodies"], self.names, c["steps"], c["starts"], c["hits"],
                                             self.centers, c["sources"])
            self.display.add_check(check_viz.CheckRecord(c["stamp"], c["heading"], wrist, tip, c["statuses"], focus))
        now = self.now()
        header = Header(frame_id=GRID_FRAME)  # stamp 0: the latest transform
        self.check_markers_pub.publish(MarkerArray(markers=self.display.markers(header, now, self.heading_at(now))))
        self.stats.add(check_markers=time.perf_counter() - start)

    def on_plan(self, msg):
        """Draw the trajectory server's plan: its points as planner configurations, filling in
        joints it leaves out from the joint state now; base rotation from its stamp's heading."""
        if self.display is None or self.joint_state is None or not msg.points:
            return
        q_now = joint_vector(self.joint_state)
        self.viz_robot.set_fingers(self.joint_state)
        index = {name: i for i, name in enumerate(msg.joint_names)}
        bodies = []
        for point in msg.points:
            q = q_now.copy()
            q[0] = 0.0  # base rotation is relative to the heading at the stamp
            for j, name in enumerate(JOINT_NAMES):
                if name in index:
                    q[j] = point.positions[index[name]]
            bodies.append(self.viz_robot.planning_body(q))
        wrist, tip = check_viz.path_points(bodies, self.names)
        heading = self.heading_at(stamp_seconds(msg.header.stamp))
        self.display.add_plan(check_viz.PlanRecord(heading, wrist, tip, bodies[-1].shapes()), self.now())

    # --- reporting ----------------------------------------------------------------------------

    def report(self):
        summary = self.stats.summary()
        if not summary:
            return
        status = DiagnosticStatus(name="obstacle_grid timing", level=DiagnosticStatus.OK,
                                  values=[KeyValue(key=k, value=v) for k, v in summary.items()])
        self.timing_pub.publish(DiagnosticArray(header=Header(stamp=self.get_clock().now().to_msg()), status=[status]))
        self.get_logger().info("Timing: " + "; ".join(f"{k}: {v}" for k, v in summary.items()))


def main():
    rclpy.init()
    node = ObstacleMonitor()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
