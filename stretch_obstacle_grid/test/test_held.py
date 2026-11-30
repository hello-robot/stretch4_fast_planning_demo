"""The held object (grid_setup.HELD_TOPIC, moveit_msgs/AttachedCollisionObject): up to two boxes,
rigid (grasp_center_link) or hanging (grasp_center_level), as shapes of the robot."""

import os
import sys

import numpy as np
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from shape_msgs.msg import SolidPrimitive

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from grid_setup import (HELD_LEVEL_FRAME, HELD_SHAPES, FastPlanningBody, RobotShapes,  # noqa: E402
                        held_boxes)


def attached(boxes, frame="grasp_center_link", operation=CollisionObject.ADD):
    """An AttachedCollisionObject of boxes [(center, size)]."""
    msg = AttachedCollisionObject(link_name="grasp_center_link", touch_links=["gripper_finger_left_link"])
    msg.object.header.frame_id = frame
    msg.object.id = "held"
    msg.object.operation = operation
    for center, size in boxes:
        msg.object.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(map(float, size))))
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, center)
        pose.orientation.w = 1.0
        msg.object.primitive_poses.append(pose)
    return msg


def test_reading_the_message():
    assert held_boxes(None) is None
    assert held_boxes(attached([])) is None
    assert held_boxes(attached([((0, 0, 0), (0.1, 0.1, 0.1))], operation=CollisionObject.REMOVE)) is None
    one = held_boxes(attached([((0.01, 0.0, -0.02), (0.06, 0.08, 0.1))]))
    assert len(one) == 1 and np.allclose(one[0][0], [0.01, 0.0, -0.02]) and np.allclose(one[0][1], [0.03, 0.04, 0.05])
    assert one[0][2] is False
    three = held_boxes(attached([((0, 0, 0), (0.1, 0.1, 0.1))] * 3, frame=HELD_LEVEL_FRAME))
    assert len(three) == 2 and all(level for _, _, level in three)  # at most two, level


def q_reaching():
    q = np.zeros(6)
    q[1], q[2] = 0.6, 0.3  # lift, arm
    return q


def boxes_at(robot, q):
    names = robot.shape_names()
    shapes = robot.planning_body(q).shapes()
    return [shapes[names.index(n)] for n in HELD_SHAPES], shapes[names.index("gripper_box")]


def test_unused_held_shapes_copy_the_gripper_box():
    robot = RobotShapes()
    q = q_reaching()
    (first, second), gripper = boxes_at(robot, q)
    assert np.allclose(first.pose, gripper.pose) and np.allclose(second.pose, gripper.pose)
    robot.set_held(attached([((0.0, 0.0, 0.0), (0.06, 0.08, 0.10))]))
    (first, second), gripper = boxes_at(robot, q)
    assert np.allclose(np.asarray(first.dims), [0.03, 0.04, 0.05])
    assert np.allclose(second.pose, gripper.pose)


def test_two_boxes_and_the_fast_body_agree():
    """Two held boxes, rigid and then hanging: FastPlanningBody poses them as planning_body does,
    with the base turned too (a hanging box keeps the turned base's axes)."""
    for frame in ("grasp_center_link", HELD_LEVEL_FRAME):
        robot = RobotShapes()
        robot.set_held(attached([((0.0, 0.0, -0.03), (0.06, 0.08, 0.10)), ((0.05, 0.0, -0.12), (0.04, 0.04, 0.12))],
                                frame=frame))
        fast = FastPlanningBody(robot)
        names = robot.shape_names()
        for q in (q_reaching(), np.array([0.4, 0.8, 0.1, 0.5, -0.6, 0.2])):
            slow = robot.planning_body(q).shapes()
            quick = fast(q).shapes()
            for name in HELD_SHAPES:
                k = names.index(name)
                assert np.allclose(np.asarray(quick[k].pose), np.asarray(slow[k].pose), atol=1e-4), (frame, name)
                assert np.allclose(np.asarray(quick[k].dims), np.asarray(slow[k].dims), atol=1e-5)
        (first, second), _ = boxes_at(robot, q_reaching())
        assert np.allclose(np.asarray(second.dims), [0.02, 0.02, 0.06])
        if frame == HELD_LEVEL_FRAME:
            assert np.allclose(np.asarray(first.pose)[:3, :3], np.eye(3), atol=1e-6)  # base not turned: level
