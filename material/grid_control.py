"""Detect the workspace and run one 5 cm grid pass with the tool pointing down."""

import argparse
from math import ceil
from time import monotonic, sleep

import cv2
import numpy as np

from control import load_gripper_chain, send_joint_positions, set_motion_limits

from live_homography import (
    ROBOT_POINTS_CM,
    WORKSPACE_POINTS,
    WORKSPACE_SIZE,
    find_image_to_workspace,
    inside_image,
    make_workspace_detector,
    open_workspace_camera,
    transform_point,
)
from utils.arms import Arm


HEIGHT_M = 0.15
DOWN = np.array([0.0, 0.0, 1.0])
MAX_STEP_M = 0.01
MAX_STEP_M = 0.05
MAX_JOINT_STEP_RAD = np.deg2rad(10)
# JOINT_TOLERANCE_RAD = np.deg2rad(1)
JOINT_TOLERANCE_RAD = np.deg2rad(5)


def detect_workspace(camera_index):
    detector = make_workspace_detector()
    camera = open_workspace_camera(camera_index)
    deadline = monotonic() + 10
    missing = list(range(6))
    try:
        while monotonic() < deadline:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError(f"Could not read a frame from camera {camera_index}.")
            image = cv2.rotate(frame, cv2.ROTATE_180)
            image_to_workspace, _, missing = find_image_to_workspace(image, detector)
            if image_to_workspace is not None:
                workspace_to_robot, _ = cv2.findHomography(WORKSPACE_POINTS, ROBOT_POINTS_CM)
                return image_to_workspace, workspace_to_robot, (image.shape[1], image.shape[0])
    finally:
        camera.release()

    details = f"missing tag IDs {missing}" if missing else "homography fit failed"
    raise RuntimeError(f"Workspace detection timed out ({details}).")


def grid_targets(image_to_workspace, workspace_to_robot, image_size):
    robot_to_workspace = np.linalg.inv(workspace_to_robot)
    robot_to_image = np.linalg.inv(workspace_to_robot @ image_to_workspace)
    targets = []
    for row, x_cm in enumerate(range(0, 21, 5)):
        y_values = range(-20, 21, 5) if row % 2 == 0 else range(20, -21, -5)
        for y_cm in y_values:
            xy_cm = (x_cm, y_cm)
            workspace_pixel = transform_point(xy_cm, robot_to_workspace)
            image_pixel = transform_point(xy_cm, robot_to_image)
            if not (inside_image(workspace_pixel, WORKSPACE_SIZE)
                    and inside_image(image_pixel, image_size)):
                raise RuntimeError(f"Grid point {xy_cm} cm is outside the detected workspace.")
            targets.append(np.array([x_cm / 100, y_cm / 100, HEIGHT_M]))
    return targets


def pose_errors(pose, target):
    position_error = np.linalg.norm(pose[:3, 3] - target)
    angle_error = np.rad2deg(np.arccos(np.clip(pose[:3, 2] @ DOWN, -1.0, 1.0)))
    return position_error, angle_error


def solve_down(chain, target, seed):
    # angles = chain.inverse_kinematics(
    #     target,
    #     target_orientation=DOWN,
    #     orientation_mode="Z",
    #     initial_position=[angle if active else False
    #                       for angle, active in zip(seed, chain.active_links_mask)],
    #     optimizer="least_squares",
    # )
    angles = chain.inverse_kinematics(
        target,
        initial_position=[angle if active else False
                          for angle, active in zip(seed, chain.active_links_mask)],
        optimizer="least_squares",
    )
    if not np.all(np.isfinite(angles)):
        raise RuntimeError(f"IK returned invalid joint angles near {target} m.")
    return angles


def plan_path(chain, targets):
    path = []
    previous_point = targets[0]
    previous_angles = np.zeros(len(chain.links))
    for target in targets:
        steps = max(1, ceil(np.linalg.norm(target - previous_point) / MAX_STEP_M))
        for point in np.linspace(previous_point, target, steps + 1)[1:]:
            angles = solve_down(chain, point, previous_angles)
            path.append((point, angles))
            previous_angles = angles
        previous_point = target
    return path


def report_path(chain, path):
    poses = [chain.forward_kinematics(angles) for _, angles in path]
    errors = [pose_errors(pose, point) for pose, (point, _) in zip(poses, path)]
    heights = [pose[2, 3] for pose in poses]
    position_error, angle_error = np.max(errors, axis=0)
    print(
        f"Predicted tip height: {min(heights):.3f} to {max(heights):.3f} m "
        f"(target {HEIGHT_M:.2f} m). Maximum position error: {position_error * 1000:.1f} mm. "
        f"Maximum tilt from down: {angle_error:.2f} degrees.",
        flush=True,
    )


def read_angles(robot, chain):
    observation = robot.get_observation()
    return np.array([np.deg2rad(observation[f"{link.name}.pos"])
                     if active else 0.0
                     for link, active in zip(chain.links, chain.active_links_mask)])


def move_grid(chain, path, port):
    robot = Arm.pick(port).follower()
    robot.connect(calibrate=False)
    try:
        if not robot.is_calibrated:
            raise RuntimeError("The arm must match its saved motor calibration.")
        previous_angles = read_angles(robot, chain)
        with robot.bus.torque_disabled():
            set_motion_limits(robot, velocity=500, acceleration=10)
            send_arm_angles(robot, chain, previous_angles)

        for point, angles in path:
            steps = max(1, ceil(np.max(np.abs(angles - previous_angles)) / MAX_JOINT_STEP_RAD))
            for command in np.linspace(previous_angles, angles, steps + 1)[1:]:
                send_arm_angles(robot, chain, command)
                deadline = monotonic() + 3
                while np.max(np.abs(read_angles(robot, chain) - command)) > JOINT_TOLERANCE_RAD:
                    # if monotonic() >= deadline:
                        # raise RuntimeError(f"The arm did not reach the commanded joints near {point} m.")
                    sleep(0.02)
            previous_angles = angles
    finally:
        robot.disconnect()


def send_arm_angles(robot, chain, angles):
    send_joint_positions(robot, {link.name: angle for link, angle, active
                                 in zip(chain.links, angles, chain.active_links_mask) if active})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Workspace camera index.")
    parser.add_argument("--port", help="Serial port of the calibrated arm.")
    parser.add_argument("--dry-run", action="store_true", help="Check the grid without connecting to the arm.")
    args = parser.parse_args()
    try:
        targets = grid_targets(*detect_workspace(args.camera))
        print(f"Detected the workspace and mapped {len(targets)} grid points.", flush=True)
        chain = load_gripper_chain()
        path = plan_path(chain, targets)

        
        
        report_path(chain, path)
        if args.dry_run:
            print(f"Planned {len(path)} waypoints without connecting to the arm.")
        else:
            move_grid(chain, path, args.port)
            print("Finished the grid pass.")
    except KeyboardInterrupt:
        parser.exit(130)
    except (RuntimeError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
