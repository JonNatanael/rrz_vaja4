"""Click the rectified workspace to move the arm to a 5 cm hover."""

import argparse
import tkinter as tk
from time import monotonic

import cv2
import numpy as np

from control2 import (
    POSITION_TOLERANCE_M,
    load_gripper_chain,
    read_joint_angles,
    send_joint_positions,
    set_motion_limits,
)
from live_homography import (
    ROBOT_POINTS_CM,
    WORKSPACE_POINTS,
    WORKSPACE_SIZE,
    draw_origin,
    draw_selection,
    find_image_to_workspace,
    flip_rectified_pixel,
    inside_image,
    make_workspace_detector,
    open_workspace_camera,
    show_image,
    transform_point,
)
from utils.arms import Arm


HOVER_HEIGHT_M = 0.05
MOVE_TIMEOUT_S = 5.0


def send_pose(robot, chain, angles):
    send_joint_positions(robot, {
        link.name: angle for link, angle in zip(chain.links, angles)
        if link.joint_type == "revolute"
    })


def run(camera_index, port):
    detector = make_workspace_detector()
    workspace_to_robot_m, _ = cv2.findHomography(WORKSPACE_POINTS, ROBOT_POINTS_CM / 100)
    robot_to_workspace = np.linalg.inv(workspace_to_robot_m)
    chain = load_gripper_chain()
    camera = open_workspace_camera(camera_index)
    window = robot = None
    try:
        window = tk.Tk()
        window.title("Click to hover")
        view = tk.Label(window, borderwidth=0, highlightthickness=0, padx=0, pady=0)
        view.pack()
        status = tk.StringVar(value="Waiting for workspace tags")
        tk.Label(window, textvariable=status).pack()

        running = True
        pending_click = active_target = selected_pixel = deadline = None
        image_to_workspace = None

        def stop(_event=None):
            nonlocal running
            running = False

        def queue_click(event):
            nonlocal pending_click
            if active_target is None and image_to_workspace is not None:
                pending_click = (event.x, event.y)

        window.protocol("WM_DELETE_WINDOW", stop)
        window.bind("<Escape>", stop)
        window.bind("q", stop)
        view.bind("<Button-1>", queue_click)
        activity = "Click the workspace to hover"

        while running:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError(f"Could not read from camera {camera_index}.")
            image = cv2.rotate(frame, cv2.ROTATE_180)
            new_homography, _, missing = find_image_to_workspace(image, detector)
            if new_homography is not None:
                image_to_workspace = new_homography

            if active_target is not None:
                measured_angles = read_joint_angles(robot, chain)
                tip = chain.forward_kinematics(measured_angles)[:3, 3]
                if np.linalg.norm(tip - active_target) <= POSITION_TOLERANCE_M:
                    activity = "Target reached. Click another point."
                    active_target = None
                elif monotonic() >= deadline:
                    send_pose(robot, chain, measured_angles)
                    activity = "Move timed out. Click another point."
                    active_target = None

            if pending_click is not None:
                clicked = pending_click
                pending_click = None
                if image_to_workspace is not None and inside_image(clicked, WORKSPACE_SIZE):
                    pixel = flip_rectified_pixel(clicked)
                    x, y = transform_point(pixel, workspace_to_robot_m)
                    target = np.array([x, y, HOVER_HEIGHT_M])
                    seed = (
                        read_joint_angles(robot, chain) if robot is not None
                        else np.zeros(len(chain.links))
                    )
                    angles = chain.inverse_kinematics(
                        target, optimizer="scalar",
                        initial_position=[angle if active else False
                                          for angle, active in zip(seed, chain.active_links_mask)],
                    )
                    tip = chain.forward_kinematics(angles)[:3, 3]
                    if np.all(np.isfinite(angles)) and np.linalg.norm(tip - target) <= POSITION_TOLERANCE_M:
                        if robot is None:
                            robot = Arm.pick(port).follower()
                            robot.connect(calibrate=False)
                            if not robot.is_calibrated:
                                raise RuntimeError("The arm must match its saved motor calibration.")
                            hold = read_joint_angles(robot, chain)
                            with robot.bus.torque_disabled():
                                set_motion_limits(robot, velocity=500, acceleration=10)
                                send_pose(robot, chain, hold)
                        send_pose(robot, chain, angles)
                        active_target = target
                        selected_pixel = pixel
                        deadline = monotonic() + MOVE_TIMEOUT_S
                        activity = f"Moving to ({x:.3f}, {y:.3f}, {HOVER_HEIGHT_M:.3f}) m"
                        print(activity, flush=True)
                    else:
                        activity = "Point is outside the IK reach. Click another point."

            if image_to_workspace is not None:
                rectified = cv2.warpPerspective(image, image_to_workspace, WORKSPACE_SIZE)
                draw_origin(rectified, robot_to_workspace)
                if selected_pixel is not None:
                    draw_selection(rectified, selected_pixel)
                rectified = cv2.flip(rectified, 0)
                status.set(
                    activity if new_homography is not None
                    else f"{activity} | Using last workspace fit"
                )
            else:
                rectified = np.zeros((WORKSPACE_SIZE[1], WORKSPACE_SIZE[0], 3), dtype=np.uint8)
                status.set(f"Waiting for tag IDs {missing}" if missing else "Workspace fit unavailable")
            show_image(view, rectified)
            window.update()
    finally:
        camera.release()
        if window is not None:
            window.destroy()
        if robot is not None and robot.is_connected:
            robot.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Workspace camera index.")
    parser.add_argument("--port", help="Serial port of the calibrated arm.")
    args = parser.parse_args()
    try:
        run(args.camera, args.port)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, cv2.error, tk.TclError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
