"""Show the six-tag workspace homography from ../main.py on a live camera."""

import argparse
import sys
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk


# The rows are ordered by AprilTag ID, as in main.py's full_pipeline().
TAG_CORNERS = (1, 1, 2, 3, 0, 0)
ROBOT_POINTS_CM = np.array(
    [[-14, 29], [9, 29], [37, 29], [37, -29], [9, -29], [-14, -29]],
    dtype=np.float32,
)
WORKSPACE_POINTS = np.array(
    [[0, 0], [0, 230], [0, 510], [580, 510], [580, 230], [580, 0]],
    dtype=np.float32,
)
WORKSPACE_SIZE = (580, 510)


def find_image_to_workspace(image, detector):
    """Fit H1 from the same six corners selected in main.py."""
    corners, ids, _ = detector.detectMarkers(image)
    points = {}
    if ids is not None:
        for tag_id, tag_corners in zip(ids.ravel().tolist(), corners):
            if 0 <= tag_id < len(TAG_CORNERS):
                points[tag_id] = tag_corners[0, TAG_CORNERS[tag_id]]

    missing = sorted(set(range(len(TAG_CORNERS))) - points.keys())
    if missing:
        return None, points, missing

    image_points = np.array([points[i] for i in range(len(TAG_CORNERS))], dtype=np.float32)
    image_to_workspace, _ = cv2.findHomography(image_points, WORKSPACE_POINTS)
    return image_to_workspace, points, missing


def transform_point(point, homography):
    point = np.asarray(point, dtype=np.float64).reshape(1, 1, 2)
    return cv2.perspectiveTransform(point, homography)[0, 0]


def inside_image(point, size):
    x, y = point
    width, height = size
    return 0 <= x < width and 0 <= y < height


def flip_rectified_pixel(point):
    """Convert between homography pixels and the vertically flipped display."""
    x, y = point
    return np.array((x, WORKSPACE_SIZE[1] - 1 - y))


def draw_origin(image, robot_to_image):
    center = tuple(np.rint(transform_point((0, 0), robot_to_image)).astype(int))
    cv2.drawMarker(image, center, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)


def draw_selection(image, point):
    center = tuple(np.rint(point).astype(int))
    cv2.circle(image, center, 8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.circle(image, center, 8, (0, 255, 255), 2, cv2.LINE_AA)


def show_image(label, image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    label.image = ImageTk.PhotoImage(Image.fromarray(rgb), master=label)
    label.configure(image=label.image)


def make_workspace_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())


def open_workspace_camera(camera_index):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    camera = cv2.VideoCapture(camera_index, backend)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open camera {camera_index}.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    camera.set(cv2.CAP_PROP_FPS, 30)
    # DirectShow can reset the format when changing resolution or FPS.
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    return camera


def show_stream(camera_index):
    detector = make_workspace_detector()
    workspace_to_robot, _ = cv2.findHomography(WORKSPACE_POINTS, ROBOT_POINTS_CM)
    robot_to_workspace = np.linalg.inv(workspace_to_robot)
    camera = open_workspace_camera(camera_index)
    window = None
    try:
        window = tk.Tk()
        window.title("Live workspace homography")
        tk.Label(window, text="Workspace camera").grid(row=0, column=0)
        tk.Label(window, text="Rectified workspace").grid(row=0, column=1)
        camera_view = tk.Label(window, borderwidth=0, highlightthickness=0, padx=0, pady=0)
        camera_view.grid(row=1, column=0, sticky="n")
        rectified_view = tk.Label(window, borderwidth=0, highlightthickness=0, padx=0, pady=0)
        rectified_view.grid(row=1, column=1, sticky="n")

        running = True
        image_to_workspace = workspace_to_image = None
        selected_workspace_point = None

        def stop(_event=None):
            nonlocal running
            running = False

        def select_point(event, from_camera):
            nonlocal selected_workspace_point
            if image_to_workspace is None:
                print("Click ignored while the workspace homography is unavailable.", flush=True)
                return

            clicked_pixel = np.array((event.x, event.y), dtype=np.float64)
            if from_camera:
                image_point = (clicked_pixel + 0.5) / preview_scale - 0.5
                workspace_point = transform_point(image_point, image_to_workspace)
            else:
                workspace_point = flip_rectified_pixel(clicked_pixel)
                image_point = transform_point(workspace_point, workspace_to_image)

            if not (inside_image(workspace_point, WORKSPACE_SIZE)
                    and inside_image(image_point, image_size)):
                print("Click ignored because the point is outside the shared workspace.", flush=True)
                return

            selected_workspace_point = workspace_point
            x, y = transform_point(workspace_point, workspace_to_robot)
            rectified_x, rectified_y = flip_rectified_pixel(workspace_point)
            print(
                f"Camera px ({image_point[0]:.1f}, {image_point[1]:.1f}) | "
                f"Rectified px ({rectified_x:.1f}, {rectified_y:.1f}) | "
                f"Robot XY cm ({x:.2f}, {y:.2f})",
                flush=True,
            )

        window.protocol("WM_DELETE_WINDOW", stop)
        window.bind("<Escape>", stop)
        window.bind("q", stop)
        camera_view.bind("<Button-1>", lambda event: select_point(event, from_camera=True))
        rectified_view.bind("<Button-1>", lambda event: select_point(event, from_camera=False))

        while running:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError(f"Could not read a frame from camera {camera_index}.")

            # Match full_pipeline(): rotate 180 degrees and leave lens distortion unchanged.
            image = cv2.rotate(frame, cv2.ROTATE_180)
            image_to_workspace, points, missing = find_image_to_workspace(image, detector)
            if image_to_workspace is not None:
                workspace_to_image = np.linalg.inv(image_to_workspace)
                rectified = cv2.warpPerspective(image, image_to_workspace, WORKSPACE_SIZE)
                draw_origin(rectified, robot_to_workspace)
                draw_origin(image, workspace_to_image @ robot_to_workspace)
            else:
                rectified = np.zeros((WORKSPACE_SIZE[1], WORKSPACE_SIZE[0], 3), dtype=np.uint8)
                status = (
                    "Waiting for tags " + ", ".join(map(str, missing))
                    if missing else "Could not compute homography"
                )
                cv2.putText(rectified, status, (16, 36), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 1, cv2.LINE_AA)

            for tag_id, (x, y) in points.items():
                center = (round(x), round(y))
                cv2.circle(image, center, 5, (0, 0, 255), -1)
                cv2.putText(image, str(tag_id), (center[0] + 8, center[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

            # Scale only the preview, after computing H1 in full-resolution pixels.
            image_size = (image.shape[1], image.shape[0])
            preview_size = (800, round(image_size[1] * 800 / image_size[0]))
            preview_scale = np.array(preview_size) / image_size
            preview = cv2.resize(image, preview_size, interpolation=cv2.INTER_AREA)
            if image_to_workspace is not None and selected_workspace_point is not None:
                image_point = transform_point(selected_workspace_point, workspace_to_image)
                if inside_image(image_point, image_size):
                    draw_selection(preview, (image_point + 0.5) * preview_scale - 0.5)
                    draw_selection(rectified, selected_workspace_point)
            if image_to_workspace is not None:
                rectified = cv2.flip(rectified, 0)
            show_image(camera_view, preview)
            show_image(rectified_view, rectified)
            window.update()
    finally:
        camera.release()
        if window is not None:
            window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    args = parser.parse_args()
    try:
        show_stream(args.camera)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, cv2.error, tk.TclError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
