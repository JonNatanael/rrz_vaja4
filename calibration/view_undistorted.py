"""View a live camera stream. Press d to toggle lens correction or s to save an undistorted frame."""

import argparse
from pathlib import Path
from time import time_ns

import cv2
import numpy as np


WINDOW_NAME = "Camera stream"
OUTPUT_DIR = Path("undistorted_images")
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

def load_calibration(path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as calibration:
            camera_matrix = calibration["camera_matrix"]
            dist_coeffs = calibration["dist_coeffs"]
            image_size = tuple(int(dimension) for dimension in calibration["image_size"])
    else:
        storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        try:
            if not storage.isOpened():
                raise OSError(f"Could not open calibration file {path}.")
            camera_matrix = storage.getNode("camera_matrix").mat()
            dist_coeffs = storage.getNode("dist_coeffs").mat()
            image_size = (int(storage.getNode("image_width").real()),
                          int(storage.getNode("image_height").real()))
        finally:
            storage.release()

    if camera_matrix is None or dist_coeffs is None:
        raise ValueError("Calibration file is missing the camera matrix or distortion coefficients.")
    if len(image_size) != 2 or min(image_size) <= 0:
        raise ValueError("Calibration file has an invalid image size.")
    return camera_matrix, dist_coeffs, image_size


def show_stream(camera_index, calibration_path):
    camera_matrix, dist_coeffs, image_size = load_calibration(calibration_path)
    width, height = image_size
    camera = cv2.VideoCapture(camera_index)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    size = (1920,1080)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index}.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        map_x, map_y = cv2.initUndistortRectifyMap(
            camera_matrix, dist_coeffs, None, camera_matrix, image_size, cv2.CV_16SC2
        )
        undistort = True
        print("Showing the undistorted stream. Press d to toggle, s to save, or q or Esc to quit.")
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Could not read a frame from the camera.")
            if frame.shape[:2] != (height, width):
                raise RuntimeError(f"Camera returned {frame.shape[1]}x{frame.shape[0]}. "
                                   f"Calibration requires {width}x{height}.")

            preview = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR) if undistort else frame
            cv2.imshow(WINDOW_NAME, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("d"):
                undistort = not undistort
                print("Showing the undistorted stream." if undistort else "Showing the original stream.")
            elif key == ord("s"):
                image = preview if undistort else cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
                OUTPUT_DIR.mkdir(exist_ok=True)
                path = OUTPUT_DIR / f"{time_ns()}.png"
                if not cv2.imwrite(str(path), image):
                    raise OSError(f"Could not save image to {path}.")
                print(f"Saved {path}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    parser.add_argument("--calibration", type=Path, default=Path("calibration.yaml"),
                        help="OpenCV YAML or legacy NPZ calibration file (default: calibration.yaml).")
    args = parser.parse_args()
    try:
        show_stream(args.camera, args.calibration)
    except (KeyError, OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
