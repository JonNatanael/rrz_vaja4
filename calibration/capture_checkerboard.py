"""Capture matching sample_<timestamp>.png images and corner-only .npz files."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns

import cv2
import numpy as np


PATTERN_SIZE = (8, 6)  # OpenCV expects inner-corner columns, then rows.
DETECTION_FLAGS = (
    cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
)
REFINEMENT_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
MIN_CORNER_SHIFT = 0.02  # Fraction of the image diagonal.
WINDOW_NAME = "Checkerboard capture"


def save_sample(path, frame, corners):
    """Publish the lossless image first, then its matching corner archive."""
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        image_path = Path(temp_dir) / "image.png"
        corners_path = Path(temp_dir) / "corners.npz"
        if not cv2.imwrite(str(image_path), frame):
            raise OSError(f"Could not write image {path.with_suffix('.png')}.")
        np.savez(corners_path, corners=corners)
        image_path.replace(path.with_suffix(".png"))
        corners_path.replace(path)


def is_new_view(corners, previous_corners, min_shift):
    if previous_corners is None:
        return True

    shift = np.linalg.norm(corners - previous_corners, axis=2).mean()
    # OpenCV can return the same board in the opposite corner order.
    reverse_shift = np.linalg.norm(corners - previous_corners[::-1], axis=2).mean()
    return min(shift, reverse_shift) >= min_shift


def capture_samples(camera_index, size, output_dir):
    camera = cv2.VideoCapture(camera_index)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))

    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index}.")
        if size:
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])

        output_dir.mkdir(parents=True, exist_ok=True)
        previous_corners = None
        print("Saving detected views automatically. Move or tilt the board between views.")
        print("Press q or Esc to quit.")
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Could not read a frame from the camera.")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, PATTERN_SIZE, flags=DETECTION_FLAGS)
            preview = frame
            if found:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), REFINEMENT_CRITERIA)
                height, width = gray.shape
                min_shift = MIN_CORNER_SHIFT * np.hypot(width, height)
                if is_new_view(corners, previous_corners, min_shift):
                    path = output_dir / f"sample_{time_ns()}.npz"
                    save_sample(path, frame, corners)
                    previous_corners = corners
                    print(f"Saved {path.with_suffix('.png')} and {path} ({width}x{height}).")

                preview = frame.copy()
                cv2.drawChessboardCorners(preview, PATTERN_SIZE, corners, found)

            cv2.imshow(WINDOW_NAME, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        help="Requested capture resolution in pixels (default: camera default).")
    parser.add_argument("--output-dir", type=Path, default=Path("checkerboard_samples"),
                        help="Sample directory (default: checkerboard_samples).")
    args = parser.parse_args()
    args.size = (1920,1080)
    if args.size and min(args.size) <= 0:
        parser.error("--size requires positive pixel dimensions.")
    try:
        capture_samples(args.camera, args.size, args.output_dir)
    except (OSError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
