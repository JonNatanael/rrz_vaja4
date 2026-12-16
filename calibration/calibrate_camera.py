"""Calibrate camera intrinsics using saved checkerboard corner coordinates."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from capture_checkerboard import PATTERN_SIZE


def read_frame_size(sample, path):
    with sample.open("frame.npy") as frame:
        version = np.lib.format.read_magic(frame)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(frame)
        elif version in ((2, 0), (3, 0)):
            # The shape fields use ASCII in both formats.
            shape, _, _ = np.lib.format.read_array_header_2_0(frame)
        else:
            raise ValueError(f"{path} contains an unsupported frame format.")

    if len(shape) not in (2, 3) or min(shape[:2]) <= 0:
        raise ValueError(f"{path} contains an invalid frame.")
    height, width = shape[:2]
    return width, height


def select_views(image_points, max_views):
    """Keep views whose corner arrangements differ most from those already selected."""
    if max_views == 0 or len(image_points) <= max_views:
        return image_points

    views = np.stack(image_points)[:, :, 0, :]
    selected = []
    nearest_distance = np.full(len(views), np.inf)
    index = 0
    for _ in range(max_views):
        selected.append(index)
        reference = views[index]
        forward = np.sum((views - reference) ** 2, axis=(1, 2))
        reverse = np.sum((views - reference[::-1]) ** 2, axis=(1, 2))
        nearest_distance = np.minimum(nearest_distance, np.minimum(forward, reverse))
        nearest_distance[index] = -1
        index = int(np.argmax(nearest_distance))

    return [image_points[index] for index in sorted(selected)]


def save_calibration(output, camera_matrix, dist_coeffs, image_size, rms):
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        temp_path = Path(temp_dir) / "calibration.yaml"
        storage = cv2.FileStorage(str(temp_path), cv2.FILE_STORAGE_WRITE)
        try:
            if not storage.isOpened():
                raise OSError(f"Could not write calibration file {output}.")
            storage.write("camera_matrix", camera_matrix)
            storage.write("dist_coeffs", dist_coeffs)
            storage.write("image_width", image_size[0])
            storage.write("image_height", image_size[1])
            storage.write("rms", rms)
        finally:
            storage.release()
        temp_path.replace(output)


def calibrate(sample_dir, square_size, output, max_views=0):
    if output.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("Calibration output must have a .yaml or .yml extension.")

    samples = sorted(sample_dir.glob("sample_*.npz"))
    if len(samples) < 3:
        raise ValueError(f"Need at least three checkerboard views in {sample_dir}; found {len(samples)}.")

    columns, rows = PATTERN_SIZE
    object_grid = np.zeros((columns * rows, 3), dtype=np.float32)
    object_grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_size

    image_points = []
    image_size = None
    for path in samples:
        with ZipFile(path) as sample:
            sample_size = read_frame_size(sample, path)
            with sample.open("corners.npy") as corners_file:
                corners = np.asarray(np.load(corners_file, allow_pickle=False), dtype=np.float32)

        if corners.shape != (columns * rows, 1, 2) or not np.isfinite(corners).all():
            raise ValueError(f"{path} contains invalid checkerboard corners.")
        if image_size is None:
            image_size = sample_size
        elif image_size != sample_size:
            raise ValueError(f"{path} has resolution {sample_size[0]}x{sample_size[1]}. "
                             f"Expected {image_size[0]}x{image_size[1]} for all samples.")
        image_points.append(corners)

    selected_points = select_views(image_points, max_views)
    print(f"Calibrating with {len(selected_points)} of {len(image_points)} saved views...", flush=True)
    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        [object_grid] * len(selected_points), selected_points, image_size, None, None,
        flags=getattr(cv2, "CALIB_USE_LU", 0),
    )
    if not np.isfinite(rms) or not np.isfinite(camera_matrix).all() or not np.isfinite(dist_coeffs).all():
        raise ValueError("Calibration produced invalid parameters. Capture more varied checkerboard views.")

    save_calibration(output, camera_matrix, dist_coeffs, image_size, rms)
    print(f"RMS reprojection error: {rms:.3f} pixels.")
    print(f"Saved {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("checkerboard_samples"),
                        help="Sample directory (default: checkerboard_samples).")
    parser.add_argument("--output", type=Path, default=Path("calibration.yaml"),
                        help="OpenCV YAML calibration file (default: calibration.yaml).")
    parser.add_argument("--square-size", type=float, default=1.0,
                        help="Checkerboard square side length (default: 1 square unit).")
    parser.add_argument("--max-views", type=int, default=0,
                        help="Maximum number of diverse views to fit (default: 0 uses all views).")
    args = parser.parse_args()
    if not np.isfinite(args.square_size) or args.square_size <= 0:
        parser.error("--square-size must be finite and positive.")
    if args.max_views != 0 and args.max_views < 3:
        parser.error("--max-views must be 0 or at least 3.")
    try:
        calibrate(args.input_dir, args.square_size, args.output, args.max_views)
    except (BadZipFile, KeyError, OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
