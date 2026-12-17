"""Sweep calibration models and evaluate fixed printed-grid tracks in capture1.

Run: OPENBLAS_NUM_THREADS=1 python sweep_calibration.py
Outputs never replace the existing calibration files. See parameter_sweep/REPORT.md.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from calibrate_camera import load_sample, save_calibration, select_views

DEST = np.array([[0, 0], [0, 230], [0, 510], [580, 510], [580, 230], [580, 0]], np.float64) * 2
SIZE = (1160, 1020)


def transform(points, H):
    return cv2.perspectiveTransform(np.asarray(points, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def rotate_points(points, size):
    return np.array(size) - 1 - np.asarray(points)


def markers(image):
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(cv2.rotate(image, cv2.ROTATE_180))
    found = {int(i): c[0][[1, 1, 2, 3, 0, 0][int(i)]] for c, i in zip(corners, ids.ravel()) if i < 6}
    if set(found) != set(range(6)):
        raise ValueError('Need all six workspace markers')
    return np.array([found[i] for i in range(6)], np.float64)


def grid_tracks(rectified, H, size, output):
    """Detect once, then use identical source pixels to evaluate every model."""
    gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY).astype(float)
    groups = []
    overlay = rectified.copy()
    for axis in (0, 1):
        # Nine major printed lines per direction; avoid the robot and tag areas.
        for index, position in enumerate(range(180, 981, 100)):
            samples = []
            for along in range(195 if axis == 0 else 135, 971 if axis == 0 else 1031, 6):
                if axis == 1 and position == 180 and 410 < along < 750:
                    continue
                coords = np.arange(position - 15, position + 16)
                if axis == 0:
                    profile = gray[along-2:along+3, coords].mean(axis=0)
                else:
                    profile = gray[coords, along-2:along+3].mean(axis=1)
                ridge = gaussian_filter1d(profile, 4) - gaussian_filter1d(profile, .6)
                peak = int(np.argmax(ridge[2:-2])) + 2
                if ridge[peak] < 1.4 or peak in (2, 28):
                    continue
                delta = .5 * (ridge[peak-1] - ridge[peak+1]) / (ridge[peak-1] - 2*ridge[peak] + ridge[peak+1])
                normal = coords[peak] + np.clip(delta, -.5, .5)
                samples.append([normal, along] if axis == 0 else [along, normal])
            pts = np.array(samples)
            # Remove crossings/blemishes using a smooth track only at extraction time.
            for _ in range(3):
                poly = np.polyfit(pts[:, 1-axis], pts[:, axis], 3)
                residual = pts[:, axis] - np.polyval(poly, pts[:, 1-axis])
                pts = pts[np.abs(residual) < 1.5]
            if len(pts) < 35:
                raise ValueError(f'Too few grid observations: {axis}, {position}')
            for pt in pts:
                cv2.circle(overlay, tuple(np.rint(pt).astype(int)), 2, (0, 0, 255), -1)
            source = rotate_points(transform(pts, np.linalg.inv(H)), size)
            groups.append((axis, index, source))
    cv2.imwrite(str(output / 'grid_measurements.png'), overlay)
    np.savez(output / 'grid_measurements.npz', **{f'axis{a}_line{i}': p for a, i, p in groups})
    return groups


def corrected(points, K, D):
    src = np.asarray(points, np.float64).reshape(-1, 1, 2)
    if hasattr(cv2, 'undistortPointsIter'):
        return cv2.undistortPointsIter(src, K, D, None, K, (3, 100, 1e-10)).reshape(-1, 2)
    return cv2.undistortPoints(src, K, D, R=None, P=K, criteria=(3, 100, 1e-10)).reshape(-1, 2)


def evaluate(K, D, raw_tags, groups, size):
    def undistort(p):
        return p if K is None else corrected(p, K, D)
    tags = rotate_points(undistort(rotate_points(raw_tags, size)), size)
    H, _ = cv2.findHomography(tags, DEST, 0)
    straight, regular = [], []
    axis_errors = []
    for axis in (0, 1):
        observations, labels = [], []
        for a, i, points in groups:
            if a != axis:
                continue
            pts = transform(rotate_points(undistort(points), size), H)
            centered = pts - pts.mean(axis=0)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            straight.extend((centered @ vt[-1]).tolist())
            observations.extend(pts[:, axis].tolist())
            labels.extend([i] * len(pts))
        X = np.column_stack([np.ones(len(labels)), labels])
        obs = np.array(observations)
        errors = obs - X @ np.linalg.lstsq(X, obs, rcond=None)[0]
        regular.extend(errors.tolist())
        axis_errors.append(float(np.sqrt(np.mean(errors**2))))
    return H, {'grid_rms_px': float(np.sqrt(np.mean(np.square(regular)))), 'straightness_rms_px': float(np.sqrt(np.mean(np.square(straight)))), 'vertical_grid_rms_px': axis_errors[0], 'horizontal_grid_rms_px': axis_errors[1], 'tag_rms_px': float(np.sqrt(np.mean(np.sum((transform(tags, H)-DEST)**2, axis=1))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'parameter_sweep')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    image = cv2.imread(str(root.parent / 'images/capture1.png'))
    size = image.shape[1], image.shape[0]
    points = []
    files = sorted((root / 'checkerboard_samples').glob('sample_*.npz'))
    for path in files:
        corners, sample_size = load_sample(path)
        if sample_size != size:
            raise ValueError('Sample/image size mismatch')
        points.append(corners)
    obj = np.zeros((48, 3), np.float32)
    obj[:, :2] = np.mgrid[:8, :6].T.reshape(-1, 2)
    raw_tags = markers(image)
    H0, _ = cv2.findHomography(raw_tags, DEST)
    baseline = cv2.warpPerspective(cv2.rotate(image, cv2.ROTATE_180), H0, SIZE)
    groups = grid_tracks(baseline, H0, size, output)
    H0, metrics = evaluate(None, None, raw_tags, groups, size)
    baseline = cv2.warpPerspective(cv2.rotate(image, cv2.ROTATE_180), H0, SIZE)
    cv2.imwrite(str(output / '00_uncorrected_rectified.png'), baseline)
    results = [dict(name='00_uncorrected', status='baseline', **metrics)]
    initial = cv2.initCameraMatrix2D([obj]*len(points), points, size, 1)
    initial[0, 0] = initial[1, 1] = 780
    initial[0, 2], initial[1, 2] = (size[0]-1)/2, (size[1]-1)/2
    models = {
        'radial1': cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3,
        'radial2': cv2.CALIB_FIX_K3,
        'radial3': 0,
        'rational': cv2.CALIB_RATIONAL_MODEL,
        'rational_fix_k3': cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_FIX_K3,
        'thin_prism': cv2.CALIB_THIN_PRISM_MODEL,
        'tilted': cv2.CALIB_TILTED_MODEL,
    }
    constraints = {'free': 0, 'center': cv2.CALIB_FIX_PRINCIPAL_POINT, 'square': cv2.CALIB_FIX_ASPECT_RATIO, 'center_square': cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO}
    for count in (0, 60):
        selected = select_views(points, count)
        for model, model_flags in models.items():
            for tangent in ('tangent', 'zero_tangent'):
                for constraint, constraint_flags in constraints.items():
                    name = f'{len(results):03d}_{model}_{tangent}_{constraint}_n{len(selected)}'
                    folder = output / name
                    folder.mkdir(exist_ok=True)
                    flags = model_flags | constraint_flags | cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_USE_LU
                    if tangent == 'zero_tangent':
                        flags |= cv2.CALIB_ZERO_TANGENT_DIST
                    row = dict(name=name, model=model, tangent=tangent, constraint=constraint, views=len(selected), flags=flags)
                    try:
                        rms, K, D, _, _ = cv2.calibrateCamera([obj]*len(selected), selected, size, initial.copy(), None, flags=flags, criteria=(3, 150, 1e-10))
                        save_calibration(folder / 'calibration.yaml', K, D, size, rms)
                        mx, my = cv2.initUndistortRectifyMap(K, D, None, K, size, cv2.CV_32FC1)
                        undistorted = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
                        cv2.imwrite(str(folder / 'undistorted.png'), undistorted)
                        H, metrics = evaluate(K, D, raw_tags, groups, size)
                        rectified = cv2.warpPerspective(cv2.rotate(undistorted, cv2.ROTATE_180), H, SIZE)
                        cv2.imwrite(str(folder / 'rectified.png'), rectified)
                        # Reject folds/singular extrapolation anywhere in the saved sensor view.
                        dx_x = np.gradient(mx[::12, ::12], axis=1) / 12
                        dx_y = np.gradient(mx[::12, ::12], axis=0) / 12
                        dy_x = np.gradient(my[::12, ::12], axis=1) / 12
                        dy_y = np.gradient(my[::12, ::12], axis=0) / 12
                        det = dx_x*dy_y - dx_y*dy_x
                        stable = np.isfinite(det).all() and det.min() > .02 and det.max() < 50
                        row.update(status='ok' if stable else 'rejected_map_fold', calibration_rms_px=float(rms), **metrics)
                        np.savez(folder / 'parameters.npz', camera_matrix=K, dist_coeffs=D, homography=H, image_size=size, flags=flags)
                        (folder / 'metrics.json').write_text(json.dumps(row, indent=2)+'\n')
                    except (cv2.error, ValueError, np.linalg.LinAlgError) as error:
                        row.update(status='failed', error=str(error))
                    results.append(row)
                    print(name, row['status'], 'grid', round(row.get('grid_rms_px', float('nan')), 4), flush=True)
                    (output / 'results.json').write_text(json.dumps(results, indent=2)+'\n')
    keys = list(dict.fromkeys(k for row in results for k in row))
    with (output / 'results.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader(); writer.writerows(results)
    ranked = sorted([r for r in results if r['status'] == 'ok'], key=lambda r:r['grid_rms_px'])
    (output / 'ranking.json').write_text(json.dumps(ranked, indent=2)+'\n')
    print('BEST', json.dumps(ranked[:5], indent=2))


if __name__ == '__main__':
    main()
