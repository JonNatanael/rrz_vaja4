"""Create the review gallery and report after running sweep_calibration.py."""
import csv
import html
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from calibrate_camera import load_sample, select_views
from sweep_calibration import DEST, SIZE, evaluate, markers


def main():
    root = Path(__file__).resolve().parent
    out = root / 'parameter_sweep'
    results = json.loads((out / 'results.json').read_text())
    ranked = json.loads((out / 'ranking.json').read_text())
    best = ranked[0]
    straight = min(ranked, key=lambda x:x['straightness_rms_px'])
    image = cv2.imread(str(root.parent / 'images/capture1.png'))
    size = image.shape[1], image.shape[0]
    tags = markers(image)
    with np.load(out / 'grid_measurements.npz') as data:
        groups = [(int(k[4]), int(k.split('line')[1]), data[k]) for k in data.files]
    existing = []
    for name, path in [('existing_yaml', root/'calibration.yaml'), ('legacy_npz', root/'calibration_data.npz')]:
        folder = out/name
        folder.mkdir(exist_ok=True)
        if path.suffix == '.npz':
            with np.load(path) as data:
                K, D, rms = data['camera_matrix'], data['dist_coeffs'], float(data['rms'])
        else:
            fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
            K, D, rms = fs.getNode('camera_matrix').mat(), fs.getNode('dist_coeffs').mat(), fs.getNode('rms').real()
            fs.release()
        corrected = cv2.undistort(image, K, D)
        H, metrics = evaluate(K, D, tags, groups, size)
        cv2.imwrite(str(folder/'undistorted.png'), corrected)
        cv2.imwrite(str(folder/'rectified.png'), cv2.warpPerspective(cv2.rotate(corrected, cv2.ROTATE_180), H, SIZE))
        np.savez(folder/'parameters.npz', camera_matrix=K, dist_coeffs=D, homography=H, image_size=size)
        row = dict(name=name, status='existing_control', calibration_rms_px=rms, **metrics)
        (folder/'metrics.json').write_text(json.dumps(row, indent=2)+'\n')
        existing.append(row)
    baseline = results[0]
    basefolder = out/'00_uncorrected'
    basefolder.mkdir(exist_ok=True)
    cv2.imwrite(str(basefolder/'undistorted.png'), image)
    shutil.copy2(out/'00_uncorrected_rectified.png', basefolder/'rectified.png')
    np.savez(basefolder/'parameters.npz', homography=cv2.findHomography(tags, DEST)[0], image_size=size)
    allrows = results+existing
    (out/'results_with_controls.json').write_text(json.dumps(allrows, indent=2)+'\n')
    keys = list(dict.fromkeys(k for row in allrows for k in row))
    with (out/'results_with_controls.csv').open('w') as f:
        writer=csv.DictWriter(f, fieldnames=keys);writer.writeheader();writer.writerows(allrows)
    files = sorted((root/'checkerboard_samples').glob('sample_*.npz'))
    points=[]
    for p in files:
        corners, _ = load_sample(p)
        points.append(corners)
    names = {id(p): f.name for p,f in zip(points,files)}
    for count in (60,200):
        selected = select_views(points,count)
        (out/f'selected_views_{count}.txt').write_text('\n'.join(names[id(p)] for p in selected)+'\n')
    for alias, row in [('best_calibrated',best),('straightest',straight)]:
        dest=out/alias;dest.mkdir(exist_ok=True)
        for name in ('undistorted.png','rectified.png','calibration.yaml','parameters.npz','metrics.json'):
            shutil.copy2(out/row['name']/name,dest/name)
    review=[baseline,existing[0],best,straight]
    canvas=np.full((2*560,2*580,3),245,np.uint8)
    for index,row in enumerate(review):
        x,y=(index%2)*580,(index//2)*560
        cv2.putText(canvas,row['name'][:57],(x+10,y+20),cv2.FONT_HERSHEY_SIMPLEX,.38,(20,20,20),1,cv2.LINE_AA)
        text=f"Grid {row['grid_rms_px']:.3f}px | line {row['straightness_rms_px']:.3f}px"
        cv2.putText(canvas,text,(x+10,y+42),cv2.FONT_HERSHEY_SIMPLEX,.45,(20,20,20),1,cv2.LINE_AA)
        canvas[y+50:y+560,x:x+580]=cv2.resize(cv2.imread(str(out/row['name']/'rectified.png')),(580,510))
    cv2.imwrite(str(out/'comparison.png'),canvas)
    body=['<!doctype html><html><meta charset="utf-8"><title>Calibration sweep</title><style>body{font:16px system-ui;margin:30px;background:#eee}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:20px}article{background:white;padding:15px}img{width:100%}h2{font-size:15px;overflow-wrap:anywhere}a{margin-right:12px}</style><h1>Calibration sweep: 112 setups</h1><p>Sorted by grid regularity error (lower is better). All metrics are in the 1160 × 1020 rectified view. Each calibration uses a fresh six-marker homography. Compare the uncorrected control carefully: correction improves straightness modestly but no setup improves the combined spacing/alignment score.</p><p><a href="REPORT.md">Detailed report</a><a href="comparison.png">Four-way comparison</a><a href="results_with_controls.csv">CSV</a></p><main>']
    for row in sorted(allrows,key=lambda r:r.get('grid_rms_px',float('inf'))):
        name=html.escape(row['name'])
        body.append(f'<article><h2>{name}</h2><p>Grid: {row["grid_rms_px"]:.3f} px; straightness: {row["straightness_rms_px"]:.3f} px; checkerboard RMS: {row.get("calibration_rms_px",float("nan")):.3f} px</p><a href="{name}/rectified.png"><img loading="lazy" src="{name}/rectified.png"></a><p><a href="{name}/undistorted.png">Full-resolution undistorted</a><a href="{name}/parameters.npz">Parameters + homography</a></p></article>')
    body.append('</main></html>');(out/'index.html').write_text('\n'.join(body))
    report=f'''# Calibration sweep for capture1.png

Evaluated **112 flag/view combinations**, using OpenCV {cv2.__version__}, the 200 saved 1920 × 1080 checkerboard captures, and their existing 8 × 6 subpixel corner observations. All 112 completed and passed the sampled distortion-map Jacobian check. Existing calibration files and parent code were left unchanged.

## Recommendation

For a calibrated result, inspect **{best['name']}** first. Its flags are:

```python
flags = (cv2.CALIB_THIN_PRISM_MODEL
         | cv2.CALIB_ZERO_TANGENT_DIST
         | cv2.CALIB_FIX_PRINCIPAL_POINT
         | cv2.CALIB_FIX_ASPECT_RATIO
         | cv2.CALIB_USE_INTRINSIC_GUESS
         | cv2.CALIB_USE_LU)  # {best['flags']}
```

This fits k1/k2/k3 and s1/s2/s3/s4, fixes p1=p2=0, fixes cx=959.5 and cy=539.5, constrains fx=fy, and uses the **60 diverse views** selected by the existing `select_views` helper. The resulting fx=fy is 797.58847 pixels. All models start from fx=fy=780 and the image center, with zero distortion. Termination: 150 iterations or epsilon 1e-10. USE_LU is a solver choice, not a distortion parameter.

- [Best calibrated rectified image](best_calibrated/rectified.png)
- [Best full-resolution undistortion](best_calibrated/undistorted.png)
- [Best calibration YAML](best_calibrated/calibration.yaml)
- [Best parameters and homography](best_calibrated/parameters.npz)
- [Four-way comparison](comparison.png)
- [Every result, sorted for review](index.html)

**For this particular image, also seriously consider skipping lens correction and applying only the fresh homography.** The original already has very straight grid lines. The best calibrated candidate improves line straightness by {100*(1-best['straightness_rms_px']/baseline['straightness_rms_px']):.1f}%, but worsens combined regularity/alignment error by {100*(best['grid_rms_px']/baseline['grid_rms_px']-1):.1f}%. Visual differences are small. The selected model is the best calibrated result by combined grid score, not a strong demonstration that correction is needed.

| Setup | Grid regularity RMS (px) | Line straightness RMS (px) | Calibration RMS (px) |
|---|---:|---:|---:|
'''
    for label,row in [('Uncorrected + fresh homography',baseline),('Existing YAML',existing[0]),('Legacy NPZ',existing[1]),('Best calibrated (#104)',best),('Simpler near-best (#079)',next(r for r in results if r['name'].startswith('079_'))),('Straightest lines (#078)',straight)]:
        report+=f"| {label} | {row['grid_rms_px']:.4f} | {row['straightness_rms_px']:.4f} | {row.get('calibration_rms_px',float('nan')):.4f} |\n"
    report+='''
The simpler alternative #079 uses k1/k2/k3, ZERO_TANGENT_DIST and FIX_ASPECT_RATIO with 60 diverse views, leaving the principal point free. Its score is very close to the thin-prism winner, so it is a useful conservative alternative. The lowest straightness error belongs to #078: k1/k2/k3, ZERO_TANGENT_DIST and FIX_PRINCIPAL_POINT with 60 views; its overall spacing/alignment is less regular. Both retain USE_INTRINSIC_GUESS and USE_LU.

## What was swept

Seven distortion models: k1 only; k1/k2; k1/k2/k3; rational; rational with k3 fixed; thin prism; tilted sensor. Each is crossed with tangential coefficients free/zero; intrinsics free/center fixed/aspect fixed/both fixed; and all 200 views/60 diverse views. This is 7 × 2 × 4 × 2 = 112 calibrations. The exact selected files are in selected_views_60.txt and selected_views_200.txt.

## Scoring and homography

1. Detect the same six AprilTag corners and use the exact ID/corner selection and physical destination coordinates in parent main.py. Preserve subpixel coordinates instead of rounding. Destination is scaled by two to 1160 × 1020 (2 px/mm).
2. In the uncorrected homography view, extract subpixel ridge tracks from nine major vertical and nine major horizontal printed lines. Exclude the robot area. Reject isolated blemishes using a cubic track fit; the cubic fit is used only to reject bad observations, not to compute scores. See grid_measurements.png and grid_measurements.npz. The identical source-image observations are used for every candidate, avoiding detection-dependent score changes.
3. Undistort source points and tag points in original camera orientation, rotate 180 degrees as in the parent, and refit the homography using all six tag corners and ordinary least squares. The image follows the same order: undistort, rotate, warp.
4. **Straightness RMS**: perpendicular distance of each track's points to its own best-fit line. Lower means less bending. **Grid regularity RMS**: fit one evenly spaced set of vertical coordinates and one of horizontal coordinates, allowing global offset and scale per axis; RMS of normal-coordinate residuals measures bending, spacing, and alignment together. Lower is better. A global projective transform is not fitted to the grid itself. **Tag RMS** is recorded separately, since fitting the tags does not guarantee a straight grid.
5. Save all full-resolution undistortions with newCameraMatrix=K, preserving 1920 × 1080 and making no alpha/cropping changes. Each rectified view is 1160 × 1020 and uses its own H. Sample the full-image remap Jacobian for folds/extreme singular behavior; no models were rejected.

## Interpretation and limits

The improvements are fractions of a rectified pixel, and the ordering is sensitive to the printed sheet, its flatness, the blur, and the tag measurements. Grid regularity allows independent x/y scale, so it does not verify absolute metric accuracy or square-cell aspect ratio. A six-tag homography is overdetermined and can trade straightness/alignment against tag consistency. The uncorrected baseline's higher tag residual does not make its grid worse.

These parameters were selected for this supplied image. It is a model-selection target, not independent validation; there is no claim of improvement on other scenes or camera focus settings. Some calibration frames are visibly motion-blurred. The 60-view diversity subset can include difficult frames and has a larger checkerboard RMS; that error was deliberately not used to select the winner.

Each setup directory contains undistorted.png, rectified.png, calibration.yaml, parameters.npz (including H), and metrics.json. Use the saved calibration together with its saved homography: the old hard-coded homography is not appropriate after changing distortion. If loading H, apply it to the 180-degree-rotated undistorted frame, then warpPerspective to (1160, 1020).

Reproduce from the calibration directory:

```bash
OPENBLAS_NUM_THREADS=1 python sweep_calibration.py
python summarize_sweep.py
```

Results: results.csv/results.json contain the 112 sweep setups and uncorrected baseline; ranking.json contains the calibrated setups ordered by grid score; results_with_controls.csv/json also include the original YAML and legacy NPZ controls.
'''
    (out/'REPORT.md').write_text(report)
    print(report[:4200])


if __name__ == '__main__':
    main()
