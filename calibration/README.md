# Camera calibration samples

Each checkerboard capture is stored as a matching pair in `checkerboard_samples/`:

- `sample_<timestamp>.png`: lossless raw camera image, without drawn corners.
- `sample_<timestamp>.npz`: the `corners` array, shape `(48, 1, 2)`, in image pixels.

Keep both files together and retain their matching names. Calibration reads image
sizes from the PNGs and corner observations from the NPZs; it does not redetect
corners. New captures use this format automatically.

```bash
python capture_checkerboard.py
python calibrate_camera.py --input-dir checkerboard_samples --output calibration.yaml
```

To convert older NPZ files that embed both `frame` and `corners`:

```bash
python split_samples.py --input-dir checkerboard_samples
```

The converter checks that PNG pixels and NPZ corners exactly match the originals
before replacing each archive. Existing pairs are validated and skipped. A
conflicting PNG is never overwritten.

The parameter sweep also uses the paired format and requires SciPy in addition
to NumPy and OpenCV (including the ArUco module):

```bash
python -m pip install scipy
OPENBLAS_NUM_THREADS=1 python sweep_calibration.py
python summarize_sweep.py
```
