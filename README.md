# RRZ – Vaja 4

Python examples for detecting AprilTag markers, mapping a camera image onto a
robot workspace using homographies, and converting image points to robot
coordinates.

## Setup

Use Python 3 and install the dependencies:

```bash
python -m pip install numpy matplotlib opencv-contrib-python
```

## Usage

Run from this directory so the relative image and calibration paths resolve:

```bash
python main.py
```

By default, this runs the `real_units()` visualization. Other examples in
`main.py` demonstrate marker detection, workspace rectification, and grid mapping.

## Files

- `main.py`: workspace mapping and visualization examples.
- `workspace_utils.py`: marker detection, homography, and calibration helpers.
- `old.py`: earlier example code.
- `calibration.yaml`: camera calibration parameters.
- `calibration/`: calibration images and related data.
- `images/`: example workspace images.

The examples use image paths, marker layouts, and homography values specific to
the supplied setup; adapt these for a different camera or workspace.
