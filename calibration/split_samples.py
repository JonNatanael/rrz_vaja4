"""Convert embedded-frame samples to matching PNG images and corner-only NPZs."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import cv2
import numpy as np

from calibrate_camera import load_sample
from capture_checkerboard import save_sample


def split_samples(sample_dir):
    paths = sorted(sample_dir.glob('sample_*.npz'))
    converted = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            if 'frame' not in archive:
                load_sample(path)  # Already converted: require a valid image pair.
                continue
            if set(archive.files) != {'frame', 'corners'}:
                raise ValueError(f'{path} has unexpected arrays; refusing to discard them.')
            frame = archive['frame']
            corners = archive['corners']
        image_path = path.with_suffix('.png')
        if image_path.exists():
            existing = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if existing is None or not np.array_equal(existing, frame):
                raise ValueError(f'{image_path} already exists with different pixels.')
        with TemporaryDirectory(dir=sample_dir) as temp_dir:
            staged = Path(temp_dir) / path.name
            save_sample(staged, frame, corners)
            decoded = cv2.imread(str(staged.with_suffix('.png')), cv2.IMREAD_UNCHANGED)
            with np.load(staged, allow_pickle=False) as archive:
                if not np.array_equal(decoded, frame) or not np.array_equal(archive['corners'], corners):
                    raise ValueError(f'Lossless conversion verification failed for {path}.')
            load_sample(staged)
            # Keep the original archive intact until both new files are verified.
            staged.with_suffix('.png').replace(image_path)
            staged.replace(path)
        converted += 1
    print(f'Converted {converted} samples; verified {len(paths)} PNG/NPZ pairs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path('checkerboard_samples'))
    args = parser.parse_args()
    try:
        split_samples(args.input_dir)
    except (BadZipFile, KeyError, OSError, ValueError, cv2.error) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
