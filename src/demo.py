"""Offline synthetic fixtures for engineering tests; NOT The Met paintings."""
import csv
import io
from pathlib import Path

import cv2
import numpy as np

from .utils import write_png, atomic_bytes


def create_demo(project):
    project = Path(project)
    if (project / 'data').exists():
        raise FileExistsError('Demo needs a fresh directory; it never replaces user data')
    for i, split in enumerate(('train', 'validation', 'test', 'unseen')):
        rng = np.random.default_rng(2026 + i)
        image = rng.integers(10, 245, (240 + i * 9, 320 + i * 11, 3), dtype=np.uint8)
        cv2.rectangle(image, (35, 40), (160, 150), (30 + i * 30, 180, 90), 5)
        cv2.circle(image, (220, 100), 38, (180, 45, 70 + 20 * i), 4)
        oid = str(900001 + i)
        write_png(project / 'data' / 'images' / f'{oid}.png', image)
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=['objectID', 'image_path', 'split'])
        writer.writeheader()
        writer.writerow({'objectID': oid, 'image_path': f'data/images/{oid}.png', 'split': split})
        atomic_bytes(project / 'data' / 'splits' / f'{split}.csv', stream.getvalue().encode('utf-8'))
    return project
