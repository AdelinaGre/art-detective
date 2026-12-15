"""Deterministic identifiers, atomic writes and masked statistics."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def stable_seed(*parts):
    # Unlike hash(), this does not change between Python processes.
    return int(digest(parts)[:16], 16)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))


def read_image(path):
    # imdecode also supports Windows paths containing Romanian characters.
    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or min(image.shape[:2]) < 2:
        raise ValueError(f'Unreadable or degenerate image: {path}')
    return image


def write_png(path, image):
    ok, encoded = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f'Could not encode {path}')
    atomic_bytes(path, encoded.tobytes())


def resize_pair(image, mask, max_side):
    """Downsize only, preserve aspect ratio and use nearest-neighbour masks."""
    h, w = image.shape[:2]
    if max_side is None or max(h, w) <= max_side:
        return image, mask
    scale = max_side / max(h, w)
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    return (cv2.resize(image, size, interpolation=cv2.INTER_AREA),
            cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST))


def image_statistics(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[mask > 0]
    if gray.size == 0:
        raise ValueError('Empty validity mask')
    counts = np.bincount(gray, minlength=256)
    p = counts[counts > 0] / gray.size
    return {'masked_mean': float(gray.mean()), 'masked_std': float(gray.std()),
            'masked_entropy': float(-(p * np.log2(p)).sum()),
            'valid_area_ratio': float(np.mean(mask > 0))}
