"""Load existing painting splits without generating new assignments."""
import csv
from pathlib import Path

from .utils import file_hash, read_image

SPLITS = ('train', 'validation', 'test', 'unseen')


def read_splits(project, split_files):
    project = Path(project)
    records, seen, known_hashes = [], {}, {}
    for split, relative in split_files.items():
        if split not in SPLITS:
            raise ValueError(f'Unknown split: {split}')
        path = project / relative
        if not path.is_file():
            raise FileNotFoundError(f'Missing split CSV: {path}. Run stage 2.2 or correct split_files.')
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or 'objectID' not in reader.fieldnames:
                raise ValueError(f'objectID column missing: {path}')
            rows = list(reader)
        if not rows:
            raise ValueError(f'Empty split: {split}')
        for row in rows:
            oid = row['objectID'].strip()
            if not oid.isdigit():
                raise ValueError(f'objectID must be a positive numeric ID: {oid!r}')
            oid = str(int(oid))
            if oid in seen:
                raise ValueError(f'Duplicate painting / leakage: {oid}, {seen[oid]} and {split}')
            if row.get('split', split).strip() != split:
                raise ValueError(f'CSV split label mismatch for {oid}')
            seen[oid] = split
            advertised = row.get('sha256', '').strip()
            if advertised and advertised in known_hashes:
                raise ValueError(f'Duplicate source hash in CSV: {oid} and {known_hashes[advertised]}')
            if advertised:
                known_hashes[advertised] = oid
            # Prefer the relocated project images over stale absolute Colab paths.
            candidates = [project / 'data' / 'images' / f'{oid}{ext}' for ext in ('.jpg', '.png', '.jpeg', '.webp')]
            if row.get('image_path'):
                candidates.append(project / row['image_path'])
            resolved = next((p.resolve() for p in candidates if p.is_file()), None)
            if resolved is None:
                raise FileNotFoundError(f'Painting {oid}: no image in data/images or image_path')
            records.append({'objectID': oid, 'split': split, 'source_path': str(resolved)})
    return sorted(records, key=lambda x: (SPLITS.index(x['split']), int(x['objectID'])))


def audit_sources(records):
    """Check actual bytes and decoded pixels; advertised CSV hashes are not trusted."""
    import hashlib
    owners, pixels = {}, {}
    result = []
    for row in records:
        sha = file_hash(row['source_path'])
        image = read_image(row['source_path'])
        pixel_sha = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        if sha in owners or pixel_sha in pixels:
            raise ValueError(f'Duplicate painting image / leakage: {row["objectID"]}')
        owners[sha] = row['objectID']
        pixels[pixel_sha] = row['objectID']
        h, w = image.shape[:2]
        result.append({**row, 'source_sha256': sha, 'pixel_sha256': pixel_sha, 'source_width': w, 'source_height': h})
    return result
