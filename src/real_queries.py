"""Stage 2.8 helpers: photography plan, manual labels, registration and validation.

No synthetic image is presented as a real photograph. The caller supplies real files
and verifies the corresponding objectID manually against the gallery.
"""
import argparse
import csv
import io
import json
from pathlib import Path

from .utils import atomic_bytes, file_hash, read_image, write_json

FIELDS = ['photo_id', 'source_path', 'objectID', 'capture_type', 'lighting', 'angle',
          'fragment_size', 'label_verified', 'notes']


def write_csv(path, records, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    atomic_bytes(path, stream.getvalue().encode('utf-8'))


def photography_plan(path, count=40):
    """Produce 30-50 blank labelling slots, not fabricated observations."""
    path = Path(path)
    if not 30 <= count <= 50:
        raise ValueError('Choose between 30 and 50 photographs')
    if path.exists():
        raise FileExistsError(f'Preserving existing plan: {path}')
    conditions = [('normal', 'frontal', 'large'), ('dim', 'frontal', 'medium'),
                  ('normal', 'oblique', 'small'), ('uneven', 'oblique', 'medium')]
    records = []
    for i in range(count):
        lighting, angle, fragment = conditions[i % len(conditions)]
        records.append(dict(zip(FIELDS, [f'real_{i+1:03d}', '', '', '', lighting, angle, fragment,
                                         'false', 'Planned condition; replace with actual observation.'])))
    write_csv(path, records, FIELDS)
    return str(path)


def load_labels(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(FIELDS) <= set(reader.fieldnames or []):
            raise ValueError(f'Labels must contain columns: {FIELDS}')
        return list(reader)


def gallery_membership(split_files):
    membership = {}
    for split, path in split_files.items():
        with Path(path).open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                oid = str(int(row['objectID']))
                if oid in membership:
                    raise ValueError('Gallery painting appears in multiple splits')
                membership[oid] = split
    return membership


def register_photos(labels_csv, output_dir, split_files, allowed_splits=('test', 'unseen')):
    """Copy verified photographs into a NEW collection; preserve originals."""
    labels_csv, output = Path(labels_csv), Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose an empty real photo collection directory')
    membership = gallery_membership(split_files)
    labels = load_labels(labels_csv)
    if not labels:
        raise ValueError('No photographs to register')
    prepared, ids, hashes = [], set(), set()
    for row in labels:
        photo_id = row['photo_id'].strip()
        if not photo_id or not all(c.isascii() and (c.isalnum() or c in '_-') for c in photo_id) or photo_id in ids:
            raise ValueError(f'Invalid or repeated photo_id: {photo_id}')
        if row['label_verified'].strip().lower() != 'true':
            raise ValueError(f'Manually verify label before registration: {photo_id}')
        oid = str(int(row['objectID']))
        if membership.get(oid) not in allowed_splits:
            raise ValueError(f'{photo_id}: painting absent or outside evaluation splits')
        if row['capture_type'] not in ('museum', 'printed_reproduction', 'screen'):
            raise ValueError('capture_type must be museum, printed_reproduction or screen')
        if not row['source_path'].strip():
            raise ValueError(f'Missing source_path: {photo_id}')
        source = labels_csv.parent / row['source_path']
        image = read_image(source)
        sha = file_hash(source)
        if sha in hashes:
            raise ValueError(f'Duplicate photo bytes: {photo_id}')
        h, w = image.shape[:2]
        extension = source.suffix.lower()
        if extension not in ('.jpg', '.jpeg', '.png', '.webp'):
            raise ValueError('Supported photographs: jpg, jpeg, png, webp')
        record = {**{k: row[k] for k in FIELDS}, 'objectID': oid, 'split': membership[oid],
                  'image_path': f'images/{photo_id}{extension}', 'sha256': sha, 'width': w, 'height': h}
        prepared.append((source, record))
        ids.add(photo_id)
        hashes.add(sha)
    # Validate all rows before copying the first photo.
    output.mkdir(parents=True, exist_ok=True)
    for source, record in prepared:
        atomic_bytes(output / record['image_path'], source.read_bytes())
    write_csv(output / 'metadata.csv', [r for _, r in prepared], FIELDS + ['split', 'image_path', 'sha256', 'width', 'height'])
    return validate_photos(output, split_files, allowed_splits)


def validate_photos(output_dir, split_files, allowed_splits=('test', 'unseen')):
    output = Path(output_dir)
    membership = gallery_membership(split_files)
    with (output / 'metadata.csv').open(encoding='utf-8', newline='') as f:
        records = list(csv.DictReader(f))
    ids, hashes = set(), set()
    for r in records:
        path = (output / r['image_path']).resolve()
        if not path.is_relative_to(output.resolve()):
            raise ValueError('Photo path escapes collection')
        image = read_image(path)
        if file_hash(path) != r['sha256'] or r['sha256'] in hashes or r['photo_id'] in ids:
            raise ValueError('Photo checksum mismatch or duplicate')
        if image.shape[:2] != (int(r['height']), int(r['width'])):
            raise ValueError('Photo dimensions mismatch')
        if membership.get(r['objectID']) != r['split'] or r['split'] not in allowed_splits:
            raise ValueError('Invalid painting label or split')
        if r['label_verified'].strip().lower() != 'true':
            raise ValueError('Unverified label')
        ids.add(r['photo_id'])
        hashes.add(r['sha256'])
    report = {'status': 'PASS', 'photographs': len(records), 'collection_target_met': 30 <= len(records) <= 50,
              'note': 'Integrity checks do not prove that the manually assigned objectID is visually correct.'}
    write_json(output / 'validation_report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create a photography plan for manual completion.')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--count', type=int, default=40)
    args = parser.parse_args()
    print(photography_plan(args.plan, args.count))
