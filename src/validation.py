"""Output integrity, painting-level leakage and deterministic regeneration."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .augmentations.crop import generate_crop
from .query_generator import transform, expected_counts, query_specs, parameter_split
from .utils import file_hash, read_image, write_json, image_statistics, canonical, digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with Path(path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def read_mask(path):
    return cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)


def validate_run(output, reproduce_samples=12):
    output = Path(output)
    require(type(reproduce_samples) is int and reproduce_samples >= 0, 'Invalid reproduction sample count')
    # Prevent an old success report surviving a later failed validation.
    (output / 'validation_report.json').unlink(missing_ok=True)
    run = json.loads((output / 'run.json').read_text(encoding='utf-8'))
    summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    require(summary['status'] == 'complete', 'Generation did not complete')
    require(file_hash(output / 'manifest.csv') == summary['manifest_sha256'], 'Manifest checksum mismatch')
    manifest = rows(output / 'manifest.csv')
    rejected = rows(output / 'rejected_crops.csv')
    sources = {r['objectID']: r for r in run['sources']}
    require(len(sources) == len(run['sources']), 'Repeated source ID / leakage')
    require(len({s['source_sha256'] for s in sources.values()}) == len(sources), 'Source hash leakage')
    require(len({s['pixel_sha256'] for s in sources.values()}) == len(sources), 'Decoded image leakage')
    for source in sources.values():
        require(file_hash(source['source_path']) == source['source_sha256'], 'Source changed since generation')
    selected_keys = {tuple(x) for x in run['selected']}
    selected = [s for s in sources.values() if (s['split'], s['objectID']) in selected_keys]
    config = run['config']
    planned = expected_counts(selected, config)
    require(planned == summary['planned_by_split'], 'Planned count mismatch')
    require(len(manifest) == summary['generated_queries'], 'Generated count mismatch')
    require(len(rejected) == summary['rejected_crops'], 'Rejected crop count mismatch')
    require(len(manifest) + sum(int(r['rejected_queries']) for r in rejected) == sum(planned.values()), 'Incomplete output')
    seen, seen_paths, actual = set(), set(), {}
    for row in manifest:
        oid, split, qid = row['objectID'], row['split'], row['query_id']
        require(qid not in seen, 'Duplicate query ID')
        seen.add(qid)
        require(oid in sources and sources[oid]['split'] == split, f'Painting leakage: {oid}')
        require((split, oid) in selected_keys, 'Unexpected painting')
        require(row['source_sha256'] == sources[oid]['source_sha256'], 'Source hash mismatch')
        require(row['parameter_split'] == parameter_split(split), 'Wrong augmentation parameter split')
        spec = json.loads(row['spec_json'])
        require(spec in list(query_specs(config, split)), 'Unknown query specification')
        require(digest([row['crop_id'], spec])[:32] == qid, 'Query identity mismatch')
        for key in ('image_path', 'mask_path'):
            path = output / row[key]
            require(path.resolve().is_relative_to(output.resolve()), 'Output path escapes output directory')
            require(row[key] not in seen_paths, 'Reused output path')
            seen_paths.add(row[key])
            hash_key = 'image_sha256' if key == 'image_path' else 'mask_sha256'
            require(file_hash(path) == row[hash_key], f'Checksum mismatch: {path}')
        image, mask = read_image(output / row['image_path']), read_mask(output / row['mask_path'])
        require(mask is not None, 'Unreadable mask')
        require(image.dtype == np.uint8 and mask.dtype == np.uint8, 'Wrong dtype')
        require(mask.ndim == 2 and mask.shape == image.shape[:2], 'Mask shape mismatch')
        require(set(np.unique(mask)) <= {0, 255} and np.any(mask), 'Invalid binary mask')
        require(image.shape[:2] == (int(row['height']), int(row['width'])), 'Dimensions mismatch')
        require(np.all(image[mask == 0] == 0), 'Invalid background is not zero')
        for key, value in image_statistics(image, mask).items():
            require(np.isclose(value, float(row[key]), rtol=0, atol=1e-10), f'Statistic mismatch: {key}')
        info = json.loads(row['crop_json'])
        source = sources[oid]
        require(0 <= info['crop_x'] <= source['source_width'] - info['crop_width'], 'Invalid crop x')
        require(0 <= info['crop_y'] <= source['source_height'] - info['crop_height'], 'Invalid crop y')
        require(info['variance'] >= config['min_variance'], 'Low-variance crop accepted')
        actual[split] = actual.get(split, 0) + 1
    for row in rejected:
        require((row['split'], row['objectID']) in selected_keys, 'Unknown rejected painting')
        require(int(row['rejected_queries']) == len(list(query_specs(config, row['split']))), 'Rejected count mismatch')
        actual[row['split']] = actual.get(row['split'], 0) + int(row['rejected_queries'])
    require(actual == planned, 'Per-split output accounting mismatch')
    # Sample across families first, then evenly over the complete manifest.
    sample = []
    if reproduce_samples:
        for family in ('clean', 'lighting', 'geometry', 'noise', 'combined'):
            candidate = next((r for r in manifest if r['family'] == family), None)
            if candidate and len(sample) < reproduce_samples:
                sample.append(candidate)
        for i in np.linspace(0, max(0, len(manifest)-1), min(len(manifest), reproduce_samples), dtype=int):
            if manifest[i] not in sample and len(sample) < reproduce_samples:
                sample.append(manifest[i])
    for row in sample:
        source = read_image(sources[row['objectID']]['source_path'])
        crop, info = generate_crop(source, float(row['area_ratio']), np.random.default_rng(int(row['crop_seed'])),
                                  config['min_variance'], config['max_crop_attempts'])
        require(crop is not None, 'Replay crop rejected')
        require(canonical(info) == row['crop_json'], 'Crop metadata not reproducible')
        regenerated, mask, history = transform(crop, json.loads(row['spec_json']), row['split'],
                                               int(row['augmentation_seed']), config['max_side'])
        require(np.array_equal(regenerated, read_image(output / row['image_path'])), 'Image replay mismatch')
        require(np.array_equal(mask, read_mask(output / row['mask_path'])), 'Mask replay mismatch')
        require(canonical(history) == row['history_json'], 'Transform metadata replay mismatch')
    report = {'status': 'PASS', 'queries_checked': len(manifest), 'rejected_crops': len(rejected),
              'reproduced_queries': len(sample), 'planned_by_split': planned,
              'checks': ['source hashes', 'painting leakage', 'unique IDs and paths', 'PNG hashes',
                         'binary masks', 'dimensions', 'masked statistics', 'crop bounds', 'query counts',
                         'sampled image/mask/metadata replay'],
              'scope': 'Configured splits only; exact duplicates, not perceptual near-duplicates.'}
    if not sample:
        report['checks'].remove('sampled image/mask/metadata replay')
    write_json(output / 'validation_report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reproduce-samples', type=int, default=12)
    args = parser.parse_args()
    print(json.dumps(validate_run(args.output, args.reproduce_samples), indent=2))
