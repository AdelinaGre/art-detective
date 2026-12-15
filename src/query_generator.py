"""Stage 2.7: fixed, reproducible synthetic queries built from existing augmentations.

Run from the project root: python -m src.query_generator --project . --config configs/query_config.json
"""
import argparse
import csv
import io
import json
import platform
from pathlib import Path

import cv2
import numpy as np

from .augmentations.crop import generate_crop
from .augmentations.lighting import apply_lighting, LIGHTING_TYPES
from .augmentations.geometry import apply_geometry, GEOMETRIC_TYPES, GEOMETRIC_CONFIG
from .augmentations.noise import apply_noise, NOISE_TYPES
from .inputs import read_splits, audit_sources
from .utils import (canonical, digest, stable_seed, file_hash, atomic_bytes, write_json,
                    read_image, write_png, resize_pair, image_statistics)

SEVERITIES = ('mild', 'moderate', 'severe')


def load_config(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    required = {'seed', 'split_files', 'output_dir', 'crop_ratios', 'crops_per_ratio',
                'min_variance', 'max_crop_attempts', 'max_side', 'severities',
                'lighting_types', 'geometry_types', 'noise_types', 'combined'}
    if set(config) != required:
        raise ValueError(f'Config keys: missing={required-set(config)}, unknown={set(config)-required}')
    if type(config['seed']) is not int or config['seed'] < 0:
        raise ValueError('seed must be a nonnegative integer')
    for key in ('crops_per_ratio', 'max_crop_attempts'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if not isinstance(config['min_variance'], (int, float)) or not np.isfinite(config['min_variance']) or config['min_variance'] < 0:
        raise ValueError('min_variance must be finite and nonnegative')
    if config['max_side'] is not None and (type(config['max_side']) is not int or config['max_side'] < 16):
        raise ValueError('max_side must be null or an integer >=16')
    ratios = config['crop_ratios']
    if not ratios or len(set(ratios)) != len(ratios) or any(not 0 < r <= 1 for r in ratios):
        raise ValueError('crop_ratios must contain unique ratios in (0, 1]')
    for key, allowed in [('severities', SEVERITIES), ('lighting_types', LIGHTING_TYPES),
                         ('geometry_types', GEOMETRIC_TYPES), ('noise_types', NOISE_TYPES)]:
        values = config[key]
        if not isinstance(values, list) or len(values) != len(set(values)) or not set(values) <= set(allowed):
            raise ValueError(f'Invalid {key}: {values}')
    if not config['severities'] or not config['split_files']:
        raise ValueError('severities and split_files cannot be empty')
    names = set()
    for scenario in config['combined']:
        if set(scenario) != {'name', 'lighting', 'geometry', 'noise'}:
            raise ValueError('Each combined recipe needs name, lighting, geometry and noise')
        if not scenario['name'] or scenario['name'] in names:
            raise ValueError('Combined recipe names must be nonempty and unique')
        names.add(scenario['name'])
        if not set(scenario['lighting']) <= set(LIGHTING_TYPES):
            raise ValueError('Unknown combined lighting transform')
        if scenario['geometry'] not in GEOMETRIC_TYPES or scenario['noise'] not in NOISE_TYPES:
            raise ValueError('Unknown combined geometry/noise transform')
    output = Path(config['output_dir'])
    if output.is_absolute() or '..' in output.parts or len(output.parts) < 2 or output.parts[0] != 'data':
        raise ValueError('output_dir must be a dedicated relative directory beneath data/')
    if output.parts[1] in {'images', 'splits', 'real_queries'}:
        raise ValueError('output_dir must not overwrite inputs or real photographs')
    return config


def parameter_split(split):
    return 'test' if split == 'unseen' else split


def query_specs(config, split):
    """Clean once; all individual transforms; explicit combined scenarios.

    Geometry uses the original explicit angle lists, NOT invented severity levels.
    Test perspective has two nonzero angles; combined severe reuses its maximum.
    """
    p = parameter_split(split)
    yield {'family': 'clean', 'name': 'clean', 'severity': 'none'}
    for family, key in [('lighting', 'lighting_types'), ('noise', 'noise_types')]:
        for name in config[key]:
            for severity in config['severities']:
                yield {'family': family, 'name': name, 'severity': severity}
    for name in config['geometry_types']:
        key = 'rotation_angles' if name == 'rotation' else 'perspective_angles'
        for angle in GEOMETRIC_CONFIG[p][key]:
            if angle:
                yield {'family': 'geometry', 'name': name, 'severity': 'angle', 'angle': angle}
    for scenario in config['combined']:
        key = 'rotation_angles' if scenario['geometry'] == 'rotation' else 'perspective_angles'
        angles = [a for a in GEOMETRIC_CONFIG[p][key] if a]
        for severity in config['severities']:
            angle = angles[min(SEVERITIES.index(severity), len(angles)-1)]
            yield {'family': 'combined', 'name': scenario['name'], 'severity': severity,
                   'lighting': scenario['lighting'], 'geometry': scenario['geometry'],
                   'noise': scenario['noise'], 'angle': angle}


def transform(crop, spec, split, seed, max_side):
    image = crop.copy()
    mask = np.full(image.shape[:2], 255, np.uint8)
    history = []
    p = parameter_split(split)
    rng = np.random.default_rng(seed)
    family = spec['family']
    # Preserve the notebook's order: photometric -> geometry -> degradation.
    lighting = spec['lighting'] if family == 'combined' else ([spec['name']] if family == 'lighting' else [])
    for name in lighting:
        image, meta = apply_lighting(image, name, spec['severity'], p, rng)
        history.append({'stage': 'lighting', **meta})
    if family in ('geometry', 'combined'):
        name = spec['geometry'] if family == 'combined' else spec['name']
        image, mask, meta = apply_geometry(image, name, spec['angle'], p, rng)
        history.append({'stage': 'geometry', **meta})
    if family in ('noise', 'combined'):
        name = spec['noise'] if family == 'combined' else spec['name']
        image, meta = apply_noise(image, name, spec['severity'], p, rng)
        history.append({'stage': 'noise', **meta})
    before_resize = list(image.shape[:2])
    image, mask = resize_pair(image, mask, max_side)
    # The mask tracks geometric support, not glare or noise corruption.
    image[mask == 0] = 0
    history.append({'stage': 'resize', 'input_hw': before_resize,
                    'output_hw': list(image.shape[:2]), 'max_side': max_side})
    return image, mask, history


def expected_counts(records, config):
    counts = {}
    for row in records:
        split = row['split']
        per_painting = len(list(query_specs(config, split))) * len(config['crop_ratios']) * config['crops_per_ratio']
        counts[split] = counts.get(split, 0) + per_painting
    return counts


def csv_bytes(rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def checkpoint_ok(row, output):
    try:
        return all(file_hash(output / row[k]) == row[h] for k, h in
                   [('image_path', 'image_sha256'), ('mask_path', 'mask_sha256')])
    except (OSError, KeyError):
        return False


MANIFEST_FIELDS = ['query_id', 'objectID', 'split', 'parameter_split', 'crop_id', 'crop_seed',
                   'augmentation_seed', 'area_ratio', 'replica', 'family', 'name', 'severity',
                   'width', 'height', 'valid_area_ratio', 'masked_mean', 'masked_std',
                   'masked_entropy', 'source_sha256', 'image_path', 'mask_path',
                   'image_sha256', 'mask_sha256', 'crop_json', 'spec_json', 'history_json']
REJECT_FIELDS = ['crop_id', 'objectID', 'split', 'area_ratio', 'replica', 'reason', 'rejected_queries']


def generate(project, config, limit_per_split=None, resume=True):
    project = Path(project).resolve()
    if limit_per_split is not None and (type(limit_per_split) is not int or limit_per_split < 1):
        raise ValueError('limit_per_split must be a positive integer or None')
    cv2.setNumThreads(1)
    records = read_splits(project, config['split_files'])
    # Audit all paintings even for smoke runs, to catch leakage before selection.
    audited = audit_sources(records)
    selected, counts = [], {}
    for row in audited:
        n = counts.get(row['split'], 0)
        if limit_per_split is None or n < limit_per_split:
            selected.append(row)
            counts[row['split']] = n + 1
    output = project / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    code = {p.relative_to(Path(__file__).parent).as_posix(): file_hash(p)
            for p in sorted(Path(__file__).parent.rglob('*.py'))}
    environment = {'python': platform.python_version(), 'numpy': np.__version__, 'opencv': cv2.__version__}
    identity = {'config': config, 'limit_per_split': limit_per_split, 'sources': audited,
                'selected': [(r['split'], r['objectID']) for r in selected],
                'code_sha256': code, 'environment': environment}
    fingerprint = digest(identity)
    run_path = output / 'run.json'
    if run_path.exists():
        previous = json.loads(run_path.read_text(encoding='utf-8'))
        if previous.get('fingerprint') != fingerprint:
            raise ValueError('Output belongs to a different config, source, code or environment. Choose a NEW output_dir.')
        if not resume:
            raise FileExistsError('Output already exists. Enable resume or choose a NEW output_dir.')
    elif any(output.iterdir()):
        raise FileExistsError('Output is nonempty but has no run.json; choose an empty output_dir.')
    write_json(run_path, {'fingerprint': fingerprint, **identity})
    # Remove stale completion marker only; keep valid query checkpoints.
    (output / 'summary.json').unlink(missing_ok=True)
    manifest, rejections = [], []
    generated, reused = 0, 0
    for index, row in enumerate(selected, 1):
        image = read_image(row['source_path'])
        specs = list(query_specs(config, row['split']))
        for ratio in config['crop_ratios']:
            for replica in range(config['crops_per_ratio']):
                key = [config['seed'], row['split'], row['objectID'], ratio, replica]
                crop_id = digest(['crop', *key])[:24]
                crop_seed = stable_seed('crop', *key)
                crop, info = generate_crop(image, ratio, np.random.default_rng(crop_seed),
                                           config['min_variance'], config['max_crop_attempts'])
                if crop is None or min(crop.shape[:2]) < 2:
                    rejections.append({'crop_id': crop_id, 'objectID': row['objectID'], 'split': row['split'],
                                       'area_ratio': ratio, 'replica': replica,
                                       'reason': 'low_variance_or_degenerate_crop', 'rejected_queries': len(specs)})
                    continue
                for spec in specs:
                    query_id = digest([crop_id, spec])[:32]
                    seed = stable_seed('augmentation', *key, spec)
                    checkpoint = output / 'checkpoints' / f'{query_id}.json'
                    saved = None
                    if resume and checkpoint.exists():
                        try:
                            saved = json.loads(checkpoint.read_text(encoding='utf-8'))
                        except (ValueError, OSError):
                            saved = None
                    try:
                        reusable = (isinstance(saved, dict) and isinstance(saved.get('record'), dict)
                                    and saved.get('run_fingerprint') == fingerprint
                                    and saved['record'].get('query_id') == query_id
                                    and saved.get('record_sha256') == digest(saved['record'])
                                    and checkpoint_ok(saved['record'], output))
                    except (ValueError, TypeError, KeyError):
                        reusable = False
                    if reusable:
                        manifest.append(saved['record'])
                        reused += 1
                        continue
                    result, mask, history = transform(crop, spec, row['split'], seed, config['max_side'])
                    image_path = f"{row['split']}/images/{query_id}.png"
                    mask_path = f"{row['split']}/masks/{query_id}.png"
                    write_png(output / image_path, result)
                    write_png(output / mask_path, mask)
                    h, w = result.shape[:2]
                    record = {'query_id': query_id, 'objectID': row['objectID'], 'split': row['split'],
                              'parameter_split': parameter_split(row['split']), 'crop_id': crop_id,
                              'crop_seed': crop_seed, 'augmentation_seed': seed, 'area_ratio': ratio,
                              'replica': replica, 'family': spec['family'], 'name': spec['name'],
                              'severity': spec['severity'], 'width': w, 'height': h,
                              **image_statistics(result, mask), 'source_sha256': row['source_sha256'],
                              'image_path': image_path, 'mask_path': mask_path,
                              'image_sha256': file_hash(output / image_path),
                              'mask_sha256': file_hash(output / mask_path),
                              'crop_json': canonical(info), 'spec_json': canonical(spec),
                              'history_json': canonical(history)}
                    write_json(checkpoint, {'run_fingerprint': fingerprint, 'record_sha256': digest(record), 'record': record})
                    manifest.append(record)
                    generated += 1
        print(f"[{index}/{len(selected)}] {row['split']} {row['objectID']} | written={generated}, reused={reused}", flush=True)
    manifest.sort(key=lambda r: r['query_id'])
    rejections.sort(key=lambda r: r['crop_id'])
    atomic_bytes(output / 'manifest.csv', csv_bytes(manifest, MANIFEST_FIELDS))
    atomic_bytes(output / 'rejected_crops.csv', csv_bytes(rejections, REJECT_FIELDS))
    planned = expected_counts(selected, config)
    rejected_queries = sum(r['rejected_queries'] for r in rejections)
    if len(manifest) + rejected_queries != sum(planned.values()):
        raise RuntimeError('Internal count mismatch')
    summary = {'status': 'complete', 'planned_by_split': planned, 'planned_queries': sum(planned.values()),
               'generated_queries': len(manifest), 'rejected_crops': len(rejections),
               'rejected_queries': rejected_queries, 'selected_paintings': len(selected),
               'manifest_sha256': file_hash(output / 'manifest.csv')}
    write_json(output / 'summary.json', summary)
    return {'output_dir': str(output), 'written_this_run': generated, 'reused_this_run': reused, **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path('.'))
    parser.add_argument('--config', type=Path, default=Path('configs/query_config.json'))
    parser.add_argument('--limit-per-split', type=int)
    args = parser.parse_args()
    print(json.dumps(generate(args.project, load_config(args.config), args.limit_per_split), indent=2))


if __name__ == '__main__':
    main()
