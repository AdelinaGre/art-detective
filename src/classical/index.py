import json
import hashlib

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .tiling import generate_tiles


BLOCKS = (
    "color",
    "lbp",
    "glcm",
    "edges",
    "fft"
)


def build_index(
    metadata,
    extractor,
    output_dir,
    image_column="image_path",
    image_root=None,
    pipeline_version="classical-v1"
):

    output_dir = Path(output_dir)

    shards_dir = output_dir / "shards"

    shards_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cfg = extractor.config

    settings = {
        "config": asdict(cfg),
        "pipeline_version": pipeline_version
    }

    fingerprint = hashlib.sha256(
        json.dumps(
            settings,
            sort_keys=True
        ).encode()
    ).hexdigest()

    config_path = output_dir / "index_config.json"

    if config_path.exists():

        old = json.loads(
            config_path.read_text()
        )

        if old["fingerprint"] != fingerprint:

            raise ValueError(
                "Index configuration changed. "
                "Use a new output directory."
            )

    else:

        config_path.write_text(
            json.dumps(
                {
                    **settings,
                    "fingerprint": fingerprint
                },
                indent=2
            )
        )

    metadata = metadata.drop_duplicates(
        "objectID"
    )

    for number, (_, row) in enumerate(
        metadata.iterrows(),
        start=1
    ):

        object_id = int(row["objectID"])

        shard_path = (
            shards_dir / f"{object_id}.npz"
        )

        if shard_path.exists():

            print(
                f"[{number}/{len(metadata)}] "
                f"{object_id}: skipped"
            )

            continue

        path = Path(row[image_column])

        if not path.is_absolute() and image_root:

            path = Path(image_root) / path

        image = cv2.imread(str(path))

        if image is None:

            raise FileNotFoundError(path)

        features = {
            name: [] for name in BLOCKS
        }

        tile_records = []

        for tile_image, tile in generate_tiles(
            image,
            object_id,
            scales=cfg.tile_scales,
            overlap=cfg.tile_overlap,
            min_tile_size=cfg.min_tile_size
        ):

            try:

                descriptor = extractor.extract(
                    tile_image
                )

            except ValueError:
                continue

            for name in BLOCKS:

                features[name].append(
                    descriptor[name]
                )

            record = asdict(tile)

            record["objectID"] = record.pop(
                "object_id"
            )

            record["split"] = row["split"]

            tile_records.append(record)

        if not tile_records:

            raise RuntimeError(
                f"No valid tiles: {object_id}"
            )

        arrays = {

            name: np.stack(values).astype(
                np.float32
            )

            for name, values in features.items()
        }

        arrays["metadata"] = np.asarray(
            json.dumps(tile_records)
        )

        temporary = shard_path.with_suffix(
            ".tmp.npz"
        )

        np.savez(
            temporary,
            **arrays
        )

        temporary.replace(shard_path)

        print(
            f"[{number}/{len(metadata)}] "
            f"{object_id}: "
            f"{len(tile_records)} tiles"
        )


def consolidate_index(
    output_dir,
    object_ids
):

    output_dir = Path(output_dir)

    paths = [
        output_dir / "shards" / f"{int(i)}.npz"
        for i in sorted(set(object_ids))
    ]

    if not paths:
        raise ValueError("Empty index")

    records = []
    total = 0
    dimensions = {}

    for path in paths:

        with np.load(path) as shard:

            rows = json.loads(
                shard["metadata"].item()
            )

            records.extend(rows)

            total += len(rows)

            for name in BLOCKS:

                dimensions[name] = (
                    shard[name].shape[1]
                )

    matrices = {

        name: np.lib.format.open_memmap(
            output_dir / f"{name}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(total, dimensions[name])
        )

        for name in BLOCKS
    }

    offset = 0

    for path in paths:

        with np.load(path) as shard:

            count = len(shard["color"])

            for name in BLOCKS:

                matrices[name][
                    offset:offset + count
                ] = shard[name]

            offset += count

    for matrix in matrices.values():
        matrix.flush()

    tile_metadata = pd.DataFrame(records)

    tile_metadata.to_csv(
        output_dir / "tiles.csv",
        index=False
    )

    return tile_metadata


def load_index(output_dir):

    output_dir = Path(output_dir)

    metadata = pd.read_csv(
        output_dir / "tiles.csv"
    )

    features = {

        name: np.load(
            output_dir / f"{name}.npy",
            mmap_mode="r"
        )

        for name in BLOCKS
    }

    for name, matrix in features.items():

        if len(matrix) != len(metadata):

            raise ValueError(
                f"Index mismatch: {name}"
            )

    return metadata, features