import json
import hashlib

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import faiss


def crop_tile(image, tile):

    x = int(tile["x"])
    y = int(tile["y"])

    width = int(tile["width"])
    height = int(tile["height"])

    image_height, image_width = image.shape[:2]

    if (
        x < 0
        or y < 0
        or width <= 0
        or height <= 0
        or x + width > image_width
        or y + height > image_height
    ):

        raise ValueError(
            f"Invalid tile coordinates: {tile['tile_id']}"
        )

    return image[
        y:y + height,
        x:x + width
    ]


def _fingerprint(settings):

    return hashlib.sha256(
        json.dumps(
            settings,
            sort_keys=True
        ).encode()
    ).hexdigest()


def _valid_shard(
    path,
    expected_records,
    embedding_dim,
    fingerprint
):

    if not path.exists():
        return False

    try:

        with np.load(
            path,
            allow_pickle=False
        ) as shard:

            embeddings = shard["embeddings"]

            records = json.loads(
                shard["metadata"].item()
            )

            saved_fingerprint = (
                shard["fingerprint"].item()
            )

            return (

                saved_fingerprint == fingerprint

                and records == expected_records

                and embeddings.shape == (
                    len(expected_records),
                    embedding_dim
                )

                and np.all(
                    np.isfinite(embeddings)
                )

                and np.allclose(
                    np.linalg.norm(
                        embeddings.astype(np.float32),
                        axis=1
                    ),
                    1.0,
                    atol=0.005
                )
            )

    except Exception:

        return False


def build_index(
    metadata,
    tile_metadata,
    extractor,
    output_dir,
    image_column="image_path",
    image_root=None,
    pipeline_version="cnn-v1"
):

    output_dir = Path(output_dir)

    shards_dir = output_dir / "shards"

    shards_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cfg = extractor.config

    if extractor.preprocess_fn is not None:

        raise ValueError(
            "CNN gallery must use raw images"
        )

    metadata = metadata.drop_duplicates(
        "objectID"
    ).copy()

    tile_metadata = tile_metadata.copy()

    metadata["objectID"] = (
        metadata["objectID"].astype(int)
    )

    tile_metadata["objectID"] = (
        tile_metadata["objectID"].astype(int)
    )

    required_columns = [
        "objectID",
        "tile_id",
        "scale",
        "x",
        "y",
        "width",
        "height",
        "split"
    ]

    tile_metadata = tile_metadata[
        required_columns
    ]

    tile_metadata = tile_metadata[
        tile_metadata["objectID"].isin(
            metadata["objectID"]
        )
    ]

    if tile_metadata["tile_id"].duplicated().any():

        raise ValueError("Duplicate tile IDs")

    if set(metadata["objectID"]) != set(
        tile_metadata["objectID"]
    ):

        raise ValueError(
            "Gallery and tile metadata mismatch"
        )

    # Index configuration fingerprint
    settings = {

        "config": asdict(cfg),

        "pipeline_version": pipeline_version,

        "gallery_preprocessing": "raw",

        "tile_metadata_hash": hashlib.sha256(
            tile_metadata.to_csv(
                index=False
            ).encode()
        ).hexdigest()
    }

    fingerprint = _fingerprint(settings)

    config_path = (
        output_dir / "index_config.json"
    )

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

    grouped_tiles = {

        int(object_id): group

        for object_id, group in
        tile_metadata.groupby("objectID")
    }

    total_paintings = len(metadata)

    for number, (_, row) in enumerate(
        metadata.iterrows(),
        start=1
    ):

        object_id = int(row["objectID"])

        shard_path = (
            shards_dir / f"{object_id}.npz"
        )

        painting_tiles = grouped_tiles[
            object_id
        ]

        records = painting_tiles.to_dict(
            orient="records"
        )

        for record in records:

            record["is_full_painting"] = False

        path = Path(row[image_column])

        if not path.is_absolute() and image_root:

            path = Path(image_root) / path

        image = cv2.imread(str(path))

        if image is None:

            raise FileNotFoundError(path)

        height, width = image.shape[:2]

        if cfg.include_full_painting:

            records.append({

                "objectID": object_id,

                "tile_id": f"{object_id}_full",

                "scale": 1.0,

                "x": 0,
                "y": 0,

                "width": width,
                "height": height,

                "split": str(row["split"]),

                "is_full_painting": True
            })

        # Verify checkpoint before skipping
        if _valid_shard(
            shard_path,
            records,
            cfg.embedding_dim,
            fingerprint
        ):

            print(
                f"[{number}/{total_paintings}] "
                f"{object_id}: skipped"
            )

            continue

        embeddings = []

        batch_size = cfg.batch_size

        for start in range(
            0,
            len(records),
            batch_size
        ):

            batch_records = records[
                start:start + batch_size
            ]

            batch_images = [

                crop_tile(image, record)

                for record in batch_records
            ]

            batch_embeddings = (
                extractor.extract_batch(
                    batch_images
                )
            )

            embeddings.append(
                batch_embeddings.astype(
                    cfg.storage_dtype
                )
            )

        embeddings = np.concatenate(
            embeddings,
            axis=0
        )

        if len(embeddings) != len(records):

            raise RuntimeError(
                f"Embedding count mismatch: {object_id}"
            )

        temporary = shard_path.with_suffix(
            ".tmp.npz"
        )

        np.savez(
            temporary,

            embeddings=embeddings,

            metadata=np.asarray(
                json.dumps(records)
            ),

            fingerprint=np.asarray(
                fingerprint
            )
        )

        temporary.replace(shard_path)

        print(
            f"[{number}/{total_paintings}] "
            f"{object_id}: "
            f"{len(records)} embeddings"
        )


def consolidate_index(
    output_dir,
    object_ids
):

    output_dir = Path(output_dir)

    config = json.loads(
        (
            output_dir / "index_config.json"
        ).read_text()
    )

    embedding_dim = config[
        "config"
    ]["embedding_dim"]

    storage_dtype = config[
        "config"
    ]["storage_dtype"]

    fingerprint = config["fingerprint"]

    paths = [

        output_dir / "shards" / f"{int(i)}.npz"

        for i in sorted(set(object_ids))
    ]

    if not paths:

        raise ValueError("Empty CNN index")

    records = []

    total = 0

    # First pass: count and validate embeddings
    for path in paths:

        if not path.exists():

            raise FileNotFoundError(path)

        with np.load(
            path,
            allow_pickle=False
        ) as shard:

            rows = json.loads(
                shard["metadata"].item()
            )

            embeddings = shard["embeddings"]

            if (
                shard["fingerprint"].item()
                != fingerprint
            ):

                raise ValueError(
                    f"Invalid fingerprint: {path}"
                )

            if embeddings.shape != (
                len(rows),
                embedding_dim
            ):

                raise ValueError(
                    f"Invalid shard: {path}"
                )

            if not np.all(
                np.isfinite(embeddings)
            ):

                raise ValueError(
                    f"Invalid embeddings: {path}"
                )

            records.extend(rows)

            total += len(rows)

    tile_metadata = pd.DataFrame(records)

    if tile_metadata["tile_id"].duplicated().any():

        raise ValueError("Duplicate indexed tiles")

    # Invalidate previous FAISS index
    faiss_path = output_dir / "index.faiss"

    if faiss_path.exists():

        faiss_path.unlink()

    temporary_embeddings = (
        output_dir / "embeddings.tmp.npy"
    )

    matrix = np.lib.format.open_memmap(

        temporary_embeddings,

        mode="w+",

        dtype=storage_dtype,

        shape=(
            total,
            embedding_dim
        )
    )

    offset = 0

    # Second pass: copy embeddings
    for path in paths:

        with np.load(
            path,
            allow_pickle=False
        ) as shard:

            embeddings = shard["embeddings"]

            count = len(embeddings)

            matrix[
                offset:offset + count
            ] = embeddings

            offset += count

    matrix.flush()

    del matrix

    temporary_embeddings.replace(
        output_dir / "embeddings.npy"
    )

    temporary_metadata = (
        output_dir / "tiles.tmp.csv"
    )

    tile_metadata.to_csv(
        temporary_metadata,
        index=False
    )

    temporary_metadata.replace(
        output_dir / "tiles.csv"
    )

    print(
        f"Consolidated embeddings: {total}"
    )

    print(
        f"Embedding dimension: {embedding_dim}"
    )

    return tile_metadata


def build_faiss_index(
    output_dir,
    batch_size=8192
):

    output_dir = Path(output_dir)

    embeddings = np.load(
        output_dir / "embeddings.npy",
        mmap_mode="r"
    )

    metadata = pd.read_csv(
        output_dir / "tiles.csv"
    )

    if len(embeddings) != len(metadata):

        raise ValueError(
            "Embedding/metadata mismatch"
        )

    if embeddings.ndim != 2 or len(embeddings) == 0:

        raise ValueError(
            "Invalid embedding matrix"
        )

    embedding_dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(
        embedding_dim
    )

    for start in range(
        0,
        len(embeddings),
        batch_size
    ):

        end = min(
            start + batch_size,
            len(embeddings)
        )

        batch = np.ascontiguousarray(
            embeddings[start:end],
            dtype=np.float32
        )

        if not np.all(np.isfinite(batch)):

            raise ValueError("Invalid FAISS batch")

        if np.any(
            np.linalg.norm(batch, axis=1) < 1e-8
        ):

            raise ValueError("Zero embedding")

        # Restore unit norm after FP16 storage
        faiss.normalize_L2(batch)

        index.add(batch)

    if index.ntotal != len(metadata):

        raise RuntimeError(
            "FAISS index size mismatch"
        )

    temporary = (
        output_dir / "index.tmp.faiss"
    )

    faiss.write_index(
        index,
        str(temporary)
    )

    temporary.replace(
        output_dir / "index.faiss"
    )

    print(
        f"FAISS vectors: {index.ntotal}"
    )

    print(
        f"FAISS dimensions: {index.d}"
    )

    return index


def load_index(output_dir):

    output_dir = Path(output_dir)

    metadata = pd.read_csv(
        output_dir / "tiles.csv"
    )

    index = faiss.read_index(
        str(output_dir / "index.faiss")
    )

    config = json.loads(
        (
            output_dir / "index_config.json"
        ).read_text()
    )

    if index.ntotal != len(metadata):

        raise ValueError(
            "FAISS/metadata mismatch"
        )

    if index.d != config["config"]["embedding_dim"]:

        raise ValueError(
            "FAISS dimension mismatch"
        )

    if index.metric_type != faiss.METRIC_INNER_PRODUCT:

        raise ValueError(
            "Unexpected FAISS metric"
        )

    return metadata, index