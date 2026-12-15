
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def resolve_path(value, root):

    path = Path(str(value))

    if not path.is_absolute():
        path = Path(root) / path

    if not path.exists():
        raise FileNotFoundError(path)

    return path


def load_query(
    row,
    root,
    image_column="image_path",
    mask_column="mask_path"
):

    image_path = resolve_path(
        row[image_column],
        root
    )

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            f"Cannot read image: {image_path}"
        )

    mask = None

    mask_value = row.get(mask_column)

    if mask_value is not None and pd.notna(mask_value):

        mask_path = resolve_path(
            mask_value,
            root
        )

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            raise ValueError(
                f"Cannot read mask: {mask_path}"
            )

        if mask.shape != image.shape[:2]:
            raise ValueError(
                "Image and mask dimensions differ"
            )

    return image, mask


def normalize_ranking(ranking):

    if not isinstance(ranking, pd.DataFrame):
        return list(ranking)

    for column in [
        "objectID",
        "object_id",
        "painting_id"
    ]:

        if column in ranking.columns:

            return (
                ranking[column]
                .astype(str)
                .drop_duplicates()
                .tolist()
            )

    raise ValueError(
        f"Unknown ranking schema: {ranking.columns.tolist()}"
    )


def make_retrieval_adapter(
    extractor,
    retriever,
    descriptor,
    query_root,
    image_column="image_path",
    mask_column="mask_path",
    image_format="bgr"
):

    def retrieve(row, top_k):

        image, mask = load_query(
            row,
            root=query_root,
            image_column=image_column,
            mask_column=mask_column
        )

        if image_format == "rgb":

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

        features = extractor.extract(
            image,
            valid_mask=mask
        )

        ranking = retriever.search(
            features,
            top_k=top_k,
            descriptor=descriptor
        )

        return normalize_ranking(ranking)

    return retrieve
