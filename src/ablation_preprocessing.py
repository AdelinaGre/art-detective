from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from preprocessing import PreprocessConfig, preprocess


def ablation_variants():
    full = PreprocessConfig(rectify=True)

    return {
        "baseline_gray": PreprocessConfig(
            gamma=False,
            clahe=False,
            gray_world=False,
            glare=False,
            rectify=False,
        ),
        "full": full,
        "without_gamma": replace(full, gamma=False),
        "without_clahe": replace(full, clahe=False),
        "without_gray_world": replace(full, gray_world=False),
        "without_glare": replace(full, glare=False),
        "without_rectification": replace(full, rectify=False),
    }


def load_bgr(path):
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(f"Imagine imposibil de citit: {path}")

    return image


def resize_gallery(image, max_side=768):
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))

    if scale == 1.0:
        return image

    return cv2.resize(
        image,
        (
            max(8, round(w * scale)),
            max(8, round(h * scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )


def extract_features(sift, image, mask, config):
    result = preprocess(
        image,
        valid_mask=mask,
        config=config,
    )

    if np.count_nonzero(result["match_mask"]) < 64:
        return None

    _, descriptors = sift.detectAndCompute(
        result["gray"],
        result["match_mask"],
    )

    return descriptors


def matching_score(query_desc, gallery_desc, matcher, ratio=0.75):
    if (
        query_desc is None
        or gallery_desc is None
        or len(query_desc) < 2
        or len(gallery_desc) < 2
    ):
        return 0

    pairs = matcher.knnMatch(
        query_desc,
        gallery_desc,
        k=2,
    )

    # Evităm ca mai multe puncte din query să voteze
    # repetat pentru același descriptor din galerie.
    matched_gallery_points = set()

    for pair in pairs:
        if len(pair) != 2:
            continue

        first, second = pair

        if first.distance < ratio * second.distance:
            matched_gallery_points.add(first.trainIdx)

    return len(matched_gallery_points)


def run_ablation(gallery, queries, query_root, nfeatures=400):
    """
    gallery:
        DataFrame cu objectID și image_path (cale completă)

    queries:
        subset FIX din manifest, exclusiv validation

    query_root:
        data/queries_compact_v1

    Returnează tabelul agregat și rezultatele per query.
    """
    if queries.empty:
        raise ValueError("Subsetul de interogări este gol.")

    if set(queries["split"]) != {"validation"}:
        raise ValueError("Ablația se face numai pe validation.")

    if gallery["objectID"].astype(str).duplicated().any():
        raise ValueError("Galeria conține objectID duplicate.")

    ids = gallery["objectID"].astype(str).tolist()

    if not set(queries["objectID"].astype(str)) <= set(ids):
        raise ValueError("Unele tablouri corecte lipsesc din galerie.")

    query_root = Path(query_root)

    # Citim o singură dată din Drive.
    gallery_images = [
        resize_gallery(load_bgr(row.image_path))
        for row in gallery.itertuples(index=False)
    ]

    query_images = []

    for row in queries.itertuples(index=False):
        image = load_bgr(query_root / row.image_path)

        mask = cv2.imread(
            str(query_root / row.mask_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if mask is None:
            raise FileNotFoundError(row.mask_path)

        query_images.append((row, image, mask))

    sift = cv2.SIFT_create(nfeatures=nfeatures)
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    all_results = []
    summaries = []

    for name, config in ablation_variants().items():
        print(f"Varianta: {name}", flush=True)

        started = perf_counter()

        # Originalele galeriei sunt deja reproduceri ale
        # tablourilor, deci nu le căutăm rama.
        gallery_config = replace(config, rectify=False)

        gallery_descriptors = [
            extract_features(
                sift,
                image,
                None,
                gallery_config,
            )
            for image in gallery_images
        ]

        gallery_seconds = perf_counter() - started
        current = []

        for row, image, mask in query_images:
            started = perf_counter()

            query_descriptors = extract_features(
                sift,
                image,
                mask,
                config,
            )

            scores = [
                matching_score(
                    query_descriptors,
                    descriptors,
                    matcher,
                )
                for descriptors in gallery_descriptors
            ]

            # Scor zero nu reprezintă o identificare.
            positive = [
                index
                for index, score in enumerate(scores)
                if score > 0
            ]

            order = sorted(
                positive,
                key=lambda index: (
                    -scores[index],
                    int(ids[index]),
                ),
            )

            ranking = [ids[index] for index in order]
            target = str(row.objectID)

            record = {
                "variant": name,
                "query_id": str(row.query_id),
                "objectID": target,
                "family": row.family,
                "area_ratio": row.area_ratio,
                "top1": int(
                    bool(ranking) and ranking[0] == target
                ),
                "top5": int(target in ranking[:5]),
                "seconds": perf_counter() - started,
                "query_keypoints": (
                    0
                    if query_descriptors is None
                    else len(query_descriptors)
                ),
            }

            current.append(record)
            all_results.append(record)

        current_df = pd.DataFrame(current)

        summaries.append({
            "variant": name,
            "queries": len(current_df),
            "top1": current_df["top1"].mean(),
            "top5": current_df["top5"].mean(),
            "seconds_per_query": current_df["seconds"].mean(),
            "gallery_seconds": gallery_seconds,
        })

    summary = pd.DataFrame(summaries)
    details = pd.DataFrame(all_results)

    return summary, details