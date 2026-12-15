from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessConfig:
    gamma: bool = True
    clahe: bool = True
    gray_world: bool = True
    glare: bool = True
    rectify: bool = False

    gamma_target: float = 0.45
    gamma_min: float = 0.60
    gamma_max: float = 1.70

    clahe_clip: float = 2.0
    clahe_grid: int = 8

    glare_min_value: int = 235
    glare_max_saturation: int = 45

    min_quad_area: float = 0.25
    min_quad_valid_coverage: float = 0.60
    max_rectified_side: int = 768


def weighted_gray(image):
    """
    OpenCV BGR -> grayscale:
    aproximativ 0.114*B + 0.587*G + 0.299*R.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def prepare_valid_mask(image, valid_mask=None):
    if (
        image is None
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 8
    ):
        raise ValueError("Imaginea trebuie să fie BGR uint8, minimum 8x8.")

    if valid_mask is None:
        return np.full(image.shape[:2], 255, dtype=np.uint8)

    if valid_mask.shape != image.shape[:2]:
        raise ValueError("Masca și imaginea au dimensiuni diferite.")

    mask = np.where(valid_mask > 0, 255, 0).astype(np.uint8)

    if not np.any(mask):
        raise ValueError("Masca geometrică nu conține pixeli valizi.")

    return mask


def detect_glare(image, valid_mask, config):
    """
    Estimează reflexiile din imaginea brută:
    intensitate mare + saturație mică.

    Este o euristică: și vopseaua albă poate fi selectată.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    samples = value[valid_mask > 0]

    otsu_threshold, _ = cv2.threshold(
        samples.reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    threshold = max(
        config.glare_min_value,
        int(otsu_threshold),
    )

    candidate = (
        (value >= threshold)
        & (saturation <= config.glare_max_saturation)
        & (valid_mask > 0)
    ).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )

    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_CLOSE,
        kernel,
    )

    candidate = cv2.dilate(
        candidate,
        kernel,
        iterations=1,
    )

    candidate[valid_mask == 0] = 0

    return candidate, {
        "step": "glare",
        "otsu_threshold": float(otsu_threshold),
        "used_threshold": threshold,
        "fraction_of_valid": float(
            np.count_nonzero(candidate)
            / np.count_nonzero(valid_mask)
        ),
    }


def automatic_gamma(image, statistics_mask, config):
    """
    Gamma estimată din mediana histogramei grayscale.
    y = x ** gamma

    Imagine întunecată -> gamma sub 1.
    Imagine luminoasă -> gamma peste 1.
    """
    gray = weighted_gray(image)
    pixels = gray[statistics_mask > 0]

    histogram = np.bincount(pixels, minlength=256)
    cumulative = np.cumsum(histogram)

    median_level = int(
        np.searchsorted(cumulative, pixels.size * 0.5)
    )

    median_normalized = median_level / 255.0

    if median_level <= 1 or median_level >= 254:
        gamma = 1.0
        reason = "extreme_median_no_reliable_correction"
    else:
        gamma = float(
            np.log(config.gamma_target)
            / np.log(median_normalized)
        )
        gamma = float(
            np.clip(
                gamma,
                config.gamma_min,
                config.gamma_max,
            )
        )
        reason = "histogram_median"

    table = np.clip(
        (np.arange(256, dtype=np.float64) / 255.0)
        ** gamma * 255.0,
        0,
        255,
    ).astype(np.uint8)

    result = cv2.LUT(image, table)

    return result, {
        "step": "gamma",
        "gamma": gamma,
        "median_before": median_level,
        "reason": reason,
    }


def apply_clahe(image, statistics_mask, config):
    """
    CLAHE pe luminanța L din Lab.

    OpenCV CLAHE nu primește mască. Umplem temporar
    zonele excluse cu mediana luminanței pentru a reduce
    influența fundalului negru asupra histogramelor locale.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].copy()

    median = int(np.median(luminance[statistics_mask > 0]))
    luminance[statistics_mask == 0] = median

    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip,
        tileGridSize=(
            config.clahe_grid,
            config.clahe_grid,
        ),
    )

    lab[:, :, 0] = clahe.apply(luminance)
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return result, {
        "step": "clahe",
        "clip_limit": config.clahe_clip,
        "grid": config.clahe_grid,
    }


def apply_gray_world(image, statistics_mask):
    pixels = image[statistics_mask > 0].astype(np.float32)
    means = pixels.mean(axis=0)

    target = float(means.mean())

    gains = np.clip(
        target / np.maximum(means, 1.0),
        0.70,
        1.40,
    )

    result = np.clip(
        image.astype(np.float32) * gains,
        0,
        255,
    ).astype(np.uint8)

    return result, {
        "step": "gray_world",
        "gains_bgr": gains.tolist(),
    }


def order_quad(points):
    """
    Ordine ciclică a colțurilor, începând aproximativ
    cu cel din stânga-sus. Evită atribuirea aceluiași
    colț de două ori prin metode sumă/diferență.
    """
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = points.mean(axis=0)

    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0],
    )

    points = points[np.argsort(angles)]

    start = int(np.argmin(points.sum(axis=1)))
    return np.roll(points, -start, axis=0)


def supported_sides(quad, lines, tolerance):
    """
    Numără laturile patrulaterului susținute de
    cel puțin un segment Hough aproximativ coliniar.
    """
    if lines is None:
        return 0

    count = 0

    for index in range(4):
        a = quad[index]
        b = quad[(index + 1) % 4]

        edge = b - a
        length = float(np.linalg.norm(edge))

        if length < 1:
            continue

        direction = edge / length
        found = False

        for line in lines.reshape(-1, 4):
            p = line[:2].astype(np.float32)
            q = line[2:].astype(np.float32)

            segment = q - p
            segment_length = float(np.linalg.norm(segment))

            if segment_length < 0.20 * length:
                continue

            alignment = abs(
                float(np.dot(direction, segment / segment_length))
            )

            if alignment < np.cos(np.deg2rad(12)):
                continue

            delta = np.stack([p - a, q - a])

            distances = np.abs(
                delta[:, 0] * direction[1]
                - delta[:, 1] * direction[0]
            )

            projections = delta @ direction
            overlap = (
                min(length, float(projections.max()))
                - max(0.0, float(projections.min()))
            )

            if (
                distances.max() <= tolerance
                and overlap >= 0.20 * length
            ):
                found = True
                break

        count += int(found)

    return count


def detect_quad(image, valid_mask, config):
    gray = weighted_gray(image)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 150)

    # Nu folosim marginea măștii sintetice ca ramă.
    interior = cv2.erode(
        valid_mask,
        np.ones((5, 5), np.uint8),
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    edges[interior == 0] = 0

    h, w = gray.shape
    scale = min(h, w)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(15, int(scale * 0.08)),
        minLineLength=max(12, int(scale * 0.15)),
        maxLineGap=max(3, int(scale * 0.03)),
    )

    line_map = np.zeros_like(gray)

    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(
                line_map,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                255,
                2,
            )

    kernel = np.ones((3, 3), np.uint8)
    candidates = []

    for binary in (edges, line_map):
        closed = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
        )

        contours, _ = cv2.findContours(
            closed,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        for contour in contours:
            perimeter = cv2.arcLength(contour, True)

            polygon = cv2.approxPolyDP(
                contour,
                0.02 * perimeter,
                True,
            )

            if len(polygon) != 4:
                continue

            if not cv2.isContourConvex(polygon):
                continue

            area = float(cv2.contourArea(polygon))

            if area < config.min_quad_area * h * w:
                continue

            quad = order_quad(polygon.reshape(4, 2))

            # Excludem contururile lipite de marginea imaginii.
            if (
                np.any(quad[:, 0] <= 2)
                or np.any(quad[:, 0] >= w - 3)
                or np.any(quad[:, 1] <= 2)
                or np.any(quad[:, 1] >= h - 3)
            ):
                continue

            region = np.zeros_like(gray)
            cv2.fillConvexPoly(
                region,
                np.round(quad).astype(np.int32),
                255,
            )

            coverage = (
                np.count_nonzero(
                    (region > 0) & (valid_mask > 0)
                )
                / np.count_nonzero(valid_mask)
            )

            if coverage < config.min_quad_valid_coverage:
                continue

            support = supported_sides(
                quad,
                lines,
                tolerance=max(3.0, scale * 0.015),
            )

            if support < 3:
                continue

            candidates.append((area, quad))

    info = {
        "step": "quad_detection",
        "hough_lines": 0 if lines is None else len(lines),
        "accepted_candidates": len(candidates),
    }

    if not candidates:
        info["reason"] = "no_reliable_quad"
        return None, info

    _, quad = max(candidates, key=lambda item: item[0])
    info["quad"] = quad.tolist()

    return quad, info


def rectify_image(image, valid_mask, glare_mask, quad, config):
    tl, tr, br, bl = quad

    width = max(
        np.linalg.norm(tr - tl),
        np.linalg.norm(br - bl),
    )

    height = max(
        np.linalg.norm(bl - tl),
        np.linalg.norm(br - tr),
    )

    factor = min(
        1.0,
        config.max_rectified_side / max(width, height),
    )

    width = max(8, int(round(width * factor)))
    height = max(8, int(round(height * factor)))

    destination = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.float32,
    )

    H = cv2.getPerspectiveTransform(
        quad.astype(np.float32),
        destination,
    )

    result = cv2.warpPerspective(
        image,
        H,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    def warp_mask(mask):
        return cv2.warpPerspective(
            mask,
            H,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    return result, warp_mask(valid_mask), warp_mask(glare_mask), H


def preprocess(image, valid_mask=None, config=None):
    """
    Returnează:
        image: imagine BGR normalizată
        gray: grayscale ponderat
        valid_mask: suport geometric
        glare_mask: reflexii estimate
        match_mask: valid_mask minus glare_mask
        homography: input -> output, sau identitate
        log: lista pașilor aplicați

    Nu modifică imaginea primită.
    Nu utilizează homografiile adevărate din metadatele
    generatorului pentru a inversa perturbarea.
    """
    config = config or PreprocessConfig()

    valid = prepare_valid_mask(image, valid_mask)
    result = image.copy()
    log = []

    if config.glare:
        glare, info = detect_glare(result, valid, config)
        log.append(info)
    else:
        glare = np.zeros_like(valid)
        log.append({"step": "glare", "applied": False})

    H = np.eye(3, dtype=np.float64)

    if config.rectify:
        quad, info = detect_quad(result, valid, config)
        log.append(info)

        if quad is not None:
            warped, new_valid, new_glare, candidate_H = rectify_image(
                result, valid, glare, quad, config
            )

            if np.count_nonzero(new_valid) >= 64:
                result = warped
                valid = new_valid
                glare = new_glare
                H = candidate_H

                log.append({
                    "step": "rectification",
                    "applied": True,
                    "output_hw": list(result.shape[:2]),
                })
            else:
                log.append({
                    "step": "rectification",
                    "applied": False,
                    "reason": "insufficient_valid_pixels",
                })
        else:
            log.append({
                "step": "rectification",
                "applied": False,
                "reason": "no_reliable_quad",
            })
    else:
        log.append({
            "step": "rectification",
            "applied": False,
            "reason": "disabled",
        })

    match_mask = np.where(
        (valid > 0) & (glare == 0),
        255,
        0,
    ).astype(np.uint8)

    if np.count_nonzero(match_mask) >= 64:
        statistics_mask = match_mask
    else:
        # Pentru normalizare putem folosi suportul geometric.
        # Masca de matching NU este relaxată automat.
        statistics_mask = valid
        log.append({
            "step": "statistics_mask",
            "fallback": "valid_mask",
            "reason": "too_few_non_glare_pixels",
        })

    if config.gamma:
        result, info = automatic_gamma(
            result, statistics_mask, config
        )
        log.append(info)

    if config.clahe:
        result, info = apply_clahe(
            result, statistics_mask, config
        )
        log.append(info)

    if config.gray_world:
        result, info = apply_gray_world(
            result, statistics_mask
        )
        log.append(info)

    result[valid == 0] = 0

    gray = weighted_gray(result)

    log.append({
        "step": "weighted_grayscale",
        "valid_pixels": int(np.count_nonzero(valid)),
        "matching_pixels": int(np.count_nonzero(match_mask)),
    })

    return {
        "image": result,
        "gray": gray,
        "valid_mask": valid,
        "glare_mask": glare,
        "match_mask": match_mask,
        "homography": H,
        "log": log,
    }
