"""Extracted unchanged from 02_query_generation.ipynb; BGR uint8 images."""
import cv2
import numpy as np

# Original notebook cell 17 (zero-based)
def adjust_gamma(image, gamma=1.0):

    if gamma <= 0:
        raise ValueError("Gamma must be positive")

    table = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ])

    table = np.clip(table, 0, 255).astype(np.uint8)

    return cv2.LUT(image, table)

# Original notebook cell 19 (zero-based)
def adjust_brightness(image, beta=0):

    result = image.astype(np.float32) + beta

    return np.clip(result, 0, 255).astype(np.uint8)

# Original notebook cell 21 (zero-based)
def adjust_contrast(image, alpha=1.0):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    mean = float(np.mean(gray))

    result = (
        alpha * (image.astype(np.float32) - mean)
        + mean
    )

    return np.clip(result, 0, 255).astype(np.uint8)

# Original notebook cell 23 (zero-based)
def apply_color_cast(
    image,
    strength=0.15,
    mode="warm"
):

    if mode == "warm":

        gains = np.array([
            1.0 - strength,
            1.0,
            1.0 + strength
        ])

    elif mode == "cool":

        gains = np.array([
            1.0 + strength,
            1.0,
            1.0 - strength
        ])

    else:
        raise ValueError("Unknown color cast mode")

    result = image.astype(np.float32) * gains

    return np.clip(result, 0, 255).astype(np.uint8)

# Original notebook cell 25 (zero-based)
def apply_shadow_gradient(
    image,
    strength=0.4,
    angle=45
):

    h, w = image.shape[:2]

    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)

    xx, yy = np.meshgrid(x, y)

    theta = np.deg2rad(angle)

    gradient = (
        xx * np.cos(theta)
        + yy * np.sin(theta)
    )

    gradient = (
        (gradient - gradient.min())
        / (np.ptp(gradient) + 1e-8)
    )

    mask = 1.0 - strength * gradient

    result = (
        image.astype(np.float32)
        * mask[:, :, np.newaxis]
    )

    return np.clip(result, 0, 255).astype(np.uint8)

# Original notebook cell 27 (zero-based)
def apply_glare(
    image,
    rng,
    strength=0.6,
    sigma_ratio=0.15,
    center=None
):

    h, w = image.shape[:2]

    if center is None:

        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))

    else:

        cx, cy = center

    sigma = max(1.0, sigma_ratio * min(h, w))

    yy, xx = np.ogrid[:h, :w]

    gaussian = np.exp(
        -(
            (xx - cx) ** 2
            + (yy - cy) ** 2
        ) / (2 * sigma ** 2)
    )

    mask = strength * gaussian

    mask = mask[:, :, np.newaxis]

    result = (
        image.astype(np.float32) * (1 - mask)
        + 255.0 * mask
    )

    metadata = {
        "glare_center_x": cx,
        "glare_center_y": cy,
        "glare_strength": strength,
        "glare_sigma_ratio": sigma_ratio
    }

    return (
        np.clip(result, 0, 255).astype(np.uint8),
        metadata
    )

# Original notebook cell 29 (zero-based)
LIGHTING_CONFIG = {

    "train": {
        "gamma_dark": [1.2, 1.5, 1.8],
        "gamma_bright": [0.85, 0.65, 0.45],
        "brightness": [20, 40, 60],
        "contrast_low": [0.85, 0.7, 0.55],
        "contrast_high": [1.15, 1.3, 1.5],
        "color_cast": [0.1, 0.2, 0.3],
        "shadow": [0.2, 0.4, 0.6],
        "glare": [0.3, 0.5, 0.7]
    },

    "validation": {
        "gamma_dark": [1.25, 1.55, 1.9],
        "gamma_bright": [0.88, 0.68, 0.48],
        "brightness": [18, 38, 58],
        "contrast_low": [0.88, 0.72, 0.58],
        "contrast_high": [1.18, 1.35, 1.55],
        "color_cast": [0.12, 0.22, 0.32],
        "shadow": [0.22, 0.42, 0.62],
        "glare": [0.32, 0.52, 0.75]
    },

    "test": {
        "gamma_dark": [1.3, 1.7, 2.1],
        "gamma_bright": [0.9, 0.7, 0.5],
        "brightness": [15, 35, 55],
        "contrast_low": [0.9, 0.75, 0.6],
        "contrast_high": [1.2, 1.4, 1.6],
        "color_cast": [0.15, 0.25, 0.35],
        "shadow": [0.25, 0.45, 0.65],
        "glare": [0.35, 0.55, 0.8]
    }
}

# Original notebook cell 29 (zero-based)
SEVERITY_LEVELS = {
    "mild": 0,
    "moderate": 1,
    "severe": 2
}

# Original notebook cell 31 (zero-based)
def apply_lighting(
    image,
    augmentation,
    severity,
    split,
    rng
):

    config = LIGHTING_CONFIG[split]
    level = SEVERITY_LEVELS[severity]

    metadata = {
        "augmentation": augmentation,
        "severity": severity,
        "split": split
    }

    if augmentation == "clean":

        result = image.copy()

    elif augmentation in ["gamma_dark", "gamma_bright"]:

        gamma = config[augmentation][level]

        result = adjust_gamma(image, gamma)

        metadata["gamma"] = gamma

    elif augmentation in ["brightness_dark", "brightness_bright"]:

        beta = config["brightness"][level]

        if augmentation == "brightness_dark":
            beta = -beta

        result = adjust_brightness(image, beta)

        metadata["beta"] = beta

    elif augmentation in ["contrast_low", "contrast_high"]:

        alpha = config[augmentation][level]

        result = adjust_contrast(image, alpha)

        metadata["alpha"] = alpha

    elif augmentation in ["color_warm", "color_cool"]:

        strength = config["color_cast"][level]

        mode = augmentation.split("_")[1]

        result = apply_color_cast(
            image,
            strength=strength,
            mode=mode
        )

        metadata.update({
            "strength": strength,
            "color_mode": mode
        })

    elif augmentation == "shadow":

        strength = config["shadow"][level]

        angle = float(rng.uniform(0, 360))

        result = apply_shadow_gradient(
            image,
            strength=strength,
            angle=angle
        )

        metadata.update({
            "strength": strength,
            "shadow_angle": angle
        })

    elif augmentation == "glare":

        strength = config["glare"][level]

        sigma_ratio = float(rng.uniform(0.10, 0.20))

        result, glare_metadata = apply_glare(
            image,
            rng=rng,
            strength=strength,
            sigma_ratio=sigma_ratio
        )

        metadata.update(glare_metadata)

    else:

        raise ValueError(
            f"Unknown augmentation: {augmentation}"
        )

    return result, metadata

# Original notebook cell 32 (zero-based)
LIGHTING_TYPES = [
    "gamma_dark",
    "gamma_bright",
    "brightness_dark",
    "brightness_bright",
    "contrast_low",
    "contrast_high",
    "color_warm",
    "color_cool",
    "shadow",
    "glare"
]

# Original notebook cell 50 (zero-based)
def apply_combined_lighting(
    image,
    augmentations,
    severity,
    split,
    rng
):

    result = image.copy()
    history = []

    for augmentation in augmentations:

        result, info = apply_lighting(
            result,
            augmentation=augmentation,
            severity=severity,
            split=split,
            rng=rng
        )

        history.append(info)

    return result, history

# Original notebook cell 51 (zero-based)
LIGHTING_SCENARIOS = {

    "Dim museum lighting": [
        "gamma_dark",
        "color_warm",
        "shadow"
    ],

    "Bright artificial lighting": [
        "brightness_bright",
        "color_cool",
        "glare"
    ],

    "Poor exposure": [
        "brightness_dark",
        "contrast_low"
    ],

    "Uneven gallery lighting": [
        "color_warm",
        "shadow",
        "glare"
    ],

    "Strong directional lighting": [
        "contrast_high",
        "shadow",
        "glare"
    ]
}
