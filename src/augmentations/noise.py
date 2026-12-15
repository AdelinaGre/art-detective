"""Extracted unchanged from 02_query_generation.ipynb; BGR uint8 images."""
import cv2
import numpy as np

# Original notebook cell 83 (zero-based)
NOISE_TYPES = [
    "gaussian_blur",
    "gaussian_noise",
    "salt_pepper"
]

# Original notebook cell 83 (zero-based)
SEVERITY_LEVELS = [
    "mild",
    "moderate",
    "severe"
]

# Original notebook cell 83 (zero-based)
NOISE_CONFIG = {
    "train": {
        "gaussian_blur": {
            "mild": 1.0,
            "moderate": 2.0,
            "severe": 3.5
        },
        "gaussian_noise": {
            "mild": 5,
            "moderate": 15,
            "severe": 30
        },
        "salt_pepper": {
            "mild": 0.005,
            "moderate": 0.02,
            "severe": 0.05
        }
    },

    "validation": {
        "gaussian_blur": {
            "mild": 1.2,
            "moderate": 2.3,
            "severe": 3.8
        },
        "gaussian_noise": {
            "mild": 7,
            "moderate": 18,
            "severe": 33
        },
        "salt_pepper": {
            "mild": 0.007,
            "moderate": 0.025,
            "severe": 0.055
        }
    },

    "test": {
        "gaussian_blur": {
            "mild": 1.5,
            "moderate": 2.7,
            "severe": 4.5
        },
        "gaussian_noise": {
            "mild": 10,
            "moderate": 22,
            "severe": 40
        },
        "salt_pepper": {
            "mild": 0.01,
            "moderate": 0.03,
            "severe": 0.08
        }
    }
}

# Original notebook cell 84 (zero-based)
def apply_gaussian_blur(image, sigma):

    if sigma <= 0:
        raise ValueError("Sigma must be positive")

    # Kernel covers approximately ±3 sigma
    kernel_size = 2 * int(np.ceil(3 * sigma)) + 1

    blurred = cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma
    )

    metadata = {
        "sigma": float(sigma),
        "kernel_size": kernel_size
    }

    return blurred, metadata

# Original notebook cell 85 (zero-based)
def apply_gaussian_noise(
    image,
    sigma,
    rng,
    mean=0.0
):

    noise = rng.normal(
        loc=mean,
        scale=sigma,
        size=image.shape
    ).astype(np.float32)

    noisy = image.astype(np.float32) + noise

    noisy = np.clip(
        noisy,
        0,
        255
    ).astype(np.uint8)

    metadata = {
        "mean": float(mean),
        "sigma": float(sigma),
        "sampled_noise_std": float(noise.std())
    }

    return noisy, metadata

# Original notebook cell 86 (zero-based)
def apply_salt_pepper(
    image,
    amount,
    rng,
    salt_ratio=0.5
):

    if not 0 <= amount <= 1:
        raise ValueError("Invalid noise amount")

    if not 0 <= salt_ratio <= 1:
        raise ValueError("Invalid salt ratio")

    h, w = image.shape[:2]

    result = image.copy()

    total_pixels = h * w

    n_corrupted = int(
        round(amount * total_pixels)
    )

    indices = rng.choice(
        total_pixels,
        size=n_corrupted,
        replace=False
    )

    n_salt = int(
        round(n_corrupted * salt_ratio)
    )

    salt_indices = indices[:n_salt]
    pepper_indices = indices[n_salt:]

    result[
        salt_indices // w,
        salt_indices % w
    ] = 255

    result[
        pepper_indices // w,
        pepper_indices % w
    ] = 0

    metadata = {
        "amount": float(amount),
        "salt_ratio": float(salt_ratio),
        "salt_pixels": len(salt_indices),
        "pepper_pixels": len(pepper_indices),
        "selected_pixels": n_corrupted
    }

    return result, metadata

# Original notebook cell 89 (zero-based)
def apply_noise(
    image,
    augmentation,
    severity,
    split,
    rng
):

    if split == "unseen":
        split = "test"

    if split not in NOISE_CONFIG:
        raise ValueError(f"Unknown split: {split}")

    if augmentation not in NOISE_TYPES:
        raise ValueError(
            f"Unknown augmentation: {augmentation}"
        )

    if severity not in SEVERITY_LEVELS:
        raise ValueError(
            f"Unknown severity: {severity}"
        )

    parameter = NOISE_CONFIG[
        split
    ][augmentation][severity]

    if augmentation == "gaussian_blur":

        result, metadata = apply_gaussian_blur(
            image,
            sigma=parameter
        )

    elif augmentation == "gaussian_noise":

        result, metadata = apply_gaussian_noise(
            image,
            sigma=parameter,
            rng=rng
        )

    else:

        result, metadata = apply_salt_pepper(
            image,
            amount=parameter,
            rng=rng
        )

    metadata.update({
        "augmentation": augmentation,
        "severity": severity,
        "split": split
    })

    return result, metadata
