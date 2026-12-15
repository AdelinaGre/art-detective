import cv2
import numpy as np


EPS = 1e-10


def l1_normalize(vector):

    vector = np.asarray(
        vector,
        dtype=np.float32
    )

    return vector / (vector.sum() + EPS)


def prepare_inputs(
    image,
    gray=None,
    mask=None,
    size=128
):

    if gray is None:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    if mask is None:

        mask = np.ones(
            gray.shape,
            dtype=np.uint8
        )

    mask = (mask > 0).astype(np.uint8)

    if image.shape[:2] != gray.shape:
        raise ValueError("Image/gray shape mismatch")

    if gray.shape != mask.shape:
        raise ValueError("Gray/mask shape mismatch")

    # Preserve aspect ratio
    height, width = gray.shape

    factor = size / max(height, width)

    new_width = max(1, round(width * factor))
    new_height = max(1, round(height * factor))

    interpolation = (
        cv2.INTER_AREA
        if factor < 1
        else cv2.INTER_LINEAR
    )

    image = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation
    )

    gray = cv2.resize(
        gray,
        (new_width, new_height),
        interpolation=interpolation
    )

    mask = cv2.resize(
        mask,
        (new_width, new_height),
        interpolation=cv2.INTER_NEAREST
    )

    top = (size - new_height) // 2
    bottom = size - new_height - top

    left = (size - new_width) // 2
    right = size - new_width - left

    image = cv2.copyMakeBorder(
        image, top, bottom, left, right,
        cv2.BORDER_REPLICATE
    )

    gray = cv2.copyMakeBorder(
        gray, top, bottom, left, right,
        cv2.BORDER_REPLICATE
    )

    mask = cv2.copyMakeBorder(
        mask, top, bottom, left, right,
        cv2.BORDER_CONSTANT,
        value=0
    )

    return image, gray, mask


def erode_mask(mask, radius=1):

    size = 2 * radius + 1

    kernel = np.ones(
        (size, size),
        dtype=np.uint8
    )

    return cv2.erode(
        mask.astype(np.uint8),
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )


def fill_invalid(gray, mask):

    valid = mask > 0

    result = gray.astype(np.float32).copy()

    if not np.any(valid):
        return np.zeros_like(result)

    result[~valid] = np.median(
        result[valid]
    )

    return result