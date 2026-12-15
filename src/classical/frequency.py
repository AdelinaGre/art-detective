import numpy as np

from .utils import (
    l1_normalize,
    fill_invalid
)


def extract_fft(
    gray,
    mask,
    radial_bins=8,
    angular_bins=12
):

    image = fill_invalid(
        gray,
        mask
    )

    height, width = image.shape

    valid = mask > 0

    if not np.any(valid):

        return np.zeros(
            radial_bins + angular_bins,
            dtype=np.float32
        )

    # Remove DC component
    image -= image[valid].mean()

    # Reduce boundary discontinuities
    window = np.outer(
        np.hanning(height),
        np.hanning(width)
    )

    image *= window

    spectrum = np.fft.fftshift(
        np.fft.fft2(image)
    )

    magnitude = np.abs(spectrum)

    power = magnitude ** 2

    power[
        height // 2,
        width // 2
    ] = 0

    y, x = np.indices(
        (height, width)
    )

    x = x - width // 2
    y = y - height // 2

    radius = np.sqrt(
        x ** 2 + y ** 2
    )

    radius /= max(
        radius.max(), 1
    )

    angle = np.arctan2(y, x) % np.pi

    radial_energy, _ = np.histogram(
        radius.flatten(),
        bins=radial_bins,
        range=(0, 1),
        weights=power.flatten()
    )

    angular_energy, _ = np.histogram(
        angle.flatten(),
        bins=angular_bins,
        range=(0, np.pi),
        weights=power.flatten()
    )

    descriptor = np.concatenate([
        l1_normalize(radial_energy),
        l1_normalize(angular_energy)
    ])

    return l1_normalize(descriptor)