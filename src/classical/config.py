from dataclasses import dataclass, field


@dataclass
class ClassicalConfig:

    seed: int = 42

    # Multi-scale tiling
    tile_scales: tuple = (0.15, 0.25, 0.40)
    tile_overlap: float = 0.50
    min_tile_size: int = 32

    # Descriptor input
    image_size: int = 128
    min_valid_ratio: float = 0.50

    # Color histograms
    hsv_bins: tuple = (12, 4, 4)
    lab_bins: tuple = (8, 8, 8)

    # Local Binary Patterns
    lbp_params: tuple = (
        (8, 1),
        (16, 2),
        (24, 3)
    )

    # GLCM
    glcm_levels: int = 32
    glcm_distances: tuple = (1, 3)
    glcm_angles: tuple = (
        0.0,
        0.7853981634,
        1.5707963268,
        2.3561944902
    )

    # Edge descriptors
    canny_low: int = 50
    canny_high: int = 150
    orientation_bins: int = 18

    # Fourier descriptors
    fft_radial_bins: int = 8
    fft_angular_bins: int = 12

    # Retrieval
    top_k: int = 5
    distance_batch_size: int = 8192

    weights: dict = field(
        default_factory=lambda: {
            "color": 0.20,
            "lbp": 0.20,
            "glcm": 0.20,
            "edges": 0.20,
            "fft": 0.20
        }
    )