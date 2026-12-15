import numpy as np

from .config import ClassicalConfig
from .utils import prepare_inputs

from .color import extract_color
from .lbp import extract_lbp
from .glcm import extract_glcm
from .edges import extract_edges
from .frequency import extract_fft


class ClassicalExtractor:

    def __init__(
        self,
        config=None,
        preprocess_fn=None
    ):

        self.config = (
            config or ClassicalConfig()
        )

        self.preprocess_fn = preprocess_fn

    def extract(
        self,
        image,
        valid_mask=None
    ):

        cfg = self.config

        if self.preprocess_fn is not None:

            result = self.preprocess_fn(
                image,
                valid_mask=valid_mask
            )

            image = result["image"]
            gray = result["gray"]
            mask = result["match_mask"]

        else:

            gray = None
            mask = valid_mask

        if mask is not None:

            valid_ratio = np.mean(mask > 0)

            if valid_ratio < cfg.min_valid_ratio:

                raise ValueError(
                    "Insufficient valid image area"
                )

        image, gray, mask = prepare_inputs(
            image,
            gray,
            mask,
            size=cfg.image_size
        )

        if not np.any(mask):

            raise ValueError(
                "Empty matching mask"
            )

        features = {

            "color": extract_color(
                image,
                mask,
                cfg.hsv_bins,
                cfg.lab_bins
            ),

            "lbp": extract_lbp(
                gray,
                mask,
                cfg.lbp_params
            ),

            "glcm": extract_glcm(
                gray,
                mask,
                cfg.glcm_levels,
                cfg.glcm_distances,
                cfg.glcm_angles
            ),

            "edges": extract_edges(
                gray,
                mask,
                cfg.canny_low,
                cfg.canny_high,
                cfg.orientation_bins
            ),

            "fft": extract_fft(
                gray,
                mask,
                cfg.fft_radial_bins,
                cfg.fft_angular_bins
            )
        }

        for name, vector in features.items():

            if not np.all(np.isfinite(vector)):

                raise ValueError(
                    f"Invalid descriptor: {name}"
                )

        return features