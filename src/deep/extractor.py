from contextlib import nullcontext

import cv2
import numpy as np
import torch

from torch import nn
from torch.nn import functional as F

from torchvision.models import (
    convnext_tiny,
    ConvNeXt_Tiny_Weights
)

from .config import CNNConfig

from ..classical.utils import prepare_inputs


class CNNExtractor:

    def __init__(
        self,
        config=None,
        preprocess_fn=None,
        device=None
    ):

        self.config = config or CNNConfig()
        self.preprocess_fn = preprocess_fn

        if device is None:

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        self.use_amp = (
            self.config.use_amp
            and self.device.type == "cuda"
        )

        self.model = self._load_model()

        self.mean = torch.tensor(
            self.config.mean,
            dtype=torch.float32,
            device=self.device
        ).view(1, 3, 1, 1)

        self.std = torch.tensor(
            self.config.std,
            dtype=torch.float32,
            device=self.device
        ).view(1, 3, 1, 1)


    def _load_model(self):

        if self.config.model_name != "convnext_tiny":
            raise ValueError("Unsupported CNN architecture")

        weights = ConvNeXt_Tiny_Weights[
            self.config.weights_name
        ]

        model = convnext_tiny(
            weights=weights
        )

        # Remove ImageNet classification layer
        model.classifier[2] = nn.Identity()

        model.requires_grad_(False)

        model = model.to(self.device)

        model.eval()

        return model


    def _prepare_image(
        self,
        image,
        valid_mask=None
    ):

        if image is None or image.size == 0:
            raise ValueError("Empty input image")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected BGR image")

        if self.preprocess_fn is not None:

            result = self.preprocess_fn(
                image,
                valid_mask=valid_mask
            )

            image = result["image"]
            valid_mask = result["match_mask"]

        if valid_mask is not None:

            if valid_mask.shape != image.shape[:2]:
                raise ValueError("Mask shape mismatch")

            valid_ratio = np.mean(
                valid_mask > 0
            )

            if valid_ratio < self.config.min_valid_ratio:

                raise ValueError(
                    "Insufficient valid image area"
                )

            # Replace invalid pixels with median color
            valid = valid_mask > 0

            image = image.copy()

            median_color = np.median(
                image[valid],
                axis=0
            ).astype(image.dtype)

            image[~valid] = median_color

        # Preserve aspect ratio
        image, _, _ = prepare_inputs(
            image,
            mask=valid_mask,
            size=self.config.image_size
        )

        # OpenCV BGR -> CNN RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        return image


    @torch.inference_mode()
    def extract_batch(
        self,
        images,
        valid_masks=None
    ):

        images = list(images)

        if len(images) == 0:

            return np.empty(
                (0, self.config.embedding_dim),
                dtype=np.float32
            )

        if valid_masks is None:

            valid_masks = [None] * len(images)

        if len(images) != len(valid_masks):

            raise ValueError(
                "Image/mask count mismatch"
            )

        outputs = []

        batch_size = self.config.batch_size

        for start in range(
            0,
            len(images),
            batch_size
        ):

            end = min(
                start + batch_size,
                len(images)
            )

            prepared = [

                self._prepare_image(image, mask)

                for image, mask in zip(
                    images[start:end],
                    valid_masks[start:end]
                )
            ]

            batch = np.stack(prepared)

            batch = torch.from_numpy(batch)

            batch = batch.permute(
                0, 3, 1, 2
            ).contiguous()

            batch = batch.to(
                self.device,
                dtype=torch.float32
            )

            batch = batch / 255.0

            # ImageNet normalization
            batch = (
                batch - self.mean
            ) / self.std

            amp_context = (

                torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                )

                if self.use_amp

                else nullcontext()
            )

            with amp_context:

                embeddings = self.model(batch)

            # Normalize in float32
            embeddings = F.normalize(
                embeddings.float(),
                p=2,
                dim=1
            )

            embeddings = (
                embeddings.cpu().numpy()
            )

            if embeddings.shape[1] != self.config.embedding_dim:

                raise ValueError(
                    "Unexpected embedding dimension"
                )

            if not np.all(np.isfinite(embeddings)):

                raise ValueError(
                    "Invalid CNN embedding"
                )

            if np.any(
                np.linalg.norm(embeddings, axis=1) < 1e-8
            ):
                raise ValueError("Zero CNN embedding")

            outputs.append(embeddings)

        return np.concatenate(
            outputs,
            axis=0
        )


    def extract(
        self,
        image,
        valid_mask=None
    ):

        embeddings = self.extract_batch(
            [image],
            [valid_mask]
        )

        return embeddings[0]