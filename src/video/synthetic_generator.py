
import json
import hashlib

from pathlib import Path
from dataclasses import asdict

import cv2
import numpy as np
import pandas as pd

from src.video.synthetic_config import SyntheticVideoConfig


class SyntheticVideoGenerator:

    def __init__(self, config=None):

        self.cfg = config or SyntheticVideoConfig()

    # ====================================================
    # 1. DETERMINISTIC RANDOM GENERATOR
    # ====================================================

    def _rng(self, object_id, scenario):

        key = f"{self.cfg.seed}:{object_id}:{scenario}"

        digest = hashlib.sha256(
            key.encode()
        ).digest()

        seed = int.from_bytes(
            digest[:8],
            byteorder="little"
        )

        return np.random.default_rng(seed)

    # ====================================================
    # 2. SMOOTH TEMPORAL INTERPOLATION
    # ====================================================

    @staticmethod
    def smoothstep(t):

        return t * t * (3 - 2 * t)

    # ====================================================
    # 3. SCENARIO PARAMETERS
    # ====================================================

    def parameters(self, scenario, t, phase=0.0):

        cfg = self.cfg
        s = self.smoothstep(t)

        params = {
            "area_ratio": cfg.initial_area_ratio,
            "cx": 0.5,
            "cy": 0.5,
            "rotation": 0.0,
            "perspective": 0.0,
            "gamma": 1.0,
            "blur": 1
        }

        if scenario == "static":
            pass

        elif scenario == "zoom_in":

            params["area_ratio"] = (
                cfg.max_area_ratio
                + s * (
                    cfg.min_area_ratio
                    - cfg.max_area_ratio
                )
            )

        elif scenario == "zoom_out":

            params["area_ratio"] = (
                cfg.min_area_ratio
                + s * (
                    cfg.max_area_ratio
                    - cfg.min_area_ratio
                )
            )

        elif scenario == "pan_horizontal":

            params["cx"] = 0.2 + 0.6 * s

        elif scenario == "pan_vertical":

            params["cy"] = 0.2 + 0.6 * s

        elif scenario == "rotation":

            params["rotation"] = (
                -cfg.max_rotation_deg
                + 2 * cfg.max_rotation_deg * s
            )

        elif scenario == "perspective":

            params["perspective"] = (
                cfg.perspective_strength
                * np.sin(2 * np.pi * t)
            )

        elif scenario == "illumination":

            params["gamma"] = (
                cfg.min_gamma
                + s * (
                    cfg.max_gamma
                    - cfg.min_gamma
                )
            )

        elif scenario == "motion_blur":

            strength = abs(
                np.sin(2 * np.pi * t)
            )

            params["blur"] = int(
                1 + strength
                * (cfg.max_blur_kernel - 1)
            )

        elif scenario == "camera_shake":

            params["cx"] += (
                cfg.shake_amplitude
                * np.sin(2 * np.pi * 8 * t + phase)
            )

            params["cy"] += (
                cfg.shake_amplitude
                * np.cos(2 * np.pi * 11 * t + phase)
            )

            params["rotation"] = (
                3 * np.sin(2 * np.pi * 6 * t)
            )

        elif scenario == "combined":

            params["area_ratio"] = (
                0.15 + 0.20 * s
            )

            params["cx"] = (
                0.5 + 0.12 * np.sin(2 * np.pi * t)
            )

            params["cy"] = (
                0.5 + 0.08 * np.cos(2 * np.pi * t)
            )

            params["rotation"] = (
                10 * np.sin(2 * np.pi * t)
            )

            params["perspective"] = (
                0.05 * np.sin(2 * np.pi * t)
            )

            params["gamma"] = (
                1.0 + 0.4 * np.sin(2 * np.pi * t)
            )

            params["blur"] = int(
                1 + 6 * abs(np.sin(4 * np.pi * t))
            )

        else:

            raise ValueError(
                f"Unknown scenario: {scenario}"
            )

        # Motion blur kernel must be odd
        if params["blur"] % 2 == 0:
            params["blur"] += 1

        return params

    # ====================================================
    # 4. SOURCE FRAGMENT GEOMETRY
    # ====================================================

    def source_polygon(self, image, params):

        h, w = image.shape[:2]

        output_aspect = (
            self.cfg.width / self.cfg.height
        )

        # Requested fragment area
        target_area = (
            params["area_ratio"] * w * h
        )

        crop_w = np.sqrt(
            target_area * output_aspect
        )

        crop_h = np.sqrt(
            target_area / output_aspect
        )

        # Ensure fragment fits the original painting
        fit = min(
            1.0,
            0.96 * w / crop_w,
            0.96 * h / crop_h
        )

        crop_w *= fit
        crop_h *= fit

        # Rectangle centered at origin
        polygon = np.array([
            [-crop_w / 2, -crop_h / 2],
            [ crop_w / 2, -crop_h / 2],
            [ crop_w / 2,  crop_h / 2],
            [-crop_w / 2,  crop_h / 2]
        ], dtype=np.float64)

        # Perspective distortion
        p = params["perspective"]

        polygon[0, 0] += p * crop_w
        polygon[1, 0] -= p * crop_w

        polygon[0, 1] += p * crop_h
        polygon[1, 1] -= p * crop_h

        # Rotation
        theta = np.deg2rad(
            params["rotation"]
        )

        rotation_matrix = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])

        polygon = polygon @ rotation_matrix.T

        # Keep transformed polygon inside painting
        span = np.ptp(polygon, axis=0)

        fit = min(
            1.0,
            0.98 * (w - 1) / max(span[0], 1),
            0.98 * (h - 1) / max(span[1], 1)
        )

        polygon *= fit

        # Valid center range
        min_x = -polygon[:, 0].min()
        max_x = w - 1 - polygon[:, 0].max()

        min_y = -polygon[:, 1].min()
        max_y = h - 1 - polygon[:, 1].max()

        cx = min_x + params["cx"] * (max_x - min_x)
        cy = min_y + params["cy"] * (max_y - min_y)

        polygon += np.array([cx, cy])

        return polygon.astype(np.float32)

    # ====================================================
    # 5. PHOTOMETRIC TRANSFORMATIONS
    # ====================================================

    @staticmethod
    def apply_gamma(image, gamma):

        if abs(gamma - 1.0) < 1e-6:
            return image

        lut = np.clip(
            (
                np.arange(256, dtype=np.float32)
                / 255.0
            ) ** gamma * 255,
            0,
            255
        ).astype(np.uint8)

        return cv2.LUT(image, lut)

    @staticmethod
    def apply_motion_blur(image, kernel_size):

        if kernel_size <= 1:
            return image

        kernel = np.zeros(
            (kernel_size, kernel_size),
            dtype=np.float32
        )

        kernel[kernel_size // 2, :] = (
            1.0 / kernel_size
        )

        return cv2.filter2D(
            image,
            -1,
            kernel
        )

    # ====================================================
    # 6. GENERATE ONE FRAME
    # ====================================================

    def render_frame(self, image, params):

        polygon = self.source_polygon(
            image,
            params
        )

        destination = np.array([
            [0, 0],
            [self.cfg.width - 1, 0],
            [
                self.cfg.width - 1,
                self.cfg.height - 1
            ],
            [0, self.cfg.height - 1]
        ], dtype=np.float32)

        # Painting -> frame
        H = cv2.getPerspectiveTransform(
            polygon,
            destination
        )

        frame = cv2.warpPerspective(
            image,
            H,
            (self.cfg.width, self.cfg.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )

        frame = self.apply_gamma(
            frame,
            params["gamma"]
        )

        frame = self.apply_motion_blur(
            frame,
            params["blur"]
        )

        # Frame -> original painting
        H_inverse = np.linalg.inv(H)

        h, w = image.shape[:2]

        actual_area_ratio = (
            abs(cv2.contourArea(polygon))
            / (w * h)
        )

        return {
            "frame": frame,
            "polygon": polygon,
            "H_painting_to_frame": H,
            "H_frame_to_painting": H_inverse,
            "visible_area_ratio": actual_area_ratio
        }

    # ====================================================
    # 7. GENERATE COMPLETE VIDEO
    # ====================================================

    def generate(
        self,
        image_path,
        object_id,
        scenario,
        output_dir,
        split="validation",
        overwrite=False
    ):

        image_path = Path(image_path)
        output_dir = Path(output_dir)

        clips_dir = output_dir / "clips"
        gt_dir = output_dir / "ground_truth"

        clips_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        gt_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        video_id = f"{object_id}_{scenario}"

        video_path = clips_dir / f"{video_id}.mp4"
        gt_path = gt_dir / f"{video_id}.csv"

        source_hash = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        config_payload = {
            "config": asdict(self.cfg),
            "source_sha256": source_hash,
            "scenario": scenario
        }

        signature = hashlib.sha256(
            json.dumps(
                config_payload,
                sort_keys=True
            ).encode()
        ).hexdigest()

        signature_path = (
            gt_dir / f"{video_id}.signature"
        )

        # Resume without regenerating valid outputs
        if (
            not overwrite
            and video_path.exists()
            and gt_path.exists()
            and signature_path.exists()
            and signature_path.read_text() == signature
        ):

            gt = pd.read_csv(gt_path)

            capture = cv2.VideoCapture(
                str(video_path)
            )

            frame_count = int(
                capture.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            capture.release()

            if (
                len(gt) == self.cfg.n_frames
                and frame_count == self.cfg.n_frames
            ):

                return self._record(
                    video_id,
                    object_id,
                    scenario,
                    split,
                    video_path,
                    gt_path,
                    "SKIPPED"
                )

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Cannot read {image_path}"
            )

        rng = self._rng(object_id, scenario)

        phase = rng.uniform(
            0,
            2 * np.pi
        )

        temp_video = clips_dir / f"{video_id}.tmp.mp4"
        temp_gt = gt_dir / f"{video_id}.tmp.csv"

        writer = cv2.VideoWriter(
            str(temp_video),
            cv2.VideoWriter_fourcc(*self.cfg.codec),
            self.cfg.fps,
            (self.cfg.width, self.cfg.height)
        )

        if not writer.isOpened():
            writer.release()
            raise RuntimeError("Cannot initialize VideoWriter")

        rows = []

        try:

            for frame_id in range(self.cfg.n_frames):

                t = frame_id / max(
                    self.cfg.n_frames - 1,
                    1
                )

                params = self.parameters(
                    scenario,
                    t,
                    phase
                )

                result = self.render_frame(
                    image,
                    params
                )

                writer.write(result["frame"])

                rows.append({
                    "video_id": video_id,
                    "objectID": str(object_id),
                    "split": split,
                    "scenario": scenario,
                    "frame_id": frame_id,
                    "timestamp": frame_id / self.cfg.fps,

                    "visible_area_ratio":
                        result["visible_area_ratio"],

                    "polygon": json.dumps(
                        result["polygon"].tolist()
                    ),

                    "H_painting_to_frame": json.dumps(
                        result["H_painting_to_frame"].tolist()
                    ),

                    "H_frame_to_painting": json.dumps(
                        result["H_frame_to_painting"].tolist()
                    ),

                    **params
                })

        finally:

            writer.release()

        # Verify output before publishing
        capture = cv2.VideoCapture(str(temp_video))

        actual_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        capture.release()

        if actual_frames != self.cfg.n_frames:

            raise RuntimeError(
                f"Expected {self.cfg.n_frames} frames, "
                f"got {actual_frames}"
            )

        pd.DataFrame(rows).to_csv(
            temp_gt,
            index=False
        )

        temp_video.replace(video_path)
        temp_gt.replace(gt_path)

        signature_path.write_text(signature)

        return self._record(
            video_id,
            object_id,
            scenario,
            split,
            video_path,
            gt_path,
            "GENERATED"
        )

    # ====================================================
    # 8. MANIFEST RECORD
    # ====================================================

    def _record(
        self,
        video_id,
        object_id,
        scenario,
        split,
        video_path,
        gt_path,
        status
    ):

        return {
            "video_id": video_id,
            "objectID": str(object_id),
            "scenario": scenario,
            "split": split,
            "video_path": str(video_path),
            "ground_truth_path": str(gt_path),
            "fps": self.cfg.fps,
            "width": self.cfg.width,
            "height": self.cfg.height,
            "duration_sec": self.cfg.duration_sec,
            "n_frames": self.cfg.n_frames,
            "status": status
        }
