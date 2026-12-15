
from dataclasses import dataclass

import time
import cv2
import numpy as np

from src.video.localization import (
    project_frame_polygon,
    valid_polygon
)


@dataclass
class TrackingConfig:

    max_corners: int = 200

    quality_level: float = 0.01

    min_distance: int = 7

    block_size: int = 7

    lk_window_size: int = 21

    lk_max_level: int = 3

    fb_threshold: float = 1.5

    ransac_threshold: float = 3.0

    min_tracking_points: int = 12

    min_inlier_ratio: float = 0.50

    replenish_below: int = 60

    min_area_scale: float = 0.5

    max_area_scale: float = 2.0


@dataclass
class TrackingResult:

    success: bool

    polygon: object

    homography: object

    points: object

    tracked_points: int

    inliers: int

    inlier_ratio: float

    fb_error: float

    latency_ms: float

    reason: str


class OpticalFlowTracker:

    def __init__(self, config=None):

        self.cfg = config or TrackingConfig()

        self.reset()

    def reset(self):

        self.previous_gray = None

        self.previous_points = None

        self.H = None

        self.polygon = None

        self.object_id = None

        self.active = False

    @staticmethod
    def grayscale(image):

        if image.ndim == 3:

            return cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

        return image.copy()

    def detect_points(self, gray, mask=None):

        return cv2.goodFeaturesToTrack(

            gray,

            maxCorners=self.cfg.max_corners,

            qualityLevel=self.cfg.quality_level,

            minDistance=self.cfg.min_distance,

            blockSize=self.cfg.block_size,

            mask=mask
        )

    def initialize(
        self,
        image,
        homography,
        object_id
    ):

        self.reset()

        gray = self.grayscale(image)

        points = self.detect_points(gray)

        if (
            points is None
            or len(points) < self.cfg.min_tracking_points
        ):

            return False

        H = np.asarray(
            homography,
            dtype=np.float64
        )

        if H.shape != (3, 3):
            return False

        if not np.isfinite(H).all():
            return False

        if abs(np.linalg.det(H)) < 1e-12:
            return False

        h, w = gray.shape

        polygon = project_frame_polygon(
            H,
            w,
            h
        )

        if not valid_polygon(polygon):
            return False

        self.previous_gray = gray

        self.previous_points = points

        self.H = H.copy()

        self.polygon = polygon

        self.object_id = str(object_id)

        self.active = True

        return True

    def failure(self, reason, start):

        self.active = False

        return TrackingResult(

            success=False,

            polygon=None,

            homography=None,

            points=None,

            tracked_points=0,

            inliers=0,

            inlier_ratio=0.0,

            fb_error=float("nan"),

            latency_ms=(
                time.perf_counter() - start
            ) * 1000,

            reason=reason
        )

    def replenish(self, gray, points):

        if len(points) >= self.cfg.replenish_below:

            return points

        mask = np.full(
            gray.shape,
            255,
            dtype=np.uint8
        )

        for point in points.reshape(-1, 2):

            x, y = np.rint(point).astype(int)

            cv2.circle(
                mask,
                (x, y),
                self.cfg.min_distance,
                0,
                -1
            )

        new_points = self.detect_points(
            gray,
            mask=mask
        )

        if new_points is None:
            return points

        combined = np.concatenate(
            [points, new_points],
            axis=0
        )

        return combined[:self.cfg.max_corners]

    def update(self, image):

        start = time.perf_counter()

        cfg = self.cfg

        if not self.active:

            return self.failure(
                "tracker_inactive",
                start
            )

        current_gray = self.grayscale(image)

        if current_gray.shape != self.previous_gray.shape:

            return self.failure(
                "resolution_changed",
                start
            )

        lk_params = {

            "winSize": (
                cfg.lk_window_size,
                cfg.lk_window_size
            ),

            "maxLevel": cfg.lk_max_level,

            "criteria": (

                cv2.TERM_CRITERIA_EPS
                | cv2.TERM_CRITERIA_COUNT,

                30,

                0.01
            )
        }

        # Forward optical flow

        next_points, status_forward, _ = (
            cv2.calcOpticalFlowPyrLK(

                self.previous_gray,

                current_gray,

                self.previous_points,

                None,

                **lk_params
            )
        )

        if next_points is None:

            return self.failure(
                "forward_flow_failed",
                start
            )

        forward_valid = (

            status_forward.ravel().astype(bool)

            & np.isfinite(
                next_points.reshape(-1, 2)
            ).all(axis=1)
        )

        old = self.previous_points[
            forward_valid
        ]

        new = next_points[
            forward_valid
        ]

        if len(new) < cfg.min_tracking_points:

            return self.failure(
                "insufficient_forward_points",
                start
            )

        # Backward optical flow

        back_points, status_backward, _ = (
            cv2.calcOpticalFlowPyrLK(

                current_gray,

                self.previous_gray,

                new,

                None,

                **lk_params
            )
        )

        if back_points is None:

            return self.failure(
                "backward_flow_failed",
                start
            )

        fb_errors = np.linalg.norm(

            old.reshape(-1, 2)

            - back_points.reshape(-1, 2),

            axis=1
        )

        valid = (

            status_backward.ravel().astype(bool)

            & np.isfinite(fb_errors)

            & (fb_errors <= cfg.fb_threshold)
        )

        old_good = old[valid]

        new_good = new[valid]

        h, w = current_gray.shape

        xy = new_good.reshape(-1, 2)

        inside = (

            (xy[:, 0] >= 0)

            & (xy[:, 0] < w)

            & (xy[:, 1] >= 0)

            & (xy[:, 1] < h)
        )

        old_good = old_good[inside]

        new_good = new_good[inside]

        if len(new_good) < cfg.min_tracking_points:

            return self.failure(
                "insufficient_consistent_points",
                start
            )

        # Estimate inter-frame homography

        G, inlier_mask = cv2.findHomography(

            old_good.reshape(-1, 2),

            new_good.reshape(-1, 2),

            cv2.RANSAC,

            cfg.ransac_threshold
        )

        if G is None or inlier_mask is None:

            return self.failure(
                "homography_failed",
                start
            )

        inliers = inlier_mask.ravel().astype(bool)

        n_inliers = int(inliers.sum())

        inlier_ratio = (
            n_inliers / len(new_good)
        )

        if n_inliers < cfg.min_tracking_points:

            return self.failure(
                "insufficient_inliers",
                start
            )

        if inlier_ratio < cfg.min_inlier_ratio:

            return self.failure(
                "low_inlier_ratio",
                start
            )

        # Compose transformations

        try:

            H_new = self.H @ np.linalg.inv(G)

        except np.linalg.LinAlgError:

            return self.failure(
                "singular_homography",
                start
            )

        if not np.isfinite(H_new).all():

            return self.failure(
                "invalid_homography",
                start
            )

        if abs(H_new[2, 2]) > 1e-12:

            H_new /= H_new[2, 2]

        polygon = project_frame_polygon(
            H_new,
            w,
            h
        )

        if not valid_polygon(polygon):

            return self.failure(
                "invalid_polygon",
                start
            )

        old_area = abs(
            cv2.contourArea(self.polygon)
        )

        new_area = abs(
            cv2.contourArea(polygon)
        )

        area_scale = new_area / max(old_area, 1)

        if not (
            cfg.min_area_scale
            <= area_scale
            <= cfg.max_area_scale
        ):

            return self.failure(
                "unstable_polygon_area",
                start
            )

        tracked = new_good[inliers].reshape(
            -1, 1, 2
        )

        # Update tracking state

        self.previous_gray = current_gray

        self.previous_points = self.replenish(
            current_gray,
            tracked
        )

        self.H = H_new

        self.polygon = polygon

        return TrackingResult(

            success=True,

            polygon=polygon.copy(),

            homography=H_new.copy(),

            points=tracked.copy(),

            tracked_points=len(new_good),

            inliers=n_inliers,

            inlier_ratio=inlier_ratio,

            fb_error=float(
                fb_errors[valid][inside].mean()
            ),

            latency_ms=(
                time.perf_counter() - start
            ) * 1000,

            reason="tracking_success"
        )
