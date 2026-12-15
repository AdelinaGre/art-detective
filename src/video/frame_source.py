
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class VideoFrame:

    frame_id: int
    timestamp: float
    image: np.ndarray

    original_width: int
    original_height: int

    width: int
    height: int

    scale_x: float
    scale_y: float

    source_fps: float


def resize_frame(image, max_side=640):

    h, w = image.shape[:2]

    scale = min(
        1.0,
        max_side / max(h, w)
    )

    if scale == 1.0:

        return image, 1.0, 1.0

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    return (
        resized,
        new_w / w,
        new_h / h
    )


class VideoFrameSource:

    def __init__(
        self,
        video_path,
        max_side=640
    ):

        self.video_path = Path(video_path)
        self.max_side = max_side

        if not self.video_path.exists():

            raise FileNotFoundError(
                self.video_path
            )

        self.capture = None

    def open(self):

        self.close()

        self.capture = cv2.VideoCapture(
            str(self.video_path)
        )

        if not self.capture.isOpened():

            self.close()

            raise RuntimeError(
                f"Cannot open {self.video_path}"
            )

        self.fps = float(
            self.capture.get(
                cv2.CAP_PROP_FPS
            )
        )

        if not np.isfinite(self.fps) or self.fps <= 0:

            self.close()

            raise ValueError("Invalid source FPS")

        self.frame_count = int(
            self.capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        self.width = int(
            self.capture.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )

        self.height = int(
            self.capture.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )

        self.frame_id = 0

        return self

    def metadata(self):

        return {
            "video_path": str(self.video_path),
            "fps": self.fps,
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "duration_sec": (
                self.frame_count / self.fps
            )
        }

    def read(self):

        if self.capture is None:

            raise RuntimeError(
                "Video source is not open"
            )

        success, image = self.capture.read()

        if not success:

            return None

        h, w = image.shape[:2]

        resized, sx, sy = resize_frame(
            image,
            self.max_side
        )

        rh, rw = resized.shape[:2]

        packet = VideoFrame(
            frame_id=self.frame_id,
            timestamp=self.frame_id / self.fps,
            image=resized,

            original_width=w,
            original_height=h,

            width=rw,
            height=rh,

            scale_x=sx,
            scale_y=sy,

            source_fps=self.fps
        )

        self.frame_id += 1

        return packet

    def __iter__(self):

        while True:

            packet = self.read()

            if packet is None:

                break

            yield packet

    def close(self):

        if self.capture is not None:

            self.capture.release()

            self.capture = None

    def __enter__(self):

        return self.open()

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()
