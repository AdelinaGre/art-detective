
from dataclasses import dataclass

from collections import deque

from concurrent.futures import ThreadPoolExecutor

import time
import numpy as np

from src.video.quality import FrameQualityEvaluator

from src.video.sampler import (
    AdaptiveFrameSampler,
    SamplingConfig
)

from src.video.temporal_fusion import (
    TemporalScoreFusion,
    TemporalFusionConfig
)

from src.video.tracker import OpticalFlowTracker

from src.video.scene_change import SceneChangeDetector

from src.video.localization import homography_from_polygon


@dataclass
class EngineConfig:

    max_buffer_frames: int = 240

    max_result_age_sec: float = 7.0

    max_tracking_age_sec: float = 8.0

    bootstrap_interval_sec: float = 0.5

    min_stable_predictions: int = 2

    max_interval_sec: float = 3.0

    max_catchup_frames: int = 210


class RealTimeVideoEngine:

    def __init__(
        self,
        adapter,
        config=None
    ):

        self.adapter = adapter

        self.cfg = config or EngineConfig()

        self.quality = FrameQualityEvaluator()

        self.sampler = AdaptiveFrameSampler(

            SamplingConfig(

                min_interval_sec=1.0,

                max_interval_sec=self.cfg.max_interval_sec,

                recovery_interval_sec=0.5
            )
        )

        self.fusion = TemporalScoreFusion(

            TemporalFusionConfig(

                min_stable_predictions=(
                    self.cfg.min_stable_predictions
                )
            )
        )

        self.tracker = OpticalFlowTracker()

        self.scene_detector = SceneChangeDetector()

        self.executor = ThreadPoolExecutor(

            max_workers=1,

            thread_name_prefix="art_inference"
        )

        self.future = None

        self.pending_job = None

        self.closed = False

        self.reset()

    # ====================================================
    # STATE MANAGEMENT
    # ====================================================

    def reset(self):

        self.scene_generation = (

            getattr(self, "scene_generation", -1) + 1
        )

        self.sampler.reset()

        self.fusion.reset()

        self.tracker.reset()

        self.scene_detector.reset()

        self.frame_buffer = deque(

            maxlen=self.cfg.max_buffer_frames
        )

        self.latest_result = None

        self.latest_recognition_timestamp = None

        self.last_tracking_init_timestamp = None

        self.last_error = None

        self.latest_result_generation = None

        self.stats = {

            "frames": 0,

            "submitted_inferences": 0,

            "completed_inferences": 0,

            "discarded_results": 0,

            "inference_errors": 0,

            "scene_changes": 0,

            "tracking_successes": 0,

            "tracking_failures": 0,

            "tracking_initializations": 0
        }

    def reset_scene(self):

        self.scene_generation += 1

        self.sampler.reset()

        self.fusion.reset()

        self.tracker.reset()

        self.frame_buffer.clear()

        self.latest_result = None

        self.latest_recognition_timestamp = None

        self.last_tracking_init_timestamp = None

        self.latest_result_generation = None

        self.stats["scene_changes"] += 1

        # Do not start a second worker while an old job runs.
        # Its result will be discarded when completed.

    # ====================================================
    # ASYNCHRONOUS INFERENCE
    # ====================================================

    def submit(self, packet):

        if self.closed or self.future is not None:

            return False

        self.pending_job = {

            "frame_id": packet.frame_id,

            "timestamp": packet.timestamp,

            "generation": self.scene_generation,

            "submitted_at": time.perf_counter(),

            "image": packet.image.copy()
        }

        self.future = self.executor.submit(

            self.adapter.predict,

            self.pending_job["image"]
        )

        self.stats["submitted_inferences"] += 1

        return True

    # ====================================================
    # TRACKING INITIALIZATION
    # ====================================================

    def initialize_tracking(
        self,
        result,
        job,
        current_packet
    ):

        best = result["best_candidate"] or {}

        if not result["accepted"]:

            return False

        if not best.get("valid", False):

            return False

        polygon = result.get("polygon")

        if polygon is None:

            return False

        source_image = job["image"]

        h, w = source_image.shape[:2]

        inference_image = result["input_image"]

        if inference_image.shape[:2] != (h, w):

            return False

        try:

            H = homography_from_polygon(

                polygon,

                w,

                h
            )

        except (ValueError, TypeError):

            return False

        # Build a temporary tracker.
        # Keep the current tracker if catch-up fails.

        candidate_tracker = OpticalFlowTracker()

        initialized = candidate_tracker.initialize(

            source_image,

            H,

            best["objectID"]
        )

        if not initialized:

            return False

        intermediate = [

            (fid, timestamp, image)

            for fid, timestamp, image in self.frame_buffer

            if fid > job["frame_id"]
        ]

        expected_count = (

            current_packet.frame_id
            - job["frame_id"]
        )

        if len(intermediate) != expected_count:

            return False

        if len(intermediate) > self.cfg.max_catchup_frames:

            return False

        for _, _, image in intermediate:

            update = candidate_tracker.update(image)

            if not update.success:

                return False

        self.tracker = candidate_tracker

        self.last_tracking_init_timestamp = (

            current_packet.timestamp
        )

        self.stats["tracking_initializations"] += 1

        return True

    # ====================================================
    # CONSUME COMPLETED INFERENCE
    # ====================================================

    def poll(self, packet):

        if self.future is None:

            return None

        if not self.future.done():

            return None

        future = self.future

        job = self.pending_job

        self.future = None

        self.pending_job = None

        try:

            result = future.result()

        except Exception as exc:

            self.stats["inference_errors"] += 1

            self.last_error = repr(exc)

            return {

                "event": "inference_error",

                "error": self.last_error
            }

        self.stats["completed_inferences"] += 1

        age = (

            packet.timestamp
            - job["timestamp"]
        )

        if (

            job["generation"] != self.scene_generation

            or age > self.cfg.max_result_age_sec

        ):

            self.stats["discarded_results"] += 1

            return {

                "event": "stale_result",

                "age_sec": age
            }

        self.latest_result = result

        self.latest_result_generation = (

            self.scene_generation
        )

        self.latest_recognition_timestamp = (

            packet.timestamp
        )

        state = self.fusion.update(

            result,

            timestamp=packet.timestamp
        )

        initialized = False

        if result["accepted"]:

            best = result["best_candidate"] or {}

            predicted_id = str(best.get("objectID"))

            # Avoid attaching another painting's geometry
            # to an already stable identity.

            if (

                state["stable_id"] is None

                or predicted_id == state["stable_id"]

            ):

                initialized = self.initialize_tracking(

                    result,

                    job,

                    packet
                )

        elif state["stable_id"] is None:

            self.tracker.reset()

        return {

            "event": "recognition_completed",

            "accepted": result["accepted"],

            "objectID": (

                result["best_candidate"] or {}

            ).get("objectID"),

            "confidence": result["confidence"],

            "latency_ms": result["latency_ms"],

            "verified_candidates": (

                result["verified_candidates"]
            ),

            "source_frame_id": job["frame_id"],

            "completion_frame_id": packet.frame_id,

            "result_age_sec": age,

            "wall_latency_ms": (

                time.perf_counter()

                - job["submitted_at"]

            ) * 1000,

            "tracking_initialized": initialized
        }

    # ====================================================
    # MAIN FRAME PROCESSING
    # ====================================================

    def process(self, packet):

        if self.closed:

            raise RuntimeError("Engine is closed")

        start = time.perf_counter()

        self.stats["frames"] += 1

        # 1. Scene change detection

        scene = self.scene_detector.update(

            packet.image,

            packet.timestamp
        )

        if scene.changed:

            self.reset_scene()

        # 2. Store frame for delayed inference catch-up

        self.frame_buffer.append((

            packet.frame_id,

            packet.timestamp,

            packet.image.copy()
        ))

        # 3. Track current frame

        tracking_latency = 0.0

        if self.tracker.active:

            tracking_result = self.tracker.update(

                packet.image
            )

            tracking_latency = (

                tracking_result.latency_ms
            )

            if tracking_result.success:

                self.stats["tracking_successes"] += 1

            else:

                self.stats["tracking_failures"] += 1

        # 4. Collect asynchronous recognition result

        event = self.poll(packet)

        # 5. Expire old temporal information

        expired = self.fusion.expire(

            packet.timestamp
        )

        if expired:

            self.tracker.reset()

            self.latest_result = None

        # 6. Periodic tracking refresh

        if (

            self.tracker.active

            and self.last_tracking_init_timestamp
            is not None

            and (

                packet.timestamp
                - self.last_tracking_init_timestamp

            ) > self.cfg.max_tracking_age_sec

        ):

            self.tracker.reset()

        # 7. Quality assessment

        quality = self.quality.evaluate(

            packet.image
        )

        # 8. Adaptive sampling

        # During bootstrap, do not wait three seconds
        # for another recognition of a static painting.

        if self.fusion.stable_id is None:

            self.sampler.cfg.max_interval_sec = (

                self.cfg.bootstrap_interval_sec
            )

        else:

            self.sampler.cfg.max_interval_sec = (

                self.cfg.max_interval_sec
            )

        decision = self.sampler.decide(

            packet,

            quality,

            tracking_lost=not self.tracker.active,

            inference_busy=self.future is not None
        )

        submitted = False

        if decision.selected:

            submitted = self.submit(packet)

        # 9. Current temporal state

        state = self.fusion.snapshot(

            packet.timestamp,

            accepted=self.fusion.rejected_count == 0
        )

        stable_id = state["stable_id"]

        tracking_id = (

            self.tracker.object_id

            if self.tracker.active

            else None
        )

        # Prevent mismatched identity and geometry.

        if (

            stable_id is not None

            and tracking_id is not None

            and stable_id != tracking_id

        ):

            self.tracker.reset()

            tracking_id = None

        polygon = (

            self.tracker.polygon.copy()

            if self.tracker.active

            else None
        )

        best = (

            self.latest_result["best_candidate"]

            if self.latest_result

            else None
        ) or {}

        elapsed = (

            time.perf_counter() - start

        ) * 1000

        return {

            "frame_id": packet.frame_id,

            "timestamp": packet.timestamp,

            "scene_generation": self.scene_generation,

            "scene_changed": scene.changed,

            "scene_score": scene.scene_score,

            "quality_score": quality.quality_score,

            "quality_accepted": quality.accepted,

            "sampling_reason": decision.reason,

            "inference_submitted": submitted,

            "inference_busy": self.future is not None,

            "event": event,

            "status": state["status"],

            "stable_id": stable_id,

            "stable_score": state["stable_score"],

            "raw_prediction": best.get("objectID"),

            "confidence": (

                self.latest_result["confidence"]

                if self.latest_result

                else None
            ),

            "temporal_top5": state["temporal_top5"],

            "tracking_active": self.tracker.active,

            "tracking_id": tracking_id,

            "polygon": polygon,

            "tracking_latency_ms": tracking_latency,

            "processing_latency_ms": elapsed
        }

    # ====================================================
    # CLEANUP
    # ====================================================

    def close(self):

        if self.closed:

            return

        self.closed = True

        self.executor.shutdown(

            wait=True,

            cancel_futures=True
        )

        self.future = None

        self.pending_job = None

        self.frame_buffer.clear()

    def __enter__(self):

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.close()
