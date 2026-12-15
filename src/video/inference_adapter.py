
from dataclasses import dataclass
from typing import Tuple

import time
import torch


@dataclass
class AdaptiveInferenceConfig:

    candidate_levels: Tuple[int, ...] = (5, 10, 20)

    top_k: int = 5

    min_early_inliers: int = 15

    min_early_inlier_ratio: float = 0.35

    confidence_margin: float = 0.05

    candidate_score_margin: float = 0.03


class VideoInferenceAdapter:

    def __init__(self, pipeline, config=None):

        self.pipeline = pipeline

        self.cfg = (
            config or AdaptiveInferenceConfig()
        )

        self.levels = tuple(
            sorted(set(self.cfg.candidate_levels))
        )

        if not self.levels or self.levels[0] < 1:
            raise ValueError("Invalid candidate levels")

    # ====================================================
    # 1. GEOMETRIC RANKING
    # ====================================================

    @staticmethod
    def rank_candidates(candidates):

        return sorted(
            candidates,

            key=lambda r: (
                not r["valid"],

                -r["inliers"]
                if r["valid"]
                else 0,

                -r["similarity"]
            )
        )

    # ====================================================
    # 2. EARLY STOPPING
    # ====================================================

    def reliable_match(self, ranking):

        if not ranking:

            return False

        best = ranking[0]

        if not best["valid"]:

            return False

        if best["inliers"] < self.cfg.min_early_inliers:

            return False

        if (
            best["inlier_ratio"]
            < self.cfg.min_early_inlier_ratio
        ):

            return False

        required_confidence = min(
            1.0,
            self.pipeline.threshold
            + self.cfg.confidence_margin
        )

        if best["confidence"] < required_confidence:

            return False

        if len(ranking) > 1:

            second_score = max(
                c["confidence"]
                for c in ranking[1:]
            )

            margin = (
                best["confidence"]
                - second_score
            )

            if margin < self.cfg.candidate_score_margin:

                return False

        return True

    # ====================================================
    # 3. ADAPTIVE INFERENCE
    # ====================================================

    def predict(self, image):

        p = self.pipeline

        with p.lock:

            start = time.perf_counter()

            # Preprocessing
            fragment = p.preprocess(image)

            t1 = time.perf_counter()

            # CNN + FAISS only once
            original_n = p.n_candidates

            try:

                p.n_candidates = self.levels[-1]

                candidates = p.retrieve(fragment)

            finally:

                p.n_candidates = original_n

            t2 = time.perf_counter()

            # Query SIFT only once
            features = p.query_sift(fragment)

            t3 = time.perf_counter()

            verified = []

            previous_limit = 0

            stop_reason = "maximum_candidates"

            # Incremental verification
            for level in self.levels:

                current_limit = min(
                    level,
                    len(candidates)
                )

                new_candidates = candidates[
                    previous_limit:current_limit
                ]

                for candidate in new_candidates:

                    geometry = p.verify(
                        features,
                        candidate["objectID"]
                    )

                    result = dict(
                        candidate,
                        **geometry
                    )

                    result["confidence"] = p.score(
                        result
                    )

                    result["image_path"] = str(
                        p.images[result["objectID"]]
                    )

                    result["museum_url"] = (
                        "https://www.metmuseum.org/"
                        "art/collection/search/"
                        + result["objectID"]
                    )

                    verified.append(result)

                previous_limit = current_limit

                ranking = self.rank_candidates(
                    verified
                )

                if self.reliable_match(ranking):

                    stop_reason = "reliable_match"

                    break

                if current_limit == len(candidates):

                    break

            ranking = self.rank_candidates(
                verified
            )

            best = ranking[0] if ranking else None

            confidence = p.score(best)

            accepted = bool(
                best is not None
                and confidence >= p.threshold
            )

            if p.device.type == "cuda":

                torch.cuda.synchronize()

            end = time.perf_counter()

            return {

                "accepted": accepted,

                "best_candidate": best,

                "identified_painting": (
                    best if accepted else None
                ),

                "confidence": confidence,

                "threshold": p.threshold,

                "polygon": (
                    best.get("polygon")
                    if accepted and best
                    else None
                ),

                "top5": ranking[:self.cfg.top_k],

                "ranking": ranking,

                "input_image": fragment,

                "retrieved_candidates":
                    len(candidates),

                "verified_candidates":
                    len(verified),

                "stop_reason": stop_reason,

                "latency_ms":
                    (end - start) * 1000,

                "timings": {

                    "preprocessing_ms":
                        (t1 - start) * 1000,

                    "cnn_faiss_ms":
                        (t2 - t1) * 1000,

                    "query_sift_ms":
                        (t3 - t2) * 1000,

                    "verification_ms":
                        (end - t3) * 1000
                },

                "message": (
                    "Painting identified"
                    if accepted
                    else "No reliable painting match found"
                )
            }
