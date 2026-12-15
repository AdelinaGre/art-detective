
from dataclasses import dataclass


@dataclass
class TemporalFusionConfig:

    alpha: float = 0.4

    missing_decay: float = 0.8

    min_score: float = 0.05

    min_stable_predictions: int = 3

    switch_margin: float = 0.08

    max_rejected_updates: int = 2

    max_history_age_sec: float = 5.0

    top_k: int = 5


class TemporalScoreFusion:

    def __init__(self, config=None):

        self.cfg = (
            config or TemporalFusionConfig()
        )

        self.reset()

    # ====================================================
    # 1. RESET TEMPORAL STATE
    # ====================================================

    def reset(self):

        self.scores = {}

        self.metadata = {}

        self.stable_id = None

        self.pending_id = None

        self.pending_count = 0

        self.rejected_count = 0

        self.last_accepted_timestamp = None

        self.update_count = 0

    # ====================================================
    # 2. EXPIRE OLD RECOGNITION
    # ====================================================

    def expire(self, timestamp):

        if self.last_accepted_timestamp is None:

            return False

        age = (
            timestamp
            - self.last_accepted_timestamp
        )

        if age > self.cfg.max_history_age_sec:

            self.reset()

            return True

        return False

    # ====================================================
    # 3. UPDATE TEMPORAL SCORES
    # ====================================================

    def update(self, result, timestamp):

        cfg = self.cfg

        self.expire(timestamp)

        self.update_count += 1

        # Do not reinforce rejected predictions
        if not result["accepted"]:

            self.rejected_count += 1

            for oid in list(self.scores):

                self.scores[oid] *= cfg.missing_decay

            self.pending_id = None
            self.pending_count = 0

            if (
                self.rejected_count
                >= cfg.max_rejected_updates
            ):

                self.reset()

            return self.snapshot(
                timestamp,
                accepted=False
            )

        self.rejected_count = 0

        self.last_accepted_timestamp = timestamp

        candidates = result["top5"]

        current_ids = {
            str(c["objectID"])
            for c in candidates
        }

        # Decay missing candidates
        for oid in list(self.scores):

            if oid not in current_ids:

                self.scores[oid] *= cfg.missing_decay

        # EMA for current candidates
        for candidate in candidates:

            oid = str(candidate["objectID"])

            current_score = float(
                candidate["confidence"]
            )

            if oid not in self.scores:

                self.scores[oid] = (
                    cfg.alpha * current_score
                )

            else:

                previous = self.scores[oid]

                self.scores[oid] = (

                    cfg.alpha * current_score

                    + (1 - cfg.alpha) * previous
                )

            self.metadata[oid] = dict(candidate)

        # Remove negligible scores
        for oid in list(self.scores):

            if self.scores[oid] < cfg.min_score:

                self.scores.pop(oid, None)

                self.metadata.pop(oid, None)

        # =================================================
        # 4. PREDICTION STABILIZATION
        # =================================================

        ranking = self.ranking()

        if not ranking:

            return self.snapshot(timestamp)

        leader = ranking[0]["objectID"]

        raw_best = str(
            result["best_candidate"]["objectID"]
        )

        # Count only consistent current observations
        if leader != raw_best:

            self.pending_id = None

            self.pending_count = 0

        elif leader == self.pending_id:

            self.pending_count += 1

        else:

            self.pending_id = leader

            self.pending_count = 1

        if self.stable_id is None:

            if (
                self.pending_count
                >= cfg.min_stable_predictions
            ):

                self.stable_id = leader

        elif leader != self.stable_id:

            leader_score = self.scores.get(
                leader,
                0.0
            )

            stable_score = self.scores.get(
                self.stable_id,
                0.0
            )

            margin = leader_score - stable_score

            if (

                margin >= cfg.switch_margin

                and self.pending_count
                >= cfg.min_stable_predictions
            ):

                self.stable_id = leader

        return self.snapshot(timestamp)

    # ====================================================
    # 5. TEMPORAL RANKING
    # ====================================================

    def ranking(self):

        ranked_ids = sorted(

            self.scores,

            key=self.scores.get,

            reverse=True
        )

        return [

            {

                **self.metadata.get(oid, {}),

                "objectID": oid,

                "temporal_score":
                    self.scores[oid]
            }

            for oid in ranked_ids[:self.cfg.top_k]
        ]

    # ====================================================
    # 6. CURRENT STATE
    # ====================================================

    def snapshot(self, timestamp, accepted=True):

        ranking = self.ranking()

        if self.stable_id is not None:

            status = (
                "STABLE"
                if accepted
                else "UNCERTAIN"
            )

        elif ranking:

            status = "ACCUMULATING"

        else:

            status = "SEARCHING"

        return {

            "timestamp": timestamp,

            "status": status,

            "stable_id": self.stable_id,

            "stable_score": self.scores.get(
                self.stable_id,
                0.0
            ),

            "temporal_best_id": (
                ranking[0]["objectID"]
                if ranking else None
            ),

            "temporal_top5": ranking,

            "pending_count": self.pending_count,

            "rejected_count": self.rejected_count,

            "update_count": self.update_count
        }
