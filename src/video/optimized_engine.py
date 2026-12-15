from dataclasses import dataclass
import time
from src.video.engine import RealTimeVideoEngine, EngineConfig
from src.video.tracker import OpticalFlowTracker
from src.video.localization import homography_from_polygon

@dataclass
class OptimizedEngineConfig(EngineConfig):
    max_buffer_frames: int = 240
    max_result_age_sec: float = 7.0
    max_tracking_age_sec: float = 8.0
    max_catchup_frames: int = 210
    bootstrap_interval_sec: float = 1.0
    min_stable_predictions: int = 2
    max_interval_sec: float = 3.0
    enable_sparse_catchup: bool = True
    max_stride: int = 5
    target_catchup_updates: int = 30
    enable_fallback: bool = True
    catchup_budget_ms: float = 500.0

class OptimizedRealTimeEngine(RealTimeVideoEngine):
    def __init__(self, adapter, config=None):
        super().__init__(adapter, config=config or OptimizedEngineConfig())

    def reset(self):
        super().reset()
        self.catchup_logs = []
        self.stats.update({k: 0 for k in ('catchup_attempts','catchup_successes','catchup_failures','catchup_updates','catchup_fallbacks','catchup_total_ms','catchup_budget_exceeded')})

    def choose_stride(self, n_frames):
        if not self.cfg.enable_sparse_catchup:
            return 1
        return min(self.cfg.max_stride, max(1, (n_frames + self.cfg.target_catchup_updates - 1)//self.cfg.target_catchup_updates))

    @staticmethod
    def select_intermediate_frames(frames, stride):
        selected = frames[stride-1::stride]
        if frames and (not selected or selected[-1][0] != frames[-1][0]):
            selected.append(frames[-1])
        return selected

    def initialize_tracking(self, result, job, current_packet):
        start = time.perf_counter()
        deadline = start + self.cfg.catchup_budget_ms / 1000
        self.stats['catchup_attempts'] += 1
        best = result.get('best_candidate') or {}
        log = dict(source_frame_id=job['frame_id'], completion_frame_id=current_packet.frame_id, objectID=best.get('objectID'), confidence=result.get('confidence'), catchup_frames=current_packet.frame_id-job['frame_id'], initial_stride=None, successful_stride=None, updates=0, fallbacks=0)
        def finish(reason, success=False):
            elapsed = (time.perf_counter()-start)*1000
            log.update(reason=reason, success=success, catchup_ms=elapsed)
            self.stats['catchup_total_ms'] += elapsed
            self.stats['catchup_successes' if success else 'catchup_failures'] += 1
            self.stats['catchup_budget_exceeded'] += int(reason=='budget_exceeded')
            self.catchup_logs.append(log)
            return success
        if not result.get('accepted'): return finish('recognition_rejected')
        if not best.get('valid'): return finish('invalid_geometry')
        if result.get('polygon') is None: return finish('missing_polygon')
        image = job['image']
        h,w = image.shape[:2]
        inference_image = result.get('input_image')
        if inference_image is None or inference_image.shape[:2] != (h,w): return finish('image_shape_mismatch')
        try:
            H = homography_from_polygon(result['polygon'], w, h)
        except (ValueError, TypeError) as exc:
            log['error'] = repr(exc)
            return finish('invalid_homography')
        intermediate = [(fid,ts,img) for fid,ts,img in self.frame_buffer if job['frame_id'] < fid <= current_packet.frame_id]
        if len(intermediate) != log['catchup_frames']: return finish('incomplete_frame_buffer')
        if len(intermediate) > self.cfg.max_catchup_frames: return finish('catchup_limit_exceeded')
        stride = self.choose_stride(len(intermediate))
        log['initial_stride'] = stride
        reason = 'tracking_failed'
        for attempt,s in enumerate(range(stride,0,-1) if self.cfg.enable_fallback else [stride]):
            if time.perf_counter() >= deadline: return finish('budget_exceeded')
            if attempt:
                log['fallbacks'] += 1
                self.stats['catchup_fallbacks'] += 1
            tracker = OpticalFlowTracker()
            if not tracker.initialize(image,H,best['objectID']):
                reason = 'initialization_failed'
                continue
            success = True
            for _,_,frame in self.select_intermediate_frames(intermediate,s):
                if time.perf_counter() >= deadline: return finish('budget_exceeded')
                update = tracker.update(frame)
                log['updates'] += 1
                self.stats['catchup_updates'] += 1
                if not update.success:
                    success = False
                    reason = 'tracking_failed'
                    break
            if time.perf_counter() >= deadline: return finish('budget_exceeded')
            if success:
                self.tracker = tracker
                self.last_tracking_init_timestamp = current_packet.timestamp
                self.stats['tracking_initializations'] += 1
                log['successful_stride'] = s
                return finish('success',True)
        return finish(reason)
