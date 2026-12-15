"""SIFT768 video adapter for paired video latency trials. One worker per instance."""
import numpy as np
from time import perf_counter
from contextlib import contextmanager
from functools import wraps
from collections import defaultdict
from threading import RLock


class LatencyAdapter:
    def __init__(self, base, pipeline, limit=512, records=None):
        self.base = base
        self.pipeline = pipeline
        self.limit = limit
        self.records = records if records is not None else []
        self.lock = RLock()
        if limit is not None and limit < 4:
            raise ValueError('Prea putini descriptori.')

    def __getattr__(self, name):
        return getattr(self.base, name)

    def strong(self, result):
        best = result.get('best_candidate') or {}
        top = result.get('top5') or []
        if len(top) < 5 or not all(isinstance(x, dict) for x in top):
            return False
        if str(top[0].get('objectID')) != str(best.get('objectID')):
            return False
        other = max((x.get('inliers', 0) for x in top[1:] if x.get('valid')), default=0)
        return bool(result.get('accepted') and best.get('valid')
                    and best.get('polygon') is not None
                    and best.get('inliers', 0) >= max(30, 2 * other)
                    and best.get('inlier_ratio', 0) >= .5
                    and float(result.get('confidence') or 0) >= max(.75, self.pipeline.threshold))

    @contextmanager
    def profile(self, row):
        p = self.pipeline
        saved = {}
        def timed(name, fn):
            @wraps(fn)
            def call(*args, **kwargs):
                start = perf_counter()
                try:
                    value = fn(*args, **kwargs)
                    if name == 'retrieve':
                        row['retrieved'] += len(value)
                    elif name == 'query_sift' and not row['fallback']:
                        xy, desc, size = value
                        n = len(desc)
                        row['query_total'] = row['query_used'] = n
                        if self.limit is not None and n > self.limit:
                            # Deterministic uniform sampling without touching the global RNG.
                            idx = np.sort(np.random.default_rng(42).choice(n,self.limit,replace=False))
                            row['query_used'] = self.limit
                            return np.asarray(xy)[idx],np.asarray(desc)[idx],size
                    return value
                finally:
                    row[name+'_ms'] += (perf_counter()-start)*1000
                    row[name+'_calls'] += 1
            return call
        try:
            for name in ('embed','retrieve','query_sift','verify','gallery_sift'):
                fn = getattr(p,name)
                saved[name] = (name in vars(p), fn)
                setattr(p,name,timed(name,fn))
            yield
        finally:
            for name,(local,fn) in saved.items():
                if local:
                    setattr(p,name,fn)
                else:
                    delattr(p,name)

    def predict(self,*args,**kwargs):
        # Dedicated pipeline only. Restore even if a call fails.
        with self.lock:
            row = defaultdict(float, fallback=False)
            start = perf_counter()
            with self.profile(row):
                result = self.base.predict(*args,**kwargs)
                if not row['retrieve_calls'] or not row['query_sift_calls']:
                    raise RuntimeError('Adaptor incompatibil: retrieve/query_sift nu au fost observate.')
                if row['query_used'] < row['query_total'] and not self.strong(result):
                    row['fallback'] = True
                    result = self.base.predict(*args,**kwargs)
            row['adapter_ms'] = (perf_counter()-start)*1000
            row['retrieval_excl_embed_ms'] = row['retrieve_ms']-row['embed_ms']
            row['verify_excl_gallery_ms'] = row['verify_ms']-row['gallery_sift_ms']
            self.records.append(dict(row))
            return dict(result, latency_ms=row['adapter_ms'], sift_profile=dict(row))


def make_video_adapter(pipeline):
    from copy import copy
    from collections import deque
    from .inference_adapter import VideoInferenceAdapter
    video_pipeline=copy(pipeline)
    return LatencyAdapter(VideoInferenceAdapter(video_pipeline),video_pipeline,limit=768,records=deque(maxlen=32))
