from pathlib import Path
import time, queue, threading
import cv2 as cv
import numpy as np
import pandas as pd
from .visualization_12b import Renderer, pick, candidates, oid, stable
from .frame_source import VideoFrameSource
from .sift768_adapter import make_video_adapter
from .optimized_engine import OptimizedRealTimeEngine

clock=time.perf_counter

class Probe:
    """Observe adapter calls without changing their results."""
    def __init__(self,pipeline):
        self.base=pipeline
        self.events=queue.SimpleQueue()
        self.errors=[]
        self.started=0
        self.lock=threading.Lock()
        self.current=None
    def __getattr__(self,key):
        return getattr(self.base,key)
    def predict(self,*args,**kwargs):
        with self.lock:
            self.started+=1
            frame=self.current
        t=clock()
        try:
            r=self.base.predict(*args,**kwargs)
            now=clock()
            top=candidates(pick(r,'top5','ranking'))
            self.events.put(dict(raw=oid(r.get('best_candidate')) or (top[0][0] if top else None),
                profile=r['sift_profile'],ids=[i for i,_ in top],accepted=r.get('accepted'),confidence=r.get('confidence'),
                latency=r.get('latency_ms',(now-t)*1000),finish=now,observed_start=frame))
            return r
        except Exception as e:
            self.errors.append(repr(e))
            raise

def run(path,pipeline,config,canvas=None,dest=None,metadata=None,mode='sparse',hook=None):
    probe=Probe(make_video_adapter(pipeline))
    adapter=probe
    render=Renderer(pipeline,canvas,metadata) if canvas else None
    rows,events,pending=[],[],[]
    writer=None
    previous=None
    start=None
    def drain(n):
        while not probe.events.empty():
            e=probe.events.get()
            e.update(available=n,source=pending.pop(0) if pending else e['observed_start'],
                     wall=e.pop('finish')-start)
            events.append(e)
    from contextlib import nullcontext
    direct=mode in ('naive','sampled')
    context=nullcontext() if direct else OptimizedRealTimeEngine(adapter,config=config)
    try:
        with context as engine, VideoFrameSource(Path(path),max_side=640) as src:
            for n,p in enumerate(src):
                if start is None:
                    fps=float(p.source_fps)
                    assert fps>0
                    if dest:
                        rate=canvas.fps or fps
                        writer=cv.VideoWriter(str(dest),cv.VideoWriter_fourcc(*'mp4v'),rate,(canvas.width,canvas.height))
                        if not writer.isOpened():
                            raise IOError(dest)
                    start=clock()
                time.sleep(max(0,start+n/fps-clock()))
                t=clock()
                probe.current=n
                before=len(events)
                if direct:
                    submit=mode=='naive' or n%max(1,round(fps))==0
                    if submit:
                        probe.predict(p.image)
                    o=dict(inference_submitted=submit,inference_busy=False,status='RAW',tracking_active=False)
                else:
                    o=dict(engine.process(p))
                    if hook:
                        o.update(hook(engine,p,o))
                    if n==0:
                        print(Path(path).name,sorted(o))
                        missing={'status','stable_id','tracking_active','tracking_id','polygon','inference_submitted'}-o.keys()
                        if missing:
                            raise KeyError(f'Adaptează HOOK pentru {missing}')
                mid=clock()
                if o.get('inference_submitted'):
                    pending.append(n)
                drain(n)
                o['_completed']=len(events)-before
                o['_lat']=events[-1]['latency'] if o['_completed'] else o.get('inference_latency_ms')
                o.setdefault('processing_latency_ms',(mid-t)*1000)
                extra={}
                r=clock()
                if render:
                    img,extra=render.draw(p,o,n/max(t-start,1e-6))
                enc=clock()
                if writer:
                    for _ in range(round((n+1)*rate/fps)-round(n*rate/fps)):
                        writer.write(img)
                end=clock()
                rows.append(dict(n=n,frame_id=p.frame_id,video_s=float(p.timestamp),wall_s=end-start,
                    width=p.width,height=p.height,source_fps=fps,engine_ms=1000*(mid-t),
                    viz_ms=1000*(enc-r) if render else 0,encode_ms=1000*(end-enc) if writer else 0,
                    total_ms=1000*(end-t),stable=stable(o),top=[k for k,s in candidates(o.get('temporal_top5'))],
                    **{k:o.get(k) for k in ('confidence','status','tracking_active','tracking_id','polygon',
                    'inference_submitted','inference_busy','scene_changed','tracking_latency_ms','event',
                    'tracking_initialized','tracking_failed','stale_invalidated','inference_error')},
                    catchup_ms=pick(o,'catchup_latency_ms','catch_up_latency_ms','catchup_ms'),**extra))
                previous=end
    finally:
        if writer:
            writer.release()
    if not rows:
        raise ValueError(f'Video gol: {path}')
    drain(len(rows))
    if probe.errors or not events:
        raise RuntimeError(probe.errors or 'Nu s-a observat VideoInferenceAdapter.predict. Verifică adaptorul.')
    return pd.DataFrame(rows),events

def benchmark(df):
    return dict(frames=len(df),fps=len(df)/df.wall_s.iloc[-1],p95_ms=df.total_ms.quantile(.95),
                **df[['engine_ms','viz_ms','encode_ms','total_ms']].mean().to_dict())

def check_video(path,expected):
    cap=cv.VideoCapture(str(path))
    n=0
    try:
        while cap.read()[0]:
            n+=1
    finally:
        cap.release()
    assert n==expected and n>0,(path,n,expected)
