from dataclasses import dataclass
from functools import lru_cache
import cv2 as cv
import numpy as np
import unicodedata

def pick(d,*keys):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]

def oid(v):
    if isinstance(v,dict):
        v=pick(v,'objectID','object_id','painting_id','id','candidate_id')
    if isinstance(v,(tuple,list,np.ndarray)):
        v=v[0] if len(v) else None
    return None if str(v) in ('','None','nan','<NA>') else int(float(v))

def candidates(v):
    if hasattr(v,'to_dict'):
        v=v.to_dict('records')
    if isinstance(v,dict):
        v=list(v.items())
    out=[]
    for item in ([] if v is None else v):
        score=pick(item,'temporal_score','score','weight','stable_score','fused_score','vote_score','confidence') if isinstance(item,dict) else (
            item[1] if isinstance(item,(tuple,list,np.ndarray)) and len(item)>1 else None)
        if oid(item) is None:
            raise ValueError(f'Verifică schema candidaților: {item}')
        out.append((oid(item),score))
    return out[:5]

def stable(o):
    if str(o.get('status')).upper().split('.')[-1]=='STABLE':
        return oid(o.get('stable_id'))

def quad(o,i):
    if i is None or not o.get('tracking_active') or oid(o.get('tracking_id'))!=i:
        return
    try:
        p=np.asarray(o.get('polygon'),np.float32).reshape(4,2)
        if np.isfinite(p).all() and cv.isContourConvex(p):
            return p
    except (ValueError,TypeError):
        pass

def fmt(x):
    try:
        return f'{float(x):.2f}' if np.isfinite(float(x)) else '--'
    except (TypeError,ValueError):
        return '--'

@dataclass
class VisualizationConfig:
    width:int=1280
    height:int=720
    left_fraction:float=.50
    panel_height:float=.54
    font:int=cv.FONT_HERSHEY_SIMPLEX
    font_scale:float=1.
    background:tuple=(27,20,16)
    panel:tuple=(46,36,29)
    text:tuple=(242,240,230)
    green:tuple=(116,224,70)
    red:tuple=(80,75,255)
    blue:tuple=(255,169,80)
    orange:tuple=(54,150,255)
    gray:tuple=(180,172,165)
    yellow:tuple=(70,218,250)
    thickness:int=3
    alpha:float=.22
    technical:bool=True
    count:int=5
    fps:float|None=None

class Renderer:
    def __init__(self,pipeline,cfg,metadata=None):
        self.c=cfg
        self.meta=metadata or {}
        self.load=lru_cache(16)(pipeline.painting)
        self.top=[]
        self.last=None
        self.lat=None
        self.sub=self.done=0
        self.seen_schema=False

    def draw(self,packet,o,fps):
        c=self.c
        w,h=c.width,c.height
        u=min(w/1280,h/720)
        a=np.full((h,w,3),c.background,np.uint8)
        m=int(w*c.left_fraction)
        y=int(.135*h)
        b=y+int(h*c.panel_height)
        pad=int(14*u)
        def label(x,y,s,color=None,size=.51,limit=None):
            s=unicodedata.normalize('NFKD',str(s)).encode('ascii','replace').decode()
            scale=u*size*c.font_scale
            if limit:
                while s and cv.getTextSize(s,c.font,scale,1)[0][0]>limit:
                    s=s[:-1]
            cv.putText(a,s,(int(x),int(y)),c.font,scale,color or c.text,max(1,round(u*1.35)),cv.LINE_AA)
        def fit(im,x,y,W,H,p=None):
            ih,iw=im.shape[:2]
            r=min(W/iw,H/ih)
            nw,nh=max(1,round(iw*r)),max(1,round(ih*r))
            x+=(W-nw)//2
            y+=(H-nh)//2
            roi=a[y:y+nh,x:x+nw]
            cv.resize(im,(nw,nh),dst=roi)
            if p is not None:
                pts=np.rint(p*r).astype(np.int32)
                layer=roi.copy()
                cv.fillConvexPoly(layer,pts,c.green)
                cv.addWeighted(layer,c.alpha,roi,1-c.alpha,0,roi)
                cv.polylines(roi,[pts],True,c.green,c.thickness,cv.LINE_AA)
                for q in pts:
                    cv.circle(roi,tuple(q),max(3,c.thickness+2),c.text,-1)
        status=str(o.get('status','SEARCHING')).upper().split('.')[-1]
        i=stable(o)
        changed=o.get('scene_changed')
        busy=o.get('inference_busy')
        active=o.get('tracking_active')
        col={'STABLE':c.green,'ACCUMULATING':c.yellow}.get(status,c.gray)
        if changed:
            self.top=[]
        v=o.get('temporal_top5')
        if v is not None and len(v):
            if not self.seen_schema:
                print('temporal_top5:',str(v)[:350])
                self.seen_schema=True
            self.top=candidates(v)
        self.sub+=int(bool(o.get('inference_submitted')))
        self.done+=o.get('_completed',0)
        if o.get('_lat') is not None:
            self.lat=o['_lat']
        label(pad,.055*h,'ART DETECTIVE',c.text,.89)
        label(m,.055*h,status,col,.78)
        label(.78*w,.055*h,'CONF  '+fmt(o.get('confidence')),c.text,.65)
        label(pad,y-9,f'01   CAMERA     /     #{packet.frame_id}     {packet.timestamp:.2f} s',c.gray)
        label(m+pad,y-9,'02   ORIGINAL'+(f'     /     MET {i}' if i else ''),c.gray)
        a[y:b,pad:m-pad]=c.panel
        a[y:b,m+pad:w-pad]=c.panel
        fit(packet.image,pad,y,m-2*pad,b-y)
        p=quad(o,i)
        if i is not None:
            fit(self.load(i),m+pad,y,w-m-2*pad,b-y,p)
            d=self.meta.get(i,{})
            label(m+pad,b+21*u,' | '.join(str(d.get(k,'')) for k in ('title','artist','year')).strip(' | '),limit=w-m-2*pad)
        else:
            label(m+3*pad,(y+b)/2,'Awaiting stable recognition',c.gray,.65)
        label(pad,b+21*u,'TRACK ON' if active else 'TRACK LOST' if self.last or i else 'TRACK OFF',c.green if active else c.red if self.last or i else c.gray)
        label(.17*w,b+21*u,'INFERENCE RUNNING' if busy else 'WORKER IDLE',c.blue if busy else c.gray)
        label(.36*w,b+21*u,'SCENE CUT' if changed else 'CONTINUOUS',c.orange if changed else c.gray)
        if c.technical:
            label(pad,b+50*u,f"FPS {fmt(fps)}   SOURCE {fmt(packet.source_fps)}   |   PROCESS {fmt(o.get('processing_latency_ms'))} ms   |   INFER {fmt(self.lat)} ms   |   SENT {self.sub}   DONE {self.done}   |   QUALITY {fmt(o.get('quality_score'))}",limit=w-2*pad)
        label(pad,.80*h,'03   TEMPORAL RANKING   /   UNCALIBRATED SCORES',c.gray,.46)
        step=(w-pad)//c.count
        for j,(k,s) in enumerate(self.top[:c.count]):
            x=pad+j*step
            t=int(.82*h)
            a[t:h-pad,x:x+step-pad]=c.panel
            fit(self.load(k),x,t,step//3,h-pad-t)
            X=x+step//3+5
            for n,line in enumerate([f'{j+1}   #{k}',self.meta.get(k,{}).get('title',''),f'Score {fmt(s)}']):
                label(X,t+(29+32*n)*u,line,c.green if j==n==0 else c.text,.46,step*2//3-pad-7)
        self.last=active
        return a,dict(shown=i,polygon_drawn=p is not None,top_count=len(self.top),
                      scores_available=all(s is not None for _,s in self.top))
