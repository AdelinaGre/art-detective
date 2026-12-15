import numpy as np
import pandas as pd
import cv2 as cv
from .visualization_12b import oid,quad

NA=float('nan')
def mean(v):
    return float(np.mean(v)) if len(v) else NA

def polygon_metrics(p,g):
    g=np.asarray(g,np.float32).reshape(4,2)
    if not cv.isContourConvex(g) or not cv.isContourConvex(p):
        raise ValueError('Ordine invalidă a colțurilor')
    inter=max(0,cv.intersectConvexConvex(p,g)[0])
    union=cv.contourArea(p)+cv.contourArea(g)-inter
    errors=min((np.linalg.norm(g-np.roll(q,j,axis=0),axis=1)
               for q in (p,p[::-1]) for j in range(4)),key=np.mean)
    return min(1.,inter/union),errors.tolist()

def first(mask,values):
    idx=np.flatnonzero(mask)
    return values[idx[0]] if len(idx) else NA

def recovery(mask,t):
    lost=None
    durations=[]
    for j in range(1,len(mask)):
        if mask[j-1] and not mask[j]:
            lost=t[j]
        if mask[j] and lost is not None:
            durations.append(t[j]-lost)
            lost=None
    return mean(durations)

def scenes(gt,det,events,stable,t,tolerance):
    cuts=list(np.flatnonzero(gt[1:]!=gt[:-1])+1)
    alarms=set(np.flatnonzero(det))
    delay,recognize,settle=[],[],[]
    for k,end in zip(cuts,cuts[1:]+[len(gt)]):
        a=sorted(i for i in alarms if k<=i<min(end,k+tolerance+1))
        if a:
            delay.append(a[0]-k)
            alarms.remove(a[0])
        recognize.extend([t[e['available']]-t[k] for e in events if k<=e['source']<=e['available']<end
            and e['raw']==gt[k] and e['accepted'] and e.get('engine_event')=='recognition_completed'][:1])
        settle.extend([t[j]-t[k] for j in range(k,end) if stable[j]==gt[k]][:1])
    tp,fp,fn=len(delay),len(alarms),len(cuts)-len(delay)
    return dict(cuts=len(cuts),tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else NA,
        recall=tp/len(cuts) if cuts else NA,f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else NA,
        delay_frames=mean(delay),new_recognition_s=mean(recognize),new_stable_s=mean(settle),
        recognized_cuts=len(recognize),stabilized_cuts=len(settle))

def measure(df,events,truth,split,mode,tolerance=5):
    n=len(df)
    assert n==len(truth)
    gt=np.array([r['id'] for r in truth])
    t=df.video_s.to_numpy()-df.video_s.iloc[0]
    wall=df.wall_s.to_numpy()
    ids=df.stable.fillna(-1).to_numpy()
    held=ids!=-1
    ok=ids==gt
    active=df.tracking_active.fillna(False).to_numpy(bool)
    unknown=split=='unseen'
    direct=mode in ('naive','sampled')
    df['truth']=gt
    df['ratio']=[r['ratio'] for r in truth]
    df['gt_cut']=np.r_[False,gt[1:]!=gt[:-1]]
    df['correct']=ok if not unknown and not direct else NA
    df['held']=held
    df['conditional_correct']=df.correct.where(held)
    ious,errors,ages,drift=[],[],[],[]
    durations=[]
    start=None
    for j,o in enumerate(df.to_dict('records')):
        p=quad(o,int(gt[j]))
        valid=p is not None and not unknown and truth[j]['poly'] is not None
        iou,err=polygon_metrics(p,truth[j]['poly']) if valid else (NA,[])
        ious.append(iou)
        errors.extend(err)
        if start is not None and (not active[j] or pd.notna(o['tracking_initialized']) and bool(o['tracking_initialized']) or
                                  oid(o['tracking_id'])!=oid(df.tracking_id.iloc[j-1])):
            durations.append(t[j]-t[start])
            start=None
        if active[j] and start is None:
            start=j
        ages.append(t[j]-t[start] if start is not None else NA)
        drift.append(ious[start]-iou if start is not None else NA)
    if start is not None:
        durations.append(t[-1]-t[start]+1/df.source_fps.iloc[0])
    df['iou_cond']=ious
    df['iou']=df.iou_cond.fillna(0) if not unknown else NA
    df['age_s']=ages
    df['drift']=drift
    lat=df.engine_ms
    subs=df.inference_submitted.sum()
    def count(k):
        return df[k].sum(min_count=1)
    out=dict(frames=n,fps=n/wall[-1],mean_ms=lat.mean(),median_ms=lat.median(),p95_ms=lat.quantile(.95),
        p99_ms=lat.quantile(.99),max_ms=lat.max(),deadline_miss=(lat>1000/30).mean(),
        inference_ms=mean([e['latency'] for e in events if e['latency'] is not None]),
        tracking_ms=pd.to_numeric(df.tracking_latency_ms).mean(),catchup_ms=pd.to_numeric(df.catchup_ms).mean(),
        submitted=subs,completed=len(events),inference_reduction=1-subs/n,frequency_wall=subs/wall[-1],
        frequency_video=subs*df.source_fps.iloc[0]/n,busy_fraction=pd.to_numeric(df.inference_busy).mean(),
        concurrent_coverage=mean([e.get('adapter_available',e['available'])<n and e.get('adapter_available',e['available'])>e['source'] for e in events]),
        confidence=pd.to_numeric(df.confidence).mean(),inference_errors=sum(bool(x) for x in df.inference_error.dropna()),
        unaccounted=subs-len(events),width=df.width.iloc[0],height=df.height.iloc[0])
    decisions=[bool(e['accepted']) for e in events if e['accepted'] is not None]
    out['rejection']=1-mean(decisions)
    if unknown:
        out.update(true_rejection=out['rejection'],false_acceptance=mean(decisions),
            unknown_detection=mean([str(s).upper() in ('UNKNOWN','UNSEEN','REJECTED') for s in df.status])
                if any(str(s).upper() in ('UNKNOWN','UNSEEN','REJECTED') for s in df.status) else NA,
            false_stable_fraction=held.mean(),time_false_stable_s=first(held,t))
        return out
    def ranks(k,top):
        return top.index(k)+1 if k in top else 0
    rr=[ranks(gt[e['source']],e['ids']) for e in events]
    out.update(raw_top1=mean([e['raw']==gt[e['source']] for e in events]),
        raw_top5=mean([r>0 for r in rr]) if any(e['ids'] for e in events) else NA,
        mrr5=mean([1/r if r else 0 for r in rr]) if any(e['ids'] for e in events) else NA)
    good=[e for e in events if e['accepted'] and (direct or e.get('engine_event')=='recognition_completed') and e['raw']==gt[e['source']] and e['available']<n
          and gt[e['available']]==gt[e['source']]]
    out.update(first_correct_video=t[good[0]['available']] if good else NA,
               first_correct_wall=(good[0]['wall'] if direct else wall[good[0]['available']]) if good else NA)
    if direct:
        return out
    changes=np.diff(ids)!=0
    pairs=held[1:] & held[:-1]
    seq=ids[held]
    valid=df.iou_cond.notna()
    out.update(stable_top1=mean(ok[held]),stable_top5=mean([gt[j] in df.top.iloc[j] for j in np.flatnonzero(held)])
            if any(len(x) for x in df.top[held]) else NA,
        correct_coverage=ok.mean(),stable_coverage=held.mean(),wrong_stable=int(sum(held & ~ok)),
        first_stable_video=first(held,t),first_stable_wall=first(held,wall),
        first_correct_stable_video=first(ok,t),first_correct_stable_wall=first(ok,wall),
        switches=sum(np.diff(seq)!=0),consistency=mean(~changes[pairs]),
        recovery_video=recovery(ok,t),recovery_wall=recovery(ok,wall),
        iou_cond=df.iou_cond.mean(),iou_all=df.iou.mean(),mean_corner_px=mean(errors),
        median_corner_px=np.median(errors) if errors else NA,tracking_coverage=active.mean(),
        correct_tracking=valid.mean(),failures=count('tracking_failed'),initializations=count('tracking_initialized'),
        losses=sum(active[:-1]&~active[1:]),segments=len(durations),duration_s=mean(durations),
        tracking_recovery=recovery(active,t),drift=df.drift.mean(),
        stale_invalidated=count('stale_invalidated'))
    for k in (50,75,90):
        out[f'iou_{k}']=(df.iou>=k/100).mean()
    if split=='scene':
        if any(r['poly'] is None for r in truth):
            df['iou']=NA
            for key in ('iou_all','iou_50','iou_75','iou_90','correct_tracking','tracking_recovery'):
                out[key]=NA
        out.update(scenes(gt,df.scene_changed.fillna(False),events,ids,t,tolerance))
    return out
