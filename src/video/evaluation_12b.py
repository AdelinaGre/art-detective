from pathlib import Path
import json, hashlib, os
import pandas as pd
import numpy as np
import cv2 as cv
from .visualization_12b import pick,oid
from .export_12b import run,check_video
from .metrics_12b import measure

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):
            h.update(chunk)
    return h.hexdigest()

def save(path,data):
    temp=path.with_suffix('.partial')
    raw=json.dumps(data,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),ensure_ascii=False)
    temp.write_text(json.dumps(json.loads(raw,parse_constant=lambda _:None),allow_nan=False,ensure_ascii=False))
    temp.replace(path)

def parse(x):
    return json.loads(x) if isinstance(x,str) else x

def ground(path):
    if path.name=='scene_labels_12b.csv':
        return [dict(id=int(r.objectID),frame=int(r.frame_id),time=float(r.timestamp),poly=None,ratio=np.nan)
                for r in pd.read_csv(path).itertuples()]
    if path.suffix=='.csv':
        rows=pd.read_csv(path).to_dict('records')
    elif path.suffix in ('.jsonl','.ndjson'):
        rows=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    else:
        rows=json.loads(path.read_text())
        if isinstance(rows,dict):
            rows=pick(rows,'frames','annotations','ground_truth','records')
    if not rows:
        raise ValueError(f'GT lipsă {path}')
    out=[]
    for r in rows:
        poly=np.asarray(parse(pick(r,'polygon','polygon_original','gt_polygon','polygon_painting')),np.float32).reshape(4,2)
        assert np.isfinite(poly).all() and cv.isContourConvex(poly) and cv.contourArea(poly)>0,(path,r)
        ratio=pick(r,'visible_area_ratio','area_ratio')
        if ratio is not None:
            assert 0<=float(ratio)<=1
        H=pick(r,'H_frame_to_painting')
        G=pick(r,'H_painting_to_frame')
        if H is not None and G is not None:
            z=np.array(parse(H)).reshape(3,3)@np.array(parse(G)).reshape(3,3)
            assert np.allclose(z/z[2,2],np.eye(3),atol=.01),path
        out.append(dict(id=oid(r),frame=int(pick(r,'frame_id','frame_idx','frame_index')),
            time=float(pick(r,'timestamp','timestamp_sec','time_sec')),poly=poly,
            ratio=float(ratio) if ratio is not None else np.nan))
    assert all(r['id'] is not None for r in out)
    assert np.all(np.diff([r['frame'] for r in out])==1)
    assert np.all(np.diff([r['time'] for r in out])>0)
    return out

def audit(jobs,gallery,splits,pipeline,scenarios,counts,excluded,image_path=None):
    records=[]
    used={}
    sizes={}
    for job in jobs:
        s=job['split']
        v,g=job['video'],job['gt']
        rows=ground(g)
        cap=cv.VideoCapture(str(v))
        fps=cap.get(cv.CAP_PROP_FPS)
        cap.release()
        check_video(v,len(rows))
        assert fps>0 and np.allclose(np.diff([r['time'] for r in rows]),1/fps,atol=.002),v
        ids={r['id'] for r in rows}
        if s!='scene':
            assert len(ids)==1 and all(np.isfinite(r['ratio']) for r in rows),g
        else:
            assert len(ids)>1,g
        if s=='validation':
            assert len(rows)==180 and abs(fps-30)<.01
        for i in ids:
            assert (i in gallery)==(s!='unseen'),(i,s,'FAISS')
            assert i in splits,(i,'split lipsă')
            if s in ('test','unseen'):
                assert splits[i]==s and i not in excluded,(i,s)
            if i not in sizes:
                if s=='unseen':
                    im=cv.imread(str(image_path(i)))
                    if im is None: raise ValueError(f'Imagine indisponibilă: {i}')
                    sizes[i]=im.shape[:2]
                else:
                    sizes[i]=pipeline.painting(str(i)).shape[:2]
        for r in rows:
            if r['poly'] is None: continue
            h,w=sizes[r['id']]
            p=r['poly']
            assert cv.intersectConvexConvex(p,np.float32([[0,0],[w,0],[w,h],[0,h]]))[0]>0,(v,r['frame'])
            if np.isfinite(r['ratio']) and abs(cv.contourArea(p)/(w*h)-r['ratio'])>.03:
                raise ValueError(f'Verifică aria, clipping și coordonatele GT: {v}, {r["frame"]}')
        used.setdefault(s,set()).update(ids)
        records.append(dict(**job,painting=','.join(map(str,sorted(ids))),original_split=','.join(sorted({splits[i] for i in ids})),
            frames=len(rows),fps=fps,video_hash=digest(v),gt_hash=digest(g)))
    df=pd.DataFrame(records)
    assert df.video.is_unique
    for s,k in counts.items():
        group=df[df.split==s]
        assert len(used.get(s,set()))==k,(s,used.get(s))
        for i,q in group.groupby('painting'):
            assert sorted(q.scenario)==sorted(scenarios[s]),(s,i,q.scenario.tolist())
    assert not used.get('test',set()) & (used.get('validation',set())|used.get('scene',set()))
    return df

def experiment(manifest,out,settings,pipeline,configs,hook,ablation):
    cache=out/'checkpoints'
    cache.mkdir(exist_ok=True)
    jobs=[]
    for row in manifest.to_dict('records'):
        methods=['sparse']
        if str(row['video']) in ablation:
            methods+=['dense','sampled','naive']
        for mode in methods:
            key=hashlib.sha256(json.dumps([row,mode,settings],default=str,sort_keys=True).encode()).hexdigest()
            path=cache/(key+'.json')
            jobs.append(path)
            if path.exists():
                try:
                    saved=json.loads(path.read_text())
                    if len(saved['frames'])==row['frames'] and saved['key']==key and saved['events'] and not saved['summary']['inference_errors'] and not saved['summary']['unaccounted']:
                        print('Resume',mode,row['video'].name)
                        continue
                except (KeyError,ValueError,TypeError):
                    pass
            gt=ground(row['gt'])
            df,events=run(row['video'],pipeline,configs.get(mode),mode=mode,hook=hook)
            assert np.allclose(df.video_s-df.video_s.iloc[0],[r['time']-gt[0]['time'] for r in gt],atol=.003)
            assert np.all(np.diff(df.frame_id)==1)
            # Associate FIFO adapter completions with the frame where the engine actually consumes them.
            import ast
            consumed=[]
            for frame,event in enumerate(df.event):
                if isinstance(event,str) and event.startswith('{'):
                    try: event=ast.literal_eval(event)
                    except (ValueError,SyntaxError): pass
                kind=event.get('event') if isinstance(event,dict) else event
                if kind in ('recognition_completed','stale_result'):
                    consumed.append((frame,kind))
            for idx,e in enumerate(events):
                e['adapter_available']=e['available']
                if mode not in ('naive','sampled'):
                    e['available'],e['engine_event']=consumed[idx] if idx<len(consumed) else (len(df),'not_observed')
            for e in events:
                e.update(e.pop('profile'))
                e['source_ratio']=gt[e['source']]['ratio']
                e['source_id']=gt[e['source']]['id']
            summary=measure(df,events,gt,row['split'],mode,settings['tolerance'])
            summary['fallback_rate']=np.mean([e['fallback'] for e in events])
            summary['mean_descriptors']=np.mean([e['query_used'] for e in events])
            summary['stable_success']=int(df.correct.eq(True).any()) if row['split']!='unseen' and mode not in ('naive','sampled') else np.nan
            summary['consumed_events']=len(consumed)
            summary['stale_events']=sum(kind=='stale_result' for _,kind in consumed)
            summary['worker_busy_last']=bool(df.inference_busy.iloc[-1])
            info=dict(video=str(row['video']),painting=row['painting'],scenario=row['scenario'],split=row['split'],method=mode)
            save(path,dict(key=key,summary={**info,**summary},frames=df.to_dict('records'),events=events))
            print(mode,info['scenario'],round(summary['fps'],2),'fps')
    frames,summary,events=[],[],[]
    for path in jobs:
        d=json.loads(path.read_text())
        summary.append(d['summary'])
        info={k:d['summary'][k] for k in ('video','painting','scenario','split','method')}
        frames.append(pd.DataFrame(d['frames']).assign(**info))
        events.append(pd.DataFrame(d['events']).assign(**info))
    return pd.concat(frames,ignore_index=True),pd.DataFrame(summary),pd.concat(events,ignore_index=True)

def statistics(v):
    rng=np.random.default_rng(42)
    rows=[]
    for keys,q in v.groupby(['split','method','scenario']):
        for k in q.select_dtypes('number'):
            x=q.groupby('painting')[k].mean().dropna().to_numpy()
            if not len(x):
                continue
            lo,hi=np.percentile(rng.choice(x,(2000,len(x))).mean(axis=1),[2.5,97.5]) if len(x)>=5 else (np.nan,np.nan)
            rows.append([*keys,k,len(x),x.mean(),np.median(x),x.std(ddof=1) if len(x)>1 else np.nan,
                         *np.percentile(x,[5,95]),min(x),max(x),lo,hi])
    return pd.DataFrame(rows,columns='split method scenario metric n mean median std p05 p95 min max ci_low ci_high'.split())

def plots(f,v,e,bins,abl,out):
    import matplotlib.pyplot as plt
    out.mkdir(exist_ok=True)
    known=v[(v.method=='sparse') & v.split.isin(['validation','test'])]
    z=f[(f.method=='sparse') & f.split.isin(['validation','test'])]
    missing=[]
    def chart(name,title,series,kind='bar',ylabel='',xlabel=''):
        fig,ax=plt.subplots(figsize=(10,4.8))
        if series is None or series.dropna(how='all').empty:
            missing.append(name)
            ax.text(.5,.5,'Date insuficiente',ha='center',transform=ax.transAxes)
        else:
            series.plot(kind=kind,ax=ax,rot=30 if kind=='bar' else 0,colormap='viridis')
        ax.set(title=title,ylabel=ylabel,xlabel=xlabel or ax.get_xlabel())
        ax.grid(axis='y',alpha=.2)
        fig.tight_layout()
        fig.savefig(out/(name+'.png'),dpi=300)
        plt.close(fig)
    for k,title in zip(['stable_top1','correct_coverage','tracking_coverage','iou_all','first_stable_video'],
        ['Acuratețe stabilă','Acoperire corectă','Acoperire tracking','IoU pe toate cadrele','Prima identificare stabilă (s)']):
        chart(k,title,known.pivot_table(index='scenario',columns='split',values=k))
    for k in ['iou','confidence']:
        chart(k+'_time',k.upper(),z.pivot_table(index='video_s',columns='split',values=k),'line',xlabel='Timp video (s)')
    chart('fragment','Acuratețe pe fragmente',bins.pivot_table(index='bin',columns='split',values='accuracy',observed=True))
    for k in ['fps','p95_ms']:
        chart(k,k.upper(),abl.groupby('method')[k].mean())
    chart('ablation','Comparație pe aceleași clipuri',abl.groupby('method')[['raw_top1','correct_coverage','iou_all']].mean())
    a=e[e.method=='sparse'].copy()
    a['group']=np.where(a.split=='unseen','unseen','known')
    dist=pd.DataFrame({k:g.confidence.dropna().reset_index(drop=True) for k,g in a.groupby('group')})
    fig,ax=plt.subplots()
    if len(dist):
        dist.plot.hist(ax=ax,bins=24,density=True,alpha=.55)
    if len(dist.columns)<2 or dist.count().min()==0:
        missing.append('known_unseen')
    ax.set(xlabel='Confidence',ylabel='Densitate')
    fig.savefig(out/'known_unseen.png',dpi=300,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots()
    for k,g in abl.groupby('method'):
        ax.scatter(g.mean_ms,g.raw_top1,label=k)
    ax.legend()
    ax.set(xlabel='Latență medie (ms)',ylabel='Raw Top-1')
    fig.savefig(out/'tradeoff.png',dpi=300,bbox_inches='tight')
    plt.close(fig)
    scene=f[(f.split=='scene') & (f.method=='sparse')]
    chart('scene','Schimbări de scenă',scene[['gt_cut','scene_changed']].astype(float).reset_index(drop=True).mul([1,0.7]),'line',xlabel='Cadru concatenat')
    return missing
