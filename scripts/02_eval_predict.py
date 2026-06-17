"""02_eval_predict.py — 2025 평가+대표날짜 예측 (배치 스트리밍, 메모리 고정)"""
import os, glob, json, pickle, gc, time, numpy as np, pandas as pd, lightgbm as lgb
import pyarrow.parquet as pq
mnt="/sessions/nifty-jolly-hypatia/mnt"
PSP=[os.path.join(mnt,n,"2_TeamProject","prediction_seoul_people") for n in os.listdir(mnt)
     if os.path.isdir(os.path.join(mnt,n,"2_TeamProject","prediction_seoul_people","master_parts"))][0]
OUTDIR=f"{PSP}/master_parts"; ART=f"{PSP}/demo/artifacts"; PUB=f"{PSP}/demo/public/data"
os.makedirs(PUB,exist_ok=True); t0=time.time()
ALL_VARS=pickle.load(open(f"{ART}/final_vars.pkl","rb")); feat_cols=['dong_code','hour']+ALL_VARS
dong_map=pickle.load(open(f"{ART}/dong_map.pkl","rb"))
model=lgb.Booster(model_file=f"{ART}/lgb_model.txt")
base=pd.read_parquet(f"{ART}/baseline_lookup.parquet")
base_key=(base['dong_code'].astype('int64')*100000+base['dow'].astype('int64')*100+base['hour'].astype('int64'))
base_lu=pd.Series(base['base_pred'].values,index=base_key.values)

REP_DATES={"2025-01-29":("설날 (충격일)","holiday"),"2025-03-12":("3월 평일 (수)","weekday"),
 "2025-03-15":("3월 주말 (토)","weekend"),"2025-05-05":("어린이날 (충격일)","holiday"),
 "2025-08-15":("광복절 (충격일)","holiday"),"2025-09-17":("9월 평일 (수)","weekday"),
 "2025-09-20":("9월 주말 (토)","weekend"),"2025-10-06":("추석 (충격일)","holiday"),
 "2025-12-25":("성탄절 (충격일)","holiday")}

ST={k:np.zeros(6) for k in ["overall","holiday","big","big_holiday"]}
SUMPOP=np.zeros(2)  # sum, n
def add(st,y,ml,bs):
    m=y>100; st[2]+=m.sum(); st[5]+=len(y)
    st[0]+=np.abs((y[m]-ml[m])/y[m]).sum(); st[1]+=np.abs((y[m]-bs[m])/y[m]).sum()
    st[3]+=np.abs(y-ml).sum(); st[4]+=np.abs(y-bs).sum()
rep_rows=[]
need=list(dict.fromkeys(feat_cols+['총생활인구','is_holiday','date','dow']))
files=[f for f in sorted(glob.glob(f"{OUTDIR}/master_*.parquet")) if '2025' in f]
for f in files:
    pf=pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=250000, columns=need):
        df=batch.to_pandas()
        for c in df.columns:
            if df[c].dtype=='float64': df[c]=df[c].astype('float32')
        df[need]=df[need] if True else df
        df=df.fillna(0)
        orig_dong=df['dong_code'].values.copy()
        df['dong_code']=df['dong_code'].map(dong_map).fillna(-1).astype('int32')
        ml=np.expm1(model.predict(df[feat_cols]))
        df['dong_code']=orig_dong
        key=(df['dong_code'].astype('int64')*100000+df['dow'].astype('int64')*100+df['hour'].astype('int64')).values
        bs=base_lu.reindex(key).values; bs=np.where(np.isnan(bs),ml,bs)
        y=df['총생활인구'].values.astype('float64'); h=df['is_holiday'].values
        SUMPOP[0]+=y.sum(); SUMPOP[1]+=len(y)
        add(ST['overall'],y,ml,bs)
        mh=h==1
        if mh.any(): add(ST['holiday'],y[mh],ml[mh],bs[mh])
        bg=y>50000
        if bg.any(): add(ST['big'],y[bg],ml[bg],bs[bg])
        bgh=bg&mh
        if bgh.any(): add(ST['big_holiday'],y[bgh],ml[bgh],bs[bgh])
        ds=pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
        msk=ds.isin(REP_DATES).values
        if msk.any():
            k=pd.DataFrame({'dong_code':df['dong_code'].values[msk],'hour':df['hour'].values[msk],
                'dow':df['dow'].values[msk],'date_str':ds.values[msk],
                'y':y[msk],'ml':ml[msk],'bs':bs[msk]})
            rep_rows.append(k)
        del df,ml,bs,y,h; gc.collect()
    print(f"  {os.path.basename(f)} done ({time.time()-t0:.0f}s)",flush=True)

def acc(sa,n): return round(100-(sa/n)*100,2)
def fin(s): return {"ml_acc":acc(s[0],s[2]),"base_acc":acc(s[1],s[2]),"ml_mae":round(s[3]/s[5],1),"base_mae":round(s[4]/s[5],1)}
metrics={k:fin(v) for k,v in ST.items()}
metrics["n_dong"]=int(base['dong_code'].nunique()); metrics["avg_pop"]=int(SUMPOP[0]/SUMPOP[1])
json.dump(metrics,open(f"{ART}/val_metrics.json","w"),ensure_ascii=False,indent=2)
print("METRICS:",json.dumps(metrics,ensure_ascii=False),flush=True)

rep=pd.concat(rep_rows); del rep_rows; gc.collect()
dongs=sorted(int(x) for x in rep['dong_code'].unique())
out={"dates":[],"dongs":dongs,"data":{}}
for dsk,(label,typ) in REP_DATES.items():
    sub=rep[rep['date_str']==dsk]
    if len(sub)==0: continue
    out["dates"].append({"date":dsk,"label":label,"type":typ,"dow":int(sub['dow'].iloc[0])})
    dd={}
    for dc,g in sub.groupby('dong_code'):
        g=g.sort_values('hour')
        dd[str(int(dc))]={"a":[int(round(v)) for v in g['y'].values],
                          "m":[int(round(v)) for v in g['ml'].values],
                          "b":[int(round(v)) for v in g['bs'].values]}
    out["data"][dsk]=dd
json.dump(out,open(f"{PUB}/predictions.json","w"),ensure_ascii=False,separators=(',',':'))
print(f"predictions.json {os.path.getsize(PUB+'/predictions.json')/1e6:.2f}MB 날짜{len(out['dates'])}개 ({time.time()-t0:.0f}s)",flush=True)
