"""01_train_model.py — 서울 생활인구 D+1 LightGBM 재학습 (노트북 v2 레시피)"""
import pandas as pd, glob, numpy as np, gc, pickle, json, time, sys
import lightgbm as lgb

import os as _os, glob as _g
_mnt="/sessions/nifty-jolly-hypatia/mnt"
PSP=[_os.path.join(_mnt,_n,"2_TeamProject","prediction_seoul_people") for _n in _os.listdir(_mnt) if _os.path.isdir(_os.path.join(_mnt,_n,"2_TeamProject","prediction_seoul_people","master_parts"))][0]
OUTDIR = f"{PSP}/master_parts"; ART = f"{PSP}/demo/artifacts"; LOG = f"{ART}/train_log.txt"
SAMPLE_FRAC = float(sys.argv[1]) if len(sys.argv) > 1 else 0.30

def log(m):
    line=f"[{time.strftime('%H:%M:%S')}] {m}"; print(line,flush=True)
    open(LOG,"a").write(line+"\n")
open(LOG,"w").close(); t0=time.time()

calendar=['dow','is_weekend','is_holiday','holiday_eve','is_sandwich','holiday_streak','is_long_weekend','is_payday_10','is_payday_25','is_month_end','is_school_vacation']
weather=['temp_avg','precip','precip_duration','humidity_avg','sunshine_hr','cloud_avg','snow_new','wind_max_instant','wind_avg']
air=['PM10','PM25','O3','NO2','SO2','CO','PM10_grade','PM25_grade','PM10_bad','PM25_bad','n_stations']
store=['store_art_sports','store_education','store_facility_rental','store_food','store_health','store_lodging','store_realestate','store_repair_personal','store_retail','store_science_tech','store_food_ratio']
fac=['fac_airport','fac_bank','fac_bus_stop','fac_bus_terminal','fac_dept_store','fac_elementary','fac_govoffice','fac_high','fac_hospital','fac_hospital_general','fac_kindergarten','fac_lodging','fac_middle','fac_pharmacy','fac_subway_station','fac_supermarket','fac_theater','fac_train_station','fac_university']
emp=['사업체수','총종사자수','사업체당_종사자','여성종사자_비율']
osm=['area_km2','street_length_avg_m','road_density_km_per_km2','park_count','park_area_m2','park_ratio']
transit=['bus_total','subway_total']
ALL_VARS=calendar+weather+air+store+fac+emp+osm+transit
feat_cols=['dong_code','hour']+ALL_VARS
log(f"변수 {len(ALL_VARS)}개 | 샘플 {SAMPLE_FRAC:.0%}")
pickle.dump(ALL_VARS,open(f"{ART}/final_vars.pkl","wb"))

train_files=[f for f in sorted(glob.glob(f"{OUTDIR}/master_*.parquet")) if '2025' not in f]
log(f"학습 조각 {len(train_files)}개")
parts=[]
for f in train_files:
    d=pd.read_parquet(f,columns=feat_cols+['총생활인구']).sample(frac=SAMPLE_FRAC,random_state=1)
    for c in d.columns:
        if d[c].dtype=='float64': d[c]=d[c].astype('float32')
        if d[c].dtype=='int64': d[c]=d[c].astype('int32')
    parts.append(d); del d
    log(f"  loaded {f.split('/')[-1]}")
train=pd.concat(parts); del parts; gc.collect()
log(f"학습데이터 {len(train):,}행")

y=np.log1p(train['총생활인구'].values).astype('float32')
dong_list=sorted(train['dong_code'].unique())
dong_map={int(d):i for i,d in enumerate(dong_list)}
train['dong_code']=train['dong_code'].map(dong_map).astype('int32')
train.drop(columns=['총생활인구'],inplace=True); gc.collect()
dtrain=lgb.Dataset(train[feat_cols],label=y,categorical_feature=['dong_code','hour'],free_raw_data=True)
del train,y; gc.collect()

log("학습 시작 (300 rounds)...")
model=lgb.train({'objective':'regression','metric':'mae','learning_rate':0.1,'num_leaves':31,'max_bin':127,'max_cat_to_onehot':4,'force_col_wise':True,'verbose':-1,'seed':42},dtrain,num_boost_round=300)
log(f"학습 완료 ({time.time()-t0:.0f}s)")
model.save_model(f"{ART}/lgb_model.txt")
pickle.dump(dong_map,open(f"{ART}/dong_map.pkl","wb"))
imp=pd.DataFrame({'변수':feat_cols,'gain':model.feature_importance(importance_type='gain')})
imp['비율']=(imp['gain']/imp['gain'].sum()*100).round(1); imp=imp.sort_values('gain',ascending=False)
log("중요도 top10: "+", ".join(f"{r.변수}({r.비율}%)" for r in imp.head(10).itertuples()))

def acc(yy,pp):
    m=yy>100; return 100-np.mean(np.abs((yy[m]-pp[m])/yy[m]))*100
def mae(yy,pp): return np.mean(np.abs(yy-pp))
ys,ps,hs=[],[],[]
for f in [f for f in sorted(glob.glob(f"{OUTDIR}/master_*.parquet")) if '2025' in f]:
    t=pd.read_parquet(f,columns=list(dict.fromkeys(feat_cols+['총생활인구','is_holiday']))).fillna(0)
    tx=t[feat_cols].copy(); tx['dong_code']=tx['dong_code'].map(dong_map).fillna(-1).astype('int32')
    for c in feat_cols:
        if tx[c].dtype=='float64': tx[c]=tx[c].astype('float32')
        if tx[c].dtype=='int64': tx[c]=tx[c].astype('int32')
    ys.append(t['총생활인구'].values.astype('float64')); ps.append(np.expm1(model.predict(tx[feat_cols]))); hs.append(t['is_holiday'].values)
    del t,tx; gc.collect()
y=np.concatenate(ys); p=np.concatenate(ps); h=np.concatenate(hs)
res={"sample_frac":SAMPLE_FRAC,"overall_acc":round(acc(y,p),2),"overall_mae":round(mae(y,p),1),
"holiday_acc":round(acc(y[h==1],p[h==1]),2),"holiday_mae":round(mae(y[h==1],p[h==1]),1),
"big_acc":round(acc(y[y>50000],p[y>50000]),2),"big_holiday_acc":round(acc(y[(y>50000)&(h==1)],p[(y>50000)&(h==1)]),2),"n_dong":len(dong_list)}
log(f"2025 검증 → 전체 {res['overall_acc']}% (MAE {res['overall_mae']}) | 충격일 {res['holiday_acc']}% | 5만+ {res['big_acc']}% | 5만+충격일 {res['big_holiday_acc']}%")
json.dump(res,open(f"{ART}/val_metrics.json","w"),ensure_ascii=False,indent=2)
log(f"DONE ({time.time()-t0:.0f}s)")
