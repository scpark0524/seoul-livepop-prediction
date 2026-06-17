"""01_train.py — 학습 전용(단일 실행). y=log1p(총생활인구), 2022~2024."""
import os, glob, time, pickle, gc, numpy as np, pandas as pd, lightgbm as lgb, sys
mnt="/sessions/nifty-jolly-hypatia/mnt"
PSP=[os.path.join(mnt,n,"2_TeamProject","prediction_seoul_people") for n in os.listdir(mnt)
     if os.path.isdir(os.path.join(mnt,n,"2_TeamProject","prediction_seoul_people","master_parts"))][0]
OUTDIR=f"{PSP}/master_parts"; ART=f"{PSP}/demo/artifacts"; LOG=f"{ART}/train_log.txt"
SAMPLE=float(sys.argv[1]) if len(sys.argv)>1 else 0.05
def log(m):
    line=f"[{time.strftime('%H:%M:%S')}] {m}"; print(line,flush=True); open(LOG,"a").write(line+"\n")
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
pickle.dump(ALL_VARS,open(f"{ART}/final_vars.pkl","wb"))
log(f"변수 {len(ALL_VARS)}개 | 샘플 {SAMPLE:.0%}")

train_files=[f for f in sorted(glob.glob(f"{OUTDIR}/master_*.parquet")) if '2025' not in f]
parts=[]
for f in train_files:
    d=pd.read_parquet(f,columns=feat_cols+['총생활인구']).sample(frac=SAMPLE,random_state=1)
    for c in d.columns:
        if d[c].dtype=='float64': d[c]=d[c].astype('float32')
        if d[c].dtype=='int64': d[c]=d[c].astype('int32')
    parts.append(d); del d
train=pd.concat(parts); del parts; gc.collect()
log(f"학습데이터 {len(train):,}행")

# 베이스라인: 동×요일×시간 평균 (Seasonal Naive) — 학습 표본 기준
base=train.groupby(['dong_code','dow','hour'])['총생활인구'].mean().reset_index()
base.columns=['dong_code','dow','hour','base_pred']
base.to_parquet(f"{ART}/baseline_lookup.parquet",index=False)
log(f"베이스라인 룩업 {len(base):,}행 저장")

y=np.log1p(train['총생활인구'].values).astype('float32')
dong_list=sorted(int(x) for x in train['dong_code'].unique())
dong_map={d:i for i,d in enumerate(dong_list)}
train['dong_code']=train['dong_code'].map(dong_map).astype('int32')
train.drop(columns=['총생활인구'],inplace=True); gc.collect()
dtrain=lgb.Dataset(train[feat_cols],label=y,categorical_feature=['dong_code','hour'],free_raw_data=True)
del train,y; gc.collect()
log("학습 시작...")
model=lgb.train({'objective':'regression','metric':'mae','learning_rate':0.1,'num_leaves':31,
 'max_bin':127,'max_cat_to_onehot':4,'num_threads':4,'force_col_wise':True,'verbose':-1,'seed':42},
 dtrain,num_boost_round=300)
model.save_model(f"{ART}/lgb_model.txt")
pickle.dump(dong_map,open(f"{ART}/dong_map.pkl","wb"))
imp=pd.DataFrame({'변수':feat_cols,'gain':model.feature_importance(importance_type='gain')})
imp['비율']=(imp['gain']/imp['gain'].sum()*100).round(1); imp.sort_values('gain',ascending=False).to_parquet(f"{ART}/ml_importance.parquet",index=False)
log("중요도 top8: "+", ".join(f"{r.변수}({r.비율}%)" for r in imp.sort_values('gain',ascending=False).head(8).itertuples()))
log(f"학습 완료 DONE ({time.time()-t0:.0f}s)")
