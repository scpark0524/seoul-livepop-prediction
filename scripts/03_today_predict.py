"""03_today_predict.py — 오늘 날짜의 424동×24시간 예측 JSON 생성.

Usage:
    python3 scripts/03_today_predict.py              # 오늘 날짜 자동
    python3 scripts/03_today_predict.py 2026-06-18   # 특정 날짜 지정
"""
import os, sys, json, pickle, numpy as np, pandas as pd, lightgbm as lgb
from datetime import datetime, date

# ── 경로 설정 ──────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # demo/
PSP = os.path.dirname(BASE)  # prediction_seoul_people/
ART = os.path.join(BASE, "artifacts")
PUB = os.path.join(BASE, "public", "data")
MASTER = os.path.join(PSP, "master_parts")

# ── 날짜 결정 ──────────────────────────────────────────────
if len(sys.argv) > 1:
    target_date = datetime.strptime(sys.argv[1], "%Y-%m-%d").date()
else:
    target_date = date.today()

dow = target_date.weekday()  # 0=Mon … 6=Sun
print(f"예측 대상: {target_date} ({['월','화','수','목','금','토','일'][dow]}요일)")

# ── 달력 피처 ──────────────────────────────────────────────
# 한국 공휴일 (2026)
KR_HOLIDAYS_2026 = {
    date(2026,1,1), date(2026,1,28), date(2026,1,29), date(2026,1,30),  # 신정, 설날
    date(2026,3,1),  # 삼일절
    date(2026,5,5),  # 어린이날
    date(2026,5,24),  # 부처님오신날
    date(2026,6,6),  # 현충일
    date(2026,8,15),  # 광복절
    date(2026,9,24), date(2026,9,25), date(2026,9,26),  # 추석
    date(2026,10,3),  # 개천절
    date(2026,10,9),  # 한글날
    date(2026,12,25),  # 성탄절
}

is_holiday = 1 if target_date in KR_HOLIDAYS_2026 else 0
is_weekend = 1 if dow >= 5 else 0
holiday_eve = 1 if (target_date.replace(day=target_date.day) in KR_HOLIDAYS_2026) else 0  # 간소화

# 방학 기간 (대략적)
month = target_date.month
is_school_vacation = 1 if month in (1, 2, 7, 8) else 0

# 급여일
is_payday_10 = 1 if target_date.day == 10 else 0
is_payday_25 = 1 if target_date.day == 25 else 0
is_month_end = 1 if target_date.day >= 28 else 0

# 샌드위치/연휴 (간소화 — 단일 공휴일이면 0)
is_sandwich = 0
holiday_streak = 1 if is_holiday else 0
is_long_weekend = 0

calendar_vals = {
    'dow': dow, 'is_weekend': is_weekend, 'is_holiday': is_holiday,
    'holiday_eve': holiday_eve, 'is_sandwich': is_sandwich,
    'holiday_streak': holiday_streak, 'is_long_weekend': is_long_weekend,
    'is_payday_10': is_payday_10, 'is_payday_25': is_payday_25,
    'is_month_end': is_month_end, 'is_school_vacation': is_school_vacation,
}
print(f"달력 피처: {calendar_vals}")

# ── 기상/대기질 피처 (6월 평년값 사용) ─────────────────────
JUNE_WEATHER = {
    'temp_avg': 23.73, 'precip': 3.14, 'precip_duration': 3.26,
    'humidity_avg': 68.30, 'sunshine_hr': 6.37, 'cloud_avg': 6.00,
    'snow_new': 0.0, 'wind_max_instant': 7.54, 'wind_avg': 1.63,
    'PM10': 30.48, 'PM25': 17.33, 'O3': 0.0454, 'NO2': 0.0155,
    'SO2': 0.00274, 'CO': 0.378,
    'PM10_grade': 1.50, 'PM25_grade': 1.61,
    'PM10_bad': 0.0, 'PM25_bad': 0.05,
}

# ── 동별 정적 피처 로드 ────────────────────────────────────
dong_static = pd.read_parquet(os.path.join(ART, "dong_static_features.parquet"))
dong_codes = sorted(dong_static['dong_code'].unique())
print(f"행정동 {len(dong_codes)}개 로드")

# ── 모델 & 매핑 로드 ──────────────────────────────────────
model = lgb.Booster(model_file=os.path.join(ART, "lgb_model.txt"))
dong_map = pickle.load(open(os.path.join(ART, "dong_map.pkl"), "rb"))
ALL_VARS = pickle.load(open(os.path.join(ART, "final_vars.pkl"), "rb"))
feat_cols = ['dong_code', 'hour'] + ALL_VARS

# 베이스라인 룩업
base = pd.read_parquet(os.path.join(ART, "baseline_lookup.parquet"))
base_key = (base['dong_code'].astype('int64') * 100000
            + base['dow'].astype('int64') * 100
            + base['hour'].astype('int64'))
base_lu = pd.Series(base['base_pred'].values, index=base_key.values)

# ── 피처 행렬 구축 (424동 × 24시간 = 10,176행) ────────────
rows = []
for dc in dong_codes:
    static_row = dong_static[dong_static['dong_code'] == dc].iloc[0]
    for h in range(24):
        row = {'dong_code': dc, 'hour': h}
        row.update(calendar_vals)
        row.update(JUNE_WEATHER)
        for col in static_row.index:
            if col != 'dong_code':
                row[col] = static_row[col]
        rows.append(row)

df = pd.DataFrame(rows)
for c in df.columns:
    if df[c].dtype == 'float64':
        df[c] = df[c].astype('float32')

# dong_code → 모델 내부 인덱스
orig_dong = df['dong_code'].values.copy()
df['dong_code'] = df['dong_code'].map(dong_map).fillna(-1).astype('int32')

# ── 예측 ──────────────────────────────────────────────────
preds = np.expm1(model.predict(df[feat_cols]))

# 베이스라인
key = (orig_dong.astype('int64') * 100000
       + dow * 100
       + df['hour'].values.astype('int64'))
bs = base_lu.reindex(key.astype('int64')).values
bs = np.where(np.isnan(bs), preds, bs)

# ── JSON 출력 ─────────────────────────────────────────────
date_str = target_date.strftime("%Y-%m-%d")
day_label = f"{target_date.month}월 {target_date.day}일 ({['월','화','수','목','금','토','일'][dow]})"

data = {}
for i, (dc, h, ml, b) in enumerate(zip(orig_dong, df['hour'].values, preds, bs)):
    dc_str = str(int(dc))
    if dc_str not in data:
        data[dc_str] = {"m": [0]*24, "b": [0]*24}
    data[dc_str]["m"][int(h)] = int(round(ml))
    data[dc_str]["b"][int(h)] = int(round(b))

# 서울 전체 시간대별 합산
hourly_total = [0] * 24
for dc_str, vals in data.items():
    for h in range(24):
        hourly_total[h] += vals["m"][h]

output = {
    "date": date_str,
    "label": day_label,
    "dow": dow,
    "is_holiday": is_holiday,
    "hourly_total": hourly_total,
    "data": data,
}

out_path = os.path.join(PUB, "today_predictions.json")
json.dump(output, open(out_path, "w"), ensure_ascii=False, separators=(',', ':'))
size_mb = os.path.getsize(out_path) / 1e6
print(f"저장: {out_path} ({size_mb:.2f} MB)")
print(f"시간대별 서울 전체 예측인구 (만명): {[round(x/10000,1) for x in hourly_total]}")
print("완료!")
