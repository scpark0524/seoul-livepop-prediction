"""04_realtime_predict.py — 실시간 날씨 기반 D/D+1 예측 JSON 생성.

데이터 소스:
  - 모델 피처용 대기질: GitHub (scpark0524/seoul-foodtruck-dss) 실시간 수집 데이터
  - UI 시간대별 날씨: Open-Meteo API (무료, 키 불필요) — 기온·강수확률·습도·풍속 등
  - 모델 피처용 기상: Open-Meteo 일평균 + GitHub 보정

Usage:
    python3 scripts/04_realtime_predict.py              # 오늘 자동
    python3 scripts/04_realtime_predict.py 2026-06-18   # 특정 날짜
"""
import os, sys, json, pickle, csv, io, numpy as np, pandas as pd, lightgbm as lgb
from datetime import datetime, date, timedelta
from urllib.request import urlopen, Request
from urllib.error import HTTPError

# ── 경로 ──────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(BASE, "artifacts")
PUB = os.path.join(BASE, "public", "data")
WEEKDAYS = ['월','화','수','목','금','토','일']

# WMO Weather Code → 아이콘/설명
WMO_ICON = {
    0:"☀️", 1:"🌤️", 2:"⛅", 3:"☁️",
    45:"🌫️", 48:"🌫️",
    51:"🌦️", 53:"🌧️", 55:"🌧️", 56:"🌧️", 57:"🌧️",
    61:"🌧️", 63:"🌧️", 65:"🌧️", 66:"🌧️", 67:"🌧️",
    71:"🌨️", 73:"🌨️", 75:"🌨️", 77:"🌨️",
    80:"🌦️", 81:"🌧️", 82:"⛈️",
    85:"🌨️", 86:"🌨️",
    95:"⛈️", 96:"⛈️", 99:"⛈️",
}
WMO_DESC = {
    0:"맑음", 1:"대체로 맑음", 2:"구름 조금", 3:"흐림",
    45:"안개", 48:"안개",
    51:"이슬비", 53:"비", 55:"강한 비", 56:"진눈깨비", 57:"진눈깨비",
    61:"약한 비", 63:"비", 65:"강한 비", 66:"어는 비", 67:"어는 비",
    71:"약한 눈", 73:"눈", 75:"강한 눈", 77:"싸락눈",
    80:"소나기", 81:"소나기", 82:"강한 소나기",
    85:"눈", 86:"강한 눈",
    95:"뇌우", 96:"뇌우+우박", 99:"뇌우+우박",
}

# ── 날짜 ──────────────────────────────────────────────────
if len(sys.argv) > 1:
    base_date = datetime.strptime(sys.argv[1], "%Y-%m-%d").date()
else:
    base_date = date.today()
next_date = base_date + timedelta(days=1)
print(f"[1/7] D={base_date} ({WEEKDAYS[base_date.weekday()]}), D+1={next_date} ({WEEKDAYS[next_date.weekday()]})")

# ── Open-Meteo API — 시간대별 기상 예보 ───────────────────
def fetch_open_meteo():
    """Open-Meteo에서 D/D+1 48시간 시간대별 기상 데이터 가져오기."""
    url = (
        "https://api.open-meteo.com/v1/forecast?"
        "latitude=37.5665&longitude=126.978"
        "&hourly=temperature_2m,relative_humidity_2m,precipitation_probability,"
        "precipitation,weather_code,wind_speed_10m,cloud_cover"
        "&timezone=Asia/Seoul&forecast_days=2"
    )
    print(f"[2/7] Open-Meteo 시간대별 예보 다운로드")
    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"  ⚠ Open-Meteo 실패 ({e})")
        return None

    h = data["hourly"]
    n = len(h["time"])
    print(f"  {n}시간 데이터 수신")

    # 날짜별로 분리 (24시간씩)
    result = {}
    for i in range(n):
        dt_str = h["time"][i]  # "2026-06-18T14:00"
        d_str = dt_str[:10]
        hour = int(dt_str[11:13])
        if d_str not in result:
            result[d_str] = [None] * 24
        result[d_str][hour] = {
            "temp": h["temperature_2m"][i],
            "humidity": h["relative_humidity_2m"][i],
            "precip_prob": h["precipitation_probability"][i],
            "precip_mm": h["precipitation"][i],
            "weather_code": h["weather_code"][i],
            "icon": WMO_ICON.get(h["weather_code"][i], "🌤️"),
            "desc": WMO_DESC.get(h["weather_code"][i], ""),
            "wind_spd": h["wind_speed_10m"][i],
            "cloud": h["cloud_cover"][i],
        }

    # 일별 요약 (모델 피처용 + UI 상단용)
    summaries = {}
    for d_str, hours in result.items():
        valid = [x for x in hours if x is not None]
        if not valid:
            continue
        temps = [x["temp"] for x in valid]
        summaries[d_str + "_summary"] = {
            "temp_avg": round(sum(temps) / len(temps), 1),
            "temp_max": round(max(temps), 1),
            "temp_min": round(min(temps), 1),
            "humidity_avg": round(sum(x["humidity"] for x in valid) / len(valid)),
            "wind_avg": round(sum(x["wind_spd"] for x in valid) / len(valid), 1),
            "precip_total": round(sum(x["precip_mm"] for x in valid), 1),
            "has_rain": any(x["precip_mm"] > 0 for x in valid),
            "cloud_avg": round(sum(x["cloud"] for x in valid) / len(valid)),
        }
        s = summaries[d_str + "_summary"]
        print(f"  {d_str}: 기온 {s['temp_min']}~{s['temp_max']}°C, "
              f"습도 {s['humidity_avg']}%, 강수 {s['precip_total']}mm")

    result.update(summaries)
    return result

meteo = fetch_open_meteo()

# ── GitHub 대기질 데이터 ──────────────────────────────────
def fetch_air_from_github(target_date):
    """GitHub에서 대기질(PM2.5/PM10) 데이터 가져오기."""
    d_str = target_date.strftime("%Y-%m-%d")
    url = f"https://raw.githubusercontent.com/scpark0524/seoul-foodtruck-dss/main/raw/realtime/weather/{d_str}.csv"
    print(f"  대기질 다운로드: {d_str}")
    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8-sig")
    except HTTPError:
        print(f"    ⚠ 없음, 기본값 사용")
        return {"pm25": 17, "pm10": 30, "pm25_grade": "보통", "pm10_grade": "보통"}

    reader = csv.DictReader(io.StringIO(raw))
    rows = list(reader)
    if not rows:
        return {"pm25": 17, "pm10": 30, "pm25_grade": "보통", "pm10_grade": "보통"}

    times = sorted(set(r.get("WEATHER_STTS__WEATHER_TIME", "") for r in rows))
    latest = [r for r in rows if r.get("WEATHER_STTS__WEATHER_TIME") == times[-1]]

    def safe_float(vals):
        nums = []
        for v in vals:
            try: nums.append(float(v))
            except: pass
        return sum(nums) / len(nums) if nums else None

    pm25 = safe_float([r["WEATHER_STTS__PM25"] for r in latest])
    pm10 = safe_float([r["WEATHER_STTS__PM10"] for r in latest])
    pm25_grade = latest[0].get("WEATHER_STTS__PM25_INDEX", "보통") if latest else "보통"
    pm10_grade = latest[0].get("WEATHER_STTS__PM10_INDEX", "보통") if latest else "보통"
    print(f"    PM2.5 {round(pm25 or 17)}㎍ ({pm25_grade}), PM10 {round(pm10 or 30)}㎍ ({pm10_grade})")
    return {
        "pm25": round(pm25) if pm25 else 17,
        "pm10": round(pm10) if pm10 else 30,
        "pm25_grade": pm25_grade,
        "pm10_grade": pm10_grade,
    }

print(f"[3/7] 대기질 데이터 수집")
air_d = fetch_air_from_github(base_date)
air_d1 = fetch_air_from_github(next_date)

# ── 모델 피처용 날씨 구성 ─────────────────────────────────
def make_weather_features(d_str, air):
    """Open-Meteo 요약 + GitHub 대기질 → 모델 피처."""
    grade_map = {"좋음": 1, "보통": 2, "나쁨": 3, "매우나쁨": 4}
    if meteo and d_str + "_summary" in meteo:
        s = meteo[d_str + "_summary"]
        return {
            "temp_avg": s["temp_avg"], "precip": s["precip_total"],
            "precip_duration": 3.0 if s["has_rain"] else 0.0,
            "humidity_avg": s["humidity_avg"],
            "sunshine_hr": max(0, 12 - s["cloud_avg"] / 100 * 12),
            "cloud_avg": s["cloud_avg"] / 10,  # 0~100 → 0~10 스케일
            "snow_new": 0.0,
            "wind_max_instant": s["wind_avg"] * 3.0,
            "wind_avg": s["wind_avg"] / 3.6,  # km/h → m/s
            "PM10": float(air["pm10"]), "PM25": float(air["pm25"]),
            "O3": 0.045, "NO2": 0.016, "SO2": 0.003, "CO": 0.38,
            "PM10_grade": grade_map.get(air["pm10_grade"], 2),
            "PM25_grade": grade_map.get(air["pm25_grade"], 2),
            "PM10_bad": 1.0 if air["pm10_grade"] in ("나쁨", "매우나쁨") else 0.0,
            "PM25_bad": 1.0 if air["pm25_grade"] in ("나쁨", "매우나쁨") else 0.0,
        }
    # 폴백: 평년값
    return {
        "temp_avg": 23.73, "precip": 3.14, "precip_duration": 3.26,
        "humidity_avg": 68.30, "sunshine_hr": 6.37, "cloud_avg": 6.00,
        "snow_new": 0.0, "wind_max_instant": 7.54, "wind_avg": 1.63,
        "PM10": float(air["pm10"]), "PM25": float(air["pm25"]),
        "O3": 0.0454, "NO2": 0.0155, "SO2": 0.00274, "CO": 0.378,
        "PM10_grade": grade_map.get(air["pm10_grade"], 2),
        "PM25_grade": grade_map.get(air["pm25_grade"], 2),
        "PM10_bad": 1.0 if air["pm10_grade"] in ("나쁨", "매우나쁨") else 0.0,
        "PM25_bad": 1.0 if air["pm25_grade"] in ("나쁨", "매우나쁨") else 0.0,
    }

# ── UI 표시용 날씨 구성 ───────────────────────────────────
def make_weather_display(d_str, air):
    """시간대별 날씨 배열 + 일일 요약."""
    hourly = []
    if meteo and d_str in meteo:
        for h_data in meteo[d_str]:
            if h_data:
                hourly.append({
                    "temp": h_data["temp"],
                    "humidity": h_data["humidity"],
                    "precip_prob": h_data["precip_prob"],
                    "precip_mm": h_data["precip_mm"],
                    "icon": h_data["icon"],
                    "desc": h_data["desc"],
                    "wind_spd": round(h_data["wind_spd"], 1),
                    "cloud": h_data["cloud"],
                })
            else:
                hourly.append(None)
    else:
        hourly = [None] * 24

    summary = meteo.get(d_str + "_summary", {}) if meteo else {}
    return {
        "hourly": hourly,
        "temp": summary.get("temp_avg"),
        "temp_max": summary.get("temp_max"),
        "temp_min": summary.get("temp_min"),
        "humidity": summary.get("humidity_avg"),
        "wind_spd": summary.get("wind_avg"),
        "pm25": air["pm25"],
        "pm10": air["pm10"],
        "pm25_grade": air["pm25_grade"],
        "pm10_grade": air["pm10_grade"],
        "precip_type": "비" if summary.get("has_rain") else "없음",
        "source": "Open-Meteo 예보 + 서울 열린데이터광장 대기질",
    }

# ── 한국 공휴일 ───────────────────────────────────────────
KR_HOLIDAYS_2026 = {
    date(2026,1,1), date(2026,1,28), date(2026,1,29), date(2026,1,30),
    date(2026,3,1), date(2026,5,5), date(2026,5,24), date(2026,6,6),
    date(2026,8,15), date(2026,9,24), date(2026,9,25), date(2026,9,26),
    date(2026,10,3), date(2026,10,9), date(2026,12,25),
}

def make_calendar(d):
    dw = d.weekday()
    ih = 1 if d in KR_HOLIDAYS_2026 else 0
    return {
        "dow": dw, "is_weekend": 1 if dw >= 5 else 0, "is_holiday": ih,
        "holiday_eve": 0, "is_sandwich": 0,
        "holiday_streak": 1 if ih else 0, "is_long_weekend": 0,
        "is_payday_10": 1 if d.day == 10 else 0,
        "is_payday_25": 1 if d.day == 25 else 0,
        "is_month_end": 1 if d.day >= 28 else 0,
        "is_school_vacation": 1 if d.month in (1, 2, 7, 8) else 0,
    }

# ── 모델 로드 ─────────────────────────────────────────────
print(f"[4/7] 모델 로드")
dong_static = pd.read_parquet(os.path.join(ART, "dong_static_features.parquet"))
dong_codes = sorted(dong_static["dong_code"].unique())
model = lgb.Booster(model_file=os.path.join(ART, "lgb_model.txt"))
dong_map = pickle.load(open(os.path.join(ART, "dong_map.pkl"), "rb"))
ALL_VARS = pickle.load(open(os.path.join(ART, "final_vars.pkl"), "rb"))
feat_cols = ["dong_code", "hour"] + ALL_VARS

base = pd.read_parquet(os.path.join(ART, "baseline_lookup.parquet"))
base_key = (base["dong_code"].astype("int64") * 100000
            + base["dow"].astype("int64") * 100
            + base["hour"].astype("int64"))
base_lu = pd.Series(base["base_pred"].values, index=base_key.values)

# ── 예측 함수 ─────────────────────────────────────────────
def predict_day(target, cal_vals, w_feats):
    rows = []
    for dc in dong_codes:
        static_row = dong_static[dong_static["dong_code"] == dc].iloc[0]
        for h in range(24):
            row = {"dong_code": dc, "hour": h}
            row.update(cal_vals)
            row.update(w_feats)
            for col in static_row.index:
                if col != "dong_code":
                    row[col] = static_row[col]
            rows.append(row)

    df = pd.DataFrame(rows)
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")

    orig_dong = df["dong_code"].values.copy()
    df["dong_code"] = df["dong_code"].map(dong_map).fillna(-1).astype("int32")
    preds = np.expm1(model.predict(df[feat_cols]))
    dw = cal_vals["dow"]
    key = (orig_dong.astype("int64") * 100000 + dw * 100 + df["hour"].values.astype("int64"))
    bs = base_lu.reindex(key.astype("int64")).values
    bs = np.where(np.isnan(bs), preds, bs)

    data = {}
    for dc, h, ml, b in zip(orig_dong, df["hour"].values, preds, bs):
        dc_str = str(int(dc))
        if dc_str not in data:
            data[dc_str] = {"m": [0]*24, "b": [0]*24}
        data[dc_str]["m"][int(h)] = int(round(ml))
        data[dc_str]["b"][int(h)] = int(round(b))

    hourly_total = [0] * 24
    for vals in data.values():
        for h in range(24):
            hourly_total[h] += vals["m"][h]
    return data, hourly_total

# ── D 예측 ────────────────────────────────────────────────
d_str = base_date.strftime("%Y-%m-%d")
d1_str = next_date.strftime("%Y-%m-%d")

print(f"[5/7] D 예측 ({base_date})")
cal_d = make_calendar(base_date)
w_feat_d = make_weather_features(d_str, air_d)
data_d, total_d = predict_day(base_date, cal_d, w_feat_d)

print(f"[6/7] D+1 예측 ({next_date})")
cal_d1 = make_calendar(next_date)
w_feat_d1 = make_weather_features(d1_str, air_d1)
data_d1, total_d1 = predict_day(next_date, cal_d1, w_feat_d1)

# ── JSON 출력 ─────────────────────────────────────────────
print(f"[7/7] JSON 생성")

def day_label(d):
    return f"{d.month}월 {d.day}일 ({WEEKDAYS[d.weekday()]})"

output = {
    "days": [
        {
            "date": d_str,
            "label": day_label(base_date),
            "tag": "오늘",
            "dow": base_date.weekday(),
            "is_holiday": cal_d["is_holiday"],
            "hourly_total": total_d,
            "weather": make_weather_display(d_str, air_d),
            "data": data_d,
        },
        {
            "date": d1_str,
            "label": day_label(next_date),
            "tag": "내일",
            "dow": next_date.weekday(),
            "is_holiday": cal_d1["is_holiday"],
            "hourly_total": total_d1,
            "weather": make_weather_display(d1_str, air_d1),
            "data": data_d1,
        },
    ]
}

out_path = os.path.join(PUB, "today_predictions.json")
json.dump(output, open(out_path, "w"), ensure_ascii=False, separators=(",", ":"))
size_mb = os.path.getsize(out_path) / 1e6
print(f"\n✅ 저장: {out_path} ({size_mb:.2f} MB)")
print(f"   D  전체(만명): {[round(x/10000,1) for x in total_d]}")
print(f"   D+1 전체(만명): {[round(x/10000,1) for x in total_d1]}")
print("완료!")
