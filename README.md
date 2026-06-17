# Seoul Living Population D+1 Prediction

> **서울 생활인구 AI 예측 서비스** — 424개 행정동 x 24시간 실시간 예측 웹 대시보드

KAIST 정보경영프로그램 · AI for Business · 7조 팀프로젝트

**Live Demo**: [https://predition-seoul-people.web.app](https://predition-seoul-people.web.app)

---

## Overview

무료 공공데이터(달력, 기상, 대기질, 상권, 집객시설, 종사자, 교통)만으로 학습한 **LightGBM 모델**이 서울 전역의 행정동별 시간대별 생활인구를 예측합니다.

| 항목 | 내용 |
|---|---|
| 모델 | LightGBM (73개 변수, log1p 변환) |
| 단위 | 424개 행정동 x 24시간 |
| 학습 데이터 | 2022~2024 서울 생활인구 (KT·SKT 기반 실측) |
| 검증 정확도 | 전체 92.9% · 공휴일 91.3% · 대형상권 공휴일 89.5% |
| 기상 데이터 | Open-Meteo API (시간대별 예보) + 서울 열린데이터광장 (대기질) |

---

## Web Demo UI

### 좌측 패널

```
┌─────────────────────────────┐
│ [오늘] [내일]  ← 날짜 토글   │
├─────────────────────────────┤
│ 현재 시간대 서울 전체         │
│ 1,130.5만                   │
│ 평년 대비 ▼ -0.2%           │
├─────────────────────────────┤
│ ☀ 29.4°C                   │
│ 💧 58%  🌧 4%  😷 18㎍     │  ← 시간대별 날씨
├─────────────────────────────┤
│ [예측 인구] [평년 대비]      │  ← 지도 모드 토글
├─────────────────────────────┤
│ ◀ ────●──────────── ▶       │  ← 시간 슬라이더 (0~23시)
│ [현재] [재생] [피크]         │
├─────────────────────────────┤
│ ▁▂▃▅▇█▇▆▅▄▃▂               │  ← 24시간 미니 차트
├─────────────────────────────┤
│ 인구 Top 5 / 상승 Top 5     │  ← 랭킹 (클릭→지도 이동)
├─────────────────────────────┤
│ 인구 밀도 범례               │
└─────────────────────────────┘
```

### 지도 (우측)

- **Leaflet** 기반 다크모드 Choropleth 지도
- **예측 인구 모드**: 파랑→노랑 (0~9만+ 명)
- **평년 대비 모드**: 파랑(감소)→회색(동일)→빨강(증가) (-20%~+20%)
- **행정동 클릭 팝업**: 예측값, 평년 대비 %, 24시간 차트(예측 + 평년 점선), 종사자/사업체
- **팝업 내 바 클릭**: 해당 시간으로 전체 대시보드 이동

### 기능 요약

| 기능 | 설명 |
|---|---|
| D/D+1 토글 | 오늘과 내일 예측 전환 |
| 시간대별 날씨 | Open-Meteo 기온, 강수확률, 습도가 슬라이더에 연동 |
| 평년 대비 | 같은 요일 x 시간의 2022~2024 평균과 비교 |
| Top 5 랭킹 | 인구수 / 평년대비 상승률 기준, 클릭 시 지도 이동 |
| 자동 재생 | 0~23시 애니메이션 |
| 현재 시간 | 접속 시 현재 시각 자동 선택 |

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│ Data Sources                                             │
│                                                          │
│  Open-Meteo API ──→ 시간대별 기온/강수확률/습도/풍속      │
│  GitHub realtime ──→ PM2.5/PM10 대기질 (서울 열린데이터)   │
│  Calendar Logic ──→ 요일/공휴일/방학/급여일               │
│  Dong Static ─────→ 상권/집객시설/종사자/교통 (학습시 고정) │
└──────────────┬───────────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────────┐
│ 04_realtime_predict.py                                   │
│                                                          │
│  ① 날씨 fetch (Open-Meteo 48h + GitHub 대기질)           │
│  ② 달력 피처 계산                                        │
│  ③ LightGBM 모델로 424동 x 24h x 2일 예측                │
│  ④ 베이스라인(동x요일x시간 평균) 대비 계산                 │
│  ⑤ today_predictions.json 생성                           │
└──────────────┬───────────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────────┐
│ Firebase Hosting (public/)                               │
│                                                          │
│  index.html ─────→ Leaflet 지도 + 사이드 패널 대시보드    │
│  data/today_predictions.json ──→ D/D+1 예측 + 날씨       │
│  data/dong_meta.json ──→ 동 이름/자치구/종사자/사업체      │
│  data/val_metrics.json ──→ 모델 검증 성능                 │
└──────────────────────────────────────────────────────────┘
```

---

## Folder Structure

```
demo/
├── public/                     ← Firebase 호스팅 루트 (배포 대상)
│   ├── index.html              ← 메인 대시보드 (단일 파일, ~650줄)
│   └── data/
│       ├── today_predictions.json  ← D/D+1 예측 + 시간대별 날씨
│       ├── dong_meta.json          ← 동 메타 (이름, 자치구, 종사자 등)
│       ├── val_metrics.json        ← 모델 검증 성능
│       └── predictions.json        ← 대표 9일 검증 데이터 (레거시)
├── scripts/
│   ├── 01_train.py             ← LightGBM 학습 (→ artifacts/)
│   ├── 02_eval_predict.py      ← 2025 검증 + 대표날짜 예측
│   ├── 03_today_predict.py     ← 단일 날짜 예측 (평년값 기반)
│   └── 04_realtime_predict.py  ← 실시간 날씨 기반 D/D+1 예측 (운영용)
├── artifacts/                  ← 학습 산출물 (.gitignore)
│   ├── lgb_model.txt           ← LightGBM 모델
│   ├── dong_map.pkl            ← 동코드 → 모델 인덱스 매핑
│   ├── final_vars.pkl          ← 73개 변수 리스트
│   ├── baseline_lookup.parquet ← 동x요일x시간 평균 (평년 기준)
│   └── dong_static_features.parquet ← 동별 정적 피처
├── firebase.json               ← 호스팅 설정
├── .firebaserc                 ← 프로젝트 연결
└── README.md
```

---

## Data Flow: `today_predictions.json`

```jsonc
{
  "days": [
    {
      "date": "2026-06-18",
      "label": "6월 18일 (목)",
      "tag": "오늘",
      "dow": 3,
      "is_holiday": 0,
      "hourly_total": [10549000, ...],  // 서울 전체 시간대별 합산
      "weather": {
        "hourly": [                     // 24개 — 시간대별 날씨
          {"temp": 20.9, "humidity": 84, "precip_prob": 45, "icon": "🌦️", "desc": "이슬비", ...},
          ...
        ],
        "temp_max": 29.8, "temp_min": 19.3,
        "pm25": 18, "pm25_grade": "보통",
        ...
      },
      "data": {
        "11680660": {                   // 동코드
          "m": [26086, 26159, ...],     // 24h 모델 예측
          "b": [15690, 15699, ...]      // 24h 베이스라인 (평년)
        },
        ...                             // 424개 동
      }
    },
    { /* D+1 (내일) — 동일 구조 */ }
  ]
}
```

---

## Quick Start

### 1. 로컬 확인

```bash
cd public
python3 -m http.server 8000
# → http://localhost:8000
```

### 2. 예측 데이터 갱신 (실시간 날씨 반영)

```bash
# artifacts/ 에 학습된 모델이 필요합니다
pip install lightgbm pandas pyarrow

python3 scripts/04_realtime_predict.py          # 오늘+내일 예측
python3 scripts/04_realtime_predict.py 2026-07-01  # 특정 날짜
```

### 3. Firebase 배포

```bash
npm install -g firebase-tools
firebase login
cd demo && firebase use --add    # 프로젝트 선택
firebase deploy --only hosting
```

---

## Model Details

- **학습**: 2022~2024 서울 생활인구 (약 1,115만 행)
- **변수 73개**: 달력(11) + 기상(9) + 대기질(11) + 상가(11) + 집객시설(19) + 종사자(4) + OSM(6) + 교통(2)
- **목적변수**: `log1p(총생활인구)`
- **베이스라인**: 같은 동 x 같은 요일 x 같은 시간의 2022~2024 평균 (Seasonal Naive)
- **핵심 인사이트**: 평상일엔 베이스라인도 정확하지만, 공휴일 같은 충격일에 외생변수 기반 모델의 가치가 발현 (정확도 격차 +14.8%p)

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Model | LightGBM |
| Weather API | Open-Meteo (무료, 키 불필요) |
| Air Quality | 서울 열린데이터광장 실시간 API |
| Map | Leaflet.js + CartoDB Dark Tiles |
| Boundary | GeoJSON (raqoon886/Local_HangJeongDong) |
| Frontend | Vanilla HTML/JS (단일 파일, 프레임워크 없음) |
| Hosting | Firebase Hosting |
| Font | Inter (Google Fonts) |

---

## License

KAIST 학술 프로젝트 목적으로 제작되었습니다.
