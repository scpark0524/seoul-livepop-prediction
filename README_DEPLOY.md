# 서울 생활인구 D+1 예측 — 데모 & Firebase 배포 가이드

KAIST · 비즈니스 응용을 위한 인공지능 · 7조

## 1. 폴더 구조
```
demo/
├─ public/                  ← Firebase 호스팅 루트 (이 폴더가 배포됨)
│  ├─ index.html            ← 지도 데모 (Leaflet)
│  └─ data/
│     ├─ predictions.json   ← 대표 9일 × 424동 × 24시간 (실제/모델/베이스라인)
│     ├─ dong_meta.json     ← 동 이름·자치구·종사자·상권 등 메타
│     └─ val_metrics.json   ← 2025 검증 성능(정확도)
├─ scripts/
│  ├─ 01_train.py           ← LightGBM 재학습 (모델·베이스라인 저장)
│  └─ 02_eval_predict.py    ← 2025 평가 + 데모 예측 JSON 생성
├─ artifacts/               ← 학습 산출물(모델·메트릭) — 배포 제외
├─ firebase.json            ← 호스팅 설정
└─ .firebaserc             ← 프로젝트 별칭(아래에서 교체)
```

## 2. 로컬에서 먼저 확인 (배포 전)
`public/` 에서 정적 서버를 띄워 브라우저로 확인합니다. (index.html을 더블클릭하면 fetch가 막히므로 서버로 띄워야 함)
```bash
cd demo/public
python3 -m http.server 8000
# 브라우저 → http://localhost:8000
```

## 3. Firebase 배포 (최초 1회)
사전: Node.js 설치, 그리고 https://console.firebase.google.com 에서 프로젝트 1개 생성(예: `seoul-livepop-demo`).

```bash
# (1) CLI 설치
npm install -g firebase-tools

# (2) 로그인 (브라우저 인증 창이 뜸 — 본인 Google 계정)
firebase login

# (3) demo 폴더에서 프로젝트 연결 (방금 만든 프로젝트 ID로)
cd demo
firebase use --add        # 목록에서 프로젝트 선택, alias=default
#   또는 .firebaserc 의 "seoul-livepop-demo" 를 본인 프로젝트 ID로 직접 수정

# (4) 배포
firebase deploy --only hosting
```
배포가 끝나면 `https://<프로젝트ID>.web.app` URL이 출력됩니다. 이 주소가 실제 서비스 페이지입니다.

## 4. 데이터/모델 갱신 시
샌드박스(또는 Colab)에서 재실행 후 `public/data/` 의 json만 다시 배포하면 됩니다.
```bash
python3 scripts/01_train.py 0.05         # 모델·베이스라인
python3 scripts/02_eval_predict.py        # predictions.json·val_metrics.json
firebase deploy --only hosting
```

## 5. 행정동 경계(GeoJSON)
런타임에 브라우저가 공개 GeoJSON(raqoon886/Local_HangJeongDong, 현행 행정동)을 불러와
`adm_cd2` 앞 8자리 = 우리 dong_code 로 조인합니다. (코드/이름 다중 폴백 내장)
오프라인 배포가 필요하면 해당 geojson을 `public/data/seoul.geojson` 로 받아
index.html의 `GEO_URLS` 맨 앞에 `"./data/seoul.geojson"` 을 추가하세요.

## 6. 주의
- `artifacts/` 와 `scripts/`, `*.md` 는 `firebase.json` ignore 규칙으로 배포되지 않습니다(공개 = public/ 만).
- 모델은 5% 표본 학습본입니다(설명서상 5~50% 표본 성능 거의 동일, MAE 1,670~1,690). 발표 수치(2025 정확도 92.9%)를 재현합니다.
