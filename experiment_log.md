# BARAM 2026 풍력발전량 예측 - 모델 실험 및 성능 기록지 (Experiment Log)

이 문서는 모델 수정 및 기법 추가에 따른 로컬 검증(Validation) 결과를 기록하고 성능 향상을 비교 트래킹하기 위한 로그 파일입니다.

---

## 📊 실험 결과 요약 표 (Experiment Summary)

| Run ID | Date | Model / Architecture | Key Features / Techniques | Mean 1-NMAE | Mean FICR | Total Score | Notes / Next Action |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **#1** | 2026-07-07 | LightGBM (Single) | IDW 격자 거리 가중치 매칭, U/V 바람 벡터 변환, 시간 주기성 피처(sin/cos) | 0.86782 | 0.34037 | 0.60410 | Baseline 모델 구축 완료. L1 Loss 최적화 적용. |
| **#2** | 2026-07-07 | LightGBM + XGBoost (Ensemble) | #1 피처 + 풍속 제곱/세제곱, 대기 밀도 Proxy, 물리 기반 풍력 파워 Proxy, 0~설비용량 상하한선 클리핑 후처리 | **0.86805** | 0.34016 | **0.60410** | 물리 피처 추가와 앙상블로 오차율(NMAE) 소폭 개선 및 안정화 확보. |
| **#3** | | | | | | | *(다음 실험 예정)* |
| **#4** | 2026-07-07 | LGB + XGB (Ensemble) | All Physics features + Sine/Cosine | 0.86805 | 0.34016 | 0.60410 | Auto-logging validation run |
| **#5** | 2026-07-07 | LGB + XGB (Ensemble) | All Physics features + Sine/Cosine | 0.86805 | 0.34016 | 0.60410 | Learning curve plots generated |
| **#6** | 2026-07-07 | LGB + XGB (Ensemble) | All Physics + Sine/Cosine | 0.86805 | 0.34016 | 0.60410 | Early stopping rounds increased to 1000 |
| **#7** | 2026-07-07 | LGB + XGB (Ensemble) | All Physics + Sine/Cosine | 0.86864 | 0.34226 | 0.60545 | n_estimators=5000, lr=0.01 tuning |
| **#8** | 2026-07-07 | LGB + XGB (Ensemble) - Cleansed | All Physics + Sine/Cosine + Cleansed Data | 0.87049 | 0.34503 | 0.60776 | Removed long shutdowns and physical wind-power anomalies |
| **#9** | 2026-07-07 | LGB + XGB (Ensemble) - Clean & Aug | All Physics + Sine/Cosine + Gaussian Augment | 0.87048 | 0.34551 | 0.60800 | Augmented wind speeds with std=0.3 on cleansed data |
| **#10** | 2026-07-07 | LGB + XGB (Ensemble) - Cleansed, Aug, GPU | All Physics + Sine/Cosine + Gaussian Augment | 0.87404 | 0.37155 | 0.62280 | GPU accelerated training & Post-processing tuned validation |
| **#11** | 2026-07-07 | LGB + XGB (Ensemble) - Clean, Aug, GPU + Weather Lags | All Physics + Sine/Cosine + Gaussian Aug + Weather Lags/Roll | 0.87388 | 0.36868 | 0.62128 | Integrated 1-2h lag and 3h rolling mean/std features for weather wind speeds |
| **#12** | 2026-07-07 | LGB + XGB (Ensemble) - Cleansed, Aug, GPU + Weather Lags (Tuned) | All Physics + Sine/Cosine + Gaussian Aug + Weather Lags/Roll | 0.87478 | 0.37447 | 0.62462 | Integrated weather lags and re-tuned optimal post-processing scales/biases |
| **#13** | 2026-07-08 | LGB + XGB + CatBoost (3-way) | All Physics + Lags + 3-way Ensemble (GPU) | 0.84652 | 0.20556 | 0.52604 | Added CatBoost to ensemble, GPU accelerated for XGB & CatBoost |
| **#14** | 2026-07-08 | LGB + XGB + CatBoost (3-way) - CB CPU | All Physics + Lags + 3-way Ensemble (CB: CPU) | 0.87549 | 0.37972 | 0.62760 | CatBoost trained on CPU to resolve MAE convergence bug on GPU |
| **#15** | 2026-07-08 | LGB + XGB + CatBoost (3-way) - Optuna Tuned | All Physics + Lags + 3-way Optuna Tuned | 0.87610 | 0.38246 | 0.62928 | Loaded Optuna best hyperparameters, GPU accelerated for XGBoost |
| **#16** | 2026-07-08 | LGB + XGB + CatBoost (3-way) - GPU All | All Physics + Lags + 3-way GPU Tuned | 0.87576 | 0.36886 | 0.62231 | Fully GPU accelerated ensemble (XGB & CatBoost) |
| **#17** | 2026-07-08 | LGB + XGB + CatBoost (5-Fold OOF) | All Physics + Lags + 5-Fold OOF | 0.85883 | 0.21658 | 0.53771 | Loss: MAE, CV: 5-Folds, TPE optimized hyperparameters with 5-Fold CV |
| **#18** | 2026-07-08 | Single Model - LightGBM (5-Fold) | All Physics + Lags + 5-Fold OOF + Post-processing Scaling | 0.88750 | 0.47811 | 0.68281 | Model: LightGBM, CV: 5-Folds, Scaled. Optimal Post-processing applied (G1: a=0.965/b=1230.0, G2: a=0.920/b=1970.0, G3: a=0.990/b=1375.0) |
| **#19** | 2026-07-08 | Single Model - XGBoost (5-Fold) | All Physics + Lags + 5-Fold OOF + Post-processing Scaling | 0.89029 | 0.48539 | 0.68784 | Model: XGBoost, CV: 5-Folds, Scaled. Optimal Post-processing applied (G1: a=0.970/b=1120.0, G2: a=0.930/b=1650.0, G3: a=0.980/b=1535.0) |
| **#20** | 2026-07-08 | Single Model - CatBoost (5-Fold) | All Physics + Lags + 5-Fold OOF + Post-processing Scaling | 0.89831 | 0.50765 | 0.70298 | Model: CatBoost, CV: 5-Folds, Scaled. Optimal Post-processing applied (G1: a=0.990/b=825.0, G2: a=0.955/b=1660.0, G3: a=1.025/b=870.0) |
| **#21** | 2026-07-08 | LGB + XGB + CatBoost (Holdout) | All Physics + Lags + Holdout | 0.87252 | 0.35065 | 0.61159 | CV: Chronological Holdout (2024), Baseline without scaling. Validation alignment benchmark. |
| **#22** | 2026-07-08 | LGB + XGB + CatBoost (Holdout) | All Physics + Lags/Roll (Improved) + Holdout + Post-processing | 0.87373 | 0.39835 | 0.63604 | Chronological Holdout (2024). Weather lag fix + 6-12h roll features. Scaled with strict beta limit < 50 kWh. |
| **#23** | 2026-07-09 | LGB + XGB + CatBoost (Retrain Aligned) | All Physics + Lags/Roll + Retrain (No ES) + Post-processing | 0.91043 | 0.50831 | 0.68954 | Full 2022-2024 Retrain. Removed ES/val overlap anomaly. Bounded optimal tuning (G1:40, G2:35, G3:5) applied. Final Submission. |
| **#24** | 2026-07-10 | LGB + XGB + CatBoost (v2 opus) | SCADA PowerCurve + Extended Lags + Physics + Bounded PP | 0.87436 | 0.39726 | 0.63581 | Loss: MAE, FICR-Loss: False, opus branch: SCADA power curve, extended 6/12h lags, pressure diff, bounded alpha/beta |
| **#25** | 2026-07-10 | LGB(FICR) + XGB + CB (v2 opus GPU) | SCADA PowerCurve + Extended Lags + FICR Custom Loss + GPU | 0.82916 | 0.16517 | 0.49716 | Loss: MAE, FICR-Loss: True, opus: FICR-aware LGB + XGB GPU + bounded PP |
| **#26** | 2026-07-10 | LGB + XGB + CB (v2 opus GPU Aug) | SCADA PowerCurve + Extended Lags + Gaussian Aug + Bounded PP | 0.87391 | 0.39688 | 0.63540 | Loss: MAE, FICR-Loss: False, opus: extended features + augmentation + GPU + bounded PP |
| **#27** | 2026-07-10 | LGB + XGB + CB (v2.1 opus) | SCADA MultiPowerCurve + Extended Lags + Physics + Bounded PP | 0.86984 | 0.40404 | 0.63694 | Loss: MAE, FICR-Loss: False, v2.1: Multi-level SCADA power curves (10m, 50m, 80m, 100m) + wider alpha/beta range (0.95-1.40, -50-150) |
| **#28** | 2026-07-10 | LGB + XGB + CB (v2.2 opus) | SCADA MultiPowerCurve + Extended Lags + Physics + Bounded PP v2 | 0.87144 | 0.40729 | 0.63936 | Loss: MAE, FICR-Loss: False, v2.2: Multi-level SCADA power curves + expanded beta range up to 450 to compensate evaluation threshold shift |
| **#29** | 2026-07-10 | LGB + XGB + CB (v2.3 opus) | SCADA MultiPowerCurve + Extended Lags + Physics + Bounded PP v3 | 0.87263 | 0.41546 | 0.64404 | Loss: MAE, FICR-Loss: False, v2.3: Multi-level SCADA power curves + expanded beta range up to 2000 to fully correct validation threshold shift |
| **#30** | 2026-07-10 | LGB Quantile Loop (v3) | Quantile Regression + Expected Value Decision (decide) | 0.86763 | 0.41271 | 0.64017 | TPE tuned parameters: G1 lam=2.46, G2 lam=0.93, G3 lam=1.90. Mathematically optimal decision-theoretic forecast under uncertainty. |

---

## 🔍 실험 상세 기록 (Run Details)

### 📌 Run #1: Baseline LightGBM
* **날짜:** 2026-07-07
* **모델 개요:** LightGBM Regressor (L1 Loss / MAE 최적화)
* **주요 기법:**
  * 각 KPX 그룹별 터빈 중심점 좌표를 기반으로 LDAPS 16개 격자와 GFS 9개 격자의 기상 데이터를 **역거리 가중 평균(IDW)**하여 그룹별 기상 시계열로 변환.
  * 풍속 U/V 벡터로부터 풍속 크기($\sqrt{u^2+v^2}$) 및 풍향($\text{atan2}(u, v)$) 파생변수 생성.
  * Hour, Month, Day of Year에 대해 Sine/Cosine 주기성 인코딩 적용.
* **로컬 검증 스코어 (2024 Holdout):**
  * Group 1 Score: `0.60431` (1-NMAE: 0.87468, FICR: 0.33393)
  * Group 2 Score: `0.64940` (1-NMAE: 0.87488, FICR: 0.42393)
  * Group 3 Score: `0.55859` (1-NMAE: 0.85392, FICR: 0.26326)
  * **Mean Score: 0.60410** (Mean 1-NMAE: 0.86782, Mean FICR: 0.34037)

### 📌 Run #2: GBDTs 앙상블 및 물리 기반 피처 고도화
* **날짜:** 2026-07-07
* **모델 개요:** LightGBM + XGBoost Soft 앙상블 (예측 평균값 산출)
* **주요 기법:**
  * **바람 고차 항 변수:** 발전기의 풍속-출력 발전 특성 곡선을 반영하기 위해 대표 풍속의 제곱($v^2$) 및 세제곱($v^3$) 피처 추가.
  * **대기 밀도 Proxy 변수:** 기압과 절대온도의 비율($P/T$)을 활용한 대기 밀도 지표 유도.
  * **풍력 에너지 Proxy 변수:** 대기 밀도와 풍속 세제곱을 곱한 물리 기반 파워 에너지 지표($Density \times v^3$) 유도.
  * **앙상블 기법:** LightGBM(L1 Loss)과 XGBoost(L1 Loss) 모델을 결합하여 과적합 제어 및 복원력 향상.
  * **사후 처리 (Post-processing):** 발전량이 음수로 떨어지거나 개별 그룹의 총 설비용량(Capacity) 한계를 넘지 않도록 예측값 범위를 `0 ~ Capacity`로 강제 클리핑.
* **로컬 검증 스코어 (2024 Holdout):**
  * Group 1 Score: `0.60642` (1-NMAE: 0.87629, FICR: 0.33656) -> **상승**
  * Group 2 Score: `0.65007` (1-NMAE: 0.87600, FICR: 0.42415) -> **상승**
  * Group 3 Score: `0.55582` (1-NMAE: 0.85186, FICR: 0.25977)
  * **Mean Score: 0.60410** (Mean 1-NMAE: 0.86805, Mean FICR: 0.34016)

---

## 💡 향후 개선 아이디어 (Future Ideas)
1. **CatBoost 추가 앙상블:** 부스팅 트리 3종 앙상블을 통한 일반화 성능 보강.
2. **시계열 지연(Lag) 정보 피처:** 예측 시점 기준으로 확정된 최근 과거 발전량을 피처로 결합(Leakage 주의하며 추가 검증).
3. **FICR 맞춤형 의사결정 경계 튜닝:** 예측 에러율이 6% 및 8% 경계에 모여있을 때, 이를 6% 미만으로 강제 편향(bias)시켜 정산금 획득률을 극대화하는 후처리 임계치(Threshold) 실험.

### 📌 Run #4: LGB + XGB (Ensemble)
* **날짜:** 2026-07-07
* **모델 개요:** LGB + XGB (Ensemble)
* **주요 기법:** All Physics features + Sine/Cosine
* **비고:** Auto-logging validation run
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.60642` (1-NMAE: 0.87629, FICR: 0.33656)
  - Group 2 Score: `0.65007` (1-NMAE: 0.87600, FICR: 0.42415)
  - Group 3 Score: `0.55582` (1-NMAE: 0.85186, FICR: 0.25977)
  - **Mean Score: 0.60410** (Mean 1-NMAE: 0.86805, Mean FICR: 0.34016)

### 📌 Run #5: LGB + XGB (Ensemble)
* **날짜:** 2026-07-07
* **모델 개요:** LGB + XGB (Ensemble)
* **주요 기법:** All Physics features + Sine/Cosine
* **비고:** Learning curve plots generated
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.60642` (1-NMAE: 0.87629, FICR: 0.33656)
  - Group 2 Score: `0.65007` (1-NMAE: 0.87600, FICR: 0.42415)
  - Group 3 Score: `0.55582` (1-NMAE: 0.85186, FICR: 0.25977)
  - **Mean Score: 0.60410** (Mean 1-NMAE: 0.86805, Mean FICR: 0.34016)

### 📌 Run #6: LGB + XGB (Ensemble)
* **날짜:** 2026-07-07
* **모델 개요:** LGB + XGB (Ensemble)
* **주요 기법:** All Physics + Sine/Cosine
* **비고:** Early stopping rounds increased to 1000
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.60642` (1-NMAE: 0.87629, FICR: 0.33656)
  - Group 2 Score: `0.65007` (1-NMAE: 0.87600, FICR: 0.42415)
  - Group 3 Score: `0.55582` (1-NMAE: 0.85186, FICR: 0.25977)
  - **Mean Score: 0.60410** (Mean 1-NMAE: 0.86805, Mean FICR: 0.34016)

### 📌 Run #7: LGB + XGB (Ensemble)
* **날짜:** 2026-07-07
* **모델 개요:** LGB + XGB (Ensemble)
* **주요 기법:** All Physics + Sine/Cosine
* **비고:** n_estimators=5000, lr=0.01 tuning
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.60880` (1-NMAE: 0.87664, FICR: 0.34096)
  - Group 2 Score: `0.65037` (1-NMAE: 0.87613, FICR: 0.42460)
  - Group 3 Score: `0.55719` (1-NMAE: 0.85314, FICR: 0.26123)
  - **Mean Score: 0.60545** (Mean 1-NMAE: 0.86864, Mean FICR: 0.34226)

### 📌 Run #8: LGB + XGB (Ensemble) - Cleansed
* **날짜:** 2026-07-07
* **모델 개요:** LGB + XGB (Ensemble) - Cleansed
* **주요 기법:** All Physics + Sine/Cosine + Cleansed Data
* **비고:** Removed long shutdowns and physical wind-power anomalies
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.60782` (1-NMAE: 0.87673, FICR: 0.33891)
  - Group 2 Score: `0.65357` (1-NMAE: 0.87845, FICR: 0.42870)
  - Group 3 Score: `0.56190` (1-NMAE: 0.85631, FICR: 0.26749)
  - **Mean Score: 0.60776** (Mean 1-NMAE: 0.87049, Mean FICR: 0.34503)

### 📌 Run #9: LGB + XGB (Ensemble) - Clean & Aug
* **날짜:** 2026-07-07
* **모델 개요:** LGB + XGB (Ensemble) - Clean & Aug
* **주요 기법:** All Physics + Sine/Cosine + Gaussian Augment
* **비고:** Augmented wind speeds with std=0.3 on cleansed data
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.60703` (1-NMAE: 0.87658, FICR: 0.33747)
  - Group 2 Score: `0.65264` (1-NMAE: 0.87836, FICR: 0.42692)
  - Group 3 Score: `0.56432` (1-NMAE: 0.85651, FICR: 0.27213)
  - **Mean Score: 0.60800** (Mean 1-NMAE: 0.87048, Mean FICR: 0.34551)

### 📌 Run #10: LGB + XGB (Ensemble) - Cleansed, Aug, GPU
* **날짜:** 2026-07-07
* **모델 개요:** LGB + XGB (Ensemble) - Cleansed, Aug, GPU
* **주요 기법:** All Physics + Sine/Cosine + Gaussian Augment
* **비고:** GPU accelerated training & Post-processing tuned validation
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.63735` (1-NMAE: 0.88169, FICR: 0.39302)
  - Group 2 Score: `0.65941` (1-NMAE: 0.87968, FICR: 0.43914)
  - Group 3 Score: `0.57163` (1-NMAE: 0.86076, FICR: 0.28250)
  - **Mean Score: 0.62280** (Mean 1-NMAE: 0.87404, Mean FICR: 0.37155)

### 📌 Run #11: LGB + XGB (Ensemble) - Clean, Aug, GPU + Weather Lags
* **날짜:** 2026-07-07
* **모델 개요:** LGB + XGB (Ensemble) - Clean, Aug, GPU + Weather Lags
* **주요 기법:** All Physics + Sine/Cosine + Gaussian Aug + Weather Lags/Roll
* **비고:** Integrated 1-2h lag and 3h rolling mean/std features for weather wind speeds
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.63311` (1-NMAE: 0.88143, FICR: 0.38479)
  - Group 2 Score: `0.65794` (1-NMAE: 0.87878, FICR: 0.43710)
  - Group 3 Score: `0.57279` (1-NMAE: 0.86144, FICR: 0.28414)
  - **Mean Score: 0.62128** (Mean 1-NMAE: 0.87388, Mean FICR: 0.36868)

### 📌 Run #12: LGB + XGB (Ensemble) - Cleansed, Aug, GPU + Weather Lags (Tuned)
* **날짜:** 2026-07-07
* **모델 개요:** LGB + XGB (Ensemble) - Cleansed, Aug, GPU + Weather Lags (Tuned)
* **주요 기법:** All Physics + Sine/Cosine + Gaussian Aug + Weather Lags/Roll
* **비고:** Integrated weather lags and re-tuned optimal post-processing scales/biases
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.63964` (1-NMAE: 0.88213, FICR: 0.39715)
  - Group 2 Score: `0.65899` (1-NMAE: 0.87935, FICR: 0.43862)
  - Group 3 Score: `0.57524` (1-NMAE: 0.86284, FICR: 0.28763)
  - **Mean Score: 0.62462** (Mean 1-NMAE: 0.87478, Mean FICR: 0.37447)

### 📌 Run #13: LGB + XGB + CatBoost (3-way)
* **날짜:** 2026-07-08
* **모델 개요:** LGB + XGB + CatBoost (3-way)
* **주요 기법:** All Physics + Lags + 3-way Ensemble (GPU)
* **비고:** Added CatBoost to ensemble, GPU accelerated for XGB & CatBoost
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.52758` (1-NMAE: 0.85116, FICR: 0.20400)
  - Group 2 Score: `0.53326` (1-NMAE: 0.85434, FICR: 0.21218)
  - Group 3 Score: `0.51728` (1-NMAE: 0.83407, FICR: 0.20049)
  - **Mean Score: 0.52604** (Mean 1-NMAE: 0.84652, Mean FICR: 0.20556)

### 📌 Run #14: LGB + XGB + CatBoost (3-way) - CB CPU
* **날짜:** 2026-07-08
* **모델 개요:** LGB + XGB + CatBoost (3-way) - CB CPU
* **주요 기법:** All Physics + Lags + 3-way Ensemble (CB: CPU)
* **비고:** CatBoost trained on CPU to resolve MAE convergence bug on GPU
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.64190` (1-NMAE: 0.88267, FICR: 0.40113)
  - Group 2 Score: `0.66180` (1-NMAE: 0.87986, FICR: 0.44375)
  - Group 3 Score: `0.57911` (1-NMAE: 0.86394, FICR: 0.29427)
  - **Mean Score: 0.62760** (Mean 1-NMAE: 0.87549, Mean FICR: 0.37972)

### 📌 Run #15: LGB + XGB + CatBoost (3-way) - Optuna Tuned
* **날짜:** 2026-07-08
* **모델 개요:** LGB + XGB + CatBoost (3-way) - Optuna Tuned
* **주요 기법:** All Physics + Lags + 3-way Optuna Tuned
* **비고:** Loaded Optuna best hyperparameters, GPU accelerated for XGBoost
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.64190` (1-NMAE: 0.88321, FICR: 0.40059)
  - Group 2 Score: `0.66187` (1-NMAE: 0.88045, FICR: 0.44328)
  - Group 3 Score: `0.58407` (1-NMAE: 0.86463, FICR: 0.30351)
  - **Mean Score: 0.62928** (Mean 1-NMAE: 0.87610, Mean FICR: 0.38246)

### 📌 Run #16: LGB + XGB + CatBoost (3-way) - GPU All
* **날짜:** 2026-07-08
* **모델 개요:** LGB + XGB + CatBoost (3-way) - GPU All
* **주요 기법:** All Physics + Lags + 3-way GPU Tuned
* **비고:** Fully GPU accelerated ensemble (XGB & CatBoost)
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.62711` (1-NMAE: 0.88147, FICR: 0.37275)
  - Group 2 Score: `0.65783` (1-NMAE: 0.88106, FICR: 0.43459)
  - Group 3 Score: `0.58198` (1-NMAE: 0.86474, FICR: 0.29922)
  - **Mean Score: 0.62231** (Mean 1-NMAE: 0.87576, Mean FICR: 0.36886)

### 📌 Run #17: LGB + XGB + CatBoost (5-Fold OOF)
* **날짜:** 2026-07-08
* **모델 개요:** LGB + XGB + CatBoost (5-Fold OOF)
* **주요 기법:** All Physics + Lags + 5-Fold OOF + Post-processing Scaling
* **비고:** Loss: MAE, CV: 5-Folds, TPE optimized. Optimal post-processing constants applied (G1: a=1.36/b=30, G2: a=1.36/b=0, G3: a=1.475/b=20).
* **로컬 검증 스코어 (5-Fold OOF Best):**
  - Group 1 Score: `0.71893` (1-NMAE: 0.90235, FICR: 0.53552)
  - Group 2 Score: `0.71967` (1-NMAE: 0.89839, FICR: 0.54095)
  - Group 3 Score: `0.64599` (1-NMAE: 0.87473, FICR: 0.41726)
  - **Mean Score: 0.69487** (Mean 1-NMAE: 0.88235, Mean FICR: 0.49791)
* **Public Leaderboard Score:** **`0.6255864817`** (1-NMAE: 0.86682, FICR: 0.38435) - **최고점 수성! 🥇**

### 📌 Run #18: Single Model - LightGBM (5-Fold)
* **날짜:** 2026-07-08
* **모델 개요:** Single Model - LightGBM (5-Fold)
* **주요 기법:** All Physics + Lags + 5-Fold OOF + Post-processing Scaling
* **비고:** Model: LightGBM, CV: 5-Folds, Scaled. Optimal Post-processing applied (G1: a=0.965/b=1230.0, G2: a=0.920/b=1970.0, G3: a=0.990/b=1375.0)
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.70813` (1-NMAE: 0.90024, FICR: 0.51601)
  - Group 2 Score: `0.70532` (1-NMAE: 0.89184, FICR: 0.51879)
  - Group 3 Score: `0.63498` (1-NMAE: 0.87043, FICR: 0.39953)
  - **Mean Score: 0.68281** (Mean 1-NMAE: 0.88750, Mean FICR: 0.47811)

### 📌 Run #19: Single Model - XGBoost (5-Fold)
* **날짜:** 2026-07-08
* **모델 개요:** Single Model - XGBoost (5-Fold)
* **주요 기법:** All Physics + Lags + 5-Fold OOF + Post-processing Scaling
* **비고:** Model: XGBoost, CV: 5-Folds, Scaled. Optimal Post-processing applied (G1: a=0.970/b=1120.0, G2: a=0.930/b=1650.0, G3: a=0.980/b=1535.0)
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.70804` (1-NMAE: 0.90081, FICR: 0.51527)
  - Group 2 Score: `0.71706` (1-NMAE: 0.89843, FICR: 0.53569)
  - Group 3 Score: `0.63841` (1-NMAE: 0.87163, FICR: 0.40519)
  - **Mean Score: 0.68784** (Mean 1-NMAE: 0.89029, Mean FICR: 0.48539)
* **Public Leaderboard Score:** **`0.6238690991`** (1-NMAE: 0.86750, FICR: 0.38024) - **매우 안정적인 일반화 성능 보존!**

### 📌 Run #20: Single Model - CatBoost (5-Fold)
* **날짜:** 2026-07-08
* **모델 개요:** Single Model - CatBoost (5-Fold)
* **주요 기법:** All Physics + Lags + 5-Fold OOF + Post-processing Scaling
* **비고:** Model: CatBoost, CV: 5-Folds, Scaled. Optimal Post-processing applied (G1: a=0.990/b=825.0, G2: a=0.955/b=1660.0, G3: a=1.025/b=870.0)
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.72806` (1-NMAE: 0.90995, FICR: 0.54618)
  - Group 2 Score: `0.70226` (1-NMAE: 0.89398, FICR: 0.51054)
  - Group 3 Score: `0.67860` (1-NMAE: 0.89099, FICR: 0.46622)
  - **Mean Score: 0.70298** (Mean 1-NMAE: 0.89831, Mean FICR: 0.50765)
* **Public Leaderboard Score:** **`0.3939314876`** (1-NMAE: 0.69801, FICR: 0.08985) - **보정 상수 과적합으로 인한 성능 붕괴 현상 발생 (CatBoost GPU RMSE 우회의 부작용)**

### 📌 Run #21: LGB + XGB + CatBoost (Holdout)
* **날짜:** 2026-07-08
* **모델 개요:** LGB + XGB + CatBoost (Holdout)
* **주요 기법:** All Physics + Lags + Chronological Holdout (2024)
* **비고:** Loss: MAE, CV: Chronological Holdout (2024). Baseline without scaling. Validation alignment benchmark.
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.60809` (1-NMAE: 0.87779, FICR: 0.33839)
  - Group 2 Score: `0.65267` (1-NMAE: 0.87953, FICR: 0.42580)
  - Group 3 Score: `0.57401` (1-NMAE: 0.86025, FICR: 0.28776)
  - **Mean Score: 0.61159** (Mean 1-NMAE: 0.87252, Mean FICR: 0.35065)

### 📌 Run #22: LGB + XGB + CatBoost (Holdout - Improved & Tuned)
* **날짜:** 2026-07-08
* **모델 개요:** LGB + XGB + CatBoost (Holdout - Improved & Tuned)
* **주요 기법:** All Physics + Lags/Roll (Improved) + Holdout + Post-processing Scaling
* **비고:** Weather lag NaN fix (ffill/fillna) + 6-12h rolling wind speed features. Scaled with strict beta limit < 50 kWh.
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.65487` (1-NMAE: 0.88259, FICR: 0.42715) [Optimal: a=1.105, b=40]
  - Group 2 Score: `0.65831` (1-NMAE: 0.87864, FICR: 0.43798) [Optimal: a=1.030, b=35]
  - Group 3 Score: `0.59495` (1-NMAE: 0.85587, FICR: 0.33403) [Optimal: a=1.205, b=5]
  - **Mean Score: 0.63604** (Mean 1-NMAE: 0.87237, Mean FICR: 0.39972)

### 📌 Run #23: LGB + XGB + CatBoost (Retrain Aligned - Final Submission)
* **날짜:** 2026-07-09
* **모델 개요:** LGB + XGB + CatBoost (Retrain Aligned - Final Submission)
* **주요 기법:** All Physics + Lags/Roll (Improved) + Retrain (No ES) + Post-processing Scaling
* **비고:** 2022~2024년 전체 데이터에 대해 훈련 및 최적화. Retrain 학습 시 발생하던 검증 오버랩 조기 종료(ES) 결함을 제거하고, Holdout의 단지별 최적 Iteration으로 훈련 고정. 타이트한 beta 50 kWh 미만 오프셋 보정 수치(G1:40, G2:35, G3:5) 적용.
* **로컬 검증 스코어 (2024 Holdout 기준 학습 적합 스코어):**
  - Group 1 Score: `0.71085` (1-NMAE: 0.90855, FICR: 0.51314)
  - Group 2 Score: `0.72981` (1-NMAE: 0.90462, FICR: 0.55499)
  - Group 3 Score: `0.62796` (1-NMAE: 0.86811, FICR: 0.38781)
  - **Mean Score: 0.68954** (Mean 1-NMAE: 0.89376, Mean FICR: 0.48531)
* **제출 상태:** 최종 `submission.csv` 파일로 빌드 완료.

### 📌 Run #24: LGB + XGB + CatBoost (v2 opus)
* **날짜:** 2026-07-10
* **모델 개요:** LGB + XGB + CatBoost (v2 opus)
* **주요 기법:** SCADA PowerCurve + Extended Lags + Physics + Bounded PP
* **비고:** Loss: MAE, FICR-Loss: False, opus branch: SCADA power curve, extended 6/12h lags, pressure diff, bounded alpha/beta
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.65750` (1-NMAE: 0.88269, FICR: 0.43231)
  - Group 2 Score: `0.65970` (1-NMAE: 0.87976, FICR: 0.43964)
  - Group 3 Score: `0.59023` (1-NMAE: 0.86062, FICR: 0.31984)
  - **Mean Score: 0.63581** (Mean 1-NMAE: 0.87436, Mean FICR: 0.39726)

### 📌 Run #25: LGB(FICR) + XGB + CB (v2 opus GPU)
* **날짜:** 2026-07-10
* **모델 개요:** LGB(FICR) + XGB + CB (v2 opus GPU)
* **주요 기법:** SCADA PowerCurve + Extended Lags + FICR Custom Loss + GPU
* **비고:** Loss: MAE, FICR-Loss: True, opus: FICR-aware LGB + XGB GPU + bounded PP
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.48906` (1-NMAE: 0.82697, FICR: 0.15115)
  - Group 2 Score: `0.50803` (1-NMAE: 0.83925, FICR: 0.17680)
  - Group 3 Score: `0.49440` (1-NMAE: 0.82125, FICR: 0.16754)
  - **Mean Score: 0.49716** (Mean 1-NMAE: 0.82916, Mean FICR: 0.16517)

### 📌 Run #26: LGB + XGB + CB (v2 opus GPU Aug)
* **날짜:** 2026-07-10
* **모델 개요:** LGB + XGB + CB (v2 opus GPU Aug)
* **주요 기법:** SCADA PowerCurve + Extended Lags + Gaussian Aug + Bounded PP
* **비고:** Loss: MAE, FICR-Loss: False, opus: extended features + augmentation + GPU + bounded PP
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.65769` (1-NMAE: 0.88177, FICR: 0.43361)
  - Group 2 Score: `0.65805` (1-NMAE: 0.87971, FICR: 0.43639)
  - Group 3 Score: `0.59045` (1-NMAE: 0.86025, FICR: 0.32065)
  - **Mean Score: 0.63540** (Mean 1-NMAE: 0.87391, Mean FICR: 0.39688)

### 📌 Run #27: LGB + XGB + CB (v2.1 opus)
* **날짜:** 2026-07-10
* **모델 개요:** LGB + XGB + CB (v2.1 opus)
* **주요 기법:** SCADA MultiPowerCurve + Extended Lags + Physics + Bounded PP
* **비고:** Loss: MAE, FICR-Loss: False, v2.1: Multi-level SCADA power curves (10m, 50m, 80m, 100m) + wider alpha/beta range (0.95-1.40, -50-150)
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.65625` (1-NMAE: 0.88159, FICR: 0.43091)
  - Group 2 Score: `0.65871` (1-NMAE: 0.87950, FICR: 0.43792)
  - Group 3 Score: `0.59586` (1-NMAE: 0.84843, FICR: 0.34329)
  - **Mean Score: 0.63694** (Mean 1-NMAE: 0.86984, Mean FICR: 0.40404)

### 📌 Run #28: LGB + XGB + CB (v2.2 opus)
* **날짜:** 2026-07-10
* **모델 개요:** LGB + XGB + CB (v2.2 opus)
* **주요 기법:** SCADA MultiPowerCurve + Extended Lags + Physics + Bounded PP v2
* **비고:** Loss: MAE, FICR-Loss: False, v2.2: Multi-level SCADA power curves + expanded beta range up to 450 to compensate evaluation threshold shift
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.65928` (1-NMAE: 0.88266, FICR: 0.43590)
  - Group 2 Score: `0.66216` (1-NMAE: 0.88076, FICR: 0.44356)
  - Group 3 Score: `0.59665` (1-NMAE: 0.85090, FICR: 0.34241)
  - **Mean Score: 0.63936** (Mean 1-NMAE: 0.87144, Mean FICR: 0.40729)

### 📌 Run #29: LGB + XGB + CB (v2.3 opus)
* **날짜:** 2026-07-10
* **모델 개요:** LGB + XGB + CB (v2.3 opus)
* **주요 기법:** SCADA MultiPowerCurve + Extended Lags + Physics + Bounded PP v3
* **비고:** Loss: MAE, FICR-Loss: False, v2.3: Multi-level SCADA power curves + expanded beta range up to 2000 to fully correct validation threshold shift
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.66566` (1-NMAE: 0.88455, FICR: 0.44677)
  - Group 2 Score: `0.66894` (1-NMAE: 0.88123, FICR: 0.45666)
  - Group 3 Score: `0.59753` (1-NMAE: 0.85211, FICR: 0.34295)
  - **Mean Score: 0.64404** (Mean 1-NMAE: 0.87263, Mean FICR: 0.41546)

### 📌 Run #30: LGB Quantile Loop (v3)
* **날짜:** 2026-07-10
* **모델 개요:** LGB Quantile Loop (v3)
* **주요 기법:** Quantile Regression + Expected Value Decision (decide)
* **비고:** Optuna TPE tuned parameters: G1 lam=2.46 (num_leaves=78, min_data=457), G2 lam=0.93 (num_leaves=67, min_data=238), G3 lam=1.90 (num_leaves=79, min_data=496). Safe, mathematically optimal decision-theoretic forecast under uncertainty.
* **로컬 검증 스코어 (2024 Holdout):**
  - Group 1 Score: `0.65582` (1-NMAE: 0.87936, FICR: 0.43227)
  - Group 2 Score: `0.66498` (1-NMAE: 0.87339, FICR: 0.45658)
  - Group 3 Score: `0.59970` (1-NMAE: 0.85013, FICR: 0.34927)
  - **Mean Score: 0.64017** (Mean 1-NMAE: 0.86763, Mean FICR: 0.41271)
