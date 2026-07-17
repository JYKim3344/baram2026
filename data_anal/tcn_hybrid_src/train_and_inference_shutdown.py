import os
import sys
import pickle
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

# 경로 수정 및 모듈 임포트
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from preprocess import load_train_dataset, preprocess_forecast_data, CAPACITIES
from utils import official_metric

TRAIN_DIR = "/home/applemango/workspace/baram2026/open_origin/train"
TEST_DIR = "/home/applemango/workspace/baram2026/open_origin/test"
ORIGIN_DIR = "/home/applemango/workspace/baram2026/open_origin"
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/saved_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

def main():
    print("==================== Phase 1 High-level: XGBoost + Shutdown Classifier (No TCN) ====================")
    
    # 1. 훈련 데이터 로드 (이상치 셧다운 보존: drop_anomalies=False)
    # 이 데이터에는 SCADA 10분 다중 통계량(mean, std, max, min)이 Resampling되어 포함되어 있습니다.
    df = load_train_dataset(TRAIN_DIR, drop_anomalies=False)
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'])
    
    # 기존 최적 파라미터 로드
    params_path = "/home/applemango/workspace/baram2026/past/xgb_best_params.json"
    with open(params_path, 'r') as f:
        best_params_all = json.load(f)
        
    # 기상 예보 입력 피처 정의 (테스트 셋에서도 사용 가능한 피처들)
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    
    actual_dict = {}
    pred_dict_reg = {}
    pred_dict_final = {}
    validation_summary = {}
    
    for g in [1, 2, 3]:
        target_col = f"kpx_group_{g}"
        capacity = CAPACITIES[target_col]
        print(f"\n>>> Processing {target_col}...")
        
        # 타깃 결측치 제거
        df_group = df.dropna(subset=[target_col]).reset_index(drop=True)
        
        # 2. SCADA 10분 다중 통계 피처를 이용해 정밀한 셧다운 라벨 정의
        # Group별 매핑되는 터빈의 풍속 평균(ws_mean)이 4.5 m/s 이상인데도 발전량이 0인 구간을 셧다운으로 간주
        if g == 1:
            ws_cols_scada = [f"vestas_wtg{i:02d}_ws_mean" for i in range(1, 7)]
        elif g == 2:
            ws_cols_scada = [f"vestas_wtg{i:02d}_ws_mean" for i in range(7, 13)]
        else:
            ws_cols_scada = [f"unison_wtg{i:02d}_ws_mean" for i in range(1, 6)]
            
        group_scada_ws_mean = df_group[ws_cols_scada].mean(axis=1)
        
        # 셧다운 정의: 실측 풍속 >= 4.5 이고 실제 발전량 == 0인 구간
        df_group['is_shutdown'] = ((group_scada_ws_mean >= 4.5) & (df_group[target_col] == 0.0)).astype(int)
        shutdown_count = df_group['is_shutdown'].sum()
        print(f"    - Identified Shutdown Hours: {shutdown_count} / {len(df_group)}")
        
        # Holdout 분할 (2024년 1월 1일 기준)
        train_mask = df_group['kst_dtm'] < '2024-01-01 00:00:00'
        val_mask = df_group['kst_dtm'] >= '2024-01-01 00:00:00'
        
        X_train = df_group.loc[train_mask, feature_cols].reset_index(drop=True)
        y_train_reg = df_group.loc[train_mask, target_col].reset_index(drop=True)
        y_train_cls = df_group.loc[train_mask, 'is_shutdown'].reset_index(drop=True)
        
        X_val = df_group.loc[val_mask, feature_cols].reset_index(drop=True)
        y_val_reg = df_group.loc[val_mask, target_col].reset_index(drop=True)
        y_val_cls = df_group.loc[val_mask, 'is_shutdown'].reset_index(drop=True)
        
        # 피처 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # 스케일러 저장
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_shutdown.pkl"), 'wb') as f:
            pickle.dump(scaler, f)
            
        # 3. 셧다운 분류 모델 학습 (XGBClassifier)
        # 클래스 불균형 조정을 위해 scale_pos_weight 부여
        pos_weight = (len(y_train_cls) - y_train_cls.sum()) / y_train_cls.sum() if y_train_cls.sum() > 0 else 1.0
        cls_params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'scale_pos_weight': pos_weight,
            'learning_rate': 0.05,
            'max_depth': 5,
            'random_state': 42,
            'device': 'cuda',
            'tree_method': 'hist',
            'n_estimators': 1000,
            'early_stopping_rounds': 100
        }
        
        clf = xgb.XGBClassifier(**cls_params)
        clf.fit(
            X_train_scaled, y_train_cls,
            eval_set=[(X_val_scaled, y_val_cls)],
            verbose=False
        )
        
        # 검증 세트 셧다운 확률 예측
        shutdown_probs = clf.predict_proba(X_val_scaled)[:, 1]
        
        # 4. 회귀 모델 학습 (XGBRegressor - 기존 최적 파라미터 적용)
        best_params = best_params_all[str(g)]
        reg_params = {
            'objective': 'reg:absoluteerror',
            'eval_metric': 'mae',
            'random_state': 42,
            'device': 'cuda',
            'tree_method': 'hist',
            'n_estimators': 3000,
            'early_stopping_rounds': 200
        }
        reg_params.update(best_params)
        
        reg_model = xgb.XGBRegressor(**reg_params)
        reg_model.fit(
            X_train_scaled, y_train_reg,
            eval_set=[(X_val_scaled, y_val_reg)],
            verbose=False
        )
        
        # 검증 세트 회귀 예측
        val_preds_reg = np.clip(reg_model.predict(X_val_scaled), 0.0, capacity)
        
        # 5. 사후 컷오프 결합 (예측 셧다운 확률 >= 0.65 이면 강제로 0.0 처리)
        val_preds_final = np.where(shutdown_probs >= 0.65, 0.0, val_preds_reg)
        
        actual_dict[target_col] = y_val_reg.values
        pred_dict_reg[target_col] = val_preds_reg
        pred_dict_final[target_col] = val_preds_final
        
        # 지표 산출비교
        _, _, _, raw_nmae_reg = official_metric({target_col: y_val_reg.values}, {target_col: val_preds_reg}, {target_col: capacity})
        score_final, one_minus_nmae_final, ficr_final, raw_nmae_final = official_metric(
            {target_col: y_val_reg.values}, {target_col: val_preds_final}, {target_col: capacity}
        )
        
        print(f"  * [Group {g} Comparison]")
        print(f"    - NMAE (Before Classification Filter) : {raw_nmae_reg*100:.4f}%")
        print(f"    - NMAE (After Classification Filter)  : {raw_nmae_final*100:.4f}%")
        print(f"    - FICR (After Filter)                 : {ficr_final*100:.4f}%")
        print(f"    - Score (After Filter)                : {score_final:.5f}")
        
        validation_summary[g] = {
            'score': score_final,
            'one_minus_nmae': one_minus_nmae_final,
            'ficr': ficr_final,
            'nmae': raw_nmae_final
        }
        
        # 모델 및 스케일러 저장
        with open(os.path.join(MODEL_SAVE_DIR, f"clf_group{g}.pkl"), 'wb') as f:
            pickle.dump(clf, f)
        with open(os.path.join(MODEL_SAVE_DIR, f"reg_group{g}.pkl"), 'wb') as f:
            pickle.dump(reg_model, f)
            
    # 전체 공식 점수 계산 및 요약 리포트
    print("\n==================== [OFFICIAL VALIDATION SCORE - Before vs After Classification Filter] ====================")
    score_reg, one_minus_nmae_reg, ficr_reg, _ = official_metric(actual_dict, pred_dict_reg, CAPACITIES)
    score_fin, one_minus_nmae_fin, ficr_fin, _ = official_metric(actual_dict, pred_dict_final, CAPACITIES)
    
    print("\n----------------------------------------------------------------------------")
    print(f"  * 셧다운 분류 필터 적용 전 총점  : {score_reg*100:.4f} 점 (NMAE: {(1.0 - one_minus_nmae_reg)*100:.4f}%)")
    print(f"  ★ 셧다운 분류 필터 적용 후 총점 : {score_fin*100:.4f} 점 (NMAE: {(1.0 - one_minus_nmae_fin)*100:.4f}%)")
    print(f"    - 1) 평균 예측오차율 (1 - NMAE): {one_minus_nmae_fin*100:.4f}%")
    print(f"    - 2) 정산금획득률 (FICR)        : {ficr_fin*100:.4f}%")
    print("----------------------------------------------------------------------------")
    
    # -----------------------------------------------------------------
    # 최종 테스트 데이터 추론 및 제출물 생성
    # -----------------------------------------------------------------
    print("\n==================== Start Final Test Inference with Shutdown Filter ====================")
    sub_path = os.path.join(ORIGIN_DIR, "sample_submission.csv")
    df_sub = pd.read_csv(sub_path)
    df_sub['forecast_kst_dtm'] = pd.to_datetime(df_sub['forecast_kst_dtm'])
    
    df_ldaps_test = pd.read_csv(os.path.join(TEST_DIR, "ldaps_test.csv"))
    df_ldaps_test['forecast_kst_dtm'] = pd.to_datetime(df_ldaps_test['forecast_kst_dtm'])
    df_ldaps_hourly = df_ldaps_test.groupby('forecast_kst_dtm').mean(numeric_only=True).reset_index()
    
    df_ldaps_hourly = df_ldaps_hourly.rename(columns={'forecast_kst_dtm': 'kst_dtm'})
    df_ldaps_clean = preprocess_forecast_data(df_ldaps_hourly)
    df_ldaps_clean = df_ldaps_clean.rename(columns={'kst_dtm': 'forecast_kst_dtm'})
    
    df_features = pd.merge(df_sub[['forecast_kst_dtm']], df_ldaps_clean, on='forecast_kst_dtm', how='left')
    df_features[feature_cols] = df_features[feature_cols].interpolate(method='linear').bfill().ffill()
    
    for g in [1, 2, 3]:
        target_col = f"kpx_group_{g}"
        capacity = CAPACITIES[target_col]
        
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_shutdown.pkl"), 'rb') as f:
            scaler = pickle.load(f)
        with open(os.path.join(MODEL_SAVE_DIR, f"clf_group{g}.pkl"), 'rb') as f:
            clf_model = pickle.load(f)
        with open(os.path.join(MODEL_SAVE_DIR, f"reg_group{g}.pkl"), 'rb') as f:
            reg_model = pickle.load(f)
            
        X_test = df_features[feature_cols].values
        X_test_scaled = scaler.transform(X_test)
        
        # 예측
        test_probs = clf_model.predict_proba(X_test_scaled)[:, 1]
        test_preds_reg = reg_model.predict(X_test_scaled)
        
        # 셧다운 필터링 결합 (확률 >= 0.65 이면 0.0)
        test_preds_final = np.where(test_probs >= 0.65, 0.0, test_preds_reg)
        test_preds_final = np.clip(test_preds_final, 0.0, capacity)
        
        df_sub[target_col] = test_preds_final
        print(f"  * [Group {g} Output] Mean={test_preds_final.mean():.2f} kWh, Max={test_preds_final.max():.2f} kWh | Predicted shutdowns: {np.sum(test_probs >= 0.65)} hours")
        
    out_path = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/submission_xgb_shutdown_classifier.csv"
    df_sub.to_csv(out_path, index=False, encoding='utf-8')
    print(f"\n==================== Final Submission Saved to {out_path} ====================")

if __name__ == '__main__':
    main()
