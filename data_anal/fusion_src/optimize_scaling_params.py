import os
import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import lightgbm as lgb

# 모듈 임포트
from preprocess import load_train_dataset, CAPACITIES
from model import TSWindowDataset, TSFeatureTransformer

MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/saved_models_fusion"
TRAIN_DIR = "/home/applemango/workspace/baram2026/open_origin/train"

def evaluate_single_group_score(actual, forecast, capacity, a, b):
    # 선형 보정 적용 및 클리핑
    scaled_forecast = np.clip(a * forecast + b, 0.0, capacity)
    
    # 10% 이상 유효 시간대
    valid = actual >= capacity * 0.10
    v_actual = actual[valid]
    v_forecast = scaled_forecast[valid]
    
    if len(v_actual) == 0:
        return 0.0, 0.0, 0.0
        
    # NMAE
    error_rate = np.abs(v_forecast - v_actual) / capacity
    mean_error = np.mean(error_rate)
    
    # FICR
    unit_price = np.select(
        [error_rate <= 0.06, error_rate <= 0.08],
        [4.0, 3.0],
        default=0.0,
    )
    earned_settlement = np.sum(v_actual * unit_price)
    max_settlement = np.sum(v_actual * 4.0)
    ficr_val = earned_settlement / max_settlement
    
    one_minus_nmae = 1 - mean_error
    score = 0.5 * one_minus_nmae + 0.5 * ficr_val
    return score, one_minus_nmae, ficr_val

def main():
    print("Loading validation subset to optimize scaling parameters...")
    df = load_train_dataset(TRAIN_DIR, drop_anomalies=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seq_len = 6
    
    # 각 그룹별 기본 예측 추출
    base_preds = {}
    actuals = {}
    
    for target_col in ['kpx_group_1', 'kpx_group_2', 'kpx_group_3']:
        df_sub = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
        capacity = CAPACITIES[target_col]
        feature_cols = [
            'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
            'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
            'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
        ]
        
        X_raw = df_sub[feature_cols].values
        y_raw = (df_sub[target_col].values / capacity).clip(0.0, 1.0)
        
        scaler = joblib.load(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}.joblib"))
        X_scaled = scaler.transform(X_raw)
        
        split_idx = int(len(df_sub) * 0.8)
        X_val_scaled = X_scaled[split_idx:]
        y_val_ratio = y_raw[split_idx:]
        
        dataset = TSWindowDataset(X_val_scaled, y_arr=None, seq_len=seq_len)
        
        transformer = TSFeatureTransformer(input_dim=len(feature_cols), seq_len=seq_len).to(device)
        transformer.load_state_dict(torch.load(os.path.join(MODEL_SAVE_DIR, f"transformer_{target_col}.pt"), map_location=device))
        transformer.eval()
        
        embeddings = []
        with torch.no_grad():
            for i in range(len(dataset)):
                X_seq = dataset[i].unsqueeze(0).to(device)
                embed = transformer(X_seq)
                embeddings.append(embed.cpu().numpy())
        X_embed = np.vstack(embeddings)
        
        X_final = np.hstack([X_val_scaled[seq_len-1:], X_embed])
        y_final_kwh = y_val_ratio[seq_len-1:] * capacity
        
        lgb_model = lgb.Booster(model_file=os.path.join(MODEL_SAVE_DIR, f"lgb_{target_col}.txt"))
        lgb_preds = lgb_model.predict(X_final)
        
        bst = xgb.Booster()
        bst.load_model(os.path.join(MODEL_SAVE_DIR, f"xgb_{target_col}.json"))
        dval = xgb.DMatrix(X_final)
        xgb_preds = bst.predict(dval)
        
        # 순수 베이스 앙상블 예측 (a=1, b=0 상태)
        base_preds[target_col] = (0.5 * lgb_preds + 0.5 * xgb_preds) * capacity
        actuals[target_col] = y_final_kwh

    print("\n==================== [START PARAMETER OPTIMIZATION GRID SEARCH] ====================")
    # 그리드 탐색 범위 설정
    a_grid = np.linspace(0.85, 1.25, 41)   # 0.85 ~ 1.25 사이 0.01 간격
    b_grid = np.linspace(-150, 250, 81)   # -150 ~ 250 사이 5 간격
    
    best_params = {}
    optimized_actuals = {}
    optimized_preds = {}
    
    for col in ['kpx_group_1', 'kpx_group_2', 'kpx_group_3']:
        capacity = CAPACITIES[col]
        act = actuals[col]
        fc = base_preds[col]
        
        best_score = -1.0
        best_a = 1.0
        best_b = 0.0
        
        # 2D 그리드 서치 루프
        for a in a_grid:
            for b in b_grid:
                score, _, _ = evaluate_single_group_score(act, fc, capacity, a, b)
                if score > best_score:
                    best_score = score
                    best_a = a
                    best_b = b
                    
        # 최적 파라미터 적용 상태 스코어 디테일
        opt_score, opt_nmae, opt_ficr = evaluate_single_group_score(act, fc, capacity, best_a, best_b)
        best_params[col] = {'a': best_a, 'b': best_b, 'score': opt_score, '1-nmae': opt_nmae, 'ficr': opt_ficr}
        
        # 최적 예측값 매핑 저장
        optimized_preds[col] = np.clip(best_a * fc + best_b, 0.0, capacity)
        optimized_actuals[col] = act
        
        print(f"★ [{col}] 최적 보정 상수 도출 완료:")
        print(f"  - 기울기(a): {best_a:.3f} | 오프셋(b): {best_b:.1f}")
        print(f"  - Score: {opt_score:.6f} (1-NMAE: {opt_nmae:.6f}, FICR: {opt_ficr:.6f})")

    # 3개 그룹 통합 최종 점수 연산
    group_scores = []
    group_nmaes = []
    group_ficrs = []
    for col in ['kpx_group_1', 'kpx_group_2', 'kpx_group_3']:
        group_scores.append(best_params[col]['score'])
        group_nmaes.append(best_params[col]['1-nmae'])
        group_ficrs.append(best_params[col]['ficr'])
        
    print("\n==================== [OPTIMIZED FUSION VALIDATION METRIC SCORE] ====================")
    print(f"★ 최적화 사후 보정 적용 시 최종 Score  : {np.mean(group_scores):.6f} (이전: 0.641684)")
    print(f"  1) 평균 예측오차율 (1 - NMAE)       : {np.mean(group_nmaes):.6f} (이전: 0.879111)")
    print(f"  2) 정산금획득률 (FICR)              : {np.mean(group_ficrs):.6f} (이전: 0.404257)")
    print("----------------------------------------------------------------------------")

if __name__ == "__main__":
    main()
