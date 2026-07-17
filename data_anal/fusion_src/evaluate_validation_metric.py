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

SCALING_PARAMS = {
    'kpx_group_1': {'a': 1.0, 'b': 0.0},
    'kpx_group_2': {'a': 1.0, 'b': 0.0},
    'kpx_group_3': {'a': 1.0, 'b': 0.0}
}

def official_metric(actual_dict, pred_dict):
    group_nmae = []
    group_ficr = []
    
    TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
    
    for col in TARGET_COLS:
        actual = actual_dict[col]
        forecast = pred_dict[col]
        capacity = CAPACITIES[col]
        
        valid = actual >= capacity * 0.10
        v_actual = actual[valid]
        v_forecast = forecast[valid]
        
        # NMAE
        error_rate = np.abs(v_forecast - v_actual) / capacity
        mean_error = np.mean(error_rate)
        group_nmae.append(mean_error)
        
        # FICR
        unit_price = np.select(
            [error_rate <= 0.06, error_rate <= 0.08],
            [4.0, 3.0],
            default=0.0,
        )
        
        earned_settlement = np.sum(v_actual * unit_price)
        max_settlement = np.sum(v_actual * 4.0)
        
        ficr_val = earned_settlement / max_settlement
        group_ficr.append(ficr_val)
        
        print(f"[{col}] NMAE: {mean_error:.6f} | FICR: {ficr_val:.6f}")
        
    one_minus_nmae = 1 - np.mean(group_nmae)
    ficr = np.mean(group_ficr)
    total_score = 0.5 * one_minus_nmae + 0.5 * ficr
    
    return total_score, one_minus_nmae, ficr

def main():
    print("Loading validation subset from train dataset...")
    df = load_train_dataset(TRAIN_DIR, drop_anomalies=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seq_len = 6
    
    actual_dict = {}
    pred_dict = {}
    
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
        
        scaler_path = os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}.joblib")
        scaler = joblib.load(scaler_path)
        X_scaled = scaler.transform(X_raw)
        
        split_idx = int(len(df_sub) * 0.8)
        X_val_scaled = X_scaled[split_idx:]
        y_val_ratio = y_raw[split_idx:]
        
        dataset = TSWindowDataset(X_val_scaled, y_arr=None, seq_len=seq_len)
        
        # Transformer 로드
        transformer = TSFeatureTransformer(input_dim=len(feature_cols), seq_len=seq_len).to(device)
        torch_path = os.path.join(MODEL_SAVE_DIR, f"transformer_{target_col}.pt")
        transformer.load_state_dict(torch.load(torch_path, map_location=device))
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
        
        # 1. LightGBM 추론
        lgb_path = os.path.join(MODEL_SAVE_DIR, f"lgb_{target_col}.txt")
        lgb_model = lgb.Booster(model_file=lgb_path)
        lgb_preds_ratio = lgb_model.predict(X_final)
        
        # 2. XGBoost 추론
        xgb_path = os.path.join(MODEL_SAVE_DIR, f"xgb_{target_col}.json")
        bst = xgb.Booster()
        bst.load_model(xgb_path)
        dval = xgb.DMatrix(X_final)
        xgb_preds_ratio = bst.predict(dval)
        
        # 앙상블 (5:5)
        ensemble_preds_ratio = 0.5 * lgb_preds_ratio + 0.5 * xgb_preds_ratio
        preds_kwh_base = ensemble_preds_ratio * capacity
        
        # 17번 보정 스케일링 적용
        a = SCALING_PARAMS[target_col]['a']
        b = SCALING_PARAMS[target_col]['b']
        preds_kwh_scaled = a * preds_kwh_base + b
        
        preds_kwh_final = np.clip(preds_kwh_scaled, 0.0, capacity)
        
        actual_dict[target_col] = y_final_kwh
        pred_dict[target_col] = preds_kwh_final
        
    print("\n==================== [OFFICIAL FUSION VALIDATION METRIC SCORE] ====================")
    total_score, one_minus_nmae, ficr = official_metric(actual_dict, pred_dict)
    
    print("\n----------------------------------------------------------------------------")
    print(f"★ 최종 평가 산식 총점 (Score)        : {total_score:.6f}")
    print(f"  1) 평균 예측오차율 (1 - NMAE)       : {one_minus_nmae:.6f}")
    print(f"  2) 정산금획득률 (FICR)              : {ficr:.6f}")
    print("----------------------------------------------------------------------------")

if __name__ == "__main__":
    main()
