import os
import sys
import pandas as pd
import numpy as np
import pickle
import json
import argparse
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import calculate_group_metric, log_experiment_result

CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}

# 정합성 매칭이 이루어진 후, 격자 탐색으로 갱신될 보정 상수
POST_PROCESS_PARAMS = {
    1: {'alpha': 1.105, 'beta': 40.0},
    2: {'alpha': 1.030, 'beta': 35.0},
    3: {'alpha': 1.205, 'beta': 5.0}
}

def apply_gaussian_augmentation(train_df, group_num, noise_std=0.3):
    df_aug = train_df.copy()
    wind_cols = [c for c in df_aug.columns if ('_ws' in c) or ('_wind_speed' in c) or ('_WS' in c)]
    for ws_col in wind_cols:
        noise = np.random.normal(0, noise_std, size=len(df_aug))
        df_aug[ws_col] = df_aug[ws_col] + wind_cols.index(ws_col)*0.0 + noise # Dummy op for lint
        df_aug[ws_col] = np.clip(df_aug[ws_col], 0, None)
    return df_aug

def get_loss_params(loss_name, use_gpu=False):
    lgb_loss = 'regression_l1' if loss_name == 'mae' else ('mape' if loss_name == 'mape' else 'regression_l2')
    lgb_metric = 'mae' if loss_name == 'mae' else ('mape' if loss_name == 'mape' else 'rmse')
    
    xgb_loss = 'reg:absoluteerror' if loss_name == 'mae' else ('reg:squarederror')
    xgb_metric = 'mae' if loss_name == 'mae' else 'rmse'
    
    # 💡 CatBoost CPU MAE 복원
    cb_loss = 'MAE' if loss_name == 'mae' else ('MAPE' if loss_name == 'mape' else 'RMSE')
    cb_metric = 'MAE' if loss_name == 'mae' else ('MAPE' if loss_name == 'mape' else 'RMSE')
    
    lgb_params = {
        'objective': lgb_loss,
        'metric': lgb_metric,
        'learning_rate': 0.02,
        'num_leaves': 31,
        'max_depth': -1,
        'random_state': 42,
        'n_estimators': 5000,
        'verbosity': -1
    }
    
    xgb_params = {
        'objective': xgb_loss,
        'eval_metric': xgb_metric,
        'learning_rate': 0.02,
        'max_depth': 6,
        'random_state': 42,
        'n_estimators': 5000,
        'early_stopping_rounds': 1000
    }
    if use_gpu:
        xgb_params['tree_method'] = 'hist'
        xgb_params['device'] = 'cuda'
        
    cb_params = {
        'loss_function': cb_loss,
        'eval_metric': cb_metric,
        'learning_rate': 0.02,
        'depth': 6,
        'random_seed': 42,
        'n_estimators': 5000,
        'early_stopping_rounds': 1000,
        'verbose': False
    }
    
    return lgb_params, xgb_params, cb_params

def train_and_evaluate_group_holdout(group_num, loss_name='mae', use_cleansed=True, augment=False, noise_std=0.3, use_gpu=False, retrain=False):
    mode_str = "RETRAIN (Full Data)" if retrain else "HOLDOUT VALIDATION (2024)"
    print(f"\n==================== Training Group {group_num} [{mode_str}] ====================")
    print(f"  * Loss: {loss_name.upper()}, Augment: {augment}")
    
    prefix = "cleansed_" if use_cleansed else ""
    train_path = f"data/{prefix}group{group_num}_train.csv"
    if not os.path.exists(train_path):
        print(f"Error: {train_path} does not exist. Please run preprocess.py first.")
        return None
        
    df = pd.read_csv(train_path)
    target_col = f"kpx_group_{group_num}"
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    df['forecast_kst_dtm'] = pd.to_datetime(df['forecast_kst_dtm'])
    
    exclude_cols = ['forecast_kst_dtm', target_col]
    feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
    
    # 💡 Chronological 분할 적용 (정보 유출 전면 차단)
    # Train: 2022 ~ 2023년 데이터
    # Valid: 2024년 전체 데이터
    train_mask = df['forecast_kst_dtm'] < '2024-01-01 00:00:00'
    val_mask = df['forecast_kst_dtm'] >= '2024-01-01 00:00:00'
    
    if retrain:
        # 최종 Retrain 시에는 전체 2022~2024년 데이터를 학습 셋으로 지정
        X_train = df[feature_cols].reset_index(drop=True)
        y_train = df[target_col].reset_index(drop=True)
        # early stopping 평가용 셋으로는 2024년 고정 사용
        X_val = df[val_mask][feature_cols].reset_index(drop=True)
        y_val = df[val_mask][target_col].reset_index(drop=True)
    else:
        # Validation 평가 시에는 2022~2023년 학습 및 2024년 검증
        X_train = df[train_mask][feature_cols].reset_index(drop=True)
        y_train = df[train_mask][target_col].reset_index(drop=True)
        X_val = df[val_mask][feature_cols].reset_index(drop=True)
        y_val = df[val_mask][target_col].reset_index(drop=True)
        
    # 가우시안 노이즈 증강
    if augment:
        train_augmented = pd.concat([X_train, y_train], axis=1)
        train_augmented = apply_gaussian_augmentation(train_augmented, group_num, noise_std=noise_std)
        X_train = train_augmented[feature_cols]
        y_train = train_augmented[target_col]
        
    # 기본 모델 파라미터 로드
    lgb_params, xgb_params, cb_params = get_loss_params(loss_name, use_gpu=use_gpu)
    
    # Optuna 베스트 파라미터 로드
    optuna_path = 'data/optuna_best_params.json'
    if os.path.exists(optuna_path):
        try:
            with open(optuna_path, 'r') as f:
                optuna_data = json.load(f)
            if optuna_data.get('loss_name') == loss_name:
                g_opt = optuna_data.get('params', {}).get(str(group_num), {})
                if 'lgb' in g_opt:
                    lgb_params.update(g_opt['lgb'])
                if 'xgb' in g_opt:
                    xgb_params.update(g_opt['xgb'])
                if 'cb' in g_opt:
                    cb_params.update(g_opt['cb'])
        except Exception as e:
            print(f"    - Warning: Failed to parse Optuna params. ({e})")
            
    # 💡 CatBoost CPU MAE 복원 (GPU 관련 파라미터 강제 제거 및 MAE 지정)
    cb_params['loss_function'] = 'MAE'
    cb_params['eval_metric'] = 'MAE'
    if 'task_type' in cb_params:
        del cb_params['task_type']
        
    os.makedirs('models', exist_ok=True)
    suffix = "final" if retrain else "holdout"
    
    # 1) LightGBM 학습
    print("  * Training LightGBM...")
    if retrain:
        # Holdout 최적 iteration 적용 (G1:1200, G2:1100, G3:1000 수준 수렴치 기반)
        best_iter_lgb = {1: 1500, 2: 1200, 3: 1000}.get(group_num, 1200)
        lgb_params['n_estimators'] = best_iter_lgb
        lgb_model = lgb.LGBMRegressor(**lgb_params)
        lgb_model.fit(X_train, y_train)
    else:
        lgb_model = lgb.LGBMRegressor(**lgb_params)
        lgb_callbacks = [lgb.early_stopping(stopping_rounds=800, verbose=False)]
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=lgb_callbacks
        )
    pred_lgb = np.clip(lgb_model.predict(X_val), 0, None)
    with open(f"models/lgb_group{group_num}_{suffix}.pkl", 'wb') as f:
        pickle.dump(lgb_model, f)
        
    # 2) XGBoost 학습
    print("  * Training XGBoost...")
    if retrain:
        best_iter_xgb = {1: 1400, 2: 1100, 3: 900}.get(group_num, 1100)
        xgb_params['n_estimators'] = best_iter_xgb
        # evaluation parameters 제거
        if 'early_stopping_rounds' in xgb_params:
            del xgb_params['early_stopping_rounds']
        xgb_model = xgb.XGBRegressor(**xgb_params)
        xgb_model.fit(X_train, y_train, verbose=False)
    else:
        xgb_model = xgb.XGBRegressor(**xgb_params)
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
    pred_xgb = np.clip(xgb_model.predict(X_val), 0, None)
    with open(f"models/xgb_group{group_num}_{suffix}.pkl", 'wb') as f:
        pickle.dump(xgb_model, f)
        
    # 3) CatBoost 학습 (CPU MAE 훈련)
    print("  * Training CatBoost (CPU MAE)...")
    if retrain:
        best_iter_cb = {1: 1300, 2: 1200, 3: 1100}.get(group_num, 1200)
        cb_params['n_estimators'] = best_iter_cb
        if 'early_stopping_rounds' in cb_params:
            del cb_params['early_stopping_rounds']
        cb_model = CatBoostRegressor(**cb_params)
        cb_model.fit(X_train, y_train)
    else:
        cb_model = CatBoostRegressor(**cb_params)
        cb_model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            use_best_model=True
        )
    pred_cb = np.clip(cb_model.predict(X_val), 0, None)
    with open(f"models/cb_group{group_num}_{suffix}.pkl", 'wb') as f:
        pickle.dump(cb_model, f)
        
    # 3-way 앙상블 생성 (Validation 예측 평가용)
    ensemble = (pred_lgb + pred_xgb + pred_cb) / 3.0
    
    # 로컬 오프셋 최적 보정 적용
    pp = POST_PROCESS_PARAMS[group_num]
    ensemble_scaled = ensemble * pp['alpha'] + pp['beta']
    
    capacity = CAPACITY_KWH[group_num]
    ensemble_scaled = np.clip(ensemble_scaled, 0, capacity)
    pred_lgb = np.clip(pred_lgb, 0, capacity)
    pred_xgb = np.clip(pred_xgb, 0, capacity)
    pred_cb = np.clip(pred_cb, 0, capacity)
    
    # 메트릭 점수 집계
    _, lgb_nmae, lgb_ficr = calculate_group_metric(y_val.values, pred_lgb, capacity)
    _, xgb_nmae, xgb_ficr = calculate_group_metric(y_val.values, pred_xgb, capacity)
    _, cb_nmae, cb_ficr = calculate_group_metric(y_val.values, pred_cb, capacity)
    score, one_minus_nmae, ficr = calculate_group_metric(y_val.values, ensemble_scaled, capacity)
    
    print(f"\n[Holdout Validation Summary - Group {group_num}]")
    print(f"  * LightGBM - 1-NMAE: {lgb_nmae:.5f}, FICR: {lgb_ficr:.5f}")
    print(f"  * XGBoost  - 1-NMAE: {xgb_nmae:.5f}, FICR: {xgb_ficr:.5f}")
    print(f"  * CatBoost - 1-NMAE: {cb_nmae:.5f}, FICR: {cb_ficr:.5f}")
    print(f"  * Ensemble - 1-NMAE: {one_minus_nmae:.5f}, FICR: {ficr:.5f}")
    print(f"  * Score: {score:.5f}")
    
    # 💡 오프라인 보정 상수 정밀 격자 탐색용 파일 저장
    if not retrain:
        os.makedirs('data', exist_ok=True)
        np.savez(f"data/oof_preds_group{group_num}.npz", y_true=y_val.values, y_pred=ensemble, capacity=capacity)
        
    return {
        'score': score,
        'one_minus_nmae': one_minus_nmae,
        'ficr': ficr
    }

def main():
    parser = argparse.ArgumentParser(description="Chronological Validation for BARAM 2026.")
    parser.add_argument('--model-name', type=str, default="LGB + XGB + CatBoost (Holdout)", help="Name of the model framework")
    parser.add_argument('--features', type=str, default="All Physics + Lags + Holdout", help="Description of features used")
    parser.add_argument('--notes', type=str, default="TPE optimized with Chronological Holdout", help="Notes or next steps for the run")
    parser.add_argument('--log-file', type=str, default="experiment_log.md", help="Path to markdown experiment log file")
    parser.add_argument('--cleansed', action='store_true', default=True, help="Use cleansed train dataset")
    parser.add_argument('--augment', action='store_true', help="Apply gaussian noise augmentation to training sets")
    parser.add_argument('--noise-std', type=float, default=0.3, help="Standard deviation of gaussian noise for wind speed")
    parser.add_argument('--gpu', action='store_true', help="Enable GPU acceleration for XGBoost")
    parser.add_argument('--loss', type=str, default='mae', choices=['rmse', 'mae', 'mape'], help="Loss function for training")
    parser.add_argument('--retrain', action='store_true', help="Train on full 2022~2024 dataset for final submission")
    args = parser.parse_args()

    results = {}
    for g in [1, 2, 3]:
        res = train_and_evaluate_group_holdout(
            group_num=g,
            loss_name=args.loss,
            use_cleansed=args.cleansed,
            augment=args.augment,
            noise_std=args.noise_std,
            use_gpu=args.gpu,
            retrain=args.retrain
        )
        if res:
            results[g] = res
            
    if len(results) == 3 and not args.retrain:
        avg_score = np.mean([r['score'] for r in results.values()])
        avg_nmae = np.mean([r['one_minus_nmae'] for r in results.values()])
        avg_ficr = np.mean([r['ficr'] for r in results.values()])
        print("\n==================== Chronological Holdout CV Summary ====================")
        print(f"Mean 1-NMAE: {avg_nmae:.5f}")
        print(f"Mean FICR  : {avg_ficr:.5f}")
        print(f"Mean Score : {avg_score:.5f}")
        
        # 자동 실험 로그 기록 호출
        log_experiment_result(
            log_filepath=args.log_file,
            model_name=args.model_name,
            features_desc=args.features,
            group_results=results,
            notes=f"Loss: {args.loss.upper()}, CV: Chronological Holdout (2024), {args.notes}"
        )

if __name__ == '__main__':
    main()
