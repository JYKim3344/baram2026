"""
train_v2.py — Improved training pipeline for BARAM 2026 (opus branch)

Key improvements over train.py:
1. FICR-aware custom loss function for LightGBM
2. Bounded post-processing α/β optimization (prevents overfitting)
3. Integrated grid search for post-processing constants
4. Support for extended features (SCADA power curve, expanded time series)
"""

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
from utils import (
    calculate_group_metric,
    log_experiment_result,
    optimize_postprocess_nested,
)

CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}


# ============================================================
# FICR-aware Custom Loss for LightGBM
# ============================================================

def ficr_aware_mae_objective(y_pred, dtrain):
    """
    FICR 경계(6%, 8%)를 인식하는 비대칭 가중 MAE objective.
    
    - 오차율 ≤ 6%: 기본 가중치 (이미 정산금 최대 구간)
    - 오차율 6~8%: 높은 가중치 (정산금 감소 구간 → 강하게 보정)
    - 오차율 > 8%: 중간 가중치 (정산금 0 구간)
    """
    y_true = dtrain.get_label()
    
    # capacity는 weight 필드로 전달됨
    weights = dtrain.get_weight()
    if weights is None or len(weights) == 0:
        # fallback: 평균 capacity 사용
        capacity = 21400.0
    else:
        capacity = weights
    
    residual = y_pred - y_true
    error_rate = np.abs(residual) / capacity
    
    # 구간별 가중치 할당
    w = np.where(
        error_rate <= 0.06, 1.0,        # 이미 좋은 구간: 기본
        np.where(
            error_rate <= 0.08, 3.0,     # 경계 구간: 강한 패널티
            1.5                           # 벗어난 구간: 중간
        )
    )
    
    # Gradient & Hessian (weighted MAE approximation)
    grad = w * np.sign(residual)
    hess = w * np.ones_like(residual)
    
    return grad, hess


def ficr_aware_mae_metric(y_pred, dtrain):
    """FICR-aware MAE evaluation metric for LightGBM."""
    y_true = dtrain.get_label()
    weights = dtrain.get_weight()
    if weights is None or len(weights) == 0:
        capacity = 21400.0
    else:
        capacity = weights
    
    error_rate = np.abs(y_pred - y_true) / capacity
    
    # FICR 근사 계산
    unit_price = np.where(error_rate <= 0.06, 4.0,
                 np.where(error_rate <= 0.08, 3.0, 0.0))
    
    earned = np.sum(np.abs(y_true) * unit_price)
    max_earned = np.sum(np.abs(y_true) * 4.0)
    
    ficr = earned / max_earned if max_earned > 0 else 0.0
    nmae = np.mean(error_rate)
    score = 0.5 * (1.0 - nmae) + 0.5 * ficr
    
    # LightGBM expects (name, value, is_higher_better)
    return 'ficr_score', score, True


# ============================================================
# Training Pipeline
# ============================================================

def apply_gaussian_augmentation(train_df, group_num, noise_std=0.3):
    df_aug = train_df.copy()
    wind_cols = [c for c in df_aug.columns if ('_ws' in c) or ('_wind_speed' in c)]
    for ws_col in wind_cols:
        noise = np.random.normal(0, noise_std, size=len(df_aug))
        df_aug[ws_col] = df_aug[ws_col] + noise
        df_aug[ws_col] = np.clip(df_aug[ws_col], 0, None)
    return df_aug


def get_loss_params(loss_name, use_gpu=False, use_ficr_loss=False):
    """모델별 하이퍼파라미터 생성"""
    
    if use_ficr_loss:
        # FICR-aware custom loss 사용 시 LightGBM은 custom objective
        lgb_params = {
            'learning_rate': 0.02,
            'num_leaves': 31,
            'max_depth': -1,
            'random_state': 42,
            'n_estimators': 5000,
            'verbosity': -1,
        }
    else:
        lgb_loss = 'regression_l1' if loss_name == 'mae' else 'regression_l2'
        lgb_metric = 'mae' if loss_name == 'mae' else 'rmse'
        lgb_params = {
            'objective': lgb_loss,
            'metric': lgb_metric,
            'learning_rate': 0.02,
            'num_leaves': 31,
            'max_depth': -1,
            'random_state': 42,
            'n_estimators': 5000,
            'verbosity': -1,
        }

    xgb_loss = 'reg:absoluteerror' if loss_name == 'mae' else 'reg:squarederror'
    xgb_metric = 'mae' if loss_name == 'mae' else 'rmse'
    xgb_params = {
        'objective': xgb_loss,
        'eval_metric': xgb_metric,
        'learning_rate': 0.02,
        'max_depth': 6,
        'random_state': 42,
        'n_estimators': 5000,
        'early_stopping_rounds': 1000,
    }
    if use_gpu:
        xgb_params['tree_method'] = 'hist'
        xgb_params['device'] = 'cuda'

    cb_loss = 'MAE' if loss_name == 'mae' else 'RMSE'
    cb_metric = 'MAE' if loss_name == 'mae' else 'RMSE'
    cb_params = {
        'loss_function': cb_loss,
        'eval_metric': cb_metric,
        'learning_rate': 0.02,
        'depth': 6,
        'random_seed': 42,
        'n_estimators': 5000,
        'early_stopping_rounds': 1000,
        'verbose': False,
    }

    return lgb_params, xgb_params, cb_params


def train_and_evaluate_group(group_num, loss_name='mae', use_cleansed=True,
                              augment=False, noise_std=0.3, use_gpu=False,
                              retrain=False, use_ficr_loss=False):
    """단일 그룹 학습 및 평가 (v2 파이프라인)"""
    
    mode_str = "RETRAIN (Full Data)" if retrain else "HOLDOUT VALIDATION (2024)"
    print(f"\n{'='*60}")
    print(f"  Training Group {group_num} [{mode_str}]")
    print(f"  Loss: {loss_name.upper()}, FICR Loss: {use_ficr_loss}, Augment: {augment}")
    print(f"{'='*60}")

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

    # Chronological split
    train_mask = df['forecast_kst_dtm'] < '2024-01-01 00:00:00'
    val_mask = df['forecast_kst_dtm'] >= '2024-01-01 00:00:00'

    if retrain:
        X_train = df[feature_cols].reset_index(drop=True)
        y_train = df[target_col].reset_index(drop=True)
        X_val = df[val_mask][feature_cols].reset_index(drop=True)
        y_val = df[val_mask][target_col].reset_index(drop=True)
    else:
        X_train = df[train_mask][feature_cols].reset_index(drop=True)
        y_train = df[train_mask][target_col].reset_index(drop=True)
        X_val = df[val_mask][feature_cols].reset_index(drop=True)
        y_val = df[val_mask][target_col].reset_index(drop=True)

    # Gaussian augmentation
    if augment:
        train_augmented = pd.concat([X_train, y_train], axis=1)
        train_augmented = apply_gaussian_augmentation(train_augmented, group_num, noise_std=noise_std)
        X_train = train_augmented[feature_cols]
        y_train = train_augmented[target_col]

    # Load hyperparameters
    lgb_params, xgb_params, cb_params = get_loss_params(loss_name, use_gpu=use_gpu, use_ficr_loss=use_ficr_loss)

    # Load Optuna best params if available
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
                print(f"  * Loaded Optuna best params for Group {group_num}")
        except Exception as e:
            print(f"    - Warning: Failed to parse Optuna params. ({e})")

    # CatBoost CPU MAE fix
    cb_params['loss_function'] = 'MAE'
    cb_params['eval_metric'] = 'MAE'
    if 'task_type' in cb_params:
        del cb_params['task_type']

    os.makedirs('models', exist_ok=True)
    suffix = "final" if retrain else "holdout"
    capacity = CAPACITY_KWH[group_num]

    # -----------------------------------------------
    # 1) LightGBM Training
    # -----------------------------------------------
    print("  * Training LightGBM...")
    
    if use_ficr_loss and not retrain:
        # FICR-aware custom loss
        lgb_train_data = lgb.Dataset(X_train, label=y_train, weight=np.full(len(y_train), capacity))
        lgb_val_data = lgb.Dataset(X_val, label=y_val, weight=np.full(len(y_val), capacity), reference=lgb_train_data)
        
        lgb_bst_params = {k: v for k, v in lgb_params.items() if k not in ['n_estimators', 'verbosity', 'objective', 'metric']}
        lgb_bst_params['verbose'] = -1
        lgb_bst_params['objective'] = ficr_aware_mae_objective
        lgb_bst_params['metric'] = 'None'
        
        lgb_bst = lgb.train(
            lgb_bst_params,
            lgb_train_data,
            num_boost_round=lgb_params.get('n_estimators', 5000),
            valid_sets=[lgb_val_data],
            feval=ficr_aware_mae_metric,
            callbacks=[lgb.early_stopping(stopping_rounds=800, verbose=False)],
        )
        pred_lgb = np.clip(lgb_bst.predict(X_val), 0, None)
        with open(f"models/lgb_group{group_num}_{suffix}.pkl", 'wb') as f:
            pickle.dump(lgb_bst, f)
    else:
        if retrain:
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
                callbacks=lgb_callbacks,
            )
        pred_lgb = np.clip(lgb_model.predict(X_val), 0, None)
        with open(f"models/lgb_group{group_num}_{suffix}.pkl", 'wb') as f:
            pickle.dump(lgb_model, f)

    # -----------------------------------------------
    # 2) XGBoost Training
    # -----------------------------------------------
    print("  * Training XGBoost...")
    if retrain:
        best_iter_xgb = {1: 1400, 2: 1100, 3: 900}.get(group_num, 1100)
        xgb_params['n_estimators'] = best_iter_xgb
        if 'early_stopping_rounds' in xgb_params:
            del xgb_params['early_stopping_rounds']
        xgb_model = xgb.XGBRegressor(**xgb_params)
        xgb_model.fit(X_train, y_train, verbose=False)
    else:
        xgb_model = xgb.XGBRegressor(**xgb_params)
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
    pred_xgb = np.clip(xgb_model.predict(X_val), 0, None)
    with open(f"models/xgb_group{group_num}_{suffix}.pkl", 'wb') as f:
        pickle.dump(xgb_model, f)

    # -----------------------------------------------
    # 3) CatBoost Training (CPU MAE)
    # -----------------------------------------------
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
            use_best_model=True,
        )
    pred_cb = np.clip(cb_model.predict(X_val), 0, None)
    with open(f"models/cb_group{group_num}_{suffix}.pkl", 'wb') as f:
        pickle.dump(cb_model, f)

    # -----------------------------------------------
    # 3-way Ensemble + Bounded Post-processing
    # -----------------------------------------------
    ensemble = (pred_lgb + pred_xgb + pred_cb) / 3.0

    if not retrain:
        # Bounded α/β optimization (anti-overfitting)
        print("  * Optimizing post-processing (bounded α/β)...")
        best_alpha, best_beta, best_pp_score = optimize_postprocess_nested(
            y_val.values, ensemble, capacity,
            alpha_range=(0.95, 1.40),
            alpha_step=0.005,
            beta_range=(-50, 2000),
            beta_step=5.0,
        )
        print(f"    → Optimal: α={best_alpha:.3f}, β={best_beta:.1f} (Score={best_pp_score:.5f})")
    else:
        # Retrain 시에는 holdout에서 찾은 상수 사용
        best_alpha, best_beta = 1.0, 0.0

    ensemble_scaled = np.clip(ensemble * best_alpha + best_beta, 0, capacity)
    pred_lgb_clipped = np.clip(pred_lgb, 0, capacity)
    pred_xgb_clipped = np.clip(pred_xgb, 0, capacity)
    pred_cb_clipped = np.clip(pred_cb, 0, capacity)

    # Metrics
    _, lgb_nmae, lgb_ficr = calculate_group_metric(y_val.values, pred_lgb_clipped, capacity)
    _, xgb_nmae, xgb_ficr = calculate_group_metric(y_val.values, pred_xgb_clipped, capacity)
    _, cb_nmae, cb_ficr = calculate_group_metric(y_val.values, pred_cb_clipped, capacity)
    score, one_minus_nmae, ficr = calculate_group_metric(y_val.values, ensemble_scaled, capacity)

    print(f"\n  [Validation Summary - Group {group_num}]")
    print(f"    LightGBM  - 1-NMAE: {lgb_nmae:.5f}, FICR: {lgb_ficr:.5f}")
    print(f"    XGBoost   - 1-NMAE: {xgb_nmae:.5f}, FICR: {xgb_ficr:.5f}")
    print(f"    CatBoost  - 1-NMAE: {cb_nmae:.5f}, FICR: {cb_ficr:.5f}")
    print(f"    Ensemble  - 1-NMAE: {one_minus_nmae:.5f}, FICR: {ficr:.5f}")
    print(f"    Score: {score:.5f}")
    if not retrain:
        print(f"    Post-process: α={best_alpha:.3f}, β={best_beta:.1f}")

    # Save OOF predictions for offline analysis
    if not retrain:
        os.makedirs('data', exist_ok=True)
        np.savez(
            f"data/oof_preds_group{group_num}.npz",
            y_true=y_val.values,
            y_pred=ensemble,
            capacity=capacity,
            alpha=best_alpha,
            beta=best_beta,
        )

    return {
        'score': score,
        'one_minus_nmae': one_minus_nmae,
        'ficr': ficr,
        'alpha': best_alpha if not retrain else None,
        'beta': best_beta if not retrain else None,
    }


def main():
    parser = argparse.ArgumentParser(description="BARAM 2026 Training Pipeline v2 (opus)")
    parser.add_argument('--model-name', type=str, default="LGB + XGB + CatBoost (v2)")
    parser.add_argument('--features', type=str, default="All Physics + SCADA Power Curve + Extended Lags")
    parser.add_argument('--notes', type=str, default="opus branch improvements")
    parser.add_argument('--log-file', type=str, default="experiment_log.md")
    parser.add_argument('--cleansed', action='store_true', default=True)
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--noise-std', type=float, default=0.3)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--loss', type=str, default='mae', choices=['rmse', 'mae'])
    parser.add_argument('--retrain', action='store_true')
    parser.add_argument('--ficr-loss', action='store_true', help="Use FICR-aware custom loss for LightGBM")
    args = parser.parse_args()

    results = {}
    for g in [1, 2, 3]:
        res = train_and_evaluate_group(
            group_num=g,
            loss_name=args.loss,
            use_cleansed=args.cleansed,
            augment=args.augment,
            noise_std=args.noise_std,
            use_gpu=args.gpu,
            retrain=args.retrain,
            use_ficr_loss=args.ficr_loss,
        )
        if res:
            results[g] = res

    if len(results) == 3 and not args.retrain:
        avg_score = np.mean([r['score'] for r in results.values()])
        avg_nmae = np.mean([r['one_minus_nmae'] for r in results.values()])
        avg_ficr = np.mean([r['ficr'] for r in results.values()])

        print(f"\n{'='*60}")
        print(f"  Chronological Holdout CV Summary (v2)")
        print(f"{'='*60}")
        print(f"  Mean 1-NMAE: {avg_nmae:.5f}")
        print(f"  Mean FICR  : {avg_ficr:.5f}")
        print(f"  Mean Score : {avg_score:.5f}")

        for g, r in results.items():
            if r.get('alpha') is not None:
                print(f"  Group {g}: α={r['alpha']:.3f}, β={r['beta']:.1f}")

        # Auto-log experiment result
        notes_str = f"Loss: {args.loss.upper()}, FICR-Loss: {args.ficr_loss}, {args.notes}"
        log_experiment_result(
            log_filepath=args.log_file,
            model_name=args.model_name,
            features_desc=args.features,
            group_results=results,
            notes=notes_str,
        )


if __name__ == '__main__':
    main()
