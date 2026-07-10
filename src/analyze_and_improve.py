"""
Feature importance analysis + SCADA 시점 분리 검증 + Sample Weight 학습
모든 분석을 하나의 스크립트로 통합
"""
import os, sys, pickle, json
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from utils import calculate_group_metric, build_power_curve_lookup, apply_power_curve, optimize_postprocess_nested

CAPACITY_KWH = {1: 21600, 2: 21600, 3: 21000}


# ============================================================
# 1. Feature Importance Analysis
# ============================================================

def analyze_feature_importance():
    print("\n" + "="*60)
    print("  1. Feature Importance Analysis")
    print("="*60)
    
    for g in [1, 2, 3]:
        with open(f"models/lgb_group{g}_holdout.pkl", 'rb') as f:
            lgb_model = pickle.load(f)
        
        if hasattr(lgb_model, 'feature_importances_'):
            importances = lgb_model.feature_importances_
            feature_names = lgb_model.feature_name_
        else:
            importances = lgb_model.feature_importance(importance_type='gain')
            feature_names = lgb_model.feature_name()
        
        sorted_idx = np.argsort(importances)[::-1]
        
        print(f"\n  [Group {g}] Top 20 Features (LightGBM Gain):")
        for rank, idx in enumerate(sorted_idx[:20], 1):
            print(f"    {rank:2d}. {feature_names[idx]:45s} | {importances[idx]:,.0f}")
        
        # SCADA proxy features ranking
        scada_features = [f for f in feature_names if 'scada' in f]
        if scada_features:
            print(f"\n  [Group {g}] SCADA Features Importance:")
            for sf in scada_features:
                idx = feature_names.index(sf) if sf in feature_names else -1
                if idx >= 0:
                    rank = list(sorted_idx).index(idx) + 1
                    print(f"    Rank #{rank:3d}: {sf:45s} | {importances[idx]:,.0f}")


# ============================================================
# 2. SCADA 시점 분리 검증
# ============================================================

def verify_scada_time_split():
    print("\n" + "="*60)
    print("  2. SCADA Power Curve Time-Split Verification")
    print("="*60)
    
    # 전체 SCADA로 만든 룩업 vs 2022~2023만으로 만든 룩업 비교
    vestas_df = pd.read_csv('open/train/scada_vestas_train.csv')
    vestas_df['kst_dtm'] = pd.to_datetime(vestas_df['kst_dtm'])
    
    # 2022~2023만 필터링
    vestas_pre2024 = vestas_df[vestas_df['kst_dtm'] < '2024-01-01']
    vestas_pre2024.to_csv('/tmp/scada_vestas_pre2024.csv', index=False)
    
    unison_df = pd.read_csv('open/train/scada_unison_train.csv')
    unison_df['kst_dtm'] = pd.to_datetime(unison_df['kst_dtm'])
    unison_pre2024 = unison_df[unison_df['kst_dtm'] < '2024-01-01']
    unison_pre2024.to_csv('/tmp/scada_unison_pre2024.csv', index=False)
    
    # 전체 기간 vs 2024 이전만으로 파워커브 비교
    pc_full_v12 = build_power_curve_lookup('open/train/scada_vestas_train.csv', 'vestas', 12)
    pc_pre24_v12 = build_power_curve_lookup('/tmp/scada_vestas_pre2024.csv', 'vestas', 12)
    
    pc_full_u5 = build_power_curve_lookup('open/train/scada_unison_train.csv', 'unison', 5)
    pc_pre24_u5 = build_power_curve_lookup('/tmp/scada_unison_pre2024.csv', 'unison', 5)
    
    # 공통 bin에서 차이 측정
    common_bins = sorted(set(pc_full_v12.keys()) & set(pc_pre24_v12.keys()))
    if common_bins:
        diffs = [abs(pc_full_v12[b] - pc_pre24_v12[b]) for b in common_bins]
        print(f"\n  Vestas (G1/G2) Power Curve Comparison:")
        print(f"    Common bins: {len(common_bins)}")
        print(f"    Mean diff: {np.mean(diffs):.2f} kW")
        print(f"    Max diff : {np.max(diffs):.2f} kW")
        print(f"    Max diff %: {np.max(diffs) / max(pc_full_v12.values()) * 100:.2f}%")
    
    common_bins_u = sorted(set(pc_full_u5.keys()) & set(pc_pre24_u5.keys()))
    if common_bins_u:
        diffs_u = [abs(pc_full_u5[b] - pc_pre24_u5[b]) for b in common_bins_u]
        print(f"\n  Unison (G3) Power Curve Comparison:")
        print(f"    Common bins: {len(common_bins_u)}")
        print(f"    Mean diff: {np.mean(diffs_u):.2f} kW")
        print(f"    Max diff : {np.max(diffs_u):.2f} kW")
    
    # Unison은 2023년만 있으므로 pre2024가 전체와 같은지 확인
    unison_has_2024 = len(unison_df[unison_df['kst_dtm'] >= '2024-01-01'])
    print(f"\n  Unison 2024+ records: {unison_has_2024}")
    if unison_has_2024 == 0:
        print("    → Unison has NO 2024 data, time split is irrelevant for G3 ✅")


# ============================================================
# 3. Sample Weight Training (10% threshold aware)
# ============================================================

def train_with_sample_weights():
    print("\n" + "="*60)
    print("  3. Sample Weight Training (10% Threshold Aware)")
    print("="*60)
    
    results = {}
    
    for g in [1, 2, 3]:
        capacity = CAPACITY_KWH[g]
        df = pd.read_csv(f"data/cleansed_group{g}_train.csv")
        target_col = f"kpx_group_{g}"
        df = df.dropna(subset=[target_col]).reset_index(drop=True)
        df['forecast_kst_dtm'] = pd.to_datetime(df['forecast_kst_dtm'])
        
        exclude_cols = ['forecast_kst_dtm', target_col]
        feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
        
        train_mask = df['forecast_kst_dtm'] < '2024-01-01'
        val_mask = df['forecast_kst_dtm'] >= '2024-01-01'
        
        X_train = df[train_mask][feature_cols].reset_index(drop=True)
        y_train = df[train_mask][target_col].reset_index(drop=True)
        X_val = df[val_mask][feature_cols].reset_index(drop=True)
        y_val = df[val_mask][target_col].reset_index(drop=True)
        
        # 10% threshold 이상인 샘플에 2배 가중치
        threshold = capacity * 0.10
        sample_weights = np.where(y_train >= threshold, 2.0, 1.0)
        
        print(f"\n  Training Group {g} with sample weights...")
        print(f"    Above 10% threshold: {np.sum(sample_weights == 2.0)}/{len(sample_weights)} ({np.mean(sample_weights == 2.0)*100:.1f}%)")
        
        # Load Optuna params
        optuna_path = 'data/optuna_best_params.json'
        lgb_params = {
            'objective': 'regression_l1', 'metric': 'mae',
            'learning_rate': 0.02, 'num_leaves': 31,
            'max_depth': -1, 'random_state': 42,
            'n_estimators': 5000, 'verbosity': -1,
        }
        xgb_params = {
            'objective': 'reg:absoluteerror', 'eval_metric': 'mae',
            'learning_rate': 0.02, 'max_depth': 6,
            'random_state': 42, 'n_estimators': 5000,
            'early_stopping_rounds': 1000,
            'tree_method': 'hist', 'device': 'cuda',
        }
        cb_params = {
            'loss_function': 'MAE', 'eval_metric': 'MAE',
            'learning_rate': 0.02, 'depth': 6,
            'random_seed': 42, 'n_estimators': 5000,
            'early_stopping_rounds': 1000, 'verbose': False,
        }
        
        if os.path.exists(optuna_path):
            with open(optuna_path, 'r') as f:
                optuna_data = json.load(f)
            if optuna_data.get('loss_name') == 'mae':
                g_opt = optuna_data.get('params', {}).get(str(g), {})
                if 'lgb' in g_opt: lgb_params.update(g_opt['lgb'])
                if 'xgb' in g_opt: xgb_params.update(g_opt['xgb'])
                if 'cb' in g_opt: cb_params.update(g_opt['cb'])
        
        cb_params['loss_function'] = 'MAE'
        cb_params['eval_metric'] = 'MAE'
        if 'task_type' in cb_params: del cb_params['task_type']
        
        # LightGBM with sample weights
        lgb_model = lgb.LGBMRegressor(**lgb_params)
        lgb_model.fit(X_train, y_train, sample_weight=sample_weights,
                      eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(800, verbose=False)])
        pred_lgb = np.clip(lgb_model.predict(X_val), 0, None)
        
        # XGBoost with sample weights
        xgb_model = xgb.XGBRegressor(**xgb_params)
        xgb_model.fit(X_train, y_train, sample_weight=sample_weights,
                      eval_set=[(X_val, y_val)], verbose=False)
        pred_xgb = np.clip(xgb_model.predict(X_val), 0, None)
        
        # CatBoost with sample weights
        from catboost import Pool
        train_pool = Pool(X_train, y_train, weight=sample_weights)
        val_pool = Pool(X_val, y_val)
        cb_model = CatBoostRegressor(**cb_params)
        cb_model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        pred_cb = np.clip(cb_model.predict(X_val), 0, None)
        
        ensemble = (pred_lgb + pred_xgb + pred_cb) / 3.0
        
        # Bounded PP with moderate range
        best_alpha, best_beta, best_score = optimize_postprocess_nested(
            y_val.values, ensemble, capacity,
            alpha_range=(0.95, 1.40), alpha_step=0.005,
            beta_range=(-50, 2000), beta_step=5.0,
        )
        
        ensemble_scaled = np.clip(ensemble * best_alpha + best_beta, 0, capacity)
        score, one_minus_nmae, ficr = calculate_group_metric(y_val.values, ensemble_scaled, capacity)
        
        print(f"    Score: {score:.5f} (1-NMAE: {one_minus_nmae:.5f}, FICR: {ficr:.5f})")
        print(f"    PP: α={best_alpha:.3f}, β={best_beta:.1f}")
        
        results[g] = {'score': score, 'one_minus_nmae': one_minus_nmae, 'ficr': ficr,
                       'alpha': best_alpha, 'beta': best_beta}
        
        # Save models for potential use
        os.makedirs('models', exist_ok=True)
        with open(f"models/lgb_group{g}_sw.pkl", 'wb') as f: pickle.dump(lgb_model, f)
        with open(f"models/xgb_group{g}_sw.pkl", 'wb') as f: pickle.dump(xgb_model, f)
        with open(f"models/cb_group{g}_sw.pkl", 'wb') as f: pickle.dump(cb_model, f)
    
    avg_score = np.mean([r['score'] for r in results.values()])
    avg_nmae = np.mean([r['one_minus_nmae'] for r in results.values()])
    avg_ficr = np.mean([r['ficr'] for r in results.values()])
    
    print(f"\n  Sample Weight Summary:")
    print(f"    Mean Score : {avg_score:.5f}")
    print(f"    Mean 1-NMAE: {avg_nmae:.5f}")
    print(f"    Mean FICR  : {avg_ficr:.5f}")
    
    return results


if __name__ == '__main__':
    analyze_feature_importance()
    verify_scada_time_split()
    sw_results = train_with_sample_weights()
