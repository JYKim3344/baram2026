"""
inference_conservative.py — 보수적 β 제출본 빌드
Run #29 모델 가중치 + 안전한 후처리 상수 적용
"""
import os, sys, pickle
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

CAPACITY_KWH = {1: 21600, 2: 21600, 3: 21000}

# 보수적 후처리: Run #22 수준의 안정적 α/β
POST_PROCESS_CONSERVATIVE = {
    1: {'alpha': 1.105, 'beta': 40.0},
    2: {'alpha': 1.030, 'beta': 35.0},
    3: {'alpha': 1.205, 'beta': 5.0}
}

def main():
    print("Building CONSERVATIVE submission (Run #22-level β)...")
    
    sub_df = pd.read_csv("open/sample_submission.csv")
    sub_df['forecast_kst_dtm'] = pd.to_datetime(sub_df['forecast_kst_dtm'])
    
    for g in [1, 2, 3]:
        test_df = pd.read_csv(f"data/group{g}_test.csv")
        test_df['forecast_kst_dtm'] = pd.to_datetime(test_df['forecast_kst_dtm'])
        
        exclude_cols = ['forecast_kst_dtm']
        feature_cols = [c for c in test_df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(test_df[c])]
        X_test = test_df[feature_cols]
        
        with open(f"models/lgb_group{g}_final.pkl", 'rb') as f:
            pred_lgb = np.clip(pickle.load(f).predict(X_test), 0, None)
        with open(f"models/xgb_group{g}_final.pkl", 'rb') as f:
            pred_xgb = np.clip(pickle.load(f).predict(X_test), 0, None)
        with open(f"models/cb_group{g}_final.pkl", 'rb') as f:
            pred_cb = np.clip(pickle.load(f).predict(X_test), 0, None)
        
        preds = (pred_lgb + pred_xgb + pred_cb) / 3.0
        
        params = POST_PROCESS_CONSERVATIVE[g]
        preds = np.clip(preds * params['alpha'] + params['beta'], 0, CAPACITY_KWH[g])
        
        pred_temp = pd.DataFrame({
            'forecast_kst_dtm': test_df['forecast_kst_dtm'],
            f'kpx_group_{g}': preds
        })
        sub_df = pd.merge(sub_df.drop(columns=[f'kpx_group_{g}'], errors='ignore'), pred_temp, on='forecast_kst_dtm', how='left')
    
    sub_df.to_csv("submission_conservative.csv", index=False)
    print(f"Conservative submission saved! Min/Max check:")
    for g in [1, 2, 3]:
        col = f'kpx_group_{g}'
        print(f"  G{g}: [{sub_df[col].min():.1f}, {sub_df[col].max():.1f}]")

if __name__ == '__main__':
    main()
