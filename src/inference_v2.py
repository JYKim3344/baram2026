import os
import sys
import pandas as pd
import numpy as np
import pickle

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 각 그룹별 설비용량 (kWh)
CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}

# 💡 Run #29 최적 보정 상수 적용
POST_PROCESS_PARAMS = {
    1: {'alpha': 1.000, 'beta': 1740.0},
    2: {'alpha': 0.950, 'beta': 1585.0},
    3: {'alpha': 1.180, 'beta': 765.0}
}

def main():
    print("Starting inference using Retrained 3-way Ensemble Models (Run #29)...")
    
    sub_path = "open/sample_submission.csv"
    if not os.path.exists(sub_path):
        print(f"Error: {sub_path} does not exist.")
        return
        
    sub_df = pd.read_csv(sub_path)
    sub_df['forecast_kst_dtm'] = pd.to_datetime(sub_df['forecast_kst_dtm'])
    
    for g in [1, 2, 3]:
        print(f"Generating predictions for Group {g} (Retrained Ensemble)...")
        
        test_path = f"data/group{g}_test.csv"
        if not os.path.exists(test_path):
            print(f"Error: {test_path} does not exist. Please run preprocess.py first.")
            return
            
        test_df = pd.read_csv(test_path)
        test_df['forecast_kst_dtm'] = pd.to_datetime(test_df['forecast_kst_dtm'])
        
        exclude_cols = ['forecast_kst_dtm']
        feature_cols = [c for c in test_df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(test_df[c])]
        X_test = test_df[feature_cols]
        
        # 1) LightGBM Final 모델 로드
        lgb_path = f"models/lgb_group{g}_final.pkl"
        with open(lgb_path, 'rb') as f:
            lgb_model = pickle.load(f)
        pred_lgb = np.clip(lgb_model.predict(X_test), 0, None)
        
        # 2) XGBoost Final 모델 로드
        xgb_path = f"models/xgb_group{g}_final.pkl"
        with open(xgb_path, 'rb') as f:
            xgb_model = pickle.load(f)
        pred_xgb = np.clip(xgb_model.predict(X_test), 0, None)
        
        # 3) CatBoost Final 모델 로드
        cb_path = f"models/cb_group{g}_final.pkl"
        with open(cb_path, 'rb') as f:
            cb_model = pickle.load(f)
        pred_cb = np.clip(cb_model.predict(X_test), 0, None)
        
        # 3-way 앙상블 평균
        preds = (pred_lgb + pred_xgb + pred_cb) / 3.0
        
        # 최고점 스케일러 보정 적용 (Threshold shift compensation)
        params = POST_PROCESS_PARAMS[g]
        preds = preds * params['alpha'] + params['beta']
        
        # 물리 용량 한계 클리핑
        capacity = CAPACITY_KWH[g]
        preds = np.clip(preds, 0, capacity)
        
        pred_temp = pd.DataFrame({
            'forecast_kst_dtm': test_df['forecast_kst_dtm'],
            f'kpx_group_{g}': preds
        })
        
        sub_df = pd.merge(sub_df.drop(columns=[f'kpx_group_{g}'], errors='ignore'), pred_temp, on='forecast_kst_dtm', how='left')
        
    output_path = "submission.csv"
    sub_df.to_csv(output_path, index=False)
    print(f"\nInference completed successfully! Run #29 submission saved to {output_path}")
    print(sub_df.head(10))

if __name__ == '__main__':
    main()
