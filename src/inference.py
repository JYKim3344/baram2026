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

# 💡 Run #17 최고점(0.62558)을 수성한 보정 상수 파라미터 복원
POST_PROCESS_PARAMS = {
    1: {'alpha': 1.360, 'beta': 30.0},
    2: {'alpha': 1.360, 'beta': 0.0},
    3: {'alpha': 1.475, 'beta': 20.0}
}

def main():
    print("Starting inference using 5-Fold Ensemble Models (Run #17 Restore)...")
    
    sub_path = "open/sample_submission.csv"
    if not os.path.exists(sub_path):
        print(f"Error: {sub_path} does not exist.")
        return
        
    sub_df = pd.read_csv(sub_path)
    sub_df['forecast_kst_dtm'] = pd.to_datetime(sub_df['forecast_kst_dtm'])
    
    for g in [1, 2, 3]:
        print(f"Generating predictions for Group {g} (5-Fold Ensemble)...")
        
        test_path = f"data/group{g}_test.csv"
        if not os.path.exists(test_path):
            print(f"Error: {test_path} does not exist. Please run preprocess.py first.")
            return
            
        test_df = pd.read_csv(test_path)
        test_df['forecast_kst_dtm'] = pd.to_datetime(test_df['forecast_kst_dtm'])
        
        exclude_cols = ['forecast_kst_dtm']
        feature_cols = [c for c in test_df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(test_df[c])]
        X_test = test_df[feature_cols]
        
        # 5개 폴드 예측치를 취합할 리스트
        fold_lgb_preds = []
        fold_xgb_preds = []
        fold_cb_preds = []
        
        for fold in range(5):
            # 1) LightGBM Fold 모델 로드
            lgb_path = f"models/lgb_group{g}_fold{fold}.pkl"
            with open(lgb_path, 'rb') as f:
                lgb_model = pickle.load(f)
            fold_lgb_preds.append(np.clip(lgb_model.predict(X_test), 0, None))
            
            # 2) XGBoost Fold 모델 로드
            xgb_path = f"models/xgb_group{g}_fold{fold}.pkl"
            with open(xgb_path, 'rb') as f:
                xgb_model = pickle.load(f)
            fold_xgb_preds.append(np.clip(xgb_model.predict(X_test), 0, None))
            
            # 3) CatBoost Fold 모델 로드 (GPU RMSE 훈련 가중치)
            cb_path = f"models/cb_group{g}_fold{fold}.pkl"
            with open(cb_path, 'rb') as f:
                cb_model = pickle.load(f)
            fold_cb_preds.append(np.clip(cb_model.predict(X_test), 0, None))
            
        # 각 모델별 폴드 평균
        mean_lgb = np.mean(fold_lgb_preds, axis=0)
        mean_xgb = np.mean(fold_xgb_preds, axis=0)
        mean_cb = np.mean(fold_cb_preds, axis=0)
        
        # 3-way 앙상블 평균
        preds = (mean_lgb + mean_xgb + mean_cb) / 3.0
        
        # 최고점 스케일러 보정 적용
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
    print(f"\nInference completed successfully! Run #17 submission restored to {output_path}")
    print(sub_df.head(10))

if __name__ == '__main__':
    main()
