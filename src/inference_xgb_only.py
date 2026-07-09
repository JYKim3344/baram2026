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

# XGBoost 단독 5-Fold OOF에서 격자 탐색으로 도출된 최적 보정 파라미터
XGB_POST_PROCESS_PARAMS = {
    1: {'alpha': 0.970, 'beta': 1120.0},
    2: {'alpha': 0.930, 'beta': 1650.0},
    3: {'alpha': 0.980, 'beta': 1535.0}
}

def main():
    print("Starting XGBoost-Only inference (5-Fold CV Fold Ensemble)...")
    
    sub_path = "open/sample_submission.csv"
    if not os.path.exists(sub_path):
        print(f"Error: {sub_path} does not exist.")
        return
        
    sub_df = pd.read_csv(sub_path)
    sub_df['forecast_kst_dtm'] = pd.to_datetime(sub_df['forecast_kst_dtm'])
    
    n_folds = 5
    
    for g in [1, 2, 3]:
        print(f"Generating predictions for Group {g} (XGBoost Fold Ensemble)...")
        
        test_path = f"data/group{g}_test.csv"
        if not os.path.exists(test_path):
            print(f"Error: {test_path} does not exist. Please run preprocess.py first.")
            return
            
        test_df = pd.read_csv(test_path)
        test_df['forecast_kst_dtm'] = pd.to_datetime(test_df['forecast_kst_dtm'])
        
        exclude_cols = ['forecast_kst_dtm']
        feature_cols = [c for c in test_df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(test_df[c])]
        X_test = test_df[feature_cols]
        
        # XGBoost K-Fold 예측 평균 계산
        xgb_fold_preds = []
        for fold in range(n_folds):
            model_path = f"models/xgb_group{g}_fold{fold}.pkl"
            if not os.path.exists(model_path):
                print(f"Error: {model_path} does not exist. Please run train.py first.")
                return
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            xgb_fold_preds.append(model.predict(X_test))
            
        xgb_preds = np.mean(xgb_fold_preds, axis=0)
        
        # XGBoost 전용 최적 보정 스케일러 적용 (Scale & Bias)
        params = XGB_POST_PROCESS_PARAMS[g]
        preds = xgb_preds * params['alpha'] + params['beta']
        
        # 물리적 설비용량 한계 클리핑
        capacity = CAPACITY_KWH[g]
        preds = np.clip(preds, 0, capacity)
        
        pred_temp = pd.DataFrame({
            'forecast_kst_dtm': test_df['forecast_kst_dtm'],
            f'kpx_group_{g}': preds
        })
        
        sub_df = pd.merge(sub_df.drop(columns=[f'kpx_group_{g}'], errors='ignore'), pred_temp, on='forecast_kst_dtm', how='left')
        
    # submission_xgb_only.csv 로 저장
    output_path = "submission_xgb_only.csv"
    sub_df.to_csv(output_path, index=False)
    print(f"\nInference completed successfully! XGBoost-Only submission saved to {output_path}")
    print(sub_df.head(10))

if __name__ == '__main__':
    main()
