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

# Grid Search를 통해 탐색된 각 그룹별 FICR(정산금) 최적화 보정 상수
POST_PROCESS_PARAMS = {
    1: {'alpha': 1.360, 'beta': 30.0},
    2: {'alpha': 1.360, 'beta': 0.0},
    3: {'alpha': 1.475, 'beta': 20.0}
}

def main():
    print("Starting inference (K-Fold CV Fold Ensemble + 3-way)...")
    
    sub_path = "open/sample_submission.csv"
    if not os.path.exists(sub_path):
        print(f"Error: {sub_path} does not exist.")
        return
        
    sub_df = pd.read_csv(sub_path)
    sub_df['forecast_kst_dtm'] = pd.to_datetime(sub_df['forecast_kst_dtm'])
    
    # 훈련 폴드 개수 확인
    n_folds = 5
    
    for g in [1, 2, 3]:
        print(f"Generating predictions for Group {g} (Fold Ensemble)...")
        
        test_path = f"data/group{g}_test.csv"
        if not os.path.exists(test_path):
            print(f"Error: {test_path} does not exist. Please run preprocess.py first.")
            return
            
        test_df = pd.read_csv(test_path)
        test_df['forecast_kst_dtm'] = pd.to_datetime(test_df['forecast_kst_dtm'])
        
        exclude_cols = ['forecast_kst_dtm']
        feature_cols = [c for c in test_df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(test_df[c])]
        X_test = test_df[feature_cols]
        
        # 1) LightGBM K-Fold 예측 평균
        lgb_fold_preds = []
        for fold in range(n_folds):
            model_path = f"models/lgb_group{g}_fold{fold}.pkl"
            if not os.path.exists(model_path):
                print(f"Error: {model_path} does not exist. Please check K-Fold training status.")
                return
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            lgb_fold_preds.append(model.predict(X_test))
        lgb_preds = np.mean(lgb_fold_preds, axis=0)
        
        # 2) XGBoost K-Fold 예측 평균
        xgb_fold_preds = []
        for fold in range(n_folds):
            model_path = f"models/xgb_group{g}_fold{fold}.pkl"
            if not os.path.exists(model_path):
                print(f"Error: {model_path} does not exist.")
                return
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            xgb_fold_preds.append(model.predict(X_test))
        xgb_preds = np.mean(xgb_fold_preds, axis=0)
        
        # 3) CatBoost K-Fold 예측 평균
        cb_fold_preds = []
        for fold in range(n_folds):
            model_path = f"models/cb_group{g}_fold{fold}.pkl"
            if not os.path.exists(model_path):
                print(f"Error: {model_path} does not exist.")
                return
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            cb_fold_preds.append(model.predict(X_test))
        cb_preds = np.mean(cb_fold_preds, axis=0)
        
        # 3-way 앙상블 단순 평균
        preds = (lgb_preds + xgb_preds + cb_preds) / 3.0
        
        # 후처리 보정 스케일러 적용 (Scale & Bias)
        params = POST_PROCESS_PARAMS[g]
        preds = preds * params['alpha'] + params['beta']
        
        # 물리적 한계점 클리핑
        capacity = CAPACITY_KWH[g]
        preds = np.clip(preds, 0, capacity)
        
        pred_temp = pd.DataFrame({
            'forecast_kst_dtm': test_df['forecast_kst_dtm'],
            f'pred_group_{g}': preds
        })
        
        sub_df = pd.merge(sub_df, pred_temp, on='forecast_kst_dtm', how='left')
        sub_df[f'kpx_group_{g}'] = sub_df[f'pred_group_{g}'].fillna(0.0)
        sub_df.drop(columns=[f'pred_group_{g}'], inplace=True)
        
    # 날짜 포맷 복구
    original_sub = pd.read_csv(sub_path)
    sub_df['forecast_kst_dtm'] = original_sub['forecast_kst_dtm']
    
    output_path = "submission.csv"
    sub_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"Inference completed successfully! Fold Ensemble 3-way submission saved to {output_path}")
    print(sub_df.head(10))

if __name__ == '__main__':
    main()
