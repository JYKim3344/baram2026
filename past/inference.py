import os
import sys
import pickle
import pandas as pd
import numpy as np

# train.py에 정의된 특성 공학 함수들을 가져옵니다.
from train import apply_feature_engineering, CAPACITY_KWH

def main():
    print("==================== Start XGBoost Model Inference ====================")
    
    # 제출 서식 로드
    submit = pd.read_csv('open_origin/sample_submission.csv') if os.path.exists('open_origin/sample_submission.csv') else pd.read_csv('open/sample_submission.csv')
    
    for g in [1, 2, 3]:
        print(f"\n>>> Running Inference for KPX Group {g}...")
        test_path = f"data/group{g}_test.csv"
        
        if not os.path.exists(test_path):
            print(f"Error: {test_path} not found. Please make sure data preprocessing is complete.")
            continue
            
        df = pd.read_csv(test_path)
        
        # 1등 피처 추가
        df_feats = apply_feature_engineering(df, is_train=False)
        
        # 학습시 사용한 컬럼 순서 매핑
        with open(f"past/scaler_group{g}.pkl", 'rb') as f:
            scaler = pickle.load(f)
        with open(f"past/xgb_group{g}.pkl", 'rb') as f:
            model = pickle.load(f)
            
        target_col = f"kpx_group_{g}"
        exclude_cols = ['forecast_kst_dtm', target_col]
        feature_cols = [c for c in df_feats.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_feats[c])]
        
        X_test = df_feats[feature_cols].reset_index(drop=True)
        
        # 피처 스케일링
        X_test_scaled = scaler.transform(X_test)
        
        # 예측 및 클리핑
        preds = model.predict(X_test_scaled)
        preds = np.clip(preds, 0, CAPACITY_KWH[g])
        
        # 제출 서식 매핑
        target_col_sub = f"kpx_group_{g}"
        submit[target_col_sub] = preds
        print(f"  * Generated predictions for Group {g}: Mean={preds.mean():.2f}, Max={preds.max():.2f}")
        
    # 최종 제출물 저장
    out_path = "past/submission.csv"
    submit.to_csv(out_path, index=False, encoding='utf-8')
    print(f"\n==================== Submission Saved to {out_path} ====================")

if __name__ == '__main__':
    main()
