import os
import sys
import pickle
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import decide_lam

CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}

# 💡 Optuna TPE로 구한 최적의 의사결정 계수 (λ)
TUNED_LAMBDAS = {
    1: 2.4609482109093466,
    2: 0.9258715970019538,
    3: 1.8962940553064653
}

QUANTILES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

def main():
    print("Starting inference using Tuned LightGBM Quantile Models...")
    
    sub_path = "open/sample_submission.csv"
    if not os.path.exists(sub_path):
        print(f"Error: {sub_path} does not exist.")
        return
        
    sub_df = pd.read_csv(sub_path)
    sub_df['forecast_kst_dtm'] = pd.to_datetime(sub_df['forecast_kst_dtm'])
    
    for g in [1, 2, 3]:
        print(f"Generating predictions for Group {g} (Quantile + decide)...")
        
        test_path = f"data/group{g}_test.csv"
        if not os.path.exists(test_path):
            print(f"Error: {test_path} does not exist. Please run preprocess.py first.")
            return
            
        test_df = pd.read_csv(test_path)
        test_df['forecast_kst_dtm'] = pd.to_datetime(test_df['forecast_kst_dtm'])
        
        exclude_cols = ['forecast_kst_dtm']
        feature_cols = [c for c in test_df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(test_df[c])]
        X_test = test_df[feature_cols]
        
        # Load 19 quantile models and predict
        qpred = np.zeros((len(X_test), len(QUANTILES)))
        
        for q_idx, q in enumerate(QUANTILES):
            model_path = f"models_quantile/lgb_group{g}_q{round(q, 2)}_final.pkl"
            if not os.path.exists(model_path):
                # Fallback to holdout models if final is not trained yet
                model_path = f"models_quantile/lgb_group{g}_q{round(q, 2)}_holdout.pkl"
                print(f"    - Warning: final model for q={q:.2f} not found. Using holdout model.")
                
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            qpred[:, q_idx] = model.predict(X_test)
            
        qpred = np.sort(qpred, axis=1) # Prevent quantile crossing
        
        # Run expected score decision optimization
        capacity = CAPACITY_KWH[g]
        lam = TUNED_LAMBDAS[g]
        print(f"    - Running decide_lam with λ = {lam:.4f}")
        preds = np.clip(decide_lam(qpred, capacity, lam), 0, capacity)
        
        pred_temp = pd.DataFrame({
            'forecast_kst_dtm': test_df['forecast_kst_dtm'],
            f'kpx_group_{g}': preds
        })
        
        sub_df = pd.merge(sub_df.drop(columns=[f'kpx_group_{g}'], errors='ignore'), pred_temp, on='forecast_kst_dtm', how='left')
        
    output_path = "submission_quantile.csv"
    sub_df.to_csv(output_path, index=False)
    print(f"\nQuantile Inference completed successfully! Submission saved to {output_path}")
    print(sub_df.head(10))

if __name__ == '__main__':
    main()
