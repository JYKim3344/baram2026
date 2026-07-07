import os
import sys
import pandas as pd
import numpy as np
import pickle

# sys.path 설정하여 utils.py 임포트 가능케 함
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 각 그룹별 설비용량 (kWh)
CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}

# 💡 Grid Search를 통해 탐색된 각 그룹별 FICR(정산금) 최적화 보정 상수
POST_PROCESS_PARAMS = {
    1: {'alpha': 1.03, 'beta': 300.0},
    2: {'alpha': 1.00, 'beta': 300.0},
    3: {'alpha': 1.05, 'beta': 260.0}
}

def main():
    print("Starting inference (Ensemble + FICR Post-processing Tuning)...")
    
    # 1. 제출 양식 로드
    sub_path = "open/sample_submission.csv"
    if not os.path.exists(sub_path):
        print(f"Error: {sub_path} does not exist.")
        return
        
    sub_df = pd.read_csv(sub_path)
    sub_df['forecast_kst_dtm'] = pd.to_datetime(sub_df['forecast_kst_dtm'])
    
    for g in [1, 2, 3]:
        print(f"Generating predictions for Group {g}...")
        
        # 테스트 피처 로드
        test_path = f"data/group{g}_test.csv"
        if not os.path.exists(test_path):
            print(f"Error: {test_path} does not exist. Please run preprocess.py first.")
            return
            
        test_df = pd.read_csv(test_path)
        test_df['forecast_kst_dtm'] = pd.to_datetime(test_df['forecast_kst_dtm'])
        
        # 피처 컬럼 정의 (수치형만 선택)
        exclude_cols = ['forecast_kst_dtm']
        feature_cols = [c for c in test_df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(test_df[c])]
        
        X_test = test_df[feature_cols]
        
        # 1) LightGBM 로드 및 예측
        lgb_model_path = f"models/lgb_group{g}.pkl"
        if not os.path.exists(lgb_model_path):
            print(f"Error: {lgb_model_path} does not exist.")
            return
        with open(lgb_model_path, 'rb') as f:
            lgb_model = pickle.load(f)
        lgb_preds = lgb_model.predict(X_test)
        
        # 2) XGBoost 로드 및 예측
        xgb_model_path = f"models/xgb_group{g}.pkl"
        if not os.path.exists(xgb_model_path):
            print(f"Error: {xgb_model_path} does not exist.")
            return
        with open(xgb_model_path, 'rb') as f:
            xgb_model = pickle.load(f)
        xgb_preds = xgb_model.predict(X_test)
        
        # 앙상블 (단순 평균)
        preds = 0.5 * lgb_preds + 0.5 * xgb_preds
        
        # 💡 [후처리 1] FICR 저격용 보정 스케일러 적용 (Scale & Bias)
        params = POST_PROCESS_PARAMS[g]
        preds = preds * params['alpha'] + params['beta']
        
        # 💡 [후처리 2] 물리적 한계점 클리핑 (0 ~ 설비용량 범위로 제한)
        capacity = CAPACITY_KWH[g]
        preds = np.clip(preds, 0, capacity)
        
        # 임시 데이터프레임 매칭
        pred_temp = pd.DataFrame({
            'forecast_kst_dtm': test_df['forecast_kst_dtm'],
            f'pred_group_{g}': preds
        })
        
        # 최종 병합
        sub_df = pd.merge(sub_df, pred_temp, on='forecast_kst_dtm', how='left')
        sub_df[f'kpx_group_{g}'] = sub_df[f'pred_group_{g}'].fillna(0.0)
        sub_df.drop(columns=[f'pred_group_{g}'], inplace=True)
        
    # 날짜 원래 포맷 복구
    original_sub = pd.read_csv(sub_path)
    sub_df['forecast_kst_dtm'] = original_sub['forecast_kst_dtm']
    
    # 2. 최종 제출 파일 저장 (UTF-8 규격 준수)
    output_path = "submission.csv"
    sub_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"Inference completed successfully! Final tuned ensemble submission saved to {output_path}")
    print(sub_df.head(10))

if __name__ == '__main__':
    main()
