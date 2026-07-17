import os
import pandas as pd
import numpy as np

DATA_DIR = "/home/applemango/workspace/baram2026/open_origin"
TRAIN_DIR = os.path.join(DATA_DIR, "train")

def main():
    print("Loading datasets for temperature vs shutdown analysis...")
    
    # 1. Labels 로드
    df_labels = pd.read_csv(os.path.join(TRAIN_DIR, "train_labels.csv"))
    df_labels['kst_dtm'] = pd.to_datetime(df_labels['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    # 2. VESTAS SCADA 풍속 로드
    df_vestas = pd.read_csv(os.path.join(TRAIN_DIR, "scada_vestas_train.csv"))
    df_vestas['kst_dtm'] = pd.to_datetime(df_vestas['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    ws_cols = [f"vestas_wtg{i:02d}_ws" for i in range(1, 13)]
    df_vestas['real_ws'] = df_vestas[ws_cols].mean(axis=1)
    df_vestas_hourly = df_vestas.set_index('kst_dtm')['real_ws'].resample('1h').mean().reset_index()
    
    # 3. LDAPS 기온 데이터 로드 및 섭씨 변환
    df_ldaps = pd.read_csv(os.path.join(TRAIN_DIR, "ldaps_train.csv"))
    df_ldaps['kst_dtm'] = pd.to_datetime(df_ldaps['forecast_kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    # 16개 격자의 평균 기온 산출 및 켈빈(K) -> 섭씨(C) 변환
    df_ldaps['temp_c'] = df_ldaps['heightAboveGround_2_t'] - 273.15
    df_ldaps_hourly = df_ldaps.groupby('kst_dtm')['temp_c'].mean().reset_index()
    
    # 4. 병합
    df = pd.merge(df_labels[['kst_dtm', 'kpx_group_1']], df_vestas_hourly, on='kst_dtm', how='inner')
    df = pd.merge(df, df_ldaps_hourly, on='kst_dtm', how='inner')
    df = df.sort_values('kst_dtm').reset_index(drop=True)
    
    # 장기 셧다운 구간 인덱싱 (이전과 동일한 6시간 이상 정지 조건)
    df['is_zero_anomaly'] = (df['real_ws'] >= 4.5) & (df['kpx_group_1'] == 0)
    df['block'] = (df['is_zero_anomaly'] != df['is_zero_anomaly'].shift()).cumsum()
    
    # 장기 셧다운 블록들의 타임스탬프 세트 구축
    anomaly_timestamps = set()
    for block_id, group in df.groupby('block'):
        if group['is_zero_anomaly'].iloc[0] and len(group) >= 6:
            anomaly_timestamps.update(group['kst_dtm'].tolist())
            
    df['group_type'] = 'C (Low Wind/Other)'
    df.loc[(df['real_ws'] >= 4.5) & (df['kpx_group_1'] > 0), 'group_type'] = 'B (Normal Generation)'
    df.loc[df['kst_dtm'].isin(anomaly_timestamps), 'group_type'] = 'A (Long Shutdown Anomaly)'
    
    # 5. 기술 통계 비교 분석
    print("\n=== [1] 집단별 예보 기온(섭씨, C) 분포 비교 ===")
    stats_summary = df.groupby('group_type')['temp_c'].describe()
    print(stats_summary)
    
    # 6. 바람이 불 때 (풍속 >= 4.5m/s) 기온별 정제 상태(발전 0.0) 발생 확률 분석
    print("\n=== [2] 바람 불 때 (WS >= 4.5m/s) 기온 대역별 발전 정지(0.0) 확률 ===")
    df_windy = df[df['real_ws'] >= 4.5].copy()
    
    # 기온 구간(Bins) 나누기: [-20, -5], [-5, 0], [0, 5], [5, 15], [15, 40]
    bins = [-20, -10, -5, -2, 0, 2, 5, 10, 20, 40]
    df_windy['temp_bin'] = pd.cut(df_windy['temp_c'], bins=bins)
    
    # 각 기온 빈별로 발전량이 완전히 0.0인 비율 산출
    def get_zero_ratio(x):
        return (x == 0).mean() * 100
        
    prob_table = df_windy.groupby('temp_bin', observed=False)['kpx_group_1'].agg(
        total_hours='count',
        zero_hours=lambda x: (x == 0).sum(),
        zero_probability_pct=get_zero_ratio
    )
    print(prob_table)

if __name__ == "__main__":
    main()
