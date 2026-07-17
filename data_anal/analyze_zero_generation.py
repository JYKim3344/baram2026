import os
import pandas as pd
import numpy as np

DATA_DIR = "/home/applemango/workspace/baram2026/open_origin"
TRAIN_DIR = os.path.join(DATA_DIR, "train")

def main():
    print("Loading actual labels and SCADA wind speed...")
    # Labels 로드
    df_labels = pd.read_csv(os.path.join(TRAIN_DIR, "train_labels.csv"))
    df_labels['kst_dtm'] = pd.to_datetime(df_labels['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    # VESTAS SCADA 로드 및 1시간 단위 평균 풍속 가공
    df_vestas = pd.read_csv(os.path.join(TRAIN_DIR, "scada_vestas_train.csv"))
    df_vestas['kst_dtm'] = pd.to_datetime(df_vestas['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    ws_cols = [f"vestas_wtg{i:02d}_ws" for i in range(1, 13)]
    df_vestas['real_ws'] = df_vestas[ws_cols].mean(axis=1)
    df_vestas_hourly = df_vestas.set_index('kst_dtm')['real_ws'].resample('1h').mean().reset_index()
    
    # 병합
    df = pd.merge(df_labels[['kst_dtm', 'kpx_group_1']], df_vestas_hourly, on='kst_dtm', how='inner')
    df = df.sort_values('kst_dtm').reset_index(drop=True)
    
    # 분석 조건: 실측 풍속 >= 4.5 m/s 이고, 발전량 kpx_group_1 == 0
    df['is_zero_anomaly'] = (df['real_ws'] >= 4.5) & (df['kpx_group_1'] == 0)
    
    # 연속 구간 식별 알고리즘 (Run-length encoding 유사 적용)
    df['block'] = (df['is_zero_anomaly'] != df['is_zero_anomaly'].shift()).cumsum()
    
    anomalies = []
    
    for block_id, group in df.groupby('block'):
        if group['is_zero_anomaly'].iloc[0]:
            duration = len(group)
            if duration >= 6: # 최소 6시간 이상 지속되는 장기 구간만 선택
                start_time = group['kst_dtm'].iloc[0]
                end_time = group['kst_dtm'].iloc[-1]
                mean_ws = group['real_ws'].mean()
                anomalies.append({
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration_hours': duration,
                    'mean_ws': mean_ws
                })
                
    df_anom = pd.DataFrame(anomalies)
    
    if df_anom.empty:
        print("No long-duration zero anomalies found with the current criteria.")
        return
        
    print(f"\n=== [발견된 바람 대비 발전량 0.0 장기 지속 구간 (총 {len(df_anom)}개 구간)] ===")
    df_anom_sorted = df_anom.sort_values('duration_hours', ascending=False)
    print(df_anom_sorted.head(20).to_string(index=False))
    
    # 월별 발생 빈도 및 주기성 확인
    df_anom['month'] = df_anom['start_time'].dt.month
    df_anom['year'] = df_anom['start_time'].dt.year
    
    print("\n=== [연도/월별 장기 셧다운 발생 빈도 건수] ===")
    pivot = df_anom.pivot_table(index='month', columns='year', values='duration_hours', aggfunc='count').fillna(0).astype(int)
    print(pivot)
    
    print("\n=== [연도/월별 장기 셧다운 총 누적 시간(Hour)] ===")
    pivot_sum = df_anom.pivot_table(index='month', columns='year', values='duration_hours', aggfunc='sum').fillna(0).astype(int)
    print(pivot_sum)

if __name__ == "__main__":
    main()
