import os
import numpy as np
import pandas as pd

CAPACITIES = {
    'kpx_group_1': 21600.0,
    'kpx_group_2': 21600.0,
    'kpx_group_3': 21000.0
}

def preprocess_forecast_data(df_ldaps):
    """
    LDAPS 원본 기상 데이터에 대해 17번 로그의 물리 피처 고도화 및 지연/롤링 피처를 반영합니다.
    """
    df_clean = df_ldaps.copy().sort_values('kst_dtm').reset_index(drop=True)
    
    # 대표 헤더명 매칭
    u_cols = [c for c in df_clean.columns if '10u' in c]
    v_cols = [c for c in df_clean.columns if '10v' in c]
    t_cols = [c for c in df_clean.columns if 'heightAboveGround_2_t' in c]
    p_cols = [c for c in df_clean.columns if 'surface_0_sp' in c] # 기압 헤더
    
    # 1. U/V 바람 벡터 평균 및 합성 풍속/풍향 계산
    df_clean['mean_u'] = df_clean[u_cols].mean(axis=1)
    df_clean['mean_v'] = df_clean[v_cols].mean(axis=1)
    
    df_clean['wind_speed_calc'] = np.sqrt(df_clean['mean_u']**2 + df_clean['mean_v']**2)
    df_clean['wind_direction_rad'] = np.arctan2(df_clean['mean_u'], df_clean['mean_v'])
    df_clean['wd_sin'] = np.sin(df_clean['wind_direction_rad'])
    df_clean['wd_cos'] = np.cos(df_clean['wind_direction_rad'])
    
    # 2. 바람 고차 항 변수 추가 (v^2 및 v^3)
    df_clean['wind_speed_calc_sq'] = df_clean['wind_speed_calc'] ** 2
    df_clean['wind_speed_calc_cu'] = df_clean['wind_speed_calc'] ** 3
    
    # 3. 대기 밀도 Proxy 변수 (기압 P / 절대온도 T)
    mean_p = df_clean[p_cols].mean(axis=1)
    mean_t_kelvin = df_clean[t_cols].mean(axis=1)
    df_clean['air_density_proxy'] = mean_p / mean_t_kelvin
    
    # 4. 풍력 에너지 Proxy 변수 (대기밀도 * v^3)
    df_clean['wind_power_proxy'] = df_clean['air_density_proxy'] * df_clean['wind_speed_calc_cu']
    
    # 5. 섭씨온도 변환 및 결빙 조건
    df_clean['temp_c'] = mean_t_kelvin - 273.15
    df_clean['is_winter_cold'] = (df_clean['temp_c'] <= 2.0).astype(float)
    df_clean['icing_risk_index'] = df_clean['wind_speed_calc'] * df_clean['is_winter_cold']
    
    # 6. 기상 지연(Lag) 및 롤링(Rolling) 피처 가공 (17번 로그 핵심)
    df_clean['wind_speed_calc_lag1'] = df_clean['wind_speed_calc'].shift(1)
    df_clean['wind_speed_calc_lag2'] = df_clean['wind_speed_calc'].shift(2)
    df_clean['wind_speed_calc_roll_mean3'] = df_clean['wind_speed_calc'].rolling(window=3, min_periods=1).mean()
    df_clean['wind_speed_calc_roll_std3'] = df_clean['wind_speed_calc'].rolling(window=3, min_periods=1).std().fillna(0.0)
    
    # 7. 결측치 선형 보간 정제
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    df_clean[feature_cols] = df_clean[feature_cols].interpolate(method='linear')
    df_clean[feature_cols] = df_clean[feature_cols].bfill().ffill()
    
    return df_clean

def load_train_dataset(train_dir, drop_anomalies=True):
    """
    훈련 데이터셋 로딩 및 기상 고도화, 이상치 드롭을 적용합니다.
    """
    df_labels = pd.read_csv(os.path.join(train_dir, "train_labels.csv"))
    df_labels['kst_dtm'] = pd.to_datetime(df_labels['kst_dtm'])
    
    df_ldaps = pd.read_csv(os.path.join(train_dir, "ldaps_train.csv"))
    df_ldaps['kst_dtm'] = pd.to_datetime(df_ldaps['forecast_kst_dtm'])
    df_ldaps_hourly = df_ldaps.groupby('kst_dtm').mean(numeric_only=True).reset_index()
    
    # 기상 예보 정제 및 물리 피처 고도화
    df_ldaps_clean = preprocess_forecast_data(df_ldaps_hourly)
    
    # 병합
    df = pd.merge(df_labels, df_ldaps_clean, on='kst_dtm', how='inner')
    df = df.sort_values('kst_dtm').reset_index(drop=True)
    
    # 이상치 드롭
    if drop_anomalies:
        df_scada = pd.read_csv(os.path.join(train_dir, "scada_vestas_train.csv"))
        df_scada['kst_dtm'] = pd.to_datetime(df_scada['kst_dtm'])
        ws_cols_scada = [f"vestas_wtg{i:02d}_ws" for i in range(1, 13)]
        df_scada['scada_ws'] = df_scada[ws_cols_scada].mean(axis=1)
        df_scada_hourly = df_scada.set_index('kst_dtm')['scada_ws'].resample('1h').mean().reset_index()
        
        df_chk = pd.merge(df, df_scada_hourly, on='kst_dtm', how='inner')
        df_chk['is_zero_anomaly'] = (df_chk['scada_ws'] >= 4.5) & (df_chk['kpx_group_1'] == 0)
        df_chk['block'] = (df_chk['is_zero_anomaly'] != df_chk['is_zero_anomaly'].shift()).cumsum()
        
        anomaly_timestamps = set()
        for block_id, group in df_chk.groupby('block'):
            if group['is_zero_anomaly'].iloc[0] and len(group) >= 6:
                anomaly_timestamps.update(group['kst_dtm'].tolist())
                
        df = df[~df['kst_dtm'].isin(anomaly_timestamps)].reset_index(drop=True)
        print(f"[Preprocess Fusion] Dropped {len(anomaly_timestamps)} anomalous zero-generation hours.")
        
    return df
