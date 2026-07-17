import os
import numpy as np
import pandas as pd

CAPACITIES = {
    'kpx_group_1': 21600.0,
    'kpx_group_2': 21600.0,
    'kpx_group_3': 21000.0
}

def clean_scada_outliers(df, is_vestas=True):
    """
    SCADA 전력 데이터의 센서 이상 극단값을 정제합니다.
    VESTAS 정격: 3,600 kW, UNISON 정격: 4,200 kW 기준으로
    설비 용량의 1.2배를 초과하거나 음수인 비상식적인 값을 정제합니다.
    """
    df_clean = df.copy()
    power_cols = [c for c in df_clean.columns if 'power_kw10m' in c]
    
    limit = 3600.0 * 1.2 if is_vestas else 4200.0 * 1.2
    
    for col in power_cols:
        # 비정상 극단값 검출 및 NaN 처리
        df_clean[col] = np.where((df_clean[col] > limit) | (df_clean[col] < -limit), np.nan, df_clean[col])
        # 선형 보간 후 양 끝 결측 채우기
        df_clean[col] = df_clean[col].interpolate(method='linear').bfill().ffill()
        
    return df_clean

def preprocess_forecast_data(df_ldaps):
    """
    LDAPS 원본 기상 예보 데이터에 대한 물리 피처 생성 및 지연/롤링 피처를 반영합니다.
    """
    df_clean = df_ldaps.copy().sort_values('kst_dtm').reset_index(drop=True)
    
    # 대표 헤더명 매칭
    u_cols = [c for c in df_clean.columns if '10u' in c]
    v_cols = [c for c in df_clean.columns if '10v' in c]
    t_cols = [c for c in df_clean.columns if 'heightAboveGround_2_t' in c]
    p_cols = [c for c in df_clean.columns if 'surface_0_sp' in c] 
    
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
    
    # 6. 기상 지연(Lag) 및 롤링(Rolling) 피처 가공
    df_clean['wind_speed_calc_lag1'] = df_clean['wind_speed_calc'].shift(1)
    df_clean['wind_speed_calc_lag2'] = df_clean['wind_speed_calc'].shift(2)
    df_clean['wind_speed_calc_roll_mean3'] = df_clean['wind_speed_calc'].rolling(window=3, min_periods=1).mean()
    df_clean['wind_speed_calc_roll_std3'] = df_clean['wind_speed_calc'].rolling(window=3, min_periods=1).std().fillna(0.0)
    
    # 7. 결측치 선형 보간 및 전후방 대치
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    df_clean[feature_cols] = df_clean[feature_cols].interpolate(method='linear')
    df_clean[feature_cols] = df_clean[feature_cols].bfill().ffill()
    
    return df_clean

def load_train_dataset(train_dir, drop_anomalies=False):
    """
    훈련 데이터셋을 로딩하고 시간 축 통합 및 기상/물리 피처 고도화를 수행합니다.
    (사용자 피드백에 따라 장기 셧다운 데이터 drop_anomalies는 False로 기본 적용합니다.)
    """
    print(f"[Preprocess] Loading train labels...")
    df_labels = pd.read_csv(os.path.join(train_dir, "train_labels.csv"))
    df_labels['kst_dtm'] = pd.to_datetime(df_labels['kst_dtm'])
    
    print(f"[Preprocess] Loading LDAPS forecast data...")
    df_ldaps = pd.read_csv(os.path.join(train_dir, "ldaps_train.csv"))
    df_ldaps['kst_dtm'] = pd.to_datetime(df_ldaps['forecast_kst_dtm'])
    df_ldaps_hourly = df_ldaps.groupby('kst_dtm').mean(numeric_only=True).reset_index()
    
    # 기상 예보 정제 및 물리 피처 고도화
    df_ldaps_clean = preprocess_forecast_data(df_ldaps_hourly)
    
    # 병합
    df = pd.merge(df_labels, df_ldaps_clean, on='kst_dtm', how='inner')
    df = df.sort_values('kst_dtm').reset_index(drop=True)
    
    # SCADA 데이터 정제 및 통합 (보조 정보용)
    print(f"[Preprocess] Loading & cleansing SCADA VESTAS data...")
    df_scada_v = pd.read_csv(os.path.join(train_dir, "scada_vestas_train.csv"))
    df_scada_v['kst_dtm'] = pd.to_datetime(df_scada_v['kst_dtm'])
    df_scada_v_clean = clean_scada_outliers(df_scada_v, is_vestas=True)
    
    # VESTAS 10분 -> 1시간 다중 통계량 집계 (mean, std, max, min)
    print(f"[Preprocess] Aggregating SCADA VESTAS data to hourly statistics (mean, std, max, min)...")
    df_scada_v_agg = df_scada_v_clean.set_index('kst_dtm').resample('1h').agg(['mean', 'std', 'max', 'min'])
    df_scada_v_agg.columns = [f"{col[0]}_{col[1]}" for col in df_scada_v_agg.columns]
    df_scada_v_hourly = df_scada_v_agg.reset_index()
    
    print(f"[Preprocess] Loading & cleansing SCADA UNISON data...")
    df_scada_u = pd.read_csv(os.path.join(train_dir, "scada_unison_train.csv"))
    df_scada_u['kst_dtm'] = pd.to_datetime(df_scada_u['kst_dtm'])
    df_scada_u_clean = clean_scada_outliers(df_scada_u, is_vestas=False)
    
    # UNISON 10분 -> 1시간 다중 통계량 집계 (mean, std, max, min)
    print(f"[Preprocess] Aggregating SCADA UNISON data to hourly statistics (mean, std, max, min)...")
    df_scada_u_agg = df_scada_u_clean.set_index('kst_dtm').resample('1h').agg(['mean', 'std', 'max', 'min'])
    df_scada_u_agg.columns = [f"{col[0]}_{col[1]}" for col in df_scada_u_agg.columns]
    df_scada_u_hourly = df_scada_u_agg.reset_index()
    
    # SCADA 데이터를 최종 데이터에 조인하여 병합 (필요시 레이블과의 추가 분석/학습을 위해)
    df = pd.merge(df, df_scada_v_hourly, on='kst_dtm', how='left')
    df = pd.merge(df, df_scada_u_hourly, on='kst_dtm', how='left')
    
    df = df.sort_values('kst_dtm').reset_index(drop=True)
    
    if drop_anomalies:
        # 만약 명시적으로 드롭을 원할 경우에만 작동하도록 구성 (기본 False)
        ws_cols_scada = [f"vestas_wtg{i:02d}_ws" for i in range(1, 13)]
        df['scada_ws'] = df[ws_cols_scada].mean(axis=1)
        
        df['is_zero_anomaly'] = (df['scada_ws'] >= 4.5) & (df['kpx_group_1'] == 0)
        df['block'] = (df['is_zero_anomaly'] != df['is_zero_anomaly'].shift()).cumsum()
        
        anomaly_timestamps = set()
        for block_id, group in df.groupby('block'):
            if group['is_zero_anomaly'].iloc[0] and len(group) >= 6:
                anomaly_timestamps.update(group['kst_dtm'].tolist())
                
        df = df[~df['kst_dtm'].isin(anomaly_timestamps)].reset_index(drop=True)
        df = df.drop(columns=['scada_ws', 'is_zero_anomaly', 'block'])
        print(f"[Preprocess] Dropped {len(anomaly_timestamps)} anomalous zero-generation hours.")
        
    print(f"[Preprocess] Preprocessing complete. Final dataset shape: {df.shape}")
    return df
