import os
import sys
import argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
from utils import parse_dms_to_dd, calculate_idw_weights, apply_idw, add_wind_features, build_power_curve_lookup, apply_power_curve

# 각 그룹별 설비용량 (kWh)
CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}

def clean_outlier_records(df, group_num):
    initial_len = len(df)
    target_col = f"kpx_group_{group_num}"
    capacity = CAPACITY_KWH[group_num]
    
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    
    shutdown_periods = [
        ('2024-02-22 00:00:00', '2024-02-29 02:00:00'),
        ('2024-01-18 12:00:00', '2024-01-23 18:00:00'),
        ('2023-02-13 00:00:00', '2023-02-16 18:00:00')
    ]
    
    times = pd.to_datetime(df['forecast_kst_dtm'])
    shutdown_mask = pd.Series(False, index=df.index)
    for start_t, end_t in shutdown_periods:
        mask = (times >= pd.to_datetime(start_t)) & (times <= pd.to_datetime(end_t))
        shutdown_mask = shutdown_mask | mask
        
    ldaps_ws = df['ldaps_ldaps_ws_10m']
    gfs_ws = df['gfs_gfs_ws_100m']
    actual = df[target_col]
    
    physical_anomaly_mask = ((ldaps_ws >= 7.5) | (gfs_ws >= 7.5)) & (actual < (capacity * 0.05))
    drop_mask = shutdown_mask | physical_anomaly_mask
    
    cleaned_df = df[~drop_mask].reset_index(drop=True)
    
    removed_count = initial_len - len(cleaned_df)
    print(f"  * Outliers cleaned for Group {group_num}: Removed {removed_count} rows ({(removed_count/initial_len)*100:.2f}%)")
    
    return cleaned_df

def main():
    parser = argparse.ArgumentParser(description="Preprocess BARAM 2026 data and clean outliers.")
    parser.add_argument('--clean-outliers', action='store_true', help="Clean physical anomaly outliers and long shutdown periods")
    args = parser.parse_args()
    
    print("Starting preprocessing...")
    if args.clean_outliers:
        print(">>> OUTLIER CLEANSING OPTION IS ENABLED <<<")
        
    os.makedirs('data', exist_ok=True)
    
    # 1. info.xlsx 로드 및 그룹별 위치 파악
    info_df = pd.read_excel('open/info.xlsx', skiprows=2)
    info_df.columns = info_df.iloc[0]
    info_df = info_df[1:].reset_index(drop=True)
    info_df = info_df.iloc[:, 1:]
    
    maker_col = info_df.columns[2]
    hog_col = info_df.columns[4]
    coord_col = info_df.columns[5]
    
    info_df['lat'] = 0.0
    info_df['lon'] = 0.0
    for idx, row in info_df.iterrows():
        lat, lon = parse_dms_to_dd(row[coord_col])
        info_df.at[idx, 'lat'] = lat
        info_df.at[idx, 'lon'] = lon
        
    info_df['kpx_group'] = 0
    for idx, row in info_df.iterrows():
        maker = str(row[maker_col]).upper()
        hogi = int(row[hog_col])
        if 'VESTAS' in maker:
            if hogi <= 6:
                info_df.at[idx, 'kpx_group'] = 1
            else:
                info_df.at[idx, 'kpx_group'] = 2
        elif 'UNISON' in maker:
            info_df.at[idx, 'kpx_group'] = 3
            
    group_centers = info_df.groupby('kpx_group')[['lat', 'lon']].mean().to_dict('index')
    
    # 2. 기상 데이터 로드 (격자 좌표 사전 구축용)
    ldaps_train_sample = pd.read_csv('open/train/ldaps_train.csv', nrows=100)
    gfs_train_sample = pd.read_csv('open/train/gfs_train.csv', nrows=100)
    
    ldaps_grids = ldaps_train_sample[['grid_id', 'latitude', 'longitude']].drop_duplicates()
    gfs_grids = gfs_train_sample[['grid_id', 'latitude', 'longitude']].drop_duplicates()
    
    group_weights = {}
    for g in [1, 2, 3]:
        g_center = group_centers[g]
        ldaps_w = calculate_idw_weights(g_center['lat'], g_center['lon'], ldaps_grids, p=2)
        gfs_w = calculate_idw_weights(g_center['lat'], g_center['lon'], gfs_grids, p=2)
        group_weights[g] = {
            'ldaps': ldaps_w,
            'gfs': gfs_w
        }
        
    # 3. 데이터 로드 및 그룹별 가중합(IDW) 변환 실행
    print("Loading weather forecast datasets...")
    ldaps_train = pd.read_csv('open/train/ldaps_train.csv')
    ldaps_test = pd.read_csv('open/test/ldaps_test.csv')
    gfs_train = pd.read_csv('open/train/gfs_train.csv')
    gfs_test = pd.read_csv('open/test/gfs_test.csv')
    
    labels_df = pd.read_csv('open/train/train_labels.csv')
    
    ldaps_wind_pairs = [
        ('heightAboveGround_10_10u', 'heightAboveGround_10_10v', 'ldaps_ws_10m', 'ldaps_wd_10m'),
        ('heightAboveGround_50_50MUmax', 'heightAboveGround_50_50MVmax', 'ldaps_ws_50m_max', 'ldaps_wd_50m_max'),
        ('heightAboveGround_50_50MUmin', 'heightAboveGround_50_50MVmin', 'ldaps_ws_50m_min', 'ldaps_wd_50m_min'),
        ('heightAboveGround_5_XBLWS', 'heightAboveGround_5_YBLWS', 'ldaps_ws_5m_bl', 'ldaps_wd_5m_bl')
    ]
    
    gfs_wind_pairs = [
        ('heightAboveGround_10_10u', 'heightAboveGround_10_10v', 'gfs_ws_10m', 'gfs_wd_10m'),
        ('heightAboveGround_80_u', 'heightAboveGround_80_v', 'gfs_ws_80m', 'gfs_wd_80m'),
        ('heightAboveGround_100_100u', 'heightAboveGround_100_100v', 'gfs_ws_100m', 'gfs_wd_100m'),
        ('planetaryBoundaryLayer_0_u', 'planetaryBoundaryLayer_0_v', 'gfs_ws_pbl', 'gfs_wd_pbl'),
        ('isobaricInhPa_850_u', 'isobaricInhPa_850_v', 'gfs_ws_850hPa', 'gfs_wd_850hPa'),
        ('isobaricInhPa_700_u', 'isobaricInhPa_700_v', 'gfs_ws_700hPa', 'gfs_wd_700hPa'),
        ('isobaricInhPa_500_u', 'isobaricInhPa_500_v', 'gfs_ws_500hPa', 'gfs_wd_500hPa')
    ]
    
    for g in [1, 2, 3]:
        print(f"Processing Group {g}...")
        w = group_weights[g]
        
        g_ldaps_train = apply_idw(ldaps_train, w['ldaps'])
        g_ldaps_test = apply_idw(ldaps_test, w['ldaps'])
        g_gfs_train = apply_idw(gfs_train, w['gfs'])
        g_gfs_test = apply_idw(gfs_test, w['gfs'])
        
        g_ldaps_train = add_wind_features(g_ldaps_train, ldaps_wind_pairs)
        g_ldaps_test = add_wind_features(g_ldaps_test, ldaps_wind_pairs)
        g_gfs_train = add_wind_features(g_gfs_train, gfs_wind_pairs)
        g_gfs_test = add_wind_features(g_gfs_test, gfs_wind_pairs)
        
        ldaps_cols = [c for c in g_ldaps_train.columns if c != 'forecast_kst_dtm']
        gfs_cols = [c for c in g_gfs_train.columns if c != 'forecast_kst_dtm']
        
        g_ldaps_train.rename(columns={c: f"ldaps_{c}" for c in ldaps_cols}, inplace=True)
        g_ldaps_test.rename(columns={c: f"ldaps_{c}" for c in ldaps_cols}, inplace=True)
        g_gfs_train.rename(columns={c: f"gfs_{c}" for c in gfs_cols}, inplace=True)
        g_gfs_test.rename(columns={c: f"gfs_{c}" for c in gfs_cols}, inplace=True)
        
        train_features = pd.merge(g_ldaps_train, g_gfs_train, on='forecast_kst_dtm', how='inner')
        test_features = pd.merge(g_ldaps_test, g_gfs_test, on='forecast_kst_dtm', how='inner')
        
        # 💡 [확장 시계열 지연 및 롤링 피처]
        def add_time_series_features(df):
            # 시간순 정렬
            df = df.sort_values('forecast_kst_dtm').reset_index(drop=True)
            
            ldaps_ws = df['ldaps_ldaps_ws_10m']
            gfs_ws = df['gfs_gfs_ws_100m']
            
            # --- LDAPS 10m 풍속 Lag ---
            for lag in [1, 2, 3, 6]:
                df[f'ldaps_ws_10m_lag{lag}'] = ldaps_ws.shift(lag)
            
            # --- LDAPS 10m 풍속 Rolling ---
            for win in [3, 6, 12]:
                df[f'ldaps_ws_10m_roll_mean{win}'] = ldaps_ws.rolling(window=win, min_periods=1).mean()
                df[f'ldaps_ws_10m_roll_std{win}'] = ldaps_ws.rolling(window=win, min_periods=1).std().fillna(0.0)
            
            # --- LDAPS 풍속 변화량 (gradient) ---
            df['ldaps_ws_10m_diff1'] = ldaps_ws.diff(1)
            df['ldaps_ws_10m_diff3'] = ldaps_ws.diff(3)
            
            # --- LDAPS 풍속 변동성 (6h max-min range) ---
            df['ldaps_ws_10m_range6'] = ldaps_ws.rolling(window=6, min_periods=1).max() - ldaps_ws.rolling(window=6, min_periods=1).min()
            
            # --- GFS 100m 풍속 Lag ---
            for lag in [1, 2, 3, 6]:
                df[f'gfs_ws_100m_lag{lag}'] = gfs_ws.shift(lag)
            
            # --- GFS 100m 풍속 Rolling ---
            for win in [3, 6, 12]:
                df[f'gfs_ws_100m_roll_mean{win}'] = gfs_ws.rolling(window=win, min_periods=1).mean()
                df[f'gfs_ws_100m_roll_std{win}'] = gfs_ws.rolling(window=win, min_periods=1).std().fillna(0.0)
            
            # --- GFS 풍속 변화량 ---
            df['gfs_ws_100m_diff1'] = gfs_ws.diff(1)
            df['gfs_ws_100m_diff3'] = gfs_ws.diff(3)
            
            # --- GFS 풍속 변동성 ---
            df['gfs_ws_100m_range6'] = gfs_ws.rolling(window=6, min_periods=1).max() - gfs_ws.rolling(window=6, min_periods=1).min()
            
            # --- 기압 변화율 (기상 전선 감지) ---
            if 'ldaps_surface_0_sp' in df.columns:
                df['ldaps_pressure_diff1'] = df['ldaps_surface_0_sp'].diff(1)
                df['ldaps_pressure_diff3'] = df['ldaps_surface_0_sp'].diff(3)
            if 'gfs_surface_0_sp' in df.columns:
                df['gfs_pressure_diff1'] = df['gfs_surface_0_sp'].diff(1)
                df['gfs_pressure_diff3'] = df['gfs_surface_0_sp'].diff(3)
            
            # --- LDAPS/GFS 풍속 교차 비율 ---
            df['ws_ldaps_gfs_ratio'] = ldaps_ws / (gfs_ws + 1e-6)
            
            # 첫머리 결측치 채우기 (Back-fill)
            lag_cols = [c for c in df.columns if 'lag' in c or 'diff' in c or 'range' in c or 'pressure_diff' in c]
            for c in lag_cols:
                df[c] = df[c].bfill().fillna(0.0)
            
            return df
            
        train_features = add_time_series_features(train_features)
        test_features = add_time_series_features(test_features)
        
        def add_advanced_features(df):
            df['ldaps_ws_10m_sq'] = df['ldaps_ldaps_ws_10m'] ** 2
            df['ldaps_ws_10m_cub'] = df['ldaps_ldaps_ws_10m'] ** 3
            df['gfs_ws_100m_sq'] = df['gfs_gfs_ws_100m'] ** 2
            df['gfs_ws_100m_cub'] = df['gfs_gfs_ws_100m'] ** 3
            
            if 'ldaps_surface_0_sp' in df.columns and 'ldaps_heightAboveGround_2_t' in df.columns:
                df['ldaps_density'] = df['ldaps_surface_0_sp'] / df['ldaps_heightAboveGround_2_t']
                df['ldaps_power_10m'] = df['ldaps_density'] * (df['ldaps_ldaps_ws_10m'] ** 3)
                
            if 'gfs_surface_0_sp' in df.columns and 'gfs_heightAboveGround_2_2t' in df.columns:
                df['gfs_density'] = df['gfs_surface_0_sp'] / df['gfs_heightAboveGround_2_2t']
                df['gfs_power_100m'] = df['gfs_density'] * (df['gfs_gfs_ws_100m'] ** 3)
            return df
            
        train_features = add_advanced_features(train_features)
        test_features = add_advanced_features(test_features)
        
        # 💡 [SCADA 파워커브 피처 추가]
        print(f"  * Applying SCADA power curve features for Group {g}...")
        if g == 1:
            pc_lookup = build_power_curve_lookup('open/train/scada_vestas_train.csv', 'vestas', 6)
        elif g == 2:
            pc_lookup = build_power_curve_lookup('open/train/scada_vestas_train.csv', 'vestas', 12)
            # G2는 7~12호기지만, 전체 12호기 curve 사용 (유사 기종)
        elif g == 3:
            pc_lookup = build_power_curve_lookup('open/train/scada_unison_train.csv', 'unison', 5)
        
        # LDAPS 10m 풍속 기반 예상 출력
        train_features['scada_power_proxy_ldaps'] = apply_power_curve(train_features['ldaps_ldaps_ws_10m'], pc_lookup)
        test_features['scada_power_proxy_ldaps'] = apply_power_curve(test_features['ldaps_ldaps_ws_10m'], pc_lookup)
        
        # LDAPS 50m 풍속 기반 예상 출력 (허브 높이에 더 근접)
        train_features['scada_power_proxy_ldaps_50m'] = apply_power_curve(train_features['ldaps_ldaps_ws_50m_max'], pc_lookup)
        test_features['scada_power_proxy_ldaps_50m'] = apply_power_curve(test_features['ldaps_ldaps_ws_50m_max'], pc_lookup)
        
        # GFS 100m 풍속 기반 예상 출력
        train_features['scada_power_proxy_gfs'] = apply_power_curve(train_features['gfs_gfs_ws_100m'], pc_lookup)
        test_features['scada_power_proxy_gfs'] = apply_power_curve(test_features['gfs_gfs_ws_100m'], pc_lookup)

        # GFS 80m 풍속 기반 예상 출력 (허브 높이에 더 근접)
        train_features['scada_power_proxy_gfs_80m'] = apply_power_curve(train_features['gfs_gfs_ws_80m'], pc_lookup)
        test_features['scada_power_proxy_gfs_80m'] = apply_power_curve(test_features['gfs_gfs_ws_80m'], pc_lookup)
        
        def add_time_features(df):
            times = pd.to_datetime(df['forecast_kst_dtm'])
            df['hour'] = times.dt.hour
            df['month'] = times.dt.month
            df['dayofyear'] = times.dt.dayofyear
            
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24.0)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24.0)
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12.0)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12.0)
            df['day_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365.25)
            df['day_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365.25)
            return df
            
        train_features = add_time_features(train_features)
        test_features = add_time_features(test_features)
        
        target_col = f"kpx_group_{g}"
        g_labels = labels_df[['kst_dtm', target_col]].rename(columns={'kst_dtm': 'forecast_kst_dtm'})
        
        train_merged = pd.merge(train_features, g_labels, on='forecast_kst_dtm', how='inner')
        
        if args.clean_outliers:
            train_merged = clean_outlier_records(train_merged, g)
            train_file_path = f"data/cleansed_group{g}_train.csv"
        else:
            train_file_path = f"data/group{g}_train.csv"
            
        train_merged.to_csv(train_file_path, index=False, encoding='utf-8-sig')
        test_features.to_csv(f"data/group{g}_test.csv", index=False, encoding='utf-8-sig')
        print(f"Group {g} saved - Train: {train_file_path} ({train_merged.shape}), Test: data/group{g}_test.csv ({test_features.shape})")
        
    print("Preprocessing completed successfully!")

if __name__ == '__main__':
    main()
