import os
import sys
import argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
from utils import parse_dms_to_dd, calculate_idw_weights, apply_idw, add_wind_features

# 각 그룹별 설비용량 (kWh)
CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}

def clean_outlier_records(df, group_num):
    """
    물리학적 법칙에 위배되거나 장기 셧다운이 명백한 발전량 이상치(Outlier)를 제거합니다.
    """
    initial_len = len(df)
    target_col = f"kpx_group_{group_num}"
    capacity = CAPACITY_KWH[group_num]
    
    # 0. 타겟 결측치는 기본적으로 제외 (학습 불가하므로)
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    
    # [규칙 1] 장기 셧다운 0.000 kWh 연속 구간 제거
    # 24시간 이상 연속으로 발전량이 정확히 0.000인 시간대를 추적
    # 2024-02-22 ~ 02-29, 2024-01-18 ~ 01-23, 2023-02-13 ~ 02-16 등 장기 셧다운을 kst_dtm 필터링으로 제거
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
        
    # [규칙 2] 물리학적 이상치 제거: 예보 풍속은 높은데(>= 7.5m/s) 발전량은 5% 미만인 상태 (터빈 셧다운/송전 차단 의심)
    ldaps_ws = df['ldaps_ldaps_ws_10m']
    gfs_ws = df['gfs_gfs_ws_10m']
    actual = df[target_col]
    
    # LDAPS나 GFS 풍속 중 하나라도 7.5 이상인데 실제 발전량이 설비용량의 5% 미만인 경우
    physical_anomaly_mask = ((ldaps_ws >= 7.5) | (gfs_ws >= 7.5)) & (actual < (capacity * 0.05))
    
    # 제거 대상 마스크 합산
    drop_mask = shutdown_mask | physical_anomaly_mask
    
    cleaned_df = df[~drop_mask].reset_index(drop=True)
    
    removed_count = initial_len - len(cleaned_df)
    print(f"  * Outliers cleaned for Group {group_num}: Removed {removed_count} rows ({(removed_count/initial_len)*100:.2f}%)")
    print(f"    - Shutdown periods removed: {shutdown_mask.sum()} rows")
    print(f"    - Physical anomalies (High Wind & Zero Power) removed: {physical_anomaly_mask.sum()} rows")
    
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
        
        # 💡 이상치 정제 적용 유무에 따라 저장 파일명 결정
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
