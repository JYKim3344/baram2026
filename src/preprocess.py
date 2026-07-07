import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
from utils import parse_dms_to_dd, calculate_idw_weights, apply_idw, add_wind_features

def main():
    print("Starting preprocessing...")
    
    # 0. 디렉토리 생성
    os.makedirs('data', exist_ok=True)
    
    # 1. info.xlsx 로드 및 그룹별 위치 파악
    info_df = pd.read_excel('open/info.xlsx', skiprows=2)
    info_df.columns = info_df.iloc[0]
    info_df = info_df[1:].reset_index(drop=True)
    info_df = info_df.iloc[:, 1:] # 첫 Unnamed 제거
    
    # 컬럼 이름 정규화 (한글 깨짐 대응 위해 인덱스 및 키워드로 컬럼 추출)
    # ['단계', '명칭', '제작사', '모델명', '호기', '좌표(Google)', 'KPX그룹', 'Hub Height(m)', 'Rotor Diameter(m)', '설비용량(MW)', '그룹설비용량(MW)']
    # 칼럼 인덱스 매칭:
    # 2: 제작사, 4: 호기, 5: 좌표, 6: KPX그룹
    maker_col = info_df.columns[2]
    hog_col = info_df.columns[4]
    coord_col = info_df.columns[5]
    
    # 위경도 변환 적용
    info_df['lat'] = 0.0
    info_df['lon'] = 0.0
    for idx, row in info_df.iterrows():
        lat, lon = parse_dms_to_dd(row[coord_col])
        info_df.at[idx, 'lat'] = lat
        info_df.at[idx, 'lon'] = lon
        
    # KPX 그룹 수동 할당 (헤더 빈칸 채우기)
    # VESTAS 호기 1~6 -> 그룹 1
    # VESTAS 호기 7~12 -> 그룹 2
    # UNISON 호기 1~5 -> 그룹 3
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
            
    print("Turbine metadata processed:")
    print(info_df[['kpx_group', maker_col, hog_col, 'lat', 'lon']])
    
    # 그룹별 대표 좌표(평균 위경도) 계산
    group_centers = info_df.groupby('kpx_group')[['lat', 'lon']].mean().to_dict('index')
    print("Group centers:", group_centers)
    
    # 2. 기상 데이터 로드 (격자 좌표 사전 구축용)
    ldaps_train_sample = pd.read_csv('open/train/ldaps_train.csv', nrows=100)
    gfs_train_sample = pd.read_csv('open/train/gfs_train.csv', nrows=100)
    
    ldaps_grids = ldaps_train_sample[['grid_id', 'latitude', 'longitude']].drop_duplicates()
    gfs_grids = gfs_train_sample[['grid_id', 'latitude', 'longitude']].drop_duplicates()
    
    # 그룹별 IDW 가중치 계산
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
    
    # target labels 로드
    labels_df = pd.read_csv('open/train/train_labels.csv')
    
    # 바람 파생변수 목록 정의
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
        
        # IDW 가중합 적용
        g_ldaps_train = apply_idw(ldaps_train, w['ldaps'])
        g_ldaps_test = apply_idw(ldaps_test, w['ldaps'])
        g_gfs_train = apply_idw(gfs_train, w['gfs'])
        g_gfs_test = apply_idw(gfs_test, w['gfs'])
        
        # 바람 피처 생성
        g_ldaps_train = add_wind_features(g_ldaps_train, ldaps_wind_pairs)
        g_ldaps_test = add_wind_features(g_ldaps_test, ldaps_wind_pairs)
        g_gfs_train = add_wind_features(g_gfs_train, gfs_wind_pairs)
        g_gfs_test = add_wind_features(g_gfs_test, gfs_wind_pairs)
        
        # 컬럼 이름 접두사 추가하여 병합 시 구분
        ldaps_cols = [c for c in g_ldaps_train.columns if c != 'forecast_kst_dtm']
        gfs_cols = [c for c in g_gfs_train.columns if c != 'forecast_kst_dtm']
        
        g_ldaps_train.rename(columns={c: f"ldaps_{c}" for c in ldaps_cols}, inplace=True)
        g_ldaps_test.rename(columns={c: f"ldaps_{c}" for c in ldaps_cols}, inplace=True)
        g_gfs_train.rename(columns={c: f"gfs_{c}" for c in gfs_cols}, inplace=True)
        g_gfs_test.rename(columns={c: f"gfs_{c}" for c in gfs_cols}, inplace=True)
        
        # LDAPS + GFS 병합
        train_features = pd.merge(g_ldaps_train, g_gfs_train, on='forecast_kst_dtm', how='inner')
        test_features = pd.merge(g_ldaps_test, g_gfs_test, on='forecast_kst_dtm', how='inner')
        
        # 고급 물리 피처 추가 함수
        def add_advanced_features(df):
            # 거듭제곱 피처
            df['ldaps_ws_10m_sq'] = df['ldaps_ldaps_ws_10m'] ** 2
            df['ldaps_ws_10m_cub'] = df['ldaps_ldaps_ws_10m'] ** 3
            df['gfs_ws_100m_sq'] = df['gfs_gfs_ws_100m'] ** 2
            df['gfs_ws_100m_cub'] = df['gfs_gfs_ws_100m'] ** 3
            
            # 대기 밀도 proxy = pressure / temperature
            if 'ldaps_surface_0_sp' in df.columns and 'ldaps_heightAboveGround_2_t' in df.columns:
                df['ldaps_density'] = df['ldaps_surface_0_sp'] / df['ldaps_heightAboveGround_2_t']
                df['ldaps_power_10m'] = df['ldaps_density'] * (df['ldaps_ldaps_ws_10m'] ** 3)
                
            if 'gfs_surface_0_sp' in df.columns and 'gfs_heightAboveGround_2_2t' in df.columns:
                df['gfs_density'] = df['gfs_surface_0_sp'] / df['gfs_heightGround_2_2t'] if 'gfs_heightGround_2_2t' in df.columns else df['gfs_surface_0_sp'] / df['gfs_heightAboveGround_2_2t']
                df['gfs_power_100m'] = df['gfs_density'] * (df['gfs_gfs_ws_100m'] ** 3)
            return df
            
        train_features = add_advanced_features(train_features)
        test_features = add_advanced_features(test_features)
        
        # 시간 및 주기성 피처 엔지니어링 함수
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
        
        # 학습 데이터의 경우 실제 발전량 라벨과 병합
        # train_labels의 kst_dtm과 forecast_kst_dtm 매칭
        # target_col: kpx_group_1, kpx_group_2, kpx_group_3
        target_col = f"kpx_group_{g}"
        g_labels = labels_df[['kst_dtm', target_col]].rename(columns={'kst_dtm': 'forecast_kst_dtm'})
        
        train_merged = pd.merge(train_features, g_labels, on='forecast_kst_dtm', how='inner')
        
        # 결과 저장
        train_merged.to_csv(f"data/group{g}_train.csv", index=False, encoding='utf-8-sig')
        test_features.to_csv(f"data/group{g}_test.csv", index=False, encoding='utf-8-sig')
        print(f"Group {g} shape - Train: {train_merged.shape}, Test: {test_features.shape}")
        
    print("Preprocessing completed successfully!")

if __name__ == '__main__':
    main()
