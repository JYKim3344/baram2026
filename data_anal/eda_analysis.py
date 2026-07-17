import os
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# WSL 환경 경로 설정
DATA_DIR = "/home/applemango/workspace/baram2026/open_origin"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

# 한글 폰트 설정 (WSL/Ubuntu 환경 고려하여 맑은 고딕 또는 나눔고딕 설정)
plt.rcParams['font.family'] = 'NanumGothic' or 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

# -------------------------------------------------------------
# [공통 함수] 메모리 최적화를 위한 다운캐스팅 함수
# -------------------------------------------------------------
def reduce_mem_usage(df, verbose=True):
    """
    Pandas DataFrame의 데이터 타입을 최적화하여 메모리 사용량을 절감합니다.
    Ryzen 7 7800X3D & 32GB RAM 환경에서 대용량 데이터 처리 속도를 가속화합니다.
    """
    start_mem = df.memory_usage().sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        
        # numeric 타입인 경우에만 다운캐스팅 수행
        if pd.api.types.is_numeric_dtype(df[col]):
            # 결측치가 있으면 min/max 연산 시 NaN이 제외되므로 무방
            c_min = df[col].min()
            c_max = df[col].max()
            
            # 정수형 타입 다운캐스팅
            if pd.api.types.is_integer_dtype(df[col]):
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            # 실수형 타입 다운캐스팅 (정밀도 유지를 위해 최소 float32 사용)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        else:
            # 문자열 날짜 데이터가 있으면 datetime으로 변환
            if 'dtm' in col or 'date' in col or col == 'kst_dtm':
                df[col] = pd.to_datetime(df[col], format='%Y-%m-%d %H:%M:%S')
            else:
                try:
                    num_unique_values = len(df[col].unique())
                    num_total_values = len(df)
                    if num_unique_values / num_total_values < 0.5:
                        df[col] = df[col].astype('category')
                except Exception:
                    pass
                    
    end_mem = df.memory_usage().sum() / 1024**2
    if verbose:
        print(f"Memory usage decreased to {end_mem:5.2f} MB (from {start_mem:5.2f} MB, {100 * (start_mem - end_mem) / start_mem:.1f}% reduction)")
    return df

# -------------------------------------------------------------
# [작업 1] 데이터 로드 및 기초 확인
# -------------------------------------------------------------
def run_step1_loading_and_inspection():
    print("\n" + "="*50)
    print("[STEP 1] 데이터 로드 및 기초 확인")
    print("="*50)
    
    # 1. info.xlsx 로드 (헤더 위치 조정: 3행 스킵)
    info_path = os.path.join(DATA_DIR, "info.xlsx")
    df_info = pd.read_excel(info_path, header=3)
    df_info = df_info.iloc[:, 1:] # 무의미한 첫 번째 Unnamed 컬럼 제외
    print("\n>>> [메타데이터] info.xlsx")
    print(df_info.head())
    
    # 2. train_labels.csv 로드
    labels_path = os.path.join(TRAIN_DIR, "train_labels.csv")
    df_labels = pd.read_csv(labels_path)
    df_labels = reduce_mem_usage(df_labels)
    
    # 3. SCADA 데이터 로드
    scada_vestas_path = os.path.join(TRAIN_DIR, "scada_vestas_train.csv")
    scada_unison_path = os.path.join(TRAIN_DIR, "scada_unison_train.csv")
    df_vestas = pd.read_csv(scada_vestas_path)
    df_unison = pd.read_csv(scada_unison_path)
    
    df_vestas = reduce_mem_usage(df_vestas)
    df_unison = reduce_mem_usage(df_unison)
    
    # 4. 기상 예보 데이터 로드 (LDAPS, GFS)
    ldaps_train_path = os.path.join(TRAIN_DIR, "ldaps_train.csv")
    gfs_train_path = os.path.join(TRAIN_DIR, "gfs_train.csv")
    df_ldaps = pd.read_csv(ldaps_train_path)
    df_gfs = pd.read_csv(gfs_train_path)
    
    df_ldaps = reduce_mem_usage(df_ldaps)
    df_gfs = reduce_mem_usage(df_gfs)

    # 데이터 Shape 및 결측치 비율 확인
    datasets = {
        "KPX Labels": df_labels,
        "SCADA Vestas": df_vestas,
        "SCADA Unison": df_unison,
        "LDAPS Train": df_ldaps,
        "GFS Train": df_gfs
    }
    
    for name, df in datasets.items():
        print(f"\n[{name}]")
        print(f"- Shape: {df.shape}")
        print(f"- Memory Usage: {df.memory_usage().sum() / 1024**2:.2f} MB")
        missing_ratio = df.isnull().mean() * 100
        cols_with_missing = missing_ratio[missing_ratio > 0]
        if len(cols_with_missing) > 0:
            print("- 결측치 비율 (%):")
            for col, ratio in cols_with_missing.items():
                print(f"  * {col}: {ratio:.4f}%")
        else:
            print("- 결측치 없음")
            
    return df_info, df_labels, df_vestas, df_unison, df_ldaps, df_gfs

# -------------------------------------------------------------
# [작업 2] 결측치 및 이상치 탐색
# -------------------------------------------------------------
def run_step2_anomaly_detection(df_vestas, df_unison, df_ldaps, df_gfs):
    print("\n" + "="*50)
    print("[STEP 2] 결측치 및 이상치 탐색")
    print("="*50)
    
    # 1. SCADA 터빈 비정상 작동 분석 (예: Vestas WTG01 기준)
    # 비정상 정의: 
    # (A) 풍속이 컷인(일반적으로 3~4 m/s) 이상인데 출력이 0 이하인 경우 (정지/고장 의심)
    # (B) 출력이 정격 용량(Vestas 3.6MW -> 3600kW)을 크게 초과하거나 음수인 경우
    # (C) 풍속이 거의 없는데(예: 0.5 m/s 이하) 출력이 발생하는 경우
    
    # Vestas 1호기 기준 시각화 및 이상치 식별
    wtg = "vestas_wtg01"
    ws_col = f"{wtg}_ws"
    power_col = f"{wtg}_power_kw10m"
    
    # 이상치 탐지 조건 적용
    cond_high_ws_low_power = (df_vestas[ws_col] >= 4.0) & (df_vestas[power_col] <= 0)
    cond_negative_power = df_vestas[power_col] < 0
    cond_over_capacity = df_vestas[power_col] > 3600 # 3.6MW 초과
    
    anomalies = df_vestas[cond_high_ws_low_power | cond_negative_power | cond_over_capacity]
    print(f"\n>>> SCADA Vestas WTG01 이상 작동 검출 결과:")
    print(f"- 전체 데이터 행 수: {len(df_vestas)}")
    print(f"- 이상 작동 의심 행 수: {len(anomalies)} ({len(anomalies)/len(df_vestas)*100:.2f}%)")
    print(f"  * 풍속 >= 4m/s & 출력 <= 0 (고장 의심): {cond_high_ws_low_power.sum()}건")
    print(f"  * 음수 출력 (대기전력 소모): {cond_negative_power.sum()}건")
    print(f"  * 정격 용량 초과: {cond_over_capacity.sum()}건")

    # 2. 기상 예보 데이터 극단값 탐색 (Boxplot IQR 기반)
    # LDAPS 지상 10m 풍속 u, v 성분을 활용한 합성 풍속 계산
    df_ldaps['ws_10m'] = np.sqrt(df_ldaps['heightAboveGround_10_10u']**2 + df_ldaps['heightAboveGround_10_10v']**2)
    
    # IQR 기법을 이용한 극단치 임계값 계산
    q1 = df_ldaps['ws_10m'].quantile(0.25)
    q3 = df_ldaps['ws_10m'].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    lower_bound = q1 - 1.5 * iqr
    
    outliers = df_ldaps[(df_ldaps['ws_10m'] > upper_bound) | (df_ldaps['ws_10m'] < lower_bound)]
    print(f"\n>>> LDAPS 합성 풍속(10m) IQR 기준 이상치 검출:")
    print(f"- 정상 범위: {lower_bound:.2f} m/s ~ {upper_bound:.2f} m/s")
    print(f"- 이상치 행 수: {len(outliers)} ({len(outliers)/len(df_ldaps)*100:.2f}%)")

    # 3. 시각화 (파일로 저장)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Scatter plot: Power Curve & Anomalies
    sns.scatterplot(data=df_vestas, x=ws_col, y=power_col, alpha=0.3, ax=axes[0], color='gray', label='Normal')
    sns.scatterplot(data=anomalies, x=ws_col, y=power_col, color='red', alpha=0.8, ax=axes[0], label='Anomaly')
    axes[0].set_title("Vestas WTG01 SCADA Power Curve & Anomaly Detection")
    axes[0].set_xlabel("Wind Speed (m/s)")
    axes[0].set_ylabel("Power (kW)")
    axes[0].grid(True)
    
    # Boxplot: Wind Speed Outliers
    sns.boxplot(data=df_ldaps, y='ws_10m', ax=axes[1], color='skyblue')
    axes[1].set_title("LDAPS Wind Speed (10m) Distribution & Outliers")
    axes[1].set_ylabel("Wind Speed (m/s)")
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig("step2_anomalies.png", dpi=150)
    print(">>> [시각화 완료] 'step2_anomalies.png' 파일이 저장되었습니다.")
    plt.close()

# -------------------------------------------------------------
# [작업 3] 분포 분석
# -------------------------------------------------------------
def run_step3_distribution_analysis(df_vestas, df_labels):
    print("\n" + "="*50)
    print("[STEP 3] 분포 분석 (주요 기상 변수 & 터빈 발전량)")
    print("="*50)
    
    # 주요 기상 변수(풍속, 풍향)와 발전량 분포 파악
    # Vestas WTG01 풍속 및 풍향 분포 추출
    ws = df_vestas['vestas_wtg01_ws'].dropna()
    wd = df_vestas['vestas_wtg01_wd'].dropna()
    power = df_vestas['vestas_wtg01_power_kw10m'].dropna()
    
    # 통계 요약
    print("\n>>> Vestas WTG01 주요 변수 기술 통계:")
    print(df_vestas[['vestas_wtg01_ws', 'vestas_wtg01_wd', 'vestas_wtg01_power_kw10m']].describe())
    
    # 시각화 (Histogram, Boxplot, Wind Rose(대체로 풍향 히스토그램))
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 풍속 분포 (Histogram + KDE)
    sns.histplot(ws, bins=50, kde=True, ax=axes[0, 0], color='teal')
    axes[0, 0].set_title("Wind Speed Distribution (Vestas WTG01)")
    axes[0, 0].set_xlabel("Wind Speed (m/s)")
    
    # 풍향 분포 (Histogram)
    sns.histplot(wd, bins=36, kde=False, ax=axes[0, 1], color='coral')
    axes[0, 1].set_title("Wind Direction Distribution (Vestas WTG01)")
    axes[0, 1].set_xlabel("Wind Angle (Degree)")
    
    # 발전량 분포
    sns.histplot(power, bins=50, kde=True, ax=axes[1, 0], color='purple')
    axes[1, 0].set_title("Power Output Distribution (Vestas WTG01)")
    axes[1, 0].set_xlabel("Power (kW)")
    
    # KPX 그룹별 발전량 분포 비교 (Boxplot)
    df_labels_melted = df_labels.melt(id_vars=['kst_dtm'], value_vars=['kpx_group_1', 'kpx_group_2', 'kpx_group_3'],
                                      var_name='KPX_Group', value_name='Generation_kWh')
    sns.boxplot(data=df_labels_melted, x='KPX_Group', y='Generation_kWh', ax=axes[1, 1], palette='Set2')
    axes[1, 1].set_title("KPX Group-wise Generation (kWh) Distribution")
    axes[1, 1].set_ylabel("Generation (kWh)")
    
    plt.tight_layout()
    plt.savefig("step3_distributions.png", dpi=150)
    print(">>> [시각화 완료] 'step3_distributions.png' 파일이 저장되었습니다.")
    plt.close()

# -------------------------------------------------------------
# [작업 4] 상관관계 및 오차 분석
# -------------------------------------------------------------
def run_step4_correlation_analysis(df_labels, df_vestas, df_ldaps, df_gfs):
    print("\n" + "="*50)
    print("[STEP 4] 상관관계 및 오차 분석")
    print("="*50)
    
    # 예보 데이터(LDAPS, GFS)와 실측 데이터(SCADA, KPX)의 시간 단위를 맞추기 위해 Resampling 진행
    # SCADA는 10분 단위이므로 1시간 단위 평균으로 축소
    print(">>> SCADA 데이터 1시간 평균값으로 리샘플링 진행 중...")
    df_vestas_hourly = df_vestas.set_index('kst_dtm').resample('1h').mean().reset_index()
    
    # LDAPS, GFS 예보는 격자(grid_id)별로 데이터가 있으므로, 격자별 평균 풍속 계산 후 매칭
    # U, V 성분을 통한 예보 풍속 계산
    df_ldaps['ldaps_ws'] = np.sqrt(df_ldaps['heightAboveGround_10_10u']**2 + df_ldaps['heightAboveGround_10_10v']**2)
    df_gfs['gfs_ws'] = np.sqrt(df_gfs['heightAboveGround_10_10u']**2 + df_gfs['heightAboveGround_10_10v']**2)
    
    df_ldaps_hourly = df_ldaps.groupby('forecast_kst_dtm')['ldaps_ws'].mean().reset_index().rename(columns={'forecast_kst_dtm': 'kst_dtm'})
    df_gfs_hourly = df_gfs.groupby('forecast_kst_dtm')['gfs_ws'].mean().reset_index().rename(columns={'forecast_kst_dtm': 'kst_dtm'})
    
    # 데이터 병합 (기준: kst_dtm)
    # Vestas WTG01의 실측 풍속, 발전량 선택
    df_vestas_sub = df_vestas_hourly[['kst_dtm', 'vestas_wtg01_ws', 'vestas_wtg01_power_kw10m']].rename(
        columns={'vestas_wtg01_ws': 'scada_ws', 'vestas_wtg01_power_kw10m': 'scada_power'}
    )
    
    df_merged = df_labels[['kst_dtm', 'kpx_group_1']].merge(df_vestas_sub, on='kst_dtm', how='inner')
    df_merged = df_merged.merge(df_ldaps_hourly, on='kst_dtm', how='inner')
    df_merged = df_merged.merge(df_gfs_hourly, on='kst_dtm', how='inner')
    
    # 1. 피어슨 상관계수 도출 및 히트맵 시각화
    corr_matrix = df_merged[['kpx_group_1', 'scada_ws', 'scada_power', 'ldaps_ws', 'gfs_ws']].corr(method='pearson')
    print("\n>>> 피어슨 상관계수 행렬:")
    print(corr_matrix)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".3f", linewidths=0.5)
    plt.title("Correlation Heatmap: Forecasts, SCADA, and KPX Generation")
    plt.tight_layout()
    plt.savefig("step4_correlation.png", dpi=150)
    print(">>> [시각화 완료] 'step4_correlation.png' 파일이 저장되었습니다.")
    plt.close()
    
    # 2. 예보 풍속 vs 실측 풍속 오차 양상 분석
    # LDAPS 예보 오차
    df_merged['ldaps_err'] = df_merged['ldaps_ws'] - df_merged['scada_ws']
    ldaps_mae = df_merged['ldaps_err'].abs().mean()
    ldaps_rmse = np.sqrt((df_merged['ldaps_err']**2).mean())
    ldaps_bias = df_merged['ldaps_err'].mean()
    
    # GFS 예보 오차
    df_merged['gfs_err'] = df_merged['gfs_ws'] - df_merged['scada_ws']
    gfs_mae = df_merged['gfs_err'].abs().mean()
    gfs_rmse = np.sqrt((df_merged['gfs_err']**2).mean())
    gfs_bias = df_merged['gfs_err'].mean()
    
    print("\n>>> 예보 모델별 풍속 예측 오차 지표 (vs SCADA 실측):")
    print(f"- LDAPS: MAE={ldaps_mae:.3f} m/s | RMSE={ldaps_rmse:.3f} m/s | Bias={ldaps_bias:.3f} m/s")
    print(f"- GFS:   MAE={gfs_mae:.3f} m/s | RMSE={gfs_rmse:.3f} m/s | Bias={gfs_bias:.3f} m/s")
    
    # 오차 분포 시각화
    plt.figure(figsize=(12, 6))
    sns.kdeplot(df_merged['ldaps_err'].dropna(), label=f'LDAPS Error (MAE: {ldaps_mae:.2f})', fill=True, alpha=0.3, color='blue')
    sns.kdeplot(df_merged['gfs_err'].dropna(), label=f'GFS Error (MAE: {gfs_mae:.2f})', fill=True, alpha=0.3, color='orange')
    plt.axvline(0, color='red', linestyle='--', alpha=0.7)
    plt.title("Error Distribution: Weather Forecast WS - SCADA Real WS")
    plt.xlabel("Wind Speed Error (m/s)")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("step4_forecast_errors.png", dpi=150)
    print(">>> [시각화 완료] 'step4_forecast_errors.png' 파일이 저장되었습니다.")
    plt.close()

# -------------------------------------------------------------
# [작업 5] 시계열 패턴 분석
# -------------------------------------------------------------
def run_step5_timeseries_analysis(df_labels):
    print("\n" + "="*50)
    print("[STEP 5] 시계열 패턴 분석")
    print("="*50)
    
    df = df_labels.copy()
    
    # 시계열 변수 파싱
    df['year'] = df['kst_dtm'].dt.year
    df['month'] = df['kst_dtm'].dt.month
    df['day'] = df['kst_dtm'].dt.day
    df['hour'] = df['kst_dtm'].dt.hour
    
    # 계절 변수 매핑 (봄: 3-5, 여름: 6-8, 가을: 9-11, 겨울: 12-2)
    def get_season(month):
        if month in [3, 4, 5]: return 'Spring'
        elif month in [6, 7, 8]: return 'Summer'
        elif month in [9, 10, 11]: return 'Autumn'
        else: return 'Winter'
    df['season'] = df['month'].apply(get_season)
    
    # 1. 일간 발전량 추세 (2024년 1월 기준 744시간 / 연간 8760시간)
    # 2024년 데이터 필터링
    df_2024 = df[df['year'] == 2024].sort_values('kst_dtm').reset_index(drop=True)
    
    fig, axes = plt.subplots(3, 1, figsize=(16, 15))
    
    # 연간 전체 발전량 시계열 (7일 이동평균 포함)
    axes[0].plot(df_2024['kst_dtm'], df_2024['kpx_group_1'], alpha=0.3, color='gray', label='Hourly Generation')
    axes[0].plot(df_2024['kst_dtm'], df_2024['kpx_group_1'].rolling(24*7).mean(), color='blue', linewidth=2, label='7-Day Rolling Mean')
    axes[0].set_title("2024 Annual KPX Group 1 Generation Trend")
    axes[0].set_ylabel("Generation (kWh)")
    axes[0].legend()
    axes[0].grid(True)
    
    # 월별 평균 발전량 추세 (Boxplot)
    sns.boxplot(data=df_2024, x='month', y='kpx_group_1', ax=axes[1], palette='viridis')
    axes[1].set_title("Monthly KPX Group 1 Generation (2024)")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Generation (kWh)")
    axes[1].grid(True)
    
    # 일주기(Diurnal) 발전량 패턴: 시간별 평균 발전량 (계절별 구분)
    diurnal_pattern = df_2024.groupby(['season', 'hour'])['kpx_group_1'].mean().reset_index()
    sns.lineplot(data=diurnal_pattern, x='hour', y='kpx_group_1', hue='season', marker='o', ax=axes[2], palette='Set1')
    axes[2].set_title("Diurnal Generation Pattern by Season (2024)")
    axes[2].set_xlabel("Hour of Day")
    axes[2].set_ylabel("Average Generation (kWh)")
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig("step5_timeseries_trends.png", dpi=150)
    print(">>> [시각화 완료] 'step5_timeseries_trends.png' 파일이 저장되었습니다.")
    plt.close()

# -------------------------------------------------------------
# 메인 실행 흐름
# -------------------------------------------------------------
if __name__ == "__main__":
    print("Starting Wind Power EDA pipeline...")
    
    # 1. 데이터 로딩 및 최적화
    df_info, df_labels, df_vestas, df_unison, df_ldaps, df_gfs = run_step1_loading_and_inspection()
    
    # 2. 결측치 및 이상치 탐색
    run_step2_anomaly_detection(df_vestas, df_unison, df_ldaps, df_gfs)
    
    # 3. 분포 분석
    run_step3_distribution_analysis(df_vestas, df_labels)
    
    # 4. 상관관계 및 오차 분석
    run_step4_correlation_analysis(df_labels, df_vestas, df_ldaps, df_gfs)
    
    # 5. 시계열 패턴 분석
    run_step5_timeseries_analysis(df_labels)
    
    print("\nEDA pipeline execution completed successfully!")
