import os
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from multiprocessing import Pool

# 경로 설정
DATA_DIR = "/home/applemango/workspace/baram2026/open_origin"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
BASE_OUT_DIR = "/home/applemango/workspace/baram2026/data_anal"

LDAPS_OUT_DIR = os.path.join(BASE_OUT_DIR, "ldaps_plots")
GFS_OUT_DIR = os.path.join(BASE_OUT_DIR, "gfs_plots")

for d in [LDAPS_OUT_DIR, GFS_OUT_DIR]:
    os.makedirs(d, exist_ok=True)

# -------------------------------------------------------------
# 1. LDAPS 예보 풍속 월별 산점도 그리기
# -------------------------------------------------------------
def draw_ldaps_month(args):
    year, month, df_month = args
    print(f"[LDAPS] Processing {year}-{month:02d}...")
    
    if df_month.empty:
        return
        
    plt.figure(figsize=(12, 5))
    # 16개 격자가 골고루 흩어져 있으므로, grid_id에 맞춰 색상을 입혀 시각화
    sns.scatterplot(data=df_month, x='forecast_kst_dtm', y='ldaps_ws', hue='grid_id', 
                    alpha=0.4, s=5, palette='tab20', edgecolor=None)
    
    plt.title(f"LDAPS Forecast Wind Speed: {year}-{month:02d}", fontsize=12, fontweight='bold')
    plt.xlabel("Forecast Time", fontsize=10)
    plt.ylabel("Wind Speed (m/s)", fontsize=10)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title="Grid ID", fontsize=8)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    
    out_path = os.path.join(LDAPS_OUT_DIR, f"ldaps_{year}_{month:02d}.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    
    gc.collect()

# -------------------------------------------------------------
# 2. GFS 예보 풍속 월별 산점도 그리기
# -------------------------------------------------------------
def draw_gfs_month(args):
    year, month, df_month = args
    print(f"[GFS] Processing {year}-{month:02d}...")
    
    if df_month.empty:
        return
        
    plt.figure(figsize=(12, 5))
    # 9개 격자별로 색상 구분
    sns.scatterplot(data=df_month, x='forecast_kst_dtm', y='gfs_ws', hue='grid_id', 
                    alpha=0.4, s=6, palette='Set1', edgecolor=None)
    
    plt.title(f"GFS Forecast Wind Speed: {year}-{month:02d}", fontsize=12, fontweight='bold')
    plt.xlabel("Forecast Time", fontsize=10)
    plt.ylabel("Wind Speed (m/s)", fontsize=10)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title="Grid ID", fontsize=8)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    
    out_path = os.path.join(GFS_OUT_DIR, f"gfs_{year}_{month:02d}.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    
    gc.collect()

# -------------------------------------------------------------
# 메인 제어 흐름
# -------------------------------------------------------------
def main():
    # 1. LDAPS 예보 데이터 로드 및 가공
    print("Preparing ldaps_train.csv...")
    df_ldaps = pd.read_csv(os.path.join(TRAIN_DIR, "ldaps_train.csv"))
    df_ldaps['forecast_kst_dtm'] = pd.to_datetime(df_ldaps['forecast_kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    # 10m U, V 성분을 벡터 합성하여 풍속 변수 생성
    df_ldaps['ldaps_ws'] = np.sqrt(df_ldaps['heightAboveGround_10_10u']**2 + df_ldaps['heightAboveGround_10_10v']**2)
    df_ldaps['year'] = df_ldaps['forecast_kst_dtm'].dt.year
    df_ldaps['month'] = df_ldaps['forecast_kst_dtm'].dt.month
    
    ldaps_tasks = []
    for (year, month), group in df_ldaps.groupby(['year', 'month']):
        ldaps_tasks.append((year, month, group.copy()))
    del df_ldaps
    gc.collect()

    # 2. GFS 예보 데이터 로드 및 가공
    print("Preparing gfs_train.csv...")
    df_gfs = pd.read_csv(os.path.join(TRAIN_DIR, "gfs_train.csv"))
    df_gfs['forecast_kst_dtm'] = pd.to_datetime(df_gfs['forecast_kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    # 10m U, V 성분을 벡터 합성하여 풍속 변수 생성
    df_gfs['gfs_ws'] = np.sqrt(df_gfs['heightAboveGround_10_10u']**2 + df_gfs['heightAboveGround_10_10v']**2)
    df_gfs['year'] = df_gfs['forecast_kst_dtm'].dt.year
    df_gfs['month'] = df_gfs['forecast_kst_dtm'].dt.month
    
    gfs_tasks = []
    for (year, month), group in df_gfs.groupby(['year', 'month']):
        gfs_tasks.append((year, month, group.copy()))
    del df_gfs
    gc.collect()

    # 8코어 Ryzen 7800X3D 활용 병렬 렌더링 (Pool size 10)
    pool_size = 10
    print(f"Starting parallel rendering using pool size of {pool_size}...")
    
    with Pool(pool_size) as pool:
        pool.map(draw_ldaps_month, ldaps_tasks)
        pool.map(draw_gfs_month, gfs_tasks)
        
    print("All forecast monthly plots generated successfully!")

if __name__ == "__main__":
    main()
