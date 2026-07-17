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

G1_DIR = os.path.join(BASE_OUT_DIR, "group_1_plots")
G2_DIR = os.path.join(BASE_OUT_DIR, "group_2_plots")
G3_DIR = os.path.join(BASE_OUT_DIR, "group_3_plots")

for d in [G1_DIR, G2_DIR, G3_DIR]:
    os.makedirs(d, exist_ok=True)

# -------------------------------------------------------------
# 월별 예보 풍속 vs 발전량 파워 커브 산점도 드로잉 타스크
# -------------------------------------------------------------
def draw_power_curve_month(args):
    year, month, df_month = args
    print(f"[PowerCurve] Rendering {year}-{month:02d}...")
    
    if df_month.empty:
        return

    groups_info = [
        ('kpx_group_1', G1_DIR, 'red', 'KPX Group 1 (Vestas 1-6)'),
        ('kpx_group_2', G2_DIR, 'blue', 'KPX Group 2 (Vestas 7-12)'),
        ('kpx_group_3', G3_DIR, 'green', 'KPX Group 3 (Unison 1-5)')
    ]
    
    for target_col, out_dir, color, title_name in groups_info:
        # group_3의 경우 2022년 전반이 결측이므로 유효 데이터 개수를 체크
        df_sub = df_month[['ldaps_ws', target_col]].dropna()
        if df_sub.empty:
            continue
            
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=df_sub, x='ldaps_ws', y=target_col, 
                        alpha=0.6, s=15, color=color, edgecolor=None)
        
        plt.title(f"{title_name} Power Curve: {year}-{month:02d}", fontsize=12, fontweight='bold')
        plt.xlabel("LDAPS Forecast Wind Speed (m/s, Grid Mean)", fontsize=10)
        plt.ylabel("Actual Generation (kWh)", fontsize=10)
        plt.grid(True, linestyle='--', alpha=0.4)
        
        # 발전량별 설비용량 상한 가이드라인 (Group 1, 2: 21,600 kWh / Group 3: 21,000 kWh)
        limit = 21600 if '1' in target_col or '2' in target_col else 21000
        plt.axhline(y=limit, color='gray', linestyle='--', linewidth=1.0, label=f"Max Capacity ({limit} kWh)")
        plt.legend(loc='upper left')
        
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"curve_{target_col}_{year}_{month:02d}.png")
        plt.savefig(out_path, dpi=120)
        plt.close()
        
    gc.collect()

# -------------------------------------------------------------
# 메인 제어 흐름
# -------------------------------------------------------------
def main():
    # 1. 예보 데이터 로드 및 1시간 단위 격자 평균 풍속 계산
    print("Loading and preparing LDAPS forecast dataset...")
    df_ldaps = pd.read_csv(os.path.join(TRAIN_DIR, "ldaps_train.csv"))
    df_ldaps['kst_dtm'] = pd.to_datetime(df_ldaps['forecast_kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    # 합성 풍속
    df_ldaps['ws'] = np.sqrt(df_ldaps['heightAboveGround_10_10u']**2 + df_ldaps['heightAboveGround_10_10v']**2)
    # 격자 평균 풍속 산출
    df_ldaps_hourly = df_ldaps.groupby('kst_dtm')['ws'].mean().reset_index().rename(columns={'ws': 'ldaps_ws'})
    del df_ldaps
    gc.collect()
    
    # 2. Labels 실제 발전량 로드
    print("Loading actual power labels...")
    df_labels = pd.read_csv(os.path.join(TRAIN_DIR, "train_labels.csv"))
    df_labels['kst_dtm'] = pd.to_datetime(df_labels['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    # 3. 조인(Join) 수행
    print("Merging forecast and labels...")
    df_merged = pd.merge(df_labels, df_ldaps_hourly, on='kst_dtm', how='inner')
    df_merged['year'] = df_merged['kst_dtm'].dt.year
    df_merged['month'] = df_merged['kst_dtm'].dt.month
    
    tasks = []
    for (year, month), group in df_merged.groupby(['year', 'month']):
        tasks.append((year, month, group.copy()))
        
    del df_labels, df_ldaps_hourly, df_merged
    gc.collect()
    
    # Ryzen 7800X3D를 위한 병렬 연산 가동
    pool_size = 10
    print(f"Starting parallel curve rendering using pool size of {pool_size}...")
    
    with Pool(pool_size) as pool:
        pool.map(draw_power_curve_month, tasks)
        
    print("All power curve monthly plots generated successfully!")

if __name__ == "__main__":
    main()
