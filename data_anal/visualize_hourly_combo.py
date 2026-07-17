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

CG1_DIR = os.path.join(BASE_OUT_DIR, "combo_g1_plots")
CG2_DIR = os.path.join(BASE_OUT_DIR, "combo_g2_plots")
CG3_DIR = os.path.join(BASE_OUT_DIR, "combo_g3_plots")

for d in [CG1_DIR, CG2_DIR, CG3_DIR]:
    os.makedirs(d, exist_ok=True)

# -------------------------------------------------------------
# 월별 이중축 콤보 그래프(풍속 선 + 발전량 점) 드로잉 타스크
# -------------------------------------------------------------
def draw_combo_month(args):
    year, month, df_month = args
    print(f"[ComboPlot] Rendering {year}-{month:02d}...")
    
    if df_month.empty:
        return

    groups_info = [
        ('kpx_group_1', CG1_DIR, 'red', 'KPX Group 1 (Vestas 1-6)'),
        ('kpx_group_2', CG2_DIR, 'crimson', 'KPX Group 2 (Vestas 7-12)'),
        ('kpx_group_3', CG3_DIR, 'green', 'KPX Group 3 (Unison 1-5)')
    ]
    
    for target_col, out_dir, pt_color, title_name in groups_info:
        # 유효 데이터 체크 (특히 Group 3 2022년 결측 대비)
        df_sub = df_month[['kst_dtm', 'ldaps_ws', target_col]].dropna()
        if df_sub.empty:
            continue
            
        fig, ax1 = plt.subplots(figsize=(14, 6))
        
        # 1. 좌측 Y축: 실제 발전량 (점 플롯)
        ax1.scatter(df_sub['kst_dtm'], df_sub[target_col], 
                    color=pt_color, alpha=0.6, s=15, label='Actual Gen (kWh)', edgecolors='none')
        ax1.set_xlabel('Time (kst_dtm)', fontsize=10)
        ax1.set_ylabel('Actual Generation (kWh)', color=pt_color, fontsize=11, fontweight='bold')
        ax1.tick_params(axis='y', labelcolor=pt_color)
        
        limit = 21600 if '1' in target_col or '2' in target_col else 21000
        ax1.set_ylim(-500, limit + 1000)
        ax1.axhline(y=limit, color='gray', linestyle='--', linewidth=0.8, alpha=0.7, label=f'Max Cap ({limit} kWh)')
        
        # 2. 우측 Y축: 예보 풍속 (선 플롯)
        ax2 = ax1.twinx()
        ax2.plot(df_sub['kst_dtm'], df_sub['ldaps_ws'], 
                 color='blue', alpha=0.7, linewidth=1.5, label='LDAPS Forecast WS (m/s)')
        ax2.set_ylabel('Forecast Wind Speed (m/s)', color='blue', fontsize=11, fontweight='bold')
        ax2.tick_params(axis='y', labelcolor='blue')
        ax2.set_ylim(0, 20) # 일반적인 풍속 범위
        
        # 범례 합치기
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.9)
        
        plt.title(f"{title_name} Forecast Wind Speed vs Generation Combo: {year}-{month:02d}", fontsize=13, fontweight='bold')
        ax1.grid(True, which='both', linestyle='--', alpha=0.3)
        
        # X축 가독성 향상
        fig.autofmt_xdate()
        plt.tight_layout()
        
        out_path = os.path.join(out_dir, f"combo_{target_col}_{year}_{month:02d}.png")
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
    
    # Ryzen 7800X3D 활용 병렬 렌더링
    pool_size = 10
    print(f"Starting parallel combo rendering using pool size of {pool_size}...")
    
    with Pool(pool_size) as pool:
        pool.map(draw_combo_month, tasks)
        
    print("All monthly combo plots generated successfully!")

if __name__ == "__main__":
    main()
