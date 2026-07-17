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

# 폴더 트리 정의
ROOT_DIR = os.path.join(BASE_OUT_DIR, "combo_forecast_plots")

LDAPS_ROOT = os.path.join(ROOT_DIR, "ldaps")
GFS_ROOT = os.path.join(ROOT_DIR, "gfs")

LDAPS_G1 = os.path.join(LDAPS_ROOT, "group_1")
LDAPS_G2 = os.path.join(LDAPS_ROOT, "group_2")
LDAPS_G3 = os.path.join(LDAPS_ROOT, "group_3")

GFS_G1 = os.path.join(GFS_ROOT, "group_1")
GFS_G2 = os.path.join(GFS_ROOT, "group_2")
GFS_G3 = os.path.join(GFS_ROOT, "group_3")

# 폴더 생성
for d in [LDAPS_G1, LDAPS_G2, LDAPS_G3, GFS_G1, GFS_G2, GFS_G3]:
    os.makedirs(d, exist_ok=True)

# -------------------------------------------------------------
# 이중축 콤보 그래프(선 + 점) 드로잉 타스크 (공통 함수)
# -------------------------------------------------------------
def draw_combo_forecast(args):
    model_name, year, month, df_month = args
    print(f"[{model_name.upper()}] Rendering {year}-{month:02d}...")
    
    if df_month.empty:
        return

    # 모델 종류에 따른 출력 폴더 및 축 색상/제목 매핑
    if model_name == 'ldaps':
        out_roots = [LDAPS_G1, LDAPS_G2, LDAPS_G3]
        ws_col = 'ldaps_ws'
        line_color = 'blue'
        ws_label = 'LDAPS Forecast WS (m/s)'
    else:
        out_roots = [GFS_G1, GFS_G2, GFS_G3]
        ws_col = 'gfs_ws'
        line_color = 'darkorange'
        ws_label = 'GFS Forecast WS (m/s)'

    groups_info = [
        ('kpx_group_1', out_roots[0], 'red', 'KPX Group 1 (Vestas 1-6)'),
        ('kpx_group_2', out_roots[1], 'crimson', 'KPX Group 2 (Vestas 7-12)'),
        ('kpx_group_3', out_roots[2], 'green', 'KPX Group 3 (Unison 1-5)')
    ]
    
    for target_col, target_dir, pt_color, title_name in groups_info:
        df_sub = df_month[['kst_dtm', ws_col, target_col]].dropna()
        if df_sub.empty:
            continue
            
        fig, ax1 = plt.subplots(figsize=(14, 6))
        
        # 1. 좌측 Y축: 실제 발전량 (점)
        ax1.scatter(df_sub['kst_dtm'], df_sub[target_col], 
                    color=pt_color, alpha=0.6, s=15, label='Actual Gen (kWh)', edgecolors='none')
        ax1.set_xlabel('Time (kst_dtm)', fontsize=10)
        ax1.set_ylabel('Actual Generation (kWh)', color=pt_color, fontsize=11, fontweight='bold')
        ax1.tick_params(axis='y', labelcolor=pt_color)
        
        limit = 21600 if '1' in target_col or '2' in target_col else 21000
        ax1.set_ylim(-500, limit + 1000)
        ax1.axhline(y=limit, color='gray', linestyle='--', linewidth=0.8, alpha=0.7, label=f'Max Cap ({limit} kWh)')
        
        # 2. 우측 Y축: 예보 풍속 (선)
        ax2 = ax1.twinx()
        ax2.plot(df_sub['kst_dtm'], df_sub[ws_col], 
                 color=line_color, alpha=0.7, linewidth=1.5, label=ws_label)
        ax2.set_ylabel('Forecast Wind Speed (m/s)', color=line_color, fontsize=11, fontweight='bold')
        ax2.tick_params(axis='y', labelcolor=line_color)
        ax2.set_ylim(0, 20)
        
        # 범례 병합
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.9)
        
        plt.title(f"[{model_name.upper()}] {title_name} WS vs Gen: {year}-{month:02d}", fontsize=13, fontweight='bold')
        ax1.grid(True, which='both', linestyle='--', alpha=0.3)
        
        fig.autofmt_xdate()
        plt.tight_layout()
        
        out_path = os.path.join(target_dir, f"combo_{model_name}_{target_col}_{year}_{month:02d}.png")
        plt.savefig(out_path, dpi=120)
        plt.close()
        
    gc.collect()

# -------------------------------------------------------------
# 메인 제어 흐름
# -------------------------------------------------------------
def main():
    # 1. LDAPS 예보 풍속 가공
    print("Preparing LDAPS forecast dataset...")
    df_ldaps = pd.read_csv(os.path.join(TRAIN_DIR, "ldaps_train.csv"))
    df_ldaps['kst_dtm'] = pd.to_datetime(df_ldaps['forecast_kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    df_ldaps['ws'] = np.sqrt(df_ldaps['heightAboveGround_10_10u']**2 + df_ldaps['heightAboveGround_10_10v']**2)
    df_ldaps_hourly = df_ldaps.groupby('kst_dtm')['ws'].mean().reset_index().rename(columns={'ws': 'ldaps_ws'})
    del df_ldaps
    gc.collect()

    # 2. GFS 예보 풍속 가공
    print("Preparing GFS forecast dataset...")
    df_gfs = pd.read_csv(os.path.join(TRAIN_DIR, "gfs_train.csv"))
    df_gfs['kst_dtm'] = pd.to_datetime(df_gfs['forecast_kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    df_gfs['ws'] = np.sqrt(df_gfs['heightAboveGround_10_10u']**2 + df_gfs['heightAboveGround_10_10v']**2)
    df_gfs_hourly = df_gfs.groupby('kst_dtm')['ws'].mean().reset_index().rename(columns={'ws': 'gfs_ws'})
    del df_gfs
    gc.collect()
    
    # 3. Labels 실제 발전량 로드
    print("Loading actual power labels...")
    df_labels = pd.read_csv(os.path.join(TRAIN_DIR, "train_labels.csv"))
    df_labels['kst_dtm'] = pd.to_datetime(df_labels['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    # 4. 조인(Join) 및 연도/월 그룹화
    print("Merging datasets...")
    df_merged = pd.merge(df_labels, df_ldaps_hourly, on='kst_dtm', how='inner')
    df_merged = pd.merge(df_merged, df_gfs_hourly, on='kst_dtm', how='inner')
    df_merged['year'] = df_merged['kst_dtm'].dt.year
    df_merged['month'] = df_merged['kst_dtm'].dt.month
    
    tasks = []
    for (year, month), group in df_merged.groupby(['year', 'month']):
        # LDAPS 타스크 추가
        tasks.append(('ldaps', year, month, group.copy()))
        # GFS 타스크 추가
        tasks.append(('gfs', year, month, group.copy()))
        
    del df_labels, df_ldaps_hourly, df_gfs_hourly, df_merged
    gc.collect()
    
    # Ryzen 7800X3D 활용 병렬 렌더링
    pool_size = 10
    print(f"Starting parallel rendering for all models and groups using pool size of {pool_size}...")
    
    with Pool(pool_size) as pool:
        pool.map(draw_combo_forecast, tasks)
        
    print("All combined model-wise monthly plots generated successfully!")

if __name__ == "__main__":
    main()
