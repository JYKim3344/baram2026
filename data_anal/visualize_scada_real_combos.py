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

# 폴더 설정
ROOT_DIR = os.path.join(BASE_OUT_DIR, "combo_forecast_plots")
REAL_ROOT = os.path.join(ROOT_DIR, "scada_real")

REAL_G1 = os.path.join(REAL_ROOT, "group_1")
REAL_G2 = os.path.join(REAL_ROOT, "group_2")
REAL_G3 = os.path.join(REAL_ROOT, "group_3")

for d in [REAL_G1, REAL_G2, REAL_G3]:
    os.makedirs(d, exist_ok=True)

# -------------------------------------------------------------
# 월별 실측 바람 이중축 콤보 그래프 그리기 태스크
# -------------------------------------------------------------
def draw_real_combo_month(args):
    year, month, df_month = args
    print(f"[RealCombo] Rendering {year}-{month:02d}...")
    
    if df_month.empty:
        return

    groups_info = [
        ('kpx_group_1', REAL_G1, 'red', 'vestas_ws_mean', 'KPX Group 1 (Vestas 1-6)'),
        ('kpx_group_2', REAL_G2, 'crimson', 'vestas_ws_mean', 'KPX Group 2 (Vestas 7-12)'),
        ('kpx_group_3', REAL_G3, 'green', 'unison_ws_mean', 'KPX Group 3 (Unison 1-5)')
    ]
    
    for target_col, target_dir, pt_color, ws_col, title_name in groups_info:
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
        
        # 2. 우측 Y축: 현장 실측 풍속 (선)
        ax2 = ax1.twinx()
        ax2.plot(df_sub['kst_dtm'], df_sub[ws_col], 
                 color='forestgreen' if 'unison' in ws_col else 'blueviolet', 
                 alpha=0.7, linewidth=1.5, label='SCADA Real WS (m/s)')
        ax2.set_ylabel('Real Wind Speed (m/s)', color='black', fontsize=11, fontweight='bold')
        ax2.tick_params(axis='y', labelcolor='black')
        ax2.set_ylim(0, 25) # 실측 풍속 범위는 최대 25m/s 수준까지 확장
        
        # 범례 병합
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.9)
        
        plt.title(f"[REAL WS] {title_name} Real WS vs Gen: {year}-{month:02d}", fontsize=13, fontweight='bold')
        ax1.grid(True, which='both', linestyle='--', alpha=0.3)
        
        fig.autofmt_xdate()
        plt.tight_layout()
        
        out_path = os.path.join(target_dir, f"combo_real_{target_col}_{year}_{month:02d}.png")
        plt.savefig(out_path, dpi=120)
        plt.close()
        
    gc.collect()

# -------------------------------------------------------------
# 메인 제어 흐름
# -------------------------------------------------------------
def main():
    # 1. VESTAS SCADA 실제 측정 풍속 평균 계산
    print("Preparing VESTAS SCADA real wind speed dataset...")
    df_vestas = pd.read_csv(os.path.join(TRAIN_DIR, "scada_vestas_train.csv"))
    df_vestas['kst_dtm'] = pd.to_datetime(df_vestas['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    ws_cols_vestas = [f"vestas_wtg{i:02d}_ws" for i in range(1, 13)]
    # 터빈별 실측 풍속 평균 산출
    df_vestas['vestas_ws_mean'] = df_vestas[ws_cols_vestas].mean(axis=1)
    
    # 10분 단위를 1시간 단위 평균값으로 Resampling
    df_vestas_hourly = df_vestas.set_index('kst_dtm')['vestas_ws_mean'].resample('1h').mean().reset_index()
    del df_vestas
    gc.collect()

    # 2. UNISON SCADA 실제 측정 풍속 평균 계산
    print("Preparing UNISON SCADA real wind speed dataset...")
    df_unison = pd.read_csv(os.path.join(TRAIN_DIR, "scada_unison_train.csv"))
    df_unison['kst_dtm'] = pd.to_datetime(df_unison['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    ws_cols_unison = [f"unison_wtg{i:02d}_ws" for i in range(1, 6)]
    # 결측이 다소 섞여있으므로 skipna=True 상태에서 평균 산출
    df_unison['unison_ws_mean'] = df_unison[ws_cols_unison].mean(axis=1, skipna=True)
    
    df_unison_hourly = df_unison.set_index('kst_dtm')['unison_ws_mean'].resample('1h').mean().reset_index()
    del df_unison
    gc.collect()
    
    # 3. Labels 실제 발전량 로드
    print("Loading actual power labels...")
    df_labels = pd.read_csv(os.path.join(TRAIN_DIR, "train_labels.csv"))
    df_labels['kst_dtm'] = pd.to_datetime(df_labels['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    # 4. 데이터 병합
    print("Merging real weather and generation labels...")
    df_merged = pd.merge(df_labels, df_vestas_hourly, on='kst_dtm', how='inner')
    df_merged = pd.merge(df_merged, df_unison_hourly, on='kst_dtm', how='inner')
    df_merged['year'] = df_merged['kst_dtm'].dt.year
    df_merged['month'] = df_merged['kst_dtm'].dt.month
    
    tasks = []
    for (year, month), group in df_merged.groupby(['year', 'month']):
        tasks.append((year, month, group.copy()))
        
    del df_labels, df_vestas_hourly, df_unison_hourly, df_merged
    gc.collect()
    
    # 병렬 드로잉 가동
    pool_size = 10
    print(f"Starting parallel real weather combo rendering using pool size of {pool_size}...")
    
    with Pool(pool_size) as pool:
        pool.map(draw_real_combo_month, tasks)
        
    print("All SCADA real weather combo plots generated successfully!")

if __name__ == "__main__":
    main()
