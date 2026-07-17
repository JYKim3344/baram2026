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
LABELS_DIR = os.path.join(BASE_OUT_DIR, "labels_plots")
VESTAS_DIR = os.path.join(BASE_OUT_DIR, "vestas_plots")
UNISON_DIR = os.path.join(BASE_OUT_DIR, "unison_plots")

for d in [LABELS_DIR, VESTAS_DIR, UNISON_DIR]:
    os.makedirs(d, exist_ok=True)

# 1. train_labels.csv 월별 산점도 그리기 (변함없음)
def draw_labels_month(args):
    year, month, df_month = args
    print(f"[Labels] Processing {year}-{month:02d}...")
    
    if df_month.empty:
        return
        
    df_melt = df_month.melt(id_vars=['kst_dtm'], value_vars=['kpx_group_1', 'kpx_group_2', 'kpx_group_3'],
                            var_name='KPX_Group', value_name='Generation_kWh')
    
    plt.figure(figsize=(12, 5))
    sns.scatterplot(data=df_melt, x='kst_dtm', y='Generation_kWh', hue='KPX_Group', 
                    alpha=0.6, s=10, palette='Set1', edgecolor=None)
    plt.title(f"KPX Labels: {year}-{month:02d} Scatter Plot", fontsize=12, fontweight='bold')
    plt.xlabel("Time", fontsize=10)
    plt.ylabel("Generation (kWh)", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    out_path = os.path.join(LABELS_DIR, f"labels_{year}_{month:02d}.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    
    del df_melt
    gc.collect()

# 2. scada_vestas_train.csv 월별 산점도 그리기 (필터링 제거 -> 원본 데이터 그대로)
def draw_vestas_month(args):
    year, month, df_month = args
    print(f"[Vestas Raw] Processing {year}-{month:02d}...")
    
    if df_month.empty:
        return
        
    selected_wtg = ["vestas_wtg01_power_kw10m", "vestas_wtg06_power_kw10m", "vestas_wtg12_power_kw10m"]
    df_melt = df_month.melt(id_vars=['kst_dtm'], value_vars=selected_wtg,
                            var_name='Turbine', value_name='Power_kW')
    
    plt.figure(figsize=(12, 5))
    sns.scatterplot(data=df_melt, x='kst_dtm', y='Power_kW', hue='Turbine', 
                    alpha=0.5, s=6, palette='tab10', edgecolor=None)
    
    # 원본 이상치의 무식한 스케일(10^7)을 그대로 담기 위해 대칭 로그를 쓰되, 한도 없음
    plt.yscale('symlog', linthresh=5000.0)
    plt.axhline(y=3600, color='red', linestyle='--', linewidth=1.2, label='Rated (3.6MW)')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    
    plt.title(f"VESTAS SCADA: {year}-{month:02d} (Raw Data, SymLog Scale)", fontsize=12, fontweight='bold')
    plt.xlabel("Time", fontsize=10)
    plt.ylabel("Power Output (kW)", fontsize=10)
    plt.legend(loc='upper right')
    plt.grid(True, which="both", linestyle='--', alpha=0.4)
    plt.tight_layout()
    
    out_path = os.path.join(VESTAS_DIR, f"vestas_{year}_{month:02d}.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    
    del df_melt
    gc.collect()

# 3. scada_unison_train.csv 월별 산점도 그리기 (필터링 제거 -> 원본 데이터 그대로)
def draw_unison_month(args):
    year, month, df_month = args
    print(f"[Unison Raw] Processing {year}-{month:02d}...")
    
    if df_month.empty:
        return
        
    selected_wtg = ["unison_wtg01_power_kw10m", "unison_wtg03_power_kw10m", "unison_wtg05_power_kw10m"]
    df_melt = df_month.melt(id_vars=['kst_dtm'], value_vars=selected_wtg,
                            var_name='Turbine', value_name='Power_kW')
    
    plt.figure(figsize=(12, 5))
    sns.scatterplot(data=df_melt, x='kst_dtm', y='Power_kW', hue='Turbine', 
                    alpha=0.5, s=6, palette='Set2', edgecolor=None)
    
    plt.yscale('symlog', linthresh=6000.0)
    plt.axhline(y=4200, color='red', linestyle='--', linewidth=1.2, label='Rated (4.2MW)')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    
    plt.title(f"UNISON SCADA: {year}-{month:02d} (Raw Data, SymLog Scale)", fontsize=12, fontweight='bold')
    plt.xlabel("Time", fontsize=10)
    plt.ylabel("Power Output (kW)", fontsize=10)
    plt.legend(loc='upper right')
    plt.grid(True, which="both", linestyle='--', alpha=0.4)
    plt.tight_layout()
    
    out_path = os.path.join(UNISON_DIR, f"unison_{year}_{month:02d}.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    
    del df_melt
    gc.collect()

def main():
    print("Preparing train_labels.csv...")
    df_labels = pd.read_csv(os.path.join(TRAIN_DIR, "train_labels.csv"))
    df_labels['kst_dtm'] = pd.to_datetime(df_labels['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    df_labels['year'] = df_labels['kst_dtm'].dt.year
    df_labels['month'] = df_labels['kst_dtm'].dt.month
    
    labels_tasks = []
    for (year, month), group in df_labels.groupby(['year', 'month']):
        labels_tasks.append((year, month, group.copy()))
    del df_labels
    gc.collect()
    
    print("Preparing scada_vestas_train.csv...")
    df_vestas = pd.read_csv(os.path.join(TRAIN_DIR, "scada_vestas_train.csv"))
    df_vestas['kst_dtm'] = pd.to_datetime(df_vestas['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    df_vestas['year'] = df_vestas['kst_dtm'].dt.year
    df_vestas['month'] = df_vestas['kst_dtm'].dt.month
    
    vestas_tasks = []
    for (year, month), group in df_vestas.groupby(['year', 'month']):
        vestas_tasks.append((year, month, group.copy()))
    del df_vestas
    gc.collect()
    
    print("Preparing scada_unison_train.csv...")
    df_unison = pd.read_csv(os.path.join(TRAIN_DIR, "scada_unison_train.csv"))
    df_unison['kst_dtm'] = pd.to_datetime(df_unison['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    df_unison['year'] = df_unison['kst_dtm'].dt.year
    df_unison['month'] = df_unison['kst_dtm'].dt.month
    
    unison_tasks = []
    for (year, month), group in df_unison.groupby(['year', 'month']):
        unison_tasks.append((year, month, group.copy()))
    del df_unison
    gc.collect()

    pool_size = 10
    print(f"Starting parallel raw rendering using pool size of {pool_size}...")
    
    with Pool(pool_size) as pool:
        pool.map(draw_labels_month, labels_tasks)
        pool.map(draw_vestas_month, vestas_tasks)
        pool.map(draw_unison_month, unison_tasks)
        
    print("All raw monthly plots generated successfully!")

if __name__ == "__main__":
    main()
