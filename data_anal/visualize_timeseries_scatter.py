import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = "/home/applemango/workspace/baram2026/open_origin"
TRAIN_DIR = os.path.join(DATA_DIR, "train")

# 1. train_labels.csv 전체 연도 시계열 산점도
def plot_labels_ts_scatter():
    print("TS Scatter plotting train_labels.csv...")
    df = pd.read_csv(os.path.join(TRAIN_DIR, "train_labels.csv"))
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    df_melt = df.melt(id_vars=['kst_dtm'], value_vars=['kpx_group_1', 'kpx_group_2', 'kpx_group_3'],
                      var_name='KPX_Group', value_name='Generation_kWh')
    
    plt.figure(figsize=(15, 6))
    sns.scatterplot(data=df_melt, x='kst_dtm', y='Generation_kWh', hue='KPX_Group', 
                    alpha=0.3, s=2, palette='Set1', edgecolor=None)
    plt.title("KPX Labels: Time-Series Scatter Plot (2022-2024)", fontsize=14, fontweight='bold')
    plt.xlabel("Time (kst_dtm)", fontsize=12)
    plt.ylabel("Generation (kWh)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    output_path = "/home/applemango/workspace/baram2026/data_anal/labels_ts_scatter.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")

# 2. scada_vestas_train.csv 전체 연도 시계열 산점도 (대칭 로그 스케일)
def plot_scada_vestas_ts_scatter():
    print("TS Scatter plotting scada_vestas_train.csv...")
    df = pd.read_csv(os.path.join(TRAIN_DIR, "scada_vestas_train.csv"))
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    # 데이터 용량이 크므로 wtg01, wtg06, wtg12 세 개 터빈을 대표로 선택하여 시각화 가독성 향상
    # (12개 터빈을 다 찍으면 157만개 점이 되어 검은색 덩어리로 보임)
    selected_wtg = ["vestas_wtg01_power_kw10m", "vestas_wtg06_power_kw10m", "vestas_wtg12_power_kw10m"]
    df_melt = df.melt(id_vars=['kst_dtm'], value_vars=selected_wtg,
                      var_name='Turbine', value_name='Power_kW')
    
    plt.figure(figsize=(15, 7))
    sns.scatterplot(data=df_melt, x='kst_dtm', y='Power_kW', hue='Turbine', 
                    alpha=0.3, s=1.5, palette='tab10', edgecolor=None)
    
    plt.yscale('symlog', linthresh=5000.0)
    plt.axhline(y=3600, color='red', linestyle='--', linewidth=1.5, label='Rated Capacity (3.6MW)')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1.0)
    
    plt.title("VESTAS SCADA: Time-Series Scatter Plot with Symmetric Log Scale (2022-2024)", fontsize=14, fontweight='bold')
    plt.xlabel("Time (kst_dtm)", fontsize=12)
    plt.ylabel("Power Output (kW, SymLog Scale)", fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, which="both", linestyle='--', alpha=0.4)
    plt.tight_layout()
    
    output_path = "/home/applemango/workspace/baram2026/data_anal/scada_vestas_ts_scatter.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")

# 3. scada_unison_train.csv 전체 연도 시계열 산점도 (대칭 로그 스케일)
def plot_scada_unison_ts_scatter():
    print("TS Scatter plotting scada_unison_train.csv...")
    df = pd.read_csv(os.path.join(TRAIN_DIR, "scada_unison_train.csv"))
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    
    # unison_wtg01, wtg03, wtg05 선택 시각화
    selected_wtg = ["unison_wtg01_power_kw10m", "unison_wtg03_power_kw10m", "unison_wtg05_power_kw10m"]
    df_melt = df.melt(id_vars=['kst_dtm'], value_vars=selected_wtg,
                      var_name='Turbine', value_name='Power_kW')
    
    plt.figure(figsize=(15, 6))
    sns.scatterplot(data=df_melt, x='kst_dtm', y='Power_kW', hue='Turbine', 
                    alpha=0.3, s=2, palette='Set2', edgecolor=None)
    
    plt.yscale('symlog', linthresh=6000.0)
    plt.axhline(y=4200, color='red', linestyle='--', linewidth=1.5, label='Rated Capacity (4.2MW)')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1.0)
    
    plt.title("UNISON SCADA: Time-Series Scatter Plot with Symmetric Log Scale (2022-2024)", fontsize=14, fontweight='bold')
    plt.xlabel("Time (kst_dtm)", fontsize=12)
    plt.ylabel("Power Output (kW, SymLog Scale)", fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, which="both", linestyle='--', alpha=0.4)
    plt.tight_layout()
    
    output_path = "/home/applemango/workspace/baram2026/data_anal/scada_unison_ts_scatter.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")

if __name__ == "__main__":
    plot_labels_ts_scatter()
    plot_scada_vestas_ts_scatter()
    plot_scada_unison_ts_scatter()
    print("All time-series scatter plots generated successfully.")
