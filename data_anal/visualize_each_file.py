import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = "/home/applemango/workspace/baram2026/open_origin"
TRAIN_DIR = os.path.join(DATA_DIR, "train")

# 1. train_labels.csv 시간대별 발전량 시각화
def plot_labels():
    print("Plotting train_labels.csv...")
    df = pd.read_csv(os.path.join(TRAIN_DIR, "train_labels.csv"))
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    df['hour'] = df['kst_dtm'].dt.hour
    
    df_melt = df.melt(id_vars=['hour'], value_vars=['kpx_group_1', 'kpx_group_2', 'kpx_group_3'],
                      var_name='KPX_Group', value_name='Generation_kWh')
    
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df_melt, x='hour', y='Generation_kWh', hue='KPX_Group', 
                 marker='o', errorbar=('ci', 95), linewidth=2, palette='Set1')
    plt.title("KPX Labels: Hourly Average Generation (train_labels.csv)", fontsize=14, fontweight='bold')
    plt.xlabel("Hour of Day (KST)", fontsize=12)
    plt.ylabel("Generation (kWh)", fontsize=12)
    plt.xticks(range(0, 24))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    output_path = "/home/applemango/workspace/baram2026/data_anal/labels_hourly_power.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")

# 2. scada_vestas_train.csv 시간대별 발전량 시각화 (이상치 정제 버전)
def plot_scada_vestas():
    print("Plotting scada_vestas_train.csv...")
    df = pd.read_csv(os.path.join(TRAIN_DIR, "scada_vestas_train.csv"))
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    df['hour'] = df['kst_dtm'].dt.hour
    
    # 이상값 제거 조건: 개별 VESTAS 호기 설비용량은 3.6MW(3600kW)이므로 0~3600 범위 내 데이터만 유효
    power_cols = [f"vestas_wtg{i:02d}_power_kw10m" for i in range(1, 13)]
    for col in power_cols:
        df[col] = df[col].apply(lambda x: x if (x >= 0 and x <= 3600) else np.nan)
        
    df_melt = df.melt(id_vars=['hour'], value_vars=power_cols,
                      var_name='Turbine', value_name='Power_kW')
    
    plt.figure(figsize=(14, 7))
    sns.lineplot(data=df_melt, x='hour', y='Power_kW', hue='Turbine', 
                 linewidth=1.5, errorbar=None, palette='tab20')
    plt.title("VESTAS SCADA: Hourly Turbine Power (scada_vestas_train.csv, Cleaned)", fontsize=14, fontweight='bold')
    plt.xlabel("Hour of Day (KST)", fontsize=12)
    plt.ylabel("Power Output (kW)", fontsize=12)
    plt.xticks(range(0, 24))
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    output_path = "/home/applemango/workspace/baram2026/data_anal/scada_vestas_hourly_power.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")

# 3. scada_unison_train.csv 시간대별 발전량 시각화 (이상치 정제 버전)
def plot_scada_unison():
    print("Plotting scada_unison_train.csv...")
    df = pd.read_csv(os.path.join(TRAIN_DIR, "scada_unison_train.csv"))
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    df['hour'] = df['kst_dtm'].dt.hour
    
    # UNISON 호기별 설비용량은 4.2MW(4200kW)이므로 0~4200 범위 내 데이터만 유효
    power_cols = [f"unison_wtg{i:02d}_power_kw10m" for i in range(1, 6)]
    for col in power_cols:
        df[col] = df[col].apply(lambda x: x if (x >= 0 and x <= 4200) else np.nan)
        
    df_melt = df.melt(id_vars=['hour'], value_vars=power_cols,
                      var_name='Turbine', value_name='Power_kW')
    
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df_melt, x='hour', y='Power_kW', hue='Turbine', 
                 linewidth=2, errorbar=None, palette='Set2')
    plt.title("UNISON SCADA: Hourly Turbine Power (scada_unison_train.csv, Cleaned)", fontsize=14, fontweight='bold')
    plt.xlabel("Hour of Day (KST)", fontsize=12)
    plt.ylabel("Power Output (kW)", fontsize=12)
    plt.xticks(range(0, 24))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    output_path = "/home/applemango/workspace/baram2026/data_anal/scada_unison_hourly_power.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")

if __name__ == "__main__":
    plot_labels()
    plot_scada_vestas()
    plot_scada_unison()
    print("All individual plots generated successfully.")
