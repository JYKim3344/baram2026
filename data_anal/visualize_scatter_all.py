import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = "/home/applemango/workspace/baram2026/open_origin"
TRAIN_DIR = os.path.join(DATA_DIR, "train")

# 1. train_labels.csv 시간대별 발전량 산점도
def plot_labels_scatter():
    print("Scatter plotting train_labels.csv...")
    df = pd.read_csv(os.path.join(TRAIN_DIR, "train_labels.csv"))
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    df['hour'] = df['kst_dtm'].dt.hour
    
    df_melt = df.melt(id_vars=['hour'], value_vars=['kpx_group_1', 'kpx_group_2', 'kpx_group_3'],
                      var_name='KPX_Group', value_name='Generation_kWh')
    
    plt.figure(figsize=(12, 7))
    # s=1은 점의 크기를 작게 하여 겹치는 데이터 포인트를 잘 보이게 함
    sns.scatterplot(data=df_melt, x='hour', y='Generation_kWh', hue='KPX_Group', 
                    alpha=0.4, s=5, palette='Set1', edgecolor=None)
    plt.title("KPX Labels: Hourly Scatter Plot (All Data Points)", fontsize=14, fontweight='bold')
    plt.xlabel("Hour of Day (KST)", fontsize=12)
    plt.ylabel("Generation (kWh)", fontsize=12)
    plt.xticks(range(0, 24))
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    output_path = "/home/applemango/workspace/baram2026/data_anal/labels_hourly_scatter.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")

# 2. scada_vestas_train.csv 시간대별 출력 산점도 (대칭 로그 스케일로 이상치 노출)
def plot_scada_vestas_scatter():
    print("Scatter plotting scada_vestas_train.csv...")
    df = pd.read_csv(os.path.join(TRAIN_DIR, "scada_vestas_train.csv"))
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    df['hour'] = df['kst_dtm'].dt.hour
    
    # 12개 호기 데이터를 멜팅
    power_cols = [f"vestas_wtg{i:02d}_power_kw10m" for i in range(1, 13)]
    df_melt = df.melt(id_vars=['hour'], value_vars=power_cols,
                      var_name='Turbine', value_name='Power_kW')
    
    plt.figure(figsize=(14, 8))
    # 산점도로 전체 다 찍기
    sns.scatterplot(data=df_melt, x='hour', y='Power_kW', hue='Turbine', 
                    alpha=0.3, s=3, palette='tab20', edgecolor=None)
    
    # 대칭 로그 스케일 적용 (정상 전력 범위 0~3600 및 이상치인 10^7 대역을 동시에 시각화)
    # linthresh는 선형으로 보여줄 임계값 (여기서는 5000kW 이하를 선형으로 보여줌)
    plt.yscale('symlog', linthresh=5000.0)
    
    # 정격용량 가이드라인 표시
    plt.axhline(y=3600, color='red', linestyle='--', linewidth=1.5, label='Rated Capacity (3.6MW)')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1.0)
    
    plt.title("VESTAS SCADA: Hourly Scatter with Symmetric Log Scale (Outliers Exposed)", fontsize=14, fontweight='bold')
    plt.xlabel("Hour of Day (KST)", fontsize=12)
    plt.ylabel("Power Output (kW, SymLog Scale)", fontsize=12)
    plt.xticks(range(0, 24))
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, which="both", linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    output_path = "/home/applemango/workspace/baram2026/data_anal/scada_vestas_hourly_scatter.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")

# 3. scada_unison_train.csv 시간대별 출력 산점도 (대칭 로그 스케일)
def plot_scada_unison_scatter():
    print("Scatter plotting scada_unison_train.csv...")
    df = pd.read_csv(os.path.join(TRAIN_DIR, "scada_unison_train.csv"))
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'], format='%Y-%m-%d %H:%M:%S')
    df['hour'] = df['kst_dtm'].dt.hour
    
    # 5개 호기 데이터를 멜팅
    power_cols = [f"unison_wtg{i:02d}_power_kw10m" for i in range(1, 6)]
    df_melt = df.melt(id_vars=['hour'], value_vars=power_cols,
                      var_name='Turbine', value_name='Power_kW')
    
    plt.figure(figsize=(12, 7))
    sns.scatterplot(data=df_melt, x='hour', y='Power_kW', hue='Turbine', 
                    alpha=0.4, s=4, palette='Set2', edgecolor=None)
    
    # UNISON도 대칭 로그 스케일 적용 (정격용량 4200kW 기준)
    plt.yscale('symlog', linthresh=6000.0)
    plt.axhline(y=4200, color='red', linestyle='--', linewidth=1.5, label='Rated Capacity (4.2MW)')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1.0)
    
    plt.title("UNISON SCADA: Hourly Scatter with Symmetric Log Scale (Outliers Exposed)", fontsize=14, fontweight='bold')
    plt.xlabel("Hour of Day (KST)", fontsize=12)
    plt.ylabel("Power Output (kW, SymLog Scale)", fontsize=12)
    plt.xticks(range(0, 24))
    plt.legend(loc='upper right')
    plt.grid(True, which="both", linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    output_path = "/home/applemango/workspace/baram2026/data_anal/scada_unison_hourly_scatter.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")

if __name__ == "__main__":
    plot_labels_scatter()
    plot_scada_vestas_scatter()
    plot_scada_unison_scatter()
    print("All scatter plots generated successfully.")
