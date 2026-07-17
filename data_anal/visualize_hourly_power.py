import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = "/home/applemango/workspace/baram2026/open_origin"
TRAIN_DIR = os.path.join(DATA_DIR, "train")

# 1. 데이터 로드
labels_path = os.path.join(TRAIN_DIR, "train_labels.csv")
df_labels = pd.read_csv(labels_path)
df_labels['kst_dtm'] = pd.to_datetime(df_labels['kst_dtm'], format='%Y-%m-%d %H:%M:%S')

# 시간 변수 생성
df_labels['hour'] = df_labels['kst_dtm'].dt.hour
df_labels['date'] = df_labels['kst_dtm'].dt.date

# 2. 그래프 그리기 (2x1 서브플롯)
fig, axes = plt.subplots(2, 1, figsize=(15, 12))

# --- 첫 번째 그래프: 하루 시간대별 (0~23시) 평균 전력량 변화 (일주기 프로파일) ---
# kpx_group_1, kpx_group_2, kpx_group_3 멜팅 작업
df_melted = df_labels.melt(id_vars=['hour'], value_vars=['kpx_group_1', 'kpx_group_2', 'kpx_group_3'],
                           var_name='KPX_Group', value_name='Generation_kWh')

sns.lineplot(data=df_melted, x='hour', y='Generation_kWh', hue='KPX_Group', ax=axes[0], 
             marker='o', errorbar=('ci', 95), linewidth=2.5, palette='Set1')
axes[0].set_title("Hourly Diurnal Generation Profile (0~23h Average with 95% CI)", fontsize=14, fontweight='bold')
axes[0].set_xlabel("Hour of Day (KST)", fontsize=12)
axes[0].set_ylabel("Power Generation (kWh)", fontsize=12)
axes[0].set_xticks(range(0, 24))
axes[0].grid(True, linestyle='--', alpha=0.6)

# --- 두 번째 그래프: 일주일간(2024년 1월 1일 ~ 1월 7일)의 시간대별 전력량 변화 상세 시계열 ---
# 2024년 1월 첫째 주 필터링
start_date = pd.to_datetime('2024-01-01 00:00:00')
end_date = pd.to_datetime('2024-01-07 23:00:00')
df_weekly = df_labels[(df_labels['kst_dtm'] >= start_date) & (df_labels['kst_dtm'] <= end_date)].sort_values('kst_dtm')

axes[1].plot(df_weekly['kst_dtm'], df_weekly['kpx_group_1'], label='KPX Group 1', color='red', alpha=0.8, linewidth=1.5)
axes[1].plot(df_weekly['kst_dtm'], df_weekly['kpx_group_2'], label='KPX Group 2', color='blue', alpha=0.8, linewidth=1.5)
axes[1].plot(df_weekly['kst_dtm'], df_weekly['kpx_group_3'], label='KPX Group 3', color='green', alpha=0.8, linewidth=1.5)

axes[1].set_title("Time-series Hourly Power Generation (2024 Jan 1st - Jan 7th)", fontsize=14, fontweight='bold')
axes[1].set_xlabel("Time (Hourly)", fontsize=12)
axes[1].set_ylabel("Power Generation (kWh)", fontsize=12)
axes[1].legend(loc='upper right')
axes[1].grid(True, linestyle='--', alpha=0.6)

# X축 포맷팅 가독성 향상
plt.gcf().autofmt_xdate() 

plt.tight_layout()
output_path = "/home/applemango/workspace/baram2026/data_anal/hourly_power_profile.png"
plt.savefig(output_path, dpi=150)
print(f"Graph saved at {output_path}")
plt.close()
