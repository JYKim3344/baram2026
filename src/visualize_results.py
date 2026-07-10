"""
visualize_results.py — 풍력 발전기 SCADA 파워커브, 피처 중요도, 검증 데이터 예측값 시각화
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import build_power_curve_lookup

# 한글 폰트 설정 (Windows/WSL 환경 대응)
plt.rcParams['font.family'] = 'DejaVu Sans' # 기본 영문 폰트 안전 사용
plt.rcParams['axes.unicode_minus'] = False

CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}

def plot_power_curves(output_dir):
    print("1. Plotting SCADA Power Curves...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    
    # Vestas Curve
    vestas_path = 'open/train/scada_vestas_train.csv'
    if os.path.exists(vestas_path):
        vestas_lookup = build_power_curve_lookup(vestas_path, 'vestas', 12)
        v_ws = sorted(vestas_lookup.keys())
        v_p = [vestas_lookup[w] for w in v_ws]
        axes[0].plot(v_ws, v_p, color='#1f77b4', linewidth=2.5, label='Vestas V90-2.0MW')
        axes[0].set_title('Vestas Power Curve (Group 1 & 2)', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Wind Speed (m/s)', fontsize=12)
        axes[0].set_ylabel('Power Output (kW)', fontsize=12)
        axes[0].grid(True, linestyle='--', alpha=0.6)
        axes[0].legend(fontsize=11)
        
    # Unison Curve
    unison_path = 'open/train/scada_unison_train.csv'
    if os.path.exists(unison_path):
        unison_lookup = build_power_curve_lookup(unison_path, 'unison', 5)
        u_ws = sorted(unison_lookup.keys())
        u_p = [unison_lookup[w] for w in u_ws]
        axes[1].plot(u_ws, u_p, color='#ff7f0e', linewidth=2.5, label='Unison U113-2.3MW')
        axes[1].set_title('Unison Power Curve (Group 3)', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Wind Speed (m/s)', fontsize=12)
        axes[1].grid(True, linestyle='--', alpha=0.6)
        axes[1].legend(fontsize=11)
        
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'scada_power_curves.png')
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"   -> Saved to {fig_path}")

def plot_feature_importance(output_dir):
    print("2. Plotting Feature Importance...")
    fig, axes = plt.subplots(3, 1, figsize=(12, 16))
    
    for idx, g in enumerate([1, 2, 3]):
        model_path = f"models/lgb_group{g}_holdout.pkl"
        if not os.path.exists(model_path):
            print(f"   -> Warning: {model_path} not found. Skipping feature importance plot.")
            continue
            
        with open(model_path, 'rb') as f:
            lgb_model = pickle.load(f)
            
        importances = lgb_model.feature_importances_
        feature_names = lgb_model.feature_name_
        
        df_imp = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False).head(15)
        
        # Pure matplotlib bar chart
        axes[idx].barh(df_imp['Feature'], df_imp['Importance'], color='#1f77b4', edgecolor='none', alpha=0.85)
        axes[idx].invert_yaxis() # Top features at the top
        
        axes[idx].set_title(f'Group {g} - LightGBM Top 15 Feature Importance', fontsize=13, fontweight='bold')
        axes[idx].set_xlabel('Gain / Importance', fontsize=10)
        axes[idx].set_ylabel('', fontsize=10)
        axes[idx].grid(True, linestyle='--', alpha=0.4, axis='x')
        
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'feature_importance.png')
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"   -> Saved to {fig_path}")

def plot_validation_timeline(output_dir):
    print("3. Plotting Validation Timeline Comparison...")
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=False)
    
    for idx, g in enumerate([1, 2, 3]):
        pred_path = f"data/oof_preds_group{g}.npz"
        if not os.path.exists(pred_path):
            print(f"   -> Warning: {pred_path} not found. Skipping timeline plot.")
            continue
            
        data = np.load(pred_path)
        y_true = data['y_true']
        y_pred = data['y_pred']
        alpha = data['alpha']
        beta = data['beta']
        capacity = data['capacity']
        
        # Apply optimal scaling
        y_pred_scaled = np.clip(y_pred * alpha + beta, 0, capacity)
        
        # Plot first 168 hours (1 week)
        n_hours = 168
        t = np.arange(n_hours)
        
        axes[idx].plot(t, y_true[:n_hours], label='Actual Power', color='black', linewidth=2.0)
        axes[idx].plot(t, y_pred[:n_hours], label='Ensemble Prediction (Raw)', color='#17becf', linestyle='--', alpha=0.8)
        axes[idx].plot(t, y_pred_scaled[:n_hours], label=f'Scaled Prediction (α={alpha:.2f}, β={beta:.0f})', color='#d62728', linewidth=2.0)
        
        axes[idx].set_title(f'Group {g} - 1-Week Prediction Comparison (Chronological Holdout 2024)', fontsize=13, fontweight='bold')
        axes[idx].set_xlabel('Hour', fontsize=10)
        axes[idx].set_ylabel('Wind Power Output (kWh)', fontsize=10)
        axes[idx].grid(True, linestyle='--', alpha=0.5)
        axes[idx].legend(loc='upper right', fontsize=10)
        
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'validation_timeline.png')
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"   -> Saved to {fig_path}")

def main():
    # 저장할 아티팩트 경로 지정
    artifact_dir = "C:/Users/KSixZ/.gemini/antigravity-ide/brain/b746058c-b9db-4ca2-b626-fc4cf4f8f6d0"
    
    # WSL 환경의 로컬 경로로 변환
    if not os.path.exists(artifact_dir):
        # 윈도우 경로를 WSL 경로로 매핑 시도
        artifact_dir = "/mnt/c/Users/KSixZ/.gemini/antigravity-ide/brain/b746058c-b9db-4ca2-b626-fc4cf4f8f6d0"
        
    os.makedirs(artifact_dir, exist_ok=True)
    
    plot_power_curves(artifact_dir)
    plot_feature_importance(artifact_dir)
    plot_validation_timeline(artifact_dir)
    print("Visualization processing complete!")

if __name__ == '__main__':
    main()
