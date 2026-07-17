import numpy as np

def official_metric(actual_dict, pred_dict, capacities):
    """
    공식 대회 평가 산식에 따른 점수(Score), 1-NMAE, FICR을 계산합니다.
    """
    group_nmae = []
    group_ficr = []
    
    TARGET_COLS = list(capacities.keys())
    
    for col in TARGET_COLS:
        actual = np.array(actual_dict[col])
        forecast = np.array(pred_dict[col])
        capacity = capacities[col]
        
        # 1. 실제 발전량이 설비용량의 10% 이상인 시간대만 평가
        valid = actual >= capacity * 0.10
        
        if np.sum(valid) == 0:
            print(f"[{col}] Warning: No valid actual targets >= 10% capacity!")
            group_nmae.append(0.0)
            group_ficr.append(0.0)
            continue
            
        v_actual = actual[valid]
        v_forecast = forecast[valid]
        
        # 2. NMAE 계산
        error_rate = np.abs(v_forecast - v_actual) / capacity
        mean_error = np.mean(error_rate)
        group_nmae.append(mean_error)
        
        # 3. FICR 계산
        unit_price = np.select(
            [error_rate <= 0.06, error_rate <= 0.08],
            [4.0, 3.0],
            default=0.0,
        )
        
        earned_settlement = np.sum(v_actual * unit_price)
        max_settlement = np.sum(v_actual * 4.0)
        
        ficr_val = earned_settlement / max_settlement
        group_ficr.append(ficr_val)
        
        print(f"[{col}] 유효시간 수: {len(v_actual)}/{len(actual)} | NMAE: {mean_error*100:.4f}% | FICR: {ficr_val*100:.4f}%")
        
    mean_nmae_val = np.mean(group_nmae)
    one_minus_nmae = 1.0 - mean_nmae_val
    ficr = np.mean(group_ficr)
    total_score = 0.5 * one_minus_nmae + 0.5 * ficr
    
    return total_score, one_minus_nmae, ficr, mean_nmae_val
