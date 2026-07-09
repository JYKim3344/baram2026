import re
import os
import datetime
import numpy as np
import pandas as pd

def parse_dms_to_dd(dms_str):
    """
    도분초 형식(DMS, 예: '37°16\'55.61"N 128°57\'02.10"E')의 좌표 문자열을
    실수형 십진수 위경도(Decimal Degrees, (lat, lon))로 변환합니다.
    깨진 인코딩이나 다양한 도 기호(°,  등)에 유연하게 대응합니다.
    """
    pattern = r"(\d+)[^\d\s']+(\d+)'([\d.]+)\"([NSEW])"
    parts = re.findall(pattern, dms_str)
    
    if len(parts) != 2:
        raise ValueError(f"Cannot parse DMS coordinate string: {dms_str}")
        
    def convert(deg, minute, second, direction):
        dd = float(deg) + float(minute) / 60.0 + float(second) / 3600.0
        if direction in ['S', 'W']:
            dd = -dd
        return dd

    lat = convert(*parts[0])
    lon = convert(*parts[1])
    return lat, lon

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    두 위경도 좌표(십진수) 간의 구면 거리를 킬로미터(km) 단위로 계산합니다.
    """
    R = 6371.0 # 지구 반지름 (km)
    
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0)**2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    
    return R * c

def calculate_idw_weights(target_lat, target_lon, grid_df, p=2):
    """
    대상 위치(target_lat, target_lon)와 격자 정보(grid_df: grid_id, latitude, longitude)를 받아
    역거리 가중치(IDW)를 계산하여 {grid_id: weight} 딕셔너리로 반환합니다.
    """
    weights = {}
    total_w = 0.0
    exact_matches = []
    
    for _, row in grid_df.iterrows():
        g_id = int(row['grid_id'])
        g_lat = row['latitude']
        g_lon = row['longitude']
        
        dist = haversine_distance(target_lat, target_lon, g_lat, g_lon)
        if dist < 1e-5:
            exact_matches.append(g_id)
        else:
            w = 1.0 / (dist ** p)
            weights[g_id] = w
            total_w += w
            
    if exact_matches:
        return {g_id: 1.0 / len(exact_matches) for g_id in exact_matches}
        
    normalized_weights = {g_id: w / total_w for g_id, w in weights.items()}
    return normalized_weights

def apply_idw(df, weights_dict, grid_col='grid_id', time_col='forecast_kst_dtm'):
    """
    격자별 시계열 데이터프레임(df)에 IDW 가중치를 적용하여 시간별로 병합(가중 평균)합니다.
    """
    w_series = pd.Series(weights_dict, name='__weight__')
    w_series.index.name = grid_col
    
    df_weighted = df.join(w_series, on=grid_col, how='inner')
    
    exclude_cols = [time_col, grid_col, '__weight__', 'latitude', 'longitude', 'data_available_kst_dtm']
    numeric_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
    
    for col in numeric_cols:
        df_weighted[col] = df_weighted[col] * df_weighted['__weight__']
        
    agg_dict = {col: 'sum' for col in numeric_cols}
    if 'data_available_kst_dtm' in df.columns:
        agg_dict['data_available_kst_dtm'] = 'first'
        
    result_df = df_weighted.groupby(time_col).agg(agg_dict).reset_index()
    return result_df

def add_wind_features(df, prefix_pairs):
    """
    df: 데이터프레임
    prefix_pairs: (u_col, v_col, new_speed_col, new_dir_col) 튜플들의 리스트
    """
    for u_col, v_col, speed_col, dir_col in prefix_pairs:
        if u_col in df.columns and v_col in df.columns:
            u = df[u_col]
            v = df[v_col]
            df[speed_col] = np.sqrt(u**2 + v**2)
            df[dir_col] = np.arctan2(u, v)
    return df

def calculate_group_metric(actual, forecast, capacity):
    """
    개별 KPX 그룹에 대한 평가 점수(Score), 1-NMAE, FICR을 산출합니다.
    실제 발전량이 설비용량의 10% 이상인 시간대만 평가 대상으로 합니다.
    """
    actual = np.array(actual, dtype=float)
    forecast = np.array(forecast, dtype=float)
    
    valid = actual >= (capacity * 0.10)
    actual_v = actual[valid]
    forecast_v = forecast[valid]
    
    if len(actual_v) == 0:
        return 0.0, 0.0, 0.0
        
    error_rate = np.abs(forecast_v - actual_v) / capacity
    nmae = np.mean(error_rate)
    one_minus_nmae = 1.0 - nmae
    
    unit_price = np.select(
        [error_rate <= 0.06, error_rate <= 0.08],
        [4.0, 3.0],
        default=0.0
    )
    earned_settlement = np.sum(actual_v * unit_price)
    max_settlement = np.sum(actual_v * 4.0)
    
    if max_settlement == 0:
        ficr = 0.0
    else:
        ficr = earned_settlement / max_settlement
        
    score = 0.5 * one_minus_nmae + 0.5 * ficr
    return score, one_minus_nmae, ficr

def log_experiment_result(log_filepath, model_name, features_desc, group_results, notes=""):
    """
    실험 결과를 마크다운 로그 파일(log_filepath)에 자동으로 기록합니다.
    기존 테이블 형식에 맞춰 새로운 행을 추가하고, 파일 하단에 상세 요약을 덧붙입니다.
    """
    avg_score = np.mean([r['score'] for r in group_results.values()])
    avg_nmae = np.mean([r['one_minus_nmae'] for r in group_results.values()])
    avg_ficr = np.mean([r['ficr'] for r in group_results.values()])
    
    date_str = datetime.date.today().strftime("%Y-%m-%d")
    
    # 1. 파일 미존재 시 초기 템플릿 생성
    if not os.path.exists(log_filepath):
        initial_template = """# BARAM 2026 풍력발전량 예측 - 모델 실험 및 성능 기록지 (Experiment Log)

이 문서는 모델 수정 및 기법 추가에 따른 로컬 검증(Validation) 결과를 기록하고 성능 향상을 비교 트래킹하기 위한 로그 파일입니다.

---

## 📊 실험 결과 요약 표 (Experiment Summary)

| Run ID | Date | Model / Architecture | Key Features / Techniques | Mean 1-NMAE | Mean FICR | Total Score | Notes / Next Action |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- |

---

## 🔍 실험 상세 기록 (Run Details)
"""
        with open(log_filepath, 'w', encoding='utf-8') as f:
            f.write(initial_template)
            
    with open(log_filepath, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # 2. 다음 Run ID 파싱
    run_ids = re.findall(r"\| \*\*#(\d+)\*\* \|", content)
    if run_ids:
        next_run_id = int(max(map(int, run_ids))) + 1
    else:
        next_run_id = 1
        
    # 3. 신규 행 문자열 생성 및 삽입
    new_row = f"| **#{next_run_id}** | {date_str} | {model_name} | {features_desc} | {avg_nmae:.5f} | {avg_ficr:.5f} | {avg_score:.5f} | {notes} |"
    
    lines = content.split('\n')
    table_insert_idx = -1
    in_table = False
    
    for idx, line in enumerate(lines):
        if line.strip().startswith('|') and 'Run ID' in line:
            in_table = True
            continue
        if in_table:
            # 테이블 영역이 끝나고 빈 줄이거나 다른 구역이 나올 때 삽입 지점 선택
            if not line.strip().startswith('|'):
                table_insert_idx = idx
                break
                
    if table_insert_idx != -1:
        lines.insert(table_insert_idx, new_row)
    else:
        lines.append(new_row)
        
    # 4. 상세 설명 문자열 생성 및 덧붙이기
    detail_content = f"""
### 📌 Run #{next_run_id}: {model_name}
* **날짜:** {date_str}
* **모델 개요:** {model_name}
* **주요 기법:** {features_desc}
* **비고:** {notes}
* **로컬 검증 스코어 (2024 Holdout):**
"""
    for g, r in group_results.items():
        detail_content += f"  - Group {g} Score: `{r['score']:.5f}` (1-NMAE: {r['one_minus_nmae']:.5f}, FICR: {r['ficr']:.5f})\n"
        
    detail_content += f"  - **Mean Score: {avg_score:.5f}** (Mean 1-NMAE: {avg_nmae:.5f}, Mean FICR: {avg_ficr:.5f})\n"
    
    new_content = '\n'.join(lines)
    # 상세 내용을 파일 마지막에 병합
    new_content = new_content.strip() + "\n" + detail_content
    
    with open(log_filepath, 'w', encoding='utf-8') as f:
        f.write(new_content)
        
    print(f"\n>>> [LOGGED] Run #{next_run_id} has been automatically recorded in {log_filepath}")


# ============================================================
# SCADA Power Curve Builder
# ============================================================

def build_power_curve_lookup(scada_path, turbine_prefix, n_turbines, ws_bin_size=0.5, max_ws=25.0):
    """
    SCADA 데이터로부터 풍속→출력 파워커브 룩업 테이블을 구축합니다.
    10분 단위 데이터를 풍속 bin별로 집계하여 중앙값(median)을 사용합니다.
    
    Args:
        scada_path: SCADA CSV 경로
        turbine_prefix: 터빈 접두사 (e.g., 'vestas', 'unison')
        n_turbines: 터빈 수
        ws_bin_size: 풍속 bin 크기 (m/s)
        max_ws: 최대 풍속 (m/s)
    
    Returns:
        dict: {ws_bin_center: median_power_kw} 룩업 테이블
    """
    df = pd.read_csv(scada_path)
    
    ws_records = []
    power_records = []
    
    for i in range(1, n_turbines + 1):
        ws_col = f"{turbine_prefix}_wtg{i:02d}_ws"
        pw_col = f"{turbine_prefix}_wtg{i:02d}_power_kw10m"
        if ws_col in df.columns and pw_col in df.columns:
            valid = df[[ws_col, pw_col]].dropna()
            valid = valid[valid[ws_col] >= 0]
            valid = valid[valid[pw_col] >= 0]
            ws_records.extend(valid[ws_col].tolist())
            power_records.extend(valid[pw_col].tolist())
    
    if not ws_records:
        return {}
    
    ws_arr = np.array(ws_records)
    pw_arr = np.array(power_records)
    
    # 풍속을 bin으로 분류
    bins = np.arange(0, max_ws + ws_bin_size, ws_bin_size)
    bin_indices = np.digitize(ws_arr, bins) - 1
    
    lookup = {}
    for b_idx in range(len(bins) - 1):
        mask = bin_indices == b_idx
        if np.sum(mask) >= 10:  # 최소 10개 샘플
            bin_center = (bins[b_idx] + bins[b_idx + 1]) / 2.0
            lookup[bin_center] = float(np.median(pw_arr[mask]))
    
    return lookup


def apply_power_curve(wind_speed_series, lookup_table):
    """
    풍속 시리즈에 파워커브 룩업 테이블을 적용하여 예상 출력을 반환합니다.
    룩업 테이블에 없는 풍속은 선형 보간합니다.
    """
    if not lookup_table:
        return pd.Series(np.zeros(len(wind_speed_series)), index=wind_speed_series.index)
    
    sorted_ws = sorted(lookup_table.keys())
    sorted_pw = [lookup_table[ws] for ws in sorted_ws]
    
    result = np.interp(
        wind_speed_series.values,
        sorted_ws,
        sorted_pw,
        left=0.0,
        right=sorted_pw[-1] if sorted_pw else 0.0
    )
    return pd.Series(result, index=wind_speed_series.index)


# ============================================================
# Nested CV Post-processing Optimizer (Stable α/β)
# ============================================================

def optimize_postprocess_nested(y_true, y_pred, capacity,
                                 alpha_range=(0.95, 1.15), alpha_step=0.005,
                                 beta_range=(-100, 100), beta_step=5.0):
    """
    격자 탐색으로 Score를 최대화하는 (α, β) 보정 상수를 찾습니다.
    탐색 범위를 제한하여 과적합을 방지합니다.
    """
    best_score = -1.0
    best_alpha = 1.0
    best_beta = 0.0
    
    alphas = np.arange(alpha_range[0], alpha_range[1] + alpha_step, alpha_step)
    betas = np.arange(beta_range[0], beta_range[1] + beta_step, beta_step)
    
    for a in alphas:
        for b in betas:
            adjusted = np.clip(y_pred * a + b, 0, capacity)
            score, _, _ = calculate_group_metric(y_true, adjusted, capacity)
            if score > best_score:
                best_score = score
                best_alpha = a
                best_beta = b
    
    return best_alpha, best_beta, best_score
