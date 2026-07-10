import os
import re
import datetime
import numpy as np
import pandas as pd

def parse_dms_to_dd(dms_str):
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
    R = 6371.0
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
    weights = {}
    for idx, row in grid_df.iterrows():
        dist = haversine_distance(target_lat, target_lon, row['latitude'], row['longitude'])
        if dist == 0:
            weights[row['grid_id']] = 1e9
        else:
            weights[row['grid_id']] = 1.0 / (dist ** p)
    total_w = sum(weights.values())
    for k in weights:
        weights[k] /= total_w
    return weights

def apply_idw(weather_df, weights):
    df_sorted = weather_df.sort_values(by=['forecast_kst_dtm', 'grid_id']).reset_index(drop=True)
    n_grids = len(weights)
    times = df_sorted['forecast_kst_dtm'].unique()
    num_times = len(times)
    val_cols = [c for c in df_sorted.columns if c not in ['forecast_kst_dtm', 'data_available_kst_dtm', 'grid_id', 'latitude', 'longitude']]
    
    grid_ids = np.array([k for k in weights.keys()])
    w_arr = np.array([weights[k] for k in weights.keys()])
    
    id_to_idx = {gid: idx for idx, gid in enumerate(grid_ids)}
    w_full = np.zeros(n_grids)
    for gid, w in weights.items():
        w_full[id_to_idx[gid]] = w
        
    df_filtered = df_sorted[df_sorted['grid_id'].isin(grid_ids)].copy()
    df_filtered['weight'] = df_filtered['grid_id'].map(weights)
    
    vals = df_filtered[val_cols].values
    wgts = df_filtered['weight'].values
    
    vals_weighted = vals * wgts[:, None]
    
    df_filtered['time_group'] = df_filtered['forecast_kst_dtm'].astype('category').cat.codes
    time_codes = df_filtered['time_group'].values
    
    res = np.zeros((num_times, len(val_cols)))
    np.add.at(res, time_codes, vals_weighted)
    
    res_df = pd.DataFrame(res, columns=val_cols)
    res_df.insert(0, 'forecast_kst_dtm', times)
    return res_df

def add_wind_features(df, wind_pairs):
    for u_col, v_col, ws_col, wd_col in wind_pairs:
        if u_col in df.columns and v_col in df.columns:
            u = df[u_col].values
            v = df[v_col].values
            df[ws_col] = np.sqrt(u**2 + v**2)
            df[wd_col] = (np.arctan2(u, v) * 180.0 / np.pi + 360.0) % 360.0
    return df

def build_power_curve_lookup(scada_path, turbine_prefix, n_turbines, ws_bin_size=0.5, max_ws=25.0):
    df = pd.read_csv(scada_path)
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'])
    
    ws_all = []
    power_all = []
    
    for i in range(1, n_turbines + 1):
        ws_col = f"{turbine_prefix}_wtg{i:02d}_wind_speed_m_s"
        power_col = f"{turbine_prefix}_wtg{i:02d}_power_kw10m"
        
        if ws_col in df.columns and power_col in df.columns:
            sub = df[[ws_col, power_col]].dropna()
            ws_all.extend(sub[ws_col].values)
            power_all.extend(sub[power_col].values)
            
    ws_all = np.array(ws_all)
    power_all = np.array(power_all)
    
    bins = np.arange(0, max_ws + ws_bin_size, ws_bin_size)
    lookup = {}
    
    for i in range(len(bins) - 1):
        b_min = bins[i]
        b_max = bins[i+1]
        b_center = (b_min + b_max) / 2.0
        
        mask = (ws_all >= b_min) & (ws_all < b_max)
        if mask.sum() > 0:
            median_power = np.median(power_all[mask])
            lookup[round(b_center, 4)] = max(0.0, float(median_power))
        else:
            lookup[round(b_center, 4)] = 0.0
            
    return lookup

def apply_power_curve(wind_speeds, lookup_table):
    bins = sorted(lookup_table.keys())
    bin_size = bins[1] - bins[0] if len(bins) > 1 else 0.5
    
    ws_arr = np.clip(np.array(wind_speeds), 0, bins[-1])
    bin_indices = np.clip(np.round((ws_arr - bins[0]) / bin_size).astype(int), 0, len(bins) - 1)
    
    lookup_vals = np.array([lookup_table[b] for b in bins])
    return lookup_vals[bin_indices]

def calculate_group_metric(actual, forecast, capacity):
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
    
    ficr = earned_settlement / max_settlement if max_settlement > 0 else 0.0
    score = 0.5 * one_minus_nmae + 0.5 * ficr
    return score, one_minus_nmae, ficr

def decide_lam(qpred: np.ndarray, cap: float, lam: float, n_cand: int = 101) -> np.ndarray:
    """분위수 행렬 (n, n_q) -> 기대점수(NMAE + lam * FICR) 극대화 점 예측"""
    samples = np.clip(qpred, 0, cap)
    tau = cap * 0.10
    evalm = samples >= tau
    
    N_hat = evalm.mean(axis=1).sum()
    D_hat = 4.0 * (samples * evalm).mean(axis=1).sum()
    
    n = samples.shape[0]
    best_p = np.zeros(n)
    cand_frac = np.linspace(0, 1, n_cand)
    lo = samples.min(axis=1, keepdims=True)
    hi = samples.max(axis=1, keepdims=True)
    
    for i in range(n):
        cands = lo[i] + (hi[i] - lo[i]) * cand_frac
        s, em = samples[i], evalm[i]
        
        # Vectorized candidate search
        err = np.abs(cands[:, None] - s[None, :]) / cap
        price = np.select([err <= 0.06, err <= 0.08], [4.0, 3.0], default=0.0)
        
        term_nmae = -(err * em[None, :]).mean(axis=1) / max(N_hat, 1.0)
        term_ficr = (s[None, :] * price * em[None, :]).mean(axis=1) / max(D_hat, 1.0)
        
        J = 0.5 * term_nmae + lam * term_ficr
        best_p[i] = cands[np.argmax(J)]
        
    return best_p
