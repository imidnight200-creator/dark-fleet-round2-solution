r"""
Dark Fleet Round 2 - v11 AUDITED Multimodal Sequence + Tabular Neural Net (Zero-Bug Edition)
Upgrades:
  - 18-Channel Sea-Invariant 30-Min Trajectory Tensors (SEQ_LEN=160, NaN-safe, event-preserving pooling)
  - ChannelLayerNorm (zero padding/sea batch-stat shift) + Packed BiGRU (zero backward padding drift)
  - MultiScale ResNet1D (k=3,5,7 + dilated SE blocks) + Masked Attention & Max Pooling + TabResNet
  - Full 202-Feature Stage-2 Tabular Context (includes leak-free partner_p1_* + gear_mismatch + clean_w)
  - Event-Preserving Temporal Dropout Augmentation + Top-2 Fold Checkpoint Probability Averaging
  - Temperature-Aligned Linear/Geometric Super-Ensemble with v10 Trees + Full Pre-Submission Audit

Save in: D:\ml project round 2\run_v11_seq_nn.py
Run: C:\Users\NISHI\AppData\Local\Programs\Python\Python311\python.exe -u "d:/ml project round 2/run_v11_seq_nn.py"
"""
import os, gc, time, warnings
from contextlib import nullcontext
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import QuantileTransformer, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report

warnings.filterwarnings('ignore')
T_START = time.time()

# ==============================================================================
# 0. PATHS, DEVICE CHECK & SAFE PYTORCH HELPERS
# ==============================================================================
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")
os.makedirs(CACHE, exist_ok=True)

device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_amp = (device.type == 'cuda')
print(f"[PyTorch] version={torch.__version__} | device={device}" +
      (f" ({torch.cuda.get_device_name(0)})" if use_amp else " (CPU fallback)"))
if use_amp:
    torch.backends.cudnn.benchmark = True

def get_amp_ctx(enabled):
    if not enabled:
        return nullcontext()
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
        return torch.amp.autocast('cuda')
    return torch.cuda.amp.autocast()

def make_scaler(enabled):
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda', enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)

def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def find_csv(fname):
    for d in (DATA, os.getcwd(), os.path.join(DATA, 'submissions')):
        fp = os.path.join(d, fname)
        if os.path.exists(fp):
            return fp
    return None

def hav_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def load_opt(fname, ref_index, fallback_cols=None):
    fp = os.path.join(CACHE, fname)
    if os.path.exists(fp):
        return pd.read_parquet(fp).reindex(ref_index)
    if fallback_cols is not None:
        return pd.DataFrame(index=ref_index, columns=fallback_cols, dtype=np.float32)
    return pd.DataFrame(index=ref_index)

def load_v10x(split_name, ref_index):
    for tag in ('v10b_extra', 'v10_extra'):
        fp = os.path.join(CACHE, f'{split_name}_{tag}.parquet')
        if os.path.exists(fp):
            return pd.read_parquet(fp).reindex(ref_index)
    return pd.DataFrame(index=ref_index)

# ==============================================================================
# 1. EXTRACT & CACHE 18-CHANNEL SEA-INVARIANT TRAJECTORY TENSORS (N, 18, 160)
# ==============================================================================
SEQ_LEN = 160

def extract_seq_tensors(split_name, ref_index, max_len=SEQ_LEN):
    cache_p = os.path.join(CACHE, f'{split_name}_v11_seq{max_len}_18ch.npz')
    if os.path.exists(cache_p):
        d = np.load(cache_p)
        if len(d['X_seq']) == len(ref_index) and 'L_arr' in d:
            print(f"[Cache] Loaded {split_name}_v11_seq{max_len}_18ch.npz: {d['X_seq'].shape}")
            return d['X_seq'], d['M_seq'], d['L_arr']

    pq_path = os.path.join(DATA, f'{split_name}_pings.parquet')
    if not os.path.exists(pq_path):
        raise FileNotFoundError(f"Missing {pq_path}")

    t0 = time.time()
    p = pd.read_parquet(
        pq_path,
        columns=['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'nav_status',
                 'draught', 'current_speed', 'current_dir', 'dist_shore_km', 'dim_bow', 'dim_stern']
    ).drop_duplicates(['ship_id', 'ts'])
    p['tbin'] = (p['ts'] // 1800).astype(np.int64)

    # NaN-safe circular sin/cos & dimension total (never fillna(0) before trig or diffs!)
    cog_r = np.radians(p['cog'].values.astype(np.float64))
    cur_r = np.radians(p['current_dir'].values.astype(np.float64))
    p['_sin_c']   = np.sin(cog_r).astype(np.float32)
    p['_cos_c']   = np.cos(cog_r).astype(np.float32)
    p['_sin_cur'] = np.sin(cur_r).astype(np.float32)
    p['_cos_cur'] = np.cos(cur_r).astype(np.float32)
    p['_nav1']    = (p['nav_status'] == 1).astype(np.float32)
    p['_nav2']    = (p['nav_status'] == 2).astype(np.float32)
    p['_nav7']    = (p['nav_status'] == 7).astype(np.float32)
    p['_dim_tot'] = (p['dim_bow'] + p['dim_stern']).astype(np.float32)

    b = p.groupby(['ship_id', 'tbin'], sort=False).agg(
        lat=('lat', 'mean'), lon=('lon', 'mean'),
        sog=('sog', 'mean'),
        sin_c=('_sin_c', 'mean'), cos_c=('_cos_c', 'mean'),
        dra=('draught', 'mean'),
        cur_s=('current_speed', 'mean'),
        sin_cur=('_sin_cur', 'mean'), cos_cur=('_cos_cur', 'mean'),
        shore=('dist_shore_km', 'mean'),
        nav1=('_nav1', 'mean'), nav2=('_nav2', 'mean'), nav7=('_nav7', 'mean'),
        dim_tot=('_dim_tot', 'mean'),
    ).reset_index().sort_values(['ship_id', 'tbin']).reset_index(drop=True)
    del p; gc.collect()

    cog_valid = ~b['sin_c'].isna().values & ~b['cos_c'].isna().values
    cur_valid = ~b['sin_cur'].isna().values & ~b['cos_cur'].isna().values
    cog_arr   = np.where(cog_valid, (np.degrees(np.arctan2(b['sin_c'].fillna(0.0).values, b['cos_c'].fillna(1.0).values)) + 360.0) % 360.0, np.nan)
    cur_arr   = np.where(cur_valid, (np.degrees(np.arctan2(b['sin_cur'].fillna(0.0).values, b['cos_cur'].fillna(1.0).values)) + 360.0) % 360.0, np.nan)

    same    = b['ship_id'].eq(b['ship_id'].shift(1)).values
    dt_hr   = np.where(same, (b['tbin'].values - b['tbin'].shift(1).values) * 0.5, 0.5)
    dkm     = np.where(same, hav_km(b['lat'].shift(1).values, b['lon'].shift(1).values, b['lat'].values, b['lon'].values), 0.0)
    sog_v   = b['sog'].fillna(0.0).values
    imp_sog = np.where(same & (dt_hr > 0), (dkm / np.maximum(dt_hr, 0.5)) / 1.852, sog_v)

    dsog        = np.where(same, sog_v - np.roll(sog_v, 1), 0.0)
    prev_cog    = np.roll(cog_arr, 1)
    both_cog    = same & ~np.isnan(cog_arr) & ~np.isnan(prev_cog)
    signed_dcog = np.where(both_cog, ((cog_arr - prev_cog + 180.0) % 360.0) - 180.0, 0.0)
    dcog_rad    = np.radians(signed_dcog)

    # NaN-safe draught step + cumulative draught shift (fuel_transfer / catch_transshipment)
    dra_v     = b['dra'].values
    dra_prev  = np.roll(dra_v, 1)
    dra_diff  = np.where(same & ~np.isnan(dra_v) & ~np.isnan(dra_prev), dra_v - dra_prev, 0.0)
    dra_first = b.groupby('ship_id', sort=False)['dra'].transform('first').values
    dra_cum   = np.where(~np.isnan(dra_v) & ~np.isnan(dra_first), dra_v - dra_first, 0.0)

    # NaN-safe dimension jump (identity_swap)
    dim_v    = b['dim_tot'].values
    dim_prev = np.roll(dim_v, 1)
    dim_jump = np.where(same & ~np.isnan(dim_v) & ~np.isnan(dim_prev), np.abs(dim_v - dim_prev), 0.0)

    # Rotation- & sea-invariant displacement from ship's starting point
    lat0 = b.groupby('ship_id', sort=False)['lat'].transform('first').values
    lon0 = b.groupby('ship_id', sort=False)['lon'].transform('first').values
    dist_start_km = hav_km(lat0, lon0, b['lat'].values, b['lon'].values)

    cur_s     = b['cur_s'].fillna(0.0).values
    drift_cos = np.where(~np.isnan(cog_arr) & ~np.isnan(cur_arr), np.cos(np.radians(cog_arr - cur_arr)), 0.0)
    cur_diff  = np.abs(sog_v - cur_s)
    dark_gap  = np.log1p(np.maximum(dt_hr - 3.0, 0.0))

    # 18 sea-invariant channels (NO raw lat/lon/cog/rssi/dt_hr!)
    feats = np.column_stack([
        np.clip(sog_v, 0.0, 25.0) / 10.0,                                # 0: sog
        np.clip(dsog, -10.0, 10.0) / 5.0,                                # 1: dsog
        np.sin(dcog_rad),                                                # 2: sin_dcog
        np.cos(dcog_rad),                                                # 3: cos_dcog
        np.abs(signed_dcog) / 180.0,                                     # 4: abs_dcog
        np.log1p(np.clip(imp_sog, 0.0, 100.0)) / 3.0,                    # 5: imp_sog (event)
        np.log1p(np.clip(np.abs(imp_sog - sog_v), 0.0, 80.0)) / 3.0,     # 6: sog_mis (event)
        dark_gap / 2.5,                                                  # 7: dark_gap >3h (event)
        np.clip(dra_diff, -5.0, 5.0),                                    # 8: dra_diff (signed event)
        np.clip(dra_cum, -5.0, 5.0) / 2.0,                               # 9: dra_cum_shift
        np.log1p(np.clip(dim_jump, 0.0, 100.0)) / 3.0,                   # 10: dim_jump (event)
        drift_cos,                                                       # 11: drift_cos
        np.clip(cur_diff, 0.0, 15.0) / 5.0,                              # 12: cur_diff
        np.log1p(np.clip(b['shore'].fillna(0.0).values, 0.0, 500.0))/5., # 13: log_shore
        np.log1p(np.clip(dist_start_km, 0.0, 1000.0)) / 5.0,             # 14: log_dist_from_start
        b['nav7'].values,                                                # 15: nav7 fishing
        b['nav1'].values,                                                # 16: nav1 anchor
        b['nav2'].values,                                                # 17: nav2 NUC
    ]).astype(np.float32)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    EVENT_MAX_CH = [5, 6, 7, 10]
    N = len(ref_index)
    X_seq = np.zeros((N, feats.shape[1], max_len), dtype=np.float16)
    M_seq = np.zeros((N, max_len), dtype=np.float16)
    L_arr = np.zeros(N, dtype=np.int16)

    sid_map = {s: i for i, s in enumerate(ref_index)}
    sids    = b['ship_id'].values
    changes = np.flatnonzero(sids[1:] != sids[:-1]) + 1
    starts  = np.concatenate(([0], changes))
    ends    = np.concatenate((changes, [len(sids)]))

    for st, en in zip(starts, ends):
        row_i = sid_map.get(sids[st], -1)
        if row_i < 0:
            continue
        seg = feats[st:en]
        L_seg = len(seg)
        if L_seg > max_len:
            edges = np.linspace(0, L_seg, max_len + 1).round().astype(int)
            pooled = np.empty((max_len, feats.shape[1]), dtype=np.float32)
            for bi in range(max_len):
                s_b, e_b = edges[bi], max(edges[bi + 1], edges[bi] + 1)
                blk = seg[s_b:e_b]
                pooled[bi] = blk.mean(axis=0)
                for ec in EVENT_MAX_CH:
                    pooled[bi, ec] = blk[:, ec].max()
                pooled[bi, 8] = blk[np.argmax(np.abs(blk[:, 8])), 8]
            seg = pooled
            L_seg = max_len
        X_seq[row_i, :, :L_seg] = seg.T.astype(np.float16)
        M_seq[row_i, :L_seg]    = 1.0
        L_arr[row_i]            = L_seg

    np.savez(cache_p, X_seq=X_seq, M_seq=M_seq, L_arr=L_arr)
    del b, feats; gc.collect()
    print(f"[v11 Seq18ch] {split_name}: {X_seq.shape} | med_len={np.median(L_arr):.0f} | in {time.time()-t0:.1f}s")
    return X_seq, M_seq, L_arr

# ==============================================================================
# 2. LOAD CACHED TABULAR CONTEXT + STAGE-2 GRAPH FEATURES (Exact 202 Features)
# ==============================================================================
has_un   = os.path.exists(os.path.join(CACHE, 'unlabelled_kin.parquet'))
X_tr_kin = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet'))
X_te_kin = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet'))
X_un_kin = pd.read_parquet(os.path.join(CACHE, 'unlabelled_kin.parquet')) if has_un else None
geo_tr   = pd.read_parquet(os.path.join(CACHE, 'train_geo.parquet'))

X_tr_seq, M_tr_seq, L_tr_seq = extract_seq_tensors('train', X_tr_kin.index)
X_te_seq, M_te_seq, L_te_seq = extract_seq_tensors('test',  X_te_kin.index)

dkin_tr = pd.read_parquet(os.path.join(CACHE, 'train_v6_dkin.parquet'))
dkin_te = pd.read_parquet(os.path.join(CACHE, 'test_v6_dkin.parquet'))
dkin_un = load_opt('unlabelled_v6_dkin.parquet', X_un_kin.index) if has_un else None
pg_tr   = pd.read_parquet(os.path.join(CACHE, 'train_v6_pgraph.parquet'))
pg_bob  = pd.read_parquet(os.path.join(CACHE, 'bob_v6_pgraph.parquet'))

v8p_tr  = load_opt('train_v8_phys.parquet', X_tr_kin.index)
v8p_te  = load_opt('test_v8_phys.parquet',  X_te_kin.index)
v8p_un  = load_opt('unlabelled_v8_phys.parquet', X_un_kin.index) if has_un else None
r30_tr  = load_opt('train_v9_resamp30m.parquet', X_tr_kin.index)
r30_te  = load_opt('test_v9_resamp30m.parquet',  X_te_kin.index)
r30_un  = load_opt('unlabelled_v9_resamp30m.parquet', X_un_kin.index) if has_un else None
v10x_tr = load_v10x('train', X_tr_kin.index)
v10x_te = load_v10x('test',  X_te_kin.index)
v10x_un = load_v10x('unlabelled', X_un_kin.index) if has_un else None

SAFE_SPOOF_COLS = ['imp_sog_max', 'imp_sog_q99', 'sog_mismatch_mean', 'sog_mismatch_max',
                   'jump_35kn_cnt', 'jump_35kn_rate', 'teleport_cnt']
def load_safe_spoof(split_name, ref_index):
    fp = os.path.join(CACHE, f'{split_name}_v7_spoof.parquet')
    if os.path.exists(fp):
        df = pd.read_parquet(fp)
        return df[[c for c in SAFE_SPOOF_COLS if c in df.columns]].reindex(ref_index)
    return pd.DataFrame(index=ref_index)

v7_tr = load_safe_spoof('train', X_tr_kin.index)
v7_te = load_safe_spoof('test',  X_te_kin.index)
v7_un = load_safe_spoof('unlabelled', X_un_kin.index) if has_un else None

pc = pd.read_csv(os.path.join(DATA, 'port_calls.csv'), parse_dates=['arrival', 'departure']).sort_values(['ship_id', 'arrival'])
pc['stay_hr'] = (pc['departure'] - pc['arrival']).dt.total_seconds() / 3600.0
pc['sea_hr']  = (pc['arrival'] - pc.groupby('ship_id')['departure'].shift(1)).dt.total_seconds() / 3600.0
pc_feats = pc.groupby('ship_id').agg(
    pc_calls=('port_id', 'size'), pc_n_ports=('port_id', 'nunique'),
    stay_hr_mean=('stay_hr', 'mean'), stay_hr_max=('stay_hr', 'max'),
    sea_hr_mean=('sea_hr', 'mean'), sea_hr_max=('sea_hr', 'max'), sea_hr_std=('sea_hr', 'std'),
).astype(np.float32)

rh        = pd.read_csv(os.path.join(DATA, 'registry_history.csv'))
rh_pivot  = rh.groupby(['ship_id', 'field']).size().unstack(fill_value=0).add_prefix('rh_field_').astype(np.float32)
rh_cnt    = rh.groupby('ship_id').size()
lic_ships = set(pd.read_csv(os.path.join(DATA, 'licences.csv'))['ship_id'].unique())

vessels_df = pd.read_csv(os.path.join(DATA, 'vessels.csv'))
vessels_df['_reg_cnt'] = vessels_df['ship_id'].map(rh_cnt).fillna(0.0).astype(np.float32)
vessels_df['_has_lic'] = vessels_df['ship_id'].isin(lic_ships).astype(np.float32)
vessels_df['_no_imo']  = (vessels_df['has_imo'].fillna(0) == 0).astype(np.float32)
owner_stats = vessels_df.groupby('owner_id').agg(
    owner_fleet_size=('ship_id', 'size'), owner_missing_imo_frac=('_no_imo', 'mean'),
    owner_n_flags=('flag', 'nunique'), owner_vtype_nunique=('vessel_type', 'nunique'),
    owner_reg_chg_mean=('_reg_cnt', 'mean'), owner_lic_frac=('_has_lic', 'mean'),
).astype(np.float32)

vessels_i = vessels_df.set_index('ship_id')
labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')

pg_num_cols = ['pg_best_cnt', 'pg_min_dist', 'pg_rel_sog', 'pg_rel_cog', 'pg_slow_bins', 'pg_tow_bins']
DROP_CADENCE_COLS = ['n_pings', 'dt_hr_mean', 'dt_hr_std', 'dt_hr_max',
                     'uturn_cnt', 'spd_switch_cnt', 'total_abs_turn', 'net_signed_turn']

def build_tab(kin, rdv_f, rules_f, prdv_f, dec_f, swp_f, dkin, spf, v8p, r30, v10x, pg, rules_cols=None, dec_cols=None):
    idx = kin.index
    df  = kin.copy()
    for part in [
        load_opt(rdv_f, idx), load_opt(rules_f, idx, rules_cols), load_opt(prdv_f, idx),
        load_opt(dec_f, idx, dec_cols), load_opt(swp_f, idx),
        dkin.reindex(idx) if dkin is not None else pd.DataFrame(index=idx),
        spf.reindex(idx)  if spf  is not None else pd.DataFrame(index=idx),
        v8p.reindex(idx)  if v8p  is not None else pd.DataFrame(index=idx),
        r30.reindex(idx)  if r30  is not None else pd.DataFrame(index=idx),
        v10x.reindex(idx) if v10x is not None else pd.DataFrame(index=idx),
        pg[pg_num_cols].reindex(idx), pc_feats.reindex(idx), rh_pivot.reindex(idx).fillna(0.0),
    ]:
        new_c = [c for c in part.columns if c not in df.columns]
        if new_c:
            df = df.join(part[new_c], how='left')

    own_ids = vessels_i['owner_id'].reindex(idx)
    for oc in owner_stats.columns:
        df[oc] = own_ids.map(owner_stats[oc]).fillna(1.0 if oc == 'owner_fleet_size' else 0.0).astype(np.float32)
    for col in ['vessel_type', 'flag', 'length_m', 'gross_tonnage', 'year_built', 'has_imo']:
        df[f'v_{col}'] = vessels_i[col].reindex(idx)

    pids   = pg['best_partner_id'].reindex(idx).fillna('NONE').values
    p_len  = vessels_i['length_m'].reindex(pids).values
    p_vtyp = vessels_i['vessel_type'].reindex(pids).fillna('NONE').values
    p_flag = vessels_i['flag'].reindex(pids).fillna('NONE').values
    df['partner_vtype']     = pd.Series(p_vtyp, index=idx)
    df['partner_len_m']     = pd.Series(p_len, index=idx).astype(np.float32)
    df['partner_len_diff']  = np.abs(df['v_length_m'] - df['partner_len_m']).astype(np.float32)
    df['partner_len_rat']   = (df['v_length_m'] / np.maximum(df['partner_len_m'], 1.0)).astype(np.float32)
    df['same_flag_partner'] = (df['v_flag'].fillna('MISSING').astype(str).values == pd.Series(p_flag).fillna('NONE').astype(str).values).astype(np.float32)

    if 'r30_max_gap_hr' in df.columns:
        df['r30_dark_excess_hr'] = np.maximum(df['r30_max_gap_hr'].fillna(0.5) - 3.0, 0.0).astype(np.float32)

    df['len_mismatch']       = np.abs(df['ais_len_mean'] - df['v_length_m'])
    df['len_mismatch_ratio'] = df['len_mismatch'] / np.maximum(df['v_length_m'], 1.0)
    df['sog_iqr']            = df['sog_q90'] - df['sog_q10']
    df['sog_cv']             = df['sog_std'] / np.maximum(df['sog_mean'], 0.2)
    if 'swap_pair_cnt' in df.columns:
        df['has_swap_pair']  = (df['swap_pair_cnt'] > 0).astype(np.float32)
    if 'rdv_slow_cnt' in df.columns and 'rdv_cnt_2km' in df.columns:
        df['rdv_slow_ratio'] = df['rdv_slow_cnt'] / np.maximum(df['rdv_cnt_2km'], 1.0)
    if 'partner_max_nuc' in df.columns and 'partner_max_drf' in df.columns:
        df['rescue_signal']  = (df['rdv_cnt_2km'] > 0).astype(np.float32) * (df['partner_max_nuc'] + df['partner_max_drf'])
    if 'draught_shift_h2_h1' in df.columns:
        df['draught_abs_shift'] = np.abs(df['draught_shift_h2_h1'])
    if 'fish_spd_frac' in df.columns and 'nav_7_frac' in df.columns:
        df['fish_activity']  = df['fish_spd_frac'] + df['nav_7_frac']
        if 'lic_valid_frac' in df.columns:
            df['unlic_fish_score'] = df['fish_activity'] * (1.0 - df['lic_valid_frac'])
        if 'lic_valid_fish_frac' in df.columns:
            df['unlic_fish_ping_score'] = df['fish_activity'] * (1.0 - df['lic_valid_fish_frac'].fillna(0.0))
        if 'mpa_frac' in df.columns:
            df['mpa_fish_score']   = df['fish_activity'] * df['mpa_frac']
        if 'd_mpa_min' in df.columns:
            df['mpa_prox_fish']    = df['fish_activity'] / np.maximum(df['d_mpa_min'], 1.0)
    if 'reg_n_changes' in df.columns:
        df['sanctions_score'] = df['reg_n_changes'] * (1.5 - df['v_has_imo'].fillna(1.0))
    if 'survey_axis_R' in df.columns and 'straightness' in df.columns:
        df['survey_vs_straight'] = df['survey_axis_R'] - df['straightness']
    if 'r30_dark_excess_hr' in df.columns and 'shore_mean' in df.columns:
        df['dark_offshore_score'] = df['r30_dark_excess_hr'] * np.log1p(np.maximum(df['shore_mean'], 0.0))
    if 'slow_frac' in df.columns and 'port_dist_min' in df.columns:
        df['anchor_port_ratio']   = df['slow_frac'] / np.maximum(df['port_dist_min'], 0.5)

    return df.drop(columns=[c for c in DROP_CADENCE_COLS if c in df.columns])

rules_cols = pd.read_parquet(os.path.join(CACHE, 'test_v2_rules.parquet')).columns if os.path.exists(os.path.join(CACHE, 'test_v2_rules.parquet')) else None
dec_cols   = pd.read_parquet(os.path.join(CACHE, 'test_v3_decept.parquet')).columns if os.path.exists(os.path.join(CACHE, 'test_v3_decept.parquet')) else None

X_tr = build_tab(X_tr_kin, 'train_rdv.parquet', 'train_v2_rules.parquet', 'train_v2_prdv.parquet', 'train_v3_decept.parquet', 'train_v3_swap_pstate.parquet', dkin_tr, v7_tr, v8p_tr, r30_tr, v10x_tr, pg_tr)
X_te = build_tab(X_te_kin, 'bob_rdv.parquet',   'test_v2_rules.parquet',  'bob_v2_prdv.parquet',   'test_v3_decept.parquet',  'bob_v3_swap_pstate.parquet',   dkin_te, v7_te, v8p_te, r30_te, v10x_te, pg_bob)
X_un = build_tab(X_un_kin, 'bob_rdv.parquet',   'unlabelled_v2_rules.parquet', 'bob_v2_prdv.parquet', 'unlabelled_v3_decept.parquet', 'bob_v3_swap_pstate.parquet', dkin_un, v7_un, v8p_un, r30_un, v10x_un, pg_bob, rules_cols, dec_cols) if has_un else None

common_cols = list(X_tr.columns)
X_te = X_te.reindex(columns=common_cols)
if X_un is not None:
    X_un = X_un.reindex(columns=common_cols)

cat_cols = ['v_vessel_type', 'v_flag', 'partner_vtype']
dfs_all  = [X_tr, X_te] + ([X_un] if X_un is not None else [])
for c in cat_cols:
    cats = pd.Index(['MISSING'])
    for d in dfs_all:
        cats = cats.union(pd.Index(d[c].fillna('MISSING').astype(str).unique()))
    for d in dfs_all:
        d[c] = pd.Categorical(d[c].fillna('MISSING').astype(str), categories=cats)

num_cols_s1 = [c for c in X_tr.columns if c not in cat_cols]
for d in dfs_all:
    d[num_cols_s1] = d[num_cols_s1].replace([np.inf, -np.inf], np.nan).astype(np.float32)

# ==============================================================================
# 3. PAIR-SYNCED SPATIAL-CV FOLDS, FLEET WEIGHTS & STAGE-2 PARTNER PROPAGATION
# ==============================================================================
classes  = sorted(labels_df['label'].unique())
cls_to_i = {c: i for i, c in enumerate(classes)}
n_cls    = len(classes)
y = labels_df['label'].reindex(X_tr.index).map(cls_to_i).values

geo_tr_idx     = geo_tr.set_index('ship_id') if 'ship_id' in geo_tr.columns else geo_tr
geo_tr_aligned = geo_tr_idx.reindex(X_tr.index)
spatial_groups = KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(geo_tr_aligned[['lat', 'lon']].values)
sid_to_row     = {sid: i for i, sid in enumerate(X_tr.index)}
tr_partners    = pg_tr['best_partner_id'].reindex(X_tr.index).fillna('NONE').values
for _ in range(2):
    for i, pid in enumerate(tr_partners):
        if pid in sid_to_row:
            j = sid_to_row[pid]
            g_min = min(spatial_groups[i], spatial_groups[j])
            spatial_groups[i] = g_min; spatial_groups[j] = g_min

gkf    = GroupKFold(n_splits=5)
counts = np.bincount(y, minlength=n_cls)
cls_w  = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)

# Fleet-mix importance weights & expected Bay of Bengal priors
fleet_cols = ['v_vessel_type', 'v_length_m', 'v_gross_tonnage', 'v_year_built', 'v_has_imo']
X_fl = pd.concat([X_tr[fleet_cols], X_te[fleet_cols]], axis=0, ignore_index=True)
y_fl = np.concatenate([np.zeros(len(X_tr), dtype=np.int8), np.ones(len(X_te), dtype=np.int8)])
fl_m = lgb.LGBMClassifier(n_estimators=80, max_depth=3, num_leaves=7, learning_rate=0.05,
                          subsample=0.8, random_state=42, n_jobs=-1, verbose=-1)
fl_m.fit(X_fl, y_fl)
p_te_tr = np.clip(fl_m.predict_proba(X_tr[fleet_cols])[:, 1], 0.05, 0.95)
w_dom   = (p_te_tr / (1.0 - p_te_tr)) * (len(X_tr) / len(X_te))
w_dom   = np.clip(w_dom, 0.5, 2.0) ** 0.5
w_dom   = (w_dom / np.mean(w_dom)).astype(np.float32)
del X_fl, y_fl, fl_m; gc.collect()

vt_tr = vessels_i['vessel_type'].reindex(X_tr.index).fillna('NONE')
vt_te = vessels_i['vessel_type'].reindex(X_te.index).fillna('NONE')
p_c_given_vt = pd.crosstab(vt_tr, pd.Series(y, index=X_tr.index), normalize='index')
p_vt_te = vt_te.value_counts(normalize=True).reindex(p_c_given_vt.index, fill_value=0.0)
fleet_adj_priors = (p_c_given_vt.T @ p_vt_te).reindex(range(n_cls), fill_value=0.0).values
fleet_adj_priors = fleet_adj_priors / fleet_adj_priors.sum()

# Fast Stage-1 LGB (~25s) to get leak-free clean_w + partner_p1_* + gear_mismatch_score
def run_fast_lgb(Xtr, ytr, wvec, Xte, Xun=None, seed=42, leaves=31, lr=0.06, rounds=900, es=45):
    oof = np.zeros((len(Xtr), n_cls), dtype=np.float64)
    pt  = np.zeros((len(Xte), n_cls), dtype=np.float64)
    pu  = np.zeros((len(Xun), n_cls), dtype=np.float64) if Xun is not None else None
    P = dict(objective='multiclass', num_class=n_cls, learning_rate=lr, num_leaves=leaves,
             min_child_samples=20, feature_fraction=0.65, bagging_fraction=0.80, bagging_freq=1,
             lambda_l1=0.8, lambda_l2=4.0, verbose=-1, n_jobs=-1, seed=seed)
    for _, (tr_i, va_i) in enumerate(gkf.split(Xtr, ytr, groups=spatial_groups)):
        m = lgb.train(P, lgb.Dataset(Xtr.iloc[tr_i], ytr[tr_i], weight=wvec[tr_i]), rounds,
                      valid_sets=[lgb.Dataset(Xtr.iloc[va_i], ytr[va_i])],
                      callbacks=[lgb.early_stopping(es, verbose=False)])
        oof[va_i] = m.predict(Xtr.iloc[va_i], num_iteration=m.best_iteration)
        pt       += m.predict(Xte, num_iteration=m.best_iteration) / 5.0
        if Xun is not None:
            pu   += m.predict(Xun, num_iteration=m.best_iteration) / 5.0
    return oof, pt, pu

oof_p1, _, _ = run_fast_lgb(X_tr, y, cls_w[y], X_te, seed=42, leaves=31, lr=0.07, rounds=700, es=40)
clean_w = np.where((oof_p1.argmax(1) != y) & (oof_p1.max(1) > 0.88), 0.15, 1.0).astype(np.float32)
w_lgb   = cls_w[y] * clean_w * w_dom
s1_oof, s1_pt, s1_pu = run_fast_lgb(X_tr, y, w_lgb, X_te, Xun=X_un, seed=2026, leaves=63, lr=0.04, rounds=1500, es=60)
print(f"[Stage-1 Partner Context] OOF={f1_score(y, s1_oof.argmax(1), average='macro'):.5f} | Noise downweighted={(clean_w<1.0).sum()}")

tr_prob_df = pd.DataFrame(s1_oof, index=X_tr.index, columns=[f'p1_{c}' for c in classes]).astype(np.float32)
bob_parts  = [pd.DataFrame(s1_pt, index=X_te.index, columns=[f'p1_{c}' for c in classes])]
if s1_pu is not None:
    bob_parts.append(pd.DataFrame(s1_pu, index=X_un.index, columns=[f'p1_{c}' for c in classes]))
bob_prob_df = pd.concat(bob_parts, axis=0).astype(np.float32)
bob_prob_df = bob_prob_df[~bob_prob_df.index.duplicated(keep='first')]

kp_cols = [f'p1_{c}' for c in [
    'fuel_transfer', 'catch_transshipment', 'rescue_assist', 'identity_swap',
    'drifting_breakdown', 'rendezvous_wait', 'sanctions_tanker', 'trawling', 'longlining', 'purse_seining'
] if f'p1_{c}' in tr_prob_df.columns]

def add_s2(X_base, self_probs_df, partner_ids, sea_probs_df):
    df = X_base.copy()
    sp = self_probs_df.reindex(df.index).fillna(0.0)
    p_lookup = sea_probs_df[kp_cols].reindex(partner_ids).fillna(0.0).values
    for idx_k, col_k in enumerate(kp_cols):
        df[f'partner_{col_k}'] = p_lookup[:, idx_k].astype(np.float32)
    gear_cols = [c for c in df.columns if c.startswith('lic_gear_')]
    trawl_g = [c for c in gear_cols if 'trawl' in c.lower()]
    long_g  = [c for c in gear_cols if 'long' in c.lower()]
    purse_g = [c for c in gear_cols if 'purse' in c.lower() or 'seine' in c.lower()]
    df['gear_mismatch_score'] = (
        sp['p1_trawling']      * (1.0 - (df[trawl_g].max(axis=1).fillna(0.0) if trawl_g else 0.0)) +
        sp['p1_longlining']    * (1.0 - (df[long_g].max(axis=1).fillna(0.0)  if long_g  else 0.0)) +
        sp['p1_purse_seining'] * (1.0 - (df[purse_g].max(axis=1).fillna(0.0) if purse_g else 0.0))
    ).astype(np.float32)
    return df

X_tr_s2 = add_s2(X_tr, tr_prob_df, pg_tr['best_partner_id'].reindex(X_tr.index).fillna('NONE').values, tr_prob_df)
X_te_s2 = add_s2(X_te, bob_prob_df, pg_bob['best_partner_id'].reindex(X_te.index).fillna('NONE').values, bob_prob_df)
del X_un, X_un_kin, dkin_un, v7_un, v8p_un, r30_un, v10x_un; gc.collect()

num_cols = [c for c in X_tr_s2.columns if c not in cat_cols]
for d in (X_tr_s2, X_te_s2):
    d[num_cols] = d[num_cols].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    for c in cat_cols:
        d[c] = d[c].astype(str)
print(f"[v11 Full Tabular Context] Train {X_tr_s2.shape} | Test {X_te_s2.shape}")

# Smooth neural sample weights (noise-filtered + fleet-weighted + power=0.60 class balance)
w_nn = ((cls_w[y] ** 0.60) * clean_w * w_dom).astype(np.float32)
w_nn = w_nn / np.mean(w_nn)

# ==============================================================================
# 4. AUDITED ARCHITECTURE: ChannelLayerNorm + MultiScale ResNet1D + Packed BiGRU
# ==============================================================================
class ChannelLayerNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)
    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)

class ResBlock1D(nn.Module):
    def __init__(self, c_in, c_out, k=5, dilation=1, drop=0.15):
        super().__init__()
        pad = (k - 1) * dilation // 2
        self.conv1 = nn.Conv1d(c_in, c_out, k, padding=pad, dilation=dilation, bias=False)
        self.ln1   = ChannelLayerNorm(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, k, padding=pad, dilation=dilation, bias=False)
        self.ln2   = ChannelLayerNorm(c_out)
        self.drop  = nn.Dropout(drop)
        self.skip  = nn.Conv1d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()
        self.se    = nn.Sequential(
            nn.Linear(c_out, c_out // 4), nn.SiLU(),
            nn.Linear(c_out // 4, c_out), nn.Sigmoid()
        )

    def forward(self, x, mask):
        h = F.silu(self.ln1(self.conv1(x))) * mask
        h = self.drop(h)
        h = self.ln2(self.conv2(h)) * mask
        denom = mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        w = self.se((h.sum(dim=2, keepdim=True) / denom).squeeze(-1)).unsqueeze(-1)
        return F.silu(h * w + self.skip(x)) * mask

class TabResBlock(nn.Module):
    def __init__(self, dim, drop=0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(dim, dim), nn.Dropout(drop),
        )
    def forward(self, x):
        return x + self.block(x)

class DarkFleetMultiModalNetV2(nn.Module):
    def __init__(self, seq_ch, tab_dim, n_cls=18, drop=0.25):
        super().__init__()
        self.stem3   = nn.Conv1d(seq_ch, 32, kernel_size=3, padding=1, bias=False)
        self.stem5   = nn.Conv1d(seq_ch, 32, kernel_size=5, padding=2, bias=False)
        self.stem7   = nn.Conv1d(seq_ch, 32, kernel_size=7, padding=3, bias=False)
        self.stem_ln = ChannelLayerNorm(96)

        self.res1 = ResBlock1D(96, 128, k=5, dilation=1, drop=0.15)
        self.res2 = ResBlock1D(128, 128, k=5, dilation=2, drop=0.15)
        self.res3 = ResBlock1D(128, 160, k=3, dilation=4, drop=0.15)

        self.gru     = nn.GRU(160, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.20)
        self.attn_fc = nn.Sequential(nn.Linear(256, 64), nn.Tanh(), nn.Linear(64, 1))

        self.seq_proj     = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.SiLU(), nn.Dropout(drop))
        self.seq_aux_head = nn.Linear(256, n_cls)

        self.tab_in   = nn.Sequential(nn.Linear(tab_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(drop))
        self.tab_res1 = TabResBlock(256, drop=drop)
        self.tab_res2 = TabResBlock(256, drop=drop)

        self.fuse     = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.SiLU())
        self.ms_drops = nn.ModuleList([nn.Dropout(0.15 + 0.05 * i) for i in range(5)])
        self.head     = nn.Linear(256, n_cls)

    def forward(self, x_seq, mask, lengths, x_tab):
        L = x_seq.shape[2]
        m = mask.unsqueeze(1)
        h = torch.cat([self.stem3(x_seq), self.stem5(x_seq), self.stem7(x_seq)], dim=1)
        h = F.silu(self.stem_ln(h)) * m
        h = self.res3(self.res2(self.res1(h, m), m), m)

        # Packed BiGRU: backward pass starts at exact real final ping (zero padding drift!)
        lengths_cpu = lengths.clamp(min=1, max=L).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            h.transpose(1, 2), lengths_cpu, batch_first=True, enforce_sorted=False
        )
        g_packed, _ = self.gru(packed)
        g_out, _ = nn.utils.rnn.pad_packed_sequence(g_packed, batch_first=True, total_length=L)
        g_out = g_out * mask.unsqueeze(-1)

        attn_logits = self.attn_fc(g_out).squeeze(-1).masked_fill(mask < 0.5, -1e4)
        attn_w = torch.softmax(attn_logits, dim=1) * mask
        attn_w = attn_w / attn_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        seq_attn = torch.bmm(attn_w.unsqueeze(1), g_out).squeeze(1)

        seq_max = g_out.masked_fill(mask.unsqueeze(-1) < 0.5, -1e4).max(dim=1).values
        seq_max = seq_max * (mask.sum(dim=1, keepdim=True) > 0.5).to(seq_max.dtype)

        seq_emb    = self.seq_proj(torch.cat([seq_attn, seq_max], dim=1))
        aux_logits = self.seq_aux_head(seq_emb)

        t_emb  = self.tab_res2(self.tab_res1(self.tab_in(x_tab)))
        f      = self.fuse(torch.cat([seq_emb, t_emb], dim=1))
        logits = sum(self.head(d(f)) for d in self.ms_drops) / len(self.ms_drops)
        return logits, aux_logits

CONT_CH = [0, 1, 2, 3, 4, 11, 12, 13, 14]  # NEVER add noise to sparse event or binary nav channels!

def apply_traj_aug_v2(x_seq, mask, x_tab):
    keep = (torch.rand_like(mask) > 0.08)
    keep[:, 0] = True
    # Protect rare dark_gap (ch 7) and dim_jump (ch 10) spikes from ever being erased!
    keep = keep | (x_seq[:, 7, :] > 0.05) | (x_seq[:, 10, :] > 0.05)
    m_aug = mask * keep.to(mask.dtype)
    x_aug = x_seq.clone()
    x_aug[:, CONT_CH, :] = x_aug[:, CONT_CH, :] + torch.randn_like(x_aug[:, CONT_CH, :]) * 0.02
    x_aug = x_aug * m_aug.unsqueeze(1)
    t_aug = x_tab + torch.randn_like(x_tab) * 0.03
    return x_aug, m_aug, t_aug

# ==============================================================================
# 5. TRAIN 2-SEED x 5-FOLD MULTIMODAL MODELS (TOP-2 CHECKPOINT AVERAGING)
# ==============================================================================
SEEDS      = [2026, 777]
EPOCHS     = 22
BATCH_SIZE = 128

meds      = X_tr_s2[num_cols].median()
X_tr_nraw = X_tr_s2[num_cols].fillna(meds).fillna(0.0).values.astype(np.float32)
X_te_nraw = X_te_s2[num_cols].fillna(meds).fillna(0.0).values.astype(np.float32)
tr_cats   = X_tr_s2[cat_cols]
te_cats   = X_te_s2[cat_cols]

oof_nn     = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_nn      = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
oof_nn_aux = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_nn_aux  = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)

def predict_loader(model, dl):
    model.eval()
    pm, pa = [], []
    with torch.no_grad():
        for bx_s, bm_s, bl_s, bx_t in dl:
            with get_amp_ctx(use_amp):
                lg, ax = model(bx_s.to(device).float(), bm_s.to(device).float(), bl_s.long(), bx_t.to(device).float())
            pm.append(torch.softmax(lg.float(), dim=1).cpu().numpy())
            pa.append(torch.softmax(ax.float(), dim=1).cpu().numpy())
    return np.vstack(pm), np.vstack(pa)

for seed in SEEDS:
    seed_everything(seed)
    s_oof     = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
    s_pt      = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
    s_oof_aux = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
    s_pt_aux  = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)

    for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_s2, y, groups=spatial_groups)):
        ft0 = time.time()
        qt = QuantileTransformer(n_quantiles=500, output_distribution='normal', random_state=seed + fold)
        try:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=35)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)

        T_tr = np.hstack([qt.fit_transform(X_tr_nraw[tr_i]), ohe.fit_transform(tr_cats.iloc[tr_i])]).astype(np.float32)
        T_va = np.hstack([qt.transform(X_tr_nraw[va_i]),     ohe.transform(tr_cats.iloc[va_i])]).astype(np.float32)
        T_te = np.hstack([qt.transform(X_te_nraw),           ohe.transform(te_cats)]).astype(np.float32)

        tr_ds = TensorDataset(
            torch.from_numpy(X_tr_seq[tr_i]), torch.from_numpy(M_tr_seq[tr_i]),
            torch.from_numpy(L_tr_seq[tr_i]), torch.from_numpy(T_tr),
            torch.from_numpy(y[tr_i]).long(), torch.from_numpy(w_nn[tr_i])
        )
        va_ds = TensorDataset(torch.from_numpy(X_tr_seq[va_i]), torch.from_numpy(M_tr_seq[va_i]),
                              torch.from_numpy(L_tr_seq[va_i]), torch.from_numpy(T_va))
        te_ds = TensorDataset(torch.from_numpy(X_te_seq),       torch.from_numpy(M_te_seq),
                              torch.from_numpy(L_te_seq),       torch.from_numpy(T_te))

        tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=use_amp, drop_last=True)
        va_dl = DataLoader(va_ds, batch_size=256,        shuffle=False, num_workers=0, pin_memory=use_amp)
        te_dl = DataLoader(te_ds, batch_size=256,        shuffle=False, num_workers=0, pin_memory=use_amp)

        model  = DarkFleetMultiModalNetV2(X_tr_seq.shape[1], T_tr.shape[1], n_cls=n_cls, drop=0.25).to(device)
        opt    = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=3e-5)
        scaler = make_scaler(use_amp)

        top_ckpts = []  # keeps top-2 (val_f1, state_dict)
        for ep in range(EPOCHS):
            model.train()
            for bx_s, bm_s, bl_s, bx_t, by, bw in tr_dl:
                bx_s = bx_s.to(device, non_blocking=True).float()
                bm_s = bm_s.to(device, non_blocking=True).float()
                bx_t = bx_t.to(device, non_blocking=True).float()
                by   = by.to(device, non_blocking=True)
                bw   = bw.to(device, non_blocking=True)

                bx_s, bm_s, bx_t = apply_traj_aug_v2(bx_s, bm_s, bx_t)
                opt.zero_grad(set_to_none=True)
                with get_amp_ctx(use_amp):
                    logits, aux = model(bx_s, bm_s, bl_s.long(), bx_t)
                    loss_m = (F.cross_entropy(logits, by, reduction='none', label_smoothing=0.05) * bw).mean()
                    loss_a = (F.cross_entropy(aux,    by, reduction='none', label_smoothing=0.05) * bw).mean()
                    loss   = loss_m + 0.25 * loss_a
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            sched.step()

            if ep >= 5 or ep == EPOCHS - 1:
                va_p, _ = predict_loader(model, va_dl)
                f1 = f1_score(y[va_i], va_p.argmax(1), average='macro')
                if len(top_ckpts) < 2 or f1 > top_ckpts[-1][0]:
                    st_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    top_ckpts.append((f1, st_cpu))
                    top_ckpts.sort(key=lambda x: -x[0])
                    top_ckpts = top_ckpts[:2]

        # Average probabilities across Top-2 checkpoints (0.60 / 0.40) for smoother rare-class calibration
        ckpt_w = [0.60, 0.40] if len(top_ckpts) == 2 else [1.0]
        f_va_p, f_va_a = np.zeros((len(va_i), n_cls)), np.zeros((len(va_i), n_cls))
        f_te_p, f_te_a = np.zeros((len(X_te_s2), n_cls)), np.zeros((len(X_te_s2), n_cls))
        for w_ck, (_, st_cpu) in zip(ckpt_w, top_ckpts):
            model.load_state_dict({k: v.to(device) for k, v in st_cpu.items()})
            vp, va = predict_loader(model, va_dl)
            tp, ta = predict_loader(model, te_dl)
            f_va_p += w_ck * vp; f_va_a += w_ck * va
            f_te_p += w_ck * tp; f_te_a += w_ck * ta

        s_oof[va_i]     = f_va_p
        s_oof_aux[va_i] = f_va_a
        s_pt           += f_te_p / 5.0
        s_pt_aux       += f_te_a / 5.0
        f_top2_f1 = f1_score(y[va_i], f_va_p.argmax(1), average='macro')
        print(f"  [Seed {seed} | Fold {fold+1}/5] Top1={top_ckpts[0][0]:.5f} | Top2-Avg={f_top2_f1:.5f} | {time.time()-ft0:.1f}s")

        del model, opt, sched, scaler, tr_ds, va_ds, te_ds, tr_dl, va_dl, te_dl, top_ckpts
        if use_amp:
            torch.cuda.empty_cache()
        gc.collect()

    print(f"[Seed {seed} Complete] Multimodal OOF={f1_score(y, s_oof.argmax(1), average='macro'):.5f} | Seq-Only Aux OOF={f1_score(y, s_oof_aux.argmax(1), average='macro'):.5f}")
    oof_nn     += s_oof     / len(SEEDS)
    pt_nn      += s_pt      / len(SEEDS)
    oof_nn_aux += s_oof_aux / len(SEEDS)
    pt_nn_aux  += s_pt_aux  / len(SEEDS)

nn_raw_f1  = f1_score(y, oof_nn.argmax(1), average='macro')
aux_raw_f1 = f1_score(y, oof_nn_aux.argmax(1), average='macro')
print(f"\n[v11 PyTorch 2-Seed x 5-Fold] Multimodal Raw OOF: {nn_raw_f1:.5f} | Pure Sequence Aux OOF: {aux_raw_f1:.5f}")
np.savez(os.path.join(CACHE, 'v11_seq_oof_pt.npz'), oof=oof_nn, pt=pt_nn, oof_aux=oof_nn_aux, pt_aux=pt_nn_aux)

# ==============================================================================
# 6. TEMPERATURE-ALIGNED LINEAR / GEOMETRIC SUPER-ENSEMBLE (v11 Neural + v10 Trees)
# ==============================================================================
def blend_probs(p_nn, p_tree, w_nn, gamma=1.0, mode='linear'):
    qn = np.power(np.clip(p_nn, 1e-7, 1.0), gamma)
    qn = qn / qn.sum(axis=1, keepdims=True)
    qt = np.clip(p_tree, 1e-7, 1.0)
    qt = qt / qt.sum(axis=1, keepdims=True)
    if mode == 'geom':
        out = np.power(qn, w_nn) * np.power(qt, 1.0 - w_nn)
        return out / out.sum(axis=1, keepdims=True)
    return w_nn * qn + (1.0 - w_nn) * qt

v10_npz = os.path.join(CACHE, 'v10_final_oof_pt.npz')
v10_d   = np.load(v10_npz) if os.path.exists(v10_npz) else None
oof_ens, pt_ens = oof_nn, pt_nn

if v10_d is not None and v10_d['oof'].shape == oof_nn.shape:
    base_v10_f1 = f1_score(y, v10_d['oof'].argmax(1), average='macro')
    best_f1, best_cfg = base_v10_f1, (0.0, 1.0, 'linear')
    for mode in ('linear', 'geom'):
        for gamma in (0.80, 1.00, 1.20):
            for w_nn in np.linspace(0.05, 0.55, 21):
                cand = blend_probs(oof_nn, v10_d['oof'], w_nn, gamma=gamma, mode=mode)
                sc = f1_score(y, cand.argmax(1), average='macro')
                if sc > best_f1:
                    best_f1, best_cfg = sc, (w_nn, gamma, mode)
    w_nn_opt, gamma_opt, mode_opt = best_cfg
    oof_ens = blend_probs(oof_nn, v10_d['oof'], w_nn_opt, gamma=gamma_opt, mode=mode_opt)
    pt_ens  = blend_probs(pt_nn,  v10_d['pt'],  w_nn_opt, gamma=gamma_opt, mode=mode_opt)
    print(f"\n[v11 Super-Ensemble] mode={mode_opt} | w_nn={w_nn_opt:.2f} | gamma={gamma_opt:.2f}")
    print(f"  v10 Raw OOF: {base_v10_f1:.5f}  -->  v11 Neural+Tree Raw OOF: {best_f1:.5f} (delta {best_f1 - base_v10_f1:+.5f})")

# Nested OOF Calibration with shrinkage
def fit_class_mults(probs, y_true):
    mults   = np.ones(probs.shape[1], dtype=np.float64)
    best_f1 = f1_score(y_true, probs.argmax(1), average='macro')
    grid    = np.linspace(0.55, 1.85, 27)
    for _ in range(3):
        for c in range(probs.shape[1]):
            best_m = mults[c]
            for m in grid:
                mults[c] = m
                sc = f1_score(y_true, (probs * mults).argmax(1), average='macro')
                if sc > best_f1 + 1e-5:
                    best_f1, best_m = sc, m
            mults[c] = best_m
    return mults

raw_f1 = f1_score(y, oof_ens.argmax(1), average='macro')
raw_fold_mults = [fit_class_mults(oof_ens[tr_i], y[tr_i]) for _, (tr_i, va_i) in enumerate(gkf.split(X_tr_s2, y, groups=spatial_groups))]

best_sh, cal_f1, best_oof_cal, best_f_mults = 1.0, raw_f1, oof_ens.argmax(1), [np.ones(n_cls)] * 5
for sh in (1.0, 0.85, 0.70):
    oof_c, sh_mults = np.zeros(len(y), dtype=int), []
    for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_s2, y, groups=spatial_groups)):
        fm = sh * raw_fold_mults[fold] + (1.0 - sh) * 1.0
        sh_mults.append(fm)
        oof_c[va_i] = (oof_ens[va_i] * fm).argmax(1)
    sc = f1_score(y, oof_c, average='macro')
    if sc > cal_f1:
        best_sh, cal_f1, best_oof_cal, best_f_mults = sh, sc, oof_c, sh_mults

print(f"[v11 Nested Calib]   shrink={best_sh:.2f} | Spatial-CV Macro-F1: {cal_f1:.5f} (delta {cal_f1 - raw_f1:+.5f})")
use_cal     = cal_f1 > raw_f1
final_mults = np.mean(best_f_mults, axis=0) if use_cal else np.ones(n_cls)
np.savez(os.path.join(CACHE, 'v11_super_oof_pt.npz'), oof=oof_ens, pt=pt_ens, mults=final_mults)

print("\n=== v11 SUPER-ENSEMBLE PER-CLASS SPATIAL-CV F1 ===")
print(classification_report(y, best_oof_cal if use_cal else oof_ens.argmax(1), target_names=classes, digits=4))

# ==============================================================================
# 7. SAVE ALIGNED PURE & PROTECTED s10-FUSED SUBMISSIONS + FULL SAFETY AUDIT
# ==============================================================================
Q_ours = pt_ens * final_mults
Q_ours = Q_ours / np.maximum(Q_ours.sum(axis=1, keepdims=True), 1e-12)
preds_pure = Q_ours.argmax(1)

S10_PATH = find_csv('submission_10_c.csv')
S7_PATH  = find_csv('submission_07_c.csv')

if S10_PATH is not None:
    s10_raw = pd.read_csv(S10_PATH)
    orig_id_order = s10_raw['id'].values
    s10_lbl = s10_raw.set_index('id')['label'].reindex(X_te_s2.index)
    assert s10_lbl.isna().sum() == 0, "ID mismatch with submission_10_c.csv!"
    s10_idx = s10_lbl.map(cls_to_i).values

    s7_idx = None
    if S7_PATH is not None:
        s7_lbl = pd.read_csv(S7_PATH).set_index('id')['label'].reindex(X_te_s2.index)
        if s7_lbl.isna().sum() == 0:
            s7_idx = s7_lbl.map(cls_to_i).values

    Q_friend = np.zeros_like(Q_ours)
    Q_friend[np.arange(len(s10_idx)), s10_idx] = 1.0

    def apply_protected_fusion(beta):
        cand = ((1.0 - beta) * Q_ours + beta * Q_friend).argmax(1)
        blocked = 0
        if s7_idx is not None:
            chg_s7 = (s7_idx != s10_idx)
            margin = Q_ours[np.arange(len(s10_idx)), cand] - Q_ours[np.arange(len(s10_idx)), s10_idx]
            guard  = chg_s7 & (cand == s7_idx) & (margin < 0.65)
            blocked = int(guard.sum())
            cand[guard] = s10_idx[guard]
        return cand, blocked

    best_beta, best_diff = 0.34, 999.0
    for b in np.linspace(0.22, 0.48, 53):
        cand_b, _ = apply_protected_fusion(b)
        ovr = (cand_b != s10_idx).mean()
        if abs(ovr - 0.075) < best_diff:
            best_diff, best_beta = abs(ovr - 0.075), b
    preds_fused, n_blocked = apply_protected_fusion(best_beta)

    for arr, fname in [(preds_pure, 'submission_v11_seq_tree_pure.csv'),
                       (preds_fused, 'submission_v11_seq_tree_FUSED.csv')]:
        s = pd.Series(np.array(classes)[arr], index=X_te_s2.index).reindex(orig_id_order)
        out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
        assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
        out.to_csv(os.path.join(DATA, fname), index=False)

    print(f"\n=== v11 PRE-SUBMISSION SAFETY AUDIT ===")
    print(f"Pure vs s10 (0.3826):  {(preds_pure==s10_idx).mean()*100:.2f}%")
    print(f"FUSED vs s10 (0.3826): {(preds_fused==s10_idx).mean()*100:.2f}% ({(preds_fused!=s10_idx).sum()} overrides, beta={best_beta:.3f}, s7-reverts blocked={n_blocked})")

    audit = pd.DataFrame({
        'fleet_exp_15k': (fleet_adj_priors * 15000).round(0).astype(int),
        's10_03826':     pd.Series(np.array(classes)[s10_idx]).value_counts().reindex(classes, fill_value=0).values,
        'v11_pure':      pd.Series(np.array(classes)[preds_pure]).value_counts().reindex(classes, fill_value=0).values,
        'v11_FUSED':     pd.Series(np.array(classes)[preds_fused]).value_counts().reindex(classes, fill_value=0).values,
    }, index=classes)
    audit['fused_minus_s10'] = audit['v11_FUSED'] - audit['s10_03826']
    print("\n=== v11 CLASS DISTRIBUTION AUDIT ===")
    print(audit.to_string())

    ovr_mask = preds_fused != s10_idx
    print("\n=== TOP 15 HIGH-CONFIDENCE OVERRIDES (s10 -> v11_FUSED) ===")
    print(pd.DataFrame({
        'from_s10': np.array(classes)[s10_idx[ovr_mask]],
        'to_v11':   np.array(classes)[preds_fused[ovr_mask]],
    }).value_counts().head(15).to_string())

    print("\nSaved:\n  1. submission_v11_seq_tree_pure.csv\n  2. submission_v11_seq_tree_FUSED.csv")
else:
    sub = pd.DataFrame({'id': X_te_s2.index, 'label': np.array(classes)[preds_pure]})
    sub.to_csv(os.path.join(DATA, 'submission_v11_seq_tree_pure.csv'), index=False)
    print("\nSaved: submission_v11_seq_tree_pure.csv")

print(f"Total runtime: {(time.time()-T_START)/60:.1f} min")