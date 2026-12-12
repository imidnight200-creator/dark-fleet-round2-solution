r"""
Dark Fleet Round 2 - v12 GRANDMASTER FINAL (Sequence Motifs + Relational/2-Hop Graph +
Within-Fold Owner TE + Uncapped Bagging/GBDT + All-18-Class Saerens-Aligned BoB Self-Training)
Runtime: ~12-16 min on Windows CPU + RTX 4050
Save in: D:\ml project round 2\run_v12_grandmaster_final.py
Run: & "C:\Users\NISHI\AppData\Local\Programs\Python\Python311\python.exe" -u "D:\ml project round 2\run_v12_grandmaster_final.py" 2>&1 | Tee-Object -FilePath "D:\ml project round 2\v12_log.txt"
"""
import os, gc, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, classification_report

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings('ignore')
T_START = time.time()

DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")
os.makedirs(CACHE, exist_ok=True)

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

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def norm_p(P):
    P = np.asarray(P, dtype=np.float64)
    P = np.nan_to_num(P, nan=1.0 / P.shape[1], posinf=1.0, neginf=0.0)
    P = np.clip(P, 1e-7, 1.0)
    return P / P.sum(axis=1, keepdims=True)

def fast_macro_f1(y_true, y_pred, n_cls=18):
    cm = np.bincount(y_true * n_cls + y_pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    return float(np.where(denom > 0, (2.0 * tp) / denom, 0.0).mean())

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
# 1. EXTRACT 29 SEQUENCE-MOTIF FEATURES FROM CACHED 18-CH TENSORS (~2s)
# ==============================================================================
SEQ_LEN = 160

def load_or_build_seq18(split_name, ref_index, max_len=SEQ_LEN):
    cache_p = os.path.join(CACHE, f'{split_name}_v11_seq{max_len}_18ch.npz')
    if os.path.exists(cache_p):
        d = np.load(cache_p)
        if len(d['X_seq']) == len(ref_index):
            return d['X_seq'], d['M_seq']

    pq_path = os.path.join(DATA, f'{split_name}_pings.parquet')
    if not os.path.exists(pq_path):
        return None, None

    t0 = time.time()
    p = pd.read_parquet(
        pq_path,
        columns=['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'nav_status',
                 'draught', 'current_speed', 'current_dir', 'dist_shore_km', 'dim_bow', 'dim_stern']
    ).drop_duplicates(['ship_id', 'ts'])
    p['tbin'] = (p['ts'] // 1800).astype(np.int64)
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
        lat=('lat', 'mean'), lon=('lon', 'mean'), sog=('sog', 'mean'),
        sin_c=('_sin_c', 'mean'), cos_c=('_cos_c', 'mean'),
        dra=('draught', 'mean'), cur_s=('current_speed', 'mean'),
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
    dsog    = np.where(same, sog_v - np.roll(sog_v, 1), 0.0)

    prev_cog    = np.roll(cog_arr, 1)
    both_cog    = same & ~np.isnan(cog_arr) & ~np.isnan(prev_cog)
    signed_dcog = np.where(both_cog, ((cog_arr - prev_cog + 180.0) % 360.0) - 180.0, 0.0)
    dcog_rad    = np.radians(signed_dcog)

    dra_v     = b['dra'].values
    dra_prev  = np.roll(dra_v, 1)
    dra_diff  = np.where(same & ~np.isnan(dra_v) & ~np.isnan(dra_prev), dra_v - dra_prev, 0.0)
    dra_first = b.groupby('ship_id', sort=False)['dra'].transform('first').values
    dra_cum   = np.where(~np.isnan(dra_v) & ~np.isnan(dra_first), dra_v - dra_first, 0.0)

    dim_v    = b['dim_tot'].values
    dim_prev = np.roll(dim_v, 1)
    dim_jump = np.where(same & ~np.isnan(dim_v) & ~np.isnan(dim_prev), np.abs(dim_v - dim_prev), 0.0)

    lat0 = b.groupby('ship_id', sort=False)['lat'].transform('first').values
    lon0 = b.groupby('ship_id', sort=False)['lon'].transform('first').values
    dist_start_km = hav_km(lat0, lon0, b['lat'].values, b['lon'].values)

    cur_s     = b['cur_s'].fillna(0.0).values
    drift_cos = np.where(~np.isnan(cog_arr) & ~np.isnan(cur_arr), np.cos(np.radians(cog_arr - cur_arr)), 0.0)
    cur_diff  = np.abs(sog_v - cur_s)
    dark_gap  = np.log1p(np.maximum(dt_hr - 3.0, 0.0))

    feats = np.column_stack([
        np.clip(sog_v, 0.0, 25.0) / 10.0,
        np.clip(dsog, -10.0, 10.0) / 5.0,
        np.sin(dcog_rad),
        np.cos(dcog_rad),
        np.abs(signed_dcog) / 180.0,
        np.log1p(np.clip(imp_sog, 0.0, 100.0)) / 3.0,
        np.log1p(np.clip(np.abs(imp_sog - sog_v), 0.0, 80.0)) / 3.0,
        dark_gap / 2.5,
        np.clip(dra_diff, -5.0, 5.0),
        np.clip(dra_cum, -5.0, 5.0) / 2.0,
        np.log1p(np.clip(dim_jump, 0.0, 100.0)) / 3.0,
        drift_cos,
        np.clip(cur_diff, 0.0, 15.0) / 5.0,
        np.log1p(np.clip(b['shore'].fillna(0.0).values, 0.0, 500.0)) / 5.0,
        np.log1p(np.clip(dist_start_km, 0.0, 1000.0)) / 5.0,
        b['nav7'].values,
        b['nav1'].values,
        b['nav2'].values,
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
    print(f"[Cache Built] {split_name}_v11_seq160_18ch.npz in {time.time()-t0:.1f}s")
    return X_seq, M_seq

def extract_seq_motifs(split_name, ref_index):
    X_s, M_s = load_or_build_seq18(split_name, ref_index)
    if X_s is None:
        return pd.DataFrame(index=ref_index)
    X = X_s.astype(np.float32)
    M = (M_s > 0.5)
    cnt     = M.sum(axis=1).astype(np.float32)
    denom   = np.maximum(cnt, 1.0)
    has_seq = (cnt > 0.5).astype(np.float32)

    def m_mean(ch):
        return (np.where(M, X[:, ch, :], 0.0).sum(axis=1) / denom) * has_seq
    def m_max(ch):
        return np.where(cnt > 0, np.where(M, X[:, ch, :], -1e9).max(axis=1), 0.0)
    def m_min(ch):
        return np.where(cnt > 0, np.where(M, X[:, ch, :], 1e9).min(axis=1), 0.0)
    def m_frac(cond):
        return ((M & cond).sum(axis=1).astype(np.float32) / denom) * has_seq

    sog      = X[:, 0, :] * 10.0
    abs_dcog = X[:, 4, :] * 180.0
    sog_mis  = np.expm1(np.clip(X[:, 6, :] * 3.0, 0.0, 10.0))
    dark_g   = X[:, 7, :] * 2.5
    dra_diff = X[:, 8, :]
    dra_cum  = X[:, 9, :] * 2.0
    dim_jmp  = X[:, 10, :] * 3.0
    drift_c  = X[:, 11, :]
    cur_diff = X[:, 12, :] * 5.0
    shore    = np.expm1(np.clip(X[:, 13, :] * 5.0, 0.0, 10.0))
    dist_st  = np.expm1(np.clip(X[:, 14, :] * 5.0, 0.0, 10.0))
    nav7     = X[:, 15, :]
    nav1     = X[:, 16, :]

    last_idx    = np.maximum(cnt.astype(np.int64) - 1, 0)
    rows_ar     = np.arange(len(cnt))
    dra_end     = np.where(cnt > 0, dra_cum[rows_ar, last_idx], 0.0)
    dist_end    = np.where(cnt > 0, dist_st[rows_ar, last_idx], 0.0)
    dist_max_km = np.expm1(np.clip(m_max(14) * 5.0, 0.0, 10.0))

    moving     = (sog > 2.0)
    mov_cnt    = np.maximum((M & moving).sum(axis=1).astype(np.float32), 1.0)
    mov_sog_mu = np.where(M & moving, sog, 0.0).sum(axis=1) / mov_cnt
    mov_sog_sd = np.sqrt(np.maximum(np.where(M & moving, (sog - mov_sog_mu[:, None]) ** 2, 0.0).sum(axis=1) / mov_cnt, 0.0))

    out = pd.DataFrame({
        'sq_dim_jmp_max':        m_max(10),
        'sq_dim_jmp_cnt':        (M & (dim_jmp > 0.05)).sum(axis=1).astype(np.float32),
        'sq_dim_jmp_with_gap':   np.where(cnt > 0, np.where(M, dim_jmp * (dark_g > 0.05), -1e9).max(axis=1), 0.0),
        'sq_dim_jmp_with_turn':  np.where(cnt > 0, np.where(M, dim_jmp * X[:, 4, :], -1e9).max(axis=1), 0.0),
        'sq_pure_drift_frac':    m_frac((sog < 2.5) & (nav1 < 0.5) & (drift_c > 0.70) & (cur_diff < 0.80)),
        'sq_anchor_pin_frac':    m_frac((sog < 1.0) & (nav1 > 0.5)),
        'sq_nuc_frac':           m_mean(17),
        'sq_nuc_max':            m_max(17),
        'sq_drift_cos_slow':     np.where(M & (sog < 2.5), drift_c, 0.0).sum(axis=1) / np.maximum((M & (sog < 2.5)).sum(axis=1), 1.0),
        'sq_tortuosity_end':     dist_end / np.maximum(dist_max_km, 0.5),
        'sq_dark_cnt':           (M & (dark_g > 0.05)).sum(axis=1).astype(np.float32),
        'sq_dark_max':           m_max(7),
        'sq_dark_sum':           np.where(M, dark_g, 0.0).sum(axis=1).astype(np.float32),
        'sq_dark_offshore':      np.where(cnt > 0, np.where(M, dark_g * X[:, 13, :], -1e9).max(axis=1), 0.0),
        'sq_dra_pos_max':        np.maximum(m_max(8), 0.0),
        'sq_dra_neg_min':        np.minimum(m_min(8), 0.0),
        'sq_dra_abs_sum':        np.where(M, np.abs(dra_diff), 0.0).sum(axis=1).astype(np.float32),
        'sq_dra_net_end':        dra_end,
        'sq_dark_x_dra':         m_max(7) * np.maximum(np.abs(m_max(8)), np.abs(m_min(8))),
        'sq_slow_offshore_frac': m_frac((sog < 3.0) & (shore > 15.0) & (nav1 < 0.5)),
        'sq_survey_leg_frac':    m_frac((sog >= 3.5) & (sog <= 11.0) & (abs_dcog < 15.0) & (nav7 < 0.1)),
        'sq_sharp_turn_frac':    m_frac((abs_dcog > 110.0) & (sog > 2.0)),
        'sq_uturn_150_frac':     m_frac((abs_dcog > 150.0) & (sog > 1.5)),
        'sq_mov_sog_steady':     mov_sog_mu / (mov_sog_sd + 0.5),
        'sq_fish_no_nav7_frac':  m_frac((sog >= 2.0) & (sog <= 6.5) & (abs_dcog > 20.0) & (nav7 < 0.1)),
        'sq_imp_sog_max':        m_max(5),
        'sq_sog_mis_max':        m_max(6),
        'sq_sog_mis_cnt':        (M & (sog_mis > 15.0)).sum(axis=1).astype(np.float32),
    }, index=ref_index).astype(np.float32)
    out['sq_drift_minus_anchor'] = out['sq_pure_drift_frac'] - out['sq_anchor_pin_frac']
    del X_s, M_s, X; gc.collect()
    return out

# ==============================================================================
# 2. BUILD ENRICHED SEA-INVARIANT + RELATIONAL + SEQUENCE-MOTIF TABULAR DATASET
# ==============================================================================
has_un   = os.path.exists(os.path.join(CACHE, 'unlabelled_kin.parquet'))
X_tr_kin = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet'))
X_te_kin = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet'))
X_un_kin = pd.read_parquet(os.path.join(CACHE, 'unlabelled_kin.parquet')) if has_un else None
geo_tr   = pd.read_parquet(os.path.join(CACHE, 'train_geo.parquet'))

sq_tr = extract_seq_motifs('train', X_tr_kin.index)
sq_te = extract_seq_motifs('test',  X_te_kin.index)
sq_un = extract_seq_motifs('unlabelled', X_un_kin.index) if has_un else pd.DataFrame()
print(f"[Sequence Motifs] Extracted {sq_tr.shape[1]} physics motifs in {time.time()-T_START:.1f}s")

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

# Deep Port Calls
pc = pd.read_csv(os.path.join(DATA, 'port_calls.csv'), parse_dates=['arrival', 'departure']).sort_values(['ship_id', 'arrival'])
pc['stay_hr']    = (pc['departure'] - pc['arrival']).dt.total_seconds() / 3600.0
pc['sea_hr']     = (pc['arrival'] - pc.groupby('ship_id')['departure'].shift(1)).dt.total_seconds() / 3600.0
pc['quick_turn'] = (pc['stay_hr'] < 4.0).astype(np.float32)
pc['long_stay']  = (pc['stay_hr'] > 72.0).astype(np.float32)
pc_feats = pc.groupby('ship_id').agg(
    pc_calls=('port_id', 'size'), pc_n_ports=('port_id', 'nunique'),
    stay_hr_mean=('stay_hr', 'mean'), stay_hr_max=('stay_hr', 'max'),
    sea_hr_mean=('sea_hr', 'mean'), sea_hr_max=('sea_hr', 'max'), sea_hr_std=('sea_hr', 'std'),
    pc_quick_turn_cnt=('quick_turn', 'sum'), pc_long_stay_cnt=('long_stay', 'sum'),
).astype(np.float32)
pc_feats['pc_sea_stay_ratio']     = pc_feats['sea_hr_mean'] / np.maximum(pc_feats['stay_hr_mean'], 0.5)
pc_feats['pc_port_revisit_ratio'] = pc_feats['pc_calls'] / np.maximum(pc_feats['pc_n_ports'], 1.0)

# Deep Registry & Licences
rh        = pd.read_csv(os.path.join(DATA, 'registry_history.csv'))
rh_pivot  = rh.groupby(['ship_id', 'field']).size().unstack(fill_value=0).add_prefix('rh_field_').astype(np.float32)
rh_pivot['rh_n_distinct_fields'] = (rh_pivot > 0).sum(axis=1).astype(np.float32)
rh_cnt    = rh.groupby('ship_id').size()
lic_df    = pd.read_csv(os.path.join(DATA, 'licences.csv'))
lic_ships = set(lic_df['ship_id'].unique())
lic_cnt_s = lic_df.groupby('ship_id').size()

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

def build_tab_v12(kin, sq, rdv_f, rules_f, prdv_f, dec_f, swp_f, dkin, spf, v8p, r30, v10x, pg, rules_cols=None, dec_cols=None):
    idx = kin.index
    df  = kin.copy()
    for part in [
        sq.reindex(idx) if sq is not None else pd.DataFrame(index=idx),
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

    df['pc_zero_calls'] = (df['pc_calls'].fillna(0.0) == 0).astype(np.float32)
    df['v_has_lic_any'] = idx.isin(lic_ships).astype(np.float32)
    df['v_n_licences']  = idx.map(lic_cnt_s).fillna(0.0).astype(np.float32)

    own_ids = vessels_i['owner_id'].reindex(idx)
    for oc in owner_stats.columns:
        df[oc] = own_ids.map(owner_stats[oc]).fillna(1.0 if oc == 'owner_fleet_size' else 0.0).astype(np.float32)
    for col in ['vessel_type', 'flag', 'length_m', 'gross_tonnage', 'year_built', 'has_imo']:
        df[f'v_{col}'] = vessels_i[col].reindex(idx)

    vt_low = df['v_vessel_type'].fillna('').astype(str).str.lower()
    df['is_fishing_vtype']        = vt_low.str.contains('fish|trawl|sein|long').astype(np.float32)
    df['fishing_vtype_no_lic']    = df['is_fishing_vtype'] * (1.0 - df['v_has_lic_any'])
    df['nonfishing_vtype_w_lic']  = (1.0 - df['is_fishing_vtype']) * df['v_has_lic_any']
    df['is_tanker_vtype']         = vt_low.str.contains('tanker|oil|chem|lng|lpg').astype(np.float32)
    df['is_research_vtype']       = vt_low.str.contains('research|survey|sci|ocean').astype(np.float32)
    df['is_tug_supply_vtype']     = vt_low.str.contains('tug|supply|offshore|salvage|pilot').astype(np.float32)

    pids   = pg['best_partner_id'].reindex(idx).fillna('NONE').values
    p_len  = vessels_i['length_m'].reindex(pids).values
    p_vtyp = vessels_i['vessel_type'].reindex(pids).fillna('NONE').values
    p_flag = vessels_i['flag'].reindex(pids).fillna('NONE').values
    df['partner_vtype']     = pd.Series(p_vtyp, index=idx)
    df['partner_len_m']     = pd.Series(p_len, index=idx).astype(np.float32)
    df['partner_len_diff']  = np.abs(df['v_length_m'] - df['partner_len_m']).astype(np.float32)
    df['partner_len_rat']   = (df['v_length_m'] / np.maximum(df['partner_len_m'], 1.0)).astype(np.float32)
    df['same_flag_partner'] = (df['v_flag'].fillna('MISSING').astype(str).values == pd.Series(p_flag).fillna('NONE').astype(str).values).astype(np.float32)

    pvt_low = pd.Series(p_vtyp, index=idx).astype(str).str.lower()
    df['pair_tanker_x_small'] = (pvt_low.str.contains('tanker|oil').astype(np.float32)) * (df['v_length_m'].fillna(100.0) < 80.0).astype(np.float32)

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

X_tr = build_tab_v12(X_tr_kin, sq_tr, 'train_rdv.parquet', 'train_v2_rules.parquet', 'train_v2_prdv.parquet', 'train_v3_decept.parquet', 'train_v3_swap_pstate.parquet', dkin_tr, v7_tr, v8p_tr, r30_tr, v10x_tr, pg_tr)
X_te = build_tab_v12(X_te_kin, sq_te, 'bob_rdv.parquet',   'test_v2_rules.parquet',  'bob_v2_prdv.parquet',   'test_v3_decept.parquet',  'bob_v3_swap_pstate.parquet',   dkin_te, v7_te, v8p_te, r30_te, v10x_te, pg_bob)
X_un = build_tab_v12(X_un_kin, sq_un, 'bob_rdv.parquet',   'unlabelled_v2_rules.parquet', 'bob_v2_prdv.parquet', 'unlabelled_v3_decept.parquet', 'bob_v3_swap_pstate.parquet', dkin_un, v7_un, v8p_un, r30_un, v10x_un, pg_bob, rules_cols, dec_cols) if has_un else None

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
# 3. PAIR-SYNCED FOLDS, FLEET WEIGHTS & STAGE-2 (1-HOP + 2-HOP + WITHIN-FOLD OWNER TE)
# ==============================================================================
classes  = sorted(labels_df['label'].unique())
cls_to_i = {c: i for i, c in enumerate(classes)}
n_cls    = len(classes)
y = labels_df['label'].reindex(X_tr.index).map(cls_to_i).values.astype(np.int64)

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
splits = list(gkf.split(X_tr, y, groups=spatial_groups))

counts = np.bincount(y, minlength=n_cls)
cls_w  = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)

# Static fleet-mix importance weights & Laplace-smoothed BoB priors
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

train_priors = counts.astype(np.float64) / len(y)
vt_tr = vessels_i['vessel_type'].reindex(X_tr.index).fillna('NONE')
vt_te = vessels_i['vessel_type'].reindex(X_te.index).fillna('NONE')
ct_vt = pd.crosstab(vt_tr, pd.Series(y, index=X_tr.index)).reindex(columns=range(n_cls), fill_value=0).astype(np.float64)
p_c_given_vt = pd.DataFrame(
    (ct_vt.values + 10.0 * train_priors[None, :]) / (ct_vt.values.sum(axis=1, keepdims=True) + 10.0),
    index=ct_vt.index, columns=range(n_cls)
)
fleet_adj_priors = np.zeros(n_cls, dtype=np.float64)
for vt, frac in vt_te.value_counts(normalize=True).items():
    fleet_adj_priors += frac * (p_c_given_vt.loc[vt].values if vt in p_c_given_vt.index else train_priors)
fleet_adj_priors /= fleet_adj_priors.sum()

def run_lgb_cv(Xtr, ytr, wvec, Xte, Xun=None, seed=42, leaves=63, lr=0.04, rounds=1600, es=60, extra_trees=False, col_sub=0.60):
    oof = np.zeros((len(Xtr), n_cls), dtype=np.float64)
    pt  = np.zeros((len(Xte), n_cls), dtype=np.float64)
    pu  = np.zeros((len(Xun), n_cls), dtype=np.float64) if Xun is not None else None
    P = dict(objective='multiclass', num_class=n_cls, learning_rate=lr, num_leaves=leaves,
             min_child_samples=20, feature_fraction=col_sub, bagging_fraction=0.80, bagging_freq=1,
             extra_trees=extra_trees, lambda_l1=0.8, lambda_l2=4.0, verbose=-1, n_jobs=-1, seed=seed)
    for tr_i, va_i in splits:
        m = lgb.train(P, lgb.Dataset(Xtr.iloc[tr_i], ytr[tr_i], weight=wvec[tr_i]), rounds,
                      valid_sets=[lgb.Dataset(Xtr.iloc[va_i], ytr[va_i])],
                      callbacks=[lgb.early_stopping(es, verbose=False)])
        oof[va_i] = m.predict(Xtr.iloc[va_i], num_iteration=m.best_iteration)
        pt       += m.predict(Xte, num_iteration=m.best_iteration) / 5.0
        if Xun is not None:
            pu   += m.predict(Xun, num_iteration=m.best_iteration) / 5.0
    return oof, pt, pu

oof_p1, _, _ = run_lgb_cv(X_tr, y, cls_w[y], X_te, seed=42, leaves=31, lr=0.07, rounds=700, es=40)
clean_w = np.where((oof_p1.argmax(1) != y) & (oof_p1.max(1) > 0.88), 0.15, 1.0).astype(np.float32)
w_base  = cls_w[y] * clean_w * w_dom

s1_oof, s1_pt, s1_pu = run_lgb_cv(X_tr, y, w_base, X_te, Xun=X_un, seed=2026, leaves=63, lr=0.04, rounds=1600, es=60)
print(f"[v12 Stage-1 LGB] OOF={fast_macro_f1(y, s1_oof.argmax(1), n_cls):.5f} | Noise downweighted={(clean_w<1.0).sum()}")

# 1-Hop & 2-Hop Partner Graph + Strict Within-Fold Smoothed Owner Target Encoding
tr_prob_df = pd.DataFrame(s1_oof, index=X_tr.index, columns=[f'p1_{c}' for c in classes]).astype(np.float32)
bob_parts  = [pd.DataFrame(s1_pt, index=X_te.index, columns=[f'p1_{c}' for c in classes])]
if s1_pu is not None:
    bob_parts.append(pd.DataFrame(s1_pu, index=X_un.index, columns=[f'p1_{c}' for c in classes]))
bob_prob_df = pd.concat(bob_parts, axis=0).astype(np.float32)
bob_prob_df = bob_prob_df[~bob_prob_df.index.duplicated(keep='first')]

# Within-fold owner target encoding (zero leakage!)
own_tr_arr  = vessels_i['owner_id'].reindex(X_tr.index).fillna('NONE').values
bob_all_idx = bob_prob_df.index
own_bob_arr = vessels_i['owner_id'].reindex(bob_all_idx).fillna('NONE').values
P_bob_arr   = bob_prob_df.values

smooth_m = 4.0
prior_s1 = s1_oof.mean(axis=0).astype(np.float32)
oof_own_te = np.zeros((len(X_tr), n_cls), dtype=np.float32)
for tr_i, va_i in splits:
    df_sub  = pd.DataFrame(s1_oof[tr_i].astype(np.float32))
    df_sub['_own'] = own_tr_arr[tr_i]
    grp_sum = df_sub.groupby('_own', sort=False).sum()
    grp_cnt = df_sub.groupby('_own', sort=False).size()
    tr_s = grp_sum.reindex(own_tr_arr[tr_i]).fillna(0.0).values - s1_oof[tr_i].astype(np.float32)
    tr_c = np.maximum(grp_cnt.reindex(own_tr_arr[tr_i]).fillna(0.0).values - 1.0, 0.0)[:, None]
    oof_own_te[tr_i] = (tr_s + smooth_m * prior_s1[None, :]) / (tr_c + smooth_m)
    va_s = grp_sum.reindex(own_tr_arr[va_i]).fillna(0.0).values
    va_c = grp_cnt.reindex(own_tr_arr[va_i]).fillna(0.0).values[:, None]
    oof_own_te[va_i] = (va_s + smooth_m * prior_s1[None, :]) / (va_c + smooth_m)

df_bob_o = pd.DataFrame(P_bob_arr)
df_bob_o['_own'] = own_bob_arr
bob_sum  = df_bob_o.groupby('_own', sort=False).sum()
bob_cnt  = df_bob_o.groupby('_own', sort=False).size()
b_s = bob_sum.reindex(own_bob_arr).fillna(0.0).values - P_bob_arr
b_c = np.maximum(bob_cnt.reindex(own_bob_arr).fillna(0.0).values - 1.0, 0.0)[:, None]
bob_own_te_df = pd.DataFrame((b_s + smooth_m * prior_s1[None, :]) / (b_c + smooth_m),
                             index=bob_all_idx, columns=[f'own_te_{c}' for c in classes]).astype(np.float32)
tr_own_te_df  = pd.DataFrame(oof_own_te, index=X_tr.index, columns=[f'own_te_{c}' for c in classes]).astype(np.float32)

kp1_cols = [f'p1_{c}' for c in [
    'fuel_transfer', 'catch_transshipment', 'rescue_assist', 'identity_swap',
    'drifting_breakdown', 'rendezvous_wait', 'sanctions_tanker', 'trawling', 'longlining', 'purse_seining'
] if f'p1_{c}' in tr_prob_df.columns]
kp2_cols = [f'p1_{c}' for c in ['fuel_transfer', 'catch_transshipment', 'rescue_assist', 'rendezvous_wait'] if f'p1_{c}' in tr_prob_df.columns]

def add_s2_v12(X_base, self_probs_df, own_te_df, pg_df, sea_probs_df):
    df  = X_base.copy()
    idx = df.index
    sp  = self_probs_df.reindex(idx).fillna(0.0)
    ot  = own_te_df.reindex(idx).fillna(0.0)
    for col_o in ot.columns:
        df[col_o] = ot[col_o].values.astype(np.float32)

    p1_ids = pg_df['best_partner_id'].reindex(idx).fillna('NONE').values
    p1_luk = sea_probs_df[kp1_cols].reindex(p1_ids).fillna(0.0).values
    for idx_k, col_k in enumerate(kp1_cols):
        df[f'partner_{col_k}'] = p1_luk[:, idx_k].astype(np.float32)

    # 2-Hop partner propagation
    p2_ids = pg_df['best_partner_id'].reindex(p1_ids).fillna('NONE').values
    p2_luk = sea_probs_df[kp2_cols].reindex(p2_ids).fillna(0.0).values
    for idx_k, col_k in enumerate(kp2_cols):
        df[f'partner2_{col_k}'] = p2_luk[:, idx_k].astype(np.float32)

    # Asymmetric pair physics interactions
    if 'partner_p1_drifting_breakdown' in df.columns and 'pg_min_dist' in df.columns:
        df['pair_distressed_partner'] = (df['partner_p1_drifting_breakdown'] * (df['pg_min_dist'].fillna(99.0) < 2.0).astype(np.float32)).astype(np.float32)
    if all(c in sp.columns for c in ('p1_trawling', 'p1_longlining', 'p1_purse_seining')):
        self_fish = sp['p1_trawling'] + sp['p1_longlining'] + sp['p1_purse_seining']
        part_fish = df['partner_p1_trawling'] + df['partner_p1_longlining'] + df['partner_p1_purse_seining']
        df['pair_mutual_fishing'] = (self_fish * part_fish).astype(np.float32)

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

X_tr_s2 = add_s2_v12(X_tr, tr_prob_df, tr_own_te_df, pg_tr, tr_prob_df)
X_te_s2 = add_s2_v12(X_te, bob_prob_df, bob_own_te_df, pg_bob, bob_prob_df)
X_un_s2 = add_s2_v12(X_un, bob_prob_df, bob_own_te_df, pg_bob, bob_prob_df) if has_un else None

s2_cols = list(X_tr_s2.columns)
X_te_s2 = X_te_s2.reindex(columns=s2_cols)
if X_un_s2 is not None:
    X_un_s2 = X_un_s2.reindex(columns=s2_cols)

num_cols_s2 = [c for c in s2_cols if c not in cat_cols]
for d in ([X_tr_s2, X_te_s2] + ([X_un_s2] if X_un_s2 is not None else [])):
    d[num_cols_s2] = d[num_cols_s2].replace([np.inf, -np.inf], np.nan).astype(np.float32)

print(f"[v12 Stage-2 Full Features] Train {X_tr_s2.shape} | Test {X_te_s2.shape}")

# ==============================================================================
# 4. TRAIN 4 DIVERSE BASE FAMILIES (GBDT + EXTRA-LGB + XGB + UNCAPPED RF/ET BAG)
# ==============================================================================
# Family 1: Multi-Seed Leaf-Wise LightGBM
oof_lgb1, pt_lgb1, pu_lgb1 = run_lgb_cv(X_tr_s2, y, w_base, X_te_s2, Xun=X_un_s2, seed=101, leaves=63, lr=0.035, rounds=1800, es=65, extra_trees=False, col_sub=0.58)
oof_lgb2, pt_lgb2, pu_lgb2 = run_lgb_cv(X_tr_s2, y, w_base, X_te_s2, Xun=X_un_s2, seed=202, leaves=45, lr=0.035, rounds=1800, es=65, extra_trees=False, col_sub=0.52)
oof_lgb_gbdt = 0.5 * (oof_lgb1 + oof_lgb2)
pt_lgb_gbdt  = 0.5 * (pt_lgb1  + pt_lgb2)
pu_lgb_gbdt  = 0.5 * (pu_lgb1  + pu_lgb2) if has_un else None
print(f"  [1. v12 LGB Leaf-Wise]   OOF={fast_macro_f1(y, oof_lgb_gbdt.argmax(1), n_cls):.5f}")

# Family 2: Randomized-Split LightGBM (extra_trees=True resists label noise!)
oof_lgb_et, pt_lgb_et, pu_lgb_et = run_lgb_cv(X_tr_s2, y, w_base, X_te_s2, Xun=X_un_s2, seed=303, leaves=75, lr=0.035, rounds=2000, es=75, extra_trees=True, col_sub=0.55)
print(f"  [2. v12 LGB ExtraTrees]  OOF={fast_macro_f1(y, oof_lgb_et.argmax(1), n_cls):.5f}")

# Family 3: XGBoost (if installed)
has_xgb_run = False
oof_xgb = np.zeros_like(oof_lgb_gbdt)
pt_xgb  = np.zeros_like(pt_lgb_gbdt)
pu_xgb  = np.zeros_like(pu_lgb_gbdt) if has_un else None
if HAS_XGB:
    try:
        Xtr_x = X_tr_s2.copy(); Xte_x = X_te_s2.copy(); Xun_x = X_un_s2.copy() if has_un else None
        for c in cat_cols:
            Xtr_x[c] = Xtr_x[c].cat.codes.astype(np.float32)
            Xte_x[c] = Xte_x[c].cat.codes.astype(np.float32)
            if has_un:
                Xun_x[c] = Xun_x[c].cat.codes.astype(np.float32)
        for tr_i, va_i in splits:
            xm = xgb.XGBClassifier(
                n_estimators=1400, learning_rate=0.04, max_depth=6, min_child_weight=5,
                subsample=0.80, colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=4.0,
                tree_method='hist', random_state=404, n_jobs=-1, early_stopping_rounds=55, eval_metric='mlogloss'
            )
            xm.fit(Xtr_x.iloc[tr_i], y[tr_i], sample_weight=w_base[tr_i],
                   eval_set=[(Xtr_x.iloc[va_i], y[va_i])], verbose=False)
            oof_xgb[va_i] = xm.predict_proba(Xtr_x.iloc[va_i])
            pt_xgb       += xm.predict_proba(Xte_x) / 5.0
            if has_un:
                pu_xgb   += xm.predict_proba(Xun_x) / 5.0
        has_xgb_run = True
        print(f"  [3. v12 XGBoost Hist]    OOF={fast_macro_f1(y, oof_xgb.argmax(1), n_cls):.5f}")
    except Exception as e:
        print(f"  [3. XGBoost skipped: {e}]")

# Family 4: Uncapped Multi-Depth ExtraTrees + RandomForest Bagging Ensemble
meds_s2 = X_tr_s2[num_cols_s2].median()
def prep_bag_mat(df):
    num_m = df[num_cols_s2].fillna(meds_s2).fillna(0.0).values.astype(np.float32)
    cat_m = np.column_stack([df[c].cat.codes.values.astype(np.float32) for c in cat_cols])
    return np.hstack([num_m, cat_m])

B_tr = prep_bag_mat(X_tr_s2)
B_te = prep_bag_mat(X_te_s2)
B_un = prep_bag_mat(X_un_s2) if has_un else None

oof_bag = np.zeros_like(oof_lgb_gbdt)
pt_bag  = np.zeros_like(pt_lgb_gbdt)
pu_bag  = np.zeros_like(pu_lgb_gbdt) if has_un else None

for tr_i, va_i in splits:
    et1 = ExtraTreesClassifier(n_estimators=450, max_depth=26, min_samples_leaf=2, max_features=0.45,
                               bootstrap=True, class_weight='balanced_subsample', random_state=501, n_jobs=-1)
    rf1 = RandomForestClassifier(n_estimators=450, max_depth=22, min_samples_leaf=2, max_features=0.35,
                                 class_weight='balanced_subsample', random_state=502, n_jobs=-1)
    et1.fit(B_tr[tr_i], y[tr_i], sample_weight=clean_w[tr_i] * w_dom[tr_i])
    rf1.fit(B_tr[tr_i], y[tr_i], sample_weight=clean_w[tr_i] * w_dom[tr_i])

    oof_bag[va_i] = 0.55 * et1.predict_proba(B_tr[va_i]) + 0.45 * rf1.predict_proba(B_tr[va_i])
    pt_bag       += (0.55 * et1.predict_proba(B_te) + 0.45 * rf1.predict_proba(B_te)) / 5.0
    if has_un:
        pu_bag   += (0.55 * et1.predict_proba(B_un) + 0.45 * rf1.predict_proba(B_un)) / 5.0

print(f"  [4. v12 ET+RF Bagging]   OOF={fast_macro_f1(y, oof_bag.argmax(1), n_cls):.5f}")

# Combine v12 Base Families via NLL-optimal simplex weights
base_oofs = [oof_lgb_gbdt, oof_lgb_et, oof_bag] + ([oof_xgb] if has_xgb_run else [])
base_pts  = [pt_lgb_gbdt,  pt_lgb_et,  pt_bag]  + ([pt_xgb]  if has_xgb_run else [])
base_pus  = ([pu_lgb_gbdt, pu_lgb_et,  pu_bag]  + ([pu_xgb]  if has_xgb_run else [])) if has_un else None

row_idx = np.arange(len(y))
P_y_b = np.column_stack([np.clip(P[row_idx, y], 1e-9, 1.0) for P in base_oofs])
def loss_simp(u):
    eu = np.exp(u - u.max()); w = eu / eu.sum()
    mix = np.clip(P_y_b @ w, 1e-9, 1.0)
    gw = -(P_y_b / mix[:, None]).mean(axis=0)
    return -np.log(mix).mean(), w * (gw - np.dot(w, gw))
res_b = minimize(loss_simp, np.zeros(len(base_oofs)), jac=True, method='BFGS')
wb = np.exp(res_b.x - res_b.x.max()); wb /= wb.sum()

oof_v12_base = norm_p(sum(wb[i] * base_oofs[i] for i in range(len(base_oofs))))
pt_v12_base  = norm_p(sum(wb[i] * base_pts[i]  for i in range(len(base_pts))))
pu_v12_base  = norm_p(sum(wb[i] * base_pus[i]  for i in range(len(base_pus)))) if has_un else None
print(f"[v12 Base Blend] weights={np.round(wb, 3)} | Raw OOF={fast_macro_f1(y, oof_v12_base.argmax(1), n_cls):.5f}")

# ==============================================================================
# 5. ALL-18-CLASS SAERENS-ALIGNED BoB CONSENSUS SELF-TRAINING (BoB-LGB + BoB-ET)
# ==============================================================================
v11_d = np.load(os.path.join(CACHE, 'v11_seq_oof_pt.npz'))
v10_d = np.load(os.path.join(CACHE, 'v10_final_oof_pt.npz'))
v6_fp = os.path.join(CACHE, 'v6_master_oof_pt.npz')
v6_d  = np.load(v6_fp) if os.path.exists(v6_fp) else None

def saerens_prior_align(P_te, target_priors, damp=0.65, max_iter=150, tol=1e-6, clip_ratio=(0.35, 2.50)):
    P = norm_p(P_te)
    tgt = (1.0 - damp) * P.mean(axis=0) + damp * target_priors
    tgt = tgt / tgt.sum()
    d = np.ones(P.shape[1], dtype=np.float64)
    for _ in range(max_iter):
        Q = P * d[None, :]
        Q /= Q.sum(axis=1, keepdims=True)
        step  = tgt / np.maximum(Q.mean(axis=0), 1e-9)
        d_new = np.clip(d * step, clip_ratio[0], clip_ratio[1])
        d_new /= np.exp(np.mean(np.log(d_new)))
        if np.max(np.abs(d_new - d)) < tol:
            d = d_new; break
        d = d_new
    Q = P * d[None, :]
    return Q / Q.sum(axis=1, keepdims=True)

# Build Saerens-aligned consensus probabilities across ALL 40,000 BoB ships (test + unlabelled)
P_te_nn   = saerens_prior_align(v11_d['pt'],  fleet_adj_priors, damp=0.65)
P_te_v10  = saerens_prior_align(v10_d['pt'],  fleet_adj_priors, damp=0.65)
P_te_v12b = saerens_prior_align(pt_v12_base,  fleet_adj_priors, damp=0.65)
P_te_cons = norm_p(0.45 * P_te_nn + 0.30 * P_te_v10 + 0.25 * P_te_v12b)

agree_te = (
    (P_te_nn.argmax(1)   == P_te_cons.argmax(1)).astype(np.int32) +
    (P_te_v10.argmax(1)  == P_te_cons.argmax(1)).astype(np.int32) +
    (P_te_v12b.argmax(1) == P_te_cons.argmax(1)).astype(np.int32)
)

if has_un:
    P_un_v12b = saerens_prior_align(pu_v12_base, fleet_adj_priors, damp=0.65)
    P_un_s1   = saerens_prior_align(s1_pu,       fleet_adj_priors, damp=0.65)
    P_un_cons = norm_p(0.65 * P_un_v12b + 0.35 * P_un_s1)
    agree_un  = 1 + (P_un_v12b.argmax(1) == P_un_s1.argmax(1)).astype(np.int32) * 2

    X_bob_pool = pd.concat([X_te_s2, X_un_s2], axis=0)
    B_bob_pool = np.vstack([B_te, B_un])
    P_bob_cons = np.vstack([P_te_cons, P_un_cons])
    agree_bob  = np.concatenate([agree_te, agree_un])
else:
    X_bob_pool = X_te_s2
    B_bob_pool = B_te
    P_bob_cons = P_te_cons
    agree_bob  = agree_te

# Select clean BoB consensus pseudo-labels covering ALL 18/18 classes!
top1_bob = P_bob_cons.argmax(1)
part_bob = np.partition(P_bob_cons, -2, axis=1)
marg_bob = part_bob[:, -1] - part_bob[:, -2]

sel_idx, sel_y, sel_w = [], [], []
for c in range(n_cls):
    idx_c = np.where(top1_bob == c)[0]
    if len(idx_c) == 0:
        order = np.argsort(-P_bob_cons[:, c])[:40]
        sel_idx.append(order); sel_y.append(np.full(len(order), c, dtype=np.int64)); sel_w.append(np.full(len(order), 0.35, dtype=np.float32))
        continue
    strong = idx_c[(agree_bob[idx_c] >= 2) & (marg_bob[idx_c] >= 0.18)]
    if len(strong) >= 45:
        sub = strong[np.argsort(-marg_bob[strong])[:420]]
        w_s = np.clip(0.45 + 0.35 * marg_bob[sub], 0.45, 0.75).astype(np.float32)
    else:
        sub = idx_c[np.argsort(-marg_bob[idx_c])[:min(len(idx_c), 45)]]
        w_s = np.clip(0.35 + 0.30 * marg_bob[sub], 0.35, 0.65).astype(np.float32)
    sel_idx.append(sub); sel_y.append(np.full(len(sub), c, dtype=np.int64)); sel_w.append(w_s)

all_b_idx = np.concatenate(sel_idx)
all_b_y   = np.concatenate(sel_y)
all_b_w   = np.concatenate(sel_w)
ord_w     = np.argsort(-all_b_w)
all_b_idx, all_b_y, all_b_w = all_b_idx[ord_w], all_b_y[ord_w], all_b_w[ord_w]
_, u_pos  = np.unique(all_b_idx, return_index=True)
bob_idx, bob_y, bob_w = all_b_idx[u_pos], all_b_y[u_pos], all_b_w[u_pos]

X_bob_sel = X_bob_pool.iloc[bob_idx]
B_bob_sel = B_bob_pool[bob_idx]
w_bob_fin = (cls_w[bob_y] * bob_w).astype(np.float32)
print(f"\n[BoB Consensus Self-Train] Selected {len(bob_idx)} ships covering {len(np.unique(bob_y))}/18 classes (mean margin={marg_bob[bob_idx].mean():.3f})")

# 5A. BoB-Adapted 2-Seed LightGBM (Leaf-wise + ExtraTrees)
oof_bob_lgb = np.zeros_like(oof_v12_base)
pt_bob_lgb  = np.zeros_like(pt_v12_base)
for sd, et_flag in [(701, False), (702, True)]:
    P_da = dict(objective='multiclass', num_class=n_cls, learning_rate=0.035, num_leaves=63,
                min_child_samples=20, feature_fraction=0.58, bagging_fraction=0.80, bagging_freq=1,
                extra_trees=et_flag, lambda_l1=0.8, lambda_l2=4.0, verbose=-1, n_jobs=-1, seed=sd)
    for tr_i, va_i in splits:
        X_comb = pd.concat([X_tr_s2.iloc[tr_i], X_bob_sel], axis=0)
        y_comb = np.concatenate([y[tr_i], bob_y])
        w_comb = np.concatenate([w_base[tr_i], w_bob_fin])
        m = lgb.train(P_da, lgb.Dataset(X_comb, y_comb, weight=w_comb), 1800,
                      valid_sets=[lgb.Dataset(X_tr_s2.iloc[va_i], y[va_i])],
                      callbacks=[lgb.early_stopping(65, verbose=False)])
        oof_bob_lgb[va_i] += m.predict(X_tr_s2.iloc[va_i], num_iteration=m.best_iteration) / 2.0
        pt_bob_lgb       += m.predict(X_te_s2, num_iteration=m.best_iteration) / 10.0

print(f"  [BoB-Adapted LGB]       OOF={fast_macro_f1(y, oof_bob_lgb.argmax(1), n_cls):.5f}")

# 5B. BoB-Adapted ExtraTrees Bagging
oof_bob_et = np.zeros_like(oof_v12_base)
pt_bob_et  = np.zeros_like(pt_v12_base)
for tr_i, va_i in splits:
    B_comb = np.vstack([B_tr[tr_i], B_bob_sel])
    y_comb = np.concatenate([y[tr_i], bob_y])
    w_comb = np.concatenate([clean_w[tr_i] * w_dom[tr_i], bob_w])
    et_da = ExtraTreesClassifier(n_estimators=450, max_depth=26, min_samples_leaf=2, max_features=0.45,
                                 bootstrap=True, class_weight='balanced_subsample', random_state=801, n_jobs=-1)
    et_da.fit(B_comb, y_comb, sample_weight=w_comb)
    oof_bob_et[va_i] = et_da.predict_proba(B_tr[va_i])
    pt_bob_et       += et_da.predict_proba(B_te) / 5.0

print(f"  [BoB-Adapted ExtraTree] OOF={fast_macro_f1(y, oof_bob_et.argmax(1), n_cls):.5f}")

np.savez(os.path.join(CACHE, 'v12_models_oof_pt.npz'),
         oof_base=oof_v12_base, pt_base=pt_v12_base,
         oof_bob_lgb=oof_bob_lgb, pt_bob_lgb=pt_bob_lgb,
         oof_bob_et=oof_bob_et, pt_bob_et=pt_bob_et)

# ==============================================================================
# 6. STRICT 3-STAGE BAYES SUPER-ENSEMBLE (v12 + v11_NN + v11_Aux + v10 + v6)
# ==============================================================================
model_names = ['v12_Base', 'v12_BoB_LGB', 'v12_BoB_ET', 'v11_NN', 'v11_Aux', 'v10_TreesDA']
tr_mods     = [oof_v12_base, oof_bob_lgb, oof_bob_et, norm_p(v11_d['oof']), norm_p(v11_d['oof_aux']), norm_p(v10_d['oof'])]
te_mods     = [pt_v12_base,  pt_bob_lgb,  pt_bob_et,  norm_p(v11_d['pt']),  norm_p(v11_d['pt_aux']),  norm_p(v10_d['pt'])]

if v6_d is not None and v6_d['oof'].shape == tr_mods[0].shape:
    model_names.append('v6_Anchor')
    tr_mods.append(norm_p(v6_d['oof']))
    te_mods.append(norm_p(v6_d['pt']))

print("\n=== ALL COMPONENT RAW SPATIAL-CV SUMMARY ===")
for nm, P in zip(model_names, tr_mods):
    print(f"  {nm:14s}: Raw Macro-F1={fast_macro_f1(y, P.argmax(1), n_cls):.5f} | NLL={log_loss(y, P):.5f}")

def fit_geom_pool(prob_list, y_true, l2_b=1e-3, l2_w=1e-3):
    lps = []
    for P in prob_list:
        lp = np.log(norm_p(P))
        lps.append(lp - lp.mean(axis=1, keepdims=True))
    M = len(lps)
    n, k = lps[0].shape
    r_idx = np.arange(n)

    def fn(params):
        w, b = params[:M], params[M:]
        z = np.empty((n, k), dtype=np.float64)
        z[:] = b[None, :]
        for m in range(M):
            z += w[m] * lps[m]
        zm = z.max(axis=1, keepdims=True)
        ez = np.exp(z - zm)
        se = ez.sum(axis=1, keepdims=True)
        q  = ez / se
        loss = -(z[r_idx, y_true] - zm[:, 0] - np.log(se[:, 0])).mean() + 0.5 * l2_b * np.sum(b*b) + 0.5 * l2_w * np.sum(w*w)
        diff = q; diff[r_idx, y_true] -= 1.0; diff /= n
        return loss, np.concatenate([np.array([np.sum(diff * lps[m]) for m in range(M)]) + l2_w * w, diff.sum(axis=0) + l2_b * b])

    init = np.zeros(M + k); init[:M] = 1.0 / M
    res = minimize(fn, init, jac=True, method='L-BFGS-B', bounds=[(0.0, 4.0)] * M + [(-5.0, 5.0)] * k)
    return res.x[:M], res.x[M:]

def apply_geom_pool(prob_list, w, b):
    n, k = prob_list[0].shape
    z = np.empty((n, k), dtype=np.float64)
    z[:] = b[None, :]
    for m, P in enumerate(prob_list):
        lp = np.log(norm_p(P))
        z += w[m] * (lp - lp.mean(axis=1, keepdims=True))
    return softmax(z)

def fit_temp_bias(probs, y_true, l2=1e-3):
    lp = np.log(norm_p(probs)); lp = lp - lp.mean(axis=1, keepdims=True)
    n, k = lp.shape; r_idx = np.arange(n)
    def fn(params):
        t, b = params[0], params[1:]
        z = t * lp + b[None, :]; zm = z.max(axis=1, keepdims=True)
        ez = np.exp(z - zm); se = ez.sum(axis=1, keepdims=True); q = ez / se
        loss = -(z[r_idx, y_true] - zm[:, 0] - np.log(se[:, 0])).mean() + 0.5 * l2 * (np.sum(b*b) + (t-1.0)**2)
        diff = q; diff[r_idx, y_true] -= 1.0; diff /= n
        return loss, np.concatenate(([np.sum(diff * lp) + l2*(t-1.0)], diff.sum(axis=0) + l2*b))
    init = np.zeros(k + 1); init[0] = 1.0
    res = minimize(fn, init, jac=True, method='L-BFGS-B', bounds=[(0.2, 4.0)] + [(-5.0, 5.0)] * k)
    return res.x[0], res.x[1:]

def apply_temp_bias(probs, t, b):
    lp = np.log(norm_p(probs)); lp = lp - lp.mean(axis=1, keepdims=True)
    return softmax(t * lp + b[None, :])

def fit_linear_simplex(cal_list, y_true):
    M = len(cal_list); n = len(y_true); r_idx = np.arange(n)
    P_y = np.column_stack([np.clip(P[r_idx, y_true], 1e-9, 1.0) for P in cal_list])
    def fn(u):
        eu = np.exp(u - u.max()); w = eu / eu.sum()
        mix = np.clip(P_y @ w, 1e-9, 1.0)
        gw = -(P_y / mix[:, None]).mean(axis=0)
        return -np.log(mix).mean(), w * (gw - np.dot(w, gw))
    res = minimize(fn, np.zeros(M), jac=True, method='BFGS')
    eu = np.exp(res.x - res.x.max())
    return eu / eu.sum()

oof_geo = np.zeros((len(y), n_cls)); pt_geo = np.zeros((len(X_te), n_cls))
oof_lin = np.zeros((len(y), n_cls)); pt_lin = np.zeros((len(X_te), n_cls))
w_g_f, w_l_f = [], []

for tr_i, va_i in splits:
    wg, bg = fit_geom_pool([P[tr_i] for P in tr_mods], y[tr_i])
    w_g_f.append(wg)
    oof_geo[va_i] = apply_geom_pool([P[va_i] for P in tr_mods], wg, bg)
    pt_geo       += apply_geom_pool(te_mods, wg, bg) / 5.0

    ctr, cva, cte = [], [], []
    for Ptr, Pte in zip(tr_mods, te_mods):
        tm, bm = fit_temp_bias(Ptr[tr_i], y[tr_i])
        ctr.append(apply_temp_bias(Ptr[tr_i], tm, bm))
        cva.append(apply_temp_bias(Ptr[va_i], tm, bm))
        cte.append(apply_temp_bias(Pte,       tm, bm))
    wl = fit_linear_simplex(ctr, y[tr_i])
    w_l_f.append(wl)
    oof_lin[va_i] = sum(wl[m] * cva[m] for m in range(len(tr_mods)))
    pt_lin       += sum(wl[m] * cte[m] for m in range(len(tr_mods))) / 5.0

print(f"\n[Pool 1: Joint Geom]   weights={dict(zip(model_names, np.round(np.mean(w_g_f, 0), 3)))} | NLL={log_loss(y, oof_geo):.5f}")
print(f"[Pool 2: Calib Linear] weights={dict(zip(model_names, np.round(np.mean(w_l_f, 0), 3)))} | NLL={log_loss(y, oof_lin):.5f}")

# Wide Log-Space Nested Calibration
def fit_mults_wide_fast(probs, y_true, lo=0.25, hi=8.0, n_rounds=4):
    log_p  = np.log(np.clip(probs, 1e-9, 1.0))
    counts = np.bincount(y_true, minlength=n_cls)
    bias   = np.zeros(n_cls, dtype=np.float64)
    best_f1 = fast_macro_f1(y_true, log_p.argmax(1), n_cls)
    inv_log = -np.log(np.maximum(counts / len(y_true), 1e-5))
    inv_log -= np.median(inv_log)
    for alpha in (0.15, 0.30, 0.45, 0.60, 0.75):
        b_try = np.clip(alpha * inv_log, np.log(lo), np.log(hi))
        sc = fast_macro_f1(y_true, (log_p + b_try[None, :]).argmax(1), n_cls)
        if sc > best_f1:
            best_f1, bias = sc, b_try.copy()
    coarse = np.linspace(np.log(lo), np.log(hi), 41)
    order  = np.argsort(counts)
    for rnd in range(n_rounds):
        improved = False
        for c in order:
            best_b = bias[c]
            grid = coarse if rnd < 2 else np.linspace(max(np.log(lo), best_b - 0.35), min(np.log(hi), best_b + 0.35), 29)
            other = log_p + bias[None, :]; other[:, c] = -1e9
            other_max = other.max(axis=1); other_arg = other.argmax(axis=1); col_c = log_p[:, c]
            for b in grid:
                sc = fast_macro_f1(y_true, np.where(col_c + b > other_max, c, other_arg), n_cls)
                if sc > best_f1 + 1e-6:
                    best_f1, best_b = sc, b; improved = True
            bias[c] = best_b
        if not improved and rnd >= 2:
            break
    bias -= np.median(bias)
    return np.exp(bias)

def eval_nested_wide(oof_p, name):
    raw_f1 = fast_macro_f1(y, oof_p.argmax(1), n_cls)
    fold_log_m = [np.log(fit_mults_wide_fast(oof_p[tr_i], y[tr_i])) for tr_i, _ in splits]
    best_sh, best_cal, best_preds, best_m = 1.0, raw_f1, oof_p.argmax(1), np.ones(n_cls)
    for sh in (1.0, 0.90, 0.80, 0.70, 0.55):
        oof_c = np.zeros(len(y), dtype=np.int64)
        for fold, (_, va_i) in enumerate(splits):
            oof_c[va_i] = (oof_p[va_i] * np.exp(sh * fold_log_m[fold])).argmax(1)
        sc = fast_macro_f1(y, oof_c, n_cls)
        if sc > best_cal:
            best_sh, best_cal, best_preds = sh, sc, oof_c
            best_m = np.exp(sh * np.mean(fold_log_m, axis=0))
    print(f"  [{name:16s}] Posterior F1={raw_f1:.5f}  -->  Wide Nested Macro-F1={best_cal:.5f} (shrink={best_sh:.2f})")
    return best_cal, best_preds, best_m

oof_5050 = norm_p(0.5 * oof_geo + 0.5 * oof_lin)
pt_5050  = norm_p(0.5 * pt_geo  + 0.5 * pt_lin)

print("\n=== v12 HONEST NESTED SPATIAL-CV COMPARISON ===")
c_geo, p_geo, m_geo = eval_nested_wide(oof_geo,  "Joint Geom Pool")
c_lin, p_lin, m_lin = eval_nested_wide(oof_lin,  "Calib Lin Pool")
c_50,  p_50,  m_50  = eval_nested_wide(oof_5050, "Geom+Lin 50/50")

win_name, win_cv, P_as_oof, P_as_te, oof_win_preds, win_mults = max([
    ("Joint_Geom_Pool", c_geo, oof_geo,  pt_geo,  p_geo, m_geo),
    ("Calib_Lin_Pool",  c_lin, oof_lin,  pt_lin,  p_lin, m_lin),
    ("Geom_Lin_5050",   c_50,  oof_5050, pt_5050, p_50,  m_50),
], key=lambda x: x[1])

print(f"\n>>> v12 WINNER: {win_name} | Honest Spatial-CV Macro-F1 = {win_cv:.5f} (vs v11 0.37724: {win_cv - 0.37724:+.5f} | vs v10 0.37698: {win_cv - 0.37698:+.5f})")
print("\n=== v12 WINNER PER-CLASS SPATIAL-CV F1 ===")
print(classification_report(y, oof_win_preds, target_names=classes, digits=4))

# ==============================================================================
# 7. SAERENS EM PRIOR ALIGNMENT ON TRUE POSTERIORS + EXPORT 4 VERIFIED CSVs
# ==============================================================================
P_bob_te = saerens_prior_align(P_as_te, fleet_adj_priors, damp=0.65, clip_ratio=(0.35, 2.50))
Q_te_raw = norm_p(P_as_te  * win_mults)
Q_te_bob = norm_p(P_bob_te * win_mults)

np.savez(os.path.join(CACHE, 'v12_final_oof_pt.npz'),
         P_as_oof=P_as_oof, P_as_te=P_as_te, P_bob_te=P_bob_te,
         mults=win_mults, Q_te_raw=Q_te_raw, Q_te_bob=Q_te_bob)

preds_raw_pure = Q_te_raw.argmax(1)
preds_bob_pure = Q_te_bob.argmax(1)

S10_PATH = find_csv('submission_10_c.csv')
S7_PATH  = find_csv('submission_07_c.csv')

if S10_PATH is not None:
    s10_raw = pd.read_csv(S10_PATH)
    orig_id_order = s10_raw['id'].values
    s10_lbl = s10_raw.set_index('id')['label'].reindex(X_te.index)
    assert s10_lbl.isna().sum() == 0 and s10_lbl.map(cls_to_i).isna().sum() == 0
    s10_idx = s10_lbl.map(cls_to_i).values.astype(np.int64)

    s7_idx = None
    if S7_PATH is not None:
        s7_lbl = pd.read_csv(S7_PATH).set_index('id')['label'].reindex(X_te.index)
        if s7_lbl.isna().sum() == 0 and s7_lbl.map(cls_to_i).isna().sum() == 0:
            s7_idx = s7_lbl.map(cls_to_i).values.astype(np.int64)

    Q_friend = np.zeros_like(Q_te_bob)
    Q_friend[np.arange(len(s10_idx)), s10_idx] = 1.0

    def fuse_with_s10(Q_src, beta):
        cand = ((1.0 - beta) * Q_src + beta * Q_friend).argmax(1)
        blocked = 0
        if s7_idx is not None:
            chg_s7 = (s7_idx != s10_idx)
            margin = Q_src[np.arange(len(s10_idx)), cand] - Q_src[np.arange(len(s10_idx)), s10_idx]
            guard  = chg_s7 & (cand == s7_idx) & (margin < 0.65)
            blocked = int(guard.sum())
            cand[guard] = s10_idx[guard]
        return cand, blocked

    def calibrate_beta(Q_src, target_ovr):
        best_b, best_d = 0.25, 999.0
        for b in np.linspace(0.02, 0.60, 117):
            cb, _ = fuse_with_s10(Q_src, b)
            ovr = (cb != s10_idx).mean()
            if abs(ovr - target_ovr) < best_d:
                best_d, best_b = abs(ovr - target_ovr), b
        return best_b

    beta_safe = calibrate_beta(Q_te_bob, 0.050)
    beta_std  = calibrate_beta(Q_te_bob, 0.080)
    preds_fused_safe, blk_safe = fuse_with_s10(Q_te_bob, beta_safe)
    preds_fused_std,  blk_std  = fuse_with_s10(Q_te_bob, beta_std)

    for arr, fname in [
        (preds_raw_pure,   'submission_v12_GRANDMASTER_pure.csv'),
        (preds_bob_pure,   'submission_v12_GRANDMASTER_BoBAligned_pure.csv'),
        (preds_fused_safe, 'submission_v12_GRANDMASTER_FUSED_safe.csv'),
        (preds_fused_std,  'submission_v12_GRANDMASTER_FUSED_std.csv'),
    ]:
        s   = pd.Series(np.array(classes)[arr], index=X_te.index).reindex(orig_id_order)
        out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
        assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
        out.to_csv(os.path.join(DATA, fname), index=False)

    print(f"\n=== v12 PRE-SUBMISSION SAFETY AUDIT ===")
    print(f"Pure (Raw) vs s10:             {(preds_raw_pure==s10_idx).mean()*100:.2f}%")
    print(f"Pure (BoB-Saerens) vs s10:     {(preds_bob_pure==s10_idx).mean()*100:.2f}%")
    print(f"FUSED Safe (~5%) vs s10:       {(preds_fused_safe==s10_idx).mean()*100:.2f}% ({(preds_fused_safe!=s10_idx).sum()} overrides, beta={beta_safe:.3f}, s7-blk={blk_safe})")
    print(f"FUSED Std  (~8%) vs s10:       {(preds_fused_std==s10_idx).mean()*100:.2f}% ({(preds_fused_std!=s10_idx).sum()} overrides, beta={beta_std:.3f}, s7-blk={blk_std})")

    audit = pd.DataFrame({
        'fleet_exp_15k': (fleet_adj_priors * 15000).round(0).astype(int),
        's10_03826':     pd.Series(np.array(classes)[s10_idx]).value_counts().reindex(classes, fill_value=0).values,
        'v12_BoB_pure':  pd.Series(np.array(classes)[preds_bob_pure]).value_counts().reindex(classes, fill_value=0).values,
        'v12_FUSED_8%':  pd.Series(np.array(classes)[preds_fused_std]).value_counts().reindex(classes, fill_value=0).values,
    }, index=classes)
    audit['fused_minus_s10'] = audit['v12_FUSED_8%'] - audit['s10_03826']
    print("\n=== v12 CLASS DISTRIBUTION AUDIT ===")
    print(audit.to_string())

    ovr_mask = preds_fused_std != s10_idx
    print("\n=== TOP 15 HIGH-CONFIDENCE OVERRIDES (s10 -> v12_GRANDMASTER_FUSED_std) ===")
    print(pd.DataFrame({
        'from_s10': np.array(classes)[s10_idx[ovr_mask]],
        'to_v12':   np.array(classes)[preds_fused_std[ovr_mask]],
    }).value_counts().head(15).to_string())

    print("\nSaved 4 verified v12 CSVs in D:\\ml project round 2\\")
else:
    for arr, fname in [(preds_raw_pure, 'submission_v12_GRANDMASTER_pure.csv'),
                       (preds_bob_pure, 'submission_v12_GRANDMASTER_BoBAligned_pure.csv')]:
        pd.DataFrame({'id': X_te.index, 'label': np.array(classes)[arr]}).to_csv(os.path.join(DATA, fname), index=False)

print(f"Total runtime: {(time.time()-T_START)/60:.1f} min")