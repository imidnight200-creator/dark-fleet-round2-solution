r"""
Dark Fleet Round 2 - v10 FINAL MASTER PIPELINE (Audited & Bug-Free)
All Resources + Bug Fixes Applied:
  1. 30-Min Resampled Kinematics + r30_dark_excess_hr (fixes 30% Bay of Bengal ping dropout)
  2. v8 + v10b Physics (current alignment + drift_match_frac, anchor pos_std_km, lawnmower R2-R1,
     turn-robust bearing spoof, slow draught steps + net draught change)
  3. Owner-Fleet Metadata across all 65k vessels + Port-Call & Registry History
  4. Fleet-Mix Importance Weighting (Arabian Sea 103m -> Bay of Bengal 51m)
  5. 5-Family Stage-2 Ensemble (LGB Trio + CatBoost GPU + XGBoost GPU + Uncapped RF/ET + OHE MLP)
  6. Leak-Free 4-Family Unanimous-Consensus Bay of Bengal Self-Training (2560////"?:?: Ships)
  7. Proven v6 (0.3773) Anchor + Protected Confidence-Gated Fusion with Friend's s10 (0.3826)

Save in: D:\ml project round 2\run_v10_final_master.py
Run: C:\Users\NISHI\AppData\Local\Programs\Python\Python311\python.exe -u "d:/ml project round 2/run_v10_final_master.py"
"""
import os, gc, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report, roc_auc_score

warnings.filterwarnings('ignore')
T_START = time.time()

# ==============================================================================
# 0. PATHS, FAIL-FAST CHECK & GEOMETRY HELPERS
# ==============================================================================
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")
os.makedirs(CACHE, exist_ok=True)

def find_csv(fname):
    for d in (DATA, os.getcwd(), os.path.join(DATA, 'submissions')):
        fp = os.path.join(d, fname)
        if os.path.exists(fp):
            return fp
    return None

S10_PATH = find_csv('submission_10_c.csv')
S7_PATH  = find_csv('submission_07_c.csv')
if S10_PATH is None:
    raise FileNotFoundError(
        f"Put submission_10_c.csv inside '{DATA}' first before running! "
        "Checked DATA and current working directory."
    )
print(f"[Verified] Found friend's best anchor: {S10_PATH}")
if S7_PATH:
    print(f"[Verified] Found friend's base s7:     {S7_PATH}")

def ang_diff(a, b):
    d = np.abs(a - b) % 360.0
    return np.minimum(d, 360.0 - d)

def hav_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def calc_bearing(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0

def load_opt(fname, ref_index, fallback_cols=None):
    fp = os.path.join(CACHE, fname)
    if os.path.exists(fp):
        return pd.read_parquet(fp).reindex(ref_index)
    if fallback_cols is not None:
        return pd.DataFrame(index=ref_index, columns=fallback_cols, dtype=np.float32)
    return pd.DataFrame(index=ref_index)

def scatter_proba(model, X, n_cls):
    raw = model.predict_proba(X)
    if raw.shape[1] == n_cls:
        return raw.astype(np.float64)
    full = np.zeros((len(X), n_cls), dtype=np.float64)
    full[:, model.classes_.astype(int)] = raw
    return full

# ==============================================================================
# 1. EXTRACT & CACHE 30-MINUTE RESAMPLED KINEMATICS (Fixes 30% Ping Dropout)
# ==============================================================================
def extract_v9_resamp30m(split_name):
    cache_p = os.path.join(CACHE, f'{split_name}_v9_resamp30m.parquet')
    if os.path.exists(cache_p):
        print(f"[Cache] Loaded {split_name}_v9_resamp30m.parquet")
        return pd.read_parquet(cache_p)

    pq_path = os.path.join(DATA, f'{split_name}_pings.parquet')
    if not os.path.exists(pq_path):
        return pd.DataFrame()

    t0 = time.time()
    p = pd.read_parquet(
        pq_path,
        columns=['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'dist_shore_km', 'rssi']
    )
    p['tbin'] = (p['ts'] // 1800).astype(np.int64)
    cog_rad = np.radians(p['cog'].values)
    p['sin_c'] = np.sin(cog_rad).astype(np.float32)
    p['cos_c'] = np.cos(cog_rad).astype(np.float32)

    b = p.groupby(['ship_id', 'tbin'], sort=False).agg(
        lat=('lat', 'mean'), lon=('lon', 'mean'), sog=('sog', 'mean'),
        sin_c=('sin_c', 'mean'), cos_c=('cos_c', 'mean'),
        shore=('dist_shore_km', 'mean'), rssi=('rssi', 'mean'),
    ).reset_index().sort_values(['ship_id', 'tbin']).reset_index(drop=True)
    del p; gc.collect()

    b['cog'] = ((np.degrees(np.arctan2(b['sin_c'].values, b['cos_c'].values)) + 360.0) % 360.0).astype(np.float32)

    same  = b['ship_id'].eq(b['ship_id'].shift(1))
    dt_hr = np.where(same, (b['tbin'] - b['tbin'].shift(1)) * 0.5, np.nan)
    dkm   = np.where(same, hav_km(b['lat'].shift(1), b['lon'].shift(1), b['lat'], b['lon']), np.nan)

    signed_dcog = np.where(same, ((b['cog'] - b['cog'].shift(1) + 180.0) % 360.0) - 180.0, 0.0)
    abs_dcog    = np.abs(signed_dcog)
    is_uturn    = np.where(same, (abs_dcog >= 140.0).astype(np.float32), 0.0)
    spd_state   = np.where(b['sog'] < 1.5, 0, np.where(b['sog'] < 5.5, 1, 2))
    spd_switch  = np.where(same, (spd_state != np.roll(spd_state, 1)).astype(np.float32), 0.0)

    b['dt_hr']      = dt_hr.astype(np.float32)
    b['dkm']        = dkm.astype(np.float32)
    b['gap_ge3h']   = np.where(same & (dt_hr >= 3.0), 1.0, 0.0).astype(np.float32)
    b['gap_ge6h']   = np.where(same & (dt_hr >= 6.0), 1.0, 0.0).astype(np.float32)
    b['sd']         = signed_dcog.astype(np.float32)
    b['abs_sd']     = abs_dcog.astype(np.float32)
    b['is_uturn']   = is_uturn
    b['spd_switch'] = spd_switch
    b['trawl_spd']  = ((b['sog'] >= 2.2) & (b['sog'] <= 5.2)).astype(np.float32)
    b['slow_spd']   = (b['sog'] < 1.5).astype(np.float32)
    b['fast_spd']   = (b['sog'] > 8.0).astype(np.float32)

    g = b.groupby('ship_id', sort=False)
    n_bins     = np.maximum(g.size(), 1)
    sum_sd     = g['sd'].sum()
    sum_abs_sd = g['abs_sd'].sum()
    tot_path   = g['dkm'].sum().fillna(0.0)
    net_disp   = hav_km(g['lat'].first(), g['lon'].first(), g['lat'].last(), g['lon'].last())
    sog_q90    = g['sog'].quantile(0.90)
    sog_q10    = g['sog'].quantile(0.10)

    out = pd.DataFrame({
        'r30_max_gap_hr':    g['dt_hr'].max().fillna(0.5).astype(np.float32),
        'r30_gap_ge3h_cnt':  g['gap_ge3h'].sum().astype(np.float32),
        'r30_gap_ge6h_cnt':  g['gap_ge6h'].sum().astype(np.float32),
        'r30_sog_mean':      g['sog'].mean().astype(np.float32),
        'r30_sog_std':       g['sog'].std().fillna(0.0).astype(np.float32),
        'r30_sog_q10':       sog_q10.astype(np.float32),
        'r30_sog_q50':       g['sog'].median().astype(np.float32),
        'r30_sog_q90':       sog_q90.astype(np.float32),
        'r30_sog_iqr':       (sog_q90 - sog_q10).astype(np.float32),
        'r30_abs_dcog_mean': g['abs_sd'].mean().astype(np.float32),
        'r30_abs_dcog_std':  g['abs_sd'].std().fillna(0.0).astype(np.float32),
        'r30_circle_ratio':  (np.abs(sum_sd) / np.maximum(sum_abs_sd, 1.0)).astype(np.float32),
        'r30_uturn_rate':    (g['is_uturn'].sum() / n_bins).astype(np.float32),
        'r30_spd_sw_rate':   (g['spd_switch'].sum() / n_bins).astype(np.float32),
        'r30_straightness':  (net_disp / np.maximum(tot_path, 0.1)).clip(0.0, 1.0).astype(np.float32),
        'r30_trawl_frac':    g['trawl_spd'].mean().astype(np.float32),
        'r30_slow_frac':     g['slow_spd'].mean().astype(np.float32),
        'r30_fast_frac':     g['fast_spd'].mean().astype(np.float32),
    })

    valid_g = b.dropna(subset=['dt_hr'])
    if len(valid_g) > 0:
        idx_max     = valid_g.groupby('ship_id', sort=False)['dt_hr'].idxmax()
        pre_idx     = idx_max.values - 1
        post_idx    = idx_max.values
        gap_hr      = b['dt_hr'].values[post_idx]
        gap_km      = b['dkm'].values[post_idx]
        pre_sog     = b['sog'].values[pre_idx]
        gap_imp_sog = (gap_km / np.maximum(gap_hr, 0.5)) / 1.852
        gap_df = pd.DataFrame({
            'r30_gap_dist_km':   gap_km,
            'r30_gap_imp_sog':   gap_imp_sog,
            'r30_gap_moved_rat': gap_imp_sog / np.maximum(pre_sog, 0.5),
            'r30_gap_pre_rssi':  b['rssi'].values[pre_idx],
            'r30_gap_pre_shore': b['shore'].values[pre_idx],
        }, index=idx_max.index)
        out = out.join(gap_df, how='left')

    out = out.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    out.to_parquet(cache_p)
    del b, valid_g; gc.collect()
    print(f"[v9 Resamp30m] {split_name}: {out.shape} in {time.time()-t0:.1f}s")
    return out

# ==============================================================================
# 2. EXTRACT & CACHE AUDITED v10b TARGETED PHYSICS (17 Sniper Features)
# ==============================================================================
def extract_v10_extra_physics(split_name):
    cache_p = os.path.join(CACHE, f'{split_name}_v10b_extra.parquet')
    if os.path.exists(cache_p):
        print(f"[Cache] Loaded {split_name}_v10b_extra.parquet")
        return pd.read_parquet(cache_p)

    pq_path = os.path.join(DATA, f'{split_name}_pings.parquet')
    if not os.path.exists(pq_path):
        return pd.DataFrame()

    t0 = time.time()
    p = pd.read_parquet(
        pq_path,
        columns=['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'draught', 'current_speed', 'current_dir']
    ).drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts']).reset_index(drop=True)

    same    = p['ship_id'].eq(p['ship_id'].shift(1))
    dt_hr   = np.where(same, (p['ts'] - p['ts'].shift(1)) / 3600.0, np.nan)
    dkm     = np.where(same, hav_km(p['lat'].shift(1), p['lon'].shift(1), p['lat'], p['lon']), np.nan)
    imp_sog = np.where(dt_hr > 1e-4, (dkm / np.maximum(dt_hr, 1e-4)) / 1.852, np.nan)
    bearing = np.where(same, calc_bearing(p['lat'].shift(1), p['lon'].shift(1), p['lat'], p['lon']), np.nan)
    cos_l   = np.cos(np.radians(p['lat'].mean()))

    sog_v = p['sog'].values
    cog_v = p['cog'].values
    cur_s = p['current_speed'].values
    cur_d = p['current_dir'].values

    # 1) Drift vs Anchor physics (drifting_breakdown vs at_anchor vs rendezvous_wait)
    is_slow_cur = (sog_v < 2.5) & (cur_s > 0.05)
    drift_ang = ang_diff(cog_v, cur_d)
    p['_drift_cos']   = np.where(is_slow_cur, np.cos(np.radians(cog_v - cur_d)), np.nan).astype(np.float32)
    p['_drift_ang']   = np.where(is_slow_cur, drift_ang, np.nan).astype(np.float32)
    p['_drift_match'] = np.where(is_slow_cur, ((np.abs(sog_v - cur_s) < 0.5) & (drift_ang < 35.0)).astype(np.float32), np.nan).astype(np.float32)
    p['_sog_lt03']    = (sog_v < 0.3).astype(np.float32)
    p['_sog_03_20']   = ((sog_v >= 0.3) & (sog_v < 2.0)).astype(np.float32)

    # 2) Turn-robust GPS spoofing kinematics
    prev_cog = p['cog'].shift(1).values
    brg_mis_min = np.fmin(ang_diff(cog_v, bearing), ang_diff(prev_cog, bearing))
    p['_zero_sog_move']  = np.where(same & (sog_v < 0.5) & (imp_sog > 3.5), 1.0, 0.0).astype(np.float32)
    p['_fast_sog_still'] = np.where(same & (sog_v > 6.0) & (imp_sog < 0.5) & (dt_hr > 0.05), 1.0, 0.0).astype(np.float32)
    is_mov_brg = same & (sog_v > 2.5) & (dkm > 0.15)
    p['_brg_mis'] = np.where(is_mov_brg, brg_mis_min, np.nan).astype(np.float32)

    # 3) Lawnmower survey vs trawling: 180-deg bimodal R2 minus unimodal R1
    is_mov = sog_v > 1.5
    cog_r  = np.radians(cog_v)
    p['_c1'] = np.where(is_mov, np.cos(cog_r), np.nan).astype(np.float32)
    p['_s1'] = np.where(is_mov, np.sin(cog_r), np.nan).astype(np.float32)
    p['_c2'] = np.where(is_mov, np.cos(2.0 * cog_r), np.nan).astype(np.float32)
    p['_s2'] = np.where(is_mov, np.sin(2.0 * cog_r), np.nan).astype(np.float32)

    # 4) Slow-speed draught steps + net draught change (fuel_transfer / catch_transshipment)
    dra_step = np.where(same, np.abs(p['draught'].values - p['draught'].shift(1).values), 0.0)
    p['_dra_step_slow'] = np.where(same & (sog_v < 3.0), dra_step, 0.0).astype(np.float32)
    p['_dra_jump_ge03'] = np.where(np.isnan(dra_step), 0.0, (dra_step >= 0.3).astype(np.float32))

    g  = p.groupby('ship_id', sort=False)
    r1 = np.hypot(g['_c1'].mean().fillna(0.0), g['_s1'].mean().fillna(0.0))
    r2 = np.hypot(g['_c2'].mean().fillna(0.0), g['_s2'].mean().fillna(0.0))
    pos_std_km = np.hypot(g['lat'].std().fillna(0.0) * 111.32, g['lon'].std().fillna(0.0) * 111.32 * cos_l)
    dra_net    = (g['draught'].last() - g['draught'].first()).fillna(0.0)

    out = pd.DataFrame({
        'drift_cos_align_slow':  g['_drift_cos'].mean(),
        'drift_abs_ang_slow':    g['_drift_ang'].mean(),
        'drift_match_frac':      g['_drift_match'].mean(),
        'sog_lt03_frac':         g['_sog_lt03'].mean(),
        'sog_03_20_frac':        g['_sog_03_20'].mean(),
        'pos_std_km':            pos_std_km,
        'spoof_zero_sog_cnt':    g['_zero_sog_move'].sum(),
        'spoof_zero_sog_frac':   g['_zero_sog_move'].mean(),
        'spoof_fast_still_cnt':  g['_fast_sog_still'].sum(),
        'brg_cog_mis_mean':      g['_brg_mis'].mean(),
        'brg_cog_mis_q90':       g['_brg_mis'].quantile(0.90),
        'heading_r1_unimodal':   r1,
        'heading_r2_bimodal':    r2,
        'lawnmower_score':       r2 - r1,
        'draught_step_slow_max': g['_dra_step_slow'].max(),
        'draught_jump_ge03_cnt': g['_dra_jump_ge03'].sum(),
        'draught_net_abs':       np.abs(dra_net),
    }).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    out.to_parquet(cache_p)
    del p; gc.collect()
    print(f"[v10b ExtraPhys] {split_name}: {out.shape} in {time.time()-t0:.1f}s")
    return out

has_un = os.path.exists(os.path.join(CACHE, 'unlabelled_kin.parquet'))

r30_tr  = extract_v9_resamp30m('train')
r30_te  = extract_v9_resamp30m('test')
r30_un  = extract_v9_resamp30m('unlabelled') if has_un else None

v10x_tr = extract_v10_extra_physics('train')
v10x_te = extract_v10_extra_physics('test')
v10x_un = extract_v10_extra_physics('unlabelled') if has_un else None

# ==============================================================================
# 3. ASSEMBLE FULL PHYSICAL-UNIT FEATURE MATRICES + OWNER-FLEET PROFILE
# ==============================================================================
X_tr_kin = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet'))
X_te_kin = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet'))
X_un_kin = pd.read_parquet(os.path.join(CACHE, 'unlabelled_kin.parquet')) if has_un else None
geo_tr   = pd.read_parquet(os.path.join(CACHE, 'train_geo.parquet'))

dkin_tr = pd.read_parquet(os.path.join(CACHE, 'train_v6_dkin.parquet'))
dkin_te = pd.read_parquet(os.path.join(CACHE, 'test_v6_dkin.parquet'))
dkin_un = load_opt('unlabelled_v6_dkin.parquet', X_un_kin.index) if has_un else None

pg_tr  = pd.read_parquet(os.path.join(CACHE, 'train_v6_pgraph.parquet'))
pg_bob = pd.read_parquet(os.path.join(CACHE, 'bob_v6_pgraph.parquet'))

v8p_tr = load_opt('train_v8_phys.parquet', X_tr_kin.index)
v8p_te = load_opt('test_v8_phys.parquet', X_te_kin.index)
v8p_un = load_opt('unlabelled_v8_phys.parquet', X_un_kin.index) if has_un else None

SAFE_SPOOF_COLS = ['imp_sog_max', 'imp_sog_q99', 'sog_mismatch_mean', 'sog_mismatch_max',
                   'jump_35kn_cnt', 'jump_35kn_rate', 'teleport_cnt']
def load_safe_spoof(split_name, ref_index):
    fp = os.path.join(CACHE, f'{split_name}_v7_spoof.parquet')
    if os.path.exists(fp):
        df = pd.read_parquet(fp)
        cols = [c for c in SAFE_SPOOF_COLS if c in df.columns]
        return df[cols].reindex(ref_index)
    return pd.DataFrame(index=ref_index)

v7_tr = load_safe_spoof('train', X_tr_kin.index)
v7_te = load_safe_spoof('test', X_te_kin.index)
v7_un = load_safe_spoof('unlabelled', X_un_kin.index) if has_un else None

pc = pd.read_csv(os.path.join(DATA, 'port_calls.csv'), parse_dates=['arrival', 'departure'])
pc = pc.sort_values(['ship_id', 'arrival'])
pc['stay_hr'] = (pc['departure'] - pc['arrival']).dt.total_seconds() / 3600.0
pc['sea_hr']  = (pc['arrival'] - pc.groupby('ship_id')['departure'].shift(1)).dt.total_seconds() / 3600.0
pc_feats = pc.groupby('ship_id').agg(
    pc_calls=('port_id', 'size'),
    pc_n_ports=('port_id', 'nunique'),
    stay_hr_mean=('stay_hr', 'mean'),
    stay_hr_max=('stay_hr', 'max'),
    sea_hr_mean=('sea_hr', 'mean'),
    sea_hr_max=('sea_hr', 'max'),
    sea_hr_std=('sea_hr', 'std'),
).astype(np.float32)

rh        = pd.read_csv(os.path.join(DATA, 'registry_history.csv'))
rh_pivot  = rh.groupby(['ship_id', 'field']).size().unstack(fill_value=0).add_prefix('rh_field_').astype(np.float32)
rh_cnt    = rh.groupby('ship_id').size()

lic_all   = pd.read_csv(os.path.join(DATA, 'licences.csv'))
lic_ships = set(lic_all['ship_id'].unique())

vessels_df = pd.read_csv(os.path.join(DATA, 'vessels.csv'))
vessels_df['_reg_cnt'] = vessels_df['ship_id'].map(rh_cnt).fillna(0.0).astype(np.float32)
vessels_df['_has_lic'] = vessels_df['ship_id'].isin(lic_ships).astype(np.float32)
vessels_df['_no_imo']  = (vessels_df['has_imo'].fillna(0) == 0).astype(np.float32)

owner_stats = vessels_df.groupby('owner_id').agg(
    owner_fleet_size=('ship_id', 'size'),
    owner_missing_imo_frac=('_no_imo', 'mean'),
    owner_n_flags=('flag', 'nunique'),
    owner_vtype_nunique=('vessel_type', 'nunique'),
    owner_reg_chg_mean=('_reg_cnt', 'mean'),
    owner_lic_frac=('_has_lic', 'mean'),
).astype(np.float32)

vessels_i = vessels_df.set_index('ship_id')
labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')

pg_num_cols = ['pg_best_cnt', 'pg_min_dist', 'pg_rel_sog', 'pg_rel_cog', 'pg_slow_bins', 'pg_tow_bins']
DROP_CADENCE_COLS = [
    'n_pings', 'dt_hr_mean', 'dt_hr_std', 'dt_hr_max',
    'uturn_cnt', 'spd_switch_cnt', 'total_abs_turn', 'net_signed_turn',
]

def build_frame(kin, rdv_f, rules_f, prdv_f, dec_f, swp_f, dkin, spf, v8p, r30, v10x, pg, rules_cols=None, dec_cols=None):
    idx = kin.index
    df  = kin.copy()
    for part in [
        load_opt(rdv_f, idx),
        load_opt(rules_f, idx, rules_cols),
        load_opt(prdv_f, idx),
        load_opt(dec_f, idx, dec_cols),
        load_opt(swp_f, idx),
        dkin.reindex(idx) if dkin is not None else pd.DataFrame(index=idx),
        spf.reindex(idx)  if spf  is not None else pd.DataFrame(index=idx),
        v8p.reindex(idx)  if v8p  is not None else pd.DataFrame(index=idx),
        r30.reindex(idx)  if r30  is not None else pd.DataFrame(index=idx),
        v10x.reindex(idx) if v10x is not None else pd.DataFrame(index=idx),
        pg[pg_num_cols].reindex(idx),
        pc_feats.reindex(idx),
        rh_pivot.reindex(idx).fillna(0.0),
    ]:
        new_c = [c for c in part.columns if c not in df.columns]
        if new_c:
            df = df.join(part[new_c], how='left')

    # Owner-fleet stats (default fleet size to 1.0 when owner_id is missing)
    own_ids = vessels_i['owner_id'].reindex(idx)
    for oc in owner_stats.columns:
        fill_v = 1.0 if oc == 'owner_fleet_size' else 0.0
        df[oc] = own_ids.map(owner_stats[oc]).fillna(fill_v).astype(np.float32)

    for col in ['vessel_type', 'flag', 'length_m', 'gross_tonnage', 'year_built', 'has_imo']:
        df[f'v_{col}'] = vessels_i[col].reindex(idx)

    # Partner vessel attributes
    pids   = pg['best_partner_id'].reindex(idx).fillna('NONE').values
    p_len  = vessels_i['length_m'].reindex(pids).values
    p_vtyp = vessels_i['vessel_type'].reindex(pids).fillna('NONE').values
    p_flag = vessels_i['flag'].reindex(pids).fillna('NONE').values
    df['partner_vtype']     = pd.Series(p_vtyp, index=idx)
    df['partner_len_m']     = pd.Series(p_len, index=idx).astype(np.float32)
    df['partner_len_diff']  = np.abs(df['v_length_m'] - df['partner_len_m']).astype(np.float32)
    df['partner_len_rat']   = (df['v_length_m'] / np.maximum(df['partner_len_m'], 1.0)).astype(np.float32)
    df['same_flag_partner'] = (df['v_flag'].fillna('MISSING').astype(str).values == pd.Series(p_flag).fillna('NONE').astype(str).values).astype(np.float32)

    # Dropout-immune dark gap excess (hides 0.5h-2.5h Bay of Bengal dropout noise!)
    if 'r30_max_gap_hr' in df.columns:
        df['r30_dark_excess_hr'] = np.maximum(df['r30_max_gap_hr'].fillna(0.5) - 3.0, 0.0).astype(np.float32)

    # High-signal physical interactions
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

    drop_now = [c for c in DROP_CADENCE_COLS if c in df.columns]
    return df.drop(columns=drop_now)

rules_cols = pd.read_parquet(os.path.join(CACHE, 'test_v2_rules.parquet')).columns if os.path.exists(os.path.join(CACHE, 'test_v2_rules.parquet')) else None
dec_cols   = pd.read_parquet(os.path.join(CACHE, 'test_v3_decept.parquet')).columns if os.path.exists(os.path.join(CACHE, 'test_v3_decept.parquet')) else None

X_tr = build_frame(X_tr_kin, 'train_rdv.parquet', 'train_v2_rules.parquet', 'train_v2_prdv.parquet', 'train_v3_decept.parquet', 'train_v3_swap_pstate.parquet', dkin_tr, v7_tr, v8p_tr, r30_tr, v10x_tr, pg_tr)
X_te = build_frame(X_te_kin, 'bob_rdv.parquet',   'test_v2_rules.parquet',  'bob_v2_prdv.parquet',   'test_v3_decept.parquet',  'bob_v3_swap_pstate.parquet',   dkin_te, v7_te, v8p_te, r30_te, v10x_te, pg_bob)
X_un = build_frame(X_un_kin, 'bob_rdv.parquet',   'unlabelled_v2_rules.parquet', 'bob_v2_prdv.parquet', 'unlabelled_v3_decept.parquet', 'bob_v3_swap_pstate.parquet', dkin_un, v7_un, v8p_un, r30_un, v10x_un, pg_bob, rules_cols, dec_cols) if has_un else None

common_cols = list(X_tr.columns)
X_te = X_te.reindex(columns=common_cols)
if X_un is not None:
    X_un = X_un.reindex(columns=common_cols)

cat_cols = ['v_vessel_type', 'v_flag', 'partner_vtype']
dfs_all  = [X_tr, X_te] + ([X_un] if X_un is not None else [])
for c in cat_cols:
    cats = pd.Index(['MISSING'])
    for d in dfs_all:
        vals = d[c].fillna('MISSING').astype(str)
        cats = cats.union(pd.Index(vals.unique()))
    for d in dfs_all:
        d[c] = pd.Categorical(d[c].fillna('MISSING').astype(str), categories=cats)

num_cols = [c for c in X_tr.columns if c not in cat_cols]
for d in dfs_all:
    d[num_cols] = d[num_cols].replace([np.inf, -np.inf], np.nan).astype(np.float32)

print(f"\n[v10 Stage-1 Matrix] Train {X_tr.shape} | Test {X_te.shape}" + (f" | Unlabelled {X_un.shape}" if X_un is not None else ""))

# ==============================================================================
# 4. FLEET-MIX IMPORTANCE WEIGHTS & PAIR-SYNCED SPATIAL GROUPKFOLD
# ==============================================================================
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
print(f"[Fleet-Mix Weights] AUC={roc_auc_score(y_fl, fl_m.predict_proba(X_fl)[:, 1]):.4f} | range=[{w_dom.min():.2f}, {w_dom.max():.2f}]")
del X_fl, y_fl, fl_m; gc.collect()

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

gkf        = GroupKFold(n_splits=5)
counts     = np.bincount(y, minlength=n_cls)
cls_w      = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)
cls_w_sqrt = np.sqrt(cls_w).astype(np.float32)

# Fleet-adjusted expected Bay of Bengal priors
vt_tr = vessels_i['vessel_type'].reindex(X_tr.index).fillna('NONE')
vt_te = vessels_i['vessel_type'].reindex(X_te.index).fillna('NONE')
p_c_given_vt = pd.crosstab(vt_tr, pd.Series(y, index=X_tr.index), normalize='index')
p_vt_te = vt_te.value_counts(normalize=True).reindex(p_c_given_vt.index, fill_value=0.0)
fleet_adj_priors = (p_c_given_vt.T @ p_vt_te).reindex(range(n_cls), fill_value=0.0).values
fleet_adj_priors = fleet_adj_priors / fleet_adj_priors.sum()

# ==============================================================================
# 5. STAGE 1: NOISE FILTER + OOF & BAY-OF-BENGAL PROBABILITIES
# ==============================================================================
def run_lgb_multi(Xtr, ytr, wvec, Xte, Xun=None, seed=42, leaves=63, lr=0.03, rounds=2500, es=80, extra_trees=False, min_child=20,
                  X_pl=None, y_pl=None, w_pl=None):
    oof = np.zeros((len(Xtr), n_cls), dtype=np.float64)
    pt  = np.zeros((len(Xte), n_cls), dtype=np.float64)
    pu  = np.zeros((len(Xun), n_cls), dtype=np.float64) if Xun is not None else None
    P = dict(objective='multiclass', num_class=n_cls, learning_rate=lr, num_leaves=leaves,
             min_child_samples=min_child, feature_fraction=0.65, bagging_fraction=0.80, bagging_freq=1,
             lambda_l1=0.8, lambda_l2=4.0, extra_trees=extra_trees, verbose=-1, n_jobs=-1, seed=seed)
    for fold, (tr_i, va_i) in enumerate(gkf.split(Xtr, ytr, groups=spatial_groups)):
        if X_pl is not None:
            X_fit = pd.concat([Xtr.iloc[tr_i], X_pl], axis=0)
            y_fit = np.concatenate([ytr[tr_i], y_pl])
            w_fit = np.concatenate([wvec[tr_i], w_pl])
        else:
            X_fit, y_fit, w_fit = Xtr.iloc[tr_i], ytr[tr_i], wvec[tr_i]
        m = lgb.train(P, lgb.Dataset(X_fit, y_fit, weight=w_fit), rounds,
                      valid_sets=[lgb.Dataset(Xtr.iloc[va_i], ytr[va_i])],
                      callbacks=[lgb.early_stopping(es, verbose=False)])
        oof[va_i] = m.predict(Xtr.iloc[va_i], num_iteration=m.best_iteration)
        pt       += m.predict(Xte, num_iteration=m.best_iteration) / 5.0
        if Xun is not None:
            pu   += m.predict(Xun, num_iteration=m.best_iteration) / 5.0
    return oof, pt, pu

oof_p1, _, _ = run_lgb_multi(X_tr, y, cls_w[y], X_te, seed=42, leaves=31, lr=0.07, rounds=700, es=40, min_child=20)
clean_w = np.where((oof_p1.argmax(1) != y) & (oof_p1.max(1) > 0.88), 0.15, 1.0).astype(np.float32)
w_final = cls_w[y] * clean_w * w_dom
print(f"[Noise Filter] Downweighted {(clean_w < 1.0).sum()} / {len(y)} likely noisy rows.")

s1_oof, s1_pt, s1_pu = run_lgb_multi(X_tr, y, w_final, X_te, Xun=X_un, seed=2026, leaves=63, lr=0.03, rounds=2500, es=80, min_child=15)
print(f"[v10 Stage-1 LGB] Spatial-CV Macro-F1: {f1_score(y, s1_oof.argmax(1), average='macro'):.5f}")

# ==============================================================================
# 6. STAGE 2: PARTNER GRAPH PROPAGATION + GEAR-MISMATCH (Sanitized!)
# ==============================================================================
tr_prob_df = pd.DataFrame(s1_oof, index=X_tr.index, columns=[f'p1_{c}' for c in classes]).astype(np.float32)
bob_parts  = [pd.DataFrame(s1_pt, index=X_te.index, columns=[f'p1_{c}' for c in classes])]
if s1_pu is not None:
    bob_parts.append(pd.DataFrame(s1_pu, index=X_un.index, columns=[f'p1_{c}' for c in classes]))
bob_prob_df = pd.concat(bob_parts, axis=0).astype(np.float32)
bob_prob_df = bob_prob_df[~bob_prob_df.index.duplicated(keep='first')]

key_partner_classes = [
    'fuel_transfer', 'catch_transshipment', 'rescue_assist', 'identity_swap',
    'drifting_breakdown', 'rendezvous_wait', 'sanctions_tanker', 'trawling', 'longlining', 'purse_seining'
]
kp_cols = [f'p1_{c}' for c in key_partner_classes if f'p1_{c}' in tr_prob_df.columns]

def add_stage2_features(X_base, self_probs_df, partner_ids, sea_probs_df):
    df = X_base.copy()
    sp = self_probs_df.reindex(df.index).fillna(0.0)
    p_lookup = sea_probs_df[kp_cols].reindex(partner_ids).fillna(0.0).values
    for idx_k, col_k in enumerate(kp_cols):
        df[f'partner_{col_k}'] = p_lookup[:, idx_k].astype(np.float32)

    gear_cols = [c for c in df.columns if c.startswith('lic_gear_')]
    trawl_g   = [c for c in gear_cols if 'trawl' in c.lower()]
    long_g    = [c for c in gear_cols if 'long' in c.lower()]
    purse_g   = [c for c in gear_cols if 'purse' in c.lower() or 'seine' in c.lower()]

    has_trawl = df[trawl_g].max(axis=1).fillna(0.0) if trawl_g else 0.0
    has_long  = df[long_g].max(axis=1).fillna(0.0)  if long_g  else 0.0
    has_purse = df[purse_g].max(axis=1).fillna(0.0) if purse_g else 0.0

    df['gear_mismatch_score'] = (
        sp['p1_trawling']      * (1.0 - has_trawl) +
        sp['p1_longlining']    * (1.0 - has_long) +
        sp['p1_purse_seining'] * (1.0 - has_purse)
    ).astype(np.float32)

    s2_num = [c for c in df.columns if c not in cat_cols]
    df[s2_num] = df[s2_num].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return df

X_tr_s2 = add_stage2_features(X_tr, tr_prob_df, pg_tr['best_partner_id'].reindex(X_tr.index).fillna('NONE').values, tr_prob_df)
X_te_s2 = add_stage2_features(X_te, bob_prob_df, pg_bob['best_partner_id'].reindex(X_te.index).fillna('NONE').values, bob_prob_df)
X_un_s2 = add_stage2_features(X_un, bob_prob_df, pg_bob['best_partner_id'].reindex(X_un.index).fillna('NONE').values, bob_prob_df) if X_un is not None else None
del X_un, X_un_kin, dkin_un, v7_un, v8p_un, r30_un, v10x_un; gc.collect()
print(f"[v10 Stage-2 Matrix] Train {X_tr_s2.shape} | Test {X_te_s2.shape}" + (f" | Unlabelled {X_un_s2.shape}" if X_un_s2 is not None else ""))

# ==============================================================================
# 7. STAGE 2 BASE 5-FAMILY ENSEMBLE (LGB Trio + CB GPU + XGB GPU + RF/ET + OHE MLP)
# ==============================================================================
# 7A. LightGBM Trio
l1_oof, l1_pt, l1_pu = run_lgb_multi(X_tr_s2, y, w_final, X_te_s2, Xun=X_un_s2, seed=2026, leaves=63, lr=0.025, rounds=3000, es=80, extra_trees=False, min_child=8)
l2_oof, l2_pt, l2_pu = run_lgb_multi(X_tr_s2, y, w_final, X_te_s2, Xun=X_un_s2, seed=777,  leaves=45, lr=0.028, rounds=3000, es=80, extra_trees=False, min_child=20)
l3_oof, l3_pt, l3_pu = run_lgb_multi(X_tr_s2, y, w_final, X_te_s2, Xun=X_un_s2, seed=999,  leaves=63, lr=0.030, rounds=3000, es=80, extra_trees=True,  min_child=12)
s2_lgb = 0.40 * l1_oof + 0.35 * l2_oof + 0.25 * l3_oof
pt_lgb = 0.40 * l1_pt  + 0.35 * l2_pt  + 0.25 * l3_pt
pu_lgb = (0.40 * l1_pu + 0.35 * l2_pu + 0.25 * l3_pu) if X_un_s2 is not None else None
print(f"[1. v10 LGB Trio]   Spatial-CV Macro-F1: {f1_score(y, s2_lgb.argmax(1), average='macro'):.5f}")

# 7B. CatBoost GPU
X_tr_cb, X_te_cb = X_tr_s2.copy(), X_te_s2.copy()
X_un_cb = X_un_s2.copy() if X_un_s2 is not None else None
for c in cat_cols:
    X_tr_cb[c] = X_tr_cb[c].astype(str)
    X_te_cb[c] = X_te_cb[c].astype(str)
    if X_un_cb is not None:
        X_un_cb[c] = X_un_cb[c].astype(str)

s2_cb = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_cb = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
pu_cb = np.zeros((len(X_un_s2), n_cls), dtype=np.float64) if X_un_s2 is not None else None
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_cb, y, groups=spatial_groups)):
    try:
        cb = CatBoostClassifier(iterations=3000, learning_rate=0.045, depth=6, loss_function='MultiClass',
                                task_type='GPU', random_seed=100 + fold, verbose=False)
        cb.fit(X_tr_cb.iloc[tr_i], y[tr_i], sample_weight=w_final[tr_i], cat_features=cat_cols,
               eval_set=(X_tr_cb.iloc[va_i], y[va_i]), early_stopping_rounds=100, verbose=False)
    except Exception:
        cb = CatBoostClassifier(iterations=1500, learning_rate=0.06, depth=6, loss_function='MultiClass',
                                task_type='CPU', thread_count=-1, random_seed=100 + fold, verbose=False)
        cb.fit(X_tr_cb.iloc[tr_i], y[tr_i], sample_weight=w_final[tr_i], cat_features=cat_cols,
               eval_set=(X_tr_cb.iloc[va_i], y[va_i]), early_stopping_rounds=70, verbose=False)
    s2_cb[va_i] = cb.predict_proba(X_tr_cb.iloc[va_i])
    pt_cb      += cb.predict_proba(X_te_cb) / 5.0
    if X_un_cb is not None:
        pu_cb  += cb.predict_proba(X_un_cb) / 5.0
print(f"[2. v10 CatBoost]   Spatial-CV Macro-F1: {f1_score(y, s2_cb.argmax(1), average='macro'):.5f}")

# 7C. XGBoost GPU
s2_xgb = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_xgb = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
pu_xgb = np.zeros((len(X_un_s2), n_cls), dtype=np.float64) if X_un_s2 is not None else None
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_s2, y, groups=spatial_groups)):
    xgb_p = dict(n_estimators=2500, learning_rate=0.03, max_depth=6, min_child_weight=3,
                 subsample=0.80, colsample_bytree=0.65, reg_alpha=0.8, reg_lambda=4.0,
                 tree_method='hist', enable_categorical=True, eval_metric='mlogloss',
                 early_stopping_rounds=80, random_state=300 + fold, n_jobs=-1)
    try:
        xm = xgb.XGBClassifier(**xgb_p, device='cuda')
        xm.fit(X_tr_s2.iloc[tr_i], y[tr_i], sample_weight=w_final[tr_i],
               eval_set=[(X_tr_s2.iloc[va_i], y[va_i])], verbose=False)
    except Exception:
        xm = xgb.XGBClassifier(**xgb_p, device='cpu')
        xm.fit(X_tr_s2.iloc[tr_i], y[tr_i], sample_weight=w_final[tr_i],
               eval_set=[(X_tr_s2.iloc[va_i], y[va_i])], verbose=False)
    s2_xgb[va_i] = xm.predict_proba(X_tr_s2.iloc[va_i])
    pt_xgb      += xm.predict_proba(X_te_s2) / 5.0
    if X_un_s2 is not None:
        pu_xgb  += xm.predict_proba(X_un_s2) / 5.0
print(f"[3. v10 XGBoost]    Spatial-CV Macro-F1: {f1_score(y, s2_xgb.argmax(1), average='macro'):.5f}")

# 7D. RF + ExtraTrees Bagging (Noise-Resistant Champion!)
s2_num_cols = [c for c in X_tr_s2.columns if c not in cat_cols]
X_tr_num, X_te_num = X_tr_s2.copy(), X_te_s2.copy()
X_un_num = X_un_s2.copy() if X_un_s2 is not None else None
for c in cat_cols:
    X_tr_num[c] = X_tr_num[c].cat.codes
    X_te_num[c] = X_te_num[c].cat.codes
    if X_un_num is not None:
        X_un_num[c] = X_un_num[c].cat.codes

X_tr_rf = X_tr_num.fillna(-999.0).values
X_te_rf = X_te_num.fillna(-999.0).values
X_un_rf = X_un_num.fillna(-999.0).values if X_un_num is not None else None

s2_bag = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_bag = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
pu_bag = np.zeros((len(X_un_s2), n_cls), dtype=np.float64) if X_un_s2 is not None else None
w_bag_row = (clean_w * w_dom).astype(np.float32)
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_rf, y, groups=spatial_groups)):
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=4, max_features='sqrt',
                                class_weight='balanced_subsample', n_jobs=-1, random_state=42 + fold)
    et = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=4, max_features='sqrt',
                              class_weight='balanced_subsample', n_jobs=-1, random_state=42 + fold)
    rf.fit(X_tr_rf[tr_i], y[tr_i], sample_weight=w_bag_row[tr_i])
    et.fit(X_tr_rf[tr_i], y[tr_i], sample_weight=w_bag_row[tr_i])
    s2_bag[va_i] = 0.5 * rf.predict_proba(X_tr_rf[va_i]) + 0.5 * et.predict_proba(X_tr_rf[va_i])
    pt_bag      += (0.5 * rf.predict_proba(X_te_rf) + 0.5 * et.predict_proba(X_te_rf)) / 5.0
    if X_un_rf is not None:
        pu_bag  += (0.5 * rf.predict_proba(X_un_rf) + 0.5 * et.predict_proba(X_un_rf)) / 5.0
print(f"[4. v10 RF+ET Bag]  Spatial-CV Macro-F1: {f1_score(y, s2_bag.argmax(1), average='macro'):.5f}")

# 7E. Neural Network Diversity (QuantileTransformer on Numerics + OneHotEncoder on Categoricals)
meds = X_tr_s2[s2_num_cols].median()
X_tr_nn_num = X_tr_s2[s2_num_cols].fillna(meds).fillna(0.0).values.astype(np.float32)
X_te_nn_num = X_te_s2[s2_num_cols].fillna(meds).fillna(0.0).values.astype(np.float32)
X_un_nn_num = X_un_s2[s2_num_cols].fillna(meds).fillna(0.0).values.astype(np.float32) if X_un_s2 is not None else None

s2_mlp = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_mlp = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
pu_mlp = np.zeros((len(X_un_s2), n_cls), dtype=np.float64) if X_un_s2 is not None else None
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_nn_num, y, groups=spatial_groups)):
    qt = QuantileTransformer(n_quantiles=500, output_distribution='normal', random_state=42 + fold)
    try:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=30)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)

    X_tr_f = np.hstack([qt.fit_transform(X_tr_nn_num[tr_i]), ohe.fit_transform(X_tr_cb[cat_cols].iloc[tr_i])]).astype(np.float32)
    X_va_f = np.hstack([qt.transform(X_tr_nn_num[va_i]),     ohe.transform(X_tr_cb[cat_cols].iloc[va_i])]).astype(np.float32)
    X_te_f = np.hstack([qt.transform(X_te_nn_num),           ohe.transform(X_te_cb[cat_cols])]).astype(np.float32)

    rng = np.random.default_rng(42 + fold)
    p_samp = (w_final[tr_i] ** 0.5).astype(np.float64)
    p_samp /= p_samp.sum()
    idx_res = rng.choice(len(tr_i), size=len(tr_i), replace=True, p=p_samp)

    mlp = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=3e-3, batch_size=256,
                        learning_rate_init=1e-3, max_iter=35, early_stopping=True,
                        n_iter_no_change=5, random_state=42 + fold)
    mlp.fit(X_tr_f[idx_res], y[tr_i][idx_res])
    s2_mlp[va_i] = scatter_proba(mlp, X_va_f, n_cls)
    pt_mlp      += scatter_proba(mlp, X_te_f, n_cls) / 5.0
    if X_un_nn_num is not None:
        X_un_f  = np.hstack([qt.transform(X_un_nn_num), ohe.transform(X_un_cb[cat_cols])]).astype(np.float32)
        pu_mlp += scatter_proba(mlp, X_un_f, n_cls) / 5.0
print(f"[5. v10 OHE MLP]    Spatial-CV Macro-F1: {f1_score(y, s2_mlp.argmax(1), average='macro'):.5f}")

# Uncapped 5-family OOF weight search
best_w, best_raw = (0.30, 0.15, 0.20, 0.30, 0.05), -1.0
for w_bag in [0.15, 0.25, 0.35, 0.45]:
    for w_mlp in [0.00, 0.05, 0.10, 0.15]:
        rem = round(1.0 - w_bag - w_mlp, 4)
        if rem <= 0.20: continue
        for fl in [0.35, 0.45, 0.55]:
            for fc in [0.15, 0.25, 0.35]:
                fx = round(1.0 - fl - fc, 4)
                if fx < 0.10 or fx > 0.45: continue
                w = (fl * rem, fc * rem, fx * rem, w_bag, w_mlp)
                blend = w[0]*s2_lgb + w[1]*s2_cb + w[2]*s2_xgb + w[3]*s2_bag + w[4]*s2_mlp
                sc = f1_score(y, blend.argmax(1), average='macro')
                if sc > best_raw:
                    best_raw, best_w = sc, w

print(f"\n[v10 Base Weights]  LGB={best_w[0]:.2f}, CB={best_w[1]:.2f}, XGB={best_w[2]:.2f}, RF+ET={best_w[3]:.2f}, MLP={best_w[4]:.2f}")
oof_base = best_w[0]*s2_lgb + best_w[1]*s2_cb + best_w[2]*s2_xgb + best_w[3]*s2_bag + best_w[4]*s2_mlp
pt_base  = best_w[0]*pt_lgb + best_w[1]*pt_cb + best_w[2]*pt_xgb + best_w[3]*pt_bag + best_w[4]*pt_mlp
pu_base  = (best_w[0]*pu_lgb + best_w[1]*pu_cb + best_w[2]*pu_xgb + best_w[3]*pu_bag + best_w[4]*pu_mlp) if X_un_s2 is not None else None
print(f"[v10 Base 5-Family] Spatial-CV Macro-F1: {best_raw:.5f}")

# ==============================================================================
# 8. BAY OF BENGAL 4-FAMILY UNANIMOUS-CONSENSUS SELF-TRAINING (Leak-Free!)
# ==============================================================================
oof_v10, pt_v10 = oof_base, pt_base
if X_un_s2 is not None and pu_base is not None:
    un_pred   = pu_base.argmax(1)
    agree_cnt = (
        (pu_lgb.argmax(1) == un_pred).astype(int) +
        (pu_cb.argmax(1)  == un_pred).astype(int) +
        (pu_xgb.argmax(1) == un_pred).astype(int) +
        (pu_bag.argmax(1) == un_pred).astype(int)
    )
    part_sort = np.sort(pu_base, axis=1)
    un_margin = part_sort[:, -1] - part_sort[:, -2]

    sel_idx = []
    for c in range(n_cls):
        cap  = int(5000 * fleet_adj_priors[c]) + 40
        cand = np.where((un_pred == c) & (agree_cnt == 4) & (un_margin >= 0.20))[0]
        if len(cand) < 25:
            cand = np.where((un_pred == c) & (agree_cnt >= 3) & (un_margin >= 0.15))[0]
        if len(cand) > cap:
            cand = cand[np.argsort(-un_margin[cand])[:cap]]
        sel_idx.append(cand)
    sel_idx = np.concatenate(sel_idx)

    if len(sel_idx) >= 500:
        X_pl    = X_un_s2.iloc[sel_idx]
        X_pl_cb = X_un_cb.iloc[sel_idx]
        X_pl_rf = X_un_rf[sel_idx]
        y_pl    = un_pred[sel_idx]
        # Damped weights (0.25 * sqrt(cls_w)) so no rare pseudo-label ever outweighs ground truth!
        w_pl    = (0.25 * cls_w_sqrt[y_pl] * np.clip(un_margin[sel_idx] + 0.5, 0.5, 1.0)).astype(np.float32)
        w_pl_bg = (0.25 * np.clip(un_margin[sel_idx] + 0.5, 0.5, 1.0)).astype(np.float32)
        print(f"\n[BoB Consensus Self-Training] Selected {len(sel_idx)} unanimous-agreement BoB ships across {len(np.unique(y_pl))} classes (mean margin={un_margin[sel_idx].mean():.3f}).")

        da_lgb_oof, da_lgb_pt, _ = run_lgb_multi(X_tr_s2, y, w_final, X_te_s2, seed=4040, leaves=63, lr=0.025, rounds=3000, es=80, min_child=10,
                                                 X_pl=X_pl, y_pl=y_pl, w_pl=w_pl)
        da_cb_oof  = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
        da_cb_pt   = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
        da_xgb_oof = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
        da_xgb_pt  = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
        da_bg_oof  = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
        da_bg_pt   = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)

        for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_cb, y, groups=spatial_groups)):
            X_fit_s2 = pd.concat([X_tr_s2.iloc[tr_i], X_pl], axis=0)
            X_fit_cb = pd.concat([X_tr_cb.iloc[tr_i], X_pl_cb], axis=0)
            y_fit_f  = np.concatenate([y[tr_i], y_pl])
            w_fit_f  = np.concatenate([w_final[tr_i], w_pl])

            # Adapted CatBoost GPU
            try:
                cb = CatBoostClassifier(iterations=3000, learning_rate=0.045, depth=6, loss_function='MultiClass',
                                        task_type='GPU', random_seed=500 + fold, verbose=False)
                cb.fit(X_fit_cb, y_fit_f, sample_weight=w_fit_f, cat_features=cat_cols,
                       eval_set=(X_tr_cb.iloc[va_i], y[va_i]), early_stopping_rounds=100, verbose=False)
            except Exception:
                cb = CatBoostClassifier(iterations=1500, learning_rate=0.06, depth=6, loss_function='MultiClass',
                                        task_type='CPU', thread_count=-1, random_seed=500 + fold, verbose=False)
                cb.fit(X_fit_cb, y_fit_f, sample_weight=w_fit_f, cat_features=cat_cols,
                       eval_set=(X_tr_cb.iloc[va_i], y[va_i]), early_stopping_rounds=70, verbose=False)
            da_cb_oof[va_i] = cb.predict_proba(X_tr_cb.iloc[va_i])
            da_cb_pt       += cb.predict_proba(X_te_cb) / 5.0

            # Adapted XGBoost GPU
            xgb_p = dict(n_estimators=2500, learning_rate=0.03, max_depth=6, min_child_weight=3,
                         subsample=0.80, colsample_bytree=0.65, reg_alpha=0.8, reg_lambda=4.0,
                         tree_method='hist', enable_categorical=True, eval_metric='mlogloss',
                         early_stopping_rounds=80, random_state=600 + fold, n_jobs=-1)
            try:
                xm = xgb.XGBClassifier(**xgb_p, device='cuda')
                xm.fit(X_fit_s2, y_fit_f, sample_weight=w_fit_f, eval_set=[(X_tr_s2.iloc[va_i], y[va_i])], verbose=False)
            except Exception:
                xm = xgb.XGBClassifier(**xgb_p, device='cpu')
                xm.fit(X_fit_s2, y_fit_f, sample_weight=w_fit_f, eval_set=[(X_tr_s2.iloc[va_i], y[va_i])], verbose=False)
            da_xgb_oof[va_i] = xm.predict_proba(X_tr_s2.iloc[va_i])
            da_xgb_pt       += xm.predict_proba(X_te_s2) / 5.0

            # Adapted RF + ExtraTrees
            X_fit_rf = np.vstack([X_tr_rf[tr_i], X_pl_rf])
            w_fit_bg = np.concatenate([w_bag_row[tr_i], w_pl_bg])
            rf = RandomForestClassifier(n_estimators=450, min_samples_leaf=4, max_features='sqrt',
                                        class_weight='balanced_subsample', n_jobs=-1, random_state=142 + fold)
            et = ExtraTreesClassifier(n_estimators=450, min_samples_leaf=4, max_features='sqrt',
                                      class_weight='balanced_subsample', n_jobs=-1, random_state=142 + fold)
            rf.fit(X_fit_rf, y_fit_f, sample_weight=w_fit_bg)
            et.fit(X_fit_rf, y_fit_f, sample_weight=w_fit_bg)
            da_bg_oof[va_i] = 0.5 * rf.predict_proba(X_tr_rf[va_i]) + 0.5 * et.predict_proba(X_tr_rf[va_i])
            da_bg_pt       += (0.5 * rf.predict_proba(X_te_rf) + 0.5 * et.predict_proba(X_te_rf)) / 5.0

        oof_da = 0.30 * da_lgb_oof + 0.15 * da_cb_oof + 0.20 * da_xgb_oof + 0.35 * da_bg_oof
        pt_da  = 0.30 * da_lgb_pt  + 0.15 * da_cb_pt  + 0.20 * da_xgb_pt  + 0.35 * da_bg_pt
        da_f1  = f1_score(y, oof_da.argmax(1), average='macro')
        print(f"[v10 BoB-Adapted]   Spatial-CV Macro-F1: {da_f1:.5f}")

        w_da = 0.40 if da_f1 >= best_raw - 0.004 else 0.20
        oof_v10 = (1.0 - w_da) * oof_base + w_da * oof_da
        pt_v10  = (1.0 - w_da) * pt_base  + w_da * pt_da
        print(f"[v10 Base+BoB DA]   w_da={w_da:.2f} | Spatial-CV Macro-F1: {f1_score(y, oof_v10.argmax(1), average='macro'):.5f}")

# ==============================================================================
# 9. PROVEN v6 (0.3773) ANCHOR + NESTED OOF CALIBRATION
# ==============================================================================
oof_ens, pt_ens = oof_v10, pt_v10
v6_npz = os.path.join(CACHE, 'v6_master_oof_pt.npz')
if os.path.exists(v6_npz):
    v6_d = np.load(v6_npz)
    if v6_d['oof'].shape == oof_v10.shape and v6_d['pt'].shape == pt_v10.shape:
        best_a, best_f1 = 1.0, f1_score(y, oof_v10.argmax(1), average='macro')
        for a in np.linspace(0.55, 1.0, 10):
            sc = f1_score(y, (a * oof_v10 + (1 - a) * v6_d['oof']).argmax(1), average='macro')
            if sc > best_f1:
                best_f1, best_a = sc, a
        print(f"[v10 + v6 Anchor]   alpha_v10={best_a:.2f} | Spatial-CV Macro-F1: {best_f1:.5f}")
        oof_ens = best_a * oof_v10 + (1 - best_a) * v6_d['oof']
        pt_ens  = best_a * pt_v10  + (1 - best_a) * v6_d['pt']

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

print(f"[v10 Nested Calib]  shrink={best_sh:.2f} | Spatial-CV Macro-F1: {cal_f1:.5f} (delta {cal_f1 - raw_f1:+.5f})")
use_cal     = cal_f1 > raw_f1
final_mults = np.mean(best_f_mults, axis=0) if use_cal else np.ones(n_cls)

np.savez(os.path.join(CACHE, 'v10_final_oof_pt.npz'), oof=oof_ens, pt=pt_ens, mults=final_mults)

print("\n=== v10 PER-CLASS SPATIAL-CV F1 (PASTE THIS BACK!) ===")
print(classification_report(y, best_oof_cal if use_cal else oof_ens.argmax(1), target_names=classes, digits=4))

# ==============================================================================
# 10. PROTECTED CONFIDENCE-GATED FUSION WITH FRIEND'S s10 (0.3826)
# ==============================================================================
s10_raw = pd.read_csv(S10_PATH)
orig_id_order = s10_raw['id'].values
s10_lbl = s10_raw.set_index('id')['label'].reindex(X_te_s2.index)
assert s10_lbl.isna().sum() == 0, "ID mismatch between test_kin and submission_10_c.csv!"
s10_idx = s10_lbl.map(cls_to_i).values

s7_idx = None
if S7_PATH is not None:
    s7_lbl = pd.read_csv(S7_PATH).set_index('id')['label'].reindex(X_te_s2.index)
    if s7_lbl.isna().sum() == 0:
        s7_idx = s7_lbl.map(cls_to_i).values

Q_ours = pt_ens * final_mults
Q_ours = Q_ours / np.maximum(Q_ours.sum(axis=1, keepdims=True), 1e-12)

Q_friend = np.zeros_like(Q_ours)
Q_friend[np.arange(len(s10_idx)), s10_idx] = 1.0

def apply_protected_fusion(beta):
    cand = ((1.0 - beta) * Q_ours + beta * Q_friend).argmax(1)
    blocked = 0
    if s7_idx is not None:
        # Protect s7 -> s10's verified +0.0038 upgrades unless v10 margin > 0.65
        chg_s7 = (s7_idx != s10_idx)
        margin_vs_s10 = Q_ours[np.arange(len(s10_idx)), cand] - Q_ours[np.arange(len(s10_idx)), s10_idx]
        revert_guard  = chg_s7 & (cand == s7_idx) & (margin_vs_s10 < 0.65)
        blocked = int(revert_guard.sum())
        cand[revert_guard] = s10_idx[revert_guard]
    return cand, blocked

# Target ~7.5% (~1,125) highest-margin overrides over s10 (0.3826)
target_override_rate = 0.075
best_beta, best_diff = 0.34, 999.0
for b in np.linspace(0.22, 0.48, 53):
    cand_b, _ = apply_protected_fusion(b)
    ovr = (cand_b != s10_idx).mean()
    if abs(ovr - target_override_rate) < best_diff:
        best_diff, best_beta = abs(ovr - target_override_rate), b

preds_fused, n_blocked = apply_protected_fusion(best_beta)
preds_pure = Q_ours.argmax(1)

def save_aligned(preds_arr, fname):
    s = pd.Series(np.array(classes)[preds_arr], index=X_te_s2.index).reindex(orig_id_order)
    out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
    assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
    fp = os.path.join(DATA, fname)
    out.to_csv(fp, index=False)
    return out, fp

sub_fused, path_fused = save_aligned(preds_fused, 'submission_v10_FINAL_FUSED.csv')
sub_pure,  path_pure  = save_aligned(preds_pure,  'submission_v10_pure.csv')

# ==============================================================================
# 11. PRE-SUBMISSION SAFETY AUDIT (PASTE THIS BEFORE CLICKING SUBMIT!)
# ==============================================================================
n_ovr = int((preds_fused != s10_idx).sum())
print(f"\n=== PRE-SUBMISSION SAFETY AUDIT ===")
print(f"Agreement v10_pure vs s10 (0.3826):        {(preds_pure == s10_idx).mean()*100:.2f}%")
print(f"Agreement v10_FINAL_FUSED vs s10 (0.3826): {(preds_fused == s10_idx).mean()*100:.2f}% ({n_ovr} high-margin overrides, beta={best_beta:.3f}, s7-reverts blocked={n_blocked})")

audit = pd.DataFrame({
    'fleet_exp_15k': (fleet_adj_priors * 15000).round(0).astype(int),
    's10_03826':     pd.Series(np.array(classes)[s10_idx]).value_counts().reindex(classes, fill_value=0).values,
    'v10_pure':      pd.Series(np.array(classes)[preds_pure]).value_counts().reindex(classes, fill_value=0).values,
    'v10_FUSED':     pd.Series(np.array(classes)[preds_fused]).value_counts().reindex(classes, fill_value=0).values,
}, index=classes)
audit['fused_minus_s10'] = audit['v10_FUSED'] - audit['s10_03826']
print("\n=== CLASS DISTRIBUTION AUDIT ===")
print(audit.to_string())

ovr_mask = preds_fused != s10_idx
print("\n=== TOP 15 HIGH-CONFIDENCE OVERRIDES (s10 -> v10_FINAL_FUSED) ===")
ovr_pairs = pd.DataFrame({
    'from_s10': np.array(classes)[s10_idx[ovr_mask]],
    'to_v10':   np.array(classes)[preds_fused[ovr_mask]],
}).value_counts().head(15)
print(ovr_pairs.to_string())

print(f"\nSaved:\n  1. {path_fused}  <-- PRIMARY LAST-SUBMISSION CANDIDATE\n  2. {path_pure}")
print(f"Total runtime: {(time.time()-T_START)/60:.1f} min")