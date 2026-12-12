r"""
Dark Fleet Round 2 - v8 Breakthrough Pipeline (Domain-Shift Fix + Prior Alignment)
Target Hardware: Local RTX 4050 GPU + 16GB RAM
Save in: D:\ml project round 2\run_v8_breakthrough.py
Run in terminal: python run_v8_breakthrough.py
"""
import os, gc, time, warnings
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report, roc_auc_score

warnings.filterwarnings('ignore')
T_START = time.time()

# ==============================================================================
# 0. PATHS & HELPERS
# ==============================================================================
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")
os.makedirs(CACHE, exist_ok=True)

def load_opt(fname, ref_index, fallback_cols=None):
    fp = os.path.join(CACHE, fname)
    if os.path.exists(fp):
        return pd.read_parquet(fp).reindex(ref_index)
    if fallback_cols is not None:
        return pd.DataFrame(index=ref_index, columns=fallback_cols, dtype=np.float32)
    return pd.DataFrame(index=ref_index)

# ==============================================================================
# 1. LOAD CACHED FEATURES (v1 + v2 + v3 + v6 + ONLY Sea-Invariant v7 Spoof)
# ==============================================================================
has_un = os.path.exists(os.path.join(CACHE, 'unlabelled_kin.parquet'))

X_tr_kin = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet'))
X_te_kin = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet'))
X_un_kin = pd.read_parquet(os.path.join(CACHE, 'unlabelled_kin.parquet')) if has_un else None
geo_tr   = pd.read_parquet(os.path.join(CACHE, 'train_geo.parquet'))

dkin_tr = pd.read_parquet(os.path.join(CACHE, 'train_v6_dkin.parquet'))
dkin_te = pd.read_parquet(os.path.join(CACHE, 'test_v6_dkin.parquet'))
dkin_un = load_opt('unlabelled_v6_dkin.parquet', X_un_kin.index) if has_un else None

pg_tr  = pd.read_parquet(os.path.join(CACHE, 'train_v6_pgraph.parquet'))
pg_bob = pd.read_parquet(os.path.join(CACHE, 'bob_v6_pgraph.parquet'))

# Keep ONLY sea-invariant kinematic spoofing columns from v7 (drop UTC night & coastal tower features!)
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

def extract_v8_physics(split_name):
    cache_p = os.path.join(CACHE, f'{split_name}_v8_phys.parquet')
    if os.path.exists(cache_p):
        print(f"[Cache] Loaded {split_name}_v8_phys.parquet")
        return pd.read_parquet(cache_p)

    pq_path = os.path.join(DATA, f'{split_name}_pings.parquet')
    if not os.path.exists(pq_path):
        return pd.DataFrame()

    t0 = time.time()
    p = pd.read_parquet(
        pq_path,
        columns=['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'nav_status', 'draught',
                 'dim_bow', 'dim_stern', 'current_speed', 'current_dir']
    ).drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts']).reset_index(drop=True)

    same = p['ship_id'].eq(p['ship_id'].shift(1))
    p['_dra_step'] = np.where(same, np.abs(p['draught'] - p['draught'].shift(1)), 0.0).astype(np.float32)

    is_slow = p['sog'].values < 2.5
    p['_cur_sog_rat']  = np.where(is_slow, p['sog'].values / np.maximum(p['current_speed'].values, 0.1), np.nan).astype(np.float32)
    p['_cur_sog_diff'] = np.where(is_slow, np.abs(p['sog'].values - p['current_speed'].values), np.nan).astype(np.float32)

    cos_l = np.cos(np.radians(p['lat'].mean()))
    pxy   = np.column_stack([p['lat'].values * 111.32, p['lon'].values * 111.32 * cos_l])

    ports = pd.read_csv(os.path.join(DATA, 'ports.csv'))
    for knd in ('commercial', 'fishing', 'offshore_anchorage'):
        sub_p = ports[ports['kind'] == knd]
        xy = np.column_stack([sub_p['lat'].values * 111.32, sub_p['lon'].values * 111.32 * cos_l])
        d, _ = cKDTree(xy).query(pxy, k=1)
        p[f'_d_{knd}'] = d.astype(np.float32)

    zones = pd.read_csv(os.path.join(DATA, 'protected_zones.csv'))
    zxy   = np.column_stack([zones['lat'].values * 111.32, zones['lon'].values * 111.32 * cos_l])
    zd, _ = cKDTree(zxy).query(pxy, k=1)
    p['_d_mpa'] = zd.astype(np.float32)

    # Fishing-state valid licence fraction
    secs = pd.read_csv(os.path.join(DATA, 'sectors.csv')).reset_index(drop=True)
    lat_v, lon_v = p['lat'].values, p['lon'].values
    s_lat0, s_lat1 = secs['lat_min'].values, secs['lat_max'].values
    s_lon0, s_lon1 = secs['lon_min'].values, secs['lon_max'].values
    ping_sec = np.full(len(p), -1, dtype=np.int16)
    for start in range(0, len(p), 500000):
        end = min(start + 500000, len(p))
        m = (lat_v[start:end, None] >= s_lat0) & (lat_v[start:end, None] < s_lat1) & (lon_v[start:end, None] >= s_lon0) & (lon_v[start:end, None] < s_lon1)
        has_s = m.any(axis=1)
        idx_s = np.full(end - start, -1, dtype=np.int16)
        idx_s[has_s] = m[has_s].argmax(axis=1).astype(np.int16)
        ping_sec[start:end] = idx_s

    lic = pd.read_csv(os.path.join(DATA, 'licences.csv'))
    epoch = pd.Timestamp('1970-01-01')
    lic['t0'] = (pd.to_datetime(lic['valid_from']) - epoch).dt.total_seconds().astype(np.int64)
    lic['t1'] = (pd.to_datetime(lic['valid_to']) - epoch).dt.total_seconds().astype(np.int64) + 86399
    sec_map = {sid: i for i, sid in enumerate(secs['sector_id'].values)}
    lic['s_idx'] = lic['sector_id'].map(sec_map).fillna(-1).astype(np.int16)

    g = p.groupby('ship_id', sort=False)
    ship_idx = g.size().index
    lic_ok = np.zeros(len(p), dtype=bool)
    lic_sub = lic[lic['ship_id'].isin(set(ship_idx)) & (lic['s_idx'] >= 0)]
    if len(lic_sub) > 0:
        lic_by_ship = {}
        for row in lic_sub[['ship_id', 's_idx', 't0', 't1']].itertuples(index=False):
            lic_by_ship.setdefault(row.ship_id, []).append((row.s_idx, row.t0, row.t1))
        ts_arr, sid_arr = p['ts'].values, p['ship_id'].values
        changes = np.flatnonzero(sid_arr[1:] != sid_arr[:-1]) + 1
        for st, en in zip(np.concatenate(([0], changes)), np.concatenate((changes, [len(sid_arr)]))):
            recs = lic_by_ship.get(sid_arr[st])
            if not recs:
                continue
            ps, pt = ping_sec[st:en], ts_arr[st:en]
            ok = np.zeros(en - st, dtype=bool)
            for si_l, t0_l, t1_l in recs:
                ok |= (ps == si_l) & (pt >= t0_l) & (pt <= t1_l)
            lic_ok[st:en] = ok

    is_fish_ping = (p['sog'].values < 6.0) | (p['nav_status'].values == 7)
    p['_lic_fish_ok'] = np.where(is_fish_ping, lic_ok.astype(np.float32), np.nan).astype(np.float32)

    lat_span = (g['lat'].max() - g['lat'].min()) * 111.32
    lon_span = (g['lon'].max() - g['lon'].min()) * 111.32 * cos_l

    out = pd.DataFrame({
        'dim_bow_nunique':     g['dim_bow'].nunique().astype(np.float32),
        'dim_stern_nunique':   g['dim_stern'].nunique().astype(np.float32),
        'dim_bow_std':         g['dim_bow'].std().fillna(0.0).astype(np.float32),
        'dim_stern_std':       g['dim_stern'].std().fillna(0.0).astype(np.float32),
        'draught_nunique':     g['draught'].nunique().astype(np.float32),
        'draught_range':       (g['draught'].max() - g['draught'].min()).astype(np.float32),
        'draught_step_max':    g['_dra_step'].max().astype(np.float32),
        'bbox_km':             np.hypot(lat_span, lon_span).astype(np.float32),
        'cur_sog_rat_slow':    g['_cur_sog_rat'].mean().astype(np.float32),
        'cur_sog_diff_slow':   g['_cur_sog_diff'].mean().astype(np.float32),
        'd_comm_min':          g['_d_commercial'].min().astype(np.float32),
        'd_fish_min':          g['_d_fishing'].min().astype(np.float32),
        'd_anch_min':          g['_d_offshore_anchorage'].min().astype(np.float32),
        'd_mpa_min':           g['_d_mpa'].min().astype(np.float32),
        'd_mpa_q10':           g['_d_mpa'].quantile(0.10).astype(np.float32),
        'lic_valid_fish_frac': g['_lic_fish_ok'].mean().astype(np.float32),
    }, index=ship_idx)
    out.index.name = 'ship_id'
    out = out.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    out.to_parquet(cache_p)
    del p; gc.collect()
    print(f"[v8 Physics] {split_name}: {out.shape} in {time.time()-t0:.1f}s")
    return out

v8p_tr = extract_v8_physics('train')
v8p_te = extract_v8_physics('test')
v8p_un = extract_v8_physics('unlabelled') if has_un else None

# Port-call time-at-sea & Registry history field counts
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

rh       = pd.read_csv(os.path.join(DATA, 'registry_history.csv'))
rh_pivot = rh.groupby(['ship_id', 'field']).size().unstack(fill_value=0).add_prefix('rh_field_').astype(np.float32)

vessels_i   = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id')
owner_fleet = vessels_i['owner_id'].value_counts()
labels_df   = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')

pg_num_cols = ['pg_best_cnt', 'pg_min_dist', 'pg_rel_sog', 'pg_rel_cog', 'pg_slow_bins', 'pg_tow_bins']

def build_frame(kin, rdv_f, rules_f, prdv_f, dec_f, swp_f, dkin, spf, v8p, pg, rules_cols=None, dec_cols=None):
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
        pg[pg_num_cols].reindex(idx),
        pc_feats.reindex(idx),
        rh_pivot.reindex(idx).fillna(0.0),
    ]:
        new_c = [c for c in part.columns if c not in df.columns]
        if new_c:
            df = df.join(part[new_c], how='left')

    df['owner_fleet_size'] = vessels_i['owner_id'].map(owner_fleet).reindex(idx).fillna(1).astype(np.float32)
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
    df['same_flag_partner'] = (df['v_flag'].astype(str).values == p_flag.astype(str)).astype(np.float32)

    # Reporting-rate-invariant gap features (BEFORE sea-level rank normalization)
    df['dt_hr_gap_ratio']  = (df['dt_hr_max'] / np.maximum(df['dt_hr_mean'], 0.05)).astype(np.float32)
    df['dt_hr_cv']         = (df['dt_hr_std'] / np.maximum(df['dt_hr_mean'], 0.05)).astype(np.float32)
    df['dt_hr_z']          = ((df['dt_hr_max'] - df['dt_hr_mean']) / np.maximum(df['dt_hr_std'], 0.05)).astype(np.float32)
    df['ping_rate_per_hr'] = (df['n_pings'] / np.maximum(df['duration_hr'], 1.0)).astype(np.float32)

    # High-signal domain interactions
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
    if 'dt_hr_max' in df.columns and 'shore_mean' in df.columns:
        df['dark_offshore_score'] = df['dt_hr_gap_ratio'] * np.log1p(np.maximum(df['shore_mean'], 0.0))
    if 'slow_frac' in df.columns and 'port_dist_min' in df.columns:
        df['anchor_port_ratio']   = df['slow_frac'] / np.maximum(df['port_dist_min'], 0.5)
    return df

rules_cols = pd.read_parquet(os.path.join(CACHE, 'test_v2_rules.parquet')).columns if os.path.exists(os.path.join(CACHE, 'test_v2_rules.parquet')) else None
dec_cols   = pd.read_parquet(os.path.join(CACHE, 'test_v3_decept.parquet')).columns if os.path.exists(os.path.join(CACHE, 'test_v3_decept.parquet')) else None

X_tr = build_frame(X_tr_kin, 'train_rdv.parquet', 'train_v2_rules.parquet', 'train_v2_prdv.parquet', 'train_v3_decept.parquet', 'train_v3_swap_pstate.parquet', dkin_tr, v7_tr, v8p_tr, pg_tr)
X_te = build_frame(X_te_kin, 'bob_rdv.parquet',   'test_v2_rules.parquet',  'bob_v2_prdv.parquet',   'test_v3_decept.parquet',  'bob_v3_swap_pstate.parquet',   dkin_te, v7_te, v8p_te, pg_bob)
X_un = build_frame(X_un_kin, 'bob_rdv.parquet',   'unlabelled_v2_rules.parquet', 'bob_v2_prdv.parquet', 'unlabelled_v3_decept.parquet', 'bob_v3_swap_pstate.parquet', dkin_un, v7_un, v8p_un, pg_bob, rules_cols, dec_cols) if has_un else None

# Strict column alignment across Train, Test, Unlabelled
common_cols = list(X_tr.columns)
X_te = X_te.reindex(columns=common_cols)
if X_un is not None:
    X_un = X_un.reindex(columns=common_cols)

cat_cols = ['v_vessel_type', 'v_flag', 'partner_vtype']
dfs_all  = [X_tr, X_te] + ([X_un] if X_un is not None else [])
for c in cat_cols:
    cats = pd.Index([])
    for d in dfs_all:
        cats = cats.union(pd.Index(d[c].dropna().astype(str).unique()))
    for d in dfs_all:
        d[c] = pd.Categorical(d[c].astype(str), categories=cats)

num_cols = [c for c in X_tr.columns if c not in cat_cols]
for d in dfs_all:
    d[num_cols] = d[num_cols].replace([np.inf, -np.inf], np.nan).astype(np.float32)

# ==============================================================================
# 2. ADVERSARIAL VALIDATION + SELECTIVE SEA/REPORTING RANK NORMALIZATION
# ==============================================================================
X_adv = pd.concat([X_tr[num_cols], X_te[num_cols]], axis=0, ignore_index=True)
y_adv = np.concatenate([np.zeros(len(X_tr), dtype=np.int8), np.ones(len(X_te), dtype=np.int8)])
adv_m = lgb.LGBMClassifier(n_estimators=150, num_leaves=31, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=-1, verbose=-1)
adv_m.fit(X_adv, y_adv)
adv_imp = pd.Series(adv_m.booster_.feature_importance(importance_type='gain'), index=num_cols).sort_values(ascending=False)
adv_auc = roc_auc_score(y_adv, adv_m.predict_proba(X_adv)[:, 1])
print(f"\n[Adversarial Validation] Sea-Separation Train-AUC: {adv_auc:.4f}")
print("Top 10 Domain-Shifting Features (Arabian Sea vs Bay of Bengal):")
print(adv_imp.head(10).round(1).to_string())

# Rank-normalize ONLY sea-environment & AIS reporting-rate features within each sea.
# Preserve physical speed (sog_*) and vessel size (ais_len_*, v_length_m) scales!
ENV_REPORT_COLS = {
    'dt_hr_mean', 'dt_hr_std', 'dt_hr_max', 'n_pings', 'ping_rate_per_hr',
    'depth_mean', 'depth_std', 'rssi_mean', 'rssi_std',
    'wind_mean', 'wave_mean', 'cur_spd_mean',
    'shore_mean', 'shore_min', 'shore_max',
    'port_dist_min', 'port_dist_mean', 'd_comm_min', 'd_fish_min', 'd_anch_min',
}
shifted_cols = [c for c in ENV_REPORT_COLS if c in X_tr.columns and X_tr[c].nunique() > 20]
print(f"\n[Domain Alignment] Within-sea rank-normalizing {len(shifted_cols)} sea/reporting features (keeping sog & size physical)...")
for c in shifted_cols:
    X_tr[c] = X_tr[c].rank(pct=True).astype(np.float32)
    if X_un is not None:
        bob_vals = pd.concat([X_te[c], X_un[c]], axis=0).rank(pct=True).astype(np.float32)
        X_te[c] = bob_vals.iloc[:len(X_te)].values
        X_un[c] = bob_vals.iloc[len(X_te):].values
    else:
        X_te[c] = X_te[c].rank(pct=True).astype(np.float32)

del X_adv, y_adv, adv_m; gc.collect()
print(f"[v8 Stage-1 Matrix] Train {X_tr.shape} | Test {X_te.shape}")

# ==============================================================================
# 3. PAIR-SYNCED SPATIAL GROUPKFOLD & PROVEN v6 CLASS WEIGHTS (power=1.0)
# ==============================================================================
classes = sorted(labels_df['label'].unique())
n_cls   = len(classes)
y = labels_df['label'].reindex(X_tr.index).map({c: i for i, c in enumerate(classes)}).values

geo_tr_aligned = geo_tr.set_index('ship_id').reindex(X_tr.index)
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
train_priors = counts / len(y)
cls_w  = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)

# ==============================================================================
# 4. STAGE 1: NOISE FILTER + OOF & BAY-OF-BENGAL PROBABILITIES
# ==============================================================================
def run_lgb_multi(Xtr, ytr, wvec, Xte, Xun=None, seed=42, leaves=63, lr=0.03, rounds=2500, es=80, extra_trees=False, min_child=25):
    oof = np.zeros((len(Xtr), n_cls), dtype=np.float64)
    pt  = np.zeros((len(Xte), n_cls), dtype=np.float64)
    pu  = np.zeros((len(Xun), n_cls), dtype=np.float64) if Xun is not None else None
    P = dict(objective='multiclass', num_class=n_cls, learning_rate=lr, num_leaves=leaves,
             min_child_samples=min_child, feature_fraction=0.65, bagging_fraction=0.80, bagging_freq=1,
             lambda_l1=0.8, lambda_l2=4.0, extra_trees=extra_trees, verbose=-1, n_jobs=-1, seed=seed)
    for fold, (tr_i, va_i) in enumerate(gkf.split(Xtr, ytr, groups=spatial_groups)):
        m = lgb.train(P, lgb.Dataset(Xtr.iloc[tr_i], ytr[tr_i], weight=wvec[tr_i]), rounds,
                      valid_sets=[lgb.Dataset(Xtr.iloc[va_i], ytr[va_i])],
                      callbacks=[lgb.early_stopping(es, verbose=False)])
        oof[va_i] = m.predict(Xtr.iloc[va_i], num_iteration=m.best_iteration)
        pt       += m.predict(Xte, num_iteration=m.best_iteration) / 5.0
        if Xun is not None:
            pu   += m.predict(Xun, num_iteration=m.best_iteration) / 5.0
    return oof, pt, pu

oof_p1, _, _ = run_lgb_multi(X_tr, y, cls_w[y], X_te, seed=42, leaves=31, lr=0.07, rounds=700, es=40, min_child=20)
clean_w = np.where((oof_p1.argmax(1) != y) & (oof_p1.max(1) > 0.88), 0.15, 1.0).astype(np.float32)
w_final = cls_w[y] * clean_w
print(f"[Noise Filter] Downweighted {(clean_w < 1.0).sum()} / {len(y)} likely noisy rows.")

s1_oof, s1_pt, s1_pu = run_lgb_multi(X_tr, y, w_final, X_te, Xun=X_un, seed=2026, leaves=63, lr=0.03, rounds=2500, es=80, min_child=15)
print(f"[v8 Stage-1 LGB] Spatial-CV Macro-F1: {f1_score(y, s1_oof.argmax(1), average='macro'):.5f}")

# ==============================================================================
# 5. STAGE 2: LEAK-FREE PARTNER GRAPH PROPAGATION + GEAR-MISMATCH
# ==============================================================================
tr_prob_df = pd.DataFrame(s1_oof, index=X_tr.index, columns=[f'p1_{c}' for c in classes]).astype(np.float32)
bob_parts  = [pd.DataFrame(s1_pt, index=X_te.index, columns=[f'p1_{c}' for c in classes])]
if s1_pu is not None:
    bob_parts.append(pd.DataFrame(s1_pu, index=X_un.index, columns=[f'p1_{c}' for c in classes]))
bob_prob_df = pd.concat(bob_parts, axis=0).astype(np.float32)

key_partner_classes = [
    'fuel_transfer', 'catch_transshipment', 'rescue_assist', 'identity_swap',
    'drifting_breakdown', 'rendezvous_wait', 'sanctions_tanker', 'trawling', 'longlining', 'purse_seining'
]
kp_cols = [f'p1_{c}' for c in key_partner_classes if f'p1_{c}' in tr_prob_df.columns]

def add_stage2_features(X_base, self_probs_df, partner_ids, sea_probs_df):
    df = X_base.copy()
    p_lookup = sea_probs_df[kp_cols].reindex(partner_ids).fillna(0.0).values
    for idx_k, col_k in enumerate(kp_cols):
        df[f'partner_{col_k}'] = p_lookup[:, idx_k].astype(np.float32)

    p_len = vessels_i['length_m'].reindex(partner_ids).values
    df['partner_len_m']    = pd.Series(p_len, index=df.index).astype(np.float32)
    df['partner_len_diff'] = np.abs(df['v_length_m'] - df['partner_len_m']).astype(np.float32)

    gear_cols = [c for c in df.columns if c.startswith('lic_gear_')]
    trawl_g   = [c for c in gear_cols if 'trawl' in c.lower()]
    long_g    = [c for c in gear_cols if 'long' in c.lower()]
    purse_g   = [c for c in gear_cols if 'purse' in c.lower() or 'seine' in c.lower()]

    has_trawl = df[trawl_g].max(axis=1).fillna(0.0) if trawl_g else 0.0
    has_long  = df[long_g].max(axis=1).fillna(0.0)  if long_g  else 0.0
    has_purse = df[purse_g].max(axis=1).fillna(0.0) if purse_g else 0.0

    df['gear_mismatch_score'] = (
        self_probs_df['p1_trawling']      * (1.0 - has_trawl) +
        self_probs_df['p1_longlining']    * (1.0 - has_long) +
        self_probs_df['p1_purse_seining'] * (1.0 - has_purse)
    ).astype(np.float32)
    return df

X_tr_s2 = add_stage2_features(X_tr, tr_prob_df, pg_tr['best_partner_id'].reindex(X_tr.index).fillna('NONE').values, tr_prob_df)
X_te_s2 = add_stage2_features(X_te, bob_prob_df.loc[X_te.index], pg_bob['best_partner_id'].reindex(X_te.index).fillna('NONE').values, bob_prob_df)
del X_un, X_un_kin, dkin_un, v7_un, v8p_un; gc.collect()
print(f"[v8 Stage-2 Matrix] Train {X_tr_s2.shape} | Test {X_te_s2.shape}")

# ==============================================================================
# 6. STAGE 2 DIVERSE 5-MODEL ENSEMBLE (Rare-Class Sensitive + Proven power=1.0)
# ==============================================================================
l1_oof, l1_pt, _ = run_lgb_multi(X_tr_s2, y, w_final, X_te_s2, seed=2026, leaves=63, lr=0.025, rounds=3000, es=80, extra_trees=False, min_child=8)
l2_oof, l2_pt, _ = run_lgb_multi(X_tr_s2, y, w_final, X_te_s2, seed=777,  leaves=45, lr=0.028, rounds=3000, es=80, extra_trees=False, min_child=20)
l3_oof, l3_pt, _ = run_lgb_multi(X_tr_s2, y, w_final, X_te_s2, seed=999,  leaves=63, lr=0.030, rounds=3000, es=80, extra_trees=True,  min_child=12)
s2_lgb = 0.40 * l1_oof + 0.35 * l2_oof + 0.25 * l3_oof
pt_lgb = 0.40 * l1_pt  + 0.35 * l2_pt  + 0.25 * l3_pt
print(f"[1. v8 LGB Trio]   Spatial-CV Macro-F1: {f1_score(y, s2_lgb.argmax(1), average='macro'):.5f}")

# CatBoost on RTX 4050 GPU
X_tr_cb, X_te_cb = X_tr_s2.copy(), X_te_s2.copy()
for c in cat_cols:
    X_tr_cb[c] = X_tr_cb[c].astype(str).fillna('MISSING')
    X_te_cb[c] = X_te_cb[c].astype(str).fillna('MISSING')

s2_cb = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_cb = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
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
print(f"[2. v8 CatBoost]   Spatial-CV Macro-F1: {f1_score(y, s2_cb.argmax(1), average='macro'):.5f}")

# XGBoost on RTX 4050 GPU (min_child_weight=3 for rare identity_swap/rescue_assist)
s2_xgb = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_xgb = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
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
print(f"[3. v8 XGBoost]    Spatial-CV Macro-F1: {f1_score(y, s2_xgb.argmax(1), average='macro'):.5f}")

# Bagging Diversity (RandomForest + ExtraTrees, min_samples_leaf=4 for rare classes)
X_tr_rf, X_te_rf = X_tr_s2.copy(), X_te_s2.copy()
for c in cat_cols:
    X_tr_rf[c] = X_tr_rf[c].cat.codes
    X_te_rf[c] = X_te_rf[c].cat.codes
X_tr_rf = X_tr_rf.fillna(-999.0).values
X_te_rf = X_te_rf.fillna(-999.0).values

s2_bag = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_bag = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_rf, y, groups=spatial_groups)):
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=4, max_features='sqrt',
                                class_weight='balanced_subsample', n_jobs=-1, random_state=42 + fold)
    et = ExtraTreesClassifier(n_estimators=400, min_samples_leaf=4, max_features='sqrt',
                              class_weight='balanced_subsample', n_jobs=-1, random_state=42 + fold)
    rf.fit(X_tr_rf[tr_i], y[tr_i], sample_weight=clean_w[tr_i])
    et.fit(X_tr_rf[tr_i], y[tr_i], sample_weight=clean_w[tr_i])
    s2_bag[va_i] = 0.5 * rf.predict_proba(X_tr_rf[va_i]) + 0.5 * et.predict_proba(X_tr_rf[va_i])
    pt_bag      += (0.5 * rf.predict_proba(X_te_rf) + 0.5 * et.predict_proba(X_te_rf)) / 5.0
print(f"[4. v8 RF+ET Bag]  Spatial-CV Macro-F1: {f1_score(y, s2_bag.argmax(1), average='macro'):.5f}")

# ==============================================================================
# 7. OOF WEIGHT SEARCH + v6/v7 ANCHOR
# ==============================================================================
best_w, best_raw = (0.40, 0.35, 0.20, 0.05), -1.0
for w_bag in [0.00, 0.05, 0.10, 0.15]:
    rem = 1.0 - w_bag
    for w_lgb in [0.35, 0.45, 0.55]:
        for w_cb in [0.20, 0.30, 0.40]:
            w_xgb = round(1.0 - w_lgb - w_cb, 4)
            if w_xgb < 0.05 or w_xgb > 0.40:
                continue
            w = (w_lgb * rem, w_cb * rem, w_xgb * rem, w_bag)
            blend = w[0]*s2_lgb + w[1]*s2_cb + w[2]*s2_xgb + w[3]*s2_bag
            sc = f1_score(y, blend.argmax(1), average='macro')
            if sc > best_raw:
                best_raw, best_w = sc, w

print(f"\n[v8 Optimal Weights] LGB={best_w[0]:.2f}, CB={best_w[1]:.2f}, XGB={best_w[2]:.2f}, RF+ET={best_w[3]:.2f}")
oof_v8 = best_w[0]*s2_lgb + best_w[1]*s2_cb + best_w[2]*s2_xgb + best_w[3]*s2_bag
pt_v8  = best_w[0]*pt_lgb + best_w[1]*pt_cb + best_w[2]*pt_xgb + best_w[3]*pt_bag
print(f"[v8 Domain-Aligned]  Spatial-CV Macro-F1: {best_raw:.5f}")

# Blend with saved v6 and v7 probabilities on exact same Spatial-CV folds
oof_ens, pt_ens = oof_v8, pt_v8
v6_npz = os.path.join(CACHE, 'v6_master_oof_pt.npz')
v7_npz = os.path.join(CACHE, 'v7_master_oof_pt.npz')
v6_d = np.load(v6_npz) if os.path.exists(v6_npz) else None
v7_d = np.load(v7_npz) if os.path.exists(v7_npz) else None
has_v6 = v6_d is not None and v6_d['oof'].shape == oof_v8.shape and v6_d['pt'].shape == pt_v8.shape
# Find this line in Section 7:
has_v7 = v7_d is not None and v7_d['oof'].shape == oof_v8.shape and v7_d['pt'].shape == pt_v8.shape

# Change it to:
has_v7 = False
if has_v6 or has_v7:
    best_abc, best_f1 = (1.0, 0.0, 0.0), best_raw
    grid_6 = np.linspace(0.0, 0.5, 11) if has_v6 else [0.0]
    grid_7 = np.linspace(0.0, 0.5, 11) if has_v7 else [0.0]
    for a6 in grid_6:
        for a7 in grid_7:
            a8 = round(1.0 - a6 - a7, 4)
            if a8 < 0.30:
                continue
            cand_oof = a8 * oof_v8 + (a6 * v6_d['oof'] if has_v6 else 0.0) + (a7 * v7_d['oof'] if has_v7 else 0.0)
            sc = f1_score(y, cand_oof.argmax(1), average='macro')
            if sc > best_f1:
                best_f1, best_abc = sc, (a8, a6, a7)
    a8, a6, a7 = best_abc
    print(f"[v8 + v6/v7 Anchor]  w=(v8:{a8:.2f}, v6:{a6:.2f}, v7:{a7:.2f}) | Spatial-CV Macro-F1: {best_f1:.5f}")
    oof_ens = a8 * oof_v8 + (a6 * v6_d['oof'] if has_v6 else 0.0) + (a7 * v7_d['oof'] if has_v7 else 0.0)
    pt_ens  = a8 * pt_v8  + (a6 * v6_d['pt']  if has_v6 else 0.0) + (a7 * v7_d['pt']  if has_v7 else 0.0)

# ==============================================================================
# 8. OUTPUT A: NESTED OOF CALIBRATION WITH SHRINKAGE SELECTION
# ==============================================================================
def fit_class_mults(probs, y_true):
    mults   = np.ones(probs.shape[1], dtype=np.float64)
    best_f1 = f1_score(y_true, probs.argmax(1), average='macro')
    grid    = np.linspace(0.50, 2.00, 31)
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
raw_fold_mults = []
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_s2, y, groups=spatial_groups)):
    raw_fold_mults.append(fit_class_mults(oof_ens[tr_i], y[tr_i]))

best_sh, cal_f1, best_oof_cal, best_f_mults = 1.0, raw_f1, oof_ens.argmax(1), [np.ones(n_cls)] * 5
for sh in (1.0, 0.85, 0.70):
    oof_c = np.zeros(len(y), dtype=int)
    sh_mults = []
    for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_s2, y, groups=spatial_groups)):
        fm = sh * raw_fold_mults[fold] + (1.0 - sh) * 1.0
        sh_mults.append(fm)
        oof_c[va_i] = (oof_ens[va_i] * fm).argmax(1)
    sc = f1_score(y, oof_c, average='macro')
    if sc > cal_f1:
        best_sh, cal_f1, best_oof_cal, best_f_mults = sh, sc, oof_c, sh_mults

print(f"[v8 Nested OOF Cal]  shrink={best_sh:.2f} | Spatial-CV Macro-F1: {cal_f1:.5f} (delta {cal_f1 - raw_f1:+.5f})")

use_cal     = cal_f1 > raw_f1
final_mults = np.mean(best_f_mults, axis=0) if use_cal else np.ones(n_cls)
preds_cv    = (pt_ens * final_mults).argmax(1)

sub_cv = pd.DataFrame({'id': X_te_s2.index, 'label': np.array(classes)[preds_cv]})
assert len(sub_cv) == 15000 and list(sub_cv.columns) == ['id', 'label'] and sub_cv['label'].isna().sum() == 0
path_cv = os.path.join(DATA, 'submission_v8_cv_calib.csv')
sub_cv.to_csv(path_cv, index=False)

# ==============================================================================
# 9. OUTPUT B: FLEET-ADJUSTED TEST-TIME PRIOR ALIGNMENT
# ==============================================================================
vt_tr = vessels_i['vessel_type'].reindex(X_tr_s2.index).fillna('NONE')
vt_te = vessels_i['vessel_type'].reindex(X_te_s2.index).fillna('NONE')
p_c_given_vt = pd.crosstab(vt_tr, pd.Series(y, index=X_tr_s2.index), normalize='index')
p_vt_te = vt_te.value_counts(normalize=True).reindex(p_c_given_vt.index, fill_value=0.0)
fleet_adj_priors = (p_c_given_vt.T @ p_vt_te).reindex(range(n_cls), fill_value=0.0).values
fleet_adj_priors = fleet_adj_priors / fleet_adj_priors.sum()

def align_test_priors(probs, target_priors, strength=0.60, n_iter=60, lr=0.15):
    N, C = probs.shape
    raw_dist = np.bincount(probs.argmax(1), minlength=C) / N
    target   = strength * target_priors + (1.0 - strength) * raw_dist
    target   = target / target.sum()
    mults    = np.ones(C, dtype=np.float64)
    for _ in range(n_iter):
        pred_c = (probs * mults).argmax(1)
        cur_dist = (np.bincount(pred_c, minlength=C) + 1.0) / (N + C)
        ratio = np.clip(target / cur_dist, 0.5, 2.0)
        mults *= (ratio ** lr)
        mults = np.clip(mults, 0.35, 3.0)
        mults /= np.mean(mults)
    return (probs * mults).argmax(1), mults

preds_pa, pa_mults = align_test_priors(pt_ens, fleet_adj_priors, strength=0.60)
sub_pa = pd.DataFrame({'id': X_te_s2.index, 'label': np.array(classes)[preds_pa]})
assert len(sub_pa) == 15000 and list(sub_pa.columns) == ['id', 'label'] and sub_pa['label'].isna().sum() == 0
path_pa = os.path.join(DATA, 'submission_v8_prior_aligned.csv')
sub_pa.to_csv(path_pa, index=False)

np.savez(os.path.join(CACHE, 'v8_master_oof_pt.npz'), oof=oof_ens, pt=pt_ens, cv_mults=final_mults, pa_mults=pa_mults)

print("\n=== v8 PER-CLASS SPATIAL-CV F1 ===")
print(classification_report(y, best_oof_cal if use_cal else oof_ens.argmax(1), target_names=classes, digits=4))

# Side-by-side class count comparison
cmp = pd.DataFrame({
    'fleet_exp_15k': (fleet_adj_priors * 15000).round(0).astype(int),
    'v8_cv_calib':   sub_cv['label'].value_counts().reindex(classes, fill_value=0).values,
    'v8_prior_aln':  sub_pa['label'].value_counts().reindex(classes, fill_value=0).values,
    'pa_mult':       np.round(pa_mults, 2),
}, index=classes)
print("\n=== TEST CLASS DISTRIBUTION (Compare against fleet_exp_15k!) ===")
print(cmp.to_string())
print(f"\nSaved:\n  1. {path_pa}\n  2. {path_cv}\nTotal time: {(time.time()-T_START)/60:.1f} min")