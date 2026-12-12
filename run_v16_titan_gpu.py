r"""
Dark Fleet Round 2 - v16 TITAN ALL-GPU PIPELINE (HARDENED + AUTO-RESUME CHECKPOINTS)
Audited & Fixed:
  1. Resolution-proof Unix epoch conversion & nullable/categorical-safe Parquet extraction (no np.roll)
  2. Stratified 18-class GPU probe testing CUDA + native categoricals + sample_weight together
  3. Engineers & caches 58 high-AUC BoB-symmetric physics/port/registry features -> 328 features
  4. Per-family incremental checkpoints (v16_ckpt_*.npz) with auto-resume -> zero lost work
  5. Low-DOF variance-controlled pooling (NO 270-param overfitting!) + BoB agreement audit
  6. Surgical Pro v3 (hard physics AFTER s7 guard) + detailed audit of 16 missed dim_jump>2 ships
"""
import os, gc, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, classification_report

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

def to_f32(s):
    return pd.to_numeric(s, errors='coerce').to_numpy(dtype=np.float32, na_value=np.nan)

def to_f64(s):
    return pd.to_numeric(s, errors='coerce').to_numpy(dtype=np.float64, na_value=np.nan)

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

def saerens_prior_align(P_te, target_priors, damp=0.72, max_iter=150, tol=1e-6, clip_ratio=(0.35, 2.50)):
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

# ==============================================================================
# 1. ENGINEER & CACHE 58 NEW BoB-SYMMETRIC PHYSICS / PORT / REGISTRY FEATURES
# ==============================================================================
X_tr_base = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'))
X_te_base = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_te.parquet'))
un_fp     = os.path.join(CACHE, 'v15_tab270_un.parquet')
has_un    = os.path.exists(un_fp)
X_un_base = pd.read_parquet(un_fp) if has_un else None

meta = np.load(os.path.join(CACHE, 'v15_meta.npz'))
y                = meta['y'].astype(np.int64)
spatial_groups   = meta['spatial_groups']
clean_w          = meta['clean_w'].astype(np.float32)
w_dom            = meta['w_dom'].astype(np.float32)
fleet_adj_priors = meta['fleet_adj_priors'].astype(np.float64)
s1_pu            = meta['s1_pu'].astype(np.float64) if 's1_pu' in meta else None

labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
classes   = sorted(labels_df['label'].unique())
cls_to_i  = {c: i for i, c in enumerate(classes)}
n_cls     = len(classes)

f16_tr_fp = os.path.join(CACHE, 'v16_feat58_tr.parquet')
f16_te_fp = os.path.join(CACHE, 'v16_feat58_te.parquet')
f16_un_fp = os.path.join(CACHE, 'v16_feat58_un.parquet')

if os.path.exists(f16_tr_fp) and os.path.exists(f16_te_fp) and (not has_un or os.path.exists(f16_un_fp)):
    F16_tr = pd.read_parquet(f16_tr_fp).reindex(X_tr_base.index)
    F16_te = pd.read_parquet(f16_te_fp).reindex(X_te_base.index)
    F16_un = pd.read_parquet(f16_un_fp).reindex(X_un_base.index) if has_un else None
    print(f"[Loaded Cached v16 New Features] +{F16_tr.shape[1]} features in {time.time()-T_START:.1f}s")
else:
    t_f = time.time()
    ports_df = pd.read_csv(os.path.join(DATA, 'ports.csv'))
    v_df     = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id')
    pc_raw   = pd.read_csv(os.path.join(DATA, 'port_calls.csv'), parse_dates=['arrival', 'departure'])
    pc_raw   = pc_raw.merge(ports_df[['port_id', 'kind']], on='port_id', how='left')
    # Resolution-proof Unix epoch seconds (works on ns, us, ms, s!)
    pc_raw['arr_s'] = ((pc_raw['arrival'].dt.tz_localize(None)   - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')).astype(np.int64)
    pc_raw['dep_s'] = ((pc_raw['departure'].dt.tz_localize(None) - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')).astype(np.int64)

    rh_raw = pd.read_csv(os.path.join(DATA, 'registry_history.csv'), parse_dates=['date']).sort_values(['ship_id', 'date'])
    rh_last_flag = rh_raw[rh_raw['field'] == 'flag'].groupby('ship_id')['new_value'].last()
    rh_n_flag    = rh_raw[rh_raw['field'] == 'flag'].groupby('ship_id').size()
    rh_n_name    = rh_raw[rh_raw['field'] == 'name'].groupby('ship_id').size()
    rh_span_days = (rh_raw.groupby('ship_id')['date'].max() - rh_raw.groupby('ship_id')['date'].min()).dt.days
    FOC_FLAGS    = {'TG', 'PA', 'KM', 'GA', 'CM', 'MH', 'LR'}

    PING_COLS = ['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'heading', 'rot', 'draught',
                 'msg_type', 'receiver', 'rssi', 'ais_class', 'dim_bow', 'dim_stern',
                 'destination', 'dist_shore_km', 'depth_m', 'is_night']

    def build_v16_block(parquet_name, ref_idx, region_code, rssi_params=None):
        df_p = pd.read_parquet(os.path.join(DATA, parquet_name), columns=PING_COLS)
        df_p['ship_id'] = df_p['ship_id'].astype(str)
        df_p = df_p.sort_values(['ship_id', 'ts'], kind='mergesort').reset_index(drop=True)

        n_rows = len(df_p)
        sid_codes, _ = pd.factorize(df_p['ship_id'], sort=False)
        same_s = np.empty(n_rows, dtype=bool)
        same_s[0] = False
        if n_rows > 1:
            same_s[1:] = (sid_codes[1:] == sid_codes[:-1])

        rec_str = df_p['receiver'].astype(str).to_numpy()
        is_T    = (rec_str == 'T')
        shore_v = to_f64(df_p['dist_shore_km'])
        x_d     = np.log1p(np.maximum(shore_v, 0.0))
        y_r     = to_f64(df_p['rssi'])
        if rssi_params is None:
            rssi_params = {}
            for rv, m in (('T', is_T), ('S', ~is_T)):
                ok = m & ~np.isnan(x_d) & ~np.isnan(y_r)
                sl, ic = np.polyfit(x_d[ok], y_r[ok], 1) if ok.sum() > 50 else (0.0, -90.0)
                rssi_params[rv] = (float(sl), float(ic))
        sl_T, ic_T = rssi_params['T']
        sl_S, ic_S = rssi_params['S']
        rssi_res = (y_r - np.where(is_T, sl_T * x_d + ic_T, sl_S * x_d + ic_S)).astype(np.float32)

        hdg_v   = to_f32(df_p['heading'])
        cog_v   = to_f32(df_p['cog'])
        hdg_cog = np.abs(((hdg_v - cog_v + 180.0) % 360.0) - 180.0).astype(np.float32)
        rot_abs = np.abs(to_f32(df_p['rot'])).astype(np.float32)

        lat_v = to_f64(df_p['lat']); lon_v = to_f64(df_p['lon'])
        cos_v = np.cos(np.radians(lat_v))
        oa_row = ports_df[(ports_df['region'] == region_code) & (ports_df['kind'] == 'offshore_anchorage')].iloc[0]
        dist_oa = np.sqrt(((lat_v - oa_row['lat']) * 111.0)**2 + ((lon_v - oa_row['lon']) * 111.0 * cos_v)**2).astype(np.float32)

        comm_p = ports_df[(ports_df['region'] == region_code) & (ports_df['kind'] == 'commercial')][['lat', 'lon']].values
        fish_p = ports_df[(ports_df['region'] == region_code) & (ports_df['kind'] == 'fishing')][['lat', 'lon']].values
        d_comm = np.min([np.sqrt(((lat_v - la)*111.0)**2 + ((lon_v - lo)*111.0*cos_v)**2) for la, lo in comm_p], axis=0).astype(np.float32)
        d_fish = np.min([np.sqrt(((lat_v - la)*111.0)**2 + ((lon_v - lo)*111.0*cos_v)**2) for la, lo in fish_p], axis=0).astype(np.float32)

        p_map    = ports_df.set_index('port_id')[['lat', 'lon', 'kind']]
        dest_str = df_p['destination'].astype(str)
        d_lat    = to_f64(dest_str.map(p_map['lat']))
        d_lon    = to_f64(dest_str.map(p_map['lon']))
        d_kind   = dest_str.map(p_map['kind']).fillna('NONE').to_numpy()
        dist_dest = np.sqrt(((lat_v - d_lat)*111.0)**2 + ((lon_v - d_lon)*111.0*cos_v)**2).astype(np.float32)

        db_v = np.nan_to_num(to_f32(df_p['dim_bow']),   nan=0.0)
        ds_v = np.nan_to_num(to_f32(df_p['dim_stern']), nan=0.0)
        dsum = db_v + ds_v
        dim_j = np.zeros(n_rows, dtype=np.float32)
        db_j  = np.zeros(n_rows, dtype=np.float32)
        ds_j  = np.zeros(n_rows, dtype=np.float32)
        if n_rows > 1:
            dim_j[1:] = np.where(same_s[1:], np.abs(dsum[1:] - dsum[:-1]), 0.0)
            db_j[1:]  = np.where(same_s[1:], np.abs(db_v[1:] - db_v[:-1]), 0.0)
            ds_j[1:]  = np.where(same_s[1:], np.abs(ds_v[1:] - ds_v[:-1]), 0.0)

        dra_v = to_f32(df_p['draught'])
        dra_j = np.zeros(n_rows, dtype=np.float32)
        if n_rows > 1:
            ok_dr = same_s[1:] & ~np.isnan(dra_v[1:]) & ~np.isnan(dra_v[:-1])
            dra_j[1:] = np.where(ok_dr, np.abs(dra_v[1:] - dra_v[:-1]), 0.0)

        sog_v   = to_f32(df_p['sog'])
        ng_v    = df_p['is_night'].astype('float32').to_numpy(dtype=np.float32, na_value=np.nan)
        msg_v   = to_f32(df_p['msg_type'])
        depth_v = to_f32(df_p['depth_m'])
        ts_v    = to_f64(df_p['ts'])

        work = pd.DataFrame({
            'ship_id': df_p['ship_id'].to_numpy(),
            'ts': ts_v, 'rssi': y_r.astype(np.float32),
            'rssi_res': rssi_res, 'rssi_abs_res': np.abs(rssi_res),
            'is_T': is_T.astype(np.float32),
            'T_far65': (is_T & (shore_v > 65.0)).astype(np.float32),
            'T_far80': (is_T & (shore_v > 80.0)).astype(np.float32),
            'S_near15': ((~is_T) & (shore_v < 15.0)).astype(np.float32),
            'msg3': (msg_v == 3.0).astype(np.float32),
            'depth_m': depth_v, 'hdg_cog': hdg_cog, 'rot_abs': rot_abs,
            'dist_oa': dist_oa, 'd_comm': d_comm, 'd_fish': d_fish, 'dist_dest': dist_dest,
            'dest_comm': (d_kind == 'commercial').astype(np.float32),
            'dest_fish': (d_kind == 'fishing').astype(np.float32),
            'dest_anch': (d_kind == 'offshore_anchorage').astype(np.float32),
            'dim_j': dim_j, 'db_j': db_j, 'ds_j': ds_j, 'dsum': dsum,
            'dra': dra_v, 'dra_j': dra_j,
            'sog_night': np.where(ng_v > 0.5, sog_v, np.nan).astype(np.float32),
            'sog_day':   np.where(ng_v <= 0.5, sog_v, np.nan).astype(np.float32),
            'receiver': rec_str, 'msg_type': msg_v,
        })
        del df_p; gc.collect()

        g = work.groupby('ship_id', sort=False)
        out = pd.DataFrame(index=ref_idx)
        out['v16_rssi_min']        = g['rssi'].min().reindex(ref_idx)
        out['v16_rssi_max']        = g['rssi'].max().reindex(ref_idx)
        out['v16_rssi_res_mean']   = g['rssi_res'].mean().reindex(ref_idx)
        out['v16_rssi_res_std']    = g['rssi_res'].std().reindex(ref_idx)
        out['v16_rssi_res_absmax'] = g['rssi_abs_res'].max().reindex(ref_idx)
        out['v16_is_T_frac']       = g['is_T'].mean().reindex(ref_idx)
        out['v16_T_far65_sum']     = g['T_far65'].sum().reindex(ref_idx).fillna(0.0)
        out['v16_T_far80_sum']     = g['T_far80'].sum().reindex(ref_idx).fillna(0.0)
        out['v16_T_far80_flag']    = (out['v16_T_far80_sum'] > 0).astype(np.float32)
        out['v16_S_near15_frac']   = g['S_near15'].mean().reindex(ref_idx)
        out['v16_nuniq_receiver']  = g['receiver'].nunique().reindex(ref_idx).fillna(0.0)
        out['v16_nuniq_msg_type']  = g['msg_type'].nunique().reindex(ref_idx).fillna(0.0)
        out['v16_msg3_frac']       = g['msg3'].mean().reindex(ref_idx)
        out['v16_depth_min']       = g['depth_m'].min().reindex(ref_idx)
        out['v16_depth_max']       = g['depth_m'].max().reindex(ref_idx)
        out['v16_depth_range']     = out['v16_depth_max'] - out['v16_depth_min']
        out['v16_hdg_cog_q90']     = g['hdg_cog'].quantile(0.90).reindex(ref_idx)
        out['v16_hdg_cog_std']     = g['hdg_cog'].std().reindex(ref_idx)
        out['v16_rot_abs_mean']    = g['rot_abs'].mean().reindex(ref_idx)
        out['v16_rot_abs_max']     = g['rot_abs'].max().reindex(ref_idx)
        out['v16_dist_oa_min']     = g['dist_oa'].min().reindex(ref_idx)
        out['v16_dist_oa_mean']    = g['dist_oa'].mean().reindex(ref_idx)
        out['v16_dist_comm_min']   = g['d_comm'].min().reindex(ref_idx)
        out['v16_dist_fish_min']   = g['d_fish'].min().reindex(ref_idx)
        out['v16_comm_minus_fish'] = out['v16_dist_comm_min'] - out['v16_dist_fish_min']
        out['v16_dest_comm_f']     = g['dest_comm'].mean().reindex(ref_idx)
        out['v16_dest_fish_f']     = g['dest_fish'].mean().reindex(ref_idx)
        out['v16_dest_anch_f']     = g['dest_anch'].mean().reindex(ref_idx)
        out['v16_dest_dist_first'] = g['dist_dest'].first().reindex(ref_idx)
        out['v16_dest_dist_last']  = g['dist_dest'].last().reindex(ref_idx)
        out['v16_dest_closing_km'] = out['v16_dest_dist_first'] - out['v16_dest_dist_last']
        out['v16_dim_jump_max']    = g['dim_j'].max().reindex(ref_idx).fillna(0.0)
        out['v16_dim_jump_flag']   = (out['v16_dim_jump_max'] > 1.0).astype(np.float32)
        out['v16_dim_bow_jmax']    = g['db_j'].max().reindex(ref_idx).fillna(0.0)
        out['v16_dim_stn_jmax']    = g['ds_j'].max().reindex(ref_idx).fillna(0.0)
        out['v16_dim_nuniq']       = g['dsum'].nunique().reindex(ref_idx).fillna(0.0)
        out['v16_dim_mean']        = g['dsum'].mean().reindex(ref_idx)
        out['v16_dra_mean']        = g['dra'].mean().reindex(ref_idx)
        out['v16_dra_min']         = g['dra'].min().reindex(ref_idx)
        out['v16_dra_max']         = g['dra'].max().reindex(ref_idx)
        out['v16_dra_jmax']        = g['dra_j'].max().reindex(ref_idx).fillna(0.0)
        out['v16_sog_night_diff']  = g['sog_night'].mean().reindex(ref_idx) - g['sog_day'].mean().reindex(ref_idx)

        v_sub = v_df.reindex(ref_idx)
        v_len = to_f32(v_sub['length_m'])
        v_gt  = to_f32(v_sub['gross_tonnage'])
        out['v16_dra_rel_len']      = out['v16_dra_mean'].to_numpy(dtype=np.float32) / np.maximum(v_len, 1.0)
        out['v16_gt_per_len3']      = v_gt / np.maximum(v_len ** 3, 1.0) * 1e4
        out['v16_ais_reg_len_abs']  = np.abs(out['v16_dim_mean'].to_numpy(dtype=np.float32) - v_len)
        out['v16_ais_reg_len_gt10'] = (out['v16_ais_reg_len_abs'] > 10.0).astype(np.float32)

        lf_sub = rh_last_flag.reindex(ref_idx)
        out['v16_flag_mismatch']    = (lf_sub.notna() & (lf_sub.astype(str) != v_sub['flag'].astype(str))).astype(np.float32)
        out['v16_rh_n_flag']        = rh_n_flag.reindex(ref_idx).fillna(0.0).astype(np.float32)
        out['v16_rh_n_name']        = rh_n_name.reindex(ref_idx).fillna(0.0).astype(np.float32)
        out['v16_rh_span_days']     = rh_span_days.reindex(ref_idx).fillna(-1.0).astype(np.float32)
        out['v16_is_foc_flag']      = v_sub['flag'].astype(str).isin(FOC_FLAGS).astype(np.float32)

        pc_sub = pc_raw[pc_raw['ship_id'].isin(set(ref_idx))].copy()
        if len(pc_sub) > 0:
            pc_ct  = pd.crosstab(pc_sub['ship_id'], pc_sub['kind']).reindex(ref_idx, fill_value=0)
            tot_pc = np.maximum(pc_ct.sum(axis=1), 1.0)
            for kd in ('commercial', 'fishing', 'offshore_anchorage'):
                out[f'v16_pckind_{kd}_cnt']  = pc_ct[kd].astype(np.float32) if kd in pc_ct.columns else 0.0
                out[f'v16_pckind_{kd}_frac'] = (pc_ct[kd] / tot_pc).astype(np.float32) if kd in pc_ct.columns else 0.0
            ts_min = g['ts'].min().reindex(ref_idx); ts_max = g['ts'].max().reindex(ref_idx)
            pc_sub['t_min'] = pc_sub['ship_id'].map(ts_min)
            pc_sub['t_max'] = pc_sub['ship_id'].map(ts_max)
            pc_sub['in_win'] = ((pc_sub['dep_s'] >= pc_sub['t_min']) & (pc_sub['arr_s'] <= pc_sub['t_max'])).astype(np.float32)
            out['v16_pc_in_window'] = pc_sub.groupby('ship_id')['in_win'].sum().reindex(ref_idx).fillna(0.0).astype(np.float32)
        else:
            for kd in ('commercial', 'fishing', 'offshore_anchorage'):
                out[f'v16_pckind_{kd}_cnt'] = 0.0; out[f'v16_pckind_{kd}_frac'] = 0.0
            out['v16_pc_in_window'] = 0.0

        del work; gc.collect()
        return out.replace([np.inf, -np.inf], np.nan).astype(np.float32), rssi_params

    F16_tr, rp_as = build_v16_block('train_pings.parquet', X_tr_base.index, 'AS', rssi_params=None)
    F16_te, rp_bb = build_v16_block('test_pings.parquet',  X_te_base.index, 'BB', rssi_params=None)
    F16_un = build_v16_block('unlabelled_pings.parquet', X_un_base.index, 'BB', rssi_params=rp_bb)[0] if has_un else None

    F16_tr.to_parquet(f16_tr_fp); F16_te.to_parquet(f16_te_fp)
    if F16_un is not None: F16_un.to_parquet(f16_un_fp)
    print(f"[Engineered & Cached +{F16_tr.shape[1]} v16 Physics Features in {time.time()-t_f:.1f}s] AS_rssi={rp_as} | BB_rssi={rp_bb}")

X_tr = pd.concat([X_tr_base, F16_tr], axis=1)
X_te = pd.concat([X_te_base, F16_te], axis=1)
X_un = pd.concat([X_un_base, F16_un], axis=1) if has_un else None
assert list(X_tr.columns) == list(X_te.columns), "Train/Test column mismatch!"
assert not X_tr.columns.duplicated().any(), "Duplicate column names detected!"
del X_tr_base, X_te_base, X_un_base; gc.collect()

cat_cols = ['v_vessel_type', 'v_flag', 'partner_vtype']
num_cols = [c for c in X_tr.columns if c not in cat_cols]
dfs_all  = [X_tr, X_te] + ([X_un] if has_un else [])
for c in cat_cols:
    cats = pd.Index(['MISSING'])
    for d in dfs_all:
        s_str = d[c].astype(str).replace({'nan': 'MISSING', 'None': 'MISSING', '<NA>': 'MISSING'})
        cats  = cats.union(pd.Index(s_str.unique()))
    for d in dfs_all:
        s_str = d[c].astype(str).replace({'nan': 'MISSING', 'None': 'MISSING', '<NA>': 'MISSING'})
        d[c]  = pd.Categorical(s_str, categories=cats)
for d in dfs_all:
    d[num_cols] = d[num_cols].replace([np.inf, -np.inf], np.nan).astype(np.float32)

splits = list(GroupKFold(n_splits=5).split(X_tr, y, groups=spatial_groups))
counts = np.bincount(y, minlength=n_cls)
cls_w  = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)
w_base = (cls_w[y] * clean_w * w_dom).astype(np.float32)
print(f"[v16 Matrix Ready] Train {X_tr.shape} | Test {X_te.shape} | Unlab {X_un.shape if has_un else 'None'}")

# ==============================================================================
# 2. STRATIFIED 18-CLASS GPU PROBE (TESTS CUDA + CATEGORICALS + SAMPLE WEIGHTS!)
# ==============================================================================
probe_idx = np.concatenate([np.where(y == c)[0][:15] for c in range(n_cls)])
XGB_DEV = 'cuda'
try:
    _xm = xgb.XGBClassifier(n_estimators=5, max_depth=3, max_bin=256, tree_method='hist', device='cuda',
                            enable_categorical=True, max_cat_to_onehot=4, max_cat_threshold=32,
                            eval_metric='mlogloss', random_state=0)
    _xm.fit(X_tr.iloc[probe_idx], y[probe_idx], sample_weight=w_base[probe_idx], verbose=False)
    del _xm
except Exception as e:
    XGB_DEV = 'cpu'
    print(f"[Probe] XGBoost CUDA fallback: {e}")

def make_cb_df(df):
    out = df.copy()
    for c in cat_cols:
        out[c] = out[c].astype(str).fillna('MISSING')
    return out

X_cb_tr = make_cb_df(X_tr)
CB_TASK = 'GPU'
try:
    _cp = Pool(X_cb_tr.iloc[probe_idx], y[probe_idx], cat_features=cat_cols, weight=w_base[probe_idx])
    _cm = CatBoostClassifier(iterations=5, depth=4, loss_function='MultiClass',
                             task_type='GPU', gpu_ram_part=0.75, border_count=128, verbose=False)
    _cm.fit(_cp); del _cm, _cp
except Exception as e:
    CB_TASK = 'CPU'
    print(f"[Probe] CatBoost GPU fallback: {e}")
print(f"[STRATIFIED 18-CLASS GPU PROBE] XGBoost={XGB_DEV} | CatBoost={CB_TASK}")

# ==============================================================================
# 3. BASE v16 LightGBM (WITH AUTO-RESUME CHECKPOINT)
# ==============================================================================
ck_base = os.path.join(CACHE, 'v16_ckpt_base_lgb.npz')
if os.path.exists(ck_base):
    d = np.load(ck_base)
    oof_base_lgb, pt_base_lgb = d['oof'], d['pt']
    pu_base_lgb = d['pu'] if 'pu' in d and has_un else None
    print(f"[1. v16 Base LGB (RESUMED)] OOF={fast_macro_f1(y, oof_base_lgb.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_base_lgb)):.5f}")
else:
    t0 = time.time()
    oof_base_lgb = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_base_lgb  = np.zeros((len(X_te), n_cls), dtype=np.float64)
    pu_base_lgb  = np.zeros((len(X_un), n_cls), dtype=np.float64) if has_un else None

    P_lgb_base = dict(
        objective='multiclass', num_class=n_cls, learning_rate=0.035, num_leaves=63,
        min_child_samples=20, feature_fraction=0.52, bagging_fraction=0.80, bagging_freq=1,
        lambda_l1=1.0, lambda_l2=5.0, verbose=-1, n_jobs=-1, seed=1601
    )
    for fold, (tr_i, va_i) in enumerate(splits):
        m = lgb.train(P_lgb_base, lgb.Dataset(X_tr.iloc[tr_i], y[tr_i], weight=w_base[tr_i]), 1800,
                      valid_sets=[lgb.Dataset(X_tr.iloc[va_i], y[va_i])],
                      callbacks=[lgb.early_stopping(65, verbose=False)])
        oof_base_lgb[va_i] = m.predict(X_tr.iloc[va_i], num_iteration=m.best_iteration)
        pt_base_lgb       += m.predict(X_te, num_iteration=m.best_iteration) / 5.0
        if has_un: pu_base_lgb += m.predict(X_un, num_iteration=m.best_iteration) / 5.0
        if fold == 0:
            imp = pd.Series(m.feature_importance('gain'), index=X_tr.columns).sort_values(ascending=False)
            v16_top = imp[[c for c in imp.index if c.startswith('v16_')]].head(10)
            print("  [Top 10 New v16 Features by Gain]:", {k: round(float(v), 0) for k, v in v16_top.items()})
    save_kw = dict(oof=oof_base_lgb, pt=pt_base_lgb)
    if pu_base_lgb is not None: save_kw['pu'] = pu_base_lgb
    np.savez(ck_base, **save_kw)
    print(f"[1. v16 Base LGB (328 feats)] OOF={fast_macro_f1(y, oof_base_lgb.argmax(1), n_cls):.5f} (vs v12_Base 0.35692) | NLL={log_loss(y, norm_p(oof_base_lgb)):.5f} (vs 1.23189) | {time.time()-t0:.1f}s")

# ==============================================================================
# 4. HIGH-PRECISION BoB CONSENSUS POOL (v16_Base + v12 + v11 + v15_BoB_XGB)
# ==============================================================================
v12f = np.load(os.path.join(CACHE, 'v12_final_oof_pt.npz'))
v12m = np.load(os.path.join(CACHE, 'v12_models_oof_pt.npz'))
v11u = np.load(os.path.join(CACHE, 'v11_unlocked_oof_pt.npz'))
v11s = np.load(os.path.join(CACHE, 'v11_seq_oof_pt.npz'))
v15a = np.load(os.path.join(CACHE, 'v15a_transformer_oof_pt.npz'))
v15b = np.load(os.path.join(CACHE, 'v15b_models_oof_pt.npz'))
v15c = np.load(os.path.join(CACHE, 'v15c_plr_tabm_oof_pt.npz'))

P_te_t1 = saerens_prior_align(pt_base_lgb,         fleet_adj_priors, damp=0.70)
P_te_t2 = saerens_prior_align(v12f['P_as_te'],     fleet_adj_priors, damp=0.70)
P_te_t3 = saerens_prior_align(v11u['P_as_te'],     fleet_adj_priors, damp=0.70)
P_te_t4 = saerens_prior_align(v15b['pt_bob_xgb'],  fleet_adj_priors, damp=0.70)
P_te_cons = norm_p(0.32 * P_te_t1 + 0.32 * P_te_t2 + 0.18 * P_te_t3 + 0.18 * P_te_t4)
agree_te  = sum((P.argmax(1) == P_te_cons.argmax(1)).astype(np.int32) for P in (P_te_t1, P_te_t2, P_te_t3, P_te_t4))

if has_un and pu_base_lgb is not None:
    P_un_1 = saerens_prior_align(pu_base_lgb, fleet_adj_priors, damp=0.70)
    if s1_pu is not None and len(s1_pu) == len(X_un):
        P_un_2    = saerens_prior_align(s1_pu, fleet_adj_priors, damp=0.70)
        P_un_cons = norm_p(0.70 * P_un_1 + 0.30 * P_un_2)
        agree_un  = 1 + (P_un_1.argmax(1) == P_un_2.argmax(1)).astype(np.int32) * 3
    else:
        P_un_cons = P_un_1
        agree_un  = np.full(len(X_un), 3, dtype=np.int32)
    X_bob_pool = pd.concat([X_te, X_un], axis=0)
    P_bob_cons = np.vstack([P_te_cons, P_un_cons])
    agree_bob  = np.concatenate([agree_te, agree_un])
else:
    X_bob_pool = X_te; P_bob_cons = P_te_cons; agree_bob = agree_te

top1_b = P_bob_cons.argmax(1)
part_b = np.partition(P_bob_cons, -2, axis=1)
marg_b = part_b[:, -1] - part_b[:, -2]

sel_idx, sel_y, sel_w = [], [], []
for c in range(n_cls):
    idx_c = np.where(top1_b == c)[0]
    if len(idx_c) == 0:
        order = np.argsort(-P_bob_cons[:, c])[:45]
        sel_idx.append(order); sel_y.append(np.full(len(order), c, dtype=np.int64)); sel_w.append(np.full(len(order), 0.35, dtype=np.float32))
        continue
    strong = idx_c[(agree_bob[idx_c] >= 3) & (marg_b[idx_c] >= 0.22)]
    if len(strong) >= 50:
        sub = strong[np.argsort(-marg_b[strong])[:440]]
        w_s = np.clip(0.45 + 0.35 * marg_b[sub], 0.45, 0.78).astype(np.float32)
    else:
        sub = idx_c[np.argsort(-marg_b[idx_c])[:min(len(idx_c), 50)]]
        w_s = np.clip(0.35 + 0.30 * marg_b[sub], 0.35, 0.65).astype(np.float32)
    sel_idx.append(sub); sel_y.append(np.full(len(sub), c, dtype=np.int64)); sel_w.append(w_s)

all_b_idx = np.concatenate(sel_idx); all_b_y = np.concatenate(sel_y); all_b_w = np.concatenate(sel_w)
ord_w = np.argsort(-all_b_w)
all_b_idx, all_b_y, all_b_w = all_b_idx[ord_w], all_b_y[ord_w], all_b_w[ord_w]
_, u_pos = np.unique(all_b_idx, return_index=True)
bob_idx, bob_y, bob_w = all_b_idx[u_pos], all_b_y[u_pos], all_b_w[u_pos]

X_bob_sel = X_bob_pool.iloc[bob_idx]
w_bob_fin = (cls_w[bob_y] * bob_w).astype(np.float32)
print(f"[v16 BoB Consensus Pool] Selected {len(bob_idx)} ships covering {len(np.unique(bob_y))}/18 classes (mean margin={marg_b[bob_idx].mean():.3f})")

# ==============================================================================
# 5. FAMILY 1: v16 BoB-ADAPTED LIGHTGBM (2 SEEDS x 5 FOLDS)
# ==============================================================================
ck_lgb = os.path.join(CACHE, 'v16_ckpt_bob_lgb.npz')
if os.path.exists(ck_lgb):
    d = np.load(ck_lgb); oof_v16_lgb, pt_v16_lgb = d['oof'], d['pt']
    print(f"[2. v16 BoB LightGBM (RESUMED)] OOF={fast_macro_f1(y, oof_v16_lgb.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v16_lgb)):.5f}")
else:
    t0 = time.time()
    oof_v16_lgb = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v16_lgb  = np.zeros((len(X_te), n_cls), dtype=np.float64)
    for sd, nl, ff in [(1611, 63, 0.50), (1612, 47, 0.42)]:
        P_l = dict(objective='multiclass', num_class=n_cls, learning_rate=0.032, num_leaves=nl,
                   min_child_samples=20, feature_fraction=ff, bagging_fraction=0.80, bagging_freq=1,
                   lambda_l1=1.0, lambda_l2=5.5, verbose=-1, n_jobs=-1, seed=sd)
        for tr_i, va_i in splits:
            Xc = pd.concat([X_tr.iloc[tr_i], X_bob_sel], axis=0)
            yc = np.concatenate([y[tr_i], bob_y])
            wc = np.concatenate([w_base[tr_i], w_bob_fin])
            m = lgb.train(P_l, lgb.Dataset(Xc, yc, weight=wc), 2000,
                          valid_sets=[lgb.Dataset(X_tr.iloc[va_i], y[va_i])],
                          callbacks=[lgb.early_stopping(70, verbose=False)])
            oof_v16_lgb[va_i] += m.predict(X_tr.iloc[va_i], num_iteration=m.best_iteration) / 2.0
            pt_v16_lgb        += m.predict(X_te, num_iteration=m.best_iteration) / 10.0
    np.savez(ck_lgb, oof=oof_v16_lgb, pt=pt_v16_lgb)
    print(f"[2. v16 BoB LightGBM (2-seed)] OOF={fast_macro_f1(y, oof_v16_lgb.argmax(1), n_cls):.5f} (vs v12 0.35958) | NLL={log_loss(y, norm_p(oof_v16_lgb)):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 6. FAMILY 2: v16 BoB-ADAPTED EXTRATREES (OUR #1 BoB-STABLE FAMILY!)
# ==============================================================================
ck_et = os.path.join(CACHE, 'v16_ckpt_bob_et.npz')
if os.path.exists(ck_et):
    d = np.load(ck_et); oof_v16_et, pt_v16_et = d['oof'], d['pt']
    print(f"[3. v16 BoB ExtraTrees (RESUMED)] OOF={fast_macro_f1(y, oof_v16_et.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v16_et)):.5f}")
else:
    t0 = time.time()
    oof_v16_et = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v16_et  = np.zeros((len(X_te), n_cls), dtype=np.float64)

    def prep_et_matrix(df_tr_in, df_va_in, df_te_in):
        def _to_num(d):
            arr = np.empty((len(d), d.shape[1]), dtype=np.float32)
            for j, col in enumerate(d.columns):
                if str(d[col].dtype) == 'category':
                    arr[:, j] = d[col].cat.codes.to_numpy(dtype=np.float32)
                else:
                    arr[:, j] = d[col].to_numpy(dtype=np.float32, na_value=np.nan)
            return arr
        Atr, Ava, Ate = _to_num(df_tr_in), _to_num(df_va_in), _to_num(df_te_in)
        med = np.nanmedian(Atr, axis=0)
        med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
        Atr = np.where(np.isnan(Atr), med[None, :], Atr)
        Ava = np.where(np.isnan(Ava), med[None, :], Ava)
        Ate = np.where(np.isnan(Ate), med[None, :], Ate)
        return Atr, Ava, Ate

    for fold, (tr_i, va_i) in enumerate(splits):
        Xc = pd.concat([X_tr.iloc[tr_i], X_bob_sel], axis=0)
        yc = np.concatenate([y[tr_i], bob_y])
        wc = np.concatenate([w_base[tr_i], w_bob_fin])
        Atr, Ava, Ate = prep_et_matrix(Xc, X_tr.iloc[va_i], X_te)
        et = ExtraTreesClassifier(
            n_estimators=420, max_depth=26, min_samples_leaf=3, max_features='sqrt',
            random_state=1620 + fold, n_jobs=-1
        )
        et.fit(Atr, yc, sample_weight=wc)
        oof_v16_et[va_i] = et.predict_proba(Ava)
        pt_v16_et       += et.predict_proba(Ate) / 5.0
        del et, Atr, Ava, Ate; gc.collect()
    np.savez(ck_et, oof=oof_v16_et, pt=pt_v16_et)
    print(f"[3. v16 BoB ExtraTrees]        OOF={fast_macro_f1(y, oof_v16_et.argmax(1), n_cls):.5f} (vs v12 0.36680) | NLL={log_loss(y, norm_p(oof_v16_et)):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 7. FAMILY 3: v16 BoB-ADAPTED XGBOOST 3.2 GPU (RTX 4050 CUDA — ~3-5 MIN!)
# ==============================================================================
ck_xgb = os.path.join(CACHE, 'v16_ckpt_bob_xgb.npz')
if os.path.exists(ck_xgb):
    d = np.load(ck_xgb); oof_v16_xgb, pt_v16_xgb = d['oof'], d['pt']
    print(f"[4. v16 BoB XGBoost (RESUMED)] OOF={fast_macro_f1(y, oof_v16_xgb.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v16_xgb)):.5f}")
else:
    t0 = time.time()
    oof_v16_xgb = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v16_xgb  = np.zeros((len(X_te), n_cls), dtype=np.float64)

    for cfg in [
        dict(max_depth=6, mcw=5, cs=0.48, lr=0.032, l2=5.0, seed=1630),
        dict(max_depth=8, mcw=8, cs=0.40, lr=0.028, l2=8.0, seed=1640),
    ]:
        t_c = time.time()
        oc = np.zeros_like(oof_v16_xgb); pc = np.zeros_like(pt_v16_xgb)
        for fold, (tr_i, va_i) in enumerate(splits):
            Xc = pd.concat([X_tr.iloc[tr_i], X_bob_sel], axis=0)
            yc = np.concatenate([y[tr_i], bob_y])
            wc = np.concatenate([w_base[tr_i], w_bob_fin])
            xm = xgb.XGBClassifier(
                n_estimators=2200, learning_rate=cfg['lr'], max_depth=cfg['max_depth'],
                min_child_weight=cfg['mcw'], subsample=0.80, colsample_bytree=cfg['cs'],
                reg_alpha=1.2, reg_lambda=cfg['l2'], max_bin=256,
                tree_method='hist', device=XGB_DEV,
                enable_categorical=True, max_cat_to_onehot=4, max_cat_threshold=32,
                random_state=cfg['seed'] + fold, n_jobs=-1, early_stopping_rounds=70, eval_metric='mlogloss'
            )
            xm.fit(Xc, yc, sample_weight=wc, eval_set=[(X_tr.iloc[va_i], y[va_i])], verbose=False)
            oc[va_i] = xm.predict_proba(X_tr.iloc[va_i])
            pc      += xm.predict_proba(X_te) / 5.0
            del xm; gc.collect()
        print(f"  [v16 BoB XGB {XGB_DEV} D={cfg['max_depth']}] OOF={fast_macro_f1(y, oc.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oc)):.5f} | {time.time()-t_c:.1f}s")
        oof_v16_xgb += oc / 2.0; pt_v16_xgb += pc / 2.0
    np.savez(ck_xgb, oof=oof_v16_xgb, pt=pt_v16_xgb)
    print(f"[4. v16 BoB XGBoost ({XGB_DEV})]    OOF={fast_macro_f1(y, oof_v16_xgb.argmax(1), n_cls):.5f} (vs v15b 0.36182) | NLL={log_loss(y, norm_p(oof_v16_xgb)):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 8. FAMILY 4: v16 BoB-ADAPTED CATBOOST 1.2.10 GPU (D6 + D7 SYMMETRIC TREES)
# ==============================================================================
ck_cb = os.path.join(CACHE, 'v16_ckpt_bob_cb.npz')
if os.path.exists(ck_cb):
    d = np.load(ck_cb); oof_v16_cb, pt_v16_cb = d['oof'], d['pt']
    print(f"[5. v16 BoB CatBoost (RESUMED)] OOF={fast_macro_f1(y, oof_v16_cb.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v16_cb)):.5f}")
    del X_cb_tr; gc.collect()
else:
    t0 = time.time()
    oof_v16_cb = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v16_cb  = np.zeros((len(X_te), n_cls), dtype=np.float64)
    X_cb_te      = make_cb_df(X_te)
    X_cb_bob_sel = make_cb_df(X_bob_sel)
    cb_te_pool   = Pool(X_cb_te, cat_features=cat_cols)

    for cfg in [
        dict(depth=6, lr=0.045, l2=6.0, seed=1650, iters=2800),
        dict(depth=7, lr=0.038, l2=9.0, seed=1660, iters=2600),
    ]:
        t_c = time.time()
        oc = np.zeros_like(oof_v16_cb); pc = np.zeros_like(pt_v16_cb)
        for fold, (tr_i, va_i) in enumerate(splits):
            Xc = pd.concat([X_cb_tr.iloc[tr_i], X_cb_bob_sel], axis=0)
            yc = np.concatenate([y[tr_i], bob_y])
            wc = np.concatenate([w_base[tr_i], w_bob_fin])
            tr_p = Pool(Xc, yc, cat_features=cat_cols, weight=wc)
            va_p = Pool(X_cb_tr.iloc[va_i], y[va_i], cat_features=cat_cols)
            cb_kw = dict(iterations=cfg['iters'], learning_rate=cfg['lr'], depth=cfg['depth'],
                         l2_leaf_reg=cfg['l2'], loss_function='MultiClass', eval_metric='MultiClass',
                         random_seed=cfg['seed'] + fold, early_stopping_rounds=100, verbose=False)
            if CB_TASK == 'GPU': cb_kw.update(task_type='GPU', gpu_ram_part=0.75, border_count=128)
            else:                cb_kw.update(task_type='CPU', thread_count=-1, rsm=0.55)
            cb = CatBoostClassifier(**cb_kw)
            cb.fit(tr_p, eval_set=va_p, use_best_model=True)
            oc[va_i] = cb.predict_proba(va_p)
            pc      += cb.predict_proba(cb_te_pool) / 5.0
            del cb, tr_p, va_p; gc.collect()
        print(f"  [v16 BoB CB {CB_TASK} D={cfg['depth']}] OOF={fast_macro_f1(y, oc.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oc)):.5f} | {time.time()-t_c:.1f}s")
        oof_v16_cb += oc / 2.0; pt_v16_cb += pc / 2.0
    np.savez(ck_cb, oof=oof_v16_cb, pt=pt_v16_cb)
    print(f"[5. v16 BoB CatBoost ({CB_TASK})]   OOF={fast_macro_f1(y, oof_v16_cb.argmax(1), n_cls):.5f} (vs v15b 0.35303) | NLL={log_loss(y, norm_p(oof_v16_cb)):.5f} | {(time.time()-t0)/60:.1f}m")
    del X_cb_tr, X_cb_te, X_cb_bob_sel, cb_te_pool; gc.collect()

# ==============================================================================
# 9. FAMILY 5: v16 18-CLASS BINARY OvR SPECIALISTS (328 FEATURES!)
# ==============================================================================
ck_ovr = os.path.join(CACHE, 'v16_ckpt_bob_ovr.npz')
if os.path.exists(ck_ovr):
    d = np.load(ck_ovr)
    oof_v16_ovr, pt_v16_ovr = d['oof'], d['pt']
    oof_v16_ovr_bin, pt_v16_ovr_bin = d['oof_bin'], d['pt_bin']
    print(f"[6. v16 18-Class OvR (RESUMED)] OOF={fast_macro_f1(y, oof_v16_ovr.argmax(1), n_cls):.5f} | NLL={log_loss(y, oof_v16_ovr):.5f}")
else:
    t0 = time.time()
    oof_v16_ovr_bin = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v16_ovr_bin  = np.zeros((len(X_te), n_cls), dtype=np.float64)
    w_ovr_tr  = (clean_w * w_dom).astype(np.float32)
    w_ovr_bob = (bob_w * 0.60).astype(np.float32)

    for c in range(n_cls):
        yb_tr = (y == c).astype(np.int8); yb_bob = (bob_y == c).astype(np.int8)
        for fold, (tr_i, va_i) in enumerate(splits):
            pos = max(int(yb_tr[tr_i].sum()), 1); neg = max(len(tr_i) - pos, 1)
            spw = float(np.clip(np.sqrt(neg / pos), 1.0, 8.0))
            Xc = pd.concat([X_tr.iloc[tr_i], X_bob_sel], axis=0)
            yc = np.concatenate([yb_tr[tr_i], yb_bob])
            wc = np.concatenate([w_ovr_tr[tr_i], w_ovr_bob])
            Pb = dict(objective='binary', metric='binary_logloss', learning_rate=0.04, num_leaves=47,
                      min_child_samples=20, feature_fraction=0.52, bagging_fraction=0.80, bagging_freq=1,
                      lambda_l1=1.0, lambda_l2=5.0, scale_pos_weight=spw, verbose=-1, n_jobs=-1, seed=1670 + c*10 + fold)
            bm = lgb.train(Pb, lgb.Dataset(Xc, yc, weight=wc), 1200,
                           valid_sets=[lgb.Dataset(X_tr.iloc[va_i], yb_tr[va_i])],
                           callbacks=[lgb.early_stopping(50, verbose=False)])
            oof_v16_ovr_bin[va_i, c] = bm.predict(X_tr.iloc[va_i], num_iteration=bm.best_iteration)
            pt_v16_ovr_bin[:, c]    += bm.predict(X_te, num_iteration=bm.best_iteration) / 5.0

    p_o = np.clip(oof_v16_ovr_bin, 1e-6, 1.0 - 1e-6)
    p_t = np.clip(pt_v16_ovr_bin,  1e-6, 1.0 - 1e-6)
    oof_v16_ovr = norm_p(p_o / (1.0 - p_o))
    pt_v16_ovr  = norm_p(p_t / (1.0 - p_t))
    np.savez(ck_ovr, oof=oof_v16_ovr, pt=pt_v16_ovr, oof_bin=oof_v16_ovr_bin, pt_bin=pt_v16_ovr_bin)
    print(f"[6. v16 18-Class BoB OvR Spec] OOF={fast_macro_f1(y, oof_v16_ovr.argmax(1), n_cls):.5f} | NLL={log_loss(y, oof_v16_ovr):.5f} | {(time.time()-t0)/60:.1f}m")

np.savez(os.path.join(CACHE, 'v16_models_oof_pt.npz'),
         oof_base_lgb=oof_base_lgb, pt_base_lgb=pt_base_lgb,
         oof_bob_lgb=oof_v16_lgb,   pt_bob_lgb=pt_v16_lgb,
         oof_bob_et=oof_v16_et,     pt_bob_et=pt_v16_et,
         oof_bob_xgb=oof_v16_xgb,   pt_bob_xgb=pt_v16_xgb,
         oof_bob_cb=oof_v16_cb,     pt_bob_cb=pt_v16_cb,
         oof_ovr=oof_v16_ovr,       pt_ovr=pt_v16_ovr,
         oof_ovr_bin=oof_v16_ovr_bin, pt_ovr_bin=pt_v16_ovr_bin)

# ==============================================================================
# 10. CLEAN LOW-DOF POOLING (v16 + v14 + v15 — ZERO 270-PARAM OVERFITTING!)
# ==============================================================================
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

def fit_geom_pool(prob_list, y_true, l2_b=1e-3, l2_w=5e-3):
    lps = [np.log(norm_p(P)) - np.log(norm_p(P)).mean(axis=1, keepdims=True) for P in prob_list]
    M_ = len(lps); n, k = lps[0].shape; r_idx = np.arange(n)
    def fn(params):
        w, b = params[:M_], params[M_:]
        z = np.empty((n, k), dtype=np.float64); z[:] = b[None, :]
        for m in range(M_): z += w[m] * lps[m]
        zm = z.max(axis=1, keepdims=True); ez = np.exp(z - zm); se = ez.sum(axis=1, keepdims=True); q = ez / se
        loss = -(z[r_idx, y_true] - zm[:, 0] - np.log(se[:, 0])).mean() + 0.5 * l2_b * np.sum(b*b) + 0.5 * l2_w * np.sum(w*w)
        diff = q; diff[r_idx, y_true] -= 1.0; diff /= n
        return loss, np.concatenate([np.array([np.sum(diff * lps[m]) for m in range(M_)]) + l2_w * w, diff.sum(axis=0) + l2_b * b])
    init = np.zeros(M_ + k); init[:M_] = 1.0 / M_
    res = minimize(fn, init, jac=True, method='L-BFGS-B', bounds=[(0.0, 3.0)] * M_ + [(-5.0, 5.0)] * k)
    return res.x[:M_], res.x[M_:]

def apply_geom_pool(prob_list, w, b):
    n, k = prob_list[0].shape; z = np.empty((n, k), dtype=np.float64); z[:] = b[None, :]
    for m, P in enumerate(prob_list):
        lp = np.log(norm_p(P)); z += w[m] * (lp - lp.mean(axis=1, keepdims=True))
    return softmax(z)

def fit_linear_simplex(cal_list, y_true, l2_u=1e-4):
    M_ = len(cal_list); n = len(y_true); r_idx = np.arange(n)
    P_y = np.column_stack([np.clip(P[r_idx, y_true], 1e-9, 1.0) for P in cal_list])
    def fn(u):
        eu = np.exp(u - u.max()); w = eu / eu.sum()
        mix = np.clip(P_y @ w, 1e-9, 1.0)
        gw = -(P_y / mix[:, None]).mean(axis=0)
        return -np.log(mix).mean() + 0.5 * l2_u * float(np.sum(u*u)), w * (gw - np.dot(w, gw)) + l2_u * u
    res = minimize(fn, np.zeros(M_), jac=True, method='L-BFGS-B')
    eu = np.exp(res.x - res.x.max())
    return eu / eu.sum()

def fit_mults_wide_fast(probs, y_true, lo=0.22, hi=8.5, n_rounds=5):
    log_p = np.log(np.clip(probs, 1e-9, 1.0))
    cnts  = np.bincount(y_true, minlength=n_cls)
    bias  = np.zeros(n_cls, dtype=np.float64)
    best_f1 = fast_macro_f1(y_true, log_p.argmax(1), n_cls)
    inv_log = -np.log(np.maximum(cnts / len(y_true), 1e-5))
    inv_log -= np.median(inv_log)
    for alpha in (0.15, 0.30, 0.45, 0.60, 0.75):
        b_try = np.clip(alpha * inv_log, np.log(lo), np.log(hi))
        sc = fast_macro_f1(y_true, (log_p + b_try[None, :]).argmax(1), n_cls)
        if sc > best_f1: best_f1, bias = sc, b_try.copy()
    coarse = np.linspace(np.log(lo), np.log(hi), 43)
    order  = np.argsort(cnts)
    for rnd in range(n_rounds):
        improved = False
        for c in order:
            best_b = bias[c]
            grid = coarse if rnd < 2 else np.linspace(max(np.log(lo), best_b - 0.35), min(np.log(hi), best_b + 0.35), 29)
            other = log_p + bias[None, :]; other[:, c] = -1e9
            other_max = other.max(axis=1); other_arg = other.argmax(axis=1); col_c = log_p[:, c]
            for b in grid:
                sc = fast_macro_f1(y_true, np.where(col_c + b > other_max, c, other_arg), n_cls)
                if sc > best_f1 + 1e-6: best_f1, best_b = sc, b; improved = True
            bias[c] = best_b
        if not improved and rnd >= 2: break
    bias -= np.median(bias)
    return np.exp(bias)

pool_names = [
    'v16_Base_LGB', 'v16_BoB_LGB', 'v16_BoB_ET', 'v16_BoB_XGB', 'v16_BoB_CB', 'v16_BoB_OvR',
    'v12_BoB_ET',   'v12_BoB_LGB', 'v11_NN',     'v15a_Trans',  'v15c_TabM'
]
tr_pool = [
    norm_p(oof_base_lgb), norm_p(oof_v16_lgb), norm_p(oof_v16_et), norm_p(oof_v16_xgb), norm_p(oof_v16_cb), norm_p(oof_v16_ovr),
    norm_p(v12m['oof_bob_et']), norm_p(v12m['oof_bob_lgb']), norm_p(v11s['oof']), norm_p(v15a['oof']), norm_p(v15c['oof'])
]
te_pool = [
    norm_p(pt_base_lgb),  norm_p(pt_v16_lgb),  norm_p(pt_v16_et),  norm_p(pt_v16_xgb),  norm_p(pt_v16_cb),  norm_p(pt_v16_ovr),
    norm_p(v12m['pt_bob_et']),  norm_p(v12m['pt_bob_lgb']),  norm_p(v11s['pt']),  norm_p(v15a['pt']),  norm_p(v15c['pt'])
]

S10_PATH = find_csv('submission_10_c.csv')
assert S10_PATH is not None, "submission_10_c.csv not found!"
s10_raw       = pd.read_csv(S10_PATH)
orig_id_order = s10_raw['id'].values
s10_idx = s10_raw.set_index('id')['label'].reindex(X_te.index).map(cls_to_i).values.astype(np.int64)

s7_fp  = find_csv('submission_07_c.csv')
s7_idx = None
if s7_fp:
    s7_s = pd.read_csv(s7_fp).set_index('id')['label'].reindex(X_te.index)
    if s7_s.isna().sum() == 0 and s7_s.map(cls_to_i).isna().sum() == 0:
        s7_idx = s7_s.map(cls_to_i).values.astype(np.int64)

v14_fp  = find_csv('submission_v14_SURGICAL_PRO_11pct.csv')
v14_idx = None
if v14_fp:
    v14_s = pd.read_csv(v14_fp).set_index('id')['label'].reindex(X_te.index)
    if v14_s.isna().sum() == 0:
        v14_idx = v14_s.map(cls_to_i).values.astype(np.int64)

def pool_subset(idxs, label):
    sub_tr = [tr_pool[i] for i in idxs]; sub_te = [te_pool[i] for i in idxs]
    sub_nm = [pool_names[i] for i in idxs]
    og = np.zeros_like(sub_tr[0]); pg = np.zeros_like(sub_te[0])
    ol = np.zeros_like(sub_tr[0]); pl = np.zeros_like(sub_te[0])
    wl_f = []
    for tr_i, va_i in splits:
        wg, bg = fit_geom_pool([P[tr_i] for P in sub_tr], y[tr_i])
        og[va_i] = apply_geom_pool([P[va_i] for P in sub_tr], wg, bg)
        pg      += apply_geom_pool(sub_te, wg, bg) / 5.0
        ctr, cva, cte = [], [], []
        for Ptr, Pte in zip(sub_tr, sub_te):
            tm, bm = fit_temp_bias(Ptr[tr_i], y[tr_i])
            ctr.append(apply_temp_bias(Ptr[tr_i], tm, bm))
            cva.append(apply_temp_bias(Ptr[va_i], tm, bm))
            cte.append(apply_temp_bias(Pte,       tm, bm))
        wl = fit_linear_simplex(ctr, y[tr_i])
        wl_f.append(wl)
        ol[va_i] = sum(wl[m] * cva[m] for m in range(len(sub_tr)))
        pl      += sum(wl[m] * cte[m] for m in range(len(sub_tr))) / 5.0
    oh = norm_p(0.55 * og + 0.45 * ol); ph = norm_p(0.55 * pg + 0.45 * pl)
    w_s = {nm: round(float(v), 3) for nm, v in zip(sub_nm, np.mean(wl_f, 0)) if v >= 0.01}
    print(f"  [{label:22s}] Lin weights={w_s}")
    return oh, ph

print("\n=== v16 CLEAN LOW-DOF POOLING (ZERO 270-PARAM OVERFITTING) ===")
oof_v16_pure, pt_v16_pure = pool_subset([0, 1, 2, 3, 4, 5], "Pure_v16_Trees328")
oof_v16_v11,  pt_v16_v11  = pool_subset([0, 1, 2, 3, 4, 5, 6, 7, 8], "v16_328_Plus_v11NN")
oof_v16_full, pt_v16_full = pool_subset(list(range(11)), "v16_Curated_11Mod")

oof_et12_cal = np.zeros_like(oof_v16_pure); pt_et12_cal = np.zeros_like(pt_v16_pure)
for tr_i, va_i in splits:
    tm, bm = fit_temp_bias(v12m['oof_bob_et'][tr_i], y[tr_i])
    oof_et12_cal[va_i] = apply_temp_bias(v12m['oof_bob_et'][va_i], tm, bm)
    pt_et12_cal       += apply_temp_bias(v12m['pt_bob_et'],        tm, bm) / 5.0
P_oof_v14 = norm_p(0.94 * (0.72 * v12f['P_as_oof'] + 0.28 * v11u['P_as_oof']) + 0.06 * oof_et12_cal)
P_te_v14  = norm_p(0.94 * (0.72 * v12f['P_as_te']  + 0.28 * v11u['P_as_te'])  + 0.06 * pt_et12_cal)

cands = []
def eval_pool(name, Po, Pt):
    fold_lm = [np.log(fit_mults_wide_fast(Po[tr_i], y[tr_i])) for tr_i, _ in splits]
    best_sh, best_cal, best_pr, best_m = 1.0, -1.0, None, None
    for sh in (1.00, 0.94, 0.88, 0.80):
        oc = np.zeros(len(y), dtype=np.int64)
        for fi, (_, va_i) in enumerate(splits):
            oc[va_i] = (Po[va_i] * np.exp(sh * fold_lm[fi])).argmax(1)
        sc = fast_macro_f1(y, oc, n_cls)
        if sc > best_cal:
            best_sh, best_cal, best_pr = sh, sc, oc
            best_m = np.exp(sh * np.mean(fold_lm, axis=0))
    nll_v = log_loss(y, Po)
    ag14 = f" | BoB_v14={(Pt.argmax(1)==v14_idx).mean()*100:.1f}%" if v14_idx is not None else ""
    print(f"  [{name:26s}] NLL={nll_v:.5f} | Nested Spatial-CV={best_cal:.5f} (sh={best_sh:.2f}){ag14}")
    cands.append((name, best_cal, nll_v, Po, Pt, best_pr, best_m))

eval_pool("v14_Anchor_03899LB",       P_oof_v14,    P_te_v14)
eval_pool("Pure_v16_Trees328",        oof_v16_pure, pt_v16_pure)
eval_pool("v16_328_Plus_v11NN",       oof_v16_v11,  pt_v16_v11)
eval_pool("v16_Curated_11Mod",        oof_v16_full, pt_v16_full)
eval_pool("Blend_65v16TreeNN_35v14",  norm_p(0.65 * oof_v16_v11  + 0.35 * P_oof_v14), norm_p(0.65 * pt_v16_v11  + 0.35 * P_te_v14))
eval_pool("Blend_65v16Full_35v14",    norm_p(0.65 * oof_v16_full + 0.35 * P_oof_v14), norm_p(0.65 * pt_v16_full + 0.35 * P_te_v14))

v16_cands = [c for c in cands if c[0] != "v14_Anchor_03899LB"]
win_name, win_cv, win_nll, P_as_oof, P_as_te, oof_win_pr, win_mults = max(v16_cands, key=lambda x: (round(x[1], 5), -x[2]))
print(f"\n>>> v16 WINNER: {win_name} | Honest Spatial-CV={win_cv:.5f} (vs v14 {cands[0][1]:.5f}: {win_cv-cands[0][1]:+.5f}) | NLL={win_nll:.5f} (vs {cands[0][2]:.5f})")
print("\n=== v16 WINNER PER-CLASS SPATIAL-CV F1 ===")
print(classification_report(y, oof_win_pr, target_names=classes, digits=4))

# ==============================================================================
# 11. SAERENS EM + SURGICAL PRO v3 + AUDIT OF 16 MISSED dim_jump>2 TEST SHIPS!
# ==============================================================================
P_bob_te = saerens_prior_align(P_as_te, fleet_adj_priors, damp=0.72, clip_ratio=(0.35, 2.50))
Q_te_bob = norm_p(P_bob_te * win_mults)
np.savez(os.path.join(CACHE, 'v16_titan_final_oof_pt.npz'),
         P_as_oof=P_as_oof, P_as_te=P_as_te, P_bob_te=P_bob_te, mults=win_mults, Q_te_bob=Q_te_bob)

fleet_exp_15k = fleet_adj_priors * len(X_te)
dim_j_te      = F16_te['v16_dim_jump_max'].to_numpy(dtype=np.float32)
ais_mis_te    = F16_te['v16_ais_reg_len_abs'].to_numpy(dtype=np.float32)
t80_te        = F16_te['v16_T_far80_sum'].to_numpy(dtype=np.float32)
id_i          = cls_to_i['identity_swap']
gps_i         = cls_to_i['gps_spoofing']

print("\n=== HARD PHYSICS VERIFICATION ON BAY OF BENGAL TEST ===")
m_dj2  = dim_j_te > 2.0
m_dj10 = dim_j_te > 10.0
print(f"  dim_jump>2  (n={m_dj2.sum():2d}): v16_pure top1={pd.Series(np.array(classes)[Q_te_bob.argmax(1)[m_dj2]]).value_counts().to_dict()}")
print(f"  dim_jump>10 (n={m_dj10.sum():2d}): v16_pure top1={pd.Series(np.array(classes)[Q_te_bob.argmax(1)[m_dj10]]).value_counts().to_dict()}")
print(f"  T_far80>0   (n={(t80_te>0).sum():2d}): v16_pure top1={pd.Series(np.array(classes)[Q_te_bob.argmax(1)[t80_te>0]]).value_counts().to_dict()}")

if v14_idx is not None:
    missed_dj = np.where(m_dj2 & (v14_idx != id_i))[0]
    if len(missed_dj) > 0:
        print(f"\n  [INSPECTING THE {len(missed_dj)} TEST SHIPS WITH dim_jump>2 THAT v14 DID NOT CALL identity_swap]:")
        dbg = pd.DataFrame({
            'ship_id': X_te.index[missed_dj],
            'dim_jump': np.round(dim_j_te[missed_dj], 1),
            'ais_reg_mis': np.round(ais_mis_te[missed_dj], 1),
            's10': np.array(classes)[s10_idx[missed_dj]],
            'v14': np.array(classes)[v14_idx[missed_dj]],
            'v16_top1': np.array(classes)[Q_te_bob.argmax(1)[missed_dj]],
            'P_id_v16': np.round(P_bob_te[missed_dj, id_i], 3),
            'OvR_id':   np.round(pt_v16_ovr_bin[missed_dj, id_i], 3),
        })
        print(dbg.to_string(index=False))

s10_counts = np.bincount(s10_idx, minlength=n_cls).astype(np.float64)
bloat      = s10_counts / np.maximum(fleet_exp_15k, 1.0)
row_ar     = np.arange(len(s10_idx))
Q_friend   = np.zeros_like(Q_te_bob)
Q_friend[row_ar, s10_idx] = 1.0

def surgical_pro_v3(base_beta, enforce_dim_jump=False):
    dest_mult = np.ones(n_cls, dtype=np.float64)
    dest_mult[cls_to_i['going_dark']]         = 0.65
    dest_mult[cls_to_i['unlicensed_fishing']] = 0.80
    dest_mult[cls_to_i['longlining']]         = 0.86
    dest_mult[cls_to_i['research_survey']]    = 0.88
    dest_mult[cls_to_i['tanker_transit']]     = 0.96
    dest_mult[cls_to_i['trawling']]           = 1.12
    dest_mult[cls_to_i['mpa_fishing']]        = 1.08

    Q_mod = Q_te_bob * dest_mult[None, :]
    Q_mod[row_ar, s10_idx] = Q_te_bob[row_ar, s10_idx]
    Q_eff = Q_mod / np.maximum(Q_mod.sum(axis=1, keepdims=True), 1e-9)

    beta_cls = np.clip(base_beta * np.power(np.clip(bloat, 0.25, 2.50), -0.80), 0.015, 0.62)
    for cname, min_b in [
        ('sanctions_tanker',   0.58),
        ('drifting_breakdown', 0.36),
        ('fuel_transfer',      0.48),
        ('gps_spoofing',       0.48),
        ('identity_swap',      0.52),
        ('mpa_fishing',        0.38),
        ('rendezvous_wait',    0.26),
        ('trawling',           0.28),
    ]:
        ci = cls_to_i[cname]
        beta_cls[ci] = max(beta_cls[ci], min_b)

    beta_row    = beta_cls[s10_idx][:, None]
    blend_score = (1.0 - beta_row) * Q_eff + beta_row * Q_friend
    cand        = blend_score.argmax(1)

    pure_top1 = Q_te_bob.argmax(1)
    for cname, p_floor, ovr_floor, max_add in [
        ('identity_swap', 0.16, 0.35, 24),
        ('gps_spoofing',  0.25, 0.45, 50),
        ('fuel_transfer', 0.28, 0.45, 55),
        ('mpa_fishing',   0.26, 0.40, 140),
    ]:
        ci = cls_to_i[cname]
        elig = np.where((pure_top1 == ci) & (cand != ci) &
                        ((P_bob_te[:, ci] >= p_floor) | (pt_v16_ovr_bin[:, ci] >= ovr_floor)))[0]
        if len(elig) > 0:
            rk = 0.65 * P_bob_te[elig, ci] + 0.35 * pt_v16_ovr_bin[elig, ci]
            cand[elig[np.argsort(-rk)[:max_add]]] = ci

    for cname, min_c in [
        ('catch_transshipment', 368),
        ('unlicensed_fishing',  465),
        ('sanctions_tanker',    202),
        ('rescue_assist',       72),
    ]:
        ci = cls_to_i[cname]
        cur_c = int((cand == ci).sum())
        if cur_c < min_c:
            pruned = np.where((s10_idx == ci) & (cand != ci))[0]
            if len(pruned) > 0:
                need = min(min_c - cur_c, len(pruned))
                margins = blend_score[pruned, cand[pruned]] - blend_score[pruned, ci]
                cand[pruned[np.argsort(margins)[:need]]] = ci

    ll_i   = cls_to_i['longlining']
    max_ll = int(round(fleet_exp_15k[ll_i] * 1.135))
    cur_ll = int((cand == ll_i).sum())
    if cur_ll > max_ll:
        added_ll = np.where((s10_idx != ll_i) & (cand == ll_i))[0]
        if len(added_ll) > 0:
            excess = min(cur_ll - max_ll, len(added_ll))
            src_bloat = bloat[s10_idx[added_ll]]
            keep_prio = (blend_score[added_ll, ll_i] - blend_score[added_ll, s10_idx[added_ll]]) + 0.25 * np.maximum(src_bloat - 1.20, 0.0)
            weak = added_ll[np.argsort(keep_prio)[:excess]]
            alt_scores = blend_score[weak].copy(); alt_scores[:, ll_i] = -1e9
            cand[weak] = alt_scores.argmax(1)

    if s7_idx is not None:
        chg_s7 = (s7_idx != s10_idx)
        margin = Q_eff[row_ar, cand] - Q_eff[row_ar, s10_idx]
        guard  = chg_s7 & (cand == s7_idx) & (margin < 0.65)
        cand[guard] = s10_idx[guard]

    # FIXED ORDER: Hard-physics promotion strictly AFTER s7 guard & longlining cap!
    if enforce_dim_jump:
        cand[dim_j_te > 10.0] = id_i
        cand[t80_te > 0.0]    = gps_i
    return cand

def cal_b3(target_ovr, enforce_dj=False):
    best_b, best_d = 0.06, 999.0
    for b in np.linspace(0.01, 0.25, 97):
        cb = surgical_pro_v3(b, enforce_dim_jump=enforce_dj)
        d = abs((cb != s10_idx).mean() - target_ovr)
        if d < best_d: best_d, best_b = d, b
    return best_b

b11 = cal_b3(0.112, False); b14 = cal_b3(0.140, False)
p11      = surgical_pro_v3(b11, enforce_dim_jump=False)
p11_phys = surgical_pro_v3(b11, enforce_dim_jump=True)
p14_phys = surgical_pro_v3(b14, enforce_dim_jump=True)

print("\n=== v16 TITAN SURGICAL PRO v3 SAFETY AUDIT ===")
for arr, fname in [
    (p11,      'submission_v16_PRO3_11pct.csv'),
    (p11_phys, 'submission_v16_PRO3_11pct_PHYS.csv'),
    (p14_phys, 'submission_v16_PRO3_14pct_PHYS.csv'),
]:
    s   = pd.Series(np.array(classes)[arr], index=X_te.index).reindex(orig_id_order)
    out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
    assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
    out.to_csv(os.path.join(DATA, fname), index=False)
    v14_s = f" | vs v14_03899={(arr==v14_idx).mean()*100:.2f}% ({(arr!=v14_idx).sum()} diff)" if v14_idx is not None else ""
    print(f"  {fname:36s}: vs s10={(arr==s10_idx).mean()*100:.2f}% ({(arr!=s10_idx).sum():4d} ovr){v14_s}")

audit = pd.DataFrame({
    'fleet_exp': fleet_exp_15k.round(0).astype(int),
    's10_03826': s10_counts.astype(int),
    'v14_03899': np.bincount(v14_idx, minlength=n_cls) if v14_idx is not None else 0,
    'v16_11%':   np.bincount(p11, minlength=n_cls),
    'v16_11P':   np.bincount(p11_phys, minlength=n_cls),
    'v16_14P':   np.bincount(p14_phys, minlength=n_cls),
}, index=classes)
print("\n=== v16 TITAN CLASS DISTRIBUTION AUDIT ===")
print(audit.to_string())

if v14_idx is not None:
    d_m = p11_phys != v14_idx
    print(f"\n=== TOP 15 FLIPS (v14_03899 -> v16_11P) [total={d_m.sum()}] ===")
    print(pd.DataFrame({'v14_03899': np.array(classes)[v14_idx[d_m]], 'v16_11P': np.array(classes)[p11_phys[d_m]]}).value_counts().head(15).to_string())

print(f"\n>>> v16 TITAN ALL-GPU COMPLETE! Total runtime: {(time.time()-T_START)/60:.1f} min")
