r"""
Dark Fleet Round 2 - v17 MASTER GRAND-ENSEMBLE (ALL-GPU + AUTO-RESUME CHECKPOINTS)
Upgrades over v16 (0.3911 LB):
  1. +45 new features (19 adjacent physics: bearing-to-dest alignment, ROT sign-flips, night/day
     slow/turn kinematics, slow heading-current leeway, msg3*slow + 26 leak-free v16 partner-graph
     probabilities & partner physics) -> ~373 features cached to disk!
  2. NEW Architecture: Exact 3-Cluster Hierarchical Specialist (3-class Router + 3 dedicated BoB
     Cluster Specialists [Stationary-5, Fishing/Dark-8, Transit/Deception-5] via LGB + XGB CUDA)
  3. v17 3-Seed BoB LightGBM + Top-185 Gain-Selected BoB ExtraTrees (fixes v16 ET split dilution)
  4. v17 BoB XGBoost 3.2 CUDA (D6 + D8 on all ~373 features)
  5. v17 373-Feature GPU PLR-TabM (8-Head BatchEnsemble soft-distilled from 0.3911 v16 teacher!)
  6. Low-DOF Variance-Controlled Grand Super-Pool + Surgical Pro v4 (tightens unlicensed_fishing
     & going_dark bloat + smart dim_jump physics promotion)

Runtime: ~40-50 min on RTX 4050. Holds both remaining submission slots until verified!
"""
import os, gc, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, classification_report

warnings.filterwarnings('ignore')
T_START = time.time()

DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")
os.makedirs(CACHE, exist_ok=True)

DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = (DEVICE.type == 'cuda')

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

# ==============================================================================
# 1. LOAD CACHED 328 FEATURES + ENGINEER 45 NEW v17 PHYSICS & PARTNER FEATURES
# ==============================================================================
X_tr_270 = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'))
X_te_270 = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_te.parquet'))
un_fp    = os.path.join(CACHE, 'v15_tab270_un.parquet')
has_un   = os.path.exists(un_fp)
X_un_270 = pd.read_parquet(un_fp) if has_un else None

F16_tr = pd.read_parquet(os.path.join(CACHE, 'v16_feat58_tr.parquet')).reindex(X_tr_270.index)
F16_te = pd.read_parquet(os.path.join(CACHE, 'v16_feat58_te.parquet')).reindex(X_te_270.index)
F16_un = pd.read_parquet(os.path.join(CACHE, 'v16_feat58_un.parquet')).reindex(X_un_270.index) if has_un else None

meta = np.load(os.path.join(CACHE, 'v15_meta.npz'))
y                = meta['y'].astype(np.int64)
spatial_groups   = meta['spatial_groups']
clean_w          = meta['clean_w'].astype(np.float32)
w_dom            = meta['w_dom'].astype(np.float32)
fleet_adj_priors = meta['fleet_adj_priors'].astype(np.float64)

labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
classes   = sorted(labels_df['label'].unique())
cls_to_i  = {c: i for i, c in enumerate(classes)}
n_cls     = len(classes)

f17_tr_fp = os.path.join(CACHE, 'v17_feat45_tr.parquet')
f17_te_fp = os.path.join(CACHE, 'v17_feat45_te.parquet')
f17_un_fp = os.path.join(CACHE, 'v17_feat45_un.parquet')

if os.path.exists(f17_tr_fp) and os.path.exists(f17_te_fp) and (not has_un or os.path.exists(f17_un_fp)):
    F17_tr = pd.read_parquet(f17_tr_fp).reindex(X_tr_270.index)
    F17_te = pd.read_parquet(f17_te_fp).reindex(X_te_270.index)
    F17_un = pd.read_parquet(f17_un_fp).reindex(X_un_270.index) if has_un else None
    print(f"[Loaded Cached v17 New Features] +{F17_tr.shape[1]} features in {time.time()-T_START:.1f}s")
else:
    t_f = time.time()
    ports_df = pd.read_csv(os.path.join(DATA, 'ports.csv')).set_index('port_id')
    COLS_17  = ['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'heading', 'rot',
                'msg_type', 'destination', 'current_dir', 'current_speed', 'is_night']

    def build_v17_ping_block(parquet_name, ref_idx):
        df = pd.read_parquet(os.path.join(DATA, parquet_name), columns=COLS_17)
        df['ship_id'] = df['ship_id'].astype(str)
        df = df.sort_values(['ship_id', 'ts'], kind='mergesort').reset_index(drop=True)
        n_r = len(df)
        sid_c, _ = pd.factorize(df['ship_id'], sort=False)
        same_s = np.empty(n_r, dtype=bool); same_s[0] = False
        if n_r > 1: same_s[1:] = (sid_c[1:] == sid_c[:-1])

        lat1 = to_f64(df['lat']); lon1 = to_f64(df['lon'])
        cog  = to_f64(df['cog']); hdg  = to_f64(df['heading'])
        sog  = to_f32(df['sog']); rot  = to_f32(df['rot'])
        cdir = to_f64(df['current_dir']); cspd = to_f32(df['current_speed'])
        msg  = to_f32(df['msg_type'])
        ng   = df['is_night'].astype('float32').to_numpy(dtype=np.float32, na_value=np.nan)

        # Exact spherical forward bearing to declared destination port + closing alignment cos!
        d_str = df['destination'].astype(str)
        lat2  = to_f64(d_str.map(ports_df['lat']))
        lon2  = to_f64(d_str.map(ports_df['lon']))
        phi1, phi2 = np.radians(lat1), np.radians(lat2)
        dlon  = np.radians(lon2 - lon1)
        brg   = (np.degrees(np.arctan2(np.sin(dlon) * np.cos(phi2),
                                       np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlon))) + 360.0) % 360.0
        dest_align = np.cos(np.radians(cog - brg)).astype(np.float32)
        dist_dest  = np.sqrt(((lat1 - lat2) * 111.0)**2 + ((lon1 - lon2) * 111.0 * np.cos(phi1))**2).astype(np.float32)

        # ROT sign-flip rate & delta-COG (night vs day turning!)
        abs_dcog = np.zeros(n_r, dtype=np.float32)
        rot_flip = np.zeros(n_r, dtype=np.float32)
        if n_r > 1:
            dc = np.abs(((cog[1:] - cog[:-1] + 180.0) % 360.0) - 180.0)
            abs_dcog[1:] = np.where(same_s[1:] & ~np.isnan(dc), dc, np.nan).astype(np.float32)
            rf = (rot[1:] * rot[:-1]) < -0.5
            rot_flip[1:] = np.where(same_s[1:] & ~np.isnan(rot[1:]) & ~np.isnan(rot[:-1]), rf.astype(np.float32), 0.0)

        hdg_cog = np.abs(((hdg - cog + 180.0) % 360.0) - 180.0).astype(np.float32)
        hdg_cur = np.cos(np.radians(hdg - cdir)).astype(np.float32)
        sog_cur_rat = (sog / np.maximum(cspd, 0.15)).astype(np.float32)

        is_slow = (sog < 2.5); is_fast = (sog > 6.0); is_fish_s = (sog >= 2.0) & (sog <= 6.5)
        is_ng   = (ng > 0.5);  is_dy   = (ng <= 0.5)

        work = pd.DataFrame({
            'ship_id': df['ship_id'].to_numpy(),
            'dest_align': dest_align, 'dist_dest': dist_dest,
            'rot_abs': np.abs(rot), 'rot_std_src': rot, 'rot_flip': rot_flip,
            'hdg_cog': hdg_cog,
            'hdg_cog_slow': np.where(is_slow, hdg_cog, np.nan).astype(np.float32),
            'hdg_cog_fast': np.where(is_fast, hdg_cog, np.nan).astype(np.float32),
            'hdg_cur_slow': np.where(is_slow, hdg_cur, np.nan).astype(np.float32),
            'sog_cur_slow': np.where(is_slow, sog_cur_rat, np.nan).astype(np.float32),
            'ng_slow': np.where(is_ng, is_slow.astype(np.float32), np.nan).astype(np.float32),
            'dy_slow': np.where(is_dy, is_slow.astype(np.float32), np.nan).astype(np.float32),
            'ng_fish': np.where(is_ng, is_fish_s.astype(np.float32), np.nan).astype(np.float32),
            'dy_fish': np.where(is_dy, is_fish_s.astype(np.float32), np.nan).astype(np.float32),
            'ng_dcog': np.where(is_ng, abs_dcog, np.nan).astype(np.float32),
            'dy_dcog': np.where(is_dy, abs_dcog, np.nan).astype(np.float32),
            'msg1':    (msg == 1.0).astype(np.float32),
            'msg3_slow': ((msg == 3.0) & is_slow).astype(np.float32),
        })
        del df; gc.collect()

        g = work.groupby('ship_id', sort=False)
        out = pd.DataFrame(index=ref_idx)
        out['v17_dest_align_mean']  = g['dest_align'].mean().reindex(ref_idx)
        out['v17_dest_align_q10']   = g['dest_align'].quantile(0.10).reindex(ref_idx)
        out['v17_dest_min_km']      = g['dist_dest'].min().reindex(ref_idx)
        out['v17_rot_q90']          = g['rot_abs'].quantile(0.90).reindex(ref_idx)
        out['v17_rot_std']          = g['rot_std_src'].std().reindex(ref_idx)
        out['v17_rot_flip_rate']    = g['rot_flip'].mean().reindex(ref_idx)
        out['v17_hdg_cog_q50']      = g['hdg_cog'].median().reindex(ref_idx)
        out['v17_hdg_cog_slow_mu']  = g['hdg_cog_slow'].mean().reindex(ref_idx)
        out['v17_hdg_cog_fast_mu']  = g['hdg_cog_fast'].mean().reindex(ref_idx)
        out['v17_hdg_cur_slow_mu']  = g['hdg_cur_slow'].mean().reindex(ref_idx)
        out['v17_sog_cur_slow_mu']  = g['sog_cur_slow'].mean().reindex(ref_idx)
        out['v17_ng_slow_frac']     = g['ng_slow'].mean().reindex(ref_idx)
        out['v17_dy_slow_frac']     = g['dy_slow'].mean().reindex(ref_idx)
        out['v17_ng_minus_dy_slow'] = out['v17_ng_slow_frac'] - out['v17_dy_slow_frac']
        out['v17_ng_minus_dy_fish'] = g['ng_fish'].mean().reindex(ref_idx) - g['dy_fish'].mean().reindex(ref_idx)
        out['v17_ng_minus_dy_dcog'] = g['ng_dcog'].mean().reindex(ref_idx) - g['dy_dcog'].mean().reindex(ref_idx)
        out['v17_msg1_frac']        = g['msg1'].mean().reindex(ref_idx)
        out['v17_msg3_slow_frac']   = g['msg3_slow'].mean().reindex(ref_idx)
        del work; gc.collect()
        return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)

    P17_tr = build_v17_ping_block('train_pings.parquet', X_tr_270.index)
    P17_te = build_v17_ping_block('test_pings.parquet',  X_te_270.index)
    P17_un = build_v17_ping_block('unlabelled_pings.parquet', X_un_270.index) if has_un else None

    P17_tr['v17_dest_close_ratio'] = F16_tr['v16_dest_closing_km'] / (np.maximum(F16_tr['v16_dest_dist_first'], 0.0) + 1.0)
    P17_te['v17_dest_close_ratio'] = F16_te['v16_dest_closing_km'] / (np.maximum(F16_te['v16_dest_dist_first'], 0.0) + 1.0)
    if P17_un is not None:
        P17_un['v17_dest_close_ratio'] = F16_un['v16_dest_closing_km'] / (np.maximum(F16_un['v16_dest_dist_first'], 0.0) + 1.0)

    # Leak-free v16-Refreshed Partner Graph (uses v16_Base_LGB consistent across train/test/unlab + raw v16 partner physics!)
    pg_tr  = pd.read_parquet(os.path.join(CACHE, 'train_v6_pgraph.parquet'))
    pg_bob = pd.read_parquet(os.path.join(CACHE, 'bob_v6_pgraph.parquet'))
    v16_b  = np.load(os.path.join(CACHE, 'v16_ckpt_base_lgb.npz'))
    tr_p16 = pd.DataFrame(v16_b['oof'], index=X_tr_270.index, columns=[f'p16_{c}' for c in classes]).astype(np.float32)
    bob_p_parts = [pd.DataFrame(v16_b['pt'], index=X_te_270.index, columns=[f'p16_{c}' for c in classes])]
    if has_un and 'pu' in v16_b:
        bob_p_parts.append(pd.DataFrame(v16_b['pu'], index=X_un_270.index, columns=[f'p16_{c}' for c in classes]))
    bob_p16 = pd.concat(bob_p_parts, axis=0).astype(np.float32)
    bob_p16 = bob_p16[~bob_p16.index.duplicated(keep='first')]

    P_PHYS_COLS = ['v16_hdg_cog_q90', 'v16_dist_oa_min', 'v16_dra_rel_len', 'v16_is_foc_flag',
                   'v16_pckind_fishing_frac', 'v16_dim_jump_max', 'v16_T_far80_sum', 'v16_sog_night_diff']
    bob_f16_all = pd.concat([F16_te[P_PHYS_COLS]] + ([F16_un[P_PHYS_COLS]] if has_un else []), axis=0)
    bob_f16_all = bob_f16_all[~bob_f16_all.index.duplicated(keep='first')]

    def attach_v16_partner(P_df, pg_df, prob_sea, phys_sea):
        idx = P_df.index
        pids = pg_df['best_partner_id'].reindex(idx).fillna('NONE').values
        pluk = prob_sea.reindex(pids).fillna(0.0).values
        out  = P_df.copy()
        for ci, col in enumerate(prob_sea.columns):
            out[f'v17_part_{col}'] = pluk[:, ci].astype(np.float32)
        phluk = phys_sea.reindex(pids).values
        for pi, col in enumerate(phys_sea.columns):
            out[f'v17_part_{col}'] = phluk[:, pi].astype(np.float32)
        return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)

    F17_tr = attach_v16_partner(P17_tr, pg_tr,  tr_p16,  F16_tr[P_PHYS_COLS])
    F17_te = attach_v16_partner(P17_te, pg_bob, bob_p16, bob_f16_all)
    F17_un = attach_v16_partner(P17_un, pg_bob, bob_p16, bob_f16_all) if has_un else None

    F17_tr.to_parquet(f17_tr_fp); F17_te.to_parquet(f17_te_fp)
    if F17_un is not None: F17_un.to_parquet(f17_un_fp)
    print(f"[Engineered & Cached +{F17_tr.shape[1]} v17 Physics+Partner Features in {time.time()-t_f:.1f}s]")

X_tr = pd.concat([X_tr_270, F16_tr, F17_tr], axis=1)
X_te = pd.concat([X_te_270, F16_te, F17_te], axis=1)
X_un = pd.concat([X_un_270, F16_un, F17_un], axis=1) if has_un else None
assert list(X_tr.columns) == list(X_te.columns) and not X_tr.columns.duplicated().any()
del X_tr_270, X_te_270, X_un_270, F17_tr, F17_te, F17_un; gc.collect()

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
print(f"[v17 Matrix Ready] Train {X_tr.shape} | Test {X_te.shape} | Unlab {X_un.shape if has_un else 'None'}")

# Stratified 18-class GPU Probe
probe_idx = np.concatenate([np.where(y == c)[0][:15] for c in range(n_cls)])
XGB_DEV = 'cuda'
try:
    _xm = xgb.XGBClassifier(n_estimators=5, max_depth=3, max_bin=256, tree_method='hist', device='cuda',
                            enable_categorical=True, max_cat_to_onehot=4, max_cat_threshold=32,
                            eval_metric='mlogloss', random_state=0)
    _xm.fit(X_tr.iloc[probe_idx], y[probe_idx], sample_weight=w_base[probe_idx], verbose=False)
    del _xm
except Exception as e:
    XGB_DEV = 'cpu'; print(f"[Probe] XGBoost CUDA fallback: {e}")
print(f"[GPU Hardware Ready] PyTorch={DEVICE} | XGBoost={XGB_DEV}")

# ==============================================================================
# 2. BUILD HIGH-PRECISION BoB CONSENSUS POOL FROM PROVEN 0.3911 v16 TEACHER!
# ==============================================================================
v16f = np.load(os.path.join(CACHE, 'v16_titan_final_oof_pt.npz'))
v16m = np.load(os.path.join(CACHE, 'v16_models_oof_pt.npz'))
v16b = np.load(os.path.join(CACHE, 'v16_ckpt_base_lgb.npz'))
v12f = np.load(os.path.join(CACHE, 'v12_final_oof_pt.npz'))
v12m = np.load(os.path.join(CACHE, 'v12_models_oof_pt.npz'))
v11u = np.load(os.path.join(CACHE, 'v11_unlocked_oof_pt.npz'))
v11s = np.load(os.path.join(CACHE, 'v11_seq_oof_pt.npz'))
v15a = np.load(os.path.join(CACHE, 'v15a_transformer_oof_pt.npz'))
v15b = np.load(os.path.join(CACHE, 'v15b_models_oof_pt.npz'))
v15c = np.load(os.path.join(CACHE, 'v15c_plr_tabm_oof_pt.npz'))

P_te_t1 = saerens_prior_align(v16f['P_as_te'],     fleet_adj_priors, damp=0.70)
P_te_t2 = saerens_prior_align(v16m['pt_bob_lgb'],  fleet_adj_priors, damp=0.70)
P_te_t3 = saerens_prior_align(v16m['pt_bob_xgb'],  fleet_adj_priors, damp=0.70)
P_te_t4 = saerens_prior_align(v12m['pt_bob_et'],   fleet_adj_priors, damp=0.70)
P_te_cons = norm_p(0.38 * P_te_t1 + 0.24 * P_te_t2 + 0.22 * P_te_t3 + 0.16 * P_te_t4)
agree_te  = sum((P.argmax(1) == P_te_cons.argmax(1)).astype(np.int32) for P in (P_te_t1, P_te_t2, P_te_t3, P_te_t4))

if has_un and 'pu' in v16b:
    P_un_1 = saerens_prior_align(v16b['pu'], fleet_adj_priors, damp=0.70)
    if 's1_pu' in meta and len(meta['s1_pu']) == len(X_un):
        P_un_2    = saerens_prior_align(meta['s1_pu'], fleet_adj_priors, damp=0.70)
        P_un_cons = norm_p(0.72 * P_un_1 + 0.28 * P_un_2)
        agree_un  = 1 + (P_un_1.argmax(1) == P_un_2.argmax(1)).astype(np.int32) * 3
    else:
        P_un_cons = P_un_1; agree_un = np.full(len(X_un), 3, dtype=np.int32)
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
print(f"[v17 BoB Consensus Pool] Selected {len(bob_idx)} ships covering {len(np.unique(bob_y))}/18 classes (mean margin={marg_b[bob_idx].mean():.3f})")

# ==============================================================================
# 3. FAMILY 1: v17 3-SEED BoB LIGHTGBM (+ GAIN-RANKING FOR TOP-185 EXTRATREES!)
# ==============================================================================
ck_lgb = os.path.join(CACHE, 'v17_ckpt_bob_lgb.npz')
if os.path.exists(ck_lgb):
    d = np.load(ck_lgb); oof_v17_lgb, pt_v17_lgb, gain_imp = d['oof'], d['pt'], d['gain_imp']
    print(f"[1. v17 3-Seed BoB LGB (RESUMED)] OOF={fast_macro_f1(y, oof_v17_lgb.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v17_lgb)):.5f}")
else:
    t0 = time.time()
    oof_v17_lgb = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v17_lgb  = np.zeros((len(X_te), n_cls), dtype=np.float64)
    gain_imp    = np.zeros(X_tr.shape[1], dtype=np.float64)
    cfgs_l = [(1701, 63, 0.48, 20), (1702, 47, 0.40, 25), (1703, 95, 0.36, 30)]
    for sd, nl, ff, mcs in cfgs_l:
        P_l = dict(objective='multiclass', num_class=n_cls, learning_rate=0.032, num_leaves=nl,
                   min_child_samples=mcs, feature_fraction=ff, bagging_fraction=0.80, bagging_freq=1,
                   lambda_l1=1.2, lambda_l2=6.0, verbose=-1, n_jobs=-1, seed=sd)
        for tr_i, va_i in splits:
            Xc = pd.concat([X_tr.iloc[tr_i], X_bob_sel], axis=0)
            yc = np.concatenate([y[tr_i], bob_y])
            wc = np.concatenate([w_base[tr_i], w_bob_fin])
            m = lgb.train(P_l, lgb.Dataset(Xc, yc, weight=wc), 2000,
                          valid_sets=[lgb.Dataset(X_tr.iloc[va_i], y[va_i])],
                          callbacks=[lgb.early_stopping(65, verbose=False)])
            oof_v17_lgb[va_i] += m.predict(X_tr.iloc[va_i], num_iteration=m.best_iteration) / len(cfgs_l)
            pt_v17_lgb        += m.predict(X_te, num_iteration=m.best_iteration) / (5.0 * len(cfgs_l))
            gain_imp          += m.feature_importance('gain') / (5.0 * len(cfgs_l))
    imp_s = pd.Series(gain_imp, index=X_tr.columns).sort_values(ascending=False)
    v17_top = imp_s[[c for c in imp_s.index if c.startswith('v17_')]].head(10)
    print("  [Top 10 New v17 Features by Gain]:", {k: round(float(v), 0) for k, v in v17_top.items()})
    np.savez(ck_lgb, oof=oof_v17_lgb, pt=pt_v17_lgb, gain_imp=gain_imp)
    print(f"[1. v17 3-Seed BoB LGB] OOF={fast_macro_f1(y, oof_v17_lgb.argmax(1), n_cls):.5f} (vs v16 0.36844) | NLL={log_loss(y, norm_p(oof_v17_lgb)):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 4. FAMILY 2: EXACT 3-CLUSTER HIERARCHICAL SPECIALIST (ROUTER + 3 CLUSTER SPECS)
# ==============================================================================
CLUSTERS = [
    ['at_anchor', 'drifting_breakdown', 'fuel_transfer', 'rendezvous_wait', 'rescue_assist'],
    ['trawling', 'longlining', 'purse_seining', 'mpa_fishing', 'unlicensed_fishing',
     'research_survey', 'going_dark', 'catch_transshipment'],
    ['cargo_transit', 'tanker_transit', 'sanctions_tanker', 'gps_spoofing', 'identity_swap'],
]
cl_cls_idxs = [[cls_to_i[c] for c in g] for g in CLUSTERS]
cls_to_cl   = np.zeros(n_cls, dtype=np.int64)
for k, idxs in enumerate(cl_cls_idxs):
    for ci in idxs: cls_to_cl[ci] = k
y_cl     = cls_to_cl[y]
bob_y_cl = cls_to_cl[bob_y]

ck_hier = os.path.join(CACHE, 'v17_ckpt_hier_spec.npz')
if os.path.exists(ck_hier):
    d = np.load(ck_hier); oof_v17_hier, pt_v17_hier = d['oof'], d['pt']
    print(f"[2. v17 3-Cluster Hierarchical (RESUMED)] OOF={fast_macro_f1(y, oof_v17_hier.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v17_hier)):.5f}")
else:
    t0 = time.time()
    oof_router = np.zeros((len(y), 3), dtype=np.float64)
    pt_router  = np.zeros((len(X_te), 3), dtype=np.float64)
    cl_cnt = np.bincount(y_cl, minlength=3)
    cl_w3  = ((len(y) / (3.0 * np.maximum(cl_cnt, 1))) ** 0.50).astype(np.float32)
    w_r_tr  = (cl_w3[y_cl] * clean_w * w_dom).astype(np.float32)
    w_r_bob = (cl_w3[bob_y_cl] * bob_w * 0.70).astype(np.float32)

    for fold, (tr_i, va_i) in enumerate(splits):
        Xc = pd.concat([X_tr.iloc[tr_i], X_bob_sel], axis=0)
        yc = np.concatenate([y_cl[tr_i], bob_y_cl])
        wc = np.concatenate([w_r_tr[tr_i], w_r_bob])
        # Router = 50% LGB + 50% XGB GPU
        P_r = dict(objective='multiclass', num_class=3, learning_rate=0.035, num_leaves=47,
                   min_child_samples=25, feature_fraction=0.50, bagging_fraction=0.80, bagging_freq=1,
                   lambda_l1=1.0, lambda_l2=5.0, verbose=-1, n_jobs=-1, seed=1710 + fold)
        mr = lgb.train(P_r, lgb.Dataset(Xc, yc, weight=wc), 1400,
                       valid_sets=[lgb.Dataset(X_tr.iloc[va_i], y_cl[va_i])],
                       callbacks=[lgb.early_stopping(55, verbose=False)])
        p_va_l = mr.predict(X_tr.iloc[va_i], num_iteration=mr.best_iteration)
        p_te_l = mr.predict(X_te, num_iteration=mr.best_iteration)

        xr = xgb.XGBClassifier(
            n_estimators=1200, learning_rate=0.04, max_depth=6, min_child_weight=6,
            subsample=0.80, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=5.0, max_bin=256,
            tree_method='hist', device=XGB_DEV, enable_categorical=True, max_cat_to_onehot=4,
            random_state=1720 + fold, n_jobs=-1, early_stopping_rounds=55, eval_metric='mlogloss'
        )
        xr.fit(Xc, yc, sample_weight=wc, eval_set=[(X_tr.iloc[va_i], y_cl[va_i])], verbose=False)
        oof_router[va_i] = 0.50 * p_va_l + 0.50 * xr.predict_proba(X_tr.iloc[va_i])
        pt_router       += (0.50 * p_te_l + 0.50 * xr.predict_proba(X_te)) / 5.0
        del xr; gc.collect()

    print(f"  [3-Cluster Router] Accuracy={(oof_router.argmax(1)==y_cl).mean()*100:.2f}% | NLL={log_loss(y_cl, norm_p(oof_router)):.5f}")

    # Dedicated Within-Cluster Specialists (BoB LGB + BoB XGB GPU inside EACH cluster!)
    oof_v17_hier = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v17_hier  = np.zeros((len(X_te), n_cls), dtype=np.float64)

    for k, idxs_k in enumerate(cl_cls_idxs):
        K_loc   = len(idxs_k)
        loc_map = {ci: j for j, ci in enumerate(idxs_k)}
        oof_k   = np.zeros((len(y), K_loc), dtype=np.float64)
        pt_k    = np.zeros((len(X_te), K_loc), dtype=np.float64)

        bob_m_k = (bob_y_cl == k)
        X_bob_k = X_bob_sel.iloc[bob_m_k]
        y_bob_k = np.array([loc_map[ci] for ci in bob_y[bob_m_k]], dtype=np.int64)
        w_bob_k = (cls_w[bob_y[bob_m_k]] * bob_w[bob_m_k]).astype(np.float32)

        for fold, (tr_i, va_i) in enumerate(splits):
            tr_k = tr_i[y_cl[tr_i] == k]
            va_k = va_i[y_cl[va_i] == k]
            y_tr_k = np.array([loc_map[ci] for ci in y[tr_k]], dtype=np.int64)
            y_va_k = np.array([loc_map[ci] for ci in y[va_k]], dtype=np.int64)

            Xc = pd.concat([X_tr.iloc[tr_k], X_bob_k], axis=0)
            yc = np.concatenate([y_tr_k, y_bob_k])
            wc = np.concatenate([w_base[tr_k], w_bob_k])

            P_k = dict(objective='multiclass', num_class=K_loc, learning_rate=0.032, num_leaves=47,
                       min_child_samples=18, feature_fraction=0.48, bagging_fraction=0.80, bagging_freq=1,
                       lambda_l1=1.0, lambda_l2=5.5, verbose=-1, n_jobs=-1, seed=1730 + k*10 + fold)
            mk = lgb.train(P_k, lgb.Dataset(Xc, yc, weight=wc), 1600,
                           valid_sets=[lgb.Dataset(X_tr.iloc[va_k], y_va_k)],
                           callbacks=[lgb.early_stopping(60, verbose=False)])
            p_va_l = mk.predict(X_tr.iloc[va_i], num_iteration=mk.best_iteration)
            p_te_l = mk.predict(X_te, num_iteration=mk.best_iteration)

            xk = xgb.XGBClassifier(
                n_estimators=1400, learning_rate=0.035, max_depth=6, min_child_weight=5,
                subsample=0.80, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=5.0, max_bin=256,
                tree_method='hist', device=XGB_DEV, enable_categorical=True, max_cat_to_onehot=4,
                random_state=1760 + k*10 + fold, n_jobs=-1, early_stopping_rounds=55, eval_metric='mlogloss'
            )
            xk.fit(Xc, yc, sample_weight=wc, eval_set=[(X_tr.iloc[va_k], y_va_k)], verbose=False)
            oof_k[va_i] = 0.52 * p_va_l + 0.48 * xk.predict_proba(X_tr.iloc[va_i])
            pt_k       += (0.52 * p_te_l + 0.48 * xk.predict_proba(X_te)) / 5.0
            del xk; gc.collect()

        # Calibrate conditional specialist strictly out-of-fold inside cluster k before Bayes merge!
        oof_k_cal = np.zeros_like(oof_k); pt_k_cal = np.zeros_like(pt_k)
        for tr_i, va_i in splits:
            tr_k = tr_i[y_cl[tr_i] == k]
            y_tr_k = np.array([loc_map[ci] for ci in y[tr_k]], dtype=np.int64)
            tk, bk = fit_temp_bias(oof_k[tr_k], y_tr_k)
            oof_k_cal[va_i] = apply_temp_bias(oof_k[va_i], tk, bk)
            pt_k_cal       += apply_temp_bias(pt_k, tk, bk) / 5.0

        m_k_all = (y_cl == k)
        y_loc_all = np.array([loc_map[ci] for ci in y[m_k_all]], dtype=np.int64)
        print(f"  [Cluster {k} Specialist ({K_loc} cls)] Within-Cluster Macro-F1={fast_macro_f1(y_loc_all, oof_k[m_k_all].argmax(1), K_loc):.5f}")

        for j, ci in enumerate(idxs_k):
            oof_v17_hier[:, ci] = oof_router[:, k] * oof_k_cal[:, j]
            pt_v17_hier[:, ci]  = pt_router[:, k]  * pt_k_cal[:, j]

    oof_v17_hier = norm_p(oof_v17_hier)
    pt_v17_hier  = norm_p(pt_v17_hier)
    np.savez(ck_hier, oof=oof_v17_hier, pt=pt_v17_hier)
    print(f"[2. v17 3-Cluster Hierarchical Specialist] OOF={fast_macro_f1(y, oof_v17_hier.argmax(1), n_cls):.5f} | NLL={log_loss(y, oof_v17_hier):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 5. FAMILY 3: TOP-185 GAIN-SELECTED v17 BoB EXTRATREES (FIXES v16 ET DILUTION!)
# ==============================================================================
ck_et = os.path.join(CACHE, 'v17_ckpt_bob_et185.npz')
if os.path.exists(ck_et):
    d = np.load(ck_et); oof_v17_et, pt_v17_et = d['oof'], d['pt']
    print(f"[3. v17 Top-185 BoB ET (RESUMED)] OOF={fast_macro_f1(y, oof_v17_et.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v17_et)):.5f}")
else:
    t0 = time.time()
    top185_cols = list(pd.Series(gain_imp, index=X_tr.columns).sort_values(ascending=False).head(185).index)
    oof_v17_et = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v17_et  = np.zeros((len(X_te), n_cls), dtype=np.float64)

    def prep_et(df_tr_in, df_va_in, df_te_in):
        def _arr(d):
            a = np.empty((len(d), d.shape[1]), dtype=np.float32)
            for j, col in enumerate(d.columns):
                a[:, j] = d[col].cat.codes.to_numpy(dtype=np.float32) if str(d[col].dtype) == 'category' else d[col].to_numpy(dtype=np.float32, na_value=np.nan)
            return a
        Atr, Ava, Ate = _arr(df_tr_in), _arr(df_va_in), _arr(df_te_in)
        med = np.nanmedian(Atr, axis=0); med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
        return np.where(np.isnan(Atr), med, Atr), np.where(np.isnan(Ava), med, Ava), np.where(np.isnan(Ate), med, Ate)

    for fold, (tr_i, va_i) in enumerate(splits):
        Xc = pd.concat([X_tr.iloc[tr_i][top185_cols], X_bob_sel[top185_cols]], axis=0)
        yc = np.concatenate([y[tr_i], bob_y])
        wc = np.concatenate([w_base[tr_i], w_bob_fin])
        Atr, Ava, Ate = prep_et(Xc, X_tr.iloc[va_i][top185_cols], X_te[top185_cols])
        et = ExtraTreesClassifier(n_estimators=480, max_depth=28, min_samples_leaf=2, max_features=0.22,
                                  random_state=1780 + fold, n_jobs=-1)
        et.fit(Atr, yc, sample_weight=wc)
        oof_v17_et[va_i] = et.predict_proba(Ava)
        pt_v17_et       += et.predict_proba(Ate) / 5.0
        del et, Atr, Ava, Ate; gc.collect()
    np.savez(ck_et, oof=oof_v17_et, pt=pt_v17_et)
    print(f"[3. v17 Top-185 BoB ExtraTrees] OOF={fast_macro_f1(y, oof_v17_et.argmax(1), n_cls):.5f} (vs v16 0.35609) | NLL={log_loss(y, norm_p(oof_v17_et)):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 6. FAMILY 4: v17 BoB XGBOOST 3.2 CUDA (D6 + D8 ON ALL ~373 FEATURES!)
# ==============================================================================
ck_xgb = os.path.join(CACHE, 'v17_ckpt_bob_xgb.npz')
if os.path.exists(ck_xgb):
    d = np.load(ck_xgb); oof_v17_xgb, pt_v17_xgb = d['oof'], d['pt']
    print(f"[4. v17 BoB XGBoost (RESUMED)] OOF={fast_macro_f1(y, oof_v17_xgb.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v17_xgb)):.5f}")
else:
    t0 = time.time()
    oof_v17_xgb = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v17_xgb  = np.zeros((len(X_te), n_cls), dtype=np.float64)
    for cfg in [
        dict(max_depth=6, mcw=5, cs=0.45, lr=0.038, l2=5.5, seed=1790),
        dict(max_depth=8, mcw=8, cs=0.38, lr=0.034, l2=8.5, seed=1795),
    ]:
        t_c = time.time()
        oc = np.zeros_like(oof_v17_xgb); pc = np.zeros_like(pt_v17_xgb)
        for fold, (tr_i, va_i) in enumerate(splits):
            Xc = pd.concat([X_tr.iloc[tr_i], X_bob_sel], axis=0)
            yc = np.concatenate([y[tr_i], bob_y])
            wc = np.concatenate([w_base[tr_i], w_bob_fin])
            xm = xgb.XGBClassifier(
                n_estimators=1800, learning_rate=cfg['lr'], max_depth=cfg['max_depth'],
                min_child_weight=cfg['mcw'], subsample=0.80, colsample_bytree=cfg['cs'],
                reg_alpha=1.2, reg_lambda=cfg['l2'], max_bin=256,
                tree_method='hist', device=XGB_DEV, enable_categorical=True,
                max_cat_to_onehot=4, max_cat_threshold=32,
                random_state=cfg['seed'] + fold, n_jobs=-1, early_stopping_rounds=55, eval_metric='mlogloss'
            )
            xm.fit(Xc, yc, sample_weight=wc, eval_set=[(X_tr.iloc[va_i], y[va_i])], verbose=False)
            oc[va_i] = xm.predict_proba(X_tr.iloc[va_i])
            pc      += xm.predict_proba(X_te) / 5.0
            del xm; gc.collect()
        print(f"  [v17 BoB XGB {XGB_DEV} D={cfg['max_depth']}] OOF={fast_macro_f1(y, oc.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oc)):.5f} | {time.time()-t_c:.1f}s")
        oof_v17_xgb += oc / 2.0; pt_v17_xgb += pc / 2.0
    np.savez(ck_xgb, oof=oof_v17_xgb, pt=pt_v17_xgb)
    print(f"[4. v17 BoB XGBoost ({XGB_DEV})] OOF={fast_macro_f1(y, oof_v17_xgb.argmax(1), n_cls):.5f} (vs v16 0.36314) | NLL={log_loss(y, norm_p(oof_v17_xgb)):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 7. FAMILY 5: v17 373-FEATURE GPU PLR-TabM (DISTILLED FROM 0.3911 v16 TEACHER!)
# ==============================================================================
ck_tabm = os.path.join(CACHE, 'v17_ckpt_plr_tabm.npz')
if os.path.exists(ck_tabm):
    d = np.load(ck_tabm); oof_v17_tabm, pt_v17_tabm = d['oof'], d['pt']
    print(f"[5. v17 373-Feat PLR-TabM (RESUMED)] OOF={fast_macro_f1(y, oof_v17_tabm.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v17_tabm)):.5f}")
else:
    t0 = time.time()
    # Select soft-distillation BoB pool directly from 0.3911 v16 Saerens teacher!
    P_t16 = norm_p(v16f['P_bob_te'])
    top1_t = P_t16.argmax(1); maxp_t = P_t16.max(1)
    sel_kd = []
    for c in range(n_cls):
        ic = np.where(top1_t == c)[0]
        if len(ic) == 0: sel_kd.append(np.argsort(-P_t16[:, c])[:35])
        else:
            cf = ic[maxp_t[ic] >= 0.42]
            sel_kd.append(cf[np.argsort(-maxp_t[cf])[:520]] if len(cf) >= 40 else ic[np.argsort(-maxp_t[ic])[:min(len(ic), 45)]])
    kd_idx = np.unique(np.concatenate(sel_kd))
    P_kd_sel = P_t16[kd_idx].astype(np.float32)
    W_kd_sel = np.clip(maxp_t[kd_idx], 0.35, 0.85).astype(np.float32)

    cat_tr_l, cat_te_l, cat_cards = [], [], []
    for c in cat_cols:
        c_tr = X_tr[c].cat.codes.to_numpy(dtype=np.int64) + 1
        c_te = X_te[c].cat.codes.to_numpy(dtype=np.int64) + 1
        cat_tr_l.append(c_tr); cat_te_l.append(c_te); cat_cards.append(int(max(c_tr.max(), c_te.max())) + 1)
    X_cat_tr = np.column_stack(cat_tr_l); X_cat_te = np.column_stack(cat_te_l)
    X_num_tr = X_tr[num_cols].to_numpy(dtype=np.float32)
    X_num_te = X_te[num_cols].to_numpy(dtype=np.float32)

    def fit_robust_arcsinh(Xtr, Xva, Xte):
        nr = np.isnan(Xtr).mean(axis=0)
        nc = np.where((nr > 0.005) & (nr < 0.995))[0]
        med = np.nanmedian(Xtr, axis=0); med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
        iqr = np.nanpercentile(Xtr, 75, axis=0) - np.nanpercentile(Xtr, 25, axis=0)
        iqr = np.where(np.isnan(iqr), 0.0, iqr).astype(np.float32)
        sd  = np.nanstd(Xtr, axis=0); sd = np.where(np.isnan(sd), 0.0, sd).astype(np.float32)
        sc  = np.where(iqr > 1e-6, iqr / 1.349, np.where(sd > 1e-6, sd, 1.0)).astype(np.float32)
        def _xf(X):
            fl = np.isnan(X[:, nc]).astype(np.float32) if len(nc) > 0 else np.empty((len(X), 0), dtype=np.float32)
            Xf = np.where(np.isnan(X), med[None, :], X)
            Z  = np.clip(np.nan_to_num(np.arcsinh((Xf - med[None, :]) / sc[None, :]), nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0).astype(np.float32)
            return np.hstack([Z, fl]).astype(np.float32) if fl.shape[1] > 0 else Z
        return _xf(Xtr), _xf(Xva), _xf(Xte)

    class PeriodicEmbeddings(nn.Module):
        def __init__(self, n_f, n_fr=8, sigma=0.20, d_o=4):
            super().__init__()
            self.freqs = nn.Parameter(torch.randn(n_f, n_fr) * sigma)
            self.proj  = nn.Parameter(torch.randn(n_f, 2 * n_fr, d_o) * (1.0 / np.sqrt(2 * n_fr)))
            self.bias  = nn.Parameter(torch.zeros(n_f, d_o))
        def forward(self, x):
            ang = 2.0 * np.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
            sc  = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
            return F.silu(torch.einsum('bfm,fmd->bfd', sc, self.proj) + self.bias.unsqueeze(0)).flatten(1)

    class TabMLinear(nn.Module):
        def __init__(self, in_d, out_d, k=8):
            super().__init__()
            self.k = k; self.weight = nn.Parameter(torch.empty(out_d, in_d)); self.bias = nn.Parameter(torch.zeros(k, out_d))
            nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
            self.r = nn.Parameter(torch.ones(k, in_d) + torch.randn(k, in_d) * 0.10)
            self.s = nn.Parameter(torch.ones(k, out_d) + torch.randn(k, out_d) * 0.10)
        def forward(self, x):
            return F.linear(x * self.r.unsqueeze(0), self.weight) * self.s.unsqueeze(0) + self.bias.unsqueeze(0)

    class TabMBlock(nn.Module):
        def __init__(self, d, k=8, dp=0.25):
            super().__init__()
            self.norm = nn.LayerNorm(d); self.fc1 = TabMLinear(d, d, k); self.drop = nn.Dropout(dp); self.fc2 = TabMLinear(d, d, k)
        def forward(self, x):
            return x + self.drop(self.fc2(self.drop(F.silu(self.fc1(self.norm(x))))))

    class PLRTabM(nn.Module):
        def __init__(self, n_num, c_cards, n_c=18, k=8, d_h=384):
            super().__init__()
            self.k = k; self.plr = PeriodicEmbeddings(n_num, 8, 0.20, 4)
            self.embs = nn.ModuleList([nn.Embedding(cd + 1, min(20, max(4, int(round(cd**0.5))*2))) for cd in c_cards])
            in_t = n_num + n_num * 4 + sum(e.embedding_dim for e in self.embs)
            self.in_drop = nn.Dropout(0.18); self.in_proj = TabMLinear(in_t, d_h, k)
            self.blocks  = nn.Sequential(TabMBlock(d_h, k, 0.26), TabMBlock(d_h, k, 0.26), TabMBlock(d_h, k, 0.22))
            self.out_norm = nn.LayerNorm(d_h); self.head = TabMLinear(d_h, n_c, k)
        def forward(self, xn, xc):
            cv = torch.cat([emb(xc[:, i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.embs)], dim=-1)
            x  = self.in_drop(torch.cat([xn, self.plr(xn), cv], dim=-1)).unsqueeze(1).expand(-1, self.k, -1)
            return self.head(self.out_norm(self.blocks(F.silu(self.in_proj(x)))))

    cls_w_nn = (cls_w ** 0.52); cls_w_nn = (cls_w_nn / cls_w_nn.mean()).astype(np.float32)
    cls_w_t  = torch.from_numpy(cls_w_nn).to(DEVICE)
    sw_nn    = (clean_w * w_dom).astype(np.float32)

    oof_v17_tabm = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v17_tabm  = np.zeros((len(X_te), n_cls), dtype=np.float64)
    SEEDS_M = [1711, 2028]; EPOCHS = 30; BS_S = 256; BS_B = 128; KH = 8

    for fold, (tr_i, va_i) in enumerate(splits):
        t_f = time.time()
        Ztr, Zva, Zte = fit_robust_arcsinh(X_num_tr[tr_i], X_num_tr[va_i], X_num_te)
        Ztr_g = torch.from_numpy(Ztr).to(DEVICE); Ctr_g = torch.from_numpy(X_cat_tr[tr_i]).to(DEVICE)
        ytr_g = torch.from_numpy(y[tr_i]).to(DEVICE); wtr_g = torch.from_numpy(sw_nn[tr_i]).to(DEVICE)
        Zva_g = torch.from_numpy(Zva).to(DEVICE); Cva_g = torch.from_numpy(X_cat_tr[va_i]).to(DEVICE)
        Zte_g = torch.from_numpy(Zte).to(DEVICE); Cte_g = torch.from_numpy(X_cat_te).to(DEVICE)
        Zbb_g = Zte_g[kd_idx]; Cbb_g = Cte_g[kd_idx]
        Pbb_g = torch.from_numpy(P_kd_sel).to(DEVICE); Wbb_g = torch.from_numpy(W_kd_sel).to(DEVICE)
        yva_np = y[va_i]
        va_acc = np.zeros((len(va_i), n_cls)); te_acc = np.zeros((len(X_te), n_cls))

        for seed in SEEDS_M:
            torch.manual_seed(seed + fold); torch.cuda.manual_seed_all(seed + fold)
            model  = PLRTabM(Ztr.shape[1], cat_cards, n_cls, KH, 384).to(DEVICE)
            opt    = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2.8e-2)
            scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
            n_tr = len(tr_i); n_kd = len(kd_idx)
            s_ep = int(np.ceil(n_tr / BS_S)); tot_s = EPOCHS * s_ep; warm = 3 * s_ep
            sc_ = 0; top2 = []

            for ep in range(EPOCHS):
                model.train()
                p_tr = torch.randperm(n_tr, device=DEVICE); p_kd = torch.randperm(n_kd, device=DEVICE); bp = 0
                for st in range(0, n_tr, BS_S):
                    sc_ += 1
                    lr_n = 1.8e-3 * (sc_ / max(warm, 1)) if sc_ <= warm else 3e-5 + 0.5 * (1.8e-3 - 3e-5) * (1.0 + np.cos(np.pi * (sc_ - warm) / max(tot_s - warm, 1)))
                    for pg in opt.param_groups: pg['lr'] = lr_n
                    is_ = p_tr[st:st+BS_S]
                    xn = Ztr_g[is_] + torch.randn_like(Ztr_g[is_]) * 0.03; xc = Ctr_g[is_]
                    yb = ytr_g[is_]; wb = wtr_g[is_]
                    if bp + BS_B > n_kd: p_kd = torch.randperm(n_kd, device=DEVICE); bp = 0
                    ib_ = p_kd[bp:bp+BS_B]; bp += BS_B
                    xbn = Zbb_g[ib_] + torch.randn_like(Zbb_g[ib_]) * 0.02; xbc = Cbb_g[ib_]
                    pbs = Pbb_g[ib_]; wbs = Wbb_g[ib_]

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast('cuda', enabled=USE_AMP):
                        lgs = model(xn, xc); lgb_ = model(xbn, xbc)
                    lgs_f, lgb_f = lgs.float(), lgb_.float(); Bn = lgs_f.shape[0]
                    lk = F.cross_entropy(lgs_f.reshape(Bn*KH, n_cls), yb.unsqueeze(1).expand(Bn, KH).reshape(Bn*KH),
                                         weight=cls_w_t, label_smoothing=0.04, reduction='none').reshape(Bn, KH).mean(dim=1)
                    T_kd = 1.5
                    pt_ = torch.softmax(torch.log(pbs.clamp(min=1e-7)) / T_kd, dim=-1).unsqueeze(1).expand(-1, KH, -1)
                    klk = F.kl_div(F.log_softmax(lgb_f / T_kd, dim=-1), pt_, reduction='none').sum(dim=-1).mean(dim=1)
                    loss = (lk * wb).mean() + 0.42 * (klk * wbs).mean() * (T_kd * T_kd)

                    scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    scaler.step(opt); scaler.update()

                if ep >= 8:
                    model.eval()
                    with torch.no_grad():
                        pv = np.zeros((len(va_i), n_cls))
                        for st in range(0, len(va_i), 512):
                            with torch.amp.autocast('cuda', enabled=USE_AMP): lg = model(Zva_g[st:st+512], Cva_g[st:st+512])
                            pv[st:st+512] = torch.softmax(lg.float(), dim=-1).mean(dim=1).cpu().numpy()
                    vf1 = fast_macro_f1(yva_np, pv.argmax(1), n_cls)
                    if len(top2) < 2 or vf1 > top2[-1][0]:
                        top2.append((vf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
                        top2.sort(key=lambda x: -x[0]); top2 = top2[:2]

            model.eval()
            with torch.no_grad():
                for _, sd in top2:
                    model.load_state_dict({k: v.to(DEVICE) for k, v in sd.items()})
                    for st in range(0, len(va_i), 512):
                        with torch.amp.autocast('cuda', enabled=USE_AMP): lg = model(Zva_g[st:st+512], Cva_g[st:st+512])
                        va_acc[st:st+512] += torch.softmax(lg.float(), dim=-1).mean(dim=1).cpu().numpy() / (len(SEEDS_M) * len(top2))
                    for st in range(0, len(X_te), 512):
                        with torch.amp.autocast('cuda', enabled=USE_AMP): lg = model(Zte_g[st:st+512], Cte_g[st:st+512])
                        te_acc[st:st+512] += torch.softmax(lg.float(), dim=-1).mean(dim=1).cpu().numpy() / (len(SEEDS_M) * len(top2))
            del model, opt, scaler, top2

        oof_v17_tabm[va_i] = va_acc; pt_v17_tabm += te_acc / 5.0
        print(f"  [v17 PLR-TabM Fold {fold+1}/5] F1={fast_macro_f1(yva_np, va_acc.argmax(1), n_cls):.5f} | NLL={log_loss(yva_np, norm_p(va_acc)):.5f} | {time.time()-t_f:.1f}s")
        del Ztr_g, Ctr_g, ytr_g, wtr_g, Zva_g, Cva_g, Zte_g, Cte_g, Zbb_g, Cbb_g, Pbb_g, Wbb_g
        if USE_AMP: torch.cuda.empty_cache()
        gc.collect()

    np.savez(ck_tabm, oof=oof_v17_tabm, pt=pt_v17_tabm)
    print(f"[5. v17 373-Feat PLR-TabM] OOF={fast_macro_f1(y, oof_v17_tabm.argmax(1), n_cls):.5f} (vs v15c 0.35595) | NLL={log_loss(y, norm_p(oof_v17_tabm)):.5f} | {(time.time()-t0)/60:.1f}m")

np.savez(os.path.join(CACHE, 'v17_models_oof_pt.npz'),
         oof_bob_lgb=oof_v17_lgb, pt_bob_lgb=pt_v17_lgb,
         oof_hier=oof_v17_hier,   pt_hier=pt_v17_hier,
         oof_bob_et=oof_v17_et,   pt_bob_et=pt_v17_et,
         oof_bob_xgb=oof_v17_xgb, pt_bob_xgb=pt_v17_xgb,
         oof_tabm=oof_v17_tabm,   pt_tabm=pt_v17_tabm)

# ==============================================================================
# 8. LOW-DOF GRAND SUPER-POOL (v17 + v16 + v14 + BOUNDED NEURAL BOOST!)
# ==============================================================================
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

# Curated 12-Model Grand Pool
p_names = [
    'v17_BoB_LGB', 'v17_Hier_Spec', 'v17_BoB_ET185', 'v17_BoB_XGB', 'v17_PLR_TabM',
    'v16_BoB_LGB', 'v16_BoB_XGB',   'v16_BoB_CB',    'v16_BoB_OvR',
    'v12_BoB_ET',  'v11_NN',        'v15a_Trans'
]
tr_all = [
    norm_p(oof_v17_lgb), norm_p(oof_v17_hier), norm_p(oof_v17_et), norm_p(oof_v17_xgb), norm_p(oof_v17_tabm),
    norm_p(v16m['oof_bob_lgb']), norm_p(v16m['oof_bob_xgb']), norm_p(v16m['oof_bob_cb']), norm_p(v16m['oof_ovr']),
    norm_p(v12m['oof_bob_et']),  norm_p(v11s['oof']),         norm_p(v15a['oof'])
]
te_all = [
    norm_p(pt_v17_lgb),  norm_p(pt_v17_hier),  norm_p(pt_v17_et),  norm_p(pt_v17_xgb),  norm_p(pt_v17_tabm),
    norm_p(v16m['pt_bob_lgb']),  norm_p(v16m['pt_bob_xgb']),  norm_p(v16m['pt_bob_cb']),  norm_p(v16m['pt_ovr']),
    norm_p(v12m['pt_bob_et']),   norm_p(v11s['pt']),          norm_p(v15a['pt'])
]

def pool_sub(idxs, label):
    str_ = [tr_all[i] for i in idxs]; ste_ = [te_all[i] for i in idxs]; snm_ = [p_names[i] for i in idxs]
    og = np.zeros_like(str_[0]); pg = np.zeros_like(ste_[0])
    ol = np.zeros_like(str_[0]); pl = np.zeros_like(ste_[0])
    wl_f = []
    for tr_i, va_i in splits:
        wg, bg = fit_geom_pool([P[tr_i] for P in str_], y[tr_i])
        og[va_i] = apply_geom_pool([P[va_i] for P in str_], wg, bg)
        pg      += apply_geom_pool(ste_, wg, bg) / 5.0
        ctr, cva, cte = [], [], []
        for Ptr, Pte in zip(str_, ste_):
            tm, bm = fit_temp_bias(Ptr[tr_i], y[tr_i])
            ctr.append(apply_temp_bias(Ptr[tr_i], tm, bm))
            cva.append(apply_temp_bias(Ptr[va_i], tm, bm))
            cte.append(apply_temp_bias(Pte,       tm, bm))
        wl = fit_linear_simplex(ctr, y[tr_i])
        wl_f.append(wl)
        ol[va_i] = sum(wl[m] * cva[m] for m in range(len(str_)))
        pl      += sum(wl[m] * cte[m] for m in range(len(str_))) / 5.0
    oh = norm_p(0.55 * og + 0.45 * ol); ph = norm_p(0.55 * pg + 0.45 * pl)
    print(f"  [{label:24s}] Lin w=", {nm: round(float(v), 3) for nm, v in zip(snm_, np.mean(wl_f, 0)) if v >= 0.01})
    return oh, ph

print("\n=== v17 GRAND LOW-DOF POOLING (COMPARED AGAINST 0.3911 v16!) ===")
Po_v17_only, Pt_v17_only = pool_sub([0, 1, 2, 3, 4], "Pure_v17_5Fam")
Po_v17_tree, Pt_v17_tree = pool_sub([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "v17_v16_v11NN_11Mod")
Po_v17_all,  Pt_v17_all  = pool_sub(list(range(12)), "v17_Full_12Mod_wTrans")

# Fold-calibrated v15a_Trans for bounded gentle injection (restores at_anchor & drifting_breakdown without BoB drift!)
oof_tr15_cal = np.zeros_like(Po_v17_only); pt_tr15_cal = np.zeros_like(Pt_v17_only)
for tr_i, va_i in splits:
    tm, bm = fit_temp_bias(v15a['oof'][tr_i], y[tr_i])
    oof_tr15_cal[va_i] = apply_temp_bias(v15a['oof'][va_i], tm, bm)
    pt_tr15_cal       += apply_temp_bias(v15a['pt'],        tm, bm) / 5.0

Po_v16_win, Pt_v16_win = norm_p(v16f['P_as_oof']), norm_p(v16f['P_as_te'])

S10_PATH = find_csv('submission_10_c.csv')
s10_raw  = pd.read_csv(S10_PATH); orig_id_order = s10_raw['id'].values
s10_idx  = s10_raw.set_index('id')['label'].reindex(X_te.index).map(cls_to_i).values.astype(np.int64)
s7_fp    = find_csv('submission_07_c.csv')
s7_idx   = pd.read_csv(s7_fp).set_index('id')['label'].reindex(X_te.index).map(cls_to_i).values.astype(np.int64) if s7_fp else None
v16p_fp  = find_csv('submission_v16_PRO3_11pct_PHYS.csv')
v16p_idx = pd.read_csv(v16p_fp).set_index('id')['label'].reindex(X_te.index).map(cls_to_i).values.astype(np.int64) if v16p_fp else None

cands = []
def eval_c(name, Po, Pt):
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
    ag16 = f" | BoB_v16={(Pt.argmax(1)==v16p_idx).mean()*100:.1f}%" if v16p_idx is not None else ""
    print(f"  [{name:28s}] NLL={nll_v:.5f} | Nested Spatial-CV={best_cal:.5f} (sh={best_sh:.2f}){ag16}")
    cands.append((name, best_cal, nll_v, Po, Pt, best_pr, best_m))

eval_c("v16_Anchor_03911LB",          Po_v16_win,  Pt_v16_win)
eval_c("Pure_v17_5Fam",               Po_v17_only, Pt_v17_only)
eval_c("v17_v16_v11NN_11Mod",         Po_v17_tree, Pt_v17_tree)
eval_c("v17_Full_12Mod_wTrans",       Po_v17_all,  Pt_v17_all)
# Bounded Trans Injection (12% capped v15a_Trans -> restores drifting_breakdown & at_anchor safely!)
eval_c("v17_11Mod_Plus12pctTrans",    norm_p(0.88 * Po_v17_tree + 0.12 * oof_tr15_cal),
                                      norm_p(0.88 * Pt_v17_tree + 0.12 * pt_tr15_cal))
eval_c("Grand_55v17_35v16_10Trans",   norm_p(0.55 * Po_v17_tree + 0.35 * Po_v16_win + 0.10 * oof_tr15_cal),
                                      norm_p(0.55 * Pt_v17_tree + 0.35 * Pt_v16_win + 0.10 * pt_tr15_cal))
eval_c("Grand_65v17_35v16",           norm_p(0.65 * Po_v17_tree + 0.35 * Po_v16_win),
                                      norm_p(0.65 * Pt_v17_tree + 0.35 * Pt_v16_win))

v17_cands = [c for c in cands if c[0] != "v16_Anchor_03911LB"]
win_name, win_cv, win_nll, P_as_oof, P_as_te, oof_win_pr, win_mults = max(v17_cands, key=lambda x: (round(x[1], 5), -x[2]))
print(f"\n>>> v17 GRAND WINNER: {win_name} | Honest Spatial-CV={win_cv:.5f} (vs v16 0.38230: {win_cv-cands[0][1]:+.5f}) | NLL={win_nll:.5f}")
print("\n=== v17 WINNER PER-CLASS SPATIAL-CV F1 ===")
print(classification_report(y, oof_win_pr, target_names=classes, digits=4))

# ==============================================================================
# 9. SAERENS EM + SURGICAL PRO v4 (TIGHTER unlicensed_fishing & going_dark + SMART PHYS)
# ==============================================================================
P_bob_te = saerens_prior_align(P_as_te, fleet_adj_priors, damp=0.72, clip_ratio=(0.35, 2.50))
Q_te_bob = norm_p(P_bob_te * win_mults)
pt_ovr_bin = v16m['pt_ovr_bin']
np.savez(os.path.join(CACHE, 'v17_master_final_oof_pt.npz'),
         P_as_oof=P_as_oof, P_as_te=P_as_te, P_bob_te=P_bob_te, mults=win_mults, Q_te_bob=Q_te_bob)

fleet_exp_15k = fleet_adj_priors * len(X_te)
dim_j_te = F16_te['v16_dim_jump_max'].to_numpy(dtype=np.float32)
t80_te   = F16_te['v16_T_far80_sum'].to_numpy(dtype=np.float32)
id_i     = cls_to_i['identity_swap']
gps_i    = cls_to_i['gps_spoofing']

s10_counts = np.bincount(s10_idx, minlength=n_cls).astype(np.float64)
bloat      = s10_counts / np.maximum(fleet_exp_15k, 1.0)
row_ar     = np.arange(len(s10_idx))
Q_friend   = np.zeros_like(Q_te_bob)
Q_friend[row_ar, s10_idx] = 1.0

def surgical_pro_v4(base_beta):
    dest_mult = np.ones(n_cls, dtype=np.float64)
    dest_mult[cls_to_i['going_dark']]         = 0.62  # keep shrinking bloated going_dark
    dest_mult[cls_to_i['unlicensed_fishing']] = 0.72  # curb FP dump into 22%-P unlicensed (was 552 in v16 -> ~505!)
    dest_mult[cls_to_i['longlining']]         = 0.86
    dest_mult[cls_to_i['research_survey']]    = 0.86
    dest_mult[cls_to_i['tanker_transit']]     = 0.96
    dest_mult[cls_to_i['trawling']]           = 1.12
    dest_mult[cls_to_i['mpa_fishing']]        = 1.10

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
        ('identity_swap', 0.16, 0.35, 26),
        ('gps_spoofing',  0.25, 0.45, 50),
        ('fuel_transfer', 0.28, 0.45, 55),
        ('mpa_fishing',   0.26, 0.40, 150),
    ]:
        ci = cls_to_i[cname]
        elig = np.where((pure_top1 == ci) & (cand != ci) &
                        ((P_bob_te[:, ci] >= p_floor) | (pt_ovr_bin[:, ci] >= ovr_floor)))[0]
        if len(elig) > 0:
            rk = 0.65 * P_bob_te[elig, ci] + 0.35 * pt_ovr_bin[elig, ci]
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

    # Hard-physics AFTER guard: dim_jump>10m OR (dim_jump>2m & high posterior) -> identity_swap; T_far80>0 -> gps_spoofing
    cand[(dim_j_te > 10.0) | ((dim_j_te > 2.0) & (P_bob_te[:, id_i] >= 0.45))] = id_i
    cand[t80_te > 0.0] = gps_i
    return cand

def cal_b4(target_ovr):
    best_b, best_d = 0.06, 999.0
    for b in np.linspace(0.01, 0.25, 97):
        cb = surgical_pro_v4(b)
        d = abs((cb != s10_idx).mean() - target_ovr)
        if d < best_d: best_d, best_b = d, b
    return best_b

b11 = cal_b4(0.112); b13 = cal_b4(0.132); b15 = cal_b4(0.152)
p11 = surgical_pro_v4(b11); p13 = surgical_pro_v4(b13); p15 = surgical_pro_v4(b15)

print("\n=== v17 MASTER SURGICAL PRO v4 SAFETY AUDIT ===")
for arr, fname in [
    (p11, 'submission_v17_PRO4_11pct.csv'),
    (p13, 'submission_v17_PRO4_13pct.csv'),
    (p15, 'submission_v17_PRO4_15pct.csv'),
]:
    s   = pd.Series(np.array(classes)[arr], index=X_te.index).reindex(orig_id_order)
    out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
    assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
    out.to_csv(os.path.join(DATA, fname), index=False)
    v16_s = f" | vs v16_03911={(arr==v16p_idx).mean()*100:.2f}% ({(arr!=v16p_idx).sum()} diff)" if v16p_idx is not None else ""
    print(f"  {fname:32s}: vs s10={(arr==s10_idx).mean()*100:.2f}% ({(arr!=s10_idx).sum():4d} ovr){v16_s}")

audit = pd.DataFrame({
    'fleet_exp': fleet_exp_15k.round(0).astype(int),
    's10_03826': s10_counts.astype(int),
    'v16_03911': np.bincount(v16p_idx, minlength=n_cls) if v16p_idx is not None else 0,
    'v17_11%':   np.bincount(p11, minlength=n_cls),
    'v17_13%':   np.bincount(p13, minlength=n_cls),
    'v17_15%':   np.bincount(p15, minlength=n_cls),
}, index=classes)
print("\n=== v17 MASTER CLASS DISTRIBUTION AUDIT ===")
print(audit.to_string())

if v16p_idx is not None:
    dm = p13 != v16p_idx
    print(f"\n=== TOP 15 FLIPS (v16_03911 -> v17_13%) [total={dm.sum()}] ===")
    print(pd.DataFrame({'v16_03911': np.array(classes)[v16p_idx[dm]], 'v17_13%': np.array(classes)[p13[dm]]}).value_counts().head(15).to_string())

print(f"\n>>> v17 MASTER GRAND-ENSEMBLE COMPLETE! Total runtime: {(time.time()-T_START)/60:.1f} min")
