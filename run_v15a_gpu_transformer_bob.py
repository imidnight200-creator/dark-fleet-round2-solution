r"""
Dark Fleet Round 2 - v15a GPU MULTI-SCALE DILATED CONV1D + TRANSFORMER + GATED TABULAR RESNET
Upgrades over v11_NN (0.36574):
  1. Uses ALL 270 v12 features (sequence motifs, 2-hop partner graph, within-fold owner TE, relational/licence interactions)
  2. Multi-Scale Dilated Conv1D (d=1,2,4,8) + 2-Layer Pre-LN Transformer + FP32-safe AttentiveStatsPool (mean+std+max)
  3. Random AIS Ping-Dropout Augmentation (0-28% step masking) -> directly neutralizes Bay of Bengal 30% AIS dropout shift!
  4. Saerens-Aligned Soft-Target KL-Distillation on Bay of Bengal ships + 3x TTA + Top-2 Checkpoint Ensemble
  5. Saves 270-feature parquets & meta cache so v15b (CatBoost GPU + XGBoost GPU + 18-Class OvR) loads in <2 seconds!

Runtime: ~12-16 min on RTX 4050 Laptop GPU (2 Seeds x 5 Folds)
"""
import os, gc, time, copy, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import log_loss

warnings.filterwarnings('ignore')
T_START = time.time()

DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")
os.makedirs(CACHE, exist_ok=True)

DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = (DEVICE.type == 'cuda')
if USE_AMP:
    torch.backends.cudnn.benchmark = True
print(f"[v15a Hardware] Device={DEVICE} | AMP={USE_AMP} | GPU={torch.cuda.get_device_name(0) if USE_AMP else 'CPU'}")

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

def extract_seq_motifs_from_arrays(X_s, M_s, ref_index):
    X = X_s.astype(np.float32)
    M = (M_s > 0.5)
    cnt     = M.sum(axis=1).astype(np.float32)
    denom   = np.maximum(cnt, 1.0)
    has_seq = (cnt > 0.5).astype(np.float32)

    def m_mean(ch): return (np.where(M, X[:, ch, :], 0.0).sum(axis=1) / denom) * has_seq
    def m_max(ch):  return np.where(cnt > 0, np.where(M, X[:, ch, :], -1e9).max(axis=1), 0.0)
    def m_min(ch):  return np.where(cnt > 0, np.where(M, X[:, ch, :], 1e9).min(axis=1), 0.0)
    def m_frac(cond): return ((M & cond).sum(axis=1).astype(np.float32) / denom) * has_seq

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
    return out

# ==============================================================================
# 1. LOAD CACHED 18-CH SEQUENCES + BUILD/CACHE EXACT 270-FEATURE TABULAR SET
# ==============================================================================
has_un   = os.path.exists(os.path.join(CACHE, 'unlabelled_kin.parquet'))
X_tr_kin = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet'))
X_te_kin = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet'))
X_un_kin = pd.read_parquet(os.path.join(CACHE, 'unlabelled_kin.parquet')) if has_un else None

seq_tr_d = np.load(os.path.join(CACHE, 'train_v11_seq160_18ch.npz'))
seq_te_d = np.load(os.path.join(CACHE, 'test_v11_seq160_18ch.npz'))
X_seq_tr, M_seq_tr = seq_tr_d['X_seq'], seq_tr_d['M_seq']
X_seq_te, M_seq_te = seq_te_d['X_seq'], seq_te_d['M_seq']
assert len(X_seq_tr) == len(X_tr_kin) and len(X_seq_te) == len(X_te_kin)

tab_tr_fp = os.path.join(CACHE, 'v15_tab270_tr.parquet')
tab_te_fp = os.path.join(CACHE, 'v15_tab270_te.parquet')
tab_un_fp = os.path.join(CACHE, 'v15_tab270_un.parquet')
meta_fp   = os.path.join(CACHE, 'v15_meta.npz')
cat_cols  = ['v_vessel_type', 'v_flag', 'partner_vtype']

labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
classes   = sorted(labels_df['label'].unique())
cls_to_i  = {c: i for i, c in enumerate(classes)}
n_cls     = len(classes)

if os.path.exists(tab_tr_fp) and os.path.exists(tab_te_fp) and os.path.exists(meta_fp):
    X_tr_s2 = pd.read_parquet(tab_tr_fp)
    X_te_s2 = pd.read_parquet(tab_te_fp)
    meta_d  = np.load(meta_fp)
    y = meta_d['y']; spatial_groups = meta_d['spatial_groups']
    clean_w = meta_d['clean_w']; w_dom = meta_d['w_dom']
    fleet_adj_priors = meta_d['fleet_adj_priors']; train_priors = meta_d['train_priors']
    print(f"[Loaded Cached v15 Tab270] Train {X_tr_s2.shape} | Test {X_te_s2.shape}")
else:
    t_b = time.time()
    geo_tr  = pd.read_parquet(os.path.join(CACHE, 'train_geo.parquet'))
    dkin_tr = pd.read_parquet(os.path.join(CACHE, 'train_v6_dkin.parquet'))
    dkin_te = pd.read_parquet(os.path.join(CACHE, 'test_v6_dkin.parquet'))
    dkin_un = load_opt('unlabelled_v6_dkin.parquet', X_un_kin.index) if has_un else None
    pg_tr   = pd.read_parquet(os.path.join(CACHE, 'train_v6_pgraph.parquet'))
    pg_bob  = pd.read_parquet(os.path.join(CACHE, 'bob_v6_pgraph.parquet'))

    sq_tr = extract_seq_motifs_from_arrays(X_seq_tr, M_seq_tr, X_tr_kin.index)
    sq_te = extract_seq_motifs_from_arrays(X_seq_te, M_seq_te, X_te_kin.index)
    sq_un = None
    if has_un:
        un_seq_fp = os.path.join(CACHE, 'unlabelled_v11_seq160_18ch.npz')
        if os.path.exists(un_seq_fp):
            ud = np.load(un_seq_fp)
            sq_un = extract_seq_motifs_from_arrays(ud['X_seq'], ud['M_seq'], X_un_kin.index)
            del ud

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

    pg_num_cols = ['pg_best_cnt', 'pg_min_dist', 'pg_rel_sog', 'pg_rel_cog', 'pg_slow_bins', 'pg_tow_bins']
    DROP_CADENCE_COLS = ['n_pings', 'dt_hr_mean', 'dt_hr_std', 'dt_hr_max',
                         'uturn_cnt', 'spd_switch_cnt', 'total_abs_turn', 'net_signed_turn']

    def build_tab(kin, sq, rdv_f, rules_f, prdv_f, dec_f, swp_f, dkin, spf, v8p, r30, v10x, pg, rules_cols=None, dec_cols=None):
        idx = kin.index; df = kin.copy()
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
        df['is_fishing_vtype']       = vt_low.str.contains('fish|trawl|sein|long').astype(np.float32)
        df['fishing_vtype_no_lic']   = df['is_fishing_vtype'] * (1.0 - df['v_has_lic_any'])
        df['nonfishing_vtype_w_lic'] = (1.0 - df['is_fishing_vtype']) * df['v_has_lic_any']
        df['is_tanker_vtype']        = vt_low.str.contains('tanker|oil|chem|lng|lpg').astype(np.float32)
        df['is_research_vtype']      = vt_low.str.contains('research|survey|sci|ocean').astype(np.float32)
        df['is_tug_supply_vtype']    = vt_low.str.contains('tug|supply|offshore|salvage|pilot').astype(np.float32)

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
        if 'swap_pair_cnt' in df.columns: df['has_swap_pair'] = (df['swap_pair_cnt'] > 0).astype(np.float32)
        if 'rdv_slow_cnt' in df.columns and 'rdv_cnt_2km' in df.columns: df['rdv_slow_ratio'] = df['rdv_slow_cnt'] / np.maximum(df['rdv_cnt_2km'], 1.0)
        if 'partner_max_nuc' in df.columns and 'partner_max_drf' in df.columns: df['rescue_signal'] = (df['rdv_cnt_2km'] > 0).astype(np.float32) * (df['partner_max_nuc'] + df['partner_max_drf'])
        if 'draught_shift_h2_h1' in df.columns: df['draught_abs_shift'] = np.abs(df['draught_shift_h2_h1'])
        if 'fish_spd_frac' in df.columns and 'nav_7_frac' in df.columns:
            df['fish_activity'] = df['fish_spd_frac'] + df['nav_7_frac']
            if 'lic_valid_frac' in df.columns: df['unlic_fish_score'] = df['fish_activity'] * (1.0 - df['lic_valid_frac'])
            if 'lic_valid_fish_frac' in df.columns: df['unlic_fish_ping_score'] = df['fish_activity'] * (1.0 - df['lic_valid_fish_frac'].fillna(0.0))
            if 'mpa_frac' in df.columns: df['mpa_fish_score'] = df['fish_activity'] * df['mpa_frac']
            if 'd_mpa_min' in df.columns: df['mpa_prox_fish'] = df['fish_activity'] / np.maximum(df['d_mpa_min'], 1.0)
        if 'reg_n_changes' in df.columns: df['sanctions_score'] = df['reg_n_changes'] * (1.5 - df['v_has_imo'].fillna(1.0))
        if 'survey_axis_R' in df.columns and 'straightness' in df.columns: df['survey_vs_straight'] = df['survey_axis_R'] - df['straightness']
        if 'r30_dark_excess_hr' in df.columns and 'shore_mean' in df.columns: df['dark_offshore_score'] = df['r30_dark_excess_hr'] * np.log1p(np.maximum(df['shore_mean'], 0.0))
        if 'slow_frac' in df.columns and 'port_dist_min' in df.columns: df['anchor_port_ratio'] = df['slow_frac'] / np.maximum(df['port_dist_min'], 0.5)
        return df.drop(columns=[c for c in DROP_CADENCE_COLS if c in df.columns])

    rules_cols = pd.read_parquet(os.path.join(CACHE, 'test_v2_rules.parquet')).columns if os.path.exists(os.path.join(CACHE, 'test_v2_rules.parquet')) else None
    dec_cols   = pd.read_parquet(os.path.join(CACHE, 'test_v3_decept.parquet')).columns if os.path.exists(os.path.join(CACHE, 'test_v3_decept.parquet')) else None

    X_tr = build_tab(X_tr_kin, sq_tr, 'train_rdv.parquet', 'train_v2_rules.parquet', 'train_v2_prdv.parquet', 'train_v3_decept.parquet', 'train_v3_swap_pstate.parquet', dkin_tr, v7_tr, v8p_tr, r30_tr, v10x_tr, pg_tr)
    X_te = build_tab(X_te_kin, sq_te, 'bob_rdv.parquet',   'test_v2_rules.parquet',  'bob_v2_prdv.parquet',   'test_v3_decept.parquet',  'bob_v3_swap_pstate.parquet',   dkin_te, v7_te, v8p_te, r30_te, v10x_te, pg_bob)
    X_un = build_tab(X_un_kin, sq_un, 'bob_rdv.parquet',   'unlabelled_v2_rules.parquet', 'bob_v2_prdv.parquet', 'unlabelled_v3_decept.parquet', 'bob_v3_swap_pstate.parquet', dkin_un, v7_un, v8p_un, r30_un, v10x_un, pg_bob, rules_cols, dec_cols) if has_un else None

    common_cols = list(X_tr.columns)
    X_te = X_te.reindex(columns=common_cols)
    if X_un is not None: X_un = X_un.reindex(columns=common_cols)

    dfs_all = [X_tr, X_te] + ([X_un] if X_un is not None else [])
    for c in cat_cols:
        cats = pd.Index(['MISSING'])
        for d in dfs_all: cats = cats.union(pd.Index(d[c].fillna('MISSING').astype(str).unique()))
        for d in dfs_all: d[c] = pd.Categorical(d[c].fillna('MISSING').astype(str), categories=cats)
    num_s1 = [c for c in common_cols if c not in cat_cols]
    for d in dfs_all: d[num_s1] = d[num_s1].replace([np.inf, -np.inf], np.nan).astype(np.float32)

    y = labels_df['label'].reindex(X_tr.index).map(cls_to_i).values.astype(np.int64)
    geo_tr_idx     = geo_tr.set_index('ship_id') if 'ship_id' in geo_tr.columns else geo_tr
    geo_tr_aligned = geo_tr_idx.reindex(X_tr.index)
    spatial_groups = KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(geo_tr_aligned[['lat', 'lon']].values)
    sid_to_row     = {sid: i for i, sid in enumerate(X_tr.index)}
    tr_partners    = pg_tr['best_partner_id'].reindex(X_tr.index).fillna('NONE').values
    for _ in range(2):
        for i, pid in enumerate(tr_partners):
            if pid in sid_to_row:
                j = sid_to_row[pid]; g_min = min(spatial_groups[i], spatial_groups[j])
                spatial_groups[i] = g_min; spatial_groups[j] = g_min
    splits_tmp = list(GroupKFold(n_splits=5).split(X_tr, y, groups=spatial_groups))

    counts = np.bincount(y, minlength=n_cls)
    cls_w  = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)

    fleet_cols = ['v_vessel_type', 'v_length_m', 'v_gross_tonnage', 'v_year_built', 'v_has_imo']
    X_fl = pd.concat([X_tr[fleet_cols], X_te[fleet_cols]], axis=0, ignore_index=True)
    y_fl = np.concatenate([np.zeros(len(X_tr), dtype=np.int8), np.ones(len(X_te), dtype=np.int8)])
    fl_m = lgb.LGBMClassifier(n_estimators=80, max_depth=3, num_leaves=7, learning_rate=0.05, subsample=0.8, random_state=42, n_jobs=-1, verbose=-1)
    fl_m.fit(X_fl, y_fl)
    p_te_tr = np.clip(fl_m.predict_proba(X_tr[fleet_cols])[:, 1], 0.05, 0.95)
    w_dom   = np.clip((p_te_tr / (1.0 - p_te_tr)) * (len(X_tr) / len(X_te)), 0.5, 2.0) ** 0.5
    w_dom   = (w_dom / np.mean(w_dom)).astype(np.float32)

    train_priors = counts.astype(np.float64) / len(y)
    vt_tr = vessels_i['vessel_type'].reindex(X_tr.index).fillna('NONE')
    vt_te = vessels_i['vessel_type'].reindex(X_te.index).fillna('NONE')
    ct_vt = pd.crosstab(vt_tr, pd.Series(y, index=X_tr.index)).reindex(columns=range(n_cls), fill_value=0).astype(np.float64)
    p_c_given_vt = pd.DataFrame((ct_vt.values + 10.0 * train_priors[None, :]) / (ct_vt.values.sum(axis=1, keepdims=True) + 10.0), index=ct_vt.index, columns=range(n_cls))
    fleet_adj_priors = np.zeros(n_cls, dtype=np.float64)
    for vt, frac in vt_te.value_counts(normalize=True).items():
        fleet_adj_priors += frac * (p_c_given_vt.loc[vt].values if vt in p_c_given_vt.index else train_priors)
    fleet_adj_priors /= fleet_adj_priors.sum()

    def quick_lgb(Xtr, ytr, wvec, Xte, Xun=None, seed=42, leaves=31, lr=0.07, rounds=700, es=40):
        oof = np.zeros((len(Xtr), n_cls)); pt = np.zeros((len(Xte), n_cls))
        pu  = np.zeros((len(Xun), n_cls)) if Xun is not None else None
        P = dict(objective='multiclass', num_class=n_cls, learning_rate=lr, num_leaves=leaves, min_child_samples=20,
                 feature_fraction=0.60, bagging_fraction=0.80, bagging_freq=1, lambda_l1=0.8, lambda_l2=4.0, verbose=-1, n_jobs=-1, seed=seed)
        for tr_i, va_i in splits_tmp:
            m = lgb.train(P, lgb.Dataset(Xtr.iloc[tr_i], ytr[tr_i], weight=wvec[tr_i]), rounds,
                          valid_sets=[lgb.Dataset(Xtr.iloc[va_i], ytr[va_i])], callbacks=[lgb.early_stopping(es, verbose=False)])
            oof[va_i] = m.predict(Xtr.iloc[va_i], num_iteration=m.best_iteration)
            pt += m.predict(Xte, num_iteration=m.best_iteration) / 5.0
            if Xun is not None: pu += m.predict(Xun, num_iteration=m.best_iteration) / 5.0
        return oof, pt, pu

    oof_p1, _, _ = quick_lgb(X_tr, y, cls_w[y], X_te, seed=42, leaves=31, lr=0.07, rounds=700, es=40)
    clean_w = np.where((oof_p1.argmax(1) != y) & (oof_p1.max(1) > 0.88), 0.15, 1.0).astype(np.float32)
    s1_oof, s1_pt, s1_pu = quick_lgb(X_tr, y, cls_w[y] * clean_w * w_dom, X_te, Xun=X_un, seed=2026, leaves=63, lr=0.04, rounds=1400, es=55)

    tr_prob_df = pd.DataFrame(s1_oof, index=X_tr.index, columns=[f'p1_{c}' for c in classes]).astype(np.float32)
    bob_parts  = [pd.DataFrame(s1_pt, index=X_te.index, columns=[f'p1_{c}' for c in classes])]
    if s1_pu is not None: bob_parts.append(pd.DataFrame(s1_pu, index=X_un.index, columns=[f'p1_{c}' for c in classes]))
    bob_prob_df = pd.concat(bob_parts, axis=0).astype(np.float32)
    bob_prob_df = bob_prob_df[~bob_prob_df.index.duplicated(keep='first')]

    own_tr_arr  = vessels_i['owner_id'].reindex(X_tr.index).fillna('NONE').values
    bob_all_idx = bob_prob_df.index
    own_bob_arr = vessels_i['owner_id'].reindex(bob_all_idx).fillna('NONE').values
    P_bob_arr   = bob_prob_df.values
    prior_s1    = s1_oof.mean(axis=0).astype(np.float32)
    oof_own_te  = np.zeros((len(X_tr), n_cls), dtype=np.float32)
    for tr_i, va_i in splits_tmp:
        df_sub = pd.DataFrame(s1_oof[tr_i].astype(np.float32)); df_sub['_own'] = own_tr_arr[tr_i]
        gs = df_sub.groupby('_own', sort=False).sum(); gc_ = df_sub.groupby('_own', sort=False).size()
        oof_own_te[tr_i] = (gs.reindex(own_tr_arr[tr_i]).fillna(0.0).values - s1_oof[tr_i].astype(np.float32) + 4.0 * prior_s1[None, :]) / (np.maximum(gc_.reindex(own_tr_arr[tr_i]).fillna(0.0).values - 1.0, 0.0)[:, None] + 4.0)
        oof_own_te[va_i] = (gs.reindex(own_tr_arr[va_i]).fillna(0.0).values + 4.0 * prior_s1[None, :]) / (gc_.reindex(own_tr_arr[va_i]).fillna(0.0).values[:, None] + 4.0)
    df_bo = pd.DataFrame(P_bob_arr); df_bo['_own'] = own_bob_arr
    bs = df_bo.groupby('_own', sort=False).sum(); bc = df_bo.groupby('_own', sort=False).size()
    bob_own_te_df = pd.DataFrame((bs.reindex(own_bob_arr).fillna(0.0).values - P_bob_arr + 4.0 * prior_s1[None, :]) / (np.maximum(bc.reindex(own_bob_arr).fillna(0.0).values - 1.0, 0.0)[:, None] + 4.0), index=bob_all_idx, columns=[f'own_te_{c}' for c in classes]).astype(np.float32)
    tr_own_te_df  = pd.DataFrame(oof_own_te, index=X_tr.index, columns=[f'own_te_{c}' for c in classes]).astype(np.float32)

    kp1_cols = [f'p1_{c}' for c in ['fuel_transfer', 'catch_transshipment', 'rescue_assist', 'identity_swap', 'drifting_breakdown', 'rendezvous_wait', 'sanctions_tanker', 'trawling', 'longlining', 'purse_seining'] if f'p1_{c}' in tr_prob_df.columns]
    kp2_cols = [f'p1_{c}' for c in ['fuel_transfer', 'catch_transshipment', 'rescue_assist', 'rendezvous_wait'] if f'p1_{c}' in tr_prob_df.columns]

    def add_s2(X_base, self_p, own_te, pg_df, sea_p):
        df = X_base.copy(); idx = df.index
        sp = self_p.reindex(idx).fillna(0.0); ot = own_te.reindex(idx).fillna(0.0)
        for col_o in ot.columns: df[col_o] = ot[col_o].values.astype(np.float32)
        p1_ids = pg_df['best_partner_id'].reindex(idx).fillna('NONE').values
        p1_luk = sea_p[kp1_cols].reindex(p1_ids).fillna(0.0).values
        for k_i, col_k in enumerate(kp1_cols): df[f'partner_{col_k}'] = p1_luk[:, k_i].astype(np.float32)
        p2_ids = pg_df['best_partner_id'].reindex(p1_ids).fillna('NONE').values
        p2_luk = sea_p[kp2_cols].reindex(p2_ids).fillna(0.0).values
        for k_i, col_k in enumerate(kp2_cols): df[f'partner2_{col_k}'] = p2_luk[:, k_i].astype(np.float32)
        if 'partner_p1_drifting_breakdown' in df.columns and 'pg_min_dist' in df.columns:
            df['pair_distressed_partner'] = (df['partner_p1_drifting_breakdown'] * (df['pg_min_dist'].fillna(99.0) < 2.0).astype(np.float32)).astype(np.float32)
        if all(c in sp.columns for c in ('p1_trawling', 'p1_longlining', 'p1_purse_seining')):
            df['pair_mutual_fishing'] = ((sp['p1_trawling'] + sp['p1_longlining'] + sp['p1_purse_seining']) * (df['partner_p1_trawling'] + df['partner_p1_longlining'] + df['partner_p1_purse_seining'])).astype(np.float32)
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

    X_tr_s2 = add_s2(X_tr, tr_prob_df, tr_own_te_df, pg_tr, tr_prob_df)
    X_te_s2 = add_s2(X_te, bob_prob_df, bob_own_te_df, pg_bob, bob_prob_df)
    X_un_s2 = add_s2(X_un, bob_prob_df, bob_own_te_df, pg_bob, bob_prob_df) if has_un else None
    s2_cols = list(X_tr_s2.columns)
    X_te_s2 = X_te_s2.reindex(columns=s2_cols)
    num_s2  = [c for c in s2_cols if c not in cat_cols]
    X_tr_s2[num_s2] = X_tr_s2[num_s2].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    X_te_s2[num_s2] = X_te_s2[num_s2].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    X_tr_s2.to_parquet(tab_tr_fp)
    X_te_s2.to_parquet(tab_te_fp)
    if X_un_s2 is not None:
        X_un_s2 = X_un_s2.reindex(columns=s2_cols)
        X_un_s2[num_s2] = X_un_s2[num_s2].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        X_un_s2.to_parquet(tab_un_fp)
    save_meta = dict(y=y, spatial_groups=spatial_groups, clean_w=clean_w, w_dom=w_dom,
                     fleet_adj_priors=fleet_adj_priors, train_priors=train_priors)
    if s1_pu is not None:
        save_meta['s1_pu'] = s1_pu.astype(np.float32)
    np.savez(meta_fp, **save_meta)
    del X_tr, X_te, X_un, X_un_s2; gc.collect()
    print(f"[Built & Cached v15 Tab270] Train {X_tr_s2.shape} | Test {X_te_s2.shape} in {time.time()-t_b:.1f}s")

splits   = list(GroupKFold(n_splits=5).split(X_tr_s2, y, groups=spatial_groups))
num_cols = [c for c in X_tr_s2.columns if c not in cat_cols]

# Encode categoricals cleanly as 1..K (0 = missing/OOV)
cat_tr_list, cat_te_list, cat_cards = [], [], []
for c in cat_cols:
    tr_codes = X_tr_s2[c].cat.codes.values.astype(np.int64) + 1
    te_codes = X_te_s2[c].cat.codes.values.astype(np.int64) + 1
    card = int(max(tr_codes.max(), te_codes.max())) + 1
    cat_tr_list.append(tr_codes); cat_te_list.append(te_codes); cat_cards.append(card)
X_cat_tr_np = np.column_stack(cat_tr_list).astype(np.int64)
X_cat_te_np = np.column_stack(cat_te_list).astype(np.int64)
X_num_tr_raw = X_tr_s2[num_cols].values.astype(np.float32)
X_num_te_raw = X_te_s2[num_cols].values.astype(np.float32)

# ==============================================================================
# 2. BUILD SAERENS-ALIGNED BAY OF BENGAL SOFT-DISTILLATION POOL (ALL 18 CLASSES)
# ==============================================================================
v12_d = np.load(os.path.join(CACHE, 'v12_final_oof_pt.npz'))
v11_d = np.load(os.path.join(CACHE, 'v11_unlocked_oof_pt.npz'))
P_bob_teacher = norm_p(0.72 * v12_d['P_bob_te'] + 0.28 * v11_d['P_bob_te'])

top1_t = P_bob_teacher.argmax(1)
maxp_t = P_bob_teacher.max(1)
sel_bob_idx = []
for c in range(n_cls):
    idx_c = np.where(top1_t == c)[0]
    if len(idx_c) == 0:
        sel_bob_idx.append(np.argsort(-P_bob_teacher[:, c])[:35])
    else:
        conf = idx_c[maxp_t[idx_c] >= 0.42]
        if len(conf) >= 40:
            sel_bob_idx.append(conf[np.argsort(-maxp_t[conf])[:520]])
        else:
            sel_bob_idx.append(idx_c[np.argsort(-maxp_t[idx_c])[:min(len(idx_c), 45)]])
bob_distill_idx = np.unique(np.concatenate(sel_bob_idx))
P_bob_soft_sel  = P_bob_teacher[bob_distill_idx].astype(np.float32)
W_bob_soft_sel  = np.clip(maxp_t[bob_distill_idx], 0.35, 0.85).astype(np.float32)
print(f"[BoB Soft Distillation] Selected {len(bob_distill_idx)} Bay of Bengal ships across {len(np.unique(top1_t[bob_distill_idx]))}/18 classes (mean maxP={maxp_t[bob_distill_idx].mean():.3f})")

# ==============================================================================
# 3. ARCHITECTURE: MULTI-SCALE DILATED CONV1D + TRANSFORMER + GATED TAB RESNET
# ==============================================================================
class MultiScaleConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dilations=(1, 2, 4, 8), dropout=0.15):
        super().__init__()
        b_ch = out_ch // len(dilations)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_ch, b_ch, kernel_size=3, padding=d, dilation=d, bias=False),
                nn.BatchNorm1d(b_ch), nn.GELU(),
            ) for d in dilations
        ])
        self.proj = nn.Sequential(
            nn.Conv1d(b_ch * len(dilations), out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch), nn.Dropout(dropout),
        )
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return F.gelu(self.proj(torch.cat([b(x) for b in self.branches], dim=1)) + self.skip(x))

class AttentiveStatsPool(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x, mask):
        # Strictly FP32 inside pooling so FP16 AMP can never overflow/NaN!
        x = x.float(); mask = mask.float()
        valid   = mask > 0.5
        has_any = valid.any(dim=1, keepdim=True)
        scores  = self.att(x).squeeze(-1).masked_fill(~valid, -1e4)
        w       = torch.softmax(scores, dim=1) * valid.float()
        w       = (w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)).unsqueeze(-1)
        att_mu  = (x * w).sum(dim=1)
        att_sd  = torch.sqrt(((x - att_mu.unsqueeze(1)) ** 2 * w).sum(dim=1).clamp(min=1e-6))
        max_p   = x.masked_fill(~valid.unsqueeze(-1), -1e4).max(dim=1).values
        z0      = torch.zeros_like(att_mu)
        return torch.cat([torch.where(has_any, att_mu, z0), torch.where(has_any, att_sd, z0), torch.where(has_any, max_p, z0)], dim=-1)

class TabResBlock(nn.Module):
    def __init__(self, dim, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GLU(dim=-1),
            nn.Dropout(dropout), nn.Linear(dim, dim), nn.Dropout(dropout * 0.5),
        )
    def forward(self, x):
        return x + self.net(x)

class DarkFleetV15TransformerNet(nn.Module):
    def __init__(self, seq_ch, tab_dim, cat_cardinalities, n_cls=18, d_model=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(seq_ch, 64, kernel_size=3, padding=1, bias=False), nn.BatchNorm1d(64), nn.GELU())
        self.ms1  = MultiScaleConvBlock(64, d_model, dilations=(1, 2, 4, 8), dropout=0.15)
        self.down = nn.MaxPool1d(kernel_size=2, stride=2)  # 160 -> 80 (preserves peak spikes!)
        self.ms2  = MultiScaleConvBlock(d_model, d_model, dilations=(1, 2, 4, 8), dropout=0.15)
        self.pos_emb = nn.Parameter(torch.randn(1, 80, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 3,
            dropout=0.15, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.pool     = AttentiveStatsPool(d_model, hidden=128)
        self.seq_proj = nn.Sequential(nn.LayerNorm(d_model * 3), nn.Linear(d_model * 3, 192), nn.GELU(), nn.Dropout(0.25))
        self.aux_head = nn.Linear(192, n_cls)

        self.embs = nn.ModuleList([nn.Embedding(card + 1, min(24, max(4, int(round(card ** 0.5)) * 2))) for card in cat_cardinalities])
        emb_tot = sum(e.embedding_dim for e in self.embs)
        self.tab_in     = nn.Sequential(nn.Linear(tab_dim + emb_tot, 320), nn.LayerNorm(320), nn.GELU(), nn.Dropout(0.25))
        self.tab_blocks = nn.Sequential(TabResBlock(320, 0.25), TabResBlock(320, 0.25))
        self.tab_proj   = nn.Sequential(nn.LayerNorm(320), nn.Linear(320, 192), nn.GELU())
        self.tab_head   = nn.Linear(192, n_cls)

        self.gate   = nn.Sequential(nn.Linear(384, 384), nn.Sigmoid())
        self.fusion = nn.Sequential(nn.LayerNorm(384), nn.Dropout(0.25), nn.Linear(384, 256), nn.GELU(), nn.Dropout(0.20), nn.Linear(256, n_cls))

    def forward(self, x_seq, m_seq, x_tab, x_cat):
        h = self.down(self.ms1(self.stem(x_seq)))
        m_down = F.max_pool1d(m_seq.unsqueeze(1), 2, 2).squeeze(1)
        h = self.ms2(h).transpose(1, 2) + self.pos_emb
        key_pad = (m_down < 0.5)
        all_pad = key_pad.all(dim=1)
        if all_pad.any():
            key_pad = key_pad.clone()
            key_pad[all_pad, 0] = False
        h = self.transformer(h, src_key_padding_mask=key_pad)
        seq_vec = self.seq_proj(self.pool(h, m_down))

        cat_vecs = [emb(x_cat[:, i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.embs)]
        tab_vec  = self.tab_proj(self.tab_blocks(self.tab_in(torch.cat([x_tab] + cat_vecs, dim=-1))))

        fused = torch.cat([seq_vec, tab_vec], dim=-1)
        fused = fused * self.gate(fused)
        return self.fusion(fused), self.aux_head(seq_vec), self.tab_head(tab_vec)

def augment_ais_batch(x_seq, m_seq, x_tab, p_drop_max=0.28, noise_std=0.04):
    B, _, L = x_seq.shape
    rates = torch.rand(B, 1, device=x_seq.device) * p_drop_max
    keep  = (torch.rand(B, L, device=x_seq.device) > rates).float()
    m_new = m_seq * keep
    wiped = (m_seq.sum(dim=1) > 0.5) & (m_new.sum(dim=1) < 0.5)
    if wiped.any():
        m_new[wiped, 0] = m_seq[wiped, 0]
    x_new = x_seq * m_new.unsqueeze(1)
    x_tab_a = x_tab + torch.randn_like(x_tab) * noise_std
    return x_new, m_new, x_tab_a

@torch.no_grad()
def predict_tta(model, X_s_np, M_s_np, Z_t_np, C_t_np, bs=256, tta_drops=(0.0, 0.14, 0.24)):
    model.eval()
    N = len(Z_t_np)
    p_main = np.zeros((N, n_cls), dtype=np.float64)
    p_seq  = np.zeros((N, n_cls), dtype=np.float64)
    p_tab  = np.zeros((N, n_cls), dtype=np.float64)
    weights = [0.50, 0.25, 0.25] if len(tta_drops) == 3 else [1.0 / len(tta_drops)] * len(tta_drops)

    for pass_i, (dr, w_p) in enumerate(zip(tta_drops, weights)):
        gen = torch.Generator(device=DEVICE).manual_seed(9001 + pass_i * 131)
        for st in range(0, N, bs):
            en = min(st + bs, N)
            xs = torch.from_numpy(X_s_np[st:en]).to(DEVICE, dtype=torch.float32, non_blocking=True)
            ms = torch.from_numpy(M_s_np[st:en]).to(DEVICE, dtype=torch.float32, non_blocking=True)
            xt = torch.from_numpy(Z_t_np[st:en]).to(DEVICE, dtype=torch.float32, non_blocking=True)
            xc = torch.from_numpy(C_t_np[st:en]).to(DEVICE, dtype=torch.long, non_blocking=True)
            if dr > 0.0:
                keep = (torch.rand(ms.shape, generator=gen, device=DEVICE) > dr).float()
                m_new = ms * keep
                wiped = (ms.sum(dim=1) > 0.5) & (m_new.sum(dim=1) < 0.5)
                if wiped.any(): m_new[wiped, 0] = ms[wiped, 0]
                xs = xs * m_new.unsqueeze(1); ms = m_new
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                lm, ls, lt = model(xs, ms, xt, xc)
            p_main[st:en] += w_p * torch.softmax(lm.float(), dim=-1).cpu().numpy()
            p_seq[st:en]  += w_p * torch.softmax(ls.float(), dim=-1).cpu().numpy()
            p_tab[st:en]  += w_p * torch.softmax(lt.float(), dim=-1).cpu().numpy()
    return p_main, p_seq, p_tab

# ==============================================================================
# 4. 2-SEED x 5-FOLD TRAINING WITH BoB SOFT-KL DISTILLATION & TOP-2 CHECKPOINTS
# ==============================================================================
counts   = np.bincount(y, minlength=n_cls)
cls_w    = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)
cls_w_nn = (cls_w ** 0.55)
cls_w_nn = (cls_w_nn / cls_w_nn.mean()).astype(np.float32)
cls_w_t  = torch.from_numpy(cls_w_nn).to(DEVICE)
sample_w = (clean_w * w_dom).astype(np.float32)

SEEDS  = [2026, 777]
EPOCHS = 26
BS_SUP = 128
BS_BOB = 64

# Pre-fit fold-strict QuantileTransformers once (reused cleanly across both seeds!)
fold_Z_tr, fold_Z_va, fold_Z_te = [], [], []
for f_i, (tr_i, va_i) in enumerate(splits):
    med = np.nanmedian(X_num_tr_raw[tr_i], axis=0)
    med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
    Xtr_f = np.where(np.isnan(X_num_tr_raw[tr_i]), med[None, :], X_num_tr_raw[tr_i])
    Xva_f = np.where(np.isnan(X_num_tr_raw[va_i]), med[None, :], X_num_tr_raw[va_i])
    Xte_f = np.where(np.isnan(X_num_te_raw),       med[None, :], X_num_te_raw)
    qt = QuantileTransformer(n_quantiles=800, output_distribution='normal', subsample=20000, random_state=42 + f_i)
    fold_Z_tr.append(np.clip(qt.fit_transform(Xtr_f), -5.0, 5.0).astype(np.float32))
    fold_Z_va.append(np.clip(qt.transform(Xva_f),     -5.0, 5.0).astype(np.float32))
    fold_Z_te.append(np.clip(qt.transform(Xte_f),     -5.0, 5.0).astype(np.float32))
print(f"[Quantile Preprocessing] Fold-strict normal transforms ready in {time.time()-T_START:.1f}s")

X_seq_bob_sel = X_seq_te[bob_distill_idx]
M_seq_bob_sel = M_seq_te[bob_distill_idx]
X_cat_bob_sel = X_cat_te_np[bob_distill_idx]

oof_all = np.zeros((len(y), n_cls), dtype=np.float64)
pt_all  = np.zeros((len(X_te_kin), n_cls), dtype=np.float64)
oof_seq_all = np.zeros_like(oof_all); pt_seq_all = np.zeros_like(pt_all)
oof_tab_all = np.zeros_like(oof_all); pt_tab_all = np.zeros_like(pt_all)

for seed in SEEDS:
    t_s = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    if USE_AMP: torch.cuda.manual_seed_all(seed)

    oof_s = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_s  = np.zeros((len(X_te_kin), n_cls), dtype=np.float64)
    oof_sq_s = np.zeros_like(oof_s); pt_sq_s = np.zeros_like(pt_s)
    oof_tb_s = np.zeros_like(oof_s); pt_tb_s = np.zeros_like(pt_s)

    for fold, (tr_i, va_i) in enumerate(splits):
        t_f = time.time()
        Z_tr_f, Z_va_f, Z_te_f = fold_Z_tr[fold], fold_Z_va[fold], fold_Z_te[fold]
        Z_bob_f = Z_te_f[bob_distill_idx]

        X_s_tr_f, M_s_tr_f = X_seq_tr[tr_i], M_seq_tr[tr_i]
        X_s_va_f, M_s_va_f = X_seq_tr[va_i], M_seq_tr[va_i]
        C_tr_f,   C_va_f   = X_cat_tr_np[tr_i], X_cat_tr_np[va_i]
        y_tr_f,   y_va_f   = y[tr_i], y[va_i]
        w_tr_f             = sample_w[tr_i]

        model  = DarkFleetV15TransformerNet(X_seq_tr.shape[1], len(num_cols), cat_cards, n_cls=n_cls, d_model=128).to(DEVICE)
        opt    = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=2.5e-2)
        scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

        n_tr  = len(tr_i)
        n_bob = len(bob_distill_idx)
        steps_per_ep = int(np.ceil(n_tr / BS_SUP))
        total_steps  = EPOCHS * steps_per_ep
        warmup_steps = 3 * steps_per_ep
        step_cnt = 0

        top2 = []  # list of (val_f1, state_dict_cpu)
        rng_ep = np.random.default_rng(seed * 100 + fold)

        for ep in range(EPOCHS):
            model.train()
            perm_tr  = rng_ep.permutation(n_tr)
            perm_bob = rng_ep.permutation(n_bob)
            bob_ptr  = 0

            for st in range(0, n_tr, BS_SUP):
                step_cnt += 1
                if step_cnt <= warmup_steps:
                    lr_now = 1.4e-3 * (step_cnt / max(warmup_steps, 1))
                else:
                    prog = (step_cnt - warmup_steps) / max(total_steps - warmup_steps, 1)
                    lr_now = 3e-5 + 0.5 * (1.4e-3 - 3e-5) * (1.0 + np.cos(np.pi * prog))
                for pg in opt.param_groups: pg['lr'] = lr_now

                idx_b = perm_tr[st:st + BS_SUP]
                xs = torch.from_numpy(X_s_tr_f[idx_b]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                ms = torch.from_numpy(M_s_tr_f[idx_b]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xt = torch.from_numpy(Z_tr_f[idx_b]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xc = torch.from_numpy(C_tr_f[idx_b]).to(DEVICE, dtype=torch.long, non_blocking=True)
                yb = torch.from_numpy(y_tr_f[idx_b]).to(DEVICE, dtype=torch.long, non_blocking=True)
                wb = torch.from_numpy(w_tr_f[idx_b]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xs, ms, xt = augment_ais_batch(xs, ms, xt, p_drop_max=0.28, noise_std=0.04)

                # Paired Bay of Bengal soft-distillation batch
                if bob_ptr + BS_BOB > n_bob:
                    perm_bob = rng_ep.permutation(n_bob); bob_ptr = 0
                b_idx = perm_bob[bob_ptr:bob_ptr + BS_BOB]; bob_ptr += BS_BOB
                xbs = torch.from_numpy(X_seq_bob_sel[b_idx]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                mbs = torch.from_numpy(M_seq_bob_sel[b_idx]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xbt = torch.from_numpy(Z_bob_f[b_idx]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xbc = torch.from_numpy(X_cat_bob_sel[b_idx]).to(DEVICE, dtype=torch.long, non_blocking=True)
                pbs = torch.from_numpy(P_bob_soft_sel[b_idx]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                wbs = torch.from_numpy(W_bob_soft_sel[b_idx]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xbs, mbs, xbt = augment_ais_batch(xbs, mbs, xbt, p_drop_max=0.15, noise_std=0.03)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=USE_AMP):
                    lm, ls, lt = model(xs, ms, xt, xc)
                    lmb, _, ltb = model(xbs, mbs, xbt, xbc)

                # Losses strictly in FP32 for numerical perfection
                lm_f, ls_f, lt_f = lm.float(), ls.float(), lt.float()
                loss_sup = (
                    (F.cross_entropy(lm_f, yb, weight=cls_w_t, label_smoothing=0.04, reduction='none') * wb).mean() +
                    0.20 * (F.cross_entropy(ls_f, yb, weight=cls_w_t, label_smoothing=0.04, reduction='none') * wb).mean() +
                    0.20 * (F.cross_entropy(lt_f, yb, weight=cls_w_t, label_smoothing=0.04, reduction='none') * wb).mean()
                )
                T_kd = 1.5
                p_t  = torch.softmax(torch.log(pbs.clamp(min=1e-7)) / T_kd, dim=-1)
                kl_m = (F.kl_div(F.log_softmax(lmb.float() / T_kd, dim=-1), p_t, reduction='none').sum(dim=-1) * wbs).mean() * (T_kd * T_kd)
                kl_t = (F.kl_div(F.log_softmax(ltb.float() / T_kd, dim=-1), p_t, reduction='none').sum(dim=-1) * wbs).mean() * (T_kd * T_kd)
                loss = loss_sup + 0.45 * kl_m + 0.12 * kl_t

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt)
                scaler.update()

            # Evaluate fast clean pass on validation fold starting epoch 6
            if ep >= 6:
                pv_m, _, _ = predict_tta(model, X_s_va_f, M_s_va_f, Z_va_f, C_va_f, bs=256, tta_drops=(0.0,))
                vf1 = fast_macro_f1(y_va_f, pv_m.argmax(1), n_cls)
                if len(top2) < 2 or vf1 > top2[-1][0]:
                    sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    top2.append((vf1, sd_cpu))
                    top2.sort(key=lambda x: -x[0])
                    top2 = top2[:2]

        # Average 3x-TTA predictions across Top-2 checkpoints (no BN drift!)
        va_m_acc = np.zeros((len(va_i), n_cls)); va_sq_acc = np.zeros_like(va_m_acc); va_tb_acc = np.zeros_like(va_m_acc)
        te_m_acc = np.zeros((len(X_te_kin), n_cls)); te_sq_acc = np.zeros_like(te_m_acc); te_tb_acc = np.zeros_like(te_m_acc)
        for _, sd_cpu in top2:
            model.load_state_dict({k: v.to(DEVICE) for k, v in sd_cpu.items()})
            vm, vsq, vtb = predict_tta(model, X_s_va_f, M_s_va_f, Z_va_f, C_va_f, bs=256, tta_drops=(0.0, 0.14, 0.24))
            tm, tsq, ttb = predict_tta(model, X_seq_te, M_seq_te, Z_te_f, X_cat_te_np, bs=256, tta_drops=(0.0, 0.14, 0.24))
            va_m_acc += vm / len(top2); va_sq_acc += vsq / len(top2); va_tb_acc += vtb / len(top2)
            te_m_acc += tm / len(top2); te_sq_acc += tsq / len(top2); te_tb_acc += ttb / len(top2)

        oof_s[va_i] = va_m_acc; oof_sq_s[va_i] = va_sq_acc; oof_tb_s[va_i] = va_tb_acc
        pt_s       += te_m_acc / 5.0; pt_sq_s += te_sq_acc / 5.0; pt_tb_s += te_tb_acc / 5.0

        f1_top2_tta = fast_macro_f1(y_va_f, va_m_acc.argmax(1), n_cls)
        print(f"  [Seed {seed} | Fold {fold+1}/5] Top1={top2[0][0]:.5f} | Top2+TTA3={f1_top2_tta:.5f} | {time.time()-t_f:.1f}s")
        del model, opt, scaler, top2; gc.collect()
        if USE_AMP: torch.cuda.empty_cache()

    sc_m  = fast_macro_f1(y, oof_s.argmax(1), n_cls)
    sc_sq = fast_macro_f1(y, oof_sq_s.argmax(1), n_cls)
    sc_tb = fast_macro_f1(y, oof_tb_s.argmax(1), n_cls)
    print(f"[Seed {seed} Complete in {(time.time()-t_s)/60:.1f}m] Main={sc_m:.5f} | SeqAux={sc_sq:.5f} | TabAux={sc_tb:.5f} | NLL={log_loss(y, norm_p(oof_s)):.5f}")

    np.savez(os.path.join(CACHE, f'v15a_seed{seed}_oof_pt.npz'),
             oof=oof_s, pt=pt_s, oof_seq=oof_sq_s, pt_seq=pt_sq_s, oof_tab=oof_tb_s, pt_tab=pt_tb_s)

    oof_all     += oof_s    / len(SEEDS); pt_all     += pt_s    / len(SEEDS)
    oof_seq_all += oof_sq_s / len(SEEDS); pt_seq_all += pt_sq_s / len(SEEDS)
    oof_tab_all += oof_tb_s / len(SEEDS); pt_tab_all += pt_tb_s / len(SEEDS)

f1_final = fast_macro_f1(y, oof_all.argmax(1), n_cls)
f1_seq   = fast_macro_f1(y, oof_seq_all.argmax(1), n_cls)
f1_tab   = fast_macro_f1(y, oof_tab_all.argmax(1), n_cls)
nll_fin  = log_loss(y, norm_p(oof_all))
print(f"\n>>> [v15a 2-Seed Transformer+ResNet COMPLETE]")
print(f"    Main Multimodal OOF = {f1_final:.5f} (vs v11_NN 0.36574: {f1_final - 0.36574:+.5f}) | NLL = {nll_fin:.5f}")
print(f"    Seq-Only Aux OOF    = {f1_seq:.5f} (vs v11_Aux 0.31845: {f1_seq - 0.31845:+.5f})")
print(f"    Tab-ResNet Aux OOF  = {f1_tab:.5f}")

np.savez(os.path.join(CACHE, 'v15a_transformer_oof_pt.npz'),
         oof=oof_all, pt=pt_all, oof_seq=oof_seq_all, pt_seq=pt_seq_all, oof_tab=oof_tab_all, pt_tab=pt_tab_all)
print(f"Saved cache_v1/v15a_transformer_oof_pt.npz | Total runtime: {(time.time()-T_START)/60:.1f} min")
