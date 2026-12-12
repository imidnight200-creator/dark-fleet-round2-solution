r"""
Dark Fleet Round 2 - v18b 5-SECOND SURGICAL GOING-DARK POLISH (ZERO RETRAINING)
Fixes the single distribution drift in v18 (going_dark 620 -> 505) while preserving 100%
of v18's all-time best 0.38309 Spatial-CV / 1.19553 NLL upgrades!
"""
import os, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")

def find_csv(fname):
    for d in (DATA, os.getcwd(), os.path.join(DATA, 'submissions')):
        fp = os.path.join(d, fname)
        if os.path.exists(fp): return fp
    return None

def norm_p(P):
    P = np.clip(np.nan_to_num(np.asarray(P, dtype=np.float64), nan=1.0/18), 1e-7, 1.0)
    return P / P.sum(axis=1, keepdims=True)

# 1. Load exact row index + cached v18 & v16 posteriors
te_idx = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_te.parquet'), columns=[]).index
F16_te = pd.read_parquet(os.path.join(CACHE, 'v16_feat58_te.parquet')).reindex(te_idx)
meta   = np.load(os.path.join(CACHE, 'v15_meta.npz'))
fleet_adj_priors = meta['fleet_adj_priors'].astype(np.float64)
fleet_exp_15k    = fleet_adj_priors * len(te_idx)

labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
classes   = sorted(labels_df['label'].unique())
cls_to_i  = {c: i for i, c in enumerate(classes)}
n_cls     = len(classes)

v18f = np.load(os.path.join(CACHE, 'v18_ultimate_final_oof_pt.npz'))
v16f = np.load(os.path.join(CACHE, 'v16_titan_final_oof_pt.npz'))
v18o = np.load(os.path.join(CACHE, 'v18_ckpt_ovr373.npz'))
v16m = np.load(os.path.join(CACHE, 'v16_models_oof_pt.npz'))

P_bob_te    = norm_p(v18f['P_bob_te'])
win_mults   = v18f['mults'].astype(np.float64)
Q_te_bob    = norm_p(P_bob_te * win_mults)
pt_ovr_comb = 0.55 * v18o['pt_bin'] + 0.45 * v16m['pt_ovr_bin']

print("=== MULTIPLIER CHECK (v16 vs v18) ON KEY CLASSES ===")
for cname in ('going_dark', 'unlicensed_fishing', 'mpa_fishing', 'rendezvous_wait', 'research_survey', 'at_anchor', 'drifting_breakdown'):
    ci = cls_to_i[cname]
    print(f"  {cname:20s}: v16_mult={v16f['mults'][ci]:.3f} -> v18_mult={win_mults[ci]:.3f} | mean_P_bob: v16={v16f['P_bob_te'][:,ci].mean():.4f} -> v18={P_bob_te[:,ci].mean():.4f}")

s10_raw       = pd.read_csv(find_csv('submission_10_c.csv'))
orig_id_order = s10_raw['id'].values
s10_idx       = s10_raw.set_index('id')['label'].reindex(te_idx).map(cls_to_i).values.astype(np.int64)
s7_fp         = find_csv('submission_07_c.csv')
s7_idx        = pd.read_csv(s7_fp).set_index('id')['label'].reindex(te_idx).map(cls_to_i).values.astype(np.int64) if s7_fp else None
v16p_idx      = pd.read_csv(find_csv('submission_v16_PRO3_11pct_PHYS.csv')).set_index('id')['label'].reindex(te_idx).map(cls_to_i).values.astype(np.int64)

dim_j_te      = F16_te['v16_dim_jump_max'].to_numpy(dtype=np.float32)
t80_te        = F16_te['v16_T_far80_sum'].to_numpy(dtype=np.float32)
id_i          = cls_to_i['identity_swap']
gps_i         = cls_to_i['gps_spoofing']
gd_i          = cls_to_i['going_dark']
hard_id_mask  = (dim_j_te > 10.0) | ((dim_j_te > 2.0) & (P_bob_te[:, id_i] >= 0.45))
hard_gps_mask = (t80_te > 0.0)

s10_counts = np.bincount(s10_idx, minlength=n_cls).astype(np.float64)
bloat      = s10_counts / np.maximum(fleet_exp_15k, 1.0)
row_ar     = np.arange(len(s10_idx))
Q_friend   = np.zeros_like(Q_te_bob)
Q_friend[row_ar, s10_idx] = 1.0

def surgical_pro_v5_clean(base_beta, max_gd=505):
    dest_mult = np.ones(n_cls, dtype=np.float64)
    dest_mult[gd_i]                            = 0.52
    dest_mult[cls_to_i['unlicensed_fishing']]  = 0.70
    dest_mult[cls_to_i['tanker_transit']]      = 0.91
    dest_mult[cls_to_i['rendezvous_wait']]     = 0.90
    dest_mult[cls_to_i['longlining']]          = 0.86
    dest_mult[cls_to_i['research_survey']]     = 0.86
    dest_mult[cls_to_i['trawling']]            = 1.12
    dest_mult[cls_to_i['mpa_fishing']]         = 1.10

    Q_mod = Q_te_bob * dest_mult[None, :]
    Q_mod[row_ar, s10_idx] = Q_te_bob[row_ar, s10_idx]
    Q_eff = Q_mod / np.maximum(Q_mod.sum(axis=1, keepdims=True), 1e-9)

    beta_cls = np.clip(base_beta * np.power(np.clip(bloat, 0.25, 2.50), -0.80), 0.012, 0.62)
    beta_cls[gd_i] = min(beta_cls[gd_i], max(0.012, base_beta * 0.40))
    for cname, min_b in [
        ('sanctions_tanker',   0.60),
        ('drifting_breakdown', 0.36),
        ('fuel_transfer',      0.48),
        ('gps_spoofing',       0.48),
        ('identity_swap',      0.52),
        ('mpa_fishing',        0.38),
        ('rendezvous_wait',    0.28),
        ('trawling',           0.28),
    ]:
        ci = cls_to_i[cname]
        beta_cls[ci] = max(beta_cls[ci], min_b)

    beta_row    = beta_cls[s10_idx][:, None]
    blend_score = (1.0 - beta_row) * Q_eff + beta_row * Q_friend
    cand        = blend_score.argmax(1)

    # High-precision rare-class promotions
    pure_top1 = Q_te_bob.argmax(1)
    for cname, p_floor, ovr_floor, max_add in [
        ('identity_swap', 0.16, 0.35, 26),
        ('gps_spoofing',  0.25, 0.45, 50),
        ('fuel_transfer', 0.28, 0.45, 55),
        ('mpa_fishing',   0.26, 0.40, 150),
    ]:
        ci = cls_to_i[cname]
        elig = np.where((pure_top1 == ci) & (cand != ci) &
                        ((P_bob_te[:, ci] >= p_floor) | (pt_ovr_comb[:, ci] >= ovr_floor)))[0]
        if len(elig) > 0:
            rk = 0.65 * P_bob_te[elig, ci] + 0.35 * pt_ovr_comb[elig, ci]
            cand[elig[np.argsort(-rk)[:max_add]]] = ci

    # SURGICAL GOING_DARK TRIM: trim ONLY lowest-P_bob_te[:, going_dark] excess (> max_gd) to 2nd-best class in Q_eff!
    # Never touches high-confidence going_dark (P >= 0.35)!
    gd_rows = np.where(cand == gd_i)[0]
    if len(gd_rows) > max_gd:
        # Rank by lowest v18 posterior P(going_dark) (and prefer trimming ships where 2nd-best Q_eff is strong)
        alt_q = Q_eff[gd_rows].copy()
        alt_q[:, gd_i] = -1e9
        best_alt_cls = alt_q.argmax(1)
        best_alt_val = alt_q[np.arange(len(gd_rows)), best_alt_cls]
        # Score for keeping going_dark: high P_bob_te[:, gd_i] + small gap vs alt
        keep_score = P_bob_te[gd_rows, gd_i] - 0.35 * best_alt_val
        # Only eligible if P_bob_te[:, gd_i] < 0.35
        trim_elig = np.where(P_bob_te[gd_rows, gd_i] < 0.35)[0]
        n_trim = min(len(gd_rows) - max_gd, len(trim_elig))
        if n_trim > 0:
            pick = trim_elig[np.argsort(keep_score[trim_elig])[:n_trim]]
            cand[gd_rows[pick]] = best_alt_cls[pick]

    # Going-dark-safe longlining cap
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
            alt_scores = blend_score[weak].copy()
            alt_scores[:, ll_i] = -1e9
            alt_scores[:, gd_i] = -1e9  # NEVER push trimmed longlining back into going_dark!
            cand[weak] = alt_scores.argmax(1)

    if s7_idx is not None:
        chg_s7 = (s7_idx != s10_idx)
        margin = Q_eff[row_ar, cand] - Q_eff[row_ar, s10_idx]
        guard  = chg_s7 & (cand == s7_idx) & (margin < 0.65)
        cand[guard] = s10_idx[guard]

    cand[hard_id_mask]  = id_i
    cand[hard_gps_mask] = gps_i

    for cname, min_c in [
        ('catch_transshipment', 368),
        ('unlicensed_fishing',  472),
        ('sanctions_tanker',    200),
        ('rescue_assist',       72),
    ]:
        ci = cls_to_i[cname]
        cur_c = int((cand == ci).sum())
        if cur_c < min_c:
            pruned = np.where((s10_idx == ci) & (cand != ci) & (~hard_id_mask) & (~hard_gps_mask))[0]
            if len(pruned) > 0:
                need = min(min_c - cur_c, len(pruned))
                margins = blend_score[pruned, cand[pruned]] - blend_score[pruned, ci]
                cand[pruned[np.argsort(margins)[:need]]] = ci
    return cand

def cal_bc(target_ovr, max_gd):
    best_b, best_d = 0.06, 999.0
    for b in np.linspace(0.01, 0.25, 97):
        cb = surgical_pro_v5_clean(b, max_gd=max_gd)
        d = abs((cb != s10_idx).mean() - target_ovr)
        if d < best_d: best_d, best_b = d, b
    return best_b

b11 = cal_bc(0.118, 505)
b13 = cal_bc(0.138, 485)
p11 = surgical_pro_v5_clean(b11, max_gd=505)
p13 = surgical_pro_v5_clean(b13, max_gd=485)

print("\n=== v18b CLEAN GOING-DARK POLISH AUDIT ===")
for arr, fname in [
    (p11, 'submission_v18b_CLEAN_118pct.csv'),
    (p13, 'submission_v18b_CLEAN_138pct.csv'),
]:
    s   = pd.Series(np.array(classes)[arr], index=te_idx).reindex(orig_id_order)
    out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
    assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
    out.to_csv(os.path.join(DATA, fname), index=False)
    print(f"  {fname:34s}: vs s10={(arr==s10_idx).mean()*100:.2f}% ({(arr!=s10_idx).sum():4d} ovr) | vs v16_03911={(arr==v16p_idx).mean()*100:.2f}% ({(arr!=v16p_idx).sum()} diff)")

audit = pd.DataFrame({
    'fleet_exp': fleet_exp_15k.round(0).astype(int),
    's10_03826': s10_counts.astype(int),
    'v16_03911': np.bincount(v16p_idx, minlength=n_cls),
    'v18b_118%': np.bincount(p11, minlength=n_cls),
    'v18b_138%': np.bincount(p13, minlength=n_cls),
}, index=classes)
print("\n=== v18b CLASS DISTRIBUTION AUDIT ===")
print(audit.to_string())

dm = p11 != v16p_idx
print(f"\n=== TOP 15 FLIPS (v16_03911 -> v18b_118%) [total={dm.sum()}] ===")
print(pd.DataFrame({'v16_03911': np.array(classes)[v16p_idx[dm]], 'v18b_118%': np.array(classes)[p11[dm]]}).value_counts().head(15).to_string())
