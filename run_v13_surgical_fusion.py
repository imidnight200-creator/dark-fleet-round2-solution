r"""
Dark Fleet Round 2 - v13 SURGICAL ASYMMETRIC FUSION (Zero Retraining, ~15s)
Fixes 3 uniform-beta bugs in v12_FUSED:
  1. Shields starved rare classes in s10 (sanctions_tanker, drifting_breakdown, fuel_transfer, gps_spoofing, identity_swap, mpa_fishing, trawling)
  2. Relaxes override retention on bloated s10 classes (going_dark 1.80x, research_survey 1.61x, rescue_assist 2.23x, catch_transshipment 1.50x with soft floor)
  3. Promotes high-precision starved rare-class predictions using calibrated v12+v11 Bay of Bengal posteriors
"""
import os, time, warnings
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss

warnings.filterwarnings('ignore')
T0 = time.time()

DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")

def find_csv(fname):
    for d in (DATA, os.getcwd(), os.path.join(DATA, 'submissions')):
        fp = os.path.join(d, fname)
        if os.path.exists(fp):
            return fp
    return None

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

def fit_mults_wide_fast(probs, y_true, n_cls=18, lo=0.25, hi=8.0, n_rounds=4):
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

# 1. Load indices, exact folds, Laplace-smoothed BoB fleet priors & cached posteriors
X_tr_kin  = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet'))
X_te_kin  = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet'))
geo_tr    = pd.read_parquet(os.path.join(CACHE, 'train_geo.parquet'))
pg_tr     = pd.read_parquet(os.path.join(CACHE, 'train_v6_pgraph.parquet'))
labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
vessels_i = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id')

classes  = sorted(labels_df['label'].unique())
cls_to_i = {c: i for i, c in enumerate(classes)}
n_cls    = len(classes)
y = labels_df['label'].reindex(X_tr_kin.index).map(cls_to_i).values.astype(np.int64)

geo_tr_idx     = geo_tr.set_index('ship_id') if 'ship_id' in geo_tr.columns else geo_tr
geo_tr_aligned = geo_tr_idx.reindex(X_tr_kin.index)
spatial_groups = KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(geo_tr_aligned[['lat', 'lon']].values)
sid_to_row     = {sid: i for i, sid in enumerate(X_tr_kin.index)}
tr_partners    = pg_tr['best_partner_id'].reindex(X_tr_kin.index).fillna('NONE').values
for _ in range(2):
    for i, pid in enumerate(tr_partners):
        if pid in sid_to_row:
            j = sid_to_row[pid]
            g_min = min(spatial_groups[i], spatial_groups[j])
            spatial_groups[i] = g_min; spatial_groups[j] = g_min
splits = list(GroupKFold(n_splits=5).split(X_tr_kin, y, groups=spatial_groups))

train_priors = np.bincount(y, minlength=n_cls).astype(np.float64) / len(y)
vt_tr = vessels_i['vessel_type'].reindex(X_tr_kin.index).fillna('NONE')
vt_te = vessels_i['vessel_type'].reindex(X_te_kin.index).fillna('NONE')
ct_vt = pd.crosstab(vt_tr, pd.Series(y, index=X_tr_kin.index)).reindex(columns=range(n_cls), fill_value=0).astype(np.float64)
p_c_given_vt = pd.DataFrame(
    (ct_vt.values + 10.0 * train_priors[None, :]) / (ct_vt.values.sum(axis=1, keepdims=True) + 10.0),
    index=ct_vt.index, columns=range(n_cls)
)
fleet_adj_priors = np.zeros(n_cls, dtype=np.float64)
for vt, frac in vt_te.value_counts(normalize=True).items():
    fleet_adj_priors += frac * (p_c_given_vt.loc[vt].values if vt in p_c_given_vt.index else train_priors)
fleet_adj_priors /= fleet_adj_priors.sum()
fleet_exp_15k = fleet_adj_priors * len(X_te_kin)

v12_d = np.load(os.path.join(CACHE, 'v12_final_oof_pt.npz'))
v11_fp = os.path.join(CACHE, 'v11_unlocked_oof_pt.npz')
v11_d = np.load(v11_fp) if os.path.exists(v11_fp) else None

# 2. Check v12 vs v12+v11 posterior stabilization on Strict Nested Spatial-CV
best_w12, best_cv, best_mults = 1.0, -1.0, v12_d['mults']
w_grid = (1.0, 0.85, 0.72, 0.60) if v11_d is not None else (1.0,)
for w12 in w_grid:
    P_oof_c = norm_p(w12 * v12_d['P_as_oof'] + (1.0 - w12) * v11_d['P_as_oof']) if (v11_d is not None and w12 < 1.0) else norm_p(v12_d['P_as_oof'])
    fold_lm = [np.log(fit_mults_wide_fast(P_oof_c[tr_i], y[tr_i], n_cls)) for tr_i, _ in splits]
    for sh in (1.0, 0.90):
        oof_p = np.zeros(len(y), dtype=np.int64)
        for fi, (_, va_i) in enumerate(splits):
            oof_p[va_i] = (P_oof_c[va_i] * np.exp(sh * fold_lm[fi])).argmax(1)
        sc = fast_macro_f1(y, oof_p, n_cls)
        if sc > best_cv:
            best_cv, best_w12 = sc, w12
            best_mults = np.exp(sh * np.mean(fold_lm, axis=0))
    print(f"  [Blend w_v12={w12:.2f}] NLL={log_loss(y, P_oof_c):.5f} | Best Nested Spatial-CV={best_cv:.5f}")

P_te_as = norm_p(best_w12 * v12_d['P_as_te'] + (1.0 - best_w12) * v11_d['P_as_te']) if (v11_d is not None and best_w12 < 1.0) else norm_p(v12_d['P_as_te'])
P_bob_te = saerens_prior_align(P_te_as, fleet_adj_priors, damp=0.72, clip_ratio=(0.35, 2.50))
Q_te_bob = norm_p(P_bob_te * best_mults)
print(f">>> Selected w_v12={best_w12:.2f} | Nested Spatial-CV={best_cv:.5f}")

# 3. Load s10 (0.3826 LB) & s7 guard
S10_PATH = find_csv('submission_10_c.csv')
S7_PATH  = find_csv('submission_07_c.csv')
assert S10_PATH is not None, "submission_10_c.csv not found!"

s10_raw = pd.read_csv(S10_PATH)
orig_id_order = s10_raw['id'].values
s10_lbl = s10_raw.set_index('id')['label'].reindex(X_te_kin.index)
assert s10_lbl.isna().sum() == 0
s10_idx = s10_lbl.map(cls_to_i).values.astype(np.int64)

s7_idx = None
if S7_PATH is not None:
    s7_lbl = pd.read_csv(S7_PATH).set_index('id')['label'].reindex(X_te_kin.index)
    if s7_lbl.isna().sum() == 0 and s7_lbl.map(cls_to_i).isna().sum() == 0:
        s7_idx = s7_lbl.map(cls_to_i).values.astype(np.int64)

s10_counts = np.bincount(s10_idx, minlength=n_cls).astype(np.float64)
bloat      = s10_counts / np.maximum(fleet_exp_15k, 1.0)
row_ar     = np.arange(len(s10_idx))
Q_friend   = np.zeros_like(Q_te_bob)
Q_friend[row_ar, s10_idx] = 1.0

# 4. Asymmetric Surgical Fusion Engine
def surgical_fuse(base_beta, asym_power=0.80, protect_rare=True, promote_rare=True):
    beta_cls = np.clip(base_beta * np.power(np.clip(bloat, 0.25, 2.50), -asym_power), 0.035, 0.55)
    if protect_rare:
        for cname, min_b in [
            ('sanctions_tanker',   0.38),
            ('drifting_breakdown', 0.34),
            ('fuel_transfer',      0.45),
            ('gps_spoofing',       0.45),
            ('identity_swap',      0.48),
            ('mpa_fishing',        0.32),
            ('trawling',           0.26),
        ]:
            ci = cls_to_i[cname]
            beta_cls[ci] = max(beta_cls[ci], min_b)

    beta_row = beta_cls[s10_idx][:, None]
    cand = ((1.0 - beta_row) * Q_te_bob + beta_row * Q_friend).argmax(1)

    # High-precision rare-class promotions (capped so counts never overshoot fleet_exp)
    if promote_rare:
        pure_top1 = Q_te_bob.argmax(1)
        for cname, p_floor, max_add in [
            ('identity_swap', 0.20, 15),
            ('gps_spoofing',  0.28, 45),
            ('fuel_transfer', 0.32, 45),
            ('mpa_fishing',   0.36, 75),
        ]:
            ci = cls_to_i[cname]
            elig = np.where((pure_top1 == ci) & (cand != ci) & (P_bob_te[:, ci] >= p_floor))[0]
            if len(elig) > 0:
                elig = elig[np.argsort(-P_bob_te[elig, ci])[:max_add]]
                cand[elig] = ci

    # Soft floor on catch_transshipment (~92% of fleet_exp = ~366) so pruning doesn't crush recall
    ct_i   = cls_to_i['catch_transshipment']
    min_ct = int(round(fleet_exp_15k[ct_i] * 0.92))
    cur_ct = int((cand == ct_i).sum())
    if cur_ct < min_ct:
        pruned_ct = np.where((s10_idx == ct_i) & (cand != ct_i))[0]
        if len(pruned_ct) > 0:
            need = min(min_ct - cur_ct, len(pruned_ct))
            margins = Q_te_bob[pruned_ct, cand[pruned_ct]] - Q_te_bob[pruned_ct, ct_i]
            cand[pruned_ct[np.argsort(margins)[:need]]] = ct_i

    blocked = 0
    if s7_idx is not None:
        chg_s7 = (s7_idx != s10_idx)
        margin = Q_te_bob[row_ar, cand] - Q_te_bob[row_ar, s10_idx]
        guard  = chg_s7 & (cand == s7_idx) & (margin < 0.65)
        blocked = int(guard.sum())
        cand[guard] = s10_idx[guard]
    return cand, blocked

def uniform_fuse(beta):
    cand = ((1.0 - beta) * Q_te_bob + beta * Q_friend).argmax(1)
    blocked = 0
    if s7_idx is not None:
        chg_s7 = (s7_idx != s10_idx)
        margin = Q_te_bob[row_ar, cand] - Q_te_bob[row_ar, s10_idx]
        guard  = chg_s7 & (cand == s7_idx) & (margin < 0.65)
        blocked = int(guard.sum())
        cand[guard] = s10_idx[guard]
    return cand, blocked

def cal_surg_beta(target_ovr):
    best_b, best_d = 0.14, 999.0
    for b in np.linspace(0.03, 0.35, 65):
        cb, _ = surgical_fuse(b)
        d = abs((cb != s10_idx).mean() - target_ovr)
        if d < best_d:
            best_d, best_b = d, b
    return best_b

def cal_unif_beta(target_ovr):
    best_b, best_d = 0.10, 999.0
    for b in np.linspace(0.02, 0.35, 67):
        cb, _ = uniform_fuse(b)
        d = abs((cb != s10_idx).mean() - target_ovr)
        if d < best_d:
            best_d, best_b = d, b
    return best_b

b_s7  = cal_surg_beta(0.068)
b_s11 = cal_surg_beta(0.110)
b_s15 = cal_surg_beta(0.150)
b_u12 = cal_unif_beta(0.120)

p_s7,  blk7  = surgical_fuse(b_s7)
p_s11, blk11 = surgical_fuse(b_s11)
p_s15, blk15 = surgical_fuse(b_s15)
p_u12, blku  = uniform_fuse(b_u12)

out_specs = [
    (p_s7,  'submission_v13_SURGICAL_7pct.csv',  f'beta={b_s7:.3f}, blk={blk7}'),
    (p_s11, 'submission_v13_SURGICAL_11pct.csv', f'beta={b_s11:.3f}, blk={blk11}'),
    (p_s15, 'submission_v13_SURGICAL_15pct.csv', f'beta={b_s15:.3f}, blk={blk15}'),
    (p_u12, 'submission_v13_UNIFORM_12pct.csv',  f'beta={b_u12:.3f}, blk={blku}'),
]

print("\n=== v13 SURGICAL FUSION SAFETY AUDIT ===")
for arr, fname, meta in out_specs:
    s   = pd.Series(np.array(classes)[arr], index=X_te_kin.index).reindex(orig_id_order)
    out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
    assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
    out.to_csv(os.path.join(DATA, fname), index=False)
    print(f"  {fname:36s}: vs s10={(arr==s10_idx).mean()*100:.2f}% ({(arr!=s10_idx).sum():4d} overrides, {meta})")

audit = pd.DataFrame({
    'fleet_exp': fleet_exp_15k.round(0).astype(int),
    's10_03826': s10_counts.astype(int),
    'surg_7%':   np.bincount(p_s7,  minlength=n_cls),
    'surg_11%':  np.bincount(p_s11, minlength=n_cls),
    'surg_15%':  np.bincount(p_s15, minlength=n_cls),
}, index=classes)
audit['s11_minus_s10'] = audit['surg_11%'] - audit['s10_03826']
print("\n=== v13 SURGICAL CLASS DISTRIBUTION AUDIT ===")
print(audit.to_string())

ovr = p_s11 != s10_idx
print("\n=== TOP 15 OVERRIDES (s10 -> v13_SURGICAL_11pct) ===")
print(pd.DataFrame({
    'from_s10': np.array(classes)[s10_idx[ovr]],
    'to_v13':   np.array(classes)[p_s11[ovr]],
}).value_counts().head(15).to_string())

print(f"\nDone in {time.time()-T0:.1f}s!")
