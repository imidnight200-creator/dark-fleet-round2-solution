r"""
Dark Fleet Round 2 - v14 SURGICAL PRO (Zero Retraining, ~20s)
Upgrades over v13_SURGICAL_11pct (0.3895 LB):
  1. Tests temperature-calibrated v12_BoB_ET boost strictly on Honest Nested Spatial-CV
  2. Curbs longlining (+499) & research_survey refill spillover via destination dampening + 2nd-best score cap
  3. Adds soft floor on unlicensed_fishing (~455) so 14%-18% override depths never collapse it
  4. Unlocks starved high-precision trawling (82.1% OOF precision) & builds 11% / 14.5% / 18% surgical ladder
"""
import os, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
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

# 1. Load indices, exact Pair-Synced Spatial-CV folds & BoB fleet priors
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

# 2. Load v12 + v11 + temperature-calibrated v12_BoB_ET (strictly inside folds!)
v12_d  = np.load(os.path.join(CACHE, 'v12_final_oof_pt.npz'))
v11_d  = np.load(os.path.join(CACHE, 'v11_unlocked_oof_pt.npz'))
v12m_d = np.load(os.path.join(CACHE, 'v12_models_oof_pt.npz'))

P_oof_base = norm_p(0.72 * v12_d['P_as_oof'] + 0.28 * v11_d['P_as_oof'])
P_te_base  = norm_p(0.72 * v12_d['P_as_te']  + 0.28 * v11_d['P_as_te'])

# Strict fold-calibrated v12_BoB_ET (our highest raw single model: 0.36680)
oof_et_cal = np.zeros_like(P_oof_base)
pt_et_cal  = np.zeros_like(P_te_base)
for tr_i, va_i in splits:
    te_t, te_b = fit_temp_bias(v12m_d['oof_bob_et'][tr_i], y[tr_i])
    oof_et_cal[va_i] = apply_temp_bias(v12m_d['oof_bob_et'][va_i], te_t, te_b)
    pt_et_cal       += apply_temp_bias(v12m_d['pt_bob_et'],        te_t, te_b) / 5.0

best_wet, best_cv, best_mults = 0.0, -1.0, None
for w_et in (0.00, 0.06, 0.12, 0.18):
    P_c = norm_p((1.0 - w_et) * P_oof_base + w_et * oof_et_cal)
    fold_lm = [np.log(fit_mults_wide_fast(P_c[tr_i], y[tr_i], n_cls)) for tr_i, _ in splits]
    best_c_sc, best_c_m = -1.0, None
    for sh in (1.0, 0.90):
        oof_p = np.zeros(len(y), dtype=np.int64)
        for fi, (_, va_i) in enumerate(splits):
            oof_p[va_i] = (P_c[va_i] * np.exp(sh * fold_lm[fi])).argmax(1)
        sc = fast_macro_f1(y, oof_p, n_cls)
        if sc > best_c_sc:
            best_c_sc, best_c_m = sc, np.exp(sh * np.mean(fold_lm, axis=0))
    print(f"  [w_BoB_ET={w_et:.2f}] NLL={log_loss(y, P_c):.5f} | Nested Spatial-CV={best_c_sc:.5f}")
    if best_c_sc >= best_cv - 1e-5:  # prefer higher BoB-ET weight on ties
        best_cv, best_wet, best_mults = best_c_sc, w_et, best_c_m

P_te_as  = norm_p((1.0 - best_wet) * P_te_base + best_wet * pt_et_cal)
P_bob_te = saerens_prior_align(P_te_as, fleet_adj_priors, damp=0.72, clip_ratio=(0.35, 2.50))
Q_te_bob = norm_p(P_bob_te * best_mults)
print(f">>> Selected w_BoB_ET={best_wet:.2f} | Honest Nested Spatial-CV={best_cv:.5f}")

# 3. Load s10 & s7 guard
S10_PATH = find_csv('submission_10_c.csv')
S7_PATH  = find_csv('submission_07_c.csv')
assert S10_PATH is not None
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

# 4. v14 Surgical Pro Engine (Curbs longlining/research_survey spillover + protects unlicensed_fishing + unlocks trawling)
def surgical_fuse_v14(base_beta, asym_power=0.80, ll_cap_mult=1.15):
    # Destination dampening ONLY on non-s10 columns so s10's own label isn't distorted
    dest_mult = np.ones(n_cls, dtype=np.float64)
    dest_mult[cls_to_i['longlining']]      = 0.85  # curb +500 spillover into 32%-precision longlining
    dest_mult[cls_to_i['research_survey']] = 0.85  # stop refilling bloated research_survey
    dest_mult[cls_to_i['trawling']]        = 1.12  # boost starved 82%-precision trawling

    Q_mod = Q_te_bob * dest_mult[None, :]
    Q_mod[row_ar, s10_idx] = Q_te_bob[row_ar, s10_idx]
    Q_eff = Q_mod / np.maximum(Q_mod.sum(axis=1, keepdims=True), 1e-9)

    beta_cls = np.clip(base_beta * np.power(np.clip(bloat, 0.25, 2.50), -asym_power), 0.015, 0.55)
    for cname, min_b in [
        ('sanctions_tanker',   0.36),
        ('drifting_breakdown', 0.32),
        ('fuel_transfer',      0.44),
        ('gps_spoofing',       0.44),
        ('identity_swap',      0.46),
        ('mpa_fishing',        0.30),
        ('trawling',           0.26),
    ]:
        ci = cls_to_i[cname]
        beta_cls[ci] = max(beta_cls[ci], min_b)

    beta_row    = beta_cls[s10_idx][:, None]
    blend_score = (1.0 - beta_row) * Q_eff + beta_row * Q_friend
    cand        = blend_score.argmax(1)

    # High-precision rare-class promotions
    pure_top1 = Q_te_bob.argmax(1)
    for cname, p_floor, max_add in [
        ('identity_swap', 0.19, 16),
        ('gps_spoofing',  0.26, 45),
        ('fuel_transfer', 0.30, 45),
        ('mpa_fishing',   0.33, 100),
    ]:
        ci = cls_to_i[cname]
        elig = np.where((pure_top1 == ci) & (cand != ci) & (P_bob_te[:, ci] >= p_floor))[0]
        if len(elig) > 0:
            elig = elig[np.argsort(-P_bob_te[elig, ci])[:max_add]]
            cand[elig] = ci

    # Soft floors on catch_transshipment (~366) & unlicensed_fishing (~451) so 14%-18% depths stay clean
    for cname, frac in [('catch_transshipment', 0.92), ('unlicensed_fishing', 0.94)]:
        ci = cls_to_i[cname]
        min_c = int(round(fleet_exp_15k[ci] * frac))
        cur_c = int((cand == ci).sum())
        if cur_c < min_c:
            pruned = np.where((s10_idx == ci) & (cand != ci))[0]
            if len(pruned) > 0:
                need = min(min_c - cur_c, len(pruned))
                margins = blend_score[pruned, cand[pruned]] - blend_score[pruned, ci]
                cand[pruned[np.argsort(margins)[:need]]] = ci

    # Soft cap on longlining spillover (~1,632): redirect weakest excess additions to 2nd-best blend_score!
    ll_i   = cls_to_i['longlining']
    max_ll = int(round(fleet_exp_15k[ll_i] * ll_cap_mult))
    cur_ll = int((cand == ll_i).sum())
    if cur_ll > max_ll:
        added_ll = np.where((s10_idx != ll_i) & (cand == ll_i))[0]
        if len(added_ll) > 0:
            excess = min(cur_ll - max_ll, len(added_ll))
            margins = blend_score[added_ll, ll_i] - blend_score[added_ll, s10_idx[added_ll]]
            weak = added_ll[np.argsort(margins)[:excess]]
            alt_scores = blend_score[weak].copy()
            alt_scores[:, ll_i] = -1e9
            cand[weak] = alt_scores.argmax(1)

    blocked = 0
    if s7_idx is not None:
        chg_s7 = (s7_idx != s10_idx)
        margin = Q_eff[row_ar, cand] - Q_eff[row_ar, s10_idx]
        guard  = chg_s7 & (cand == s7_idx) & (margin < 0.65)
        blocked = int(guard.sum())
        cand[guard] = s10_idx[guard]
    return cand, blocked

def cal_v14_beta(target_ovr):
    best_b, best_d = 0.06, 999.0
    for b in np.linspace(0.005, 0.25, 99):
        cb, _ = surgical_fuse_v14(b)
        d = abs((cb != s10_idx).mean() - target_ovr)
        if d < best_d:
            best_d, best_b = d, b
    return best_b

b11 = cal_v14_beta(0.110)
b14 = cal_v14_beta(0.145)
b18 = cal_v14_beta(0.180)
p11, blk11 = surgical_fuse_v14(b11)
p14, blk14 = surgical_fuse_v14(b14)
p18, blk18 = surgical_fuse_v14(b18)

# Also compare direct agreement against v13_SURGICAL_11pct (0.3895 LB)
v13_path = find_csv('submission_v13_SURGICAL_11pct.csv')
v13_idx  = pd.read_csv(v13_path).set_index('id')['label'].reindex(X_te_kin.index).map(cls_to_i).values.astype(np.int64) if v13_path else None

out_specs = [
    (p11, 'submission_v14_SURGICAL_PRO_11pct.csv', f'beta={b11:.3f}, blk={blk11}'),
    (p14, 'submission_v14_SURGICAL_PRO_14pct.csv', f'beta={b14:.3f}, blk={blk14}'),
    (p18, 'submission_v14_SURGICAL_PRO_18pct.csv', f'beta={b18:.3f}, blk={blk18}'),
]

print("\n=== v14 SURGICAL PRO SAFETY AUDIT ===")
for arr, fname, meta in out_specs:
    s   = pd.Series(np.array(classes)[arr], index=X_te_kin.index).reindex(orig_id_order)
    out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
    assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
    out.to_csv(os.path.join(DATA, fname), index=False)
    v13_str = f" | vs v13_03895={(arr==v13_idx).mean()*100:.2f}% ({(arr!=v13_idx).sum()} diff)" if v13_idx is not None else ""
    print(f"  {fname:38s}: vs s10={(arr==s10_idx).mean()*100:.2f}% ({(arr!=s10_idx).sum():4d} ovr, {meta}){v13_str}")

audit = pd.DataFrame({
    'fleet_exp': fleet_exp_15k.round(0).astype(int),
    's10_03826': s10_counts.astype(int),
    'v13_03895': np.bincount(v13_idx, minlength=n_cls) if v13_idx is not None else 0,
    'v14_11%':   np.bincount(p11, minlength=n_cls),
    'v14_14%':   np.bincount(p14, minlength=n_cls),
    'v14_18%':   np.bincount(p18, minlength=n_cls),
}, index=classes)
print("\n=== v14 SURGICAL PRO CLASS DISTRIBUTION AUDIT ===")
print(audit.to_string())

ovr = p14 != s10_idx
print("\n=== TOP 15 OVERRIDES (s10 -> v14_SURGICAL_PRO_14pct) ===")
print(pd.DataFrame({
    'from_s10': np.array(classes)[s10_idx[ovr]],
    'to_v14':   np.array(classes)[p14[ovr]],
}).value_counts().head(15).to_string())

print(f"\nDone in {time.time()-T0:.1f}s!")
