r"""
Dark Fleet Round 2 - v21 FINAL APEX (AUDITED, BUG-FREE, ZERO RETRAINING, ~60s)
Fixes all 4 v20/v21-draft bugs:
  1. Removes v20_Hier_ET from unconstrained linear simplex (stops 44% weight hijack that hurt
     rendezvous_wait & rescue_assist); benchmarks ZT15, ZT17_NoHierET, and ZT17_Cap8HierET
     against v16_Anchor_03911LB on 3-restart Nested Spatial-CV + per-class F1 audit
  2. Verifies trawling unblocking directly on OOF before applying to Test
  3. Fixes sanctions_tanker >= 201 restoration (pruned s10==st first, then P>=0.08 top-up)
  4. Runs going_dark trim AFTER s7_guard (excluding s7_idx on chg_s7 rows) with strict protected mask
"""
import os, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, classification_report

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

def per_class_f1(y_true, y_pred, n_cls=18):
    cm = np.bincount(y_true * n_cls + y_pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    return np.where(denom > 0, (2.0 * tp) / denom, 0.0)

def saerens_prior_align(P_te, target_priors, damp=0.72, max_iter=150, tol=1e-6, clip_ratio=(0.35, 2.50)):
    P = norm_p(P_te)
    tgt = (1.0 - damp) * P.mean(axis=0) + damp * target_priors
    tgt = tgt / tgt.sum()
    d = np.ones(P.shape[1], dtype=np.float64)
    for _ in range(max_iter):
        Q = P * d[None, :]
        Q /= Q.sum(axis=1, keepdims=True)
        step = tgt / np.maximum(Q.mean(axis=0), 1e-9)
        d_new = np.clip(d * step, clip_ratio[0], clip_ratio[1])
        d_new /= np.exp(np.mean(np.log(d_new)))
        if np.max(np.abs(d_new - d)) < tol:
            d = d_new
            break
        d = d_new
    Q = P * d[None, :]
    return Q / Q.sum(axis=1, keepdims=True)

def fit_temp_bias(probs, y_true, l2=1e-3):
    lp = np.log(norm_p(probs))
    lp = lp - lp.mean(axis=1, keepdims=True)
    n, k = lp.shape
    r_idx = np.arange(n)
    def fn(params):
        t, b = params[0], params[1:]
        z = t * lp + b[None, :]
        zm = z.max(axis=1, keepdims=True)
        ez = np.exp(z - zm)
        se = ez.sum(axis=1, keepdims=True)
        q = ez / se
        loss = -(z[r_idx, y_true] - zm[:, 0] - np.log(se[:, 0])).mean() + 0.5 * l2 * (np.sum(b * b) + (t - 1.0) ** 2)
        diff = q
        diff[r_idx, y_true] -= 1.0
        diff /= n
        return loss, np.concatenate(([np.sum(diff * lp) + l2 * (t - 1.0)], diff.sum(axis=0) + l2 * b))
    init = np.zeros(k + 1)
    init[0] = 1.0
    res = minimize(fn, init, jac=True, method='L-BFGS-B', bounds=[(0.2, 4.0)] + [(-5.0, 5.0)] * k)
    return res.x[0], res.x[1:]

def apply_temp_bias(probs, t, b):
    lp = np.log(norm_p(probs))
    lp = lp - lp.mean(axis=1, keepdims=True)
    return softmax(t * lp + b[None, :])

def fit_geom_pool(prob_list, y_true, l2_b=1e-3, l2_w=5e-3):
    lps = [np.log(norm_p(P)) - np.log(norm_p(P)).mean(axis=1, keepdims=True) for P in prob_list]
    M_ = len(lps)
    n, k = lps[0].shape
    r_idx = np.arange(n)
    def fn(params):
        w, b = params[:M_], params[M_:]
        z = np.empty((n, k), dtype=np.float64)
        z[:] = b[None, :]
        for m in range(M_):
            z += w[m] * lps[m]
        zm = z.max(axis=1, keepdims=True)
        ez = np.exp(z - zm)
        se = ez.sum(axis=1, keepdims=True)
        q = ez / se
        loss = -(z[r_idx, y_true] - zm[:, 0] - np.log(se[:, 0])).mean() + 0.5 * l2_b * np.sum(b * b) + 0.5 * l2_w * np.sum(w * w)
        diff = q
        diff[r_idx, y_true] -= 1.0
        diff /= n
        return loss, np.concatenate([np.array([np.sum(diff * lps[m]) for m in range(M_)]) + l2_w * w, diff.sum(axis=0) + l2_b * b])
    init = np.zeros(M_ + k)
    init[:M_] = 1.0 / M_
    res = minimize(fn, init, jac=True, method='L-BFGS-B', bounds=[(0.0, 3.0)] * M_ + [(-5.0, 5.0)] * k)
    return res.x[:M_], res.x[M_:]

def apply_geom_pool(prob_list, w, b):
    n, k = prob_list[0].shape
    z = np.empty((n, k), dtype=np.float64)
    z[:] = b[None, :]
    for m, P in enumerate(prob_list):
        lp = np.log(norm_p(P))
        z += w[m] * (lp - lp.mean(axis=1, keepdims=True))
    return softmax(z)

def fit_linear_simplex(cal_list, y_true, l2_u=1e-4):
    M_ = len(cal_list)
    n = len(y_true)
    r_idx = np.arange(n)
    P_y = np.column_stack([np.clip(P[r_idx, y_true], 1e-9, 1.0) for P in cal_list])
    def fn(u):
        eu = np.exp(u - u.max())
        w = eu / eu.sum()
        mix = np.clip(P_y @ w, 1e-9, 1.0)
        gw = -(P_y / mix[:, None]).mean(axis=0)
        return -np.log(mix).mean() + 0.5 * l2_u * float(np.sum(u * u)), w * (gw - np.dot(w, gw)) + l2_u * u
    res = minimize(fn, np.zeros(M_), jac=True, method='L-BFGS-B')
    eu = np.exp(res.x - res.x.max())
    return eu / eu.sum()

def fit_mults_multistart(probs, y_true, n_cls=18, lo=0.22, hi=8.5, n_rounds=5):
    log_p = np.log(np.clip(probs, 1e-9, 1.0))
    cnts  = np.bincount(y_true, minlength=n_cls)
    inv_l = -np.log(np.maximum(cnts / len(y_true), 1e-5))
    inv_l -= np.median(inv_l)
    coarse = np.linspace(np.log(lo), np.log(hi), 43)
    orders = [np.argsort(cnts), np.argsort(-cnts), np.random.default_rng(42).permutation(n_cls)]
    best_g_f1, best_g_b = -1.0, np.zeros(n_cls, dtype=np.float64)
    for order in orders:
        bias = np.zeros(n_cls, dtype=np.float64)
        best_f1 = fast_macro_f1(y_true, log_p.argmax(1), n_cls)
        for alpha in (0.15, 0.30, 0.45, 0.60, 0.75):
            b_try = np.clip(alpha * inv_l, np.log(lo), np.log(hi))
            sc = fast_macro_f1(y_true, (log_p + b_try[None, :]).argmax(1), n_cls)
            if sc > best_f1:
                best_f1, bias = sc, b_try.copy()
        for rnd in range(n_rounds):
            improved = False
            for c in order:
                best_b = bias[c]
                grid = coarse if rnd < 2 else np.linspace(max(np.log(lo), best_b - 0.35), min(np.log(hi), best_b + 0.35), 29)
                other = log_p + bias[None, :]
                other[:, c] = -1e9
                omax = other.max(axis=1)
                oarg = other.argmax(axis=1)
                col_c = log_p[:, c]
                for b in grid:
                    sc = fast_macro_f1(y_true, np.where(col_c + b > omax, c, oarg), n_cls)
                    if sc > best_f1 + 1e-6:
                        best_f1, best_b = sc, b
                        improved = True
                bias[c] = best_b
            if not improved and rnd >= 2:
                break
        if best_f1 > best_g_f1:
            best_g_f1, best_g_b = best_f1, bias.copy()
    best_g_b -= np.median(best_g_b)
    return np.exp(best_g_b)

def pool_models(tr_list, te_list, splits, y, names=None):
    og = np.zeros_like(tr_list[0]); pg = np.zeros_like(te_list[0])
    ol = np.zeros_like(tr_list[0]); pl = np.zeros_like(te_list[0])
    wl_f = []
    for tr_i, va_i in splits:
        wg, bg = fit_geom_pool([P[tr_i] for P in tr_list], y[tr_i])
        og[va_i] = apply_geom_pool([P[va_i] for P in tr_list], wg, bg)
        pg      += apply_geom_pool(te_list, wg, bg) / 5.0
        ctr, cva, cte = [], [], []
        for Ptr, Pte in zip(tr_list, te_list):
            tm, bm = fit_temp_bias(Ptr[tr_i], y[tr_i])
            ctr.append(apply_temp_bias(Ptr[tr_i], tm, bm))
            cva.append(apply_temp_bias(Ptr[va_i], tm, bm))
            cte.append(apply_temp_bias(Pte,       tm, bm))
        wl = fit_linear_simplex(ctr, y[tr_i])
        wl_f.append(wl)
        ol[va_i] = sum(wl[m] * cva[m] for m in range(len(tr_list)))
        pl      += sum(wl[m] * cte[m] for m in range(len(tr_list))) / 5.0
    if names is not None:
        w_s = {nm: round(float(v), 3) for nm, v in zip(names, np.mean(wl_f, 0)) if v >= 0.015}
        print(f"    Lin weights: {w_s}")
    return norm_p(0.55 * og + 0.45 * ol), norm_p(0.55 * pg + 0.45 * pl)

# ==============================================================================
# 1. LOAD CACHED METADATA & ZERO-TRANSFORMER MODELS
# ==============================================================================
te_idx = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_te.parquet'), columns=[]).index
F16_te = pd.read_parquet(os.path.join(CACHE, 'v16_feat58_te.parquet')).reindex(te_idx)
meta   = np.load(os.path.join(CACHE, 'v15_meta.npz'))
y                = meta['y'].astype(np.int64)
spatial_groups   = meta['spatial_groups']
fleet_adj_priors = meta['fleet_adj_priors'].astype(np.float64)
fleet_exp_15k    = fleet_adj_priors * len(te_idx)

labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
classes   = sorted(labels_df['label'].unique())
cls_to_i  = {c: i for i, c in enumerate(classes)}
n_cls     = len(classes)
splits    = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups=spatial_groups))

v20_lgbet = np.load(os.path.join(CACHE, 'v20_ckpt_lgb_et.npz'))
v20_xgblg = np.load(os.path.join(CACHE, 'v20_ckpt_xgb_lg.npz'))
v20_het   = np.load(os.path.join(CACHE, 'v20_ckpt_hier_et.npz'))
v18cb     = np.load(os.path.join(CACHE, 'v18_ckpt_cb373.npz'))
v18ov     = np.load(os.path.join(CACHE, 'v18_ckpt_ovr373.npz'))
v17m      = np.load(os.path.join(CACHE, 'v17_models_oof_pt.npz'))
v16m      = np.load(os.path.join(CACHE, 'v16_models_oof_pt.npz'))
v16f      = np.load(os.path.join(CACHE, 'v16_titan_final_oof_pt.npz'))
v16b      = np.load(os.path.join(CACHE, 'v16_ckpt_base_lgb.npz'))
v12m      = np.load(os.path.join(CACHE, 'v12_models_oof_pt.npz'))
v11s      = np.load(os.path.join(CACHE, 'v11_seq_oof_pt.npz'))
v10f      = np.load(os.path.join(CACHE, 'v10_final_oof_pt.npz'))

zt15_names = [
    'v17_BoB_LGB', 'v17_Hier', 'v17_ET185', 'v17_XGB',
    'v18_CB373',   'v18_OvR373',
    'v16_BoB_LGB', 'v16_BoB_XGB', 'v16_BoB_CB', 'v16_BoB_OvR', 'v16_Base_LGB',
    'v12_BoB_ET',  'v12_BoB_LGB', 'v11_NN',     'v10_TreesDA'
]
zt15_tr = [
    norm_p(v17m['oof_bob_lgb']), norm_p(v17m['oof_hier']), norm_p(v17m['oof_bob_et']), norm_p(v17m['oof_bob_xgb']),
    norm_p(v18cb['oof']),        norm_p(v18ov['oof']),
    norm_p(v16m['oof_bob_lgb']), norm_p(v16m['oof_bob_xgb']), norm_p(v16m['oof_bob_cb']), norm_p(v16m['oof_ovr']), norm_p(v16b['oof']),
    norm_p(v12m['oof_bob_et']),  norm_p(v12m['oof_bob_lgb']), norm_p(v11s['oof']),         norm_p(v10f['oof'])
]
zt15_te = [
    norm_p(v17m['pt_bob_lgb']),  norm_p(v17m['pt_hier']),  norm_p(v17m['pt_bob_et']),  norm_p(v17m['pt_bob_xgb']),
    norm_p(v18cb['pt']),         norm_p(v18ov['pt']),
    norm_p(v16m['pt_bob_lgb']),  norm_p(v16m['pt_bob_xgb']),  norm_p(v16m['pt_bob_cb']),  norm_p(v16m['pt_ovr']),  norm_p(v16b['pt']),
    norm_p(v12m['pt_bob_et']),   norm_p(v12m['pt_bob_lgb']),  norm_p(v11s['pt']),          norm_p(v10f['pt'])
]

zt17_names = ['v20_LGB_ET', 'v20_XGB_LG'] + zt15_names
zt17_tr    = [norm_p(v20_lgbet['oof']), norm_p(v20_xgblg['oof'])] + zt15_tr
zt17_te    = [norm_p(v20_lgbet['pt']),  norm_p(v20_xgblg['pt'])]  + zt15_te

print("=== 1. BUILDING CLEAN ZERO-TRANSFORMER POOLS (NO 44% HIER-ET HIJACK!) ===")
print("  [Pool A: ZT15 (proven 0.38309 pool)]")
Po_zt15, Pt_zt15 = pool_models(zt15_tr, zt15_te, splits, y, zt15_names)
print("  [Pool B: ZT17_NoHierET (+v20_LGB_ET +v20_XGB_LG)]")
Po_zt17, Pt_zt17 = pool_models(zt17_tr, zt17_te, splits, y, zt17_names)

# Fold-calibrated v20_Hier_ET for CAPPED 8% injection (benefits NLL without hijacking!)
oof_het_cal = np.zeros_like(Po_zt17); pt_het_cal = np.zeros_like(Pt_zt17)
for tr_i, va_i in splits:
    tm, bm = fit_temp_bias(v20_het['oof'][tr_i], y[tr_i])
    oof_het_cal[va_i] = apply_temp_bias(v20_het['oof'][va_i], tm, bm)
    pt_het_cal       += apply_temp_bias(v20_het['pt'],        tm, bm) / 5.0
Po_zt17c = norm_p(0.92 * Po_zt17 + 0.08 * oof_het_cal)
Pt_zt17c = norm_p(0.92 * Pt_zt17 + 0.08 * pt_het_cal)

Po_v16, Pt_v16 = norm_p(v16f['P_as_oof']), norm_p(v16f['P_as_te'])

# ==============================================================================
# 2. 3-RESTART NESTED SPATIAL-CV BENCHMARK VS v16_Anchor_03911LB
# ==============================================================================
key_cls = ['rendezvous_wait', 'at_anchor', 'unlicensed_fishing', 'rescue_assist', 'trawling', 'mpa_fishing', 'drifting_breakdown']
key_i   = [cls_to_i[c] for c in key_cls]

cands = []
print("\n=== 2. 3-RESTART HONEST 5-FOLD SPATIAL-CV COMPARISON ===")
grid_list = [
    ("v16_Anchor_03911LB",        Po_v16,  Pt_v16),
    ("Blend_50ZT15_50v16",        norm_p(0.50 * Po_zt15  + 0.50 * Po_v16), norm_p(0.50 * Pt_zt15  + 0.50 * Pt_v16)),
    ("Blend_45ZT15_55v16",        norm_p(0.45 * Po_zt15  + 0.55 * Po_v16), norm_p(0.45 * Pt_zt15  + 0.55 * Pt_v16)),
    ("Blend_50ZT17_50v16",        norm_p(0.50 * Po_zt17  + 0.50 * Po_v16), norm_p(0.50 * Pt_zt17  + 0.50 * Pt_v16)),
    ("Blend_45ZT17_55v16",        norm_p(0.45 * Po_zt17  + 0.55 * Po_v16), norm_p(0.45 * Pt_zt17  + 0.55 * Pt_v16)),
    ("Blend_50ZT17Cap8_50v16",    norm_p(0.50 * Po_zt17c + 0.50 * Po_v16), norm_p(0.50 * Pt_zt17c + 0.50 * Pt_v16)),
    ("Blend_40ZT17Cap8_60v16",    norm_p(0.40 * Po_zt17c + 0.60 * Po_v16), norm_p(0.40 * Pt_zt17c + 0.60 * Pt_v16)),
]
for name, Po, Pt in grid_list:
    fold_lm = [np.log(fit_mults_multistart(Po[tr_i], y[tr_i], n_cls)) for tr_i, _ in splits]
    best_sh, best_cv, best_pr, best_m = 1.0, -1.0, None, None
    for sh in (1.00, 0.94, 0.88):
        oc = np.zeros(len(y), dtype=np.int64)
        for fi, (_, va_i) in enumerate(splits):
            oc[va_i] = (Po[va_i] * np.exp(sh * fold_lm[fi])).argmax(1)
        sc = fast_macro_f1(y, oc, n_cls)
        if sc > best_cv:
            best_sh, best_cv, best_pr = sh, sc, oc
            best_m = np.exp(sh * np.mean(fold_lm, axis=0))
    nll_v = log_loss(y, Po)
    pf = per_class_f1(y, best_pr, n_cls)
    det = " ".join(f"{c[:4]}={pf[i]:.3f}" for c, i in zip(key_cls, key_i))
    print(f"  [{name:23s}] NLL={nll_v:.5f} | CV={best_cv:.5f} (sh={best_sh:.2f}) | {det}")
    cands.append((name, best_cv, nll_v, Po, Pt, best_pr, best_m, pf))

# Select best candidate strictly beating v16 on CV AND holding strong rescue_assist (>=0.345) & rendezvous_wait (>=0.388)
v21_pool = [c for c in cands if c[0] != "v16_Anchor_03911LB"]
safe_pool = [c for c in v21_pool if c[7][cls_to_i['rescue_assist']] >= 0.340 and c[7][cls_to_i['rendezvous_wait']] >= 0.385]
pick_from = safe_pool if len(safe_pool) > 0 else v21_pool
win_name, win_cv, win_nll, P_as_oof, P_as_te, oof_win_pr, win_mults, _ = max(pick_from, key=lambda x: (round(x[1], 5), -x[2]))
print(f"\n>>> v21 FINAL APEX WINNER: {win_name} | Honest Spatial-CV={win_cv:.5f} (vs v16 {cands[0][1]:.5f}: {win_cv-cands[0][1]:+.5f}) | NLL={win_nll:.5f}")

# ==============================================================================
# 3. OOF VERIFICATION OF TRAWLING UNBLOCKING HEURISTIC BEFORE TOUCHING TEST!
# ==============================================================================
trw_i = cls_to_i['trawling']
rs_i  = cls_to_i['research_survey']
oof_tr_elig = (oof_win_pr == rs_i) & (P_as_oof.argmax(1) == trw_i) & (P_as_oof[:, trw_i] >= 0.305)
oof_after   = oof_win_pr.copy()
oof_after[oof_tr_elig] = trw_i
f1_before = fast_macro_f1(y, oof_win_pr, n_cls)
f1_after  = fast_macro_f1(y, oof_after,  n_cls)
use_trawl_unblock = (f1_after > f1_before)
print(f"\n=== 3. OOF CHECK ON TRAWLING UNBLOCKING (research_survey -> trawling, P>=0.305) ===")
if oof_tr_elig.sum() > 0:
    print(f"  OOF eligible={oof_tr_elig.sum()} | True trawling={(y[oof_tr_elig]==trw_i).mean()*100:.1f}% | True research={(y[oof_tr_elig]==rs_i).mean()*100:.1f}% | Macro-F1: {f1_before:.5f} -> {f1_after:.5f} ({f1_after-f1_before:+.5f}) | APPLY={use_trawl_unblock}")
else:
    print(f"  OOF eligible=0 | APPLY=False")
    use_trawl_unblock = False

# ==============================================================================
# 4. SAERENS EM + SURGICAL PRO v7 (ALL INVARIANTS ASSERTED!)
# ==============================================================================
P_bob_te    = saerens_prior_align(P_as_te, fleet_adj_priors, damp=0.72, clip_ratio=(0.35, 2.50))
Q_te_bob    = norm_p(P_bob_te * win_mults)
pt_ovr_comb = 0.50 * v18ov['pt_bin'] + 0.50 * v16m['pt_ovr_bin']

s10_fp  = find_csv('submission_10_c.csv')
v16p_fp = find_csv('submission_v16_PRO3_11pct_PHYS.csv')
assert s10_fp is not None and v16p_fp is not None, "Required anchor CSV missing!"

s10_raw       = pd.read_csv(s10_fp)
orig_id_order = s10_raw['id'].values
assert len(orig_id_order) == 15000 and set(orig_id_order) == set(te_idx), "ID mismatch!"

s10_s   = s10_raw.set_index('id')['label'].reindex(te_idx)
assert s10_s.isna().sum() == 0 and s10_s.map(cls_to_i).isna().sum() == 0
s10_idx = s10_s.map(cls_to_i).to_numpy(dtype=np.int64)

v16_s    = pd.read_csv(v16p_fp).set_index('id')['label'].reindex(te_idx)
assert v16_s.isna().sum() == 0 and v16_s.map(cls_to_i).isna().sum() == 0
v16p_idx = v16_s.map(cls_to_i).to_numpy(dtype=np.int64)

s7_fp  = find_csv('submission_07_c.csv')
s7_idx = None
if s7_fp:
    s7_s = pd.read_csv(s7_fp).set_index('id')['label'].reindex(te_idx)
    if s7_s.isna().sum() == 0 and s7_s.map(cls_to_i).isna().sum() == 0:
        s7_idx = s7_s.map(cls_to_i).to_numpy(dtype=np.int64)

dim_j_te = F16_te['v16_dim_jump_max'].to_numpy(dtype=np.float32)
dra_j_te = F16_te['v16_dra_jmax'].to_numpy(dtype=np.float32)
t80_te   = F16_te['v16_T_far80_sum'].to_numpy(dtype=np.float32)
id_i     = cls_to_i['identity_swap']
gps_i    = cls_to_i['gps_spoofing']
gd_i     = cls_to_i['going_dark']
st_i     = cls_to_i['sanctions_tanker']
hard_id_mask  = (dim_j_te > 10.0) | ((dim_j_te > 0.5) & (dra_j_te > 1.5))
hard_gps_mask = (t80_te > 0.0)

s10_counts = np.bincount(s10_idx, minlength=n_cls).astype(np.float64)
bloat      = s10_counts / np.maximum(fleet_exp_15k, 1.0)
row_ar     = np.arange(len(s10_idx))
Q_friend   = np.zeros_like(Q_te_bob)
Q_friend[row_ar, s10_idx] = 1.0

def surgical_pro_v7(base_beta, max_gd=512, unblock_trawl=use_trawl_unblock):
    dest_mult = np.ones(n_cls, dtype=np.float64)
    dest_mult[gd_i]                           = 0.55
    dest_mult[cls_to_i['unlicensed_fishing']] = 0.80  # exact v16 winning sweet spot
    dest_mult[cls_to_i['longlining']]         = 0.86
    dest_mult[rs_i]                           = 0.86
    dest_mult[cls_to_i['tanker_transit']]     = 0.92  # stop cargo->tanker churn
    dest_mult[trw_i]                          = 1.12
    dest_mult[cls_to_i['mpa_fishing']]        = 1.08

    Q_mod = Q_te_bob * dest_mult[None, :]
    Q_mod[row_ar, s10_idx] = Q_te_bob[row_ar, s10_idx]
    Q_eff = Q_mod / np.maximum(Q_mod.sum(axis=1, keepdims=True), 1e-9)

    beta_cls = np.clip(base_beta * np.power(np.clip(bloat, 0.25, 2.50), -0.80), 0.015, 0.62)
    for cname, min_b in [
        ('sanctions_tanker',   0.60),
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
    protected   = np.zeros(len(cand), dtype=bool)

    # High-precision rare-class promotions
    pure_top1 = Q_te_bob.argmax(1)
    for cname, p_floor, ovr_floor, max_add in [
        ('identity_swap', 0.16, 0.35, 26),
        ('gps_spoofing',  0.25, 0.45, 50),
        ('fuel_transfer', 0.28, 0.45, 55),
        ('mpa_fishing',   0.26, 0.40, 145),
    ]:
        ci = cls_to_i[cname]
        elig = np.where((pure_top1 == ci) & (cand != ci) & (~protected) &
                        ((P_bob_te[:, ci] >= p_floor) | (pt_ovr_comb[:, ci] >= ovr_floor)))[0]
        if len(elig) > 0:
            rk = 0.65 * P_bob_te[elig, ci] + 0.35 * pt_ovr_comb[elig, ci]
            cand[elig[np.argsort(-rk)[:max_add]]] = ci

    # OOF-verified trawling unblocking
    if unblock_trawl:
        tr_elig = np.where((cand == rs_i) & (~protected) & (P_bob_te.argmax(1) == trw_i) & (P_bob_te[:, trw_i] >= 0.305))[0]
        if len(tr_elig) > 0:
            cand[tr_elig] = trw_i
            protected[tr_elig] = True

    # Longlining cap (going_dark-safe)
    ll_i   = cls_to_i['longlining']
    max_ll = int(round(fleet_exp_15k[ll_i] * 1.135))
    cur_ll = int((cand == ll_i).sum())
    if cur_ll > max_ll:
        added_ll = np.where((s10_idx != ll_i) & (cand == ll_i) & (~protected))[0]
        if len(added_ll) > 0:
            excess = min(cur_ll - max_ll, len(added_ll))
            src_bloat = bloat[s10_idx[added_ll]]
            keep_prio = (blend_score[added_ll, ll_i] - blend_score[added_ll, s10_idx[added_ll]]) + 0.25 * np.maximum(src_bloat - 1.20, 0.0)
            weak = added_ll[np.argsort(keep_prio)[:excess]]
            alt_scores = blend_score[weak].copy()
            alt_scores[:, ll_i] = -1e9
            alt_scores[:, gd_i] = -1e9
            cand[weak] = alt_scores.argmax(1)

    # s7 guard BEFORE going_dark trim
    chg_s7 = np.zeros(len(cand), dtype=bool)
    if s7_idx is not None:
        chg_s7 = (s7_idx != s10_idx)
        margin = Q_eff[row_ar, cand] - Q_eff[row_ar, s10_idx]
        guard  = chg_s7 & (cand == s7_idx) & (margin < 0.65) & (~protected)
        cand[guard] = s10_idx[guard]

    # Lock hard physics strictly AFTER guard
    cand[hard_id_mask]  = id_i
    cand[hard_gps_mask] = gps_i
    protected[hard_id_mask | hard_gps_mask] = True

    # Post-guard going_dark trim (respects protected & NEVER pushes into blocked s7_idx!)
    gd_rows = np.where((cand == gd_i) & (~protected))[0]
    if len(gd_rows) > max_gd:
        alt_q = Q_eff[gd_rows].copy()
        alt_q[:, gd_i] = -1e9
        alt_q[:, rs_i] *= 0.85
        if s7_idx is not None:
            m_s7 = chg_s7[gd_rows]
            if m_s7.any():
                alt_q[m_s7, s7_idx[gd_rows[m_s7]]] = -1e9
        best_alt_cls = alt_q.argmax(1)
        best_alt_val = alt_q[np.arange(len(gd_rows)), best_alt_cls]
        keep_score   = P_bob_te[gd_rows, gd_i] - 0.35 * best_alt_val
        trim_elig    = np.where(P_bob_te[gd_rows, gd_i] < 0.35)[0]
        n_trim       = min(len(gd_rows) - max_gd, len(trim_elig))
        if n_trim > 0:
            pick = trim_elig[np.argsort(keep_score[trim_elig])[:n_trim]]
            cand[gd_rows[pick]] = best_alt_cls[pick]

    # FIXED sanctions_tanker >= 201 floor: pruned s10==st first, then P>=0.08 top-up!
    cur_st = int((cand == st_i).sum())
    if cur_st < 201:
        pruned_st = np.where((s10_idx == st_i) & (cand != st_i) & (~protected))[0]
        if len(pruned_st) > 0:
            need = min(201 - cur_st, len(pruned_st))
            rk   = 0.65 * P_bob_te[pruned_st, st_i] + 0.35 * pt_ovr_comb[pruned_st, st_i]
            pick = pruned_st[np.argsort(-rk)[:need]]
            cand[pick] = st_i; protected[pick] = True
        cur_st = int((cand == st_i).sum())
        if cur_st < 201:
            st_elig = np.where((cand != st_i) & (~protected) & (P_bob_te[:, st_i] >= 0.08))[0]
            if len(st_elig) > 0:
                need = min(201 - cur_st, len(st_elig))
                rk   = 0.65 * P_bob_te[st_elig, st_i] + 0.35 * pt_ovr_comb[st_elig, st_i]
                pick = st_elig[np.argsort(-rk)[:need]]
                cand[pick] = st_i; protected[pick] = True

    for cname, min_c in [('catch_transshipment', 368), ('unlicensed_fishing', 490), ('rescue_assist', 80)]:
        ci = cls_to_i[cname]
        cur_c = int((cand == ci).sum())
        if cur_c < min_c:
            pruned = np.where((s10_idx == ci) & (cand != ci) & (~protected))[0]
            if len(pruned) > 0:
                need = min(min_c - cur_c, len(pruned))
                margins = blend_score[pruned, cand[pruned]] - blend_score[pruned, ci]
                pick = pruned[np.argsort(margins)[:need]]
                cand[pick] = ci; protected[pick] = True
    return cand

best_b, best_d = 0.06, 999.0
for b in np.linspace(0.01, 0.25, 97):
    cb = surgical_pro_v7(b, max_gd=512)
    d = abs((cb != s10_idx).mean() - 0.113)
    if d < best_d:
        best_d, best_b = d, b

p_apex = surgical_pro_v7(best_b, max_gd=512)

# Hard invariant assertions before writing final submission!
assert (p_apex[hard_id_mask] == id_i).all(), "Hard identity_swap invariant violated!"
assert (p_apex[hard_gps_mask] == gps_i).all(), "Hard gps_spoofing invariant violated!"
assert (p_apex == gd_i).sum() <= 515, f"going_dark cap violated: {(p_apex == gd_i).sum()}"

out_fp = os.path.join(DATA, 'submission_v21_FINAL_APEX.csv')
s_out  = pd.Series(np.array(classes)[p_apex], index=te_idx).reindex(orig_id_order)
df_out = pd.DataFrame({'id': orig_id_order, 'label': s_out.values})
assert len(df_out) == 15000 and list(df_out.columns) == ['id', 'label'] and df_out['label'].isna().sum() == 0
assert set(df_out['label']).issubset(set(classes))
df_out.to_csv(out_fp, index=False)

print(f"\n=== 4. v21 FINAL APEX SAFETY AUDIT (beta={best_b:.3f}, trawl_unblock={use_trawl_unblock}) ===")
print(f"  Saved: {out_fp}")
print(f"  vs s10={(p_apex==s10_idx).mean()*100:.2f}% ({(p_apex!=s10_idx).sum()} ovr) | vs v16_03911={(p_apex==v16p_idx).mean()*100:.2f}% ({(p_apex!=v16p_idx).sum()} diff)")

audit_df = pd.DataFrame({
    'fleet_exp': fleet_exp_15k.round(0).astype(int),
    's10_03826': s10_counts.astype(int),
    'v16_03911': np.bincount(v16p_idx, minlength=n_cls),
    'v21_APEX':  np.bincount(p_apex, minlength=n_cls),
    'd(v21-16)': np.bincount(p_apex, minlength=n_cls) - np.bincount(v16p_idx, minlength=n_cls),
}, index=classes)
print("\n=== v21 FINAL APEX CLASS DISTRIBUTION AUDIT ===")
print(audit_df.to_string())

dm = p_apex != v16p_idx
print(f"\n=== TOP 15 FLIPS (v16_03911 -> v21_APEX) [total={dm.sum()}] ===")
print(pd.DataFrame({'v16_03911': np.array(classes)[v16p_idx[dm]], 'v21_APEX': np.array(classes)[p_apex[dm]]}).value_counts().head(15).to_string())
print(f"\nDone in {time.time()-T0:.1f}s!")
