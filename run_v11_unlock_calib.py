r"""
Dark Fleet Round 2 - v11 AUDITED Bayes Post-Processing & Strict Nested Meta-Stack (~25s)
Exact 3-Stage Bayes Pipeline:
  Stage A: Strict 5-Fold Spatial-CV NLL Pooling (Joint Geometric Pool, Calibrated Linear Pool,
           Scaled L2 Meta-Stacker, and Nested 3-Way Hybrid) -> True Calibrated Posteriors P_AS(y|x)
  Stage B: Saerens-Latinne-Decaestecker (2002) EM Prior-Shift Alignment on P_AS -> True BoB Posteriors P_BoB(y|x)
  Stage C: Fast Vectorized Wide Log-Space Macro-F1 Multipliers ([0.25 .. 8.0]) with Nested Shrinkage -> Decision Scores

Save in: D:\ml project round 2\run_v11_unlock_calib.py
Run: & "C:\Users\NISHI\AppData\Local\Programs\Python\Python311\python.exe" -u "D:\ml project round 2\run_v11_unlock_calib.py" 2>&1 | Tee-Object -FilePath "D:\ml project round 2\v11_unlock_log.txt"
"""
import os, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, classification_report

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

# ==============================================================================
# 1. LOAD SAVED PROBABILITIES, PAIR-SYNCED FOLDS & LAPLACE-SMOOTHED FLEET PRIORS
# ==============================================================================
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
assert not np.isnan(y).any(), "Missing labels in train_labels.csv!"

# Exact Pair-Synced Spatial-CV Folds (identical to v6/v10/v11)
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

gkf    = GroupKFold(n_splits=5)
splits = list(gkf.split(X_tr_kin, y, groups=spatial_groups))

# Laplace-smoothed Bay of Bengal fleet-adjusted priors (safe for rare/unseen vessel types)
train_priors = np.bincount(y, minlength=n_cls).astype(np.float64) / len(y)
vt_tr = vessels_i['vessel_type'].reindex(X_tr_kin.index).fillna('NONE')
vt_te = vessels_i['vessel_type'].reindex(X_te_kin.index).fillna('NONE')
ct_vt = pd.crosstab(vt_tr, pd.Series(y, index=X_tr_kin.index)).reindex(columns=range(n_cls), fill_value=0).astype(np.float64)
alpha_lap = 10.0
p_c_given_vt = pd.DataFrame(
    (ct_vt.values + alpha_lap * train_priors[None, :]) / (ct_vt.values.sum(axis=1, keepdims=True) + alpha_lap),
    index=ct_vt.index, columns=range(n_cls)
)
fleet_adj_priors = np.zeros(n_cls, dtype=np.float64)
for vt, frac in vt_te.value_counts(normalize=True).items():
    fleet_adj_priors += frac * (p_c_given_vt.loc[vt].values if vt in p_c_given_vt.index else train_priors)
fleet_adj_priors /= fleet_adj_priors.sum()

# Load & sanitize saved OOF/Test probability matrices
v11_d = np.load(os.path.join(CACHE, 'v11_seq_oof_pt.npz'))
v10_d = np.load(os.path.join(CACHE, 'v10_final_oof_pt.npz'))
v6_fp = os.path.join(CACHE, 'v6_master_oof_pt.npz')
v6_d  = np.load(v6_fp) if os.path.exists(v6_fp) else None

model_names = ['v11_NN', 'v11_Aux', 'v10_TreesDA']
tr_mods     = [norm_p(v11_d['oof']), norm_p(v11_d['oof_aux']), norm_p(v10_d['oof'])]
te_mods     = [norm_p(v11_d['pt']),  norm_p(v11_d['pt_aux']),  norm_p(v10_d['pt'])]

if v6_d is not None and v6_d['oof'].shape == tr_mods[0].shape and v6_d['pt'].shape == te_mods[0].shape:
    model_names.append('v6_Anchor')
    tr_mods.append(norm_p(v6_d['oof']))
    te_mods.append(norm_p(v6_d['pt']))

for nm, P in zip(model_names, tr_mods):
    assert P.shape == (len(y), n_cls), f"Shape mismatch in {nm}: {P.shape}"
    print(f"  [Base] {nm:12s}: Raw Macro-F1={fast_macro_f1(y, P.argmax(1), n_cls):.5f} | Raw NLL={log_loss(y, P):.5f}")

# ==============================================================================
# 2. STAGE A: STRICT NESTED NLL POOLING -> TRUE CALIBRATED POSTERIORS P_AS(y|x)
# ==============================================================================
def fit_geom_pool(prob_list, y_true, l2_b=1e-3, l2_w=1e-3):
    lps = []
    for P in prob_list:
        lp = np.log(norm_p(P))
        lps.append(lp - lp.mean(axis=1, keepdims=True))
    M = len(lps)
    n, k = lps[0].shape
    row_idx = np.arange(n)

    def nll_and_grad(params):
        w, b = params[:M], params[M:]
        z = np.empty((n, k), dtype=np.float64)
        z[:] = b[None, :]
        for m in range(M):
            z += w[m] * lps[m]
        zm = z.max(axis=1, keepdims=True)
        ez = np.exp(z - zm)
        se = ez.sum(axis=1, keepdims=True)
        q  = ez / se
        loss = -(z[row_idx, y_true] - zm[:, 0] - np.log(se[:, 0])).mean()
        loss += 0.5 * l2_b * np.sum(b * b) + 0.5 * l2_w * np.sum(w * w)
        diff = q
        diff[row_idx, y_true] -= 1.0
        diff /= n
        gw = np.array([np.sum(diff * lps[m]) for m in range(M)]) + l2_w * w
        gb = diff.sum(axis=0) + l2_b * b
        return loss, np.concatenate([gw, gb])

    init = np.zeros(M + k, dtype=np.float64)
    init[:M] = 1.0 / M
    bounds = [(0.0, 4.0)] * M + [(-5.0, 5.0)] * k
    res = minimize(nll_and_grad, init, jac=True, method='L-BFGS-B', bounds=bounds)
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
    lp = np.log(norm_p(probs))
    lp = lp - lp.mean(axis=1, keepdims=True)
    n, k = lp.shape
    row_idx = np.arange(n)

    def fn(params):
        t, b = params[0], params[1:]
        z  = t * lp + b[None, :]
        zm = z.max(axis=1, keepdims=True)
        ez = np.exp(z - zm)
        se = ez.sum(axis=1, keepdims=True)
        q  = ez / se
        loss = -(z[row_idx, y_true] - zm[:, 0] - np.log(se[:, 0])).mean() + 0.5 * l2 * (np.sum(b * b) + (t - 1.0) ** 2)
        diff = q
        diff[row_idx, y_true] -= 1.0
        diff /= n
        return loss, np.concatenate(([np.sum(diff * lp) + l2 * (t - 1.0)], diff.sum(axis=0) + l2 * b))

    init = np.zeros(k + 1, dtype=np.float64); init[0] = 1.0
    res = minimize(fn, init, jac=True, method='L-BFGS-B', bounds=[(0.2, 4.0)] + [(-5.0, 5.0)] * k)
    return res.x[0], res.x[1:]

def apply_temp_bias(probs, t, b):
    lp = np.log(norm_p(probs))
    lp = lp - lp.mean(axis=1, keepdims=True)
    return softmax(t * lp + b[None, :])

def fit_linear_simplex(cal_list, y_true):
    M = len(cal_list)
    n = len(y_true)
    row_idx = np.arange(n)
    P_y = np.column_stack([np.clip(P[row_idx, y_true], 1e-9, 1.0) for P in cal_list])

    def fn(u):
        eu  = np.exp(u - u.max())
        w   = eu / eu.sum()
        mix = np.clip(P_y @ w, 1e-9, 1.0)
        loss = -np.log(mix).mean()
        g_w  = -(P_y / mix[:, None]).mean(axis=0)
        g_u  = w * (g_w - np.dot(w, g_w))
        return loss, g_u

    res = minimize(fn, np.zeros(M, dtype=np.float64), jac=True, method='BFGS')
    eu = np.exp(res.x - res.x.max())
    return eu / eu.sum()

# 2A. Strict 5-Fold Joint Geometric Pool + Calibrated Linear Pool
oof_geo = np.zeros((len(y), n_cls), dtype=np.float64)
pt_geo  = np.zeros((len(X_te_kin), n_cls), dtype=np.float64)
oof_lin = np.zeros((len(y), n_cls), dtype=np.float64)
pt_lin  = np.zeros((len(X_te_kin), n_cls), dtype=np.float64)
w_g_folds, w_l_folds = [], []

for tr_i, va_i in splits:
    w_g, b_g = fit_geom_pool([P[tr_i] for P in tr_mods], y[tr_i])
    w_g_folds.append(w_g)
    oof_geo[va_i] = apply_geom_pool([P[va_i] for P in tr_mods], w_g, b_g)
    pt_geo       += apply_geom_pool(te_mods, w_g, b_g) / 5.0

    cal_tr, cal_va, cal_te = [], [], []
    for P_tr, P_te in zip(tr_mods, te_mods):
        t_m, b_m = fit_temp_bias(P_tr[tr_i], y[tr_i])
        cal_tr.append(apply_temp_bias(P_tr[tr_i], t_m, b_m))
        cal_va.append(apply_temp_bias(P_tr[va_i], t_m, b_m))
        cal_te.append(apply_temp_bias(P_te,       t_m, b_m))
    w_l = fit_linear_simplex(cal_tr, y[tr_i])
    w_l_folds.append(w_l)
    oof_lin[va_i] = sum(w_l[m] * cal_va[m] for m in range(len(tr_mods)))
    pt_lin       += sum(w_l[m] * cal_te[m] for m in range(len(tr_mods))) / 5.0

print(f"\n[Pool 1: Joint Geom]   weights={dict(zip(model_names, np.round(np.mean(w_g_folds, 0), 3)))} | NLL={log_loss(y, oof_geo):.5f}")
print(f"[Pool 2: Calib Linear] weights={dict(zip(model_names, np.round(np.mean(w_l_folds, 0), 3)))} | NLL={log_loss(y, oof_lin):.5f}")

# 2B. Strict 5-Fold Scaled True-Posterior L2 Meta-Stacker (select C strictly by Spatial-CV NLL)
def build_meta_X(prob_list):
    feats = []
    for P in prob_list:
        Pc  = norm_p(P)
        lp  = np.log(Pc)
        lp  = lp - lp.mean(axis=1, keepdims=True)
        ent = -(Pc * np.log(Pc)).sum(axis=1, keepdims=True)
        feats.extend([lp, Pc, ent])
    return np.hstack(feats).astype(np.float32)

Xm_tr = build_meta_X(tr_mods)
Xm_te = build_meta_X(te_mods)

best_C, best_nll, oof_meta, pt_meta = 0.01, 999.0, None, None
for C_val in (0.002, 0.006, 0.015, 0.04):
    om = np.zeros((len(y), n_cls), dtype=np.float64)
    pm = np.zeros((len(X_te_kin), n_cls), dtype=np.float64)
    for tr_i, va_i in splits:
        sc  = StandardScaler()
        Xtr_s = sc.fit_transform(Xm_tr[tr_i])
        Xva_s = sc.transform(Xm_tr[va_i])
        Xte_s = sc.transform(Xm_te)
        clf = LogisticRegression(C=C_val, max_iter=500)
        clf.fit(Xtr_s, y[tr_i])
        om[va_i] = clf.predict_proba(Xva_s)
        pm      += clf.predict_proba(Xte_s) / 5.0
    nll_v = log_loss(y, om)
    print(f"  [L2 Meta C={C_val:.3f}] NLL={nll_v:.5f} | Uncalibrated F1={fast_macro_f1(y, om.argmax(1), n_cls):.5f}")
    if nll_v < best_nll:
        best_C, best_nll, oof_meta, pt_meta = C_val, nll_v, om, pm

# 2C. Strict 5-Fold Simplex Hybrid of (GeomPool, LinearPool, L2_Meta) - zero full-OOF peeking!
oof_hyb = np.zeros((len(y), n_cls), dtype=np.float64)
pt_hyb  = np.zeros((len(X_te_kin), n_cls), dtype=np.float64)
w_h_folds = []
for tr_i, va_i in splits:
    wh = fit_linear_simplex([oof_geo[tr_i], oof_lin[tr_i], oof_meta[tr_i]], y[tr_i])
    w_h_folds.append(wh)
    oof_hyb[va_i] = wh[0] * oof_geo[va_i] + wh[1] * oof_lin[va_i] + wh[2] * oof_meta[va_i]
    pt_hyb       += (wh[0] * pt_geo + wh[1] * pt_lin + wh[2] * pt_meta) / 5.0
print(f"[Pool 4: 3-Way Hybrid] weights=(Geom:{np.mean(w_h_folds,0)[0]:.2f}, Lin:{np.mean(w_h_folds,0)[1]:.2f}, Meta:{np.mean(w_h_folds,0)[2]:.2f}) | NLL={log_loss(y, oof_hyb):.5f}")

# ==============================================================================
# 3. STAGE C (EVAL ON ARABIAN SEA OOF): FAST WIDE LOG-SPACE NESTED CALIBRATION
# ==============================================================================
def fit_mults_wide_fast(probs, y_true, lo=0.25, hi=8.0, n_rounds=4):
    log_p  = np.log(np.clip(probs, 1e-9, 1.0))
    counts = np.bincount(y_true, minlength=n_cls)
    bias   = np.zeros(n_cls, dtype=np.float64)
    best_f1 = fast_macro_f1(y_true, log_p.argmax(1), n_cls)

    # Warm-start from inverse-prior power family to escape local optima cleanly
    inv_log = -np.log(np.maximum(counts / len(y_true), 1e-5))
    inv_log -= np.median(inv_log)
    for alpha in (0.15, 0.30, 0.45, 0.60, 0.75):
        b_try = np.clip(alpha * inv_log, np.log(lo), np.log(hi))
        sc = fast_macro_f1(y_true, (log_p + b_try[None, :]).argmax(1), n_cls)
        if sc > best_f1:
            best_f1, bias = sc, b_try.copy()

    coarse = np.linspace(np.log(lo), np.log(hi), 41)
    order  = np.argsort(counts)  # rarest classes first

    for rnd in range(n_rounds):
        improved = False
        for c in order:
            best_b = bias[c]
            grid = coarse if rnd < 2 else np.linspace(max(np.log(lo), best_b - 0.35), min(np.log(hi), best_b + 0.35), 29)
            other = log_p + bias[None, :]
            other[:, c] = -1e9
            other_max = other.max(axis=1)
            other_arg = other.argmax(axis=1)
            col_c = log_p[:, c]
            for b in grid:
                preds = np.where(col_c + b > other_max, c, other_arg)
                sc = fast_macro_f1(y_true, preds, n_cls)
                if sc > best_f1 + 1e-6:
                    best_f1, best_b = sc, b
                    improved = True
            bias[c] = best_b
        if not improved and rnd >= 2:
            break
    bias -= np.median(bias)
    return np.exp(bias)

def eval_nested_wide(oof_p, name):
    raw_f1 = fast_macro_f1(y, oof_p.argmax(1), n_cls)
    nll_v  = log_loss(y, oof_p)
    fold_log_m = [np.log(fit_mults_wide_fast(oof_p[tr_i], y[tr_i])) for tr_i, _ in splits]
    best_sh, best_cal, best_preds, best_m = 1.0, raw_f1, oof_p.argmax(1), np.ones(n_cls)
    for sh in (1.0, 0.90, 0.80, 0.70, 0.55):
        oof_c = np.zeros(len(y), dtype=np.int64)
        for fold, (_, va_i) in enumerate(splits):
            fm = np.exp(sh * fold_log_m[fold])
            oof_c[va_i] = (oof_p[va_i] * fm).argmax(1)
        sc = fast_macro_f1(y, oof_c, n_cls)
        if sc > best_cal:
            best_sh, best_cal, best_preds = sh, sc, oof_c
            best_m = np.exp(sh * np.mean(fold_log_m, axis=0))
    print(f"  [{name:16s}] NLL={nll_v:.5f} | Posterior F1={raw_f1:.5f}  -->  Wide Nested Macro-F1={best_cal:.5f} (shrink={best_sh:.2f})")
    return best_cal, best_preds, best_m

print("\n=== STRICT NESTED WIDE CALIBRATION COMPARISON (HONEST SPATIAL-CV) ===")
c_geo,  p_geo,  m_geo  = eval_nested_wide(oof_geo,  "Joint Geom Pool")
c_lin,  p_lin,  m_lin  = eval_nested_wide(oof_lin,  "Calib Lin Pool")
c_meta, p_meta, m_meta = eval_nested_wide(oof_meta, f"L2 Meta C={best_C}")
c_hyb,  p_hyb,  m_hyb  = eval_nested_wide(oof_hyb,  "3-Way Hybrid")

cands = [
    ("Joint_Geom_Pool", c_geo,  oof_geo,  pt_geo,  p_geo,  m_geo),
    ("Calib_Lin_Pool",  c_lin,  oof_lin,  pt_lin,  p_lin,  m_lin),
    ("L2_Meta_Stacker", c_meta, oof_meta, pt_meta, p_meta, m_meta),
    ("3Way_Hybrid",     c_hyb,  oof_hyb,  pt_hyb,  p_hyb,  m_hyb),
]
win_name, win_cv, P_as_oof, P_as_te, oof_win_preds, win_mults = max(cands, key=lambda x: x[1])
print(f"\n>>> WINNER: {win_name} | Honest Spatial-CV Macro-F1 = {win_cv:.5f} (vs v10 0.37698: {win_cv - 0.37698:+.5f} | vs v11 old 0.37608: {win_cv - 0.37608:+.5f})")

print("\n=== UNLOCKED WINNER PER-CLASS SPATIAL-CV F1 ===")
print(classification_report(y, oof_win_preds, target_names=classes, digits=4))

# ==============================================================================
# 4. STAGE B (EXACT BAYES ORDER): SAERENS EM PRIOR ALIGNMENT ON TRUE POSTERIORS
# ==============================================================================
def saerens_prior_align(P_te, target_priors, damp=0.65, max_iter=150, tol=1e-6, clip_ratio=(0.35, 2.50)):
    P = norm_p(P_te)
    raw_mean = P.mean(axis=0)
    tgt = (1.0 - damp) * raw_mean + damp * target_priors
    tgt = tgt / tgt.sum()
    d = np.ones(P.shape[1], dtype=np.float64)
    for _ in range(max_iter):
        Q = P * d[None, :]
        Q /= Q.sum(axis=1, keepdims=True)
        step  = tgt / np.maximum(Q.mean(axis=0), 1e-9)
        d_new = np.clip(d * step, clip_ratio[0], clip_ratio[1])
        d_new /= np.exp(np.mean(np.log(d_new)))
        if np.max(np.abs(d_new - d)) < tol:
            d = d_new
            break
        d = d_new
    Q = P * d[None, :]
    Q /= Q.sum(axis=1, keepdims=True)
    return Q, d

P_bob_te, saerens_d = saerens_prior_align(P_as_te, fleet_adj_priors, damp=0.65, clip_ratio=(0.35, 2.50))

shift_df = pd.DataFrame({
    'AS_true%':     np.round(train_priors * 100, 2),
    'AS_oof_post%': np.round(P_as_oof.mean(0) * 100, 2),
    'BoB_exp%':     np.round(fleet_adj_priors * 100, 2),
    'BoB_raw_post%':np.round(P_as_te.mean(0) * 100, 2),
    'Saerens_d':    np.round(saerens_d, 3),
    'BoB_aligned%': np.round(P_bob_te.mean(0) * 100, 2),
    'F1_mult':      np.round(win_mults, 2),
}, index=classes)
print("=== TRUE POSTERIOR SHIFT AUDIT (ARABIAN SEA -> BAY OF BENGAL, SAERENS EM) ===")
print(shift_df.to_string())

# Stage C on Test: Apply Macro-F1 Multipliers AFTER Saerens EM!
Q_te_raw = norm_p(P_as_te  * win_mults)
Q_te_bob = norm_p(P_bob_te * win_mults)

np.savez(
    os.path.join(CACHE, 'v11_unlocked_oof_pt.npz'),
    P_as_oof=P_as_oof, P_as_te=P_as_te, P_bob_te=P_bob_te,
    saerens_d=saerens_d, mults=win_mults, Q_te_raw=Q_te_raw, Q_te_bob=Q_te_bob
)

# ==============================================================================
# 5. EXPORT 4-FILE SUBMISSION LADDER + FULL SAFETY & OVERRIDE AUDIT
# ==============================================================================
preds_raw_pure = Q_te_raw.argmax(1)
preds_bob_pure = Q_te_bob.argmax(1)

S10_PATH = find_csv('submission_10_c.csv')
S7_PATH  = find_csv('submission_07_c.csv')

if S10_PATH is not None:
    s10_raw = pd.read_csv(S10_PATH)
    orig_id_order = s10_raw['id'].values
    s10_lbl = s10_raw.set_index('id')['label'].reindex(X_te_kin.index)
    assert s10_lbl.isna().sum() == 0, "ID mismatch with submission_10_c.csv!"
    s10_mapped = s10_lbl.map(cls_to_i)
    assert s10_mapped.isna().sum() == 0, "Unknown label in submission_10_c.csv!"
    s10_idx = s10_mapped.values.astype(np.int64)

    s7_idx = None
    if S7_PATH is not None:
        s7_lbl = pd.read_csv(S7_PATH).set_index('id')['label'].reindex(X_te_kin.index)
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

    out_files = [
        (preds_raw_pure,   'submission_v11_UNLOCKED_pure.csv'),
        (preds_bob_pure,   'submission_v11_UNLOCKED_BoBAligned_pure.csv'),
        (preds_fused_safe, 'submission_v11_UNLOCKED_FUSED_safe.csv'),
        (preds_fused_std,  'submission_v11_UNLOCKED_FUSED_std.csv'),
    ]
    for arr, fname in out_files:
        s   = pd.Series(np.array(classes)[arr], index=X_te_kin.index).reindex(orig_id_order)
        out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
        assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
        out.to_csv(os.path.join(DATA, fname), index=False)

    print(f"\n=== UNLOCKED PRE-SUBMISSION SAFETY AUDIT ===")
    print(f"Pure (Raw) vs s10:             {(preds_raw_pure==s10_idx).mean()*100:.2f}%")
    print(f"Pure (BoB-Saerens) vs s10:     {(preds_bob_pure==s10_idx).mean()*100:.2f}%")
    print(f"FUSED Safe (~5%) vs s10:       {(preds_fused_safe==s10_idx).mean()*100:.2f}% ({(preds_fused_safe!=s10_idx).sum()} overrides, beta={beta_safe:.3f}, s7-blk={blk_safe})")
    print(f"FUSED Std  (~8%) vs s10:       {(preds_fused_std==s10_idx).mean()*100:.2f}% ({(preds_fused_std!=s10_idx).sum()} overrides, beta={beta_std:.3f}, s7-blk={blk_std})")

    audit = pd.DataFrame({
        'fleet_exp_15k': (fleet_adj_priors * 15000).round(0).astype(int),
        's10_03826':     pd.Series(np.array(classes)[s10_idx]).value_counts().reindex(classes, fill_value=0).values,
        'v11_raw_pure':  pd.Series(np.array(classes)[preds_raw_pure]).value_counts().reindex(classes, fill_value=0).values,
        'v11_BoB_pure':  pd.Series(np.array(classes)[preds_bob_pure]).value_counts().reindex(classes, fill_value=0).values,
        'v11_FUSED_8%':  pd.Series(np.array(classes)[preds_fused_std]).value_counts().reindex(classes, fill_value=0).values,
    }, index=classes)
    audit['fused_minus_s10'] = audit['v11_FUSED_8%'] - audit['s10_03826']
    print("\n=== UNLOCKED CLASS DISTRIBUTION AUDIT ===")
    print(audit.to_string())

    ovr_mask = preds_fused_std != s10_idx
    print("\n=== TOP 15 HIGH-CONFIDENCE OVERRIDES (s10 -> v11_UNLOCKED_FUSED_std) ===")
    print(pd.DataFrame({
        'from_s10': np.array(classes)[s10_idx[ovr_mask]],
        'to_v11':   np.array(classes)[preds_fused_std[ovr_mask]],
    }).value_counts().head(15).to_string())

    print("\nSaved 4 verified CSVs in D:\\ml project round 2\\")
else:
    for arr, fname in [(preds_raw_pure, 'submission_v11_UNLOCKED_pure.csv'),
                       (preds_bob_pure, 'submission_v11_UNLOCKED_BoBAligned_pure.csv')]:
        pd.DataFrame({'id': X_te_kin.index, 'label': np.array(classes)[arr]}).to_csv(os.path.join(DATA, fname), index=False)
    print("\nSaved pure CSVs (submission_10_c.csv not found).")

print(f"Total runtime: {time.time()-T0:.1f}s")