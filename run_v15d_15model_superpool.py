r"""
Dark Fleet Round 2 - v15d 15-MODEL SUPER-POOL (Global + Macro-Balanced + Per-Class Shrunk Geom)
+ SURGICAL PRO v2 + RAW-DATA FORENSICS (~40s, zero retraining)
Pools ALL 15 cached models across 8 architectures (including v15c PLR-TabM).
"""
import os, glob, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, classification_report, roc_auc_score, average_precision_score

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

def fit_weighted_geom_pool(L_tr, y_true, sample_w, l2_b=1e-3, l2_w=4e-3):
    M_, n, k = L_tr.shape; r_idx = np.arange(n)
    sw = sample_w / sample_w.sum()
    def fn(params):
        w, b = params[:M_], params[M_:]
        z = np.einsum('m,mnc->nc', w, L_tr) + b[None, :]
        zm = z.max(axis=1, keepdims=True); ez = np.exp(z - zm); se = ez.sum(axis=1, keepdims=True); q = ez / se
        nll_i = -(z[r_idx, y_true] - zm[:, 0] - np.log(se[:, 0]))
        loss = float(np.dot(sw, nll_i)) + 0.5 * l2_b * np.sum(b*b) + 0.5 * l2_w * np.sum(w*w)
        diff = q; diff[r_idx, y_true] -= 1.0; diff *= sw[:, None]
        grad_w = np.einsum('nc,mnc->m', diff, L_tr) + l2_w * w
        return loss, np.concatenate([grad_w, diff.sum(axis=0) + l2_b * b])
    init = np.zeros(M_ + k); init[:M_] = 1.0 / M_
    res = minimize(fn, init, jac=True, method='L-BFGS-B', bounds=[(0.0, 4.0)] * M_ + [(-5.0, 5.0)] * k)
    return res.x[:M_], res.x[M_:]

def fit_perclass_geom_pool(L_tr, y_true, w_global, b_global, sample_w, l2_diff=0.06, l2_b=1e-3):
    M_, n, k = L_tr.shape; r_idx = np.arange(n)
    sw = sample_w / sample_w.sum()
    W0 = np.repeat(w_global[:, None], k, axis=1)
    def fn(params):
        W = params[:M_ * k].reshape(M_, k)
        b = params[M_ * k:]
        z = np.einsum('mc,mnc->nc', W, L_tr) + b[None, :]
        zm = z.max(axis=1, keepdims=True); ez = np.exp(z - zm); se = ez.sum(axis=1, keepdims=True); q = ez / se
        nll_i = -(z[r_idx, y_true] - zm[:, 0] - np.log(se[:, 0]))
        dW = W - W0
        loss = float(np.dot(sw, nll_i)) + 0.5 * l2_diff * np.sum(dW * dW) + 0.5 * l2_b * np.sum((b - b_global) ** 2)
        diff = q; diff[r_idx, y_true] -= 1.0; diff *= sw[:, None]
        grad_W = np.einsum('nc,mnc->mc', diff, L_tr) + l2_diff * dW
        grad_b = diff.sum(axis=0) + l2_b * (b - b_global)
        return loss, np.concatenate([grad_W.ravel(), grad_b])
    init = np.concatenate([W0.ravel(), b_global])
    bounds = [(0.0, 4.0)] * (M_ * k) + [(-5.0, 5.0)] * k
    res = minimize(fn, init, jac=True, method='L-BFGS-B', bounds=bounds, options={'maxiter': 150})
    return res.x[:M_ * k].reshape(M_, k), res.x[M_ * k:]

def fit_weighted_linear_simplex(cal_list, y_true, sample_w, l2_u=1e-4):
    M_ = len(cal_list); n = len(y_true); r_idx = np.arange(n)
    sw = sample_w / sample_w.sum()
    P_y = np.column_stack([np.clip(P[r_idx, y_true], 1e-9, 1.0) for P in cal_list])
    def fn(u):
        eu = np.exp(u - u.max()); w = eu / eu.sum()
        mix = np.clip(P_y @ w, 1e-9, 1.0)
        loss = float(-np.dot(sw, np.log(mix))) + 0.5 * l2_u * float(np.sum(u * u))
        gw = -(P_y * (sw / mix)[:, None]).sum(axis=0)
        grad_u = w * (gw - np.dot(w, gw)) + l2_u * u
        return loss, grad_u
    res = minimize(fn, np.zeros(M_), jac=True, method='L-BFGS-B')
    eu = np.exp(res.x - res.x.max())
    return eu / eu.sum()

def fit_mults_wide_fast(probs, y_true, n_cls=18, lo=0.22, hi=8.5, n_rounds=5):
    log_p = np.log(np.clip(probs, 1e-9, 1.0))
    cnts  = np.bincount(y_true, minlength=n_cls)
    bias  = np.zeros(n_cls, dtype=np.float64)
    best_f1 = fast_macro_f1(y_true, log_p.argmax(1), n_cls)
    inv_log = -np.log(np.maximum(cnts / len(y_true), 1e-5))
    inv_log -= np.median(inv_log)
    for alpha in (0.15, 0.30, 0.45, 0.60, 0.75):
        b_try = np.clip(alpha * inv_log, np.log(lo), np.log(hi))
        sc = fast_macro_f1(y_true, (log_p + b_try[None, :]).argmax(1), n_cls)
        if sc > best_f1:
            best_f1, bias = sc, b_try.copy()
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
                if sc > best_f1 + 1e-6:
                    best_f1, best_b = sc, b; improved = True
            bias[c] = best_b
        if not improved and rnd >= 2:
            break
    bias -= np.median(bias)
    return np.exp(bias)

# 1. Load metadata, exact Pair-Synced Spatial-CV folds & ALL 15 models
tr_idx = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet')).index
te_idx = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet')).index
meta   = np.load(os.path.join(CACHE, 'v15_meta.npz'))
y                = meta['y'].astype(np.int64)
spatial_groups   = meta['spatial_groups']
fleet_adj_priors = meta['fleet_adj_priors'].astype(np.float64)

labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
classes   = sorted(labels_df['label'].unique())
cls_to_i  = {c: i for i, c in enumerate(classes)}
n_cls     = len(classes)
splits    = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups=spatial_groups))

v15a = np.load(os.path.join(CACHE, 'v15a_transformer_oof_pt.npz'))
v15b = np.load(os.path.join(CACHE, 'v15b_models_oof_pt.npz'))
v15c = np.load(os.path.join(CACHE, 'v15c_plr_tabm_oof_pt.npz'))
v12m = np.load(os.path.join(CACHE, 'v12_models_oof_pt.npz'))
v12f = np.load(os.path.join(CACHE, 'v12_final_oof_pt.npz'))
v11u = np.load(os.path.join(CACHE, 'v11_unlocked_oof_pt.npz'))
v11s = np.load(os.path.join(CACHE, 'v11_seq_oof_pt.npz'))
v10f = np.load(os.path.join(CACHE, 'v10_final_oof_pt.npz'))
v6_fp = os.path.join(CACHE, 'v6_master_oof_pt.npz')

model_names = [
    'v15a_Trans_Main', 'v15a_Trans_Seq', 'v15a_Trans_Tab',
    'v15b_BoB_CB',     'v15b_BoB_XGB',   'v15b_Base_XGB',  'v15b_BoB_OvR',
    'v15c_PLR_TabM',
    'v12_Base',        'v12_BoB_LGB',    'v12_BoB_ET',
    'v11_NN',          'v11_Aux',        'v10_TreesDA'
]
tr_mods = [
    norm_p(v15a['oof']),        norm_p(v15a['oof_seq']),     norm_p(v15a['oof_tab']),
    norm_p(v15b['oof_bob_cb']), norm_p(v15b['oof_bob_xgb']), norm_p(v15b['oof_xgb_base']), norm_p(v15b['oof_ovr']),
    norm_p(v15c['oof']),
    norm_p(v12m['oof_base']),   norm_p(v12m['oof_bob_lgb']), norm_p(v12m['oof_bob_et']),
    norm_p(v11s['oof']),        norm_p(v11s['oof_aux']),     norm_p(v10f['oof'])
]
te_mods = [
    norm_p(v15a['pt']),         norm_p(v15a['pt_seq']),      norm_p(v15a['pt_tab']),
    norm_p(v15b['pt_bob_cb']),  norm_p(v15b['pt_bob_xgb']),  norm_p(v15b['pt_xgb_base']),  norm_p(v15b['pt_ovr']),
    norm_p(v15c['pt']),
    norm_p(v12m['pt_base']),    norm_p(v12m['pt_bob_lgb']),  norm_p(v12m['pt_bob_et']),
    norm_p(v11s['pt']),         norm_p(v11s['pt_aux']),      norm_p(v10f['pt'])
]
if os.path.exists(v6_fp):
    v6d = np.load(v6_fp)
    if v6d['oof'].shape == tr_mods[0].shape:
        model_names.append('v6_Anchor'); tr_mods.append(norm_p(v6d['oof'])); te_mods.append(norm_p(v6d['pt']))

M = len(tr_mods)
print(f"[Loaded ALL {M} Models across 8 Architectures] v15c_PLR_TabM OOF={fast_macro_f1(y, tr_mods[7].argmax(1), n_cls):.5f} | NLL={log_loss(y, tr_mods[7]):.5f}")

# Pre-stack centered log-probs (M, N, C) for fast vectorized einsum pooling (~54 MB + 32 MB)
L_tr_all = np.stack([np.log(P) - np.log(P).mean(axis=1, keepdims=True) for P in tr_mods], axis=0)
L_te_all = np.stack([np.log(P) - np.log(P).mean(axis=1, keepdims=True) for P in te_mods], axis=0)

# Pre-compute fold-strict temperature+bias calibrated probabilities
fold_ctr = [[None]*M for _ in range(5)]
fold_cva = [[None]*M for _ in range(5)]
fold_cte = [[None]*M for _ in range(5)]
oof_et_cal = np.zeros_like(tr_mods[0]); pt_et_cal = np.zeros_like(te_mods[0])
et_i = model_names.index('v12_BoB_ET')

for fi, (tr_i, va_i) in enumerate(splits):
    for m in range(M):
        tm, bm = fit_temp_bias(tr_mods[m][tr_i], y[tr_i])
        fold_ctr[fi][m] = apply_temp_bias(tr_mods[m][tr_i], tm, bm)
        fold_cva[fi][m] = apply_temp_bias(tr_mods[m][va_i], tm, bm)
        fold_cte[fi][m] = apply_temp_bias(te_mods[m],       tm, bm)
    oof_et_cal[va_i] = fold_cva[fi][et_i]
    pt_et_cal       += fold_cte[fi][et_i] / 5.0

P_oof_v14 = norm_p(0.94 * (0.72 * v12f['P_as_oof'] + 0.28 * v11u['P_as_oof']) + 0.06 * oof_et_cal)
P_te_v14  = norm_p(0.94 * (0.72 * v12f['P_as_te']  + 0.28 * v11u['P_as_te'])  + 0.06 * pt_et_cal)

# 2. Evaluate Global Macro-Balanced + Per-Class Shrunk Geom Pools Strictly Out-of-Fold
candidates = []
def eval_candidate(name, P_oof, P_te):
    fold_lm = [np.log(fit_mults_wide_fast(P_oof[tr_i], y[tr_i], n_cls)) for tr_i, _ in splits]
    best_sh, best_cal, best_preds, best_m = 1.0, -1.0, None, None
    for sh in (1.00, 0.94, 0.88, 0.80):
        oof_c = np.zeros(len(y), dtype=np.int64)
        for fi, (_, va_i) in enumerate(splits):
            oof_c[va_i] = (P_oof[va_i] * np.exp(sh * fold_lm[fi])).argmax(1)
        sc = fast_macro_f1(y, oof_c, n_cls)
        if sc > best_cal:
            best_sh, best_cal, best_preds = sh, sc, oof_c
            best_m = np.exp(sh * np.mean(fold_lm, axis=0))
    nll_v = log_loss(y, P_oof)
    print(f"  [{name:28s}] NLL={nll_v:.5f} | Nested Spatial-CV={best_cal:.5f} (shrink={best_sh:.2f})")
    candidates.append((name, best_cal, nll_v, P_oof, P_te, best_preds, best_m))

print(f"\n=== {M}-MODEL POOLING: GLOBAL MACRO-BALANCED + PER-CLASS SHRUNK GEOM ===")
eval_candidate("v14_Anchor_03899LB", P_oof_v14, P_te_v14)

alpha_pools = {}
wg_a00_folds, bg_a00_folds = [], []

for alpha in (0.00, 0.30, 0.50):
    oof_g = np.zeros_like(P_oof_v14); pt_g = np.zeros_like(P_te_v14)
    oof_l = np.zeros_like(P_oof_v14); pt_l = np.zeros_like(P_te_v14)
    wl_all, wg_all = [], []
    for fi, (tr_i, va_i) in enumerate(splits):
        cnt_f = np.bincount(y[tr_i], minlength=n_cls)
        sw_f  = ((1.0 / np.maximum(cnt_f, 1.0)) ** alpha)[y[tr_i]]

        wg, bg = fit_weighted_geom_pool(L_tr_all[:, tr_i, :], y[tr_i], sw_f)
        wg_all.append(wg)
        if alpha == 0.00:
            wg_a00_folds.append(wg); bg_a00_folds.append(bg)
        g_tr = softmax(np.einsum('m,mnc->nc', wg, L_tr_all[:, tr_i, :]) + bg[None, :])
        g_va = softmax(np.einsum('m,mnc->nc', wg, L_tr_all[:, va_i, :]) + bg[None, :])
        g_te = softmax(np.einsum('m,mnc->nc', wg, L_te_all)             + bg[None, :])
        if alpha > 0:
            tg, bgr = fit_temp_bias(g_tr, y[tr_i])
            g_va = apply_temp_bias(g_va, tg, bgr)
            g_te = apply_temp_bias(g_te, tg, bgr)
        oof_g[va_i] = g_va; pt_g += g_te / 5.0

        wl = fit_weighted_linear_simplex(fold_ctr[fi], y[tr_i], sw_f)
        wl_all.append(wl)
        l_tr = sum(wl[m] * fold_ctr[fi][m] for m in range(M))
        l_va = sum(wl[m] * fold_cva[fi][m] for m in range(M))
        l_te = sum(wl[m] * fold_cte[fi][m] for m in range(M))
        if alpha > 0:
            tl, blr = fit_temp_bias(l_tr, y[tr_i])
            l_va = apply_temp_bias(l_va, tl, blr)
            l_te = apply_temp_bias(l_te, tl, blr)
        oof_l[va_i] = l_va; pt_l += l_te / 5.0

    P_oof_hyb = norm_p(0.55 * oof_g + 0.45 * oof_l)
    P_te_hyb  = norm_p(0.55 * pt_g  + 0.45 * pt_l)
    alpha_pools[alpha] = (P_oof_hyb, P_te_hyb)
    w_show = {nm: round(float(v), 3) for nm, v in zip(model_names, np.mean(wl_all, 0)) if v >= 0.01}
    print(f"  --> alpha={alpha:.2f} Lin weights: {w_show}")
    eval_candidate(f"Global_Macro_a{int(alpha*100):02d}_GL", P_oof_hyb, P_te_hyb)

# NEW: Hierarchical L2-Shrunk Per-Class Geometric Pool (allows different architectures to lead different classes!)
pc_pools = {}
for l2_d in (0.04, 0.12):
    oof_pc = np.zeros_like(P_oof_v14); pt_pc = np.zeros_like(P_te_v14)
    for fi, (tr_i, va_i) in enumerate(splits):
        sw_unif = np.ones(len(tr_i), dtype=np.float64)
        W_pc, b_pc = fit_perclass_geom_pool(L_tr_all[:, tr_i, :], y[tr_i], wg_a00_folds[fi], bg_a00_folds[fi], sw_unif, l2_diff=l2_d)
        oof_pc[va_i] = softmax(np.einsum('mc,mnc->nc', W_pc, L_tr_all[:, va_i, :]) + b_pc[None, :])
        pt_pc       += softmax(np.einsum('mc,mnc->nc', W_pc, L_te_all)             + b_pc[None, :]) / 5.0
    pc_pools[l2_d] = (oof_pc, pt_pc)
    eval_candidate(f"PerClass_Geom_l2_{l2_d:.2f}", oof_pc, pt_pc)

# Best PerClass + Best Global + v14 Stabilization Blends
best_gl_a = max(alpha_pools.keys(), key=lambda a: [c[1] for c in candidates if c[0] == f"Global_Macro_a{int(a*100):02d}_GL"][0])
best_pc_l = max(pc_pools.keys(),    key=lambda l: [c[1] for c in candidates if c[0] == f"PerClass_Geom_l2_{l:.2f}"][0])
Po_gl, Pt_gl = alpha_pools[best_gl_a]
Po_pc, Pt_pc = pc_pools[best_pc_l]

eval_candidate("Hybrid_50PC_50Global",      norm_p(0.50 * Po_pc + 0.50 * Po_gl), norm_p(0.50 * Pt_pc + 0.50 * Pt_gl))
eval_candidate("Hybrid_40PC_35Gl_25v14",    norm_p(0.40 * Po_pc + 0.35 * Po_gl + 0.25 * P_oof_v14), norm_p(0.40 * Pt_pc + 0.35 * Pt_gl + 0.25 * P_te_v14))
eval_candidate("Hybrid_65BestGl_35v14",     norm_p(0.65 * Po_gl + 0.35 * P_oof_v14), norm_p(0.65 * Pt_gl + 0.35 * P_te_v14))
eval_candidate("TriBlend_a00_a50_v14",      norm_p(0.40 * alpha_pools[0.00][0] + 0.35 * alpha_pools[0.50][0] + 0.25 * P_oof_v14),
                                            norm_p(0.40 * alpha_pools[0.00][1] + 0.35 * alpha_pools[0.50][1] + 0.25 * P_te_v14))

non_base = [c for c in candidates if c[0] != "v14_Anchor_03899LB"]
win_name, win_cv, win_nll, P_as_oof, P_as_te, oof_win_preds, win_mults = max(non_base, key=lambda x: (round(x[1], 5), -x[2]))
print(f"\n>>> v15d 15-MODEL WINNER: {win_name} | Honest Spatial-CV={win_cv:.5f} (vs v14 0.38124: {win_cv-0.38124:+.5f}) | NLL={win_nll:.5f}")
print("\n=== v15d WINNER PER-CLASS SPATIAL-CV F1 ===")
print(classification_report(y, oof_win_preds, target_names=classes, digits=4))

# 3. Saerens EM + SURGICAL PRO v2 (Fixes sanctions_tanker, going_dark, rescue_assist & tanker_transit!)
P_bob_te   = saerens_prior_align(P_as_te, fleet_adj_priors, damp=0.72, clip_ratio=(0.35, 2.50))
Q_te_bob   = norm_p(P_bob_te * win_mults)
pt_ovr_bin = v15b['pt_ovr_bin']
np.savez(os.path.join(CACHE, 'v15d_15mod_final_oof_pt.npz'),
         P_as_oof=P_as_oof, P_as_te=P_as_te, P_bob_te=P_bob_te, mults=win_mults, Q_te_bob=Q_te_bob)

fleet_exp_15k = fleet_adj_priors * len(te_idx)
S10_PATH = find_csv('submission_10_c.csv')
assert S10_PATH is not None, "submission_10_c.csv not found!"
s10_raw = pd.read_csv(S10_PATH)
orig_id_order = s10_raw['id'].values
s10_idx = s10_raw.set_index('id')['label'].reindex(te_idx).map(cls_to_i).values.astype(np.int64)

s7_fp  = find_csv('submission_07_c.csv')
s7_idx = None
if s7_fp:
    s7_s = pd.read_csv(s7_fp).set_index('id')['label'].reindex(te_idx)
    if s7_s.isna().sum() == 0 and s7_s.map(cls_to_i).isna().sum() == 0:
        s7_idx = s7_s.map(cls_to_i).values.astype(np.int64)

v14_fp  = find_csv('submission_v14_SURGICAL_PRO_11pct.csv')
v14_idx = None
if v14_fp:
    v14_s = pd.read_csv(v14_fp).set_index('id')['label'].reindex(te_idx)
    if v14_s.isna().sum() == 0:
        v14_idx = v14_s.map(cls_to_i).values.astype(np.int64)

s10_counts = np.bincount(s10_idx, minlength=n_cls).astype(np.float64)
bloat      = s10_counts / np.maximum(fleet_exp_15k, 1.0)
row_ar     = np.arange(len(s10_idx))
Q_friend   = np.zeros_like(Q_te_bob)
Q_friend[row_ar, s10_idx] = 1.0

def surgical_pro_v2(base_beta, asym_power=0.80, ll_cap_mult=1.14):
    dest_mult = np.ones(n_cls, dtype=np.float64)
    dest_mult[cls_to_i['going_dark']]      = 0.68  # BLOCK refilling bloated going_dark
    dest_mult[cls_to_i['longlining']]      = 0.85  # curb spillover into 32%-P longlining
    dest_mult[cls_to_i['research_survey']] = 0.85  # curb refilling bloated research_survey
    dest_mult[cls_to_i['tanker_transit']]  = 0.93  # curb excessive cargo->tanker churn
    dest_mult[cls_to_i['trawling']]        = 1.12  # boost starved 83%-P trawling

    Q_mod = Q_te_bob * dest_mult[None, :]
    Q_mod[row_ar, s10_idx] = Q_te_bob[row_ar, s10_idx]
    Q_eff = Q_mod / np.maximum(Q_mod.sum(axis=1, keepdims=True), 1e-9)

    beta_cls = np.clip(base_beta * np.power(np.clip(bloat, 0.25, 2.50), -asym_power), 0.015, 0.62)
    for cname, min_b in [
        ('sanctions_tanker',   0.58),
        ('drifting_breakdown', 0.36),
        ('fuel_transfer',      0.48),
        ('gps_spoofing',       0.48),
        ('identity_swap',      0.50),
        ('mpa_fishing',        0.34),
        ('trawling',           0.28),
    ]:
        ci = cls_to_i[cname]
        beta_cls[ci] = max(beta_cls[ci], min_b)

    beta_row    = beta_cls[s10_idx][:, None]
    blend_score = (1.0 - beta_row) * Q_eff + beta_row * Q_friend
    cand        = blend_score.argmax(1)

    pure_top1 = Q_te_bob.argmax(1)
    for cname, p_floor, ovr_floor, max_add in [
        ('identity_swap', 0.18, 0.38, 16),
        ('gps_spoofing',  0.26, 0.48, 45),
        ('fuel_transfer', 0.28, 0.48, 50),
        ('mpa_fishing',   0.30, 0.42, 125),
    ]:
        ci = cls_to_i[cname]
        elig = np.where((pure_top1 == ci) & (cand != ci) &
                        ((P_bob_te[:, ci] >= p_floor) | (pt_ovr_bin[:, ci] >= ovr_floor)))[0]
        if len(elig) > 0:
            rank_s = 0.65 * P_bob_te[elig, ci] + 0.35 * pt_ovr_bin[elig, ci]
            cand[elig[np.argsort(-rank_s)[:max_add]]] = ci

    for cname, min_c in [
        ('catch_transshipment', int(round(fleet_exp_15k[cls_to_i['catch_transshipment']] * 0.92))),
        ('unlicensed_fishing',  int(round(fleet_exp_15k[cls_to_i['unlicensed_fishing']]  * 0.94))),
        ('sanctions_tanker',    202),
        ('rescue_assist',       64),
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
    max_ll = int(round(fleet_exp_15k[ll_i] * ll_cap_mult))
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
            cand[weak] = alt_scores.argmax(1)

    blocked = 0
    if s7_idx is not None:
        chg_s7 = (s7_idx != s10_idx)
        margin = Q_eff[row_ar, cand] - Q_eff[row_ar, s10_idx]
        guard  = chg_s7 & (cand == s7_idx) & (margin < 0.65)
        blocked = int(guard.sum())
        cand[guard] = s10_idx[guard]
    return cand, blocked

def cal_b(target_ovr):
    best_b, best_d = 0.06, 999.0
    for b in np.linspace(0.01, 0.25, 97):
        cb, _ = surgical_pro_v2(b)
        d = abs((cb != s10_idx).mean() - target_ovr)
        if d < best_d:
            best_d, best_b = d, b
    return best_b

b11 = cal_b(0.112); b14 = cal_b(0.140); b16 = cal_b(0.165)
p11, blk11 = surgical_pro_v2(b11)
p14, blk14 = surgical_pro_v2(b14)
p16, blk16 = surgical_pro_v2(b16)

out_specs = [
    (p11, 'submission_v15d_15MOD_PRO2_11pct.csv', f'beta={b11:.3f}, blk={blk11}'),
    (p14, 'submission_v15d_15MOD_PRO2_14pct.csv', f'beta={b14:.3f}, blk={blk14}'),
    (p16, 'submission_v15d_15MOD_PRO2_16pct.csv', f'beta={b16:.3f}, blk={blk16}'),
]
print("\n=== v15d 15-MODEL SURGICAL PRO v2 SAFETY AUDIT ===")
for arr, fname, meta in out_specs:
    s   = pd.Series(np.array(classes)[arr], index=te_idx).reindex(orig_id_order)
    out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
    assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
    out.to_csv(os.path.join(DATA, fname), index=False)
    v14_str = f" | vs v14_03899={(arr==v14_idx).mean()*100:.2f}% ({(arr!=v14_idx).sum()} diff)" if v14_idx is not None else ""
    print(f"  {fname:38s}: vs s10={(arr==s10_idx).mean()*100:.2f}% ({(arr!=s10_idx).sum():4d} ovr, {meta}){v14_str}")

audit = pd.DataFrame({
    'fleet_exp': fleet_exp_15k.round(0).astype(int),
    's10_03826': s10_counts.astype(int),
    'v14_03899': np.bincount(v14_idx, minlength=n_cls) if v14_idx is not None else 0,
    'v15d_11%':  np.bincount(p11, minlength=n_cls),
    'v15d_14%':  np.bincount(p14, minlength=n_cls),
    'v15d_16%':  np.bincount(p16, minlength=n_cls),
}, index=classes)
print("\n=== v15d 15-MODEL CLASS DISTRIBUTION AUDIT ===")
print(audit.to_string())

ovr = p11 != s10_idx
print("\n=== TOP 15 OVERRIDES (s10 -> v15d_15MOD_PRO2_11pct) ===")
print(pd.DataFrame({'from_s10': np.array(classes)[s10_idx[ovr]], 'to_v15d': np.array(classes)[p11[ovr]]}).value_counts().head(15).to_string())

# 4. 10-SECOND RAW-DATA FORENSICS FOR FAST GPU v16 PUSH BEFORE 10 AM
print("\n=== RAW-DATA FORENSICS (FOR v16 GPU FEATURE BOOST) ===")
for fp in sorted(glob.glob(os.path.join(DATA, "*"))):
    if os.path.isdir(fp): continue
    bn = os.path.basename(fp); ext = os.path.splitext(fp)[1].lower()
    if ext not in ('.csv', '.parquet') or bn.startswith('submission_'): continue
    mb = os.path.getsize(fp) / (1024 ** 2)
    try:
        if ext == '.csv':
            print(f"  {bn:26s} ({mb:5.1f} MB) cols={list(pd.read_csv(fp, nrows=2).columns)}")
        else:
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(fp)
            print(f"  {bn:26s} ({mb:5.1f} MB, {pf.metadata.num_rows:,} rows) cols={pf.schema.names}")
    except Exception as e:
        print(f"  {bn:26s} ERR={e}")

v = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id')
tr_own = set(v.reindex(tr_idx)['owner_id'].dropna().unique())
te_own = set(v.reindex(te_idx)['owner_id'].dropna().unique())
print(f"Owner overlap (train vs test): {len(tr_own & te_own)} (train={len(tr_own)}, test={len(te_own)})")
for fn in ('port_calls.csv', 'registry_history.csv', 'licences.csv'):
    fp = os.path.join(DATA, fn)
    if os.path.exists(fp):
        print(f"[{fn} sample]:\n{pd.read_csv(fp, nrows=2).to_string(index=False)}")

print("\n=== PER-CLASS AUC & MISSED-RECALL AUDIT (v15d 15-MODEL WINNER) ===")
rows = []
for c in range(n_cls):
    yt = (y == c).astype(int)
    auc = roc_auc_score(yt, P_as_oof[:, c])
    ap  = average_precision_score(yt, P_as_oof[:, c])
    fn_m = (y == c) & (oof_win_preds != c)
    vc = pd.Series(oof_win_preds[fn_m]).value_counts().head(2)
    conf = ", ".join(f"{classes[k]}:{cnt}" for k, cnt in vc.items())
    rows.append((classes[c], int(yt.sum()), round(auc, 3), round(ap, 3), conf))
print(pd.DataFrame(rows, columns=['class', 'n', 'AUC', 'AP', 'top_FN_confusions']).to_string(index=False))
print(f"\nDone in {time.time()-T0:.1f}s!")
