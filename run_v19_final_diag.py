r"""
Dark Fleet Round 2 - 15-SECOND ZERO-TRANSFORMER & UNTAPPED-SHIP AUDIT (BEFORE FINAL SLOT)
Checks:
  1. Honest 5-Fold Nested Spatial-CV of Zero-Transformer ensembles across ALL cached non-Trans models
  2. Exact per-class F1 on the critical LB-moving classes (rendezvous_wait, unlicensed, rescue, trawling, at_anchor, mpa)
  3. Detailed inspection of the 2 missed dim_jump/dra_jmax ships & 85 suppressed trawling ships
  4. Exact calibration check of s10 vs v16 vs Zero-Transformer pool across override budgets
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

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def norm_p(P):
    P = np.clip(np.nan_to_num(np.asarray(P, dtype=np.float64), nan=1.0/18), 1e-7, 1.0)
    return P / P.sum(axis=1, keepdims=True)

def fast_macro_f1(y_true, y_pred, n_cls=18):
    cm = np.bincount(y_true * n_cls + y_pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp; fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    return float(np.where(denom > 0, (2.0 * tp) / denom, 0.0).mean())

def per_class_f1(y_true, y_pred, n_cls=18):
    cm = np.bincount(y_true * n_cls + y_pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp; fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    return np.where(denom > 0, (2.0 * tp) / denom, 0.0)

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

def fit_mults_fast(probs, y_true, n_cls=18, lo=0.22, hi=8.5, n_rounds=5):
    log_p = np.log(np.clip(probs, 1e-9, 1.0))
    cnts  = np.bincount(y_true, minlength=n_cls)
    inv_l = -np.log(np.maximum(cnts / len(y_true), 1e-5)); inv_l -= np.median(inv_l)
    coarse = np.linspace(np.log(lo), np.log(hi), 43)
    order  = np.argsort(cnts)
    bias   = np.zeros(n_cls, dtype=np.float64)
    best_f1 = fast_macro_f1(y_true, log_p.argmax(1), n_cls)
    for alpha in (0.15, 0.30, 0.45, 0.60, 0.75):
        b_try = np.clip(alpha * inv_l, np.log(lo), np.log(hi))
        sc = fast_macro_f1(y_true, (log_p + b_try[None, :]).argmax(1), n_cls)
        if sc > best_f1: best_f1, bias = sc, b_try.copy()
    for rnd in range(n_rounds):
        improved = False
        for c in order:
            best_b = bias[c]
            grid = coarse if rnd < 2 else np.linspace(max(np.log(lo), best_b - 0.35), min(np.log(hi), best_b + 0.35), 29)
            other = log_p + bias[None, :]; other[:, c] = -1e9
            omax = other.max(axis=1); oarg = other.argmax(axis=1); col_c = log_p[:, c]
            for b in grid:
                sc = fast_macro_f1(y_true, np.where(col_c + b > omax, c, oarg), n_cls)
                if sc > best_f1 + 1e-6: best_f1, best_b = sc, b; improved = True
            bias[c] = best_b
        if not improved and rnd >= 2: break
    bias -= np.median(bias)
    return np.exp(bias)

# Load metadata & ALL cached Zero-Transformer models!
tr_idx = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'), columns=[]).index
te_idx = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_te.parquet'), columns=[]).index
F16_te = pd.read_parquet(os.path.join(CACHE, 'v16_feat58_te.parquet')).reindex(te_idx)
meta   = np.load(os.path.join(CACHE, 'v15_meta.npz'))
y                = meta['y'].astype(np.int64)
spatial_groups   = meta['spatial_groups']
fleet_adj_priors = meta['fleet_adj_priors'].astype(np.float64)

labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
classes   = sorted(labels_df['label'].unique())
cls_to_i  = {c: i for i, c in enumerate(classes)}
n_cls     = len(classes)
splits    = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups=spatial_groups))

v18cb = np.load(os.path.join(CACHE, 'v18_ckpt_cb373.npz'))
v18ov = np.load(os.path.join(CACHE, 'v18_ckpt_ovr373.npz'))
v17m  = np.load(os.path.join(CACHE, 'v17_models_oof_pt.npz'))
v17f  = np.load(os.path.join(CACHE, 'v17_master_final_oof_pt.npz'))
v16m  = np.load(os.path.join(CACHE, 'v16_models_oof_pt.npz'))
v16f  = np.load(os.path.join(CACHE, 'v16_titan_final_oof_pt.npz'))
v12m  = np.load(os.path.join(CACHE, 'v12_models_oof_pt.npz'))
v12f  = np.load(os.path.join(CACHE, 'v12_final_oof_pt.npz'))
v11u  = np.load(os.path.join(CACHE, 'v11_unlocked_oof_pt.npz'))
v11s  = np.load(os.path.join(CACHE, 'v11_seq_oof_pt.npz'))
v10f  = np.load(os.path.join(CACHE, 'v10_final_oof_pt.npz'))

v16_s = pd.read_csv(os.path.join(DATA, 'submission_v16_PRO3_11pct_PHYS.csv')).set_index('id')['label'].reindex(te_idx)
s10_s = pd.read_csv(os.path.join(DATA, 'submission_10_c.csv')).set_index('id')['label'].reindex(te_idx)
v16_i = v16_s.map(cls_to_i).values

# 1. Inspect the 2 missed dim_jump>0.5 / dra_jmax>1.5 ships!
dj = F16_te['v16_dim_jump_max'].values
dr = F16_te['v16_dra_jmax'].values
id_i = cls_to_i['identity_swap']
miss_id = np.where(((dj > 0.5) | (dr > 1.5)) & (v16_i != id_i))[0]
print(f"=== 1. MISSED dim_jump>0.5 OR dra_jmax>1.5 SHIPS IN v16 (0.3911) [n={len(miss_id)}] ===")
if len(miss_id) > 0:
    df_mid = pd.DataFrame({
        'ship_id': te_idx[miss_id],
        'dim_jump': np.round(dj[miss_id], 1),
        'dra_jmax': np.round(dr[miss_id], 2),
        's10': s10_s.values[miss_id],
        'v16': v16_s.values[miss_id],
        'P_id_v16': np.round(v16f['P_bob_te'][miss_id, id_i], 3),
        'P_id_v17': np.round(v17f['P_bob_te'][miss_id, id_i], 3),
        'OvR18_id': np.round(v18ov['pt_bin'][miss_id, id_i], 3),
    })
    print(df_mid.to_string(index=False))

# 2. Inspect the 85 suppressed high-confidence TRAWLING ships!
tr_i_cls = cls_to_i['trawling']
P_c = norm_p(0.50 * v16f['P_bob_te'] + 0.50 * v17f['P_bob_te'])
sup_tr = np.where((v16_i != tr_i_cls) & (P_c.argmax(1) == tr_i_cls) & (P_c[:, tr_i_cls] >= 0.30))[0]
vt_te  = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id').reindex(te_idx)['vessel_type'].values
print(f"\n=== 2. INSPECTING THE {len(sup_tr)} SUPPRESSED HIGH-CONFIDENCE TRAWLING SHIPS ===")
print("  Vessel types:", pd.Series(vt_te[sup_tr]).value_counts().to_dict())
print("  v16 labels  :", pd.Series(v16_s.values[sup_tr]).value_counts().to_dict())
print("  P(trawling) quantiles:", np.round(np.quantile(P_c[sup_tr, tr_i_cls], [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]), 3))
# Also check OOF precision when P_c_oof.argmax(1)==trawling & P>=0.30!
P_c_oof = norm_p(0.50 * v16f['P_as_oof'] + 0.50 * v17f['P_as_oof'])
for thr in (0.30, 0.40, 0.50, 0.60):
    m = (P_c_oof.argmax(1) == tr_i_cls) & (P_c_oof[:, tr_i_cls] >= thr)
    te_m = (v16_i != tr_i_cls) & (P_c.argmax(1) == tr_i_cls) & (P_c[:, tr_i_cls] >= thr)
    print(f"  OOF Precision(top1==trawling & P>={thr:.2f}): {(y[m]==tr_i_cls).mean()*100:.1f}% (n={m.sum()}) | Test suppressed={te_m.sum()}")

# 3. Inspect OOF Precision of suppressed DRIFTING_BREAKDOWN vs RESCUE_ASSIST!
db_i = cls_to_i['drifting_breakdown']; ra_i = cls_to_i['rescue_assist']
m_db_ra = (P_c_oof.argmax(1) == db_i) & (P_c_oof[:, db_i] >= 0.45) & (P_c_oof[:, ra_i] >= 0.15)
print(f"\n=== 3. OOF CHECK: DRIFTING_BREAKDOWN (P>=0.45) WHEN RESCUE_ASSIST P>=0.15 ===")
print(f"  n={m_db_ra.sum()} | true labels={pd.Series(np.array(classes)[y[m_db_ra]]).value_counts().head(4).to_dict()}")

# 4. ZERO-TRANSFORMER GRAND POOL BENCHMARK (ALL NON-TRANSFORMER CACHED MODELS!)
print("\n=== 4. ZERO-TRANSFORMER GRAND POOL BENCHMARK (HONEST 5-FOLD SPATIAL-CV) ===")
zt_names = [
    'v17_BoB_LGB', 'v17_Hier', 'v17_ET185', 'v17_XGB', 'v17_TabM',
    'v18_CB373',   'v18_OvR373',
    'v16_BoB_LGB', 'v16_BoB_XGB', 'v16_BoB_CB', 'v16_BoB_OvR', 'v16_Base_LGB',
    'v12_BoB_ET',  'v12_BoB_LGB', 'v11_NN',     'v10_TreesDA'
]
zt_tr = [
    norm_p(v17m['oof_bob_lgb']), norm_p(v17m['oof_hier']), norm_p(v17m['oof_bob_et']), norm_p(v17m['oof_bob_xgb']), norm_p(v17m['oof_tabm']),
    norm_p(v18cb['oof']),        norm_p(v18ov['oof']),
    norm_p(v16m['oof_bob_lgb']), norm_p(v16m['oof_bob_xgb']), norm_p(v16m['oof_bob_cb']), norm_p(v16m['oof_ovr']), norm_p(v16m['oof_base_lgb']),
    norm_p(v12m['oof_bob_et']),  norm_p(v12m['oof_bob_lgb']), norm_p(v11s['oof']),         norm_p(v10f['oof'])
]
zt_te = [
    norm_p(v17m['pt_bob_lgb']),  norm_p(v17m['pt_hier']),  norm_p(v17m['pt_bob_et']),  norm_p(v17m['pt_bob_xgb']),  norm_p(v17m['pt_tabm']),
    norm_p(v18cb['pt']),         norm_p(v18ov['pt']),
    norm_p(v16m['pt_bob_lgb']),  norm_p(v16m['pt_bob_xgb']),  norm_p(v16m['pt_bob_cb']),  norm_p(v16m['pt_ovr']),  norm_p(v16m['pt_base_lgb']),
    norm_p(v12m['pt_bob_et']),   norm_p(v12m['pt_bob_lgb']),  norm_p(v11s['pt']),          norm_p(v10f['pt'])
]

def pool_zt(idxs, nm):
    str_ = [zt_tr[i] for i in idxs]; ste_ = [zt_te[i] for i in idxs]
    og = np.zeros_like(str_[0]); pg = np.zeros_like(ste_[0])
    ol = np.zeros_like(str_[0]); pl = np.zeros_like(ste_[0])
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
        ol[va_i] = sum(wl[m] * cva[m] for m in range(len(str_)))
        pl      += sum(wl[m] * cte[m] for m in range(len(str_))) / 5.0
    return norm_p(0.55 * og + 0.45 * ol), norm_p(0.55 * pg + 0.45 * pl)

Po_v16, Pt_v16 = norm_p(v16f['P_as_oof']), norm_p(v16f['P_as_te'])
Po_v17, Pt_v17 = norm_p(v17f['P_as_oof']), norm_p(v17f['P_as_te'])
Po_zt_all, Pt_zt_all = pool_zt(list(range(len(zt_names))), "ZT_All16")
Po_zt_notabm, Pt_zt_notabm = pool_zt([0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], "ZT_NoTabM")

key_cls = ['rendezvous_wait', 'at_anchor', 'unlicensed_fishing', 'rescue_assist', 'trawling', 'mpa_fishing', 'drifting_breakdown']
key_i   = [cls_to_i[c] for c in key_cls]

for name, Po, Pt in [
    ("v16_Anchor_03911LB",        Po_v16, Pt_v16),
    ("v17_Anchor_NoTrans",        Po_v17, Pt_v17),
    ("ZT_All16_NoTrans",          Po_zt_all, Pt_zt_all),
    ("ZT_15_PureTrees_v11NN",     Po_zt_notabm, Pt_zt_notabm),
    ("Blend_50ZT16_50v16",        norm_p(0.50 * Po_zt_all + 0.50 * Po_v16), norm_p(0.50 * Pt_zt_all + 0.50 * Pt_v16)),
    ("Blend_50ZT15_50v16",        norm_p(0.50 * Po_zt_notabm + 0.50 * Po_v16), norm_p(0.50 * Pt_zt_notabm + 0.50 * Pt_v16)),
    ("Blend_60v16_40v17",         norm_p(0.60 * Po_v16 + 0.40 * Po_v17), norm_p(0.60 * Pt_v16 + 0.40 * Pt_v17)),
]:
    fold_lm = [np.log(fit_mults_fast(Po[tr_i], y[tr_i])) for tr_i, _ in splits]
    best_sc, best_pr = -1.0, None
    for sh in (1.00, 0.94, 0.88):
        oc = np.zeros(len(y), dtype=np.int64)
        for fi, (_, va_i) in enumerate(splits):
            oc[va_i] = (Po[va_i] * np.exp(sh * fold_lm[fi])).argmax(1)
        sc = fast_macro_f1(y, oc, n_cls)
        if sc > best_sc: best_sc, best_pr = sc, oc
    pf = per_class_f1(y, best_pr, n_cls)
    det = " ".join(f"{c[:4]}={pf[i]:.3f}" for c, i in zip(key_cls, key_i))
    print(f"  [{name:23s}] NLL={log_loss(y, Po):.5f} | CV={best_sc:.5f} | {det}")

print(f"\nDone in {time.time()-T0:.1f}s!")
