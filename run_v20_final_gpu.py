r"""
Dark Fleet Round 2 - v20 FINAL CROWN (BUG-FIXED + AUTO-RESUME + SURGICAL PRO v6)
Fixes:
  1. Loads v16 base LGB cleanly from v16_ckpt_base_lgb.npz (fixes KeyError in 18-model pool)
  2. Strict protected_mask prevents post-hoc floor/cap loops from overwriting hard-physics
     identity_swap / gps_spoofing or precision-unblocked trawling rows
  3. Explicit row/ID index alignment assertions across X_te, s10, v16_PRO3_11pct_PHYS, and output CSV
  4. Per-family checkpoints in cache_v1/v20_ckpt_*.npz
"""
import os, gc, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, classification_report

warnings.filterwarnings('ignore')
T_START = time.time()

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

# ==============================================================================
# 1. LOAD FULL 373-FEATURE MATRIX
# ==============================================================================
X_tr_270 = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'))
X_te_270 = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_te.parquet'))
un_fp    = os.path.join(CACHE, 'v15_tab270_un.parquet')
has_un   = os.path.exists(un_fp)
X_un_270 = pd.read_parquet(un_fp) if has_un else None

F16_tr = pd.read_parquet(os.path.join(CACHE, 'v16_feat58_tr.parquet')).reindex(X_tr_270.index)
F16_te = pd.read_parquet(os.path.join(CACHE, 'v16_feat58_te.parquet')).reindex(X_te_270.index)
F16_un = pd.read_parquet(os.path.join(CACHE, 'v16_feat58_un.parquet')).reindex(X_un_270.index) if has_un else None

F17_tr = pd.read_parquet(os.path.join(CACHE, 'v17_feat45_tr.parquet')).reindex(X_tr_270.index)
F17_te = pd.read_parquet(os.path.join(CACHE, 'v17_feat45_te.parquet')).reindex(X_te_270.index)
F17_un = pd.read_parquet(os.path.join(CACHE, 'v17_feat45_un.parquet')).reindex(X_un_270.index) if has_un else None

X_tr = pd.concat([X_tr_270, F16_tr, F17_tr], axis=1)
X_te = pd.concat([X_te_270, F16_te, F17_te], axis=1)
X_un = pd.concat([X_un_270, F16_un, F17_un], axis=1) if has_un else None
assert list(X_tr.columns) == list(X_te.columns) and not X_tr.columns.duplicated().any()
del X_tr_270, X_te_270, X_un_270, F17_tr, F17_te, F17_un
gc.collect()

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

cat_cols = ['v_vessel_type', 'v_flag', 'partner_vtype']
num_cols = [c for c in X_tr.columns if c not in cat_cols]
dfs_all  = [X_tr, X_te] + ([X_un] if has_un else [])
for c in cat_cols:
    cats = pd.Index(['MISSING'])
    for d in dfs_all:
        s_str = d[c].astype(str).replace({'nan': 'MISSING', 'None': 'MISSING', '<NA>': 'MISSING'})
        cats = cats.union(pd.Index(s_str.unique()))
    for d in dfs_all:
        s_str = d[c].astype(str).replace({'nan': 'MISSING', 'None': 'MISSING', '<NA>': 'MISSING'})
        d[c] = pd.Categorical(s_str, categories=cats)
for d in dfs_all:
    d[num_cols] = d[num_cols].replace([np.inf, -np.inf], np.nan).astype(np.float32)

splits = list(GroupKFold(n_splits=5).split(X_tr, y, groups=spatial_groups))
counts = np.bincount(y, minlength=n_cls)
cls_w  = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)
w_base = (cls_w[y] * clean_w * w_dom).astype(np.float32)

probe_idx = np.concatenate([np.where(y == c)[0][:15] for c in range(n_cls)])
XGB_DEV = 'cuda'
try:
    _xm = xgb.XGBClassifier(
        n_estimators=5, max_depth=3, max_bin=256, tree_method='hist', device='cuda',
        enable_categorical=True, max_cat_to_onehot=4, eval_metric='mlogloss', random_state=0
    )
    _xm.fit(X_tr.iloc[probe_idx], y[probe_idx], sample_weight=w_base[probe_idx], verbose=False)
    del _xm
except Exception as e:
    XGB_DEV = 'cpu'
    print(f"[Probe] XGBoost CUDA fallback: {e}")
print(f"[v20 Ready in {time.time()-T_START:.1f}s] Matrix={X_tr.shape} | XGBoost={XGB_DEV}")

# ==============================================================================
# 2. ZERO-TRANSFORMER BoB CONSENSUS POOL
# ==============================================================================
v18cb = np.load(os.path.join(CACHE, 'v18_ckpt_cb373.npz'))
v18ov = np.load(os.path.join(CACHE, 'v18_ckpt_ovr373.npz'))
v17m  = np.load(os.path.join(CACHE, 'v17_models_oof_pt.npz'))
v17lg = np.load(os.path.join(CACHE, 'v17_ckpt_bob_lgb.npz'))
v16m  = np.load(os.path.join(CACHE, 'v16_models_oof_pt.npz'))
v16f  = np.load(os.path.join(CACHE, 'v16_titan_final_oof_pt.npz'))
v16b  = np.load(os.path.join(CACHE, 'v16_ckpt_base_lgb.npz'))
v12m  = np.load(os.path.join(CACHE, 'v12_models_oof_pt.npz'))
v11s  = np.load(os.path.join(CACHE, 'v11_seq_oof_pt.npz'))
v10f  = np.load(os.path.join(CACHE, 'v10_final_oof_pt.npz'))

oof_v16_base, pt_v16_base = v16b['oof'], v16b['pt']

P_te_1 = saerens_prior_align(v16f['P_as_te'],    fleet_adj_priors, damp=0.70)
P_te_2 = saerens_prior_align(v17m['pt_bob_lgb'], fleet_adj_priors, damp=0.70)
P_te_3 = saerens_prior_align(v17m['pt_hier'],    fleet_adj_priors, damp=0.70)
P_te_4 = saerens_prior_align(v17m['pt_bob_et'],  fleet_adj_priors, damp=0.70)
P_te_c = norm_p(0.35 * P_te_1 + 0.25 * P_te_2 + 0.20 * P_te_3 + 0.20 * P_te_4)
ag_te  = sum((P.argmax(1) == P_te_c.argmax(1)).astype(np.int32) for P in (P_te_1, P_te_2, P_te_3, P_te_4))

if has_un and 'pu' in v16b:
    P_un_1 = saerens_prior_align(v16b['pu'], fleet_adj_priors, damp=0.70)
    if 's1_pu' in meta and len(meta['s1_pu']) == len(X_un):
        P_un_2 = saerens_prior_align(meta['s1_pu'], fleet_adj_priors, damp=0.70)
        P_un_c = norm_p(0.72 * P_un_1 + 0.28 * P_un_2)
        ag_un  = 1 + (P_un_1.argmax(1) == P_un_2.argmax(1)).astype(np.int32) * 3
    else:
        P_un_c = P_un_1
        ag_un  = np.full(len(X_un), 3, dtype=np.int32)
    X_bob_pool = pd.concat([X_te, X_un], axis=0)
    P_bob_cons = np.vstack([P_te_c, P_un_c])
    agree_bob  = np.concatenate([ag_te, ag_un])
else:
    X_bob_pool = X_te
    P_bob_cons = P_te_c
    agree_bob  = ag_te

top1_b = P_bob_cons.argmax(1)
part_b = np.partition(P_bob_cons, -2, axis=1)
marg_b = part_b[:, -1] - part_b[:, -2]
sel_idx, sel_y, sel_w = [], [], []
for c in range(n_cls):
    ic = np.where(top1_b == c)[0]
    if len(ic) == 0:
        od = np.argsort(-P_bob_cons[:, c])[:45]
        sel_idx.append(od); sel_y.append(np.full(len(od), c, dtype=np.int64)); sel_w.append(np.full(len(od), 0.35, dtype=np.float32))
        continue
    st_ = ic[(agree_bob[ic] >= 3) & (marg_b[ic] >= 0.22)]
    if len(st_) >= 50:
        sub = st_[np.argsort(-marg_b[st_])[:440]]
        ws  = np.clip(0.45 + 0.35 * marg_b[sub], 0.45, 0.78).astype(np.float32)
    else:
        sub = ic[np.argsort(-marg_b[ic])[:min(len(ic), 50)]]
        ws  = np.clip(0.35 + 0.30 * marg_b[sub], 0.35, 0.65).astype(np.float32)
    sel_idx.append(sub); sel_y.append(np.full(len(sub), c, dtype=np.int64)); sel_w.append(ws)

ai = np.concatenate(sel_idx); ay = np.concatenate(sel_y); aw = np.concatenate(sel_w)
ow = np.argsort(-aw); ai, ay, aw = ai[ow], ay[ow], aw[ow]
_, up = np.unique(ai, return_index=True)
bob_idx, bob_y, bob_w = ai[up], ay[up], aw[up]
X_bob_sel = X_bob_pool.iloc[bob_idx]
w_bob_fin = (cls_w[bob_y] * bob_w).astype(np.float32)
print(f"[v20 Zero-Trans BoB Pool] Selected {len(bob_idx)} ships covering {len(np.unique(bob_y))}/18 classes")

# ==============================================================================
# 3. FAMILY 1: v20 RANDOMIZED-SPLIT LIGHTGBM (extra_trees=True, 2 SEEDS)
# ==============================================================================
ck_etlgb = os.path.join(CACHE, 'v20_ckpt_lgb_et.npz')
if os.path.exists(ck_etlgb):
    d = np.load(ck_etlgb); oof_v20_lgbet, pt_v20_lgbet = d['oof'], d['pt']
    print(f"[1. v20 LGB-ExtraTrees (RESUMED)] OOF={fast_macro_f1(y, oof_v20_lgbet.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v20_lgbet)):.5f}")
else:
    t0 = time.time()
    oof_v20_lgbet = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v20_lgbet  = np.zeros((len(X_te), n_cls), dtype=np.float64)
    for sd, nl, ff in [(2001, 63, 0.38), (2002, 47, 0.32)]:
        P_l = dict(objective='multiclass', num_class=n_cls, learning_rate=0.035, num_leaves=nl,
                   min_child_samples=22, feature_fraction=ff, bagging_fraction=0.80, bagging_freq=1,
                   extra_trees=True, lambda_l1=1.2, lambda_l2=6.0, verbose=-1, n_jobs=-1, seed=sd)
        for tr_i, va_i in splits:
            Xc = pd.concat([X_tr.iloc[tr_i], X_bob_sel], axis=0)
            yc = np.concatenate([y[tr_i], bob_y]); wc = np.concatenate([w_base[tr_i], w_bob_fin])
            m  = lgb.train(P_l, lgb.Dataset(Xc, yc, weight=wc), 2200,
                           valid_sets=[lgb.Dataset(X_tr.iloc[va_i], y[va_i])],
                           callbacks=[lgb.early_stopping(70, verbose=False)])
            oof_v20_lgbet[va_i] += m.predict(X_tr.iloc[va_i], num_iteration=m.best_iteration) / 2.0
            pt_v20_lgbet        += m.predict(X_te, num_iteration=m.best_iteration) / 10.0
    np.savez(ck_etlgb, oof=oof_v20_lgbet, pt=pt_v20_lgbet)
    print(f"[1. v20 LGB-ExtraTrees (2-seed)] OOF={fast_macro_f1(y, oof_v20_lgbet.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v20_lgbet)):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 4. FAMILY 2: v20 XGBOOST LOSSGUIDE CUDA (max_leaves=48)
# ==============================================================================
ck_xgblg = os.path.join(CACHE, 'v20_ckpt_xgb_lg.npz')
if os.path.exists(ck_xgblg):
    d = np.load(ck_xgblg); oof_v20_xgblg, pt_v20_xgblg = d['oof'], d['pt']
    print(f"[2. v20 XGB-LossGuide (RESUMED)] OOF={fast_macro_f1(y, oof_v20_xgblg.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v20_xgblg)):.5f}")
else:
    t0 = time.time()
    oof_v20_xgblg = np.zeros((len(y), n_cls), dtype=np.float64)
    pt_v20_xgblg  = np.zeros((len(X_te), n_cls), dtype=np.float64)
    for fold, (tr_i, va_i) in enumerate(splits):
        Xc = pd.concat([X_tr.iloc[tr_i], X_bob_sel], axis=0)
        yc = np.concatenate([y[tr_i], bob_y]); wc = np.concatenate([w_base[tr_i], w_bob_fin])
        xm = xgb.XGBClassifier(
            n_estimators=1800, learning_rate=0.036, max_depth=0, max_leaves=48, grow_policy='lossguide',
            min_child_weight=8, subsample=0.80, colsample_bytree=0.40, reg_alpha=1.5, reg_lambda=8.0,
            max_bin=256, tree_method='hist', device=XGB_DEV, enable_categorical=True,
            max_cat_to_onehot=4, max_cat_threshold=32, random_state=2020 + fold,
            n_jobs=-1, early_stopping_rounds=55, eval_metric='mlogloss'
        )
        xm.fit(Xc, yc, sample_weight=wc, eval_set=[(X_tr.iloc[va_i], y[va_i])], verbose=False)
        oof_v20_xgblg[va_i] = xm.predict_proba(X_tr.iloc[va_i])
        pt_v20_xgblg       += xm.predict_proba(X_te) / 5.0
        del xm; gc.collect()
    np.savez(ck_xgblg, oof=oof_v20_xgblg, pt=pt_v20_xgblg)
    print(f"[2. v20 XGB-LossGuide ({XGB_DEV})] OOF={fast_macro_f1(y, oof_v20_xgblg.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v20_xgblg)):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 5. FAMILY 3: v20 3-CLUSTER HIERARCHICAL EXTRATREES SPECIALIST
# ==============================================================================
ck_het = os.path.join(CACHE, 'v20_ckpt_hier_et.npz')
if os.path.exists(ck_het):
    d = np.load(ck_het); oof_v20_het, pt_v20_het = d['oof'], d['pt']
    print(f"[3. v20 Hier-ExtraTrees (RESUMED)] OOF={fast_macro_f1(y, oof_v20_het.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_v20_het)):.5f}")
else:
    t0 = time.time()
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
    y_cl = cls_to_cl[y]; bob_y_cl = cls_to_cl[bob_y]

    oof_r = np.zeros((len(y), 3)); pt_r = np.zeros((len(X_te), 3))
    for fold, (tr_i, va_i) in enumerate(splits):
        Xc = pd.concat([X_tr.iloc[tr_i], X_bob_sel], axis=0)
        yc = np.concatenate([y_cl[tr_i], bob_y_cl])
        wc = np.concatenate([(clean_w * w_dom)[tr_i], bob_w * 0.70])
        mr = lgb.train(dict(objective='multiclass', num_class=3, learning_rate=0.04, num_leaves=47,
                            feature_fraction=0.50, bagging_fraction=0.80, bagging_freq=1,
                            lambda_l2=5.0, verbose=-1, n_jobs=-1, seed=2040 + fold),
                       lgb.Dataset(Xc, yc, weight=wc), 1200,
                       valid_sets=[lgb.Dataset(X_tr.iloc[va_i], y_cl[va_i])],
                       callbacks=[lgb.early_stopping(50, verbose=False)])
        oof_r[va_i] = mr.predict(X_tr.iloc[va_i], num_iteration=mr.best_iteration)
        pt_r       += mr.predict(X_te, num_iteration=mr.best_iteration) / 5.0

    top185 = list(pd.Series(v17lg['gain_imp'], index=X_tr.columns).sort_values(ascending=False).head(185).index)
    def prep_et(df_tr_in, df_va_in, df_te_in):
        def _a(d):
            a = np.empty((len(d), d.shape[1]), dtype=np.float32)
            for j, col in enumerate(d.columns):
                a[:, j] = d[col].cat.codes.to_numpy(dtype=np.float32) if str(d[col].dtype) == 'category' else d[col].to_numpy(dtype=np.float32, na_value=np.nan)
            return a
        Atr, Ava, Ate = _a(df_tr_in), _a(df_va_in), _a(df_te_in)
        med = np.nanmedian(Atr, axis=0); med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
        return np.where(np.isnan(Atr), med, Atr), np.where(np.isnan(Ava), med, Ava), np.where(np.isnan(Ate), med, Ate)

    oof_v20_het = np.zeros((len(y), n_cls)); pt_v20_het = np.zeros((len(X_te), n_cls))
    for k, idxs_k in enumerate(cl_cls_idxs):
        K_loc = len(idxs_k); lmap = {ci: j for j, ci in enumerate(idxs_k)}
        ok_ = np.zeros((len(y), K_loc)); pk_ = np.zeros((len(X_te), K_loc))
        bm_ = (bob_y_cl == k); Xbk = X_bob_sel.iloc[bm_][top185]
        ybk = np.array([lmap[ci] for ci in bob_y[bm_]], dtype=np.int64)
        wbk = (cls_w[bob_y[bm_]] * bob_w[bm_]).astype(np.float32)
        for fold, (tr_i, va_i) in enumerate(splits):
            trk = tr_i[y_cl[tr_i] == k]; ytk = np.array([lmap[ci] for ci in y[trk]], dtype=np.int64)
            Xc = pd.concat([X_tr.iloc[trk][top185], Xbk], axis=0)
            yc = np.concatenate([ytk, ybk]); wc = np.concatenate([w_base[trk], wbk])
            Atr, Ava, Ate = prep_et(Xc, X_tr.iloc[va_i][top185], X_te[top185])
            et = ExtraTreesClassifier(n_estimators=450, max_depth=28, min_samples_leaf=2, max_features=0.22,
                                      random_state=2060 + k * 10 + fold, n_jobs=-1)
            et.fit(Atr, yc, sample_weight=wc)
            ok_[va_i] = et.predict_proba(Ava); pk_ += et.predict_proba(Ate) / 5.0
            del et, Atr, Ava, Ate; gc.collect()
        ok_c = np.zeros_like(ok_); pk_c = np.zeros_like(pk_)
        for tr_i, va_i in splits:
            trk = tr_i[y_cl[tr_i] == k]; ytk = np.array([lmap[ci] for ci in y[trk]], dtype=np.int64)
            tk, bk = fit_temp_bias(ok_[trk], ytk)
            ok_c[va_i] = apply_temp_bias(ok_[va_i], tk, bk); pk_c += apply_temp_bias(pk_, tk, bk) / 5.0
        for j, ci in enumerate(idxs_k):
            oof_v20_het[:, ci] = oof_r[:, k] * ok_c[:, j]
            pt_v20_het[:, ci]  = pt_r[:, k]  * pk_c[:, j]
    oof_v20_het = norm_p(oof_v20_het); pt_v20_het = norm_p(pt_v20_het)
    np.savez(ck_het, oof=oof_v20_het, pt=pt_v20_het)
    print(f"[3. v20 3-Cluster Hier-ET] OOF={fast_macro_f1(y, oof_v20_het.argmax(1), n_cls):.5f} | NLL={log_loss(y, oof_v20_het):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 6. ZERO-TRANSFORMER GRAND POOL + SURGICAL PRO v6 (STRICT PROTECTED MASK)
# ==============================================================================
def fit_geom_pool(prob_list, y_true, l2_b=1e-3, l2_w=5e-3):
    lps = [np.log(norm_p(P)) - np.log(norm_p(P)).mean(axis=1, keepdims=True) for P in prob_list]
    M_ = len(lps); n, k = lps[0].shape; r_idx = np.arange(n)
    def fn(params):
        w, b = params[:M_], params[M_:]
        z = np.empty((n, k), dtype=np.float64); z[:] = b[None, :]
        for m in range(M_): z += w[m] * lps[m]
        zm = z.max(axis=1, keepdims=True); ez = np.exp(z - zm); se = ez.sum(axis=1, keepdims=True); q = ez / se
        loss = -(z[r_idx, y_true] - zm[:, 0] - np.log(se[:, 0])).mean() + 0.5 * l2_b * np.sum(b * b) + 0.5 * l2_w * np.sum(w * w)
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
        return -np.log(mix).mean() + 0.5 * l2_u * float(np.sum(u * u)), w * (gw - np.dot(w, gw)) + l2_u * u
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

zt18_names = [
    'v20_LGB_ET', 'v20_XGB_LG', 'v20_Hier_ET',
    'v17_BoB_LGB', 'v17_Hier', 'v17_ET185', 'v17_XGB',
    'v18_CB373',   'v18_OvR373',
    'v16_BoB_LGB', 'v16_BoB_XGB', 'v16_BoB_CB', 'v16_BoB_OvR', 'v16_Base_LGB',
    'v12_BoB_ET',  'v12_BoB_LGB', 'v11_NN',     'v10_TreesDA'
]
zt18_tr = [
    norm_p(oof_v20_lgbet), norm_p(oof_v20_xgblg), norm_p(oof_v20_het),
    norm_p(v17m['oof_bob_lgb']), norm_p(v17m['oof_hier']), norm_p(v17m['oof_bob_et']), norm_p(v17m['oof_bob_xgb']),
    norm_p(v18cb['oof']),        norm_p(v18ov['oof']),
    norm_p(v16m['oof_bob_lgb']), norm_p(v16m['oof_bob_xgb']), norm_p(v16m['oof_bob_cb']), norm_p(v16m['oof_ovr']), norm_p(oof_v16_base),
    norm_p(v12m['oof_bob_et']),  norm_p(v12m['oof_bob_lgb']), norm_p(v11s['oof']),         norm_p(v10f['oof'])
]
zt18_te = [
    norm_p(pt_v20_lgbet),  norm_p(pt_v20_xgblg),  norm_p(pt_v20_het),
    norm_p(v17m['pt_bob_lgb']),  norm_p(v17m['pt_hier']),  norm_p(v17m['pt_bob_et']),  norm_p(v17m['pt_bob_xgb']),
    norm_p(v18cb['pt']),         norm_p(v18ov['pt']),
    norm_p(v16m['pt_bob_lgb']),  norm_p(v16m['pt_bob_xgb']),  norm_p(v16m['pt_bob_cb']),  norm_p(v16m['pt_ovr']),  norm_p(pt_v16_base),
    norm_p(v12m['pt_bob_et']),   norm_p(v12m['pt_bob_lgb']),  norm_p(v11s['pt']),          norm_p(v10f['pt'])
]

og = np.zeros_like(zt18_tr[0]); pg = np.zeros_like(zt18_te[0])
ol = np.zeros_like(zt18_tr[0]); pl = np.zeros_like(zt18_te[0])
wl_f = []
for tr_i, va_i in splits:
    wg, bg = fit_geom_pool([P[tr_i] for P in zt18_tr], y[tr_i])
    og[va_i] = apply_geom_pool([P[va_i] for P in zt18_tr], wg, bg)
    pg      += apply_geom_pool(zt18_te, wg, bg) / 5.0
    ctr, cva, cte = [], [], []
    for Ptr, Pte in zip(zt18_tr, zt18_te):
        tm, bm = fit_temp_bias(Ptr[tr_i], y[tr_i])
        ctr.append(apply_temp_bias(Ptr[tr_i], tm, bm))
        cva.append(apply_temp_bias(Ptr[va_i], tm, bm))
        cte.append(apply_temp_bias(Pte,       tm, bm))
    wl = fit_linear_simplex(ctr, y[tr_i]); wl_f.append(wl)
    ol[va_i] = sum(wl[m] * cva[m] for m in range(len(zt18_tr)))
    pl      += sum(wl[m] * cte[m] for m in range(len(zt18_tr))) / 5.0

Po_zt18 = norm_p(0.55 * og + 0.45 * ol)
Pt_zt18 = norm_p(0.55 * pg + 0.45 * pl)
print("\n[v20 18-Model Zero-Trans Lin weights]:", {nm: round(float(v), 3) for nm, v in zip(zt18_names, np.mean(wl_f, 0)) if v >= 0.01})

Po_v16, Pt_v16 = norm_p(v16f['P_as_oof']), norm_p(v16f['P_as_te'])
cands = []
for name, Po, Pt in [
    ("v16_Anchor_03911LB", Po_v16, Pt_v16),
    ("ZT18_Pure_ZeroTrans", Po_zt18, Pt_zt18),
    ("Crown_50ZT18_50v16",  norm_p(0.50 * Po_zt18 + 0.50 * Po_v16), norm_p(0.50 * Pt_zt18 + 0.50 * Pt_v16)),
    ("Crown_65ZT18_35v16",  norm_p(0.65 * Po_zt18 + 0.35 * Po_v16), norm_p(0.65 * Pt_zt18 + 0.35 * Pt_v16)),
]:
    fold_lm = [np.log(fit_mults_fast(Po[tr_i], y[tr_i])) for tr_i, _ in splits]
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
    print(f"  [{name:22s}] NLL={nll_v:.5f} | Honest Spatial-CV={best_cv:.5f} (sh={best_sh:.2f})")
    cands.append((name, best_cv, nll_v, Po, Pt, best_pr, best_m))

v20_cands = [c for c in cands if c[0] != "v16_Anchor_03911LB"]
win_name, win_cv, win_nll, P_as_oof, P_as_te, oof_win_pr, win_mults = max(v20_cands, key=lambda x: (round(x[1], 5), -x[2]))
print(f"\n>>> v20 CROWN WINNER: {win_name} | Honest Spatial-CV={win_cv:.5f} (vs v16 {cands[0][1]:.5f}: {win_cv-cands[0][1]:+.5f}) | NLL={win_nll:.5f}")
print(classification_report(y, oof_win_pr, target_names=classes, digits=4))

# ==============================================================================
# 7. SAERENS EM + SURGICAL PRO v6 (STRICT PROTECTED MASK + EXACT ALIGNMENT)
# ==============================================================================
P_bob_te    = saerens_prior_align(P_as_te, fleet_adj_priors, damp=0.72, clip_ratio=(0.35, 2.50))
Q_te_bob    = norm_p(P_bob_te * win_mults)
pt_ovr_comb = 0.50 * v18ov['pt_bin'] + 0.50 * v16m['pt_ovr_bin']
np.savez(os.path.join(CACHE, 'v20_crown_final_oof_pt.npz'),
         P_as_oof=P_as_oof, P_as_te=P_as_te, P_bob_te=P_bob_te, mults=win_mults, Q_te_bob=Q_te_bob)

fleet_exp_15k = fleet_adj_priors * len(X_te)
s10_raw       = pd.read_csv(find_csv('submission_10_c.csv'))
orig_id_order = s10_raw['id'].values
assert set(orig_id_order) == set(X_te.index), "ID mismatch between s10 and X_te!"

s10_idx  = s10_raw.set_index('id')['label'].reindex(X_te.index).map(cls_to_i).to_numpy(dtype=np.int64)
s7_fp    = find_csv('submission_07_c.csv')
s7_idx   = pd.read_csv(s7_fp).set_index('id')['label'].reindex(X_te.index).map(cls_to_i).to_numpy(dtype=np.int64) if s7_fp else None
v16p_fp  = find_csv('submission_v16_PRO3_11pct_PHYS.csv')
v16p_idx = pd.read_csv(v16p_fp).set_index('id')['label'].reindex(X_te.index).map(cls_to_i).to_numpy(dtype=np.int64) if v16p_fp else None

dim_j_te = F16_te['v16_dim_jump_max'].to_numpy(dtype=np.float32)
dra_j_te = F16_te['v16_dra_jmax'].to_numpy(dtype=np.float32)
t80_te   = F16_te['v16_T_far80_sum'].to_numpy(dtype=np.float32)
id_i     = cls_to_i['identity_swap']
gps_i    = cls_to_i['gps_spoofing']
gd_i     = cls_to_i['going_dark']
trw_i    = cls_to_i['trawling']
rs_i     = cls_to_i['research_survey']
st_i     = cls_to_i['sanctions_tanker']
hard_id_mask  = (dim_j_te > 10.0) | ((dim_j_te > 0.5) & (dra_j_te > 1.5))
hard_gps_mask = (t80_te > 0.0)

s10_counts = np.bincount(s10_idx, minlength=n_cls).astype(np.float64)
bloat      = s10_counts / np.maximum(fleet_exp_15k, 1.0)
row_ar     = np.arange(len(s10_idx))
Q_friend   = np.zeros_like(Q_te_bob)
Q_friend[row_ar, s10_idx] = 1.0

def surgical_pro_v6(base_beta, max_gd=510):
    dest_mult = np.ones(n_cls, dtype=np.float64)
    dest_mult[gd_i]                           = 0.55
    dest_mult[cls_to_i['unlicensed_fishing']] = 0.80
    dest_mult[cls_to_i['longlining']]         = 0.86
    dest_mult[rs_i]                           = 0.86
    dest_mult[cls_to_i['tanker_transit']]     = 0.92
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

    tr_elig = np.where((cand == rs_i) & (~protected) & (P_bob_te.argmax(1) == trw_i) & (P_bob_te[:, trw_i] >= 0.305))[0]
    if len(tr_elig) > 0:
        cand[tr_elig] = trw_i
        protected[tr_elig] = True

    gd_rows = np.where((cand == gd_i) & (~protected))[0]
    if len(gd_rows) > max_gd:
        alt_q = Q_eff[gd_rows].copy()
        alt_q[:, gd_i] = -1e9
        alt_q[:, rs_i] *= 0.85
        best_alt_cls = alt_q.argmax(1)
        best_alt_val = alt_q[np.arange(len(gd_rows)), best_alt_cls]
        keep_score   = P_bob_te[gd_rows, gd_i] - 0.35 * best_alt_val
        trim_elig    = np.where(P_bob_te[gd_rows, gd_i] < 0.35)[0]
        n_trim       = min(len(gd_rows) - max_gd, len(trim_elig))
        if n_trim > 0:
            pick = trim_elig[np.argsort(keep_score[trim_elig])[:n_trim]]
            cand[gd_rows[pick]] = best_alt_cls[pick]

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

    if s7_idx is not None:
        chg_s7 = (s7_idx != s10_idx)
        margin = Q_eff[row_ar, cand] - Q_eff[row_ar, s10_idx]
        guard  = chg_s7 & (cand == s7_idx) & (margin < 0.65) & (~protected)
        cand[guard] = s10_idx[guard]

    # Hard physics strictly applied & locked in protected mask
    cand[hard_id_mask]  = id_i
    cand[hard_gps_mask] = gps_i
    protected[hard_id_mask | hard_gps_mask] = True

    cur_st = int((cand == st_i).sum())
    if cur_st < 201:
        st_elig = np.where((cand != st_i) & (~protected) & (P_bob_te[:, st_i] >= 0.20))[0]
        if len(st_elig) > 0:
            need = min(201 - cur_st, len(st_elig))
            pick = st_elig[np.argsort(-P_bob_te[st_elig, st_i])[:need]]
            cand[pick] = st_i
            protected[pick] = True

    for cname, min_c in [('catch_transshipment', 368), ('unlicensed_fishing', 480), ('rescue_assist', 78)]:
        ci = cls_to_i[cname]
        cur_c = int((cand == ci).sum())
        if cur_c < min_c:
            pruned = np.where((s10_idx == ci) & (cand != ci) & (~protected))[0]
            if len(pruned) > 0:
                need = min(min_c - cur_c, len(pruned))
                margins = blend_score[pruned, cand[pruned]] - blend_score[pruned, ci]
                pick = pruned[np.argsort(margins)[:need]]
                cand[pick] = ci
                protected[pick] = True
    return cand

best_b, best_d = 0.06, 999.0
for b in np.linspace(0.01, 0.25, 97):
    cb = surgical_pro_v6(b, max_gd=510)
    d = abs((cb != s10_idx).mean() - 0.115)
    if d < best_d:
        best_d, best_b = d, b

p_crown = surgical_pro_v6(best_b, max_gd=510)
out_fp  = os.path.join(DATA, 'submission_v20_FINAL_CROWN.csv')
s_out   = pd.Series(np.array(classes)[p_crown], index=X_te.index).reindex(orig_id_order)
df_out  = pd.DataFrame({'id': orig_id_order, 'label': s_out.values})
assert len(df_out) == 15000 and list(df_out.columns) == ['id', 'label'] and df_out['label'].isna().sum() == 0
assert set(df_out['label']).issubset(set(classes))
df_out.to_csv(out_fp, index=False)

print(f"\n=== v20 FINAL CROWN SAFETY AUDIT (beta={best_b:.3f}) ===")
v16_comp = f" | vs v16_03911={(p_crown==v16p_idx).mean()*100:.2f}% ({(p_crown!=v16p_idx).sum()} diff)" if v16p_idx is not None else ""
print(f"  submission_v20_FINAL_CROWN.csv : vs s10={(p_crown==s10_idx).mean()*100:.2f}% ({(p_crown!=s10_idx).sum()} ovr){v16_comp}")

audit_cols = {
    'fleet_exp': fleet_exp_15k.round(0).astype(int),
    's10_03826': s10_counts.astype(int),
}
if v16p_idx is not None:
    audit_cols['v16_03911'] = np.bincount(v16p_idx, minlength=n_cls)
audit_cols['v20_CROWN'] = np.bincount(p_crown, minlength=n_cls)
if v16p_idx is not None:
    audit_cols['d(v20-16)'] = np.bincount(p_crown, minlength=n_cls) - np.bincount(v16p_idx, minlength=n_cls)
print("\n=== v20 FINAL CROWN CLASS DISTRIBUTION AUDIT ===")
print(pd.DataFrame(audit_cols, index=classes).to_string())

if v16p_idx is not None:
    dm = p_crown != v16p_idx
    print(f"\n=== TOP 15 FLIPS (v16_03911 -> v20_CROWN) [total={dm.sum()}] ===")
    print(pd.DataFrame({'v16_03911': np.array(classes)[v16p_idx[dm]], 'v20_CROWN': np.array(classes)[p_crown[dm]]}).value_counts().head(15).to_string())

print(f"\n>>> v20 FINAL CROWN COMPLETE! Total runtime: {(time.time()-T_START)/60:.1f} min")
