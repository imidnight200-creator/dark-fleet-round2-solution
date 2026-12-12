r"""
Dark Fleet Round 2 - v15b TITAN FINAL (BoB CatBoost GPU + BoB XGBoost 3.2 GPU +
18-Class Binary OvR Specialists + 14-Model Strict Nested Level-2 Super-Pool + TITAN Surgical Pro)
Loads cached 270-feature parquets from v15a in <2s. Total runtime: ~15-20 min on RTX 4050.
"""
import os, gc, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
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
        step  = tgt / np.maximum(Q.mean(axis=0), 1e-9)
        d_new = np.clip(d * step, clip_ratio[0], clip_ratio[1])
        d_new /= np.exp(np.mean(np.log(d_new)))
        if np.max(np.abs(d_new - d)) < tol:
            d = d_new; break
        d = d_new
    Q = P * d[None, :]
    return Q / Q.sum(axis=1, keepdims=True)

# ==============================================================================
# 1. FAST LOAD CACHED 270-FEATURE PARQUETS & UNIFY CATEGORICALS (<2s)
# ==============================================================================
tab_tr_fp = os.path.join(CACHE, 'v15_tab270_tr.parquet')
tab_te_fp = os.path.join(CACHE, 'v15_tab270_te.parquet')
tab_un_fp = os.path.join(CACHE, 'v15_tab270_un.parquet')
meta_fp   = os.path.join(CACHE, 'v15_meta.npz')
assert os.path.exists(tab_tr_fp) and os.path.exists(meta_fp), "Run v15a first to build v15_tab270 cache!"

X_tr_s2 = pd.read_parquet(tab_tr_fp)
X_te_s2 = pd.read_parquet(tab_te_fp)
has_un  = os.path.exists(tab_un_fp)
X_un_s2 = pd.read_parquet(tab_un_fp) if has_un else None

meta_d = np.load(meta_fp)
y                = meta_d['y'].astype(np.int64)
spatial_groups   = meta_d['spatial_groups']
clean_w          = meta_d['clean_w'].astype(np.float32)
w_dom            = meta_d['w_dom'].astype(np.float32)
fleet_adj_priors = meta_d['fleet_adj_priors'].astype(np.float64)
train_priors     = meta_d['train_priors'].astype(np.float64)
s1_pu            = meta_d['s1_pu'].astype(np.float64) if 's1_pu' in meta_d else None

labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
classes   = sorted(labels_df['label'].unique())
cls_to_i  = {c: i for i, c in enumerate(classes)}
n_cls     = len(classes)

cat_cols = ['v_vessel_type', 'v_flag', 'partner_vtype']
num_cols = [c for c in X_tr_s2.columns if c not in cat_cols]
dfs_all  = [X_tr_s2, X_te_s2] + ([X_un_s2] if has_un else [])

# Unify exact Categorical dictionary across tr/te/un for LightGBM & XGBoost 3.2 native cats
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

# Clean string-categorical copies for CatBoost 1.2.10 (zero NaN cat errors!)
def make_cb_df(df):
    out = df.copy()
    for c in cat_cols:
        out[c] = out[c].astype(str).fillna('MISSING')
    return out

X_cb_tr = make_cb_df(X_tr_s2)
X_cb_te = make_cb_df(X_te_s2)
X_cb_un = make_cb_df(X_un_s2) if has_un else None

splits = list(GroupKFold(n_splits=5).split(X_tr_s2, y, groups=spatial_groups))
counts = np.bincount(y, minlength=n_cls)
cls_w  = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)
w_base = (cls_w[y] * clean_w * w_dom).astype(np.float32)

print(f"[Loaded Cached Tab270 in {time.time()-T_START:.1f}s] Train {X_tr_s2.shape} | Test {X_te_s2.shape} | Unlab {X_un_s2.shape if has_un else 'None'}")

# ==============================================================================
# 2. 1-SECOND GPU HARDWARE PROBE (XGBoost 3.2 CUDA + CatBoost 1.2.10 GPU)
# ==============================================================================
XGB_DEV = 'cuda'
try:
    _xm = xgb.XGBClassifier(n_estimators=5, max_depth=3, tree_method='hist', device='cuda',
                            enable_categorical=True, eval_metric='mlogloss', random_state=0)
    _xm.fit(X_tr_s2.iloc[:300], y[:300], verbose=False)
    del _xm
except Exception as e:
    XGB_DEV = 'cpu'
    print(f"[Probe] XGBoost GPU fallback to CPU: {e}")

CB_TASK = 'GPU'
try:
    _cp = Pool(X_cb_tr.iloc[:300], y[:300], cat_features=cat_cols, weight=w_base[:300])
    _cm = CatBoostClassifier(iterations=5, depth=4, loss_function='MultiClass',
                             task_type='GPU', gpu_ram_part=0.75, border_count=128, verbose=False)
    _cm.fit(_cp)
    del _cm, _cp
except Exception as e:
    CB_TASK = 'CPU'
    print(f"[Probe] CatBoost GPU fallback to CPU: {e}")
print(f"[GPU Probe Passed] XGBoost={XGB_DEV} | CatBoost={CB_TASK}")

# ==============================================================================
# 3. BASE XGBOOST 3.2 GPU (NATIVE CATEGORICALS) -> ENHANCES 40K BoB CONSENSUS
# ==============================================================================
t0 = time.time()
oof_xgb_base = np.zeros((len(y), n_cls), dtype=np.float64)
pt_xgb_base  = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
pu_xgb_base  = np.zeros((len(X_un_s2), n_cls), dtype=np.float64) if has_un else None

for fold, (tr_i, va_i) in enumerate(splits):
    xm = xgb.XGBClassifier(
        n_estimators=1800, learning_rate=0.035, max_depth=6, min_child_weight=5,
        subsample=0.80, colsample_bytree=0.50, reg_alpha=1.0, reg_lambda=4.0,
        tree_method='hist', device=XGB_DEV, enable_categorical=True,
        max_cat_to_onehot=4, max_cat_threshold=32,
        random_state=1501 + fold, n_jobs=-1, early_stopping_rounds=65, eval_metric='mlogloss'
    )
    xm.fit(X_tr_s2.iloc[tr_i], y[tr_i], sample_weight=w_base[tr_i],
           eval_set=[(X_tr_s2.iloc[va_i], y[va_i])], verbose=False)
    oof_xgb_base[va_i] = xm.predict_proba(X_tr_s2.iloc[va_i])
    pt_xgb_base       += xm.predict_proba(X_te_s2) / 5.0
    if has_un:
        pu_xgb_base   += xm.predict_proba(X_un_s2) / 5.0
    del xm; gc.collect()

print(f"[1. v15b Base XGBoost ({XGB_DEV})] OOF={fast_macro_f1(y, oof_xgb_base.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_xgb_base)):.5f} | {time.time()-t0:.1f}s")

# ==============================================================================
# 4. BUILD UPGRADED ALL-18-CLASS BoB CONSENSUS POOL (v15a + v12 + v11 + XGB)
# ==============================================================================
v15a_d = np.load(os.path.join(CACHE, 'v15a_transformer_oof_pt.npz'))
v12_d  = np.load(os.path.join(CACHE, 'v12_final_oof_pt.npz'))
v12m_d = np.load(os.path.join(CACHE, 'v12_models_oof_pt.npz'))
v11u_d = np.load(os.path.join(CACHE, 'v11_unlocked_oof_pt.npz'))
v11s_d = np.load(os.path.join(CACHE, 'v11_seq_oof_pt.npz'))
v10_d  = np.load(os.path.join(CACHE, 'v10_final_oof_pt.npz'))
v6_fp  = os.path.join(CACHE, 'v6_master_oof_pt.npz')
v6_d   = np.load(v6_fp) if os.path.exists(v6_fp) else None

P_te_t1 = saerens_prior_align(v15a_d['pt'],      fleet_adj_priors, damp=0.70)
P_te_t2 = saerens_prior_align(v12_d['P_as_te'],  fleet_adj_priors, damp=0.70)
P_te_t3 = saerens_prior_align(v11u_d['P_as_te'], fleet_adj_priors, damp=0.70)
P_te_t4 = saerens_prior_align(pt_xgb_base,       fleet_adj_priors, damp=0.70)
P_te_cons = norm_p(0.32 * P_te_t1 + 0.34 * P_te_t2 + 0.18 * P_te_t3 + 0.16 * P_te_t4)
agree_te  = sum((P.argmax(1) == P_te_cons.argmax(1)).astype(np.int32) for P in (P_te_t1, P_te_t2, P_te_t3, P_te_t4))

if has_un:
    P_un_x = saerens_prior_align(pu_xgb_base, fleet_adj_priors, damp=0.70)
    if s1_pu is not None and len(s1_pu) == len(X_un_s2):
        P_un_s1   = saerens_prior_align(s1_pu, fleet_adj_priors, damp=0.70)
        P_un_cons = norm_p(0.65 * P_un_x + 0.35 * P_un_s1)
        agree_un  = 1 + (P_un_x.argmax(1) == P_un_s1.argmax(1)).astype(np.int32) * 3
    else:
        P_un_cons = P_un_x
        agree_un  = np.full(len(X_un_s2), 3, dtype=np.int32)
    X_bob_pool    = pd.concat([X_te_s2, X_un_s2], axis=0)
    X_cb_bob_pool = pd.concat([X_cb_te, X_cb_un], axis=0)
    P_bob_cons    = np.vstack([P_te_cons, P_un_cons])
    agree_bob     = np.concatenate([agree_te, agree_un])
else:
    X_bob_pool    = X_te_s2
    X_cb_bob_pool = X_cb_te
    P_bob_cons    = P_te_cons
    agree_bob     = agree_te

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
    strong = idx_c[(agree_bob[idx_c] >= 3) & (marg_b[idx_c] >= 0.20)]
    if len(strong) >= 50:
        sub = strong[np.argsort(-marg_b[strong])[:440]]
        w_s = np.clip(0.45 + 0.35 * marg_b[sub], 0.45, 0.78).astype(np.float32)
    else:
        sub = idx_c[np.argsort(-marg_b[idx_c])[:min(len(idx_c), 50)]]
        w_s = np.clip(0.35 + 0.30 * marg_b[sub], 0.35, 0.65).astype(np.float32)
    sel_idx.append(sub); sel_y.append(np.full(len(sub), c, dtype=np.int64)); sel_w.append(w_s)

all_b_idx = np.concatenate(sel_idx)
all_b_y   = np.concatenate(sel_y)
all_b_w   = np.concatenate(sel_w)
ord_w     = np.argsort(-all_b_w)
all_b_idx, all_b_y, all_b_w = all_b_idx[ord_w], all_b_y[ord_w], all_b_w[ord_w]
_, u_pos  = np.unique(all_b_idx, return_index=True)
bob_idx, bob_y, bob_w = all_b_idx[u_pos], all_b_y[u_pos], all_b_w[u_pos]

X_bob_sel    = X_bob_pool.iloc[bob_idx]
X_cb_bob_sel = X_cb_bob_pool.iloc[bob_idx]
w_bob_fin    = (cls_w[bob_y] * bob_w).astype(np.float32)
print(f"[BoB Consensus Pool] Selected {len(bob_idx)} ships covering {len(np.unique(bob_y))}/18 classes (mean margin={marg_b[bob_idx].mean():.3f})")

# ==============================================================================
# 5. FAMILY A: BoB-ADAPTED CATBOOST 1.2.10 GPU (OBLIVIOUS SYMMETRIC TREES D6+D7)
# ==============================================================================
t0 = time.time()
oof_bob_cb = np.zeros((len(y), n_cls), dtype=np.float64)
pt_bob_cb  = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
cb_te_pool = Pool(X_cb_te, cat_features=cat_cols)

cb_cfgs = [
    dict(depth=6, lr=0.045, l2=6.0, seed=1510, iters=3200),
    dict(depth=7, lr=0.038, l2=9.0, seed=1520, iters=3000),
]
for ci, cfg in enumerate(cb_cfgs):
    t_c = time.time()
    oof_c = np.zeros_like(oof_bob_cb)
    pt_c  = np.zeros_like(pt_bob_cb)
    for fold, (tr_i, va_i) in enumerate(splits):
        X_comb = pd.concat([X_cb_tr.iloc[tr_i], X_cb_bob_sel], axis=0)
        y_comb = np.concatenate([y[tr_i], bob_y])
        w_comb = np.concatenate([w_base[tr_i], w_bob_fin])
        tr_pool = Pool(X_comb, y_comb, cat_features=cat_cols, weight=w_comb)
        va_pool = Pool(X_cb_tr.iloc[va_i], y[va_i], cat_features=cat_cols)

        cb_kwargs = dict(
            iterations=cfg['iters'], learning_rate=cfg['lr'], depth=cfg['depth'],
            l2_leaf_reg=cfg['l2'], loss_function='MultiClass', eval_metric='MultiClass',
            random_seed=cfg['seed'] + fold, early_stopping_rounds=110, verbose=False
        )
        if CB_TASK == 'GPU':
            cb_kwargs.update(task_type='GPU', gpu_ram_part=0.75, border_count=128)
        else:
            cb_kwargs.update(task_type='CPU', thread_count=-1, rsm=0.55)

        cb = CatBoostClassifier(**cb_kwargs)
        cb.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        oof_c[va_i] = cb.predict_proba(va_pool)
        pt_c       += cb.predict_proba(cb_te_pool) / 5.0
        del cb, tr_pool, va_pool; gc.collect()

    print(f"  [CatBoost {CB_TASK} Depth={cfg['depth']}] OOF={fast_macro_f1(y, oof_c.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_c)):.5f} | {time.time()-t_c:.1f}s")
    oof_bob_cb += oof_c / len(cb_cfgs)
    pt_bob_cb  += pt_c  / len(cb_cfgs)

print(f"[2. v15b BoB CatBoost Ensemble] OOF={fast_macro_f1(y, oof_bob_cb.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_bob_cb)):.5f} | {(time.time()-t0)/60:.1f}m")
del X_cb_tr, X_cb_te, X_cb_un, X_cb_bob_pool, X_cb_bob_sel, cb_te_pool; gc.collect()

# ==============================================================================
# 6. FAMILY B: BoB-ADAPTED XGBOOST 3.2.0 GPU (NATIVE CATS, DEPTH 6 + DEPTH 8)
# ==============================================================================
t0 = time.time()
oof_bob_xgb = np.zeros((len(y), n_cls), dtype=np.float64)
pt_bob_xgb  = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)

xgb_cfgs = [
    dict(max_depth=6, min_child_weight=5, colsample=0.50, lr=0.032, reg_l2=4.5, seed=1530),
    dict(max_depth=8, min_child_weight=8, colsample=0.42, lr=0.028, reg_l2=8.0, seed=1540),
]
for cfg in xgb_cfgs:
    t_c = time.time()
    oof_c = np.zeros_like(oof_bob_xgb)
    pt_c  = np.zeros_like(pt_bob_xgb)
    for fold, (tr_i, va_i) in enumerate(splits):
        X_comb = pd.concat([X_tr_s2.iloc[tr_i], X_bob_sel], axis=0)
        y_comb = np.concatenate([y[tr_i], bob_y])
        w_comb = np.concatenate([w_base[tr_i], w_bob_fin])
        xm = xgb.XGBClassifier(
            n_estimators=2000, learning_rate=cfg['lr'], max_depth=cfg['max_depth'],
            min_child_weight=cfg['min_child_weight'], subsample=0.80, colsample_bytree=cfg['colsample'],
            reg_alpha=1.2, reg_lambda=cfg['reg_l2'], tree_method='hist', device=XGB_DEV,
            enable_categorical=True, max_cat_to_onehot=4, max_cat_threshold=32,
            random_state=cfg['seed'] + fold, n_jobs=-1, early_stopping_rounds=70, eval_metric='mlogloss'
        )
        xm.fit(X_comb, y_comb, sample_weight=w_comb,
               eval_set=[(X_tr_s2.iloc[va_i], y[va_i])], verbose=False)
        oof_c[va_i] = xm.predict_proba(X_tr_s2.iloc[va_i])
        pt_c       += xm.predict_proba(X_te_s2) / 5.0
        del xm; gc.collect()

    print(f"  [BoB XGB {XGB_DEV} Depth={cfg['max_depth']}] OOF={fast_macro_f1(y, oof_c.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_c)):.5f} | {time.time()-t_c:.1f}s")
    oof_bob_xgb += oof_c / len(xgb_cfgs)
    pt_bob_xgb  += pt_c  / len(xgb_cfgs)

print(f"[3. v15b BoB XGBoost Ensemble]  OOF={fast_macro_f1(y, oof_bob_xgb.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_bob_xgb)):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 7. FAMILY C: 18-CLASS BINARY OvR LIGHTGBM SPECIALISTS (EXACT ODDS CONVERSION)
# ==============================================================================
t0 = time.time()
oof_ovr_bin = np.zeros((len(y), n_cls), dtype=np.float64)
pt_ovr_bin  = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
w_ovr_tr    = (clean_w * w_dom).astype(np.float32)
w_ovr_bob   = (bob_w * 0.60).astype(np.float32)

for c in range(n_cls):
    yb_tr  = (y == c).astype(np.int8)
    yb_bob = (bob_y == c).astype(np.int8)
    for fold, (tr_i, va_i) in enumerate(splits):
        pos = max(int(yb_tr[tr_i].sum()), 1)
        neg = max(len(tr_i) - pos, 1)
        spw = float(np.clip(np.sqrt(neg / pos), 1.0, 8.0))

        X_comb = pd.concat([X_tr_s2.iloc[tr_i], X_bob_sel], axis=0)
        y_comb = np.concatenate([yb_tr[tr_i], yb_bob])
        w_comb = np.concatenate([w_ovr_tr[tr_i], w_ovr_bob])

        P_bin = dict(
            objective='binary', metric='binary_logloss', learning_rate=0.04, num_leaves=47,
            min_child_samples=20, feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
            lambda_l1=1.0, lambda_l2=5.0, scale_pos_weight=spw, verbose=-1, n_jobs=-1, seed=1560 + c * 10 + fold
        )
        bm = lgb.train(P_bin, lgb.Dataset(X_comb, y_comb, weight=w_comb), 1200,
                       valid_sets=[lgb.Dataset(X_tr_s2.iloc[va_i], yb_tr[va_i])],
                       callbacks=[lgb.early_stopping(50, verbose=False)])
        oof_ovr_bin[va_i, c] = bm.predict(X_tr_s2.iloc[va_i], num_iteration=bm.best_iteration)
        pt_ovr_bin[:, c]    += bm.predict(X_te_s2, num_iteration=bm.best_iteration) / 5.0

# Exact Odds-Ratio Conversion p/(1-p) preserves exact log-odds linearity!
p_oof_c = np.clip(oof_ovr_bin, 1e-6, 1.0 - 1e-6)
p_te_c  = np.clip(pt_ovr_bin,  1e-6, 1.0 - 1e-6)
oof_ovr = norm_p(p_oof_c / (1.0 - p_oof_c))
pt_ovr  = norm_p(p_te_c  / (1.0 - p_te_c))
print(f"[4. v15b 18-Class BoB OvR Spec] OOF={fast_macro_f1(y, oof_ovr.argmax(1), n_cls):.5f} | NLL={log_loss(y, oof_ovr):.5f} | {(time.time()-t0)/60:.1f}m")

# Checkpoint all new v15b models immediately!
np.savez(os.path.join(CACHE, 'v15b_models_oof_pt.npz'),
         oof_xgb_base=oof_xgb_base, pt_xgb_base=pt_xgb_base,
         oof_bob_cb=oof_bob_cb,     pt_bob_cb=pt_bob_cb,
         oof_bob_xgb=oof_bob_xgb,   pt_bob_xgb=pt_bob_xgb,
         oof_ovr=oof_ovr,           pt_ovr=pt_ovr,
         oof_ovr_bin=oof_ovr_bin,   pt_ovr_bin=pt_ovr_bin)

# ==============================================================================
# 8. 14-MODEL STRICT NESTED LEVEL-2 SUPER-POOL (7 DISTINCT ARCHITECTURES)
# ==============================================================================
model_names = [
    'v15a_Trans_Main', 'v15a_Trans_Seq', 'v15a_Trans_Tab',
    'v15b_BoB_CB',     'v15b_BoB_XGB',   'v15b_Base_XGB',  'v15b_BoB_OvR',
    'v12_Base',        'v12_BoB_LGB',    'v12_BoB_ET',
    'v11_NN',          'v11_Aux',        'v10_TreesDA'
]
tr_mods = [
    norm_p(v15a_d['oof']),     norm_p(v15a_d['oof_seq']), norm_p(v15a_d['oof_tab']),
    norm_p(oof_bob_cb),        norm_p(oof_bob_xgb),       norm_p(oof_xgb_base),      norm_p(oof_ovr),
    norm_p(v12m_d['oof_base']),norm_p(v12m_d['oof_bob_lgb']), norm_p(v12m_d['oof_bob_et']),
    norm_p(v11s_d['oof']),     norm_p(v11s_d['oof_aux']), norm_p(v10_d['oof'])
]
te_mods = [
    norm_p(v15a_d['pt']),      norm_p(v15a_d['pt_seq']),  norm_p(v15a_d['pt_tab']),
    norm_p(pt_bob_cb),         norm_p(pt_bob_xgb),        norm_p(pt_xgb_base),       norm_p(pt_ovr),
    norm_p(v12m_d['pt_base']), norm_p(v12m_d['pt_bob_lgb']),  norm_p(v12m_d['pt_bob_et']),
    norm_p(v11s_d['pt']),      norm_p(v11s_d['pt_aux']),  norm_p(v10_d['pt'])
]
if v6_d is not None and v6_d['oof'].shape == tr_mods[0].shape:
    model_names.append('v6_Anchor')
    tr_mods.append(norm_p(v6_d['oof']))
    te_mods.append(norm_p(v6_d['pt']))

print(f"\n=== ALL {len(model_names)} COMPONENT MODELS RAW SPATIAL-CV SUMMARY ===")
for nm, P in zip(model_names, tr_mods):
    print(f"  {nm:16s}: Raw Macro-F1={fast_macro_f1(y, P.argmax(1), n_cls):.5f} | Raw NLL={log_loss(y, P):.5f}")

def fit_geom_pool(prob_list, y_true, l2_b=1e-3, l2_w=2e-3):
    lps = [np.log(norm_p(P)) - np.log(norm_p(P)).mean(axis=1, keepdims=True) for P in prob_list]
    M = len(lps); n, k = lps[0].shape; r_idx = np.arange(n)
    def fn(params):
        w, b = params[:M], params[M:]
        z = np.empty((n, k), dtype=np.float64); z[:] = b[None, :]
        for m in range(M): z += w[m] * lps[m]
        zm = z.max(axis=1, keepdims=True); ez = np.exp(z - zm); se = ez.sum(axis=1, keepdims=True); q = ez / se
        loss = -(z[r_idx, y_true] - zm[:, 0] - np.log(se[:, 0])).mean() + 0.5 * l2_b * np.sum(b*b) + 0.5 * l2_w * np.sum(w*w)
        diff = q; diff[r_idx, y_true] -= 1.0; diff /= n
        return loss, np.concatenate([np.array([np.sum(diff * lps[m]) for m in range(M)]) + l2_w * w, diff.sum(axis=0) + l2_b * b])
    init = np.zeros(M + k); init[:M] = 1.0 / M
    res = minimize(fn, init, jac=True, method='L-BFGS-B', bounds=[(0.0, 4.0)] * M + [(-5.0, 5.0)] * k)
    return res.x[:M], res.x[M:]

def apply_geom_pool(prob_list, w, b):
    n, k = prob_list[0].shape; z = np.empty((n, k), dtype=np.float64); z[:] = b[None, :]
    for m, P in enumerate(prob_list):
        lp = np.log(norm_p(P)); z += w[m] * (lp - lp.mean(axis=1, keepdims=True))
    return softmax(z)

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

def fit_linear_simplex(cal_list, y_true):
    M = len(cal_list); n = len(y_true); r_idx = np.arange(n)
    P_y = np.column_stack([np.clip(P[r_idx, y_true], 1e-9, 1.0) for P in cal_list])
    def fn(u):
        eu = np.exp(u - u.max()); w = eu / eu.sum()
        mix = np.clip(P_y @ w, 1e-9, 1.0)
        gw = -(P_y / mix[:, None]).mean(axis=0)
        return -np.log(mix).mean(), w * (gw - np.dot(w, gw))
    res = minimize(fn, np.zeros(M), jac=True, method='BFGS')
    eu = np.exp(res.x - res.x.max())
    return eu / eu.sum()

oof_geo = np.zeros((len(y), n_cls)); pt_geo = np.zeros((len(X_te_s2), n_cls))
oof_lin = np.zeros((len(y), n_cls)); pt_lin = np.zeros((len(X_te_s2), n_cls))
w_g_f, w_l_f = [], []

# Store fold-calibrated posteriors of top 7 diverse leaders for clean L2 Meta-Stacker!
LEADER_IDXS = [0, 3, 4, 6, 9, 10, 12]  # Trans_Main, BoB_CB, BoB_XGB, BoB_OvR, BoB_ET, v11_NN, v10_TreesDA
cal_oofs_all = [np.zeros((len(y), n_cls)) for _ in range(len(tr_mods))]
cal_pts_all  = [np.zeros((len(X_te_s2), n_cls)) for _ in range(len(tr_mods))]

for tr_i, va_i in splits:
    wg, bg = fit_geom_pool([P[tr_i] for P in tr_mods], y[tr_i])
    w_g_f.append(wg)
    oof_geo[va_i] = apply_geom_pool([P[va_i] for P in tr_mods], wg, bg)
    pt_geo       += apply_geom_pool(te_mods, wg, bg) / 5.0

    ctr, cva, cte = [], [], []
    for mi, (Ptr, Pte) in enumerate(zip(tr_mods, te_mods)):
        tm, bm = fit_temp_bias(Ptr[tr_i], y[tr_i])
        c_tr = apply_temp_bias(Ptr[tr_i], tm, bm)
        c_va = apply_temp_bias(Ptr[va_i], tm, bm)
        c_te = apply_temp_bias(Pte,       tm, bm)
        ctr.append(c_tr); cva.append(c_va); cte.append(c_te)
        cal_oofs_all[mi][va_i] = c_va
        cal_pts_all[mi]       += c_te / 5.0
    wl = fit_linear_simplex(ctr, y[tr_i])
    w_l_f.append(wl)
    oof_lin[va_i] = sum(wl[m] * cva[m] for m in range(len(tr_mods)))
    pt_lin       += sum(wl[m] * cte[m] for m in range(len(tr_mods))) / 5.0

print("\n[Pool 1: Joint Geom]   NLL={:.5f} | weights=".format(log_loss(y, oof_geo)),
      {nm: round(float(v), 3) for nm, v in zip(model_names, np.mean(w_g_f, 0)) if v >= 0.005})
print("[Pool 2: Calib Linear] NLL={:.5f} | weights=".format(log_loss(y, oof_lin)),
      {nm: round(float(v), 3) for nm, v in zip(model_names, np.mean(w_l_f, 0)) if v >= 0.005})

# Pool 3: Fold-Strict Optimal Geom+Lin Hybrid
oof_gl = np.zeros_like(oof_geo); pt_gl = np.zeros_like(pt_geo); w_gl_f = []
for tr_i, va_i in splits:
    wgl = fit_linear_simplex([oof_geo[tr_i], oof_lin[tr_i]], y[tr_i])
    w_gl_f.append(wgl)
    oof_gl[va_i] = wgl[0] * oof_geo[va_i] + wgl[1] * oof_lin[va_i]
    pt_gl       += (wgl[0] * pt_geo + wgl[1] * pt_lin) / 5.0
print(f"[Pool 3: Geom+Lin Opt] NLL={log_loss(y, oof_gl):.5f} | weights=(Geom:{np.mean(w_gl_f,0)[0]:.2f}, Lin:{np.mean(w_gl_f,0)[1]:.2f})")

# Pool 4: Fold-Strict Scaled L2 Meta-Stacker on Top-7 Family Leaders + 3-Way Hybrid
def build_meta_X(prob_list):
    feats = []
    for P in prob_list:
        Pc  = norm_p(P)
        lp  = np.log(Pc); lp = lp - lp.mean(axis=1, keepdims=True)
        ent = -(Pc * np.log(Pc)).sum(axis=1, keepdims=True)
        feats.extend([lp, ent])
    return np.hstack(feats).astype(np.float32)

Xm_tr = build_meta_X([cal_oofs_all[i] for i in LEADER_IDXS])
Xm_te = build_meta_X([cal_pts_all[i]  for i in LEADER_IDXS])

best_C, best_mnll, oof_meta, pt_meta = 0.005, 999.0, None, None
for C_val in (0.002, 0.006, 0.015):
    om = np.zeros((len(y), n_cls)); pm = np.zeros((len(X_te_s2), n_cls))
    for tr_i, va_i in splits:
        sc = StandardScaler()
        clf = LogisticRegression(C=C_val, max_iter=500)
        clf.fit(sc.fit_transform(Xm_tr[tr_i]), y[tr_i])
        om[va_i] = clf.predict_proba(sc.transform(Xm_tr[va_i]))
        pm      += clf.predict_proba(sc.transform(Xm_te)) / 5.0
    nv = log_loss(y, om)
    if nv < best_mnll:
        best_C, best_mnll, oof_meta, pt_meta = C_val, nv, om, pm

oof_3way = np.zeros_like(oof_geo); pt_3way = np.zeros_like(pt_geo); w_3_f = []
for tr_i, va_i in splits:
    w3 = fit_linear_simplex([oof_geo[tr_i], oof_lin[tr_i], oof_meta[tr_i]], y[tr_i])
    w_3_f.append(w3)
    oof_3way[va_i] = w3[0] * oof_geo[va_i] + w3[1] * oof_lin[va_i] + w3[2] * oof_meta[va_i]
    pt_3way       += (w3[0] * pt_geo + w3[1] * pt_lin + w3[2] * pt_meta) / 5.0
print(f"[Pool 4: 3-Way + Meta] NLL={log_loss(y, oof_3way):.5f} | Meta C={best_C} (NLL={best_mnll:.5f}) | w={np.round(np.mean(w_3_f,0), 2)}")

# Wide Log-Space Nested Macro-F1 Calibration (Zero Leakage!)
def fit_mults_wide_fast(probs, y_true, lo=0.22, hi=8.5, n_rounds=5):
    log_p  = np.log(np.clip(probs, 1e-9, 1.0))
    cnts   = np.bincount(y_true, minlength=n_cls)
    bias   = np.zeros(n_cls, dtype=np.float64)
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

def eval_nested_wide(oof_p, name):
    raw_f1 = fast_macro_f1(y, oof_p.argmax(1), n_cls)
    fold_lm = [np.log(fit_mults_wide_fast(oof_p[tr_i], y[tr_i])) for tr_i, _ in splits]
    best_sh, best_cal, best_preds, best_m = 1.0, raw_f1, oof_p.argmax(1), np.ones(n_cls)
    for sh in (1.0, 0.92, 0.85, 0.78, 0.70):
        oof_c = np.zeros(len(y), dtype=np.int64)
        for fi, (_, va_i) in enumerate(splits):
            oof_c[va_i] = (oof_p[va_i] * np.exp(sh * fold_lm[fi])).argmax(1)
        sc = fast_macro_f1(y, oof_c, n_cls)
        if sc > best_cal:
            best_sh, best_cal, best_preds = sh, sc, oof_c
            best_m = np.exp(sh * np.mean(fold_lm, axis=0))
    print(f"  [{name:16s}] NLL={log_loss(y, oof_p):.5f} | Posterior F1={raw_f1:.5f}  -->  Wide Nested Macro-F1={best_cal:.5f} (shrink={best_sh:.2f})")
    return best_cal, best_preds, best_m

print("\n=== v15 TITAN HONEST NESTED SPATIAL-CV COMPARISON ===")
c_geo, p_geo, m_geo = eval_nested_wide(oof_geo,  "Joint Geom Pool")
c_lin, p_lin, m_lin = eval_nested_wide(oof_lin,  "Calib Lin Pool")
c_gl,  p_gl,  m_gl  = eval_nested_wide(oof_gl,   "Geom+Lin Hybrid")
c_3w,  p_3w,  m_3w  = eval_nested_wide(oof_3way, "3-Way + Meta")

win_name, win_cv, P_as_oof, P_as_te, oof_win_preds, win_mults = max([
    ("Joint_Geom_Pool", c_geo, oof_geo,  pt_geo,  p_geo, m_geo),
    ("Calib_Lin_Pool",  c_lin, oof_lin,  pt_lin,  p_lin, m_lin),
    ("Geom_Lin_Hybrid", c_gl,  oof_gl,   pt_gl,   p_gl,  m_gl),
    ("3Way_Plus_Meta",  c_3w,  oof_3way, pt_3way, p_3w,  m_3w),
], key=lambda x: x[1])

print(f"\n>>> v15 TITAN WINNER: {win_name} | Honest Spatial-CV = {win_cv:.5f} (vs v14 0.38124: {win_cv - 0.38124:+.5f} | vs v12 0.37922: {win_cv - 0.37922:+.5f})")
print("\n=== v15 TITAN PER-CLASS SPATIAL-CV F1 ===")
print(classification_report(y, oof_win_preds, target_names=classes, digits=4))

# ==============================================================================
# 9. SAERENS EM PRIOR ALIGNMENT + TITAN SURGICAL PRO (GOING-DARK SAFE CAP)
# ==============================================================================
P_bob_te = saerens_prior_align(P_as_te, fleet_adj_priors, damp=0.72, clip_ratio=(0.35, 2.50))
Q_te_bob = norm_p(P_bob_te * win_mults)
np.savez(os.path.join(CACHE, 'v15_titan_final_oof_pt.npz'),
         P_as_oof=P_as_oof, P_as_te=P_as_te, P_bob_te=P_bob_te,
         mults=win_mults, Q_te_bob=Q_te_bob)

fleet_exp_15k = fleet_adj_priors * len(X_te_s2)
S10_PATH = find_csv('submission_10_c.csv')
S7_PATH  = find_csv('submission_07_c.csv')
V14_PATH = find_csv('submission_v14_SURGICAL_PRO_11pct.csv')

if S10_PATH is not None:
    s10_raw = pd.read_csv(S10_PATH)
    orig_id_order = s10_raw['id'].values
    s10_lbl = s10_raw.set_index('id')['label'].reindex(X_te_s2.index)
    assert s10_lbl.isna().sum() == 0
    s10_idx = s10_lbl.map(cls_to_i).values.astype(np.int64)

    s7_idx = None
    if S7_PATH is not None:
        s7_lbl = pd.read_csv(S7_PATH).set_index('id')['label'].reindex(X_te_s2.index)
        if s7_lbl.isna().sum() == 0 and s7_lbl.map(cls_to_i).isna().sum() == 0:
            s7_idx = s7_lbl.map(cls_to_i).values.astype(np.int64)

    v14_idx = None
    if V14_PATH is not None:
        v14_lbl = pd.read_csv(V14_PATH).set_index('id')['label'].reindex(X_te_s2.index)
        if v14_lbl.isna().sum() == 0:
            v14_idx = v14_lbl.map(cls_to_i).values.astype(np.int64)

    s10_counts = np.bincount(s10_idx, minlength=n_cls).astype(np.float64)
    bloat      = s10_counts / np.maximum(fleet_exp_15k, 1.0)
    row_ar     = np.arange(len(s10_idx))
    Q_friend   = np.zeros_like(Q_te_bob)
    Q_friend[row_ar, s10_idx] = 1.0

    def titan_surgical_fuse(base_beta, asym_power=0.80, ll_cap_mult=1.14):
        dest_mult = np.ones(n_cls, dtype=np.float64)
        dest_mult[cls_to_i['longlining']]      = 0.85
        dest_mult[cls_to_i['research_survey']] = 0.85
        dest_mult[cls_to_i['trawling']]        = 1.12

        Q_mod = Q_te_bob * dest_mult[None, :]
        Q_mod[row_ar, s10_idx] = Q_te_bob[row_ar, s10_idx]
        Q_eff = Q_mod / np.maximum(Q_mod.sum(axis=1, keepdims=True), 1e-9)

        beta_cls = np.clip(base_beta * np.power(np.clip(bloat, 0.25, 2.50), -asym_power), 0.012, 0.55)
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

        # High-precision rare-class promotion gated by BOTH 14-model posterior AND binary OvR specialist!
        pure_top1 = Q_te_bob.argmax(1)
        for cname, p_floor, ovr_floor, max_add in [
            ('identity_swap', 0.18, 0.35, 18),
            ('gps_spoofing',  0.25, 0.45, 50),
            ('fuel_transfer', 0.28, 0.45, 50),
            ('mpa_fishing',   0.32, 0.45, 110),
        ]:
            ci = cls_to_i[cname]
            elig = np.where((pure_top1 == ci) & (cand != ci) &
                            ((P_bob_te[:, ci] >= p_floor) | (pt_ovr_bin[:, ci] >= ovr_floor)))[0]
            if len(elig) > 0:
                score_rank = 0.65 * P_bob_te[elig, ci] + 0.35 * pt_ovr_bin[elig, ci]
                elig = elig[np.argsort(-score_rank)[:max_add]]
                cand[elig] = ci

        # Soft floors on catch_transshipment & unlicensed_fishing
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

        # Going-dark-SAFE longlining cap: prioritizes keeping rescues FROM bloated classes (going_dark/research_survey)!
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

    def cal_titan_beta(target_ovr):
        best_b, best_d = 0.06, 999.0
        for b in np.linspace(0.005, 0.25, 99):
            cb, _ = titan_surgical_fuse(b)
            d = abs((cb != s10_idx).mean() - target_ovr)
            if d < best_d:
                best_d, best_b = d, b
        return best_b

    b11 = cal_titan_beta(0.115)
    b15 = cal_titan_beta(0.150)
    b19 = cal_titan_beta(0.190)
    p11, blk11 = titan_surgical_fuse(b11)
    p15, blk15 = titan_surgical_fuse(b15)
    p19, blk19 = titan_surgical_fuse(b19)
    p_pure     = Q_te_bob.argmax(1)

    out_specs = [
        (p11,    'submission_v15_TITAN_SURGICAL_11pct.csv', f'beta={b11:.3f}, blk={blk11}'),
        (p15,    'submission_v15_TITAN_SURGICAL_15pct.csv', f'beta={b15:.3f}, blk={blk15}'),
        (p19,    'submission_v15_TITAN_SURGICAL_19pct.csv', f'beta={b19:.3f}, blk={blk19}'),
        (p_pure, 'submission_v15_TITAN_BoBAligned_pure.csv','pure 14-model Saerens'),
    ]

    print("\n=== v15 TITAN PRE-SUBMISSION SAFETY AUDIT ===")
    for arr, fname, meta in out_specs:
        s   = pd.Series(np.array(classes)[arr], index=X_te_s2.index).reindex(orig_id_order)
        out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
        assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
        out.to_csv(os.path.join(DATA, fname), index=False)
        v14_str = f" | vs v14_03899={(arr==v14_idx).mean()*100:.2f}% ({(arr!=v14_idx).sum()} diff)" if v14_idx is not None else ""
        print(f"  {fname:42s}: vs s10={(arr==s10_idx).mean()*100:.2f}% ({(arr!=s10_idx).sum():4d} ovr, {meta}){v14_str}")

    audit = pd.DataFrame({
        'fleet_exp': fleet_exp_15k.round(0).astype(int),
        's10_03826': s10_counts.astype(int),
        'v14_03899': np.bincount(v14_idx, minlength=n_cls) if v14_idx is not None else 0,
        'v15_11%':   np.bincount(p11, minlength=n_cls),
        'v15_15%':   np.bincount(p15, minlength=n_cls),
        'v15_pure':  np.bincount(p_pure, minlength=n_cls),
    }, index=classes)
    print("\n=== v15 TITAN CLASS DISTRIBUTION AUDIT ===")
    print(audit.to_string())

    ovr = p15 != s10_idx
    print("\n=== TOP 15 OVERRIDES (s10 -> v15_TITAN_SURGICAL_15pct) ===")
    print(pd.DataFrame({
        'from_s10': np.array(classes)[s10_idx[ovr]],
        'to_v15':   np.array(classes)[p15[ovr]],
    }).value_counts().head(15).to_string())

print(f"\n>>> ALL DONE! Total runtime: {(time.time()-T_START)/60:.1f} min")
