r"""
Dark Fleet Round 2 - 15-SECOND FINAL-SLOT X-RAY (ZERO RETRAINING)
Diagnoses:
  1. Exact attribution of v16 (0.3911) -> v18b (0.3895) 394 flips
  2. Untapped high-precision physics signals on Bay of Bengal Test that v16 (0.3911) missed!
  3. Zero-Transformer Grand Pool check across ALL cached v17 + v16 + v12 + v11 models
"""
import os, time, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

warnings.filterwarnings('ignore')
T0 = time.time()
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")

def norm_p(P):
    P = np.clip(np.nan_to_num(np.asarray(P, dtype=np.float64), nan=1.0/18), 1e-7, 1.0)
    return P / P.sum(axis=1, keepdims=True)

def fast_macro_f1(y_true, y_pred, n_cls=18):
    cm = np.bincount(y_true * n_cls + y_pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp; fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    return float(np.where(denom > 0, (2.0 * tp) / denom, 0.0).mean())

tr_idx = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'), columns=[]).index
te_idx = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_te.parquet'), columns=[]).index
F16_tr = pd.read_parquet(os.path.join(CACHE, 'v16_feat58_tr.parquet')).reindex(tr_idx)
F16_te = pd.read_parquet(os.path.join(CACHE, 'v16_feat58_te.parquet')).reindex(te_idx)
tab_tr = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'), columns=['v_vessel_type', 'mpa_frac', 'mpa_slow_frac', 'v_has_lic_any', 'reg_n_changes', 'r30_max_gap_hr', 'sq_pure_drift_frac'])
tab_te = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_te.parquet'), columns=['v_vessel_type', 'mpa_frac', 'mpa_slow_frac', 'v_has_lic_any', 'reg_n_changes', 'r30_max_gap_hr', 'sq_pure_drift_frac'])

labels_df = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
y_lbl     = labels_df['label'].reindex(tr_idx)
classes   = sorted(y_lbl.unique())
cls_to_i  = {c: i for i, c in enumerate(classes)}
y         = y_lbl.map(cls_to_i).values.astype(np.int64)

v14_s  = pd.read_csv(os.path.join(DATA, 'submission_v14_SURGICAL_PRO_11pct.csv')).set_index('id')['label'].reindex(te_idx)
v16_s  = pd.read_csv(os.path.join(DATA, 'submission_v16_PRO3_11pct_PHYS.csv')).set_index('id')['label'].reindex(te_idx)
v18b_s = pd.read_csv(os.path.join(DATA, 'submission_v18b_CLEAN_118pct.csv')).set_index('id')['label'].reindex(te_idx)
s10_s  = pd.read_csv(os.path.join(DATA, 'submission_10_c.csv')).set_index('id')['label'].reindex(te_idx)

v16f = np.load(os.path.join(CACHE, 'v16_titan_final_oof_pt.npz'))
v17f = np.load(os.path.join(CACHE, 'v17_master_final_oof_pt.npz'))
v18f = np.load(os.path.join(CACHE, 'v18_ultimate_final_oof_pt.npz'))
v18t = np.load(os.path.join(CACHE, 'v18_ckpt_trans373.npz'))
v17m = np.load(os.path.join(CACHE, 'v17_models_oof_pt.npz'))
v16m = np.load(os.path.join(CACHE, 'v16_models_oof_pt.npz'))

# 1. WHO CAUSED THE 394 FLIPS (v16 0.3911 -> v18b 0.3895)?
diff = (v16_s != v18b_s).values
p_tr373 = np.array(classes)[v18t['pt'].argmax(1)]
p_v17h  = np.array(classes)[v17m['pt_hier'].argmax(1)]
p_v17l  = np.array(classes)[v17m['pt_bob_lgb'].argmax(1)]
print(f"=== 1. ATTRIBUTION OF THE {diff.sum()} FLIPS (v16 0.3911 -> v18b 0.3895) ===")
print(f"  Flips where v18_Trans373 agreed with v18b : {(p_tr373[diff] == v18b_s.values[diff]).sum()} / {diff.sum()}")
print(f"  Flips where v17_Hier     agreed with v18b : {(p_v17h[diff]  == v18b_s.values[diff]).sum()} / {diff.sum()}")
print(f"  Flips where v17_BoB_LGB  agreed with v18b : {(p_v17l[diff]  == v18b_s.values[diff]).sum()} / {diff.sum()}")
print(f"  Flips that reverted BACK to s10 (0.3826)  : {(v18b_s.values[diff] == s10_s.values[diff]).sum()} / {diff.sum()}")
print(f"  Flips that moved AWAY from s10            : {(v16_s.values[diff]  == s10_s.values[diff]).sum()} / {diff.sum()}")

# 2. CHECK HIGH-PRECISION PHYSICS RULES IN TRAIN -> DID v16 (0.3911) CATCH THEM ON TEST?!
print("\n=== 2. HIGH-PRECISION PHYSICS RULES: TRAIN PURITY vs WHAT v16 (0.3911) CALLED THEM ON TEST ===")
rules = [
    ("dim_jump > 0.5",                  F16_tr['v16_dim_jump_max'] > 0.5,                          F16_te['v16_dim_jump_max'] > 0.5),
    ("ais_reg_len_abs > 10",            F16_tr['v16_ais_reg_len_abs'] > 10.0,                      F16_te['v16_ais_reg_len_abs'] > 10.0),
    ("T_far80 > 0",                     F16_tr['v16_T_far80_sum'] > 0,                             F16_te['v16_T_far80_sum'] > 0),
    ("T_far75 > 0 (rssi_res>14)",       (F16_tr['v16_T_far65_sum'] > 3) & (F16_tr['v16_rssi_res_absmax'] > 14),
                                        (F16_te['v16_T_far65_sum'] > 3) & (F16_te['v16_rssi_res_absmax'] > 14)),
    ("dra_jmax > 1.5",                  F16_tr['v16_dra_jmax'] > 1.5,                              F16_te['v16_dra_jmax'] > 1.5),
    ("dra_jmax > 0.8 & slow/anch",      (F16_tr['v16_dra_jmax'] > 0.8) & (F16_tr['v16_is_T_frac'] < 0.2),
                                        (F16_te['v16_dra_jmax'] > 0.8) & (F16_te['v16_is_T_frac'] < 0.2)),
    ("tanker + flag_mismatch",          (tab_tr['v_vessel_type']=='tanker') & (F16_tr['v16_flag_mismatch'] > 0.5),
                                        (tab_te['v_vessel_type']=='tanker') & (F16_te['v16_flag_mismatch'] > 0.5)),
    ("tanker + reg_n_changes >= 3",     (tab_tr['v_vessel_type']=='tanker') & (tab_tr['reg_n_changes'] >= 3),
                                        (tab_te['v_vessel_type']=='tanker') & (tab_te['reg_n_changes'] >= 3)),
    ("fishing + mpa_slow_frac > 0.05",  (tab_tr['v_vessel_type']=='fishing') & (tab_tr['mpa_slow_frac'] > 0.05),
                                        (tab_te['v_vessel_type']=='fishing') & (tab_te['mpa_slow_frac'] > 0.05)),
    ("fishing + no_lic",                (tab_tr['v_vessel_type']=='fishing') & (tab_tr['v_has_lic_any'] < 0.5),
                                        (tab_te['v_vessel_type']=='fishing') & (tab_te['v_has_lic_any'] < 0.5)),
    ("fishing + gap > 24h",             (tab_tr['v_vessel_type']=='fishing') & (tab_tr['r30_max_gap_hr'] > 24.0),
                                        (tab_te['v_vessel_type']=='fishing') & (tab_te['r30_max_gap_hr'] > 24.0)),
    ("pure_drift > 0.5",                tab_tr['sq_pure_drift_frac'] > 0.5,                        tab_te['sq_pure_drift_frac'] > 0.5),
]
for name, mtr, mte in rules:
    tr_top = y_lbl[mtr].value_counts().head(3).to_dict()
    te_top = v16_s[mte].value_counts().head(3).to_dict()
    print(f"  [{name:30s}] TR(n={mtr.sum():4d})={tr_top}")
    print(f"  {'':32s} TE(n={mte.sum():4d}) v16={te_top}")

# 3. CHECK WHERE v16 (0.3911) HAS HIGH-CONFIDENCE RARE-CLASS PROBABILITY THAT WAS SUPPRESSED BY s10!
print("\n=== 3. HIGH-CONFIDENCE v16+v17 POSTERIORS CURRENTLY SUPPRESSED BY s10 IN v16 (0.3911) ===")
P_comb = norm_p(0.50 * v16f['P_bob_te'] + 0.50 * v17f['P_bob_te'])
for cname in ('fuel_transfer', 'gps_spoofing', 'drifting_breakdown', 'sanctions_tanker', 'identity_swap', 'mpa_fishing', 'trawling', 'rescue_assist'):
    ci = cls_to_i[cname]
    sup = (v16_s.values != cname) & (P_comb[:, ci] >= 0.45)
    sup30 = (v16_s.values != cname) & (P_comb[:, ci] >= 0.30) & (P_comb.argmax(1) == ci)
    print(f"  {cname:20s}: cur_v16={(v16_s==cname).sum():4d} | P>=0.45 suppressed={sup.sum():3d} | top1 & P>=0.30 suppressed={sup30.sum():3d} {pd.Series(v16_s.values[sup30]).value_counts().head(3).to_dict()}")

# 4. CHECK WHAT v16 (0.3911) GAINED OVER v14 (0.3899) BY CLASS!
d1416 = (v14_s != v16_s).values
print(f"\n=== 4. NET CLASS SHIFTS THAT WON +0.0012 (v14 0.3899 -> v16 0.3911) vs LOST -0.0016 (v16 -> v18b 0.3895) ===")
df_cmp = pd.DataFrame({
    'v14_03899': v14_s.value_counts(),
    'v16_03911': v16_s.value_counts(),
    'v18b_03895': v18b_s.value_counts(),
}).fillna(0).astype(int)
df_cmp['d_win(16-14)']  = df_cmp['v16_03911'] - df_cmp['v14_03899']
df_cmp['d_loss(18-16)'] = df_cmp['v18b_03895'] - df_cmp['v16_03911']
print(df_cmp.to_string())

print(f"\nDone in {time.time()-T0:.1f}s!")
