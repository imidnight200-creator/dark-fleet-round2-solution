r"""
Dark Fleet Round 2 - 15-SECOND FN-vs-CONFUSER & v14-vs-v15d AUTOPSY
Answers:
  1. Is there ANY signal separating the missed 80% (FN) of rare classes from their main confuser?
  2. How many test ships have T_far80>0 / dim_chg>0 / flag_mismatch, and did v14 (0.3899) catch them?
  3. Exact breakdown of the 663 flips where v15d (0.3856) broke v14 (0.3899) + per-model agreement audit.
"""
import os, time, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
T0 = time.time()
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")

tr_idx  = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet')).index
te_idx  = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet')).index
labels  = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
y_lbl   = labels['label'].reindex(tr_idx)
classes = sorted(y_lbl.unique())
cls_to_i = {c: i for i, c in enumerate(classes)}
y       = y_lbl.map(cls_to_i).values.astype(np.int64)

# 1. Check FN (missed 80%) vs PRIMARY CONFUSER across ALL 270 features + raw lat/lon/ts!
tab270 = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'))
geo_tr = pd.read_parquet(os.path.join(CACHE, 'train_geo.parquet'))
if 'ship_id' in geo_tr.columns: geo_tr = geo_tr.set_index('ship_id')
geo_tr = geo_tr.reindex(tr_idx)

tp_min = pd.read_parquet(os.path.join(DATA, 'train_pings.parquet'),
                         columns=['ship_id', 'ts', 'lat', 'lon', 'receiver', 'dist_shore_km', 'dim_bow', 'dim_stern', 'sog', 'draught'])
g_tr = tp_min.groupby('ship_id', sort=False)
extra_tr = pd.DataFrame({
    'ts_min': g_tr['ts'].min().reindex(tr_idx),
    'ts_max': g_tr['ts'].max().reindex(tr_idx),
    'ts_span_hr': (g_tr['ts'].max() - g_tr['ts'].min()).reindex(tr_idx) / 3600.0,
    'n_raw_pings': g_tr.size().reindex(tr_idx),
    'lat_mean': g_tr['lat'].mean().reindex(tr_idx),
    'lon_mean': g_tr['lon'].mean().reindex(tr_idx),
    'lat_std':  g_tr['lat'].std().reindex(tr_idx),
    'lon_std':  g_tr['lon'].std().reindex(tr_idx),
    'draught_min': g_tr['draught'].min().reindex(tr_idx),
    'draught_max': g_tr['draught'].max().reindex(tr_idx),
    'sog_raw_mean': g_tr['sog'].mean().reindex(tr_idx),
}, index=tr_idx)

# Add ship_id hash/numeric check just in case + owner_id size + vessels cols
all_num = tab270.select_dtypes(include=[np.number]).join(extra_tr[[c for c in extra_tr.columns if c not in tab270.columns]])

v15d = np.load(os.path.join(CACHE, 'v15d_15mod_final_oof_pt.npz'))
p15  = (v15d['P_as_oof'] * v15d['mults']).argmax(1)

print("=== 1. CAN *ANY* FEATURE SEPARATE THE MISSED 80% (FN) FROM THEIR CONFUSER CLASS? ===")
pairs = [
    ('fuel_transfer',       'at_anchor'),
    ('drifting_breakdown',  'at_anchor'),
    ('gps_spoofing',        'tanker_transit'),
    ('sanctions_tanker',    'cargo_transit'),
    ('identity_swap',       'tanker_transit'),
    ('going_dark',          'longlining'),
    ('catch_transshipment', 'longlining'),
    ('mpa_fishing',         'longlining'),
    ('unlicensed_fishing',  'longlining'),
]
for rare_c, conf_c in pairs:
    ri, ci = cls_to_i[rare_c], cls_to_i[conf_c]
    fn_m   = (y == ri) & (p15 != ri)
    conf_m = (y == ci)
    sel    = fn_m | conf_m
    yb     = fn_m[sel].astype(int)
    best   = []
    for col in all_num.columns:
        vals = all_num[col].values[sel]
        ok = ~np.isnan(vals)
        if ok.sum() < 100 or len(np.unique(vals[ok])) < 2: continue
        auc = roc_auc_score(yb[ok], vals[ok])
        best.append((abs(auc - 0.5), auc, col))
    best.sort(reverse=True)
    top3 = " | ".join(f"{c}:{a:.3f}" for _, a, c in best[:3])
    print(f"  FN({rare_c:19s}, n={fn_m.sum():3d}) vs {conf_c:14s}: {top3}")

# 2. Check T_far80>0, dim_chg>0, flag_mismatch on TEST & whether v14 (0.3899) caught them!
print("\n=== 2. HARD PHYSICS SIGNALS ON BAY OF BENGAL TEST vs v14 (0.3899) ===")
ep = pd.read_parquet(os.path.join(DATA, 'test_pings.parquet'),
                     columns=['ship_id', 'ts', 'receiver', 'dist_shore_km', 'dim_bow', 'dim_stern']).sort_values(['ship_id', 'ts'])
ep['T_far80'] = ((ep['receiver'] == 'T') & (ep['dist_shore_km'] > 80.0)).astype(np.float32)
same_e = (ep['ship_id'] == ep['ship_id'].shift(1))
dsum_e = ep['dim_bow'].fillna(0) + ep['dim_stern'].fillna(0)
ep['dim_chg'] = (same_e & (np.abs(dsum_e - dsum_e.shift(1)) > 2.0)).astype(np.float32)

g_te = ep.groupby('ship_id', sort=False)
te_t80 = g_te['T_far80'].sum().reindex(te_idx).fillna(0)
te_dim = g_te['dim_chg'].sum().reindex(te_idx).fillna(0)

v  = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id')
rh = pd.read_csv(os.path.join(DATA, 'registry_history.csv'), parse_dates=['date']).sort_values(['ship_id', 'date'])
rh_last_f = rh[rh['field'] == 'flag'].groupby('ship_id')['new_value'].last()
te_fm = (rh_last_f.reindex(te_idx).notna() & (rh_last_f.reindex(te_idx) != v.reindex(te_idx)['flag']))

v14_s  = pd.read_csv(os.path.join(DATA, 'submission_v14_SURGICAL_PRO_11pct.csv')).set_index('id')['label'].reindex(te_idx)
v15d_s = pd.read_csv(os.path.join(DATA, 'submission_v15d_15MOD_PRO2_11pct.csv')).set_index('id')['label'].reindex(te_idx)
s10_s  = pd.read_csv(os.path.join(DATA, 'submission_10_c.csv')).set_index('id')['label'].reindex(te_idx)

print(f"  TEST T_far80>0 ships : {(te_t80>0).sum():4d} | v14 labels={v14_s[te_t80>0].value_counts().head(5).to_dict()}")
print(f"  TEST dim_chg>0 ships : {(te_dim>0).sum():4d} | v14 labels={v14_s[te_dim>0].value_counts().head(5).to_dict()}")
print(f"  TEST flag_mismatch   : {te_fm.sum():4d} | v14 labels={v14_s[te_fm].value_counts().head(5).to_dict()}")

# 3. Autopsy of the EXACT 663 flips between v14 (0.3899) and v15d (0.3856)!
diff = (v14_s != v15d_s)
print(f"\n=== 3. AUTOPSY: TOP 20 FLIPS WHERE v15d (0.3856) DISAGREED WITH v14 (0.3899) [total={diff.sum()}] ===")
print(pd.DataFrame({'v14_03899': v14_s[diff], 'v15d_03856': v15d_s[diff]}).value_counts().head(20).to_string())

# Check agreement of EVERY individual model on Test vs v14 (0.3899) and vs s10 (0.3826)!
print("\n=== 4. INDIVIDUAL MODEL AGREEMENT ON BAY OF BENGAL TEST vs v14 (0.3899) & s10 (0.3826) ===")
v15a = np.load(os.path.join(CACHE, 'v15a_transformer_oof_pt.npz'))
v15b = np.load(os.path.join(CACHE, 'v15b_models_oof_pt.npz'))
v15c = np.load(os.path.join(CACHE, 'v15c_plr_tabm_oof_pt.npz'))
v12m = np.load(os.path.join(CACHE, 'v12_models_oof_pt.npz'))
v11s = np.load(os.path.join(CACHE, 'v11_seq_oof_pt.npz'))
v10f = np.load(os.path.join(CACHE, 'v10_final_oof_pt.npz'))
v14_i = v14_s.map(cls_to_i).values
s10_i = s10_s.map(cls_to_i).values

for nm, pt in [
    ('v15a_Trans_Main', v15a['pt']),
    ('v15a_Trans_Tab',  v15a['pt_tab']),
    ('v15b_BoB_CB',     v15b['pt_bob_cb']),
    ('v15b_BoB_XGB',    v15b['pt_bob_xgb']),
    ('v15b_Base_XGB',   v15b['pt_xgb_base']),
    ('v15b_BoB_OvR',    v15b['pt_ovr']),
    ('v15c_PLR_TabM',   v15c['pt']),
    ('v12_Base',        v12m['pt_base']),
    ('v12_BoB_LGB',     v12m['pt_bob_lgb']),
    ('v12_BoB_ET',      v12m['pt_bob_et']),
    ('v11_NN',          v11s['pt']),
    ('v10_TreesDA',     v10f['pt']),
]:
    pr = pt.argmax(1)
    print(f"  {nm:16s}: agree_v14={(pr==v14_i).mean()*100:5.2f}% | agree_s10={(pr==s10_i).mean()*100:5.2f}% | mean_maxP={pt.max(1).mean():.3f}")

print(f"\nAutopsy done in {time.time()-T0:.1f}s!")
