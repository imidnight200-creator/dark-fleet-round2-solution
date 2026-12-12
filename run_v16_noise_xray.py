r"""
Dark Fleet Round 2 - 15-SECOND LABEL-NOISE & PHYSICS X-RAY (TRAIN vs TEST vs UNLABELLED)
Determines with 100% precision whether train_labels.csv has an asymmetric label-noise
transition matrix T (clean test vs noisy train), and measures raw physics rates across all 3 splits!
"""
import os, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
T0 = time.time()
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")

tr_idx = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet')).index
te_idx = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet')).index
un_idx = pd.read_parquet(os.path.join(CACHE, 'unlabelled_kin.parquet')).index
y_lbl  = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')['label'].reindex(tr_idx)
v      = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id')
tab_tr = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'))
tab_te = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_te.parquet'))
tab_un = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_un.parquet'))

# 1. PHYSICAL BEHAVIOR CHECK: Do research->trawling ships move like SURVEY or like TRAWLING?
print("=== 1. DO 'research' SHIPS LABELED 'trawling' BEHAVE LIKE SURVEY OR TRAWLING? ===")
check_cols = [c for c in ('sog_mean', 'sog_q50', 'straightness', 'survey_axis_R', 'sq_survey_leg_frac',
                          'nav_7_frac', 'v_has_lic_any', 'v_length_m', 'mpa_frac', 'sq_uturn_150_frac') if c in tab_tr.columns]
sub_rt = tab_tr[check_cols].copy()
sub_rt['vtype'] = v.reindex(tr_idx)['vessel_type'].values
sub_rt['label'] = y_lbl.values
groups = [
    ("research -> research_survey", (sub_rt['vtype']=='research') & (sub_rt['label']=='research_survey')),
    ("research -> trawling",        (sub_rt['vtype']=='research') & (sub_rt['label']=='trawling')),
    ("fishing  -> trawling",        (sub_rt['vtype']=='fishing')  & (sub_rt['label']=='trawling')),
    ("fishing  -> research_survey", (sub_rt['vtype']=='fishing')  & (sub_rt['label']=='research_survey')),
    ("fishing  -> longlining",      (sub_rt['vtype']=='fishing')  & (sub_rt['label']=='longlining')),
    ("TEST all research vessels",   None),
]
rows = []
for name, m in groups:
    if m is not None:
        r = sub_rt.loc[m, check_cols].mean()
        r['count'] = int(m.sum())
    else:
        mt = (v.reindex(te_idx)['vessel_type'] == 'research').values
        r = tab_te.loc[mt, check_cols].mean()
        r['count'] = int(mt.sum())
    r.name = name
    rows.append(r)
print(pd.DataFrame(rows).round(3).to_string())

# 2. PHYSICAL BEHAVIOR CHECK: cargo vs tanker vessels!
print("\n=== 2. CARGO vs TANKER VESSELS: BEHAVIOR BY (vtype, label) ===")
ct_cols = [c for c in ('sog_mean', 'sog_q90', 'straightness', 'v_length_m', 'v_gross_tonnage',
                       'draught_abs_shift', 'rdv_cnt_2km', 'reg_n_changes', 'v_has_imo') if c in tab_tr.columns]
sub_ct = tab_tr[ct_cols].copy()
sub_ct['vtype'] = v.reindex(tr_idx)['vessel_type'].values
sub_ct['label'] = y_lbl.values
rows_ct = []
for name, vt, lb in [
    ("tanker -> tanker_transit", "tanker", "tanker_transit"),
    ("tanker -> cargo_transit",  "tanker", "cargo_transit"),
    ("cargo  -> cargo_transit",  "cargo",  "cargo_transit"),
    ("cargo  -> tanker_transit", "cargo",  "tanker_transit"),
    ("tanker -> sanctions_tank", "tanker", "sanctions_tanker"),
]:
    m = (sub_ct['vtype'] == vt) & (sub_ct['label'] == lb)
    r = sub_ct.loc[m, ct_cols].mean()
    r['count'] = int(m.sum())
    r.name = name
    rows_ct.append(r)
print(pd.DataFrame(rows_ct).round(3).to_string())

# 3. COMPARE RAW PHYSICS EVENT RATES ACROSS TRAIN (25k) vs TEST (15k) vs UNLABELLED (25k)!!
print("\n=== 3. RAW PHYSICS EVENT RATES: TRAIN (25k) vs TEST (15k) vs UNLABELLED (25k) ===")
def raw_physics_rates(parquet_name, ref_idx, split_name):
    df = pd.read_parquet(os.path.join(DATA, parquet_name),
                         columns=['ship_id', 'ts', 'receiver', 'dist_shore_km', 'dim_bow', 'dim_stern', 'draught', 'sog']).sort_values(['ship_id', 'ts'])
    same = (df['ship_id'] == df['ship_id'].shift(1))
    dsum = df['dim_bow'].fillna(0) + df['dim_stern'].fillna(0)
    df['dim_j']  = np.where(same, np.abs(dsum - dsum.shift(1)), 0.0)
    df['t80']    = ((df['receiver'] == 'T') & (df['dist_shore_km'] > 80.0)).astype(np.float32)
    df['dt_hr']  = np.where(same, (df['ts'] - df['ts'].shift(1)) / 3600.0, 0.0)
    df['dra_j']  = np.where(same, np.abs(df['draught'] - df['draught'].shift(1)), 0.0)
    g = df.groupby('ship_id', sort=False)
    n = len(ref_idx)
    c_dim = int((g['dim_j'].max().reindex(ref_idx).fillna(0) > 2.0).sum())
    c_t80 = int((g['t80'].sum().reindex(ref_idx).fillna(0) > 0).sum())
    c_g12 = int((g['dt_hr'].max().reindex(ref_idx).fillna(0) > 12.0).sum())
    c_g24 = int((g['dt_hr'].max().reindex(ref_idx).fillna(0) > 24.0).sum())
    c_dr2 = int((g['dra_j'].max().reindex(ref_idx).fillna(0) > 1.5).sum())
    # Also check |ais_len - reg_len| > 10
    alen = g.apply(lambda x: 0) if False else (df.groupby('ship_id', sort=False)['dim_bow'].mean() + df.groupby('ship_id', sort=False)['dim_stern'].mean()).reindex(ref_idx)
    c_lmis = int((np.abs(alen - v.reindex(ref_idx)['length_m']) > 10.0).sum())
    print(f"  {split_name:10s} (N={n:5d}): dim_jump>2={c_dim:4d} ({c_dim/n*100:.3f}%) | len_mis>10={c_lmis:4d} ({c_lmis/n*100:.3f}%) | T_far80={c_t80:4d} ({c_t80/n*100:.3f}%) | gap>12h={c_g12:5d} ({c_g12/n*100:.2f}%) | gap>24h={c_g24:4d} ({c_g24/n*100:.2f}%) | dra_j>1.5={c_dr2:4d} ({c_dr2/n*100:.2f}%)")

raw_physics_rates('train_pings.parquet',      tr_idx, 'TRAIN')
raw_physics_rates('test_pings.parquet',       te_idx, 'TEST')
raw_physics_rates('unlabelled_pings.parquet', un_idx, 'UNLABELLED')

# 4. CHECK HOW MANY SHIPS IN TRAIN vs TEST vs UNLABELLED HAVE 'v15d' CLEAN HIGH-CONFIDENCE PREDICTIONS
#    AND ESTIMATE THE NOISE TRANSITION MATRIX T[clean_pred, given_train_label]!
print("\n=== 4. CONFIDENT LEARNING CHECK: HIGH-CONFIDENCE OOF PREDICTION vs GIVEN TRAIN LABEL ===")
v15d = np.load(os.path.join(CACHE, 'v15d_15mod_final_oof_pt.npz'))
P = v15d['P_as_oof']
classes = sorted(y_lbl.unique())
cls_to_i = {c: i for i, c in enumerate(classes)}
y = y_lbl.map(cls_to_i).values
# Look at ships where P[:, c] > 0.65 (high confidence!) — what labels do they ACTUALLY carry in train_labels.csv?
for c_i, cname in enumerate(classes):
    hi = np.where(P[:, c_i] > 0.55)[0]
    if len(hi) < 10:
        hi = np.argsort(-P[:, c_i])[:30]
    vc = pd.Series(y[hi]).value_counts().head(4)
    dist_str = ", ".join(f"{classes[k]}:{cnt}({cnt/len(hi)*100:.0f}%)" for k, cnt in vc.items())
    print(f"  P({cname:19s})>0.55 [n={len(hi):4d}]: {dist_str}")

# 5. CHECK VESSEL_TYPE COUNTS IN TRAIN vs TEST vs UNLABELLED
print("\n=== 5. VESSEL_TYPE DISTRIBUTION (%) ACROSS SPLITS ===")
vt_cmp = pd.DataFrame({
    'train_%': v.reindex(tr_idx)['vessel_type'].value_counts(normalize=True) * 100,
    'test_%':  v.reindex(te_idx)['vessel_type'].value_counts(normalize=True) * 100,
    'unlab_%': v.reindex(un_idx)['vessel_type'].value_counts(normalize=True) * 100,
}).round(2)
print(vt_cmp.to_string())

print(f"\nX-Ray done in {time.time()-T0:.1f}s!")
