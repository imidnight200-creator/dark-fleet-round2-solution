r"""
Dark Fleet Round 2 - 10-SECOND SMOKING-GUN TEST (CLEAN TEST vs NOISY TRAIN PROOF)
Uses our 3 known LB scores (s10=0.3826, v14=0.3899, v15d=0.3856) + vessel_type crosstabs
to PROVE whether Test ground truth is CLEAN (inverted noise matrix = massive jump) or NOISY!
"""
import os, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")

tr_idx = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet')).index
te_idx = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet')).index
y_tr   = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')['label'].reindex(tr_idx)
v      = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id')
vt_te  = v.reindex(te_idx)['vessel_type']

s10  = pd.read_csv(os.path.join(DATA, 'submission_10_c.csv')).set_index('id')['label'].reindex(te_idx)
v14  = pd.read_csv(os.path.join(DATA, 'submission_v14_SURGICAL_PRO_11pct.csv')).set_index('id')['label'].reindex(te_idx)
v15d = pd.read_csv(os.path.join(DATA, 'submission_v15d_15MOD_PRO2_11pct.csv')).set_index('id')['label'].reindex(te_idx)

print("=== 1. BAY OF BENGAL TEST: VESSEL_TYPE x PREDICTED LABEL (s10=0.3826 vs v14=0.3899 vs v15d=0.3856) ===")
for name, ser in [("s10 (0.3826)", s10), ("v14 (0.3899)", v14), ("v15d (0.3856)", v15d)]:
    ct = pd.crosstab(vt_te, ser)[['cargo_transit', 'tanker_transit', 'research_survey', 'trawling', 'longlining', 'purse_seining', 'at_anchor', 'sanctions_tanker', 'gps_spoofing']]
    print(f"\n--- {name} ---")
    print(ct.to_string())

print("\n=== 2. DIRECTION CHECK ON THE FLIPS THAT MADE v14 (+0.0073) BEAT s10! ===")
for vt_name in ('tanker', 'cargo', 'research', 'fishing'):
    m = (vt_te == vt_name) & (s10 != v14)
    print(f"\n  [{vt_name} vessels where v14 != s10, n={m.sum()}]")
    print(pd.DataFrame({'s10_03826': s10[m], 'v14_03899': v14[m]}).value_counts().head(6).to_string())

print("\n=== 3. DIRECTION CHECK ON THE FLIPS WHERE v15d (-0.0043) LOST TO v14! ===")
for vt_name in ('tanker', 'cargo', 'research', 'fishing'):
    m = (vt_te == vt_name) & (v14 != v15d)
    print(f"\n  [{vt_name} vessels where v15d != v14, n={m.sum()}]")
    print(pd.DataFrame({'v14_03899': v14[m], 'v15d_03856': v15d[m]}).value_counts().head(6).to_string())

# 4. Inspect TEST research vessels distribution (why was mean length 53.4m vs Train 65.0m?!)
print("\n=== 4. TEST vs TRAIN 'research' VESSELS LENGTH & SURVEY_AXIS_R DISTRIBUTION ===")
tab_tr = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'))
tab_te = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_te.parquet'))
for sp_name, df_s, idx_s in [("TRAIN", tab_tr, tr_idx), ("TEST ", tab_te, te_idx)]:
    mr = (v.reindex(idx_s)['vessel_type'] == 'research').values
    print(f"  {sp_name} research (n={mr.sum()}): len quantiles={np.nanquantile(df_s.loc[mr, 'v_length_m'], [0.1,0.25,0.5,0.75,0.9]).round(1)} | "
          f"sog_mean q={[round(x,2) for x in np.nanquantile(df_s.loc[mr, 'sog_mean'], [0.1,0.5,0.9])]} | "
          f"sq_survey_leg>0.5={(df_s.loc[mr, 'sq_survey_leg_frac']>0.5).sum()}")

# 5. Check ALL 7 vessel_types on TRAIN: what % of non-rare labels are flipped?
print("\n=== 5. TRAIN CLEAN-PHYSICS VS NOISY-LABEL CHECK ON RARE SIGNALS ===")
# Check how many ships in TRAIN vs TEST have:
#   - high draught shift, dark gap > 6h, rdv_cnt_2km > 0, mpa_frac > 0, no licence + fishing, reg_n_changes >= 2
for col, thr in [('mpa_frac', 0.0), ('r30_max_gap_hr', 6.0), ('rdv_cnt_2km', 0.0), ('reg_n_changes', 1.5), ('sq_pure_drift_frac', 0.3), ('sq_dim_jmp_max', 0.05)]:
    if col not in tab_tr.columns: continue
    mtr = tab_tr[col].fillna(0) > thr
    mte = tab_te[col].fillna(0) > thr
    top3 = y_tr[mtr].value_counts().head(4).to_dict()
    print(f"  {col:20s} > {thr:4.2f}: TR={mtr.sum():5d} ({mtr.mean()*100:5.2f}%) | TE={mte.sum():5d} ({mte.mean()*100:5.2f}%) | TR_top={top3}")
