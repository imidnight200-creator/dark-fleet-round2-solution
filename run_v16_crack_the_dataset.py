r"""
Dark Fleet Round 2 - v16 20-SECOND DATASET PHYSICS CRACKER
Checks:
  1. Exact label breakdown of dim_chg (bow/stern jumps) in Train vs Test -> unlocks identity_swap!
  2. Exact inspection of protected_zones.csv, sectors.csv, licences.csv (dates/sectors/gear) -> unlocks mpa_fishing & unlicensed_fishing!
  3. Exact feature differences inside (tanker -> cargo_transit vs tanker_transit) and (research -> trawling vs research_survey)!
  4. Checks for missing port_calls/ports.kind/partner/time-window signals!
"""
import os, time, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
T0 = time.time()
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")

tr_idx = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet')).index
te_idx = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet')).index
y_lbl  = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')['label'].reindex(tr_idx)
v      = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id')
tab270 = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'))

# 1. EXACT dim_chg & AIS-length-vs-registry forensics on TRAIN vs TEST
print("=== 1. DIM_CHG & AIS-LENGTH FORENSICS (TRAIN vs TEST) ===")
cols_d = ['ship_id', 'ts', 'dim_bow', 'dim_stern', 'sog', 'cog', 'heading', 'draught', 'nav_status', 'lat', 'lon']
tp = pd.read_parquet(os.path.join(DATA, 'train_pings.parquet'), columns=cols_d).sort_values(['ship_id', 'ts'])
ep = pd.read_parquet(os.path.join(DATA, 'test_pings.parquet'),  columns=['ship_id', 'ts', 'dim_bow', 'dim_stern', 'lat', 'lon']).sort_values(['ship_id', 'ts'])

def dim_stats(df, ref_idx):
    same = (df['ship_id'] == df['ship_id'].shift(1))
    dsum = df['dim_bow'].fillna(0) + df['dim_stern'].fillna(0)
    db   = np.where(same, np.abs(df['dim_bow'].fillna(0)   - df['dim_bow'].fillna(0).shift(1)),   0.0)
    ds   = np.where(same, np.abs(df['dim_stern'].fillna(0) - df['dim_stern'].fillna(0).shift(1)), 0.0)
    dtot = np.where(same, np.abs(dsum - dsum.shift(1)), 0.0)
    tmp  = pd.DataFrame({'ship_id': df['ship_id'].values, 'dtot': dtot, 'db': db, 'ds': ds, 'dsum': dsum.values})
    g    = tmp.groupby('ship_id', sort=False)
    out  = pd.DataFrame({
        'dim_jump_max': g['dtot'].max().reindex(ref_idx).fillna(0),
        'dim_bow_jmax': g['db'].max().reindex(ref_idx).fillna(0),
        'dim_stn_jmax': g['ds'].max().reindex(ref_idx).fillna(0),
        'dim_nuniq':    g['dsum'].nunique().reindex(ref_idx).fillna(0),
        'dim_span':     (g['dsum'].max() - g['dsum'].min()).reindex(ref_idx).fillna(0),
        'dim_mean':     g['dsum'].mean().reindex(ref_idx).fillna(0),
    }, index=ref_idx)
    return out

d_tr = dim_stats(tp, tr_idx)
d_te = dim_stats(ep, te_idx)
for thr in (0.5, 2.0, 10.0):
    m_tr = d_tr['dim_jump_max'] > thr
    m_te = d_te['dim_jump_max'] > thr
    print(f"  dim_jump_max > {thr:4.1f}: TRAIN={m_tr.sum():4d} {y_lbl[m_tr].value_counts().head(5).to_dict()} | TEST={m_te.sum():4d}")

# Check dim_mean vs registry length_m mismatch!
len_tr = v.reindex(tr_idx)['length_m']
d_tr['ais_vs_reg_abs'] = np.abs(d_tr['dim_mean'] - len_tr)
for thr in (10.0, 25.0, 50.0):
    m = d_tr['ais_vs_reg_abs'] > thr
    print(f"  |ais_len - reg_len| > {thr:4.1f}: TRAIN={m.sum():4d} {y_lbl[m].value_counts().head(5).to_dict()}")

# 2. INSPECT protected_zones.csv, sectors.csv, licences.csv & CHECK OUR CACHED RULE FEATURES!
print("\n=== 2. PROTECTED ZONES, SECTORS & LICENCES AUDIT ===")
pz  = pd.read_csv(os.path.join(DATA, 'protected_zones.csv'))
sec = pd.read_csv(os.path.join(DATA, 'sectors.csv'))
lic = pd.read_csv(os.path.join(DATA, 'licences.csv'))
print("Protected zones by region:\n", pz.groupby('region')['zone_id'].nunique().to_dict(), "| total rows:", len(pz))
print("Sectors by region:\n", sec.groupby('region')['sector_id'].nunique().to_dict(), "| sample:\n", sec.head(3).to_string(index=False))

# Check ping time window vs licence valid_from/valid_to!
g_tp = tp.groupby('ship_id', sort=False)
g_ep = ep.groupby('ship_id', sort=False)
print(f"Train ping ts range: {pd.to_datetime(tp['ts'].min(), unit='s')} -> {pd.to_datetime(tp['ts'].max(), unit='s')}")
print(f"Test  ping ts range: {pd.to_datetime(ep['ts'].min(), unit='s')} -> {pd.to_datetime(ep['ts'].max(), unit='s')}")
print(f"Licences valid_from..to sample: min_from={lic['valid_from'].min()} | max_to={lic['valid_to'].max()} | gears={lic['gear'].value_counts().to_dict()}")

# Check how our existing tab270 rule columns behave on mpa_fishing & unlicensed_fishing!
rule_cols = [c for c in tab270.columns if any(k in c.lower() for k in ('mpa', 'lic', 'gear', 'sector'))]
print(f"Existing rule cols in tab270 ({len(rule_cols)}): {rule_cols}")
for cname in ('mpa_fishing', 'unlicensed_fishing', 'longlining', 'trawling', 'purse_seining', 'research_survey'):
    sub = tab270.loc[y_lbl == cname, [c for c in ('mpa_frac', 'd_mpa_min', 'lic_valid_frac', 'lic_valid_fish_frac', 'v_has_lic_any', 'v_n_licences') if c in tab270.columns]]
    print(f"  [{cname:20s}] " + " | ".join(f"{c}={sub[c].mean():.3f}" for c in sub.columns))

# Direct check: do mpa_fishing ships actually enter protected_zones bounding boxes?
pz_as = pz[pz['region'] == 'AS'].groupby('zone_id').agg(
    lat_min=('lat', 'min'), lat_max=('lat', 'max'), lon_min=('lon', 'min'), lon_max=('lon', 'max')
)
in_mpa_bbox = np.zeros(len(tp), dtype=np.float32)
for _, r in pz_as.iterrows():
    in_mpa_bbox = np.maximum(in_mpa_bbox, (
        (tp['lat'] >= r['lat_min']) & (tp['lat'] <= r['lat_max']) &
        (tp['lon'] >= r['lon_min']) & (tp['lon'] <= r['lon_max'])
    ).astype(np.float32))
tp['in_mpa_bbox'] = in_mpa_bbox
ship_mpa_any = (tp.groupby('ship_id')['in_mpa_bbox'].sum().reindex(tr_idx).fillna(0) > 0)
print(f"\nShips touching ANY AS MPA bbox: {ship_mpa_any.sum()} | labels={y_lbl[ship_mpa_any].value_counts().head(8).to_dict()}")
print(f"  mpa_fishing touching MPA bbox: {(ship_mpa_any & (y_lbl=='mpa_fishing')).sum()} / {(y_lbl=='mpa_fishing').sum()}")

# Direct check: do unlicensed_fishing ships hold a valid licence in licences.csv?
lic_tr = lic[lic['ship_id'].isin(set(tr_idx))].copy()
lic_tr['vf_s'] = (pd.to_datetime(lic_tr['valid_from']) - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')
lic_tr['vt_s'] = (pd.to_datetime(lic_tr['valid_to'])   - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')
has_any_lic = tr_idx.isin(set(lic_tr['ship_id']))
print(f"  unlicensed_fishing WITH entry in licences.csv: {(has_any_lic & (y_lbl=='unlicensed_fishing')).sum()} / {(y_lbl=='unlicensed_fishing').sum()}")
print(f"  longlining         WITH entry in licences.csv: {(has_any_lic & (y_lbl=='longlining')).sum()} / {(y_lbl=='longlining').sum()}")
print(f"  trawling           WITH entry in licences.csv: {(has_any_lic & (y_lbl=='trawling')).sum()} / {(y_lbl=='trawling').sum()}")

# 3. CRACK THE PARADOX: Why tanker->cargo_transit & research->trawling?
print("\n=== 3. CRACKING THE VESSEL_TYPE PARADOX ===")
for vt, c1, c2 in [('tanker', 'cargo_transit', 'tanker_transit'),
                   ('cargo',  'cargo_transit', 'tanker_transit'),
                   ('research', 'trawling', 'research_survey'),
                   ('fishing',  'trawling', 'research_survey')]:
    m = (v.reindex(tr_idx)['vessel_type'] == vt) & y_lbl.isin([c1, c2])
    yb = (y_lbl[m] == c2).astype(int).values
    num_df = tab270.select_dtypes(include=[np.number])
    sc = []
    for col in num_df.columns:
        vals = num_df.loc[m, col].values
        ok = ~np.isnan(vals)
        if ok.sum() < 50 or len(np.unique(vals[ok])) < 2: continue
        auc = roc_auc_score(yb[ok], vals[ok])
        sc.append((abs(auc - 0.5), auc, col))
    sc.sort(reverse=True)
    print(f"  [{vt:8s}] {c1} ({(yb==0).sum()}) vs {c2} ({(yb==1).sum()}):")
    print("    TOP 5: " + " | ".join(f"{c}:{a:.3f}" for _, a, c in sc[:5]))

# 4. CHECK FOR HIGH-PRECISION HIDDEN RULES IN REGISTRY_HISTORY & PORT_CALLS!
rh = pd.read_csv(os.path.join(DATA, 'registry_history.csv'))
n_rh = rh.groupby('ship_id').size().reindex(tr_idx).fillna(0)
print("\n=== 4. REGISTRY CHANGE COUNT >=3 LABELS ===")
print(y_lbl[n_rh >= 3].value_counts().head(6).to_dict())

print(f"\nDone in {time.time()-T0:.1f}s!")
