r"""
Dark Fleet Round 2 - v16 25-SECOND RAW-COLUMN GOLDMINE SCAN
Checks:
  1. Which raw ping/port/registry columns are MISSING from v15_tab270
  2. Exact 1-feature ROC-AUC per class on train for firmware, rssi, receiver, destination,
     ais_class, msg_type, depth_m, is_night, heading-cog, rot, ports.kind, registry values & owner overlap
  3. Domain-shift check (Train vs Bay of Bengal Test) so we ONLY engineer leak-free BoB-safe features!
"""
import os, re, time, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
T0 = time.time()
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")

# 1. Check what is ALREADY inside v15_tab270
tab_cols = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet')).columns.tolist()
pat = re.compile(r'firm|rssi|rec|dest|ais_cl|msg|kind|depth|night|rot|head|wind|wave|own|old|new', re.I)
matched = [c for c in tab_cols if pat.search(c)]
print(f"=== 1. EXISTING TAB270 MATCHES ({len(matched)}/{len(tab_cols)} cols) ===")
print(" ", matched)

tr_idx = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet')).index
te_idx = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet')).index
labels = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
classes = sorted(labels['label'].unique())
cls_to_i = {c: i for i, c in enumerate(classes)}
y = labels['label'].reindex(tr_idx).map(cls_to_i).values.astype(np.int64)

# 2. Inspect ports.csv, port_calls + kind, registry_history values, owner overlap
ports = pd.read_csv(os.path.join(DATA, 'ports.csv'))
print("\n=== 2. PORTS.CSV KINDS BY REGION ===")
print(pd.crosstab(ports['region'], ports['kind']).to_string())

pc = pd.read_csv(os.path.join(DATA, 'port_calls.csv')).merge(ports[['port_id', 'kind', 'region']], on='port_id', how='left')
pc_kind = pd.crosstab(pc['ship_id'], pc['kind']).reindex(tr_idx, fill_value=0)
pc_kind_frac = pc_kind.div(np.maximum(pc_kind.sum(axis=1), 1), axis=0)

rh = pd.read_csv(os.path.join(DATA, 'registry_history.csv'))
print("\n=== 3. REGISTRY_HISTORY FIELDS & TOP TRANSITIONS ===")
print("Fields:", rh['field'].value_counts().to_dict())
print("Top new_value:", rh.groupby(['field', 'new_value']).size().sort_values(ascending=False).head(10).to_dict())

v = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id')
tr_own_s = v.reindex(tr_idx)['owner_id']
te_own_s = v.reindex(te_idx)['owner_id']
overlap_owns = set(tr_own_s.dropna()) & set(te_own_s.dropna())
n_te_ov_ships = te_own_s.isin(overlap_owns).sum()
print(f"\n=== 4. OWNER OVERLAP ===")
print(f"Test ships sharing owner_id with Train: {n_te_ov_ships} / {len(te_idx)} ({n_te_ov_ships/len(te_idx)*100:.2f}%)")
v_tr_lbl = pd.DataFrame({'owner_id': tr_own_s, 'label': labels['label'].reindex(tr_idx)})
own_cnt = v_tr_lbl.groupby('owner_id').size()
multi_own = v_tr_lbl[v_tr_lbl['owner_id'].isin(own_cnt[own_cnt >= 3].index)]
if len(multi_own) > 0:
    pur = multi_own.groupby('owner_id')['label'].apply(lambda s: s.value_counts().iloc[0] / len(s))
    print(f"Owners with >=3 train ships: {len(pur)} ({len(multi_own)} ships) | mean top-class purity={pur.mean():.3f} | >0.7 purity={(pur>0.7).sum()}")

# 3. Fast scan of unused ping columns on Train AND Test!
cols_use = ['ship_id', 'sog', 'cog', 'heading', 'rot', 'nav_status', 'msg_type',
            'receiver', 'rssi', 'ais_class', 'destination', 'depth_m', 'dist_shore_km', 'is_night', 'firmware']
print("\n=== 5. LOADING RAW PING METADATA COLUMNS (TRAIN & TEST) ===")
tp = pd.read_parquet(os.path.join(DATA, 'train_pings.parquet'), columns=cols_use)
ep = pd.read_parquet(os.path.join(DATA, 'test_pings.parquet'),  columns=cols_use)

for col in ('firmware', 'receiver', 'ais_class', 'msg_type', 'destination'):
    tr_vc = tp[col].value_counts(dropna=False).head(6).to_dict()
    te_vc = ep[col].value_counts(dropna=False).head(6).to_dict()
    print(f"  [{col:11s}] nuniq Tr={tp[col].nunique()} Te={ep[col].nunique()} | Tr_top={tr_vc} | Te_top={te_vc}")

def fast_ping_meta(df, ref_idx):
    # Heading-COG angular mismatch
    diff = np.abs(((df['heading'] - df['cog'] + 180.0) % 360.0) - 180.0)
    df = df.copy()
    df['hdg_cog_diff'] = diff
    df['rot_abs']      = df['rot'].abs()
    df['is_sat']       = df['receiver'].astype(str).str.lower().str.contains('sat').astype(np.float32)
    df['is_cls_b']     = df['ais_class'].astype(str).str.upper().str.contains('B').astype(np.float32)
    df['dest_empty']   = (df['destination'].isna() | df['destination'].astype(str).str.strip().isin(['', 'NONE', 'UNKNOWN', 'NA', 'N/A', 'nan'])).astype(np.float32)

    g = df.groupby('ship_id', sort=False)
    out = pd.DataFrame(index=ref_idx)
    out['nuniq_firmware'] = g['firmware'].nunique(dropna=True).reindex(ref_idx).fillna(0)
    out['nuniq_dest']     = g['destination'].nunique(dropna=True).reindex(ref_idx).fillna(0)
    out['nuniq_ais_cls']  = g['ais_class'].nunique(dropna=True).reindex(ref_idx).fillna(0)
    out['nuniq_msg_type'] = g['msg_type'].nunique(dropna=True).reindex(ref_idx).fillna(0)
    out['nuniq_receiver'] = g['receiver'].nunique(dropna=True).reindex(ref_idx).fillna(0)
    out['rssi_mean']      = g['rssi'].mean().reindex(ref_idx)
    out['rssi_std']       = g['rssi'].std().reindex(ref_idx)
    out['rssi_min']       = g['rssi'].min().reindex(ref_idx)
    out['rssi_max']       = g['rssi'].max().reindex(ref_idx)
    out['sat_frac']       = g['is_sat'].mean().reindex(ref_idx)
    out['cls_b_frac']     = g['is_cls_b'].mean().reindex(ref_idx)
    out['dest_empty_f']   = g['dest_empty'].mean().reindex(ref_idx)
    out['depth_mean']     = g['depth_m'].mean().reindex(ref_idx)
    out['depth_min']      = g['depth_m'].min().reindex(ref_idx)
    out['depth_max']      = g['depth_m'].max().reindex(ref_idx)
    out['night_frac']     = g['is_night'].mean().reindex(ref_idx)
    out['hdg_cog_mean']   = g['hdg_cog_diff'].mean().reindex(ref_idx)
    out['hdg_cog_q90']    = g['hdg_cog_diff'].quantile(0.90).reindex(ref_idx)
    out['rot_abs_mean']   = g['rot_abs'].mean().reindex(ref_idx)
    out['rot_abs_max']    = g['rot_abs'].max().reindex(ref_idx)
    # RSSI vs dist_shore_km physics check!
    out['rssi_x_shore']   = out['rssi_mean'] * np.log1p(np.maximum(g['dist_shore_km'].mean().reindex(ref_idx), 0))
    return out

meta_tr = fast_ping_meta(tp, tr_idx).join(pc_kind_frac.add_prefix('pckind_'))
print("\n=== 6. SINGLE-FEATURE SIGNAL GOLDMINE (TOP 3 UNUSED FEATURES PER CLASS BY |AUC - 0.5|) ===")
for c_i, cname in enumerate(classes):
    yt = (y == c_i).astype(int)
    scores = []
    for col in meta_tr.columns:
        vals = meta_tr[col].values
        valid = ~np.isnan(vals)
        if valid.sum() < 100 or len(np.unique(vals[valid])) < 2:
            continue
        auc = roc_auc_score(yt[valid], vals[valid])
        scores.append((abs(auc - 0.5), auc, col))
    scores.sort(reverse=True)
    top_str = " | ".join(f"{col}:{auc:.3f}" for _, auc, col in scores[:4])
    print(f"  {cname:22s}: {top_str}")

print(f"\nScan finished in {time.time()-T0:.1f}s!")
