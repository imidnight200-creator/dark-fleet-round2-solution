import os, time, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
T0 = time.time()
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")

tr_idx  = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet')).index
labels  = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')
y_lbl   = labels['label'].reindex(tr_idx)
classes = sorted(y_lbl.unique())
cls_to_i = {c: i for i, c in enumerate(classes)}
y       = y_lbl.map(cls_to_i).values.astype(np.int64)

v     = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id')
v_tr  = v.reindex(tr_idx)
ports = pd.read_csv(os.path.join(DATA, 'ports.csv'))
rh    = pd.read_csv(os.path.join(DATA, 'registry_history.csv'), parse_dates=['date']).sort_values(['ship_id', 'date'])

# 1. Where do the 161 flag_mismatch ships land?
rh_last_flag  = rh[rh['field'] == 'flag'].groupby('ship_id')['new_value'].last()
flag_mismatch = (rh_last_flag.reindex(tr_idx).notna() & (rh_last_flag.reindex(tr_idx) != v_tr['flag']))
print("=== 1. WHERE DO THE 161 flag_mismatch SHIPS LAND? ===")
print(y_lbl[flag_mismatch].value_counts().head(10).to_string())

# 2. Load ping metadata + compute exact physics features
cols = ['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'heading', 'rot', 'draught',
        'msg_type', 'receiver', 'rssi', 'ais_class', 'dim_bow', 'dim_stern', 'destination', 'dist_shore_km', 'depth_m', 'firmware']
tp = pd.read_parquet(os.path.join(DATA, 'train_pings.parquet'), columns=cols)

is_T = (tp['receiver'] == 'T')
rssi_res = np.zeros(len(tp), dtype=np.float32)
for rec_val in ('T', 'S'):
    m = (tp['receiver'] == rec_val).values
    x_d = np.log1p(np.maximum(tp['dist_shore_km'].values[m], 0.0))
    y_r = tp['rssi'].values[m]
    ok  = ~np.isnan(x_d) & ~np.isnan(y_r)
    sl, ic = np.polyfit(x_d[ok], y_r[ok], 1)
    rssi_res[m] = y_r - (sl * x_d + ic)
tp['rssi_res'] = rssi_res
tp['is_T']     = is_T.astype(np.float32)
tp['T_far65']  = (is_T & (tp['dist_shore_km'] > 65.0)).astype(np.float32)
tp['T_far80']  = (is_T & (tp['dist_shore_km'] > 80.0)).astype(np.float32)
tp['S_near15'] = ((~is_T) & (tp['dist_shore_km'] < 15.0)).astype(np.float32)
tp['msg3']     = (tp['msg_type'] == 3).astype(np.float32)

# Distance to offshore anchorage R01 (AS: 16.50, 70.8389)
dlat_r = (tp['lat'] - 16.50) * 111.0
dlon_r = (tp['lon'] - 70.8389) * 111.0 * np.cos(np.radians(tp['lat']))
tp['dist_off_anch'] = np.sqrt(dlat_r * dlat_r + dlon_r * dlon_r)

# Destination port physics
p_map = ports.set_index('port_id')[['lat', 'lon', 'kind']]
tp['d_lat']  = tp['destination'].map(p_map['lat'])
tp['d_lon']  = tp['destination'].map(p_map['lon'])
tp['d_kind'] = tp['destination'].map(p_map['kind'])
dlat = (tp['lat'] - tp['d_lat']) * 111.0
dlon = (tp['lon'] - tp['d_lon']) * 111.0 * np.cos(np.radians(tp['lat']))
tp['dist_to_dest_km'] = np.sqrt(dlat * dlat + dlon * dlon)
tp['dest_is_comm'] = (tp['d_kind'] == 'commercial').astype(np.float32)
tp['dest_is_fish'] = (tp['d_kind'] == 'fishing').astype(np.float32)
tp['dest_is_anch'] = (tp['d_kind'] == 'offshore_anchorage').astype(np.float32)

tp = tp.sort_values(['ship_id', 'ts'])
same_s = (tp['ship_id'] == tp['ship_id'].shift(1))
tp['fw_chg']  = (same_s & (tp['firmware']    != tp['firmware'].shift(1))).astype(np.float32)
tp['ac_chg']  = (same_s & (tp['ais_class']   != tp['ais_class'].shift(1))).astype(np.float32)
tp['dst_chg'] = (same_s & (tp['destination'] != tp['destination'].shift(1))).astype(np.float32)
dim_sum       = tp['dim_bow'].fillna(0) + tp['dim_stern'].fillna(0)
tp['dim_chg'] = (same_s & (np.abs(dim_sum - dim_sum.shift(1)) > 2.0)).astype(np.float32)
tp['rssi_abs_res'] = np.abs(tp['rssi_res'])

g = tp.groupby('ship_id', sort=False)
feat = pd.DataFrame(index=tr_idx)
feat['rssi_res_mean']   = g['rssi_res'].mean().reindex(tr_idx)
feat['rssi_res_std']    = g['rssi_res'].std().reindex(tr_idx)
feat['rssi_res_absmax'] = g['rssi_abs_res'].max().reindex(tr_idx)
feat['T_far65_sum']     = g['T_far65'].sum().reindex(tr_idx)
feat['T_far80_sum']     = g['T_far80'].sum().reindex(tr_idx)
feat['S_near15_frac']   = g['S_near15'].mean().reindex(tr_idx)
feat['is_T_frac']       = g['is_T'].mean().reindex(tr_idx)
feat['msg3_frac']       = g['msg3'].mean().reindex(tr_idx)
feat['dist_off_anch_min']  = g['dist_off_anch'].min().reindex(tr_idx)
feat['dist_off_anch_mean'] = g['dist_off_anch'].mean().reindex(tr_idx)
feat['fw_chg_sum']      = g['fw_chg'].sum().reindex(tr_idx)
feat['ac_chg_sum']      = g['ac_chg'].sum().reindex(tr_idx)
feat['dst_chg_sum']     = g['dst_chg'].sum().reindex(tr_idx)
feat['dim_chg_sum']     = g['dim_chg'].sum().reindex(tr_idx)
feat['dest_comm_f']     = g['dest_is_comm'].mean().reindex(tr_idx)
feat['dest_fish_f']     = g['dest_is_fish'].mean().reindex(tr_idx)
feat['dest_anch_f']     = g['dest_is_anch'].mean().reindex(tr_idx)
feat['dest_dist_first'] = g['dist_to_dest_km'].first().reindex(tr_idx)
feat['dest_dist_last']  = g['dist_to_dest_km'].last().reindex(tr_idx)
feat['dest_closing_km'] = feat['dest_dist_first'] - feat['dest_dist_last']
feat['draught_mean']    = g['draught'].mean().reindex(tr_idx)
feat['draught_rel_len'] = feat['draught_mean'] / np.maximum(v_tr['length_m'], 1.0)
feat['gt_per_len3']     = v_tr['gross_tonnage'] / np.maximum(v_tr['length_m'] ** 3, 1.0) * 1e4
feat['flag_mismatch']   = flag_mismatch.astype(np.float32)

# Fixed Unix-epoch port_calls overlap check!
pc = pd.read_csv(os.path.join(DATA, 'port_calls.csv'), parse_dates=['arrival', 'departure'])
pc_tr = pc[pc['ship_id'].isin(set(tr_idx))].copy()
pc_tr['arr_s'] = pc_tr['arrival'].astype('int64') // 10**9
pc_tr['dep_s'] = pc_tr['departure'].astype('int64') // 10**9
ts_min = g['ts'].min().reindex(tr_idx)
ts_max = g['ts'].max().reindex(tr_idx)
pc_tr['t_min'] = pc_tr['ship_id'].map(ts_min)
pc_tr['t_max'] = pc_tr['ship_id'].map(ts_max)
pc_tr['in_win'] = ((pc_tr['dep_s'] >= pc_tr['t_min']) & (pc_tr['arr_s'] <= pc_tr['t_max'])).astype(np.float32)
feat['pc_in_window'] = pc_tr.groupby('ship_id')['in_win'].sum().reindex(tr_idx).fillna(0.0)

print("\n=== 2. NEW PHYSICS FEATURES: SINGLE-FEATURE ROC-AUC ON HARDEST CLASSES ===")
hard_cls = ['identity_swap', 'gps_spoofing', 'sanctions_tanker', 'fuel_transfer',
            'drifting_breakdown', 'going_dark', 'catch_transshipment', 'research_survey',
            'unlicensed_fishing', 'mpa_fishing', 'cargo_transit', 'tanker_transit', 'at_anchor', 'rendezvous_wait']
for cname in hard_cls:
    yt = (y == cls_to_i[cname]).astype(int)
    sc = []
    for col in feat.columns:
        vals = feat[col].values
        ok = ~np.isnan(vals)
        if ok.sum() < 100 or len(np.unique(vals[ok])) < 2: continue
        auc = roc_auc_score(yt[ok], vals[ok])
        sc.append((abs(auc - 0.5), auc, col))
    sc.sort(reverse=True)
    print(f"  {cname:20s}: " + " | ".join(f"{c}:{a:.3f}" for _, a, c in sc[:4]))

# 3. Check T_far65_sum > 0 precision for gps_spoofing!
t65 = feat['T_far65_sum'].fillna(0) > 0
t80 = feat['T_far80_sum'].fillna(0) > 0
print(f"\n=== 3. T_far SMOKING GUN CHECK ===")
print(f"Ships with T_far65>0: {t65.sum()} | top labels: {y_lbl[t65].value_counts().head(5).to_dict()}")
print(f"Ships with T_far80>0: {t80.sum()} | top labels: {y_lbl[t80].value_counts().head(5).to_dict()}")

# 4. Direct binary check: cargo_transit vs tanker_transit (WITHIN same vessel_type!)
tab270 = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'))
all_num = tab270.select_dtypes(include=[np.number]).join(feat[[c for c in feat.columns if c not in tab270.columns]])

for pair_name, c1, c2 in [
    ("cargo_transit vs tanker_transit", "cargo_transit", "tanker_transit"),
    ("research_survey vs trawling",     "research_survey", "trawling"),
    ("at_anchor vs fuel_transfer",      "at_anchor", "fuel_transfer"),
    ("at_anchor vs drifting_breakdown", "at_anchor", "drifting_breakdown"),
    ("tanker_transit vs identity_swap", "tanker_transit", "identity_swap"),
]:
    m = y_lbl.isin([c1, c2]).values
    yb = (y_lbl.values[m] == c2).astype(int)
    res = []
    for col in all_num.columns:
        vals = all_num[col].values[m]
        ok = ~np.isnan(vals)
        if ok.sum() < 100 or len(np.unique(vals[ok])) < 2: continue
        auc = roc_auc_score(yb[ok], vals[ok])
        res.append((abs(auc - 0.5), auc, col))
    res.sort(reverse=True)
    print(f"\n=== TOP SEPARATORS: {pair_name} ===")
    print("  " + " | ".join(f"{c}:{a:.3f}" for _, a, c in res[:6]))

# 5. CAUGHT (TP) vs MISSED (FN) on rare classes
v15d = np.load(os.path.join(CACHE, 'v15d_15mod_final_oof_pt.npz'))
p15  = (v15d['P_as_oof'] * v15d['mults']).argmax(1)
print("\n=== 5. CAUGHT (TP) vs MISSED (FN) DIAGNOSTIC ===")
for cname in ('identity_swap', 'gps_spoofing', 'sanctions_tanker', 'fuel_transfer'):
    ci = cls_to_i[cname]
    tp_m = (y == ci) & (p15 == ci)
    fn_m = (y == ci) & (p15 != ci)
    bg_m = (y != ci)
    print(f"  [{cname}] TP={tp_m.sum()} | FN={fn_m.sum()}")
    for col in ('fw_chg_sum', 'ac_chg_sum', 'dst_chg_sum', 'dim_chg_sum', 'rssi_res_absmax', 'T_far65_sum', 'T_far80_sum', 'dist_off_anch_min', 'dest_closing_km', 'flag_mismatch'):
        print(f"    {col:18s}: TP={np.nanmean(feat[col].values[tp_m]):7.3f} | FN={np.nanmean(feat[col].values[fn_m]):7.3f} | OTHER={np.nanmean(feat[col].values[bg_m]):7.3f}")

print(f"\nDone in {time.time()-T0:.1f}s!")
