r"""
Dark Fleet Round 2 - v6 Master Pipeline (Patched & Production-Ready)
Target Hardware: Local RTX 4050 GPU + 16GB RAM
Save in: D:\ml project round 2\run_v6_master.py
Run in terminal: python run_v6_master.py
"""
import os, gc, time, warnings
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report

warnings.filterwarnings('ignore')
T_START = time.time()

# ==============================================================================
# 0. PATHS & HELPERS
# ==============================================================================
DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")
os.makedirs(CACHE, exist_ok=True)

def ang_diff(a, b):
    d = np.abs(a - b) % 360.0
    return np.minimum(d, 360.0 - d)

def hav_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

# ==============================================================================
# 1. EXTRACT & CACHE v6 DEEP KINEMATICS
#    Fixes research_survey/trawling, longlining/purse_seining, going_dark
# ==============================================================================
def extract_v6_deep_kin(split_name):
    cache_p = os.path.join(CACHE, f'{split_name}_v6_dkin.parquet')
    if os.path.exists(cache_p):
        print(f"[Cache] Loaded {split_name}_v6_dkin.parquet")
        return pd.read_parquet(cache_p)

    pq_path = os.path.join(DATA, f'{split_name}_pings.parquet')
    if not os.path.exists(pq_path):
        raise FileNotFoundError(f"Missing {pq_path}")

    t0 = time.time()
    p = pd.read_parquet(
        pq_path,
        columns=['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'rssi', 'receiver', 'dist_shore_km']
    ).drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts']).reset_index(drop=True)

    same  = p['ship_id'].eq(p['ship_id'].shift(1))
    dt_hr = np.where(same, (p['ts'] - p['ts'].shift(1)) / 3600.0, np.nan)
    dkm   = np.where(same, hav_km(p['lat'].shift(1), p['lon'].shift(1), p['lat'], p['lon']), np.nan)

    # Signed turning angle (tight loops = purse_seining, 180-deg U-turns = research_survey)
    signed_dcog = np.where(same, ((p['cog'] - p['cog'].shift(1) + 180.0) % 360.0) - 180.0, 0.0)
    abs_dcog    = np.abs(signed_dcog)
    is_uturn    = np.where(same, (abs_dcog >= 145.0).astype(np.float32), 0.0)

    # Speed regime transitions (set -> soak -> haul cycles = longlining)
    dsog       = np.where(same, p['sog'] - p['sog'].shift(1), np.nan)
    spd_state  = np.where(p['sog'] < 1.5, 0, np.where(p['sog'] < 5.5, 1, 2))
    spd_switch = np.where(same, (spd_state != pd.Series(spd_state).shift(1).values).astype(np.float32), 0.0)

    p['dt_hr']        = dt_hr
    p['dkm']          = dkm
    p['sd']           = signed_dcog.astype(np.float32)
    p['abs_sd']       = abs_dcog.astype(np.float32)
    p['is_uturn']     = is_uturn
    p['abs_dsog']     = np.abs(dsog).astype(np.float32)
    p['spd_switch']   = spd_switch
    p['sog_trawl']    = ((p['sog'] >= 2.2) & (p['sog'] <= 5.2)).astype(np.float32)
    p['sog_med_band'] = ((p['sog'] >= 4.0) & (p['sog'] <= 9.0)).astype(np.float32)

    g          = p.groupby('ship_id', sort=False)
    sum_sd     = g['sd'].sum()
    sum_abs_sd = g['abs_sd'].sum()
    n_pings    = np.maximum(g.size(), 1)

    out = pd.DataFrame({
        'net_signed_turn':   np.abs(sum_sd).astype(np.float32),
        'total_abs_turn':    sum_abs_sd.astype(np.float32),
        'circle_ratio':      (np.abs(sum_sd) / np.maximum(sum_abs_sd, 1.0)).astype(np.float32),
        'uturn_cnt':         g['is_uturn'].sum().astype(np.float32),
        'uturn_rate':        (g['is_uturn'].sum() / n_pings).astype(np.float32),
        'dsog_abs_mean':     g['abs_dsog'].mean().astype(np.float32),
        'spd_switch_cnt':    g['spd_switch'].sum().astype(np.float32),
        'spd_switch_rate':   (g['spd_switch'].sum() / n_pings).astype(np.float32),
        'sog_trawl_frac':    g['sog_trawl'].mean().astype(np.float32),
        'sog_med_band_frac': g['sog_med_band'].mean().astype(np.float32),
    })

    # Exact Going-Dark Max-Gap Physics
    valid_g = p.dropna(subset=['dt_hr'])
    if len(valid_g) > 0:
        idx_max     = valid_g.groupby('ship_id', sort=False)['dt_hr'].idxmax()
        pre_idx     = idx_max.values - 1
        post_idx    = idx_max.values
        gap_hr      = p['dt_hr'].values[post_idx]
        gap_km      = p['dkm'].values[post_idx]
        pre_sog     = p['sog'].values[pre_idx]
        gap_imp_sog = (gap_km / np.maximum(gap_hr, 0.01)) / 1.852
        gap_df = pd.DataFrame({
            'max_gap_dist_km':   gap_km,
            'max_gap_imp_sog':   gap_imp_sog,
            'max_gap_pre_sog':   pre_sog,
            'max_gap_moved_rat': gap_imp_sog / np.maximum(pre_sog, 0.5),
            'max_gap_pre_rssi':  p['rssi'].values[pre_idx],
            'max_gap_pre_shore': p['dist_shore_km'].values[pre_idx],
            'max_gap_pre_terr':  (p['receiver'].values[pre_idx] == 'T').astype(np.float32),
        }, index=idx_max.index)
        out = out.join(gap_df, how='left')

    out = out.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    out.to_parquet(cache_p)
    del p, valid_g; gc.collect()
    print(f"[v6 DeepKin] {split_name}: {out.shape} in {time.time()-t0:.1f}s")
    return out

# ==============================================================================
# 2. EXTRACT & CACHE 10-MINUTE PARTNER GRAPH (16GB RAM Safe)
# ==============================================================================
def extract_v6_pair_graph(sea_name, parquet_names, cache_tag):
    cache_p = os.path.join(CACHE, f'{cache_tag}_v6_pgraph.parquet')
    if os.path.exists(cache_p):
        print(f"[Cache] Loaded {cache_tag}_v6_pgraph.parquet")
        return pd.read_parquet(cache_p)

    t0 = time.time()
    frames = []
    for fn in parquet_names:
        fp = os.path.join(DATA, fn)
        if os.path.exists(fp):
            df_p = pd.read_parquet(fp, columns=['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog'])
            df_p['tbin'] = (df_p['ts'] // 600).astype(np.int32)
            b_part = df_p.groupby(['tbin', 'ship_id'], sort=False).agg(
                lat=('lat', 'mean'), lon=('lon', 'mean'), sog=('sog', 'mean'), cog=('cog', 'mean')
            ).reset_index()
            frames.append(b_part)
            del df_p; gc.collect()

    b = pd.concat(frames, ignore_index=True)
    del frames; gc.collect()

    ship_ids  = b['ship_id'].unique()
    id_to_idx = {sid: i for i, sid in enumerate(ship_ids)}
    b['sidx'] = b['ship_id'].map(id_to_idx).astype(np.int32)
    N = len(ship_ids)

    cos_lat   = np.cos(np.radians(b['lat'].mean()))
    b['x_km'] = (b['lon'] * 111.32 * cos_lat).astype(np.float32)
    b['y_km'] = (b['lat'] * 111.32).astype(np.float32)

    pair_stats = [dict() for _ in range(N)]
    for _, grp in b.groupby('tbin', sort=False):
        if len(grp) < 2: continue
        coords = grp[['x_km', 'y_km']].values
        sidxs  = grp['sidx'].values
        sogs   = grp['sog'].values
        cogs   = grp['cog'].values
        for i, j in cKDTree(coords).query_pairs(r=1.5):
            si, sj = int(sidxs[i]), int(sidxs[j])
            d      = float(np.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1]))
            rsog   = abs(float(sogs[i]) - float(sogs[j]))
            rcog   = float(ang_diff(cogs[i], cogs[j]))
            is_slow = 1 if (sogs[i] < 2.5 and sogs[j] < 2.5) else 0
            is_tow  = 1 if (1.5 <= sogs[i] <= 7.5 and 1.5 <= sogs[j] <= 7.5 and rsog < 1.5 and rcog < 35.0) else 0
            for a, b_id in ((si, sj), (sj, si)):
                st = pair_stats[a].get(b_id)
                if st is None:
                    pair_stats[a][b_id] = [1, d, rsog, rcog, is_slow, is_tow]
                else:
                    st[0] += 1
                    if d < st[1]: st[1] = d
                    st[2] += rsog; st[3] += rcog
                    st[4] += is_slow; st[5] += is_tow

    best_partner = ['NONE'] * N
    p_cnt  = np.zeros(N, dtype=np.float32)
    p_mind = np.full(N, 50.0, dtype=np.float32)
    p_rsog = np.full(N, -1.0, dtype=np.float32)
    p_rcog = np.full(N, -1.0, dtype=np.float32)
    p_slow = np.zeros(N, dtype=np.float32)
    p_tow  = np.zeros(N, dtype=np.float32)

    for si in range(N):
        if not pair_stats[si]: continue
        bj, st = max(pair_stats[si].items(), key=lambda kv: (kv[1][0], -kv[1][1]))
        best_partner[si] = ship_ids[bj]
        p_cnt[si]  = st[0]
        p_mind[si] = st[1]
        p_rsog[si] = st[2] / st[0]
        p_rcog[si] = st[3] / st[0]
        p_slow[si] = st[4]
        p_tow[si]  = st[5]

    out = pd.DataFrame({
        'best_partner_id': best_partner,
        'pg_best_cnt':  p_cnt,
        'pg_min_dist':  p_mind,
        'pg_rel_sog':   p_rsog,
        'pg_rel_cog':   p_rcog,
        'pg_slow_bins': p_slow,
        'pg_tow_bins':  p_tow,
    }, index=ship_ids)
    out.index.name = 'ship_id'
    out.to_parquet(cache_p)
    del b, pair_stats; gc.collect()
    print(f"[v6 PGraph] {sea_name}: {N} ships (paired={(p_cnt>0).sum()}) in {time.time()-t0:.1f}s")
    return out

def _ensure_split_caches(split_name):
    kin_p   = os.path.join(CACHE, f'{split_name}_kin.parquet')
    geo_p   = os.path.join(CACHE, f'{split_name}_geo.parquet')
    rules_p = os.path.join(CACHE, f'{split_name}_v2_rules.parquet')
    dec_p   = os.path.join(CACHE, f'{split_name}_v3_decept.parquet')
    need_geo = (split_name == 'train') and (not os.path.exists(geo_p))
    if os.path.exists(kin_p) and (not need_geo) and os.path.exists(rules_p) and os.path.exists(dec_p):
        return

    pq_path = os.path.join(DATA, f'{split_name}_pings.parquet')
    if not os.path.exists(pq_path):
        return

    t0 = time.time()
    cols = [
        'ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'heading', 'rot', 'nav_status',
        'draught', 'msg_type', 'receiver', 'rssi', 'ais_class', 'dim_bow', 'dim_stern',
        'destination', 'wind_speed', 'wave_height', 'current_speed', 'current_dir',
        'depth_m', 'dist_shore_km', 'is_night', 'firmware'
    ]
    p = pd.read_parquet(pq_path, columns=cols).drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts']).reset_index(drop=True)
    same  = p['ship_id'].eq(p['ship_id'].shift(1))
    dt_hr = np.where(same, (p['ts'] - p['ts'].shift(1)) / 3600.0, np.nan)
    dkm   = np.where(same, hav_km(p['lat'].shift(1), p['lon'].shift(1), p['lat'], p['lon']), np.nan)

    p['_dt_hr'] = dt_hr
    p['_dkm']   = dkm
    p['_ais_len'] = (p['dim_bow'].fillna(0) + p['dim_stern'].fillna(0)).astype(np.float32)
    p['_slow']  = (p['sog'] < 1.0).astype(np.float32)
    p['_fish']  = ((p['sog'] >= 1.5) & (p['sog'] <= 5.5)).astype(np.float32)
    p['_fast']  = (p['sog'] > 10.0).astype(np.float32)
    p['_terr']  = (p['receiver'] == 'T').astype(np.float32)
    p['_clsb']  = (p['ais_class'] == 'B').astype(np.float32)
    p['_msg18'] = (p['msg_type'] == 18).astype(np.float32)
    for nv in (0, 1, 2, 5, 7, 8, 15):
        p[f'_nav{nv}'] = (p['nav_status'] == nv).astype(np.float32)

    g = p.groupby('ship_id', sort=False)

    if need_geo:
        geo = g[['lat', 'lon']].mean().reset_index()
        geo.to_parquet(geo_p, index=False)

    if not os.path.exists(kin_p):
        first_lat = g['lat'].first()
        first_lon = g['lon'].first()
        last_lat  = g['lat'].last()
        last_lon  = g['lon'].last()
        net_km    = hav_km(first_lat.values, first_lon.values, last_lat.values, last_lon.values)
        tot_km    = g['_dkm'].sum().values
        kin = pd.DataFrame({
            'n_pings':       g.size().astype(np.float32),
            'duration_hr':   ((g['ts'].max() - g['ts'].min()) / 3600.0).astype(np.float32),
            'dt_hr_mean':    g['_dt_hr'].mean().astype(np.float32),
            'dt_hr_std':     g['_dt_hr'].std().astype(np.float32),
            'dt_hr_max':     g['_dt_hr'].max().astype(np.float32),
            'sog_mean':      g['sog'].mean().astype(np.float32),
            'sog_std':       g['sog'].std().astype(np.float32),
            'sog_max':       g['sog'].max().astype(np.float32),
            'sog_q10':       g['sog'].quantile(0.10).astype(np.float32),
            'sog_q50':       g['sog'].quantile(0.50).astype(np.float32),
            'sog_q90':       g['sog'].quantile(0.90).astype(np.float32),
            'slow_frac':     g['_slow'].mean().astype(np.float32),
            'fish_spd_frac': g['_fish'].mean().astype(np.float32),
            'fast_frac':     g['_fast'].mean().astype(np.float32),
            'nav_0_frac':    g['_nav0'].mean().astype(np.float32),
            'nav_1_frac':    g['_nav1'].mean().astype(np.float32),
            'nav_2_frac':    g['_nav2'].mean().astype(np.float32),
            'nav_5_frac':    g['_nav5'].mean().astype(np.float32),
            'nav_7_frac':    g['_nav7'].mean().astype(np.float32),
            'nav_8_frac':    g['_nav8'].mean().astype(np.float32),
            'nav_15_frac':   g['_nav15'].mean().astype(np.float32),
            'shore_mean':    g['dist_shore_km'].mean().astype(np.float32),
            'shore_min':     g['dist_shore_km'].min().astype(np.float32),
            'shore_max':     g['dist_shore_km'].max().astype(np.float32),
            'depth_mean':    g['depth_m'].mean().astype(np.float32),
            'depth_std':     g['depth_m'].std().astype(np.float32),
            'terr_frac':     g['_terr'].mean().astype(np.float32),
            'rssi_mean':     g['rssi'].mean().astype(np.float32),
            'rssi_std':      g['rssi'].std().astype(np.float32),
            'ais_class_b_frac': g['_clsb'].mean().astype(np.float32),
            'msg18_frac':    g['_msg18'].mean().astype(np.float32),
            'ais_len_mean':  g['_ais_len'].mean().astype(np.float32),
            'draught_mean':  g['draught'].mean().astype(np.float32),
            'draught_std':   g['draught'].std().astype(np.float32),
            'is_night_frac': g['is_night'].mean().astype(np.float32),
            'wind_mean':     g['wind_speed'].mean().astype(np.float32),
            'wave_mean':     g['wave_height'].mean().astype(np.float32),
            'cur_spd_mean':  g['current_speed'].mean().astype(np.float32),
            'total_dist_km': tot_km.astype(np.float32),
            'net_disp_km':   net_km.astype(np.float32),
            'straightness':  (net_km / np.maximum(tot_km, 0.01)).astype(np.float32),
        }, index=first_lat.index)
        kin.index.name = 'ship_id'
        kin.replace([np.inf, -np.inf], np.nan).astype(np.float32).to_parquet(kin_p)

    if not os.path.exists(rules_p):
        ports = pd.read_csv(os.path.join(DATA, 'ports.csv'))
        cos_l = np.cos(np.radians(p['lat'].mean()))
        port_xy = np.column_stack([ports['lat'].values * 111.32, ports['lon'].values * 111.32 * cos_l])
        ping_xy = np.column_stack([p['lat'].values * 111.32, p['lon'].values * 111.32 * cos_l])
        p_dist, _ = cKDTree(port_xy).query(ping_xy, k=1)
        p['_pdist'] = p_dist.astype(np.float32)

        zones = pd.read_csv(os.path.join(DATA, 'protected_zones.csv')).sort_values(['zone_id', 'vertex'])
        lat_v = p['lat'].values
        lon_v = p['lon'].values
        in_mpa = np.zeros(len(p), dtype=bool)
        for _, zdf in zones.groupby('zone_id', sort=False):
            py, px = zdf['lat'].values, zdf['lon'].values
            cand = (lat_v >= py.min()) & (lat_v <= py.max()) & (lon_v >= px.min()) & (lon_v <= px.max())
            if not cand.any():
                continue
            cy, cx = lat_v[cand], lon_v[cand]
            inside = np.zeros(len(cy), dtype=bool)
            n_v = len(py)
            j = n_v - 1
            for i in range(n_v):
                yi, xi = py[i], px[i]
                yj, xj = py[j], px[j]
                cond = ((yi > cy) != (yj > cy)) & (cx < (xj - xi) * (cy - yi) / ((yj - yi) + 1e-12) + xi)
                inside ^= cond
                j = i
            in_mpa[cand] |= inside
        p['_mpa'] = in_mpa.astype(np.float32)
        p['_mpa_slow'] = (in_mpa & (p['sog'].values < 6.0)).astype(np.float32)

        secs = pd.read_csv(os.path.join(DATA, 'sectors.csv')).reset_index(drop=True)
        sec_ids = secs['sector_id'].values
        s_lat0, s_lat1 = secs['lat_min'].values, secs['lat_max'].values
        s_lon0, s_lon1 = secs['lon_min'].values, secs['lon_max'].values
        ping_sec = np.full(len(p), -1, dtype=np.int16)
        chunk = 500000
        for start in range(0, len(p), chunk):
            end = min(start + chunk, len(p))
            la = lat_v[start:end, None]
            lo = lon_v[start:end, None]
            m = (la >= s_lat0) & (la < s_lat1) & (lo >= s_lon0) & (lo < s_lon1)
            has_s = m.any(axis=1)
            idx_s = np.full(end - start, -1, dtype=np.int16)
            idx_s[has_s] = m[has_s].argmax(axis=1).astype(np.int16)
            ping_sec[start:end] = idx_s

        lic = pd.read_csv(os.path.join(DATA, 'licences.csv'))
        epoch = pd.Timestamp('1970-01-01')
        lic['t0'] = (pd.to_datetime(lic['valid_from']) - epoch).dt.total_seconds().astype(np.int64)
        lic['t1'] = (pd.to_datetime(lic['valid_to']) - epoch).dt.total_seconds().astype(np.int64) + 86399
        sec_map = {sid: i for i, sid in enumerate(sec_ids)}
        lic['s_idx'] = lic['sector_id'].map(sec_map).fillna(-1).astype(np.int16)

        ship_idx = g.size().index
        lic_valid = np.zeros(len(p), dtype=np.float32)
        in_sector = (ping_sec >= 0)
        ship_set = set(ship_idx)
        lic_sub = lic[lic['ship_id'].isin(ship_set) & (lic['s_idx'] >= 0)]
        if len(lic_sub) > 0:
            # Map ship_id -> row slices for fast exact per-ping licence check
            lic_by_ship = {}
            for row in lic_sub[['ship_id', 's_idx', 't0', 't1']].itertuples(index=False):
                lic_by_ship.setdefault(row.ship_id, []).append((row.s_idx, row.t0, row.t1))
            ts_arr = p['ts'].values
            sid_arr = p['ship_id'].values
            # Sorted by ship_id, so contiguous blocks per ship
            changes = np.flatnonzero(sid_arr[1:] != sid_arr[:-1]) + 1
            starts = np.concatenate(([0], changes))
            ends = np.concatenate((changes, [len(sid_arr)]))
            for st, en in zip(starts, ends):
                recs = lic_by_ship.get(sid_arr[st])
                if not recs:
                    continue
                ps = ping_sec[st:en]
                pt = ts_arr[st:en]
                ok = np.zeros(en - st, dtype=bool)
                for si_l, t0_l, t1_l in recs:
                    ok |= (ps == si_l) & (pt >= t0_l) & (pt <= t1_l)
                lic_valid[st:en] = ok.astype(np.float32)
        p['_in_sec'] = in_sector.astype(np.float32)
        p['_lic_ok'] = lic_valid

        lic_gear_piv = lic.assign(val=1.0).pivot_table(index='ship_id', columns='gear', values='val', aggfunc='max', fill_value=0.0)
        lic_gear_piv = lic_gear_piv.add_prefix('lic_gear_').reindex(ship_idx).fillna(0.0).astype(np.float32)
        lic_cnt = lic.groupby('ship_id')['sector_id'].nunique().reindex(ship_idx).fillna(0.0).astype(np.float32)

        rules = pd.DataFrame({
            'port_dist_min':  g['_pdist'].min().astype(np.float32),
            'port_dist_mean': g['_pdist'].mean().astype(np.float32),
            'mpa_frac':       g['_mpa'].mean().astype(np.float32),
            'mpa_slow_frac':  g['_mpa_slow'].mean().astype(np.float32),
            'in_sector_frac': g['_in_sec'].mean().astype(np.float32),
            'lic_valid_frac': g['_lic_ok'].mean().astype(np.float32),
            'lic_n_sectors':  lic_cnt,
            'lic_has_any':    (lic_cnt > 0).astype(np.float32),
        }, index=ship_idx).join(lic_gear_piv)
        rules.index.name = 'ship_id'
        rules.replace([np.inf, -np.inf], np.nan).astype(np.float32).to_parquet(rules_p)

    if not os.path.exists(dec_p):
        ship_idx = g.size().index
        h_miss = ((p['heading'] == 511) | p['heading'].isna()).values
        p['_h_miss'] = h_miss.astype(np.float32)
        p['_h_diff'] = np.where(~h_miss, ang_diff(p['heading'].values, p['cog'].values), np.nan).astype(np.float32)
        p['_r_miss'] = ((p['rot'] == -128) | p['rot'].isna()).values.astype(np.float32)

        cog_rad2 = np.radians(p['cog'].values) * 2.0
        p['_c2'] = np.cos(cog_rad2).astype(np.float32)
        p['_s2'] = np.sin(cog_rad2).astype(np.float32)

        drift_al = np.cos(np.radians(p['cog'].values - p['current_dir'].values))
        p['_drift_al'] = np.where(p['sog'].values < 3.5, drift_al, np.nan).astype(np.float32)

        imp_sog = np.where(same & (p['_dt_hr'].values > 0.01), (p['_dkm'].values / np.maximum(p['_dt_hr'].values, 0.01)) / 1.852, 0.0)
        p['_jump_km'] = np.where(same & (imp_sog > 45.0), p['_dkm'].values, 0.0).astype(np.float32)
        p['_jump_30'] = (same & (p['_dkm'].values > 30.0) & (p['_dt_hr'].values < 0.5)).astype(np.float32)

        n_per = g['ts'].transform('size')
        pos_in = g.cumcount()
        p['_dr_h1'] = np.where(pos_in < (n_per / 2.0), p['draught'].values, np.nan).astype(np.float32)
        p['_dr_h2'] = np.where(pos_in >= (n_per / 2.0), p['draught'].values, np.nan).astype(np.float32)

        rh_df = pd.read_csv(os.path.join(DATA, 'registry_history.csv'))
        rh_cnt = rh_df.groupby('ship_id').size().reindex(ship_idx).fillna(0.0).astype(np.float32)

        c2m = g['_c2'].mean().values
        s2m = g['_s2'].mean().values
        dec = pd.DataFrame({
            'draught_shift_h2_h1':   (g['_dr_h2'].mean() - g['_dr_h1'].mean()).astype(np.float32),
            'reg_n_changes':         rh_cnt,
            'survey_axis_R':         np.hypot(c2m, s2m).astype(np.float32),
            'heading_missing_frac':  g['_h_miss'].mean().astype(np.float32),
            'heading_cog_diff_mean': g['_h_diff'].mean().astype(np.float32),
            'rot_missing_frac':      g['_r_miss'].mean().astype(np.float32),
            'ais_len_std':           g['_ais_len'].std().astype(np.float32),
            'firmware_nunique':      g['firmware'].nunique().astype(np.float32),
            'dest_nunique':          g['destination'].nunique().astype(np.float32),
            'gps_jump_max_km':       g['_jump_km'].max().astype(np.float32),
            'gps_jump_cnt_30km':     g['_jump_30'].sum().astype(np.float32),
            'cur_drift_align':       g['_drift_al'].mean().astype(np.float32),
        }, index=ship_idx)
        dec.index.name = 'ship_id'
        dec.replace([np.inf, -np.inf], np.nan).astype(np.float32).to_parquet(dec_p)

    del p; gc.collect()
    print(f"[CacheGen] {split_name} base/rules/decept ready in {time.time()-t0:.1f}s")

def _ensure_pair_extra_caches(parquet_names, cache_tag, kin_names, dec_names):
    rdv_p  = os.path.join(CACHE, f'{cache_tag}_rdv.parquet')
    prdv_p = os.path.join(CACHE, f'{cache_tag}_v2_prdv.parquet')
    swp_p  = os.path.join(CACHE, f'{cache_tag}_v3_swap_pstate.parquet')
    if os.path.exists(rdv_p) and os.path.exists(prdv_p) and os.path.exists(swp_p):
        return

    t0 = time.time()
    frames = []
    for fn in parquet_names:
        fp = os.path.join(DATA, fn)
        if os.path.exists(fp):
            df_p = pd.read_parquet(fp, columns=['ship_id', 'ts', 'lat', 'lon', 'sog'])
            df_p['tbin'] = (df_p['ts'] // 600).astype(np.int32)
            frames.append(df_p.groupby(['tbin', 'ship_id'], sort=False).agg(
                lat=('lat', 'mean'), lon=('lon', 'mean'), sog=('sog', 'mean')
            ).reset_index())
            del df_p; gc.collect()
    b = pd.concat(frames, ignore_index=True)
    del frames; gc.collect()

    ship_ids  = b['ship_id'].unique()
    id_to_idx = {sid: i for i, sid in enumerate(ship_ids)}
    b['sidx'] = b['ship_id'].map(id_to_idx).astype(np.int32)
    N = len(ship_ids)

    kin_parts = [pd.read_parquet(os.path.join(CACHE, kf), columns=['nav_2_frac', 'ais_len_mean', 'slow_frac']) for kf in kin_names if os.path.exists(os.path.join(CACHE, kf))]
    dec_parts = [pd.read_parquet(os.path.join(CACHE, df_), columns=['cur_drift_align', 'gps_jump_cnt_30km']) for df_ in dec_names if os.path.exists(os.path.join(CACHE, df_))]
    kin_all = pd.concat(kin_parts).reindex(ship_ids).fillna(0.0) if kin_parts else pd.DataFrame(0.0, index=ship_ids, columns=['nav_2_frac', 'ais_len_mean', 'slow_frac'])
    dec_all = pd.concat(dec_parts).reindex(ship_ids).fillna(0.0) if dec_parts else pd.DataFrame(0.0, index=ship_ids, columns=['cur_drift_align', 'gps_jump_cnt_30km'])

    nuc_arr  = kin_all['nav_2_frac'].values.astype(np.float32)
    drf_arr  = np.maximum(dec_all['cur_drift_align'].values, 0.0) * kin_all['slow_frac'].values
    alen_arr = kin_all['ais_len_mean'].values.astype(np.float32)

    cos_lat = np.cos(np.radians(b['lat'].mean()))
    b['x_km'] = (b['lon'] * 111.32 * cos_lat).astype(np.float32)
    b['y_km'] = (b['lat'] * 111.32).astype(np.float32)

    rdv_cnt  = np.zeros(N, dtype=np.float32)
    rdv_slow = np.zeros(N, dtype=np.float32)
    p_max_nuc = np.zeros(N, dtype=np.float32)
    p_max_drf = np.zeros(N, dtype=np.float32)
    swap_cnt  = np.zeros(N, dtype=np.float32)

    for _, grp in b.groupby('tbin', sort=False):
        if len(grp) < 2:
            continue
        coords = grp[['x_km', 'y_km']].values
        sidxs  = grp['sidx'].values
        sogs   = grp['sog'].values
        for i, j in cKDTree(coords).query_pairs(r=2.0):
            si, sj = int(sidxs[i]), int(sidxs[j])
            d = float(np.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1]))
            is_sl = 1.0 if (sogs[i] < 2.5 and sogs[j] < 2.5) else 0.0
            rdv_cnt[si]  += 1.0; rdv_cnt[sj]  += 1.0
            rdv_slow[si] += is_sl; rdv_slow[sj] += is_sl
            if nuc_arr[sj] > p_max_nuc[si]: p_max_nuc[si] = nuc_arr[sj]
            if nuc_arr[si] > p_max_nuc[sj]: p_max_nuc[sj] = nuc_arr[si]
            if drf_arr[sj] > p_max_drf[si]: p_max_drf[si] = drf_arr[sj]
            if drf_arr[si] > p_max_drf[sj]: p_max_drf[sj] = drf_arr[si]
            if d <= 0.8 and abs(alen_arr[si] - alen_arr[sj]) > 2.0:
                swap_cnt[si] += 1.0; swap_cnt[sj] += 1.0

    pd.DataFrame({'rdv_cnt_2km': rdv_cnt, 'rdv_slow_cnt': rdv_slow}, index=ship_ids).rename_axis('ship_id').to_parquet(rdv_p)
    pd.DataFrame({'partner_max_nuc': p_max_nuc, 'partner_max_drf': p_max_drf}, index=ship_ids).rename_axis('ship_id').to_parquet(prdv_p)
    pd.DataFrame({'swap_pair_cnt': swap_cnt}, index=ship_ids).rename_axis('ship_id').to_parquet(swp_p)
    del b; gc.collect()
    print(f"[CacheGen] {cache_tag} rdv/prdv/swap ready in {time.time()-t0:.1f}s")

_ensure_split_caches('train')
_ensure_split_caches('test')
_ensure_split_caches('unlabelled')
_ensure_pair_extra_caches(['train_pings.parquet'], 'train', ['train_kin.parquet'], ['train_v3_decept.parquet'])
_ensure_pair_extra_caches(['test_pings.parquet', 'unlabelled_pings.parquet'], 'bob', ['test_kin.parquet', 'unlabelled_kin.parquet'], ['test_v3_decept.parquet', 'unlabelled_v3_decept.parquet'])

dkin_tr = extract_v6_deep_kin('train')
dkin_te = extract_v6_deep_kin('test')
has_un  = os.path.exists(os.path.join(DATA, 'unlabelled_pings.parquet')) and os.path.exists(os.path.join(CACHE, 'unlabelled_kin.parquet'))
dkin_un = extract_v6_deep_kin('unlabelled') if has_un else None

pg_tr  = extract_v6_pair_graph('Arabian Sea', ['train_pings.parquet'], 'train')
pg_bob = extract_v6_pair_graph('Bay of Bengal', ['test_pings.parquet', 'unlabelled_pings.parquet'], 'bob')

# ==============================================================================
# 3. ASSEMBLE FULL DOMAIN-INVARIANT FEATURE MATRICES + STRICT COLUMN ALIGNMENT
# ==============================================================================
def load_opt(fname, ref_index, fallback_cols=None):
    fp = os.path.join(CACHE, fname)
    if os.path.exists(fp):
        return pd.read_parquet(fp).reindex(ref_index)
    if fallback_cols is not None:
        return pd.DataFrame(index=ref_index, columns=fallback_cols, dtype=np.float32)
    return pd.DataFrame(index=ref_index)

X_tr_kin = pd.read_parquet(os.path.join(CACHE, 'train_kin.parquet'))
X_te_kin = pd.read_parquet(os.path.join(CACHE, 'test_kin.parquet'))
X_un_kin = pd.read_parquet(os.path.join(CACHE, 'unlabelled_kin.parquet')) if has_un else None
geo_tr   = pd.read_parquet(os.path.join(CACHE, 'train_geo.parquet'))

# Domain-invariant Port-Call Time-at-Sea & Registry History Field Counts
pc = pd.read_csv(os.path.join(DATA, 'port_calls.csv'), parse_dates=['arrival', 'departure'])
pc = pc.sort_values(['ship_id', 'arrival'])
pc['stay_hr'] = (pc['departure'] - pc['arrival']).dt.total_seconds() / 3600.0
pc['sea_hr']  = (pc['arrival'] - pc.groupby('ship_id')['departure'].shift(1)).dt.total_seconds() / 3600.0
pc_feats = pc.groupby('ship_id').agg(
    pc_calls=('port_id', 'size'),
    pc_n_ports=('port_id', 'nunique'),
    stay_hr_mean=('stay_hr', 'mean'),
    stay_hr_max=('stay_hr', 'max'),
    sea_hr_mean=('sea_hr', 'mean'),
    sea_hr_max=('sea_hr', 'max'),
    sea_hr_std=('sea_hr', 'std'),
).astype(np.float32)

rh       = pd.read_csv(os.path.join(DATA, 'registry_history.csv'))
rh_pivot = rh.groupby(['ship_id', 'field']).size().unstack(fill_value=0).add_prefix('rh_field_').astype(np.float32)

vessels_i   = pd.read_csv(os.path.join(DATA, 'vessels.csv')).set_index('ship_id')
owner_fleet = vessels_i['owner_id'].value_counts()
labels_df   = pd.read_csv(os.path.join(DATA, 'train_labels.csv')).set_index('ship_id')

pg_num_cols = ['pg_best_cnt', 'pg_min_dist', 'pg_rel_sog', 'pg_rel_cog', 'pg_slow_bins', 'pg_tow_bins']

def build_frame(kin, rdv_f, rules_f, prdv_f, dec_f, swp_f, dkin, pg, rules_cols=None, dec_cols=None):
    idx = kin.index
    df  = kin.copy()
    for part in [
        load_opt(rdv_f, idx),
        load_opt(rules_f, idx, rules_cols),
        load_opt(prdv_f, idx),
        load_opt(dec_f, idx, dec_cols),
        load_opt(swp_f, idx),
        dkin.reindex(idx),
        pg[pg_num_cols].reindex(idx),
        pc_feats.reindex(idx),
        rh_pivot.reindex(idx).fillna(0.0),
    ]:
        new_c = [c for c in part.columns if c not in df.columns]
        if new_c:
            df = df.join(part[new_c], how='left')

    df['owner_fleet_size'] = vessels_i['owner_id'].map(owner_fleet).reindex(idx).fillna(1).astype(np.float32)
    for col in ['vessel_type', 'flag', 'length_m', 'gross_tonnage', 'year_built', 'has_imo']:
        df[f'v_{col}'] = vessels_i[col].reindex(idx)

    # High-signal domain interactions
    df['len_mismatch']       = np.abs(df['ais_len_mean'] - df['v_length_m'])
    df['len_mismatch_ratio'] = df['len_mismatch'] / np.maximum(df['v_length_m'], 1.0)
    df['sog_iqr']            = df['sog_q90'] - df['sog_q10']
    df['sog_cv']             = df['sog_std'] / np.maximum(df['sog_mean'], 0.2)
    if 'swap_pair_cnt' in df.columns:
        df['has_swap_pair']  = (df['swap_pair_cnt'] > 0).astype(np.float32)
    if 'rdv_slow_cnt' in df.columns and 'rdv_cnt_2km' in df.columns:
        df['rdv_slow_ratio'] = df['rdv_slow_cnt'] / np.maximum(df['rdv_cnt_2km'], 1.0)
    if 'partner_max_nuc' in df.columns and 'partner_max_drf' in df.columns:
        df['rescue_signal']  = (df['rdv_cnt_2km'] > 0).astype(np.float32) * (df['partner_max_nuc'] + df['partner_max_drf'])
    if 'draught_shift_h2_h1' in df.columns:
        df['draught_abs_shift'] = np.abs(df['draught_shift_h2_h1'])
    if 'fish_spd_frac' in df.columns and 'nav_7_frac' in df.columns:
        df['fish_activity']  = df['fish_spd_frac'] + df['nav_7_frac']
        if 'lic_valid_frac' in df.columns:
            df['unlic_fish_score'] = df['fish_activity'] * (1.0 - df['lic_valid_frac'])
        if 'mpa_frac' in df.columns:
            df['mpa_fish_score']   = df['fish_activity'] * df['mpa_frac']
    if 'reg_n_changes' in df.columns:
        df['sanctions_score'] = df['reg_n_changes'] * (1.5 - df['v_has_imo'].fillna(1.0))
    if 'survey_axis_R' in df.columns and 'straightness' in df.columns:
        df['survey_vs_straight'] = df['survey_axis_R'] - df['straightness']
    if 'dt_hr_max' in df.columns and 'shore_mean' in df.columns:
        df['dark_offshore_score'] = df['dt_hr_max'] * np.log1p(np.maximum(df['shore_mean'], 0.0))
    if 'slow_frac' in df.columns and 'port_dist_min' in df.columns:
        df['anchor_port_ratio']   = df['slow_frac'] / np.maximum(df['port_dist_min'], 0.5)
    return df

rules_cols = pd.read_parquet(os.path.join(CACHE, 'test_v2_rules.parquet')).columns if os.path.exists(os.path.join(CACHE, 'test_v2_rules.parquet')) else None
dec_cols   = pd.read_parquet(os.path.join(CACHE, 'test_v3_decept.parquet')).columns if os.path.exists(os.path.join(CACHE, 'test_v3_decept.parquet')) else None

X_tr = build_frame(X_tr_kin, 'train_rdv.parquet', 'train_v2_rules.parquet', 'train_v2_prdv.parquet', 'train_v3_decept.parquet', 'train_v3_swap_pstate.parquet', dkin_tr, pg_tr)
X_te = build_frame(X_te_kin, 'bob_rdv.parquet',   'test_v2_rules.parquet',  'bob_v2_prdv.parquet',   'test_v3_decept.parquet',  'bob_v3_swap_pstate.parquet',   dkin_te, pg_bob)
X_un = build_frame(X_un_kin, 'bob_rdv.parquet',   'unlabelled_v2_rules.parquet', 'bob_v2_prdv.parquet', 'unlabelled_v3_decept.parquet', 'bob_v3_swap_pstate.parquet', dkin_un, pg_bob, rules_cols, dec_cols) if has_un else None

# FIX 1: Strictly align Test and Unlabelled columns to Train columns
common_cols = list(X_tr.columns)
X_te = X_te.reindex(columns=common_cols)
if X_un is not None:
    X_un = X_un.reindex(columns=common_cols)

cat_cols = ['v_vessel_type', 'v_flag']
dfs_all  = [X_tr, X_te] + ([X_un] if X_un is not None else [])
for c in cat_cols:
    cats = pd.Index([])
    for d in dfs_all:
        cats = cats.union(pd.Index(d[c].dropna().unique()))
    for d in dfs_all:
        d[c] = pd.Categorical(d[c], categories=cats)

num_cols = [c for c in X_tr.columns if c not in cat_cols]
for d in dfs_all:
    d[num_cols] = d[num_cols].replace([np.inf, -np.inf], np.nan).astype(np.float32)

print(f"\nStage-1 Matrix: Train {X_tr.shape} | Test {X_te.shape}" + (f" | Unlabelled {X_un.shape}" if X_un is not None else ""))

# ==============================================================================
# 4. LEAK-FREE PAIR-SYNCED SPATIAL GROUPKFOLD
# ==============================================================================
classes = sorted(labels_df['label'].unique())
n_cls   = len(classes)
y = labels_df['label'].reindex(X_tr.index).map({c: i for i, c in enumerate(classes)}).values

geo_tr_aligned = geo_tr.set_index('ship_id').reindex(X_tr.index)
spatial_groups = KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(geo_tr_aligned[['lat', 'lon']].values)
sid_to_row     = {sid: i for i, sid in enumerate(X_tr.index)}
tr_partners    = pg_tr['best_partner_id'].reindex(X_tr.index).fillna('NONE').values
for _ in range(2):
    for i, pid in enumerate(tr_partners):
        if pid in sid_to_row:
            j = sid_to_row[pid]
            g_min = min(spatial_groups[i], spatial_groups[j])
            spatial_groups[i] = g_min; spatial_groups[j] = g_min

gkf    = GroupKFold(n_splits=5)
counts = np.bincount(y, minlength=n_cls)
cls_w  = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)

# ==============================================================================
# 5. STAGE 1: NOISE FILTER + OOF & BAY-OF-BENGAL PROBABILITIES
# ==============================================================================
def run_lgb_multi(Xtr, ytr, wvec, Xte, Xun=None, seed=42, leaves=63, lr=0.03, rounds=2500, es=80):
    oof = np.zeros((len(Xtr), n_cls), dtype=np.float64)
    pt  = np.zeros((len(Xte), n_cls), dtype=np.float64)
    pu  = np.zeros((len(Xun), n_cls), dtype=np.float64) if Xun is not None else None
    P = dict(objective='multiclass', num_class=n_cls, learning_rate=lr, num_leaves=leaves,
             min_child_samples=30, feature_fraction=0.65, bagging_fraction=0.80, bagging_freq=1,
             lambda_l1=0.8, lambda_l2=4.0, verbose=-1, n_jobs=-1, seed=seed)
    for fold, (tr_i, va_i) in enumerate(gkf.split(Xtr, ytr, groups=spatial_groups)):
        m = lgb.train(P, lgb.Dataset(Xtr.iloc[tr_i], ytr[tr_i], weight=wvec[tr_i]), rounds,
                      valid_sets=[lgb.Dataset(Xtr.iloc[va_i], ytr[va_i])],
                      callbacks=[lgb.early_stopping(es, verbose=False)])
        oof[va_i] = m.predict(Xtr.iloc[va_i], num_iteration=m.best_iteration)
        pt       += m.predict(Xte, num_iteration=m.best_iteration) / 5.0
        if Xun is not None:
            pu   += m.predict(Xun, num_iteration=m.best_iteration) / 5.0
    return oof, pt, pu

oof_p1, _, _ = run_lgb_multi(X_tr, y, cls_w[y], X_te, seed=42, leaves=31, lr=0.07, rounds=700, es=40)
clean_w = np.where((oof_p1.argmax(1) != y) & (oof_p1.max(1) > 0.88), 0.15, 1.0).astype(np.float32)
w_final = cls_w[y] * clean_w
print(f"[Noise Filter] Downweighted {(clean_w < 1.0).sum()} / {len(y)} likely noisy rows.")

s1_oof, s1_pt, s1_pu = run_lgb_multi(X_tr, y, w_final, X_te, Xun=X_un, seed=2026, leaves=63, lr=0.03, rounds=2500, es=80)
print(f"[Stage-1 LGB] Spatial-CV Macro-F1: {f1_score(y, s1_oof.argmax(1), average='macro'):.5f}")

# ==============================================================================
# 6. STAGE 2: LEAK-FREE PARTNER GRAPH PROPAGATION + GEAR-MISMATCH CHECK
# ==============================================================================
tr_prob_df = pd.DataFrame(s1_oof, index=X_tr.index, columns=[f'p1_{c}' for c in classes]).astype(np.float32)
bob_parts  = [pd.DataFrame(s1_pt, index=X_te.index, columns=[f'p1_{c}' for c in classes])]
if s1_pu is not None:
    bob_parts.append(pd.DataFrame(s1_pu, index=X_un.index, columns=[f'p1_{c}' for c in classes]))
bob_prob_df = pd.concat(bob_parts, axis=0).astype(np.float32)

key_partner_classes = [
    'fuel_transfer', 'catch_transshipment', 'rescue_assist', 'identity_swap',
    'drifting_breakdown', 'rendezvous_wait', 'sanctions_tanker', 'trawling', 'longlining', 'purse_seining'
]
kp_cols = [f'p1_{c}' for c in key_partner_classes if f'p1_{c}' in tr_prob_df.columns]

def add_stage2_features(X_base, self_probs_df, partner_ids, sea_probs_df):
    df = X_base.copy()
    p_lookup = sea_probs_df[kp_cols].reindex(partner_ids).fillna(0.0).values
    for idx_k, col_k in enumerate(kp_cols):
        df[f'partner_{col_k}'] = p_lookup[:, idx_k].astype(np.float32)

    p_len = vessels_i['length_m'].reindex(partner_ids).values
    df['partner_len_m']    = pd.Series(p_len, index=df.index).astype(np.float32)
    df['partner_len_diff'] = np.abs(df['v_length_m'] - df['partner_len_m']).astype(np.float32)

    # Gear-Mismatch Licence Score (unlicensed_fishing)
    gear_cols = [c for c in df.columns if c.startswith('lic_gear_')]
    trawl_g   = [c for c in gear_cols if 'trawl' in c.lower()]
    long_g    = [c for c in gear_cols if 'long' in c.lower()]
    purse_g   = [c for c in gear_cols if 'purse' in c.lower() or 'seine' in c.lower()]

    has_trawl = df[trawl_g].max(axis=1).fillna(0.0) if trawl_g else 0.0
    has_long  = df[long_g].max(axis=1).fillna(0.0)  if long_g  else 0.0
    has_purse = df[purse_g].max(axis=1).fillna(0.0) if purse_g else 0.0

    df['gear_mismatch_score'] = (
        self_probs_df['p1_trawling']      * (1.0 - has_trawl) +
        self_probs_df['p1_longlining']    * (1.0 - has_long) +
        self_probs_df['p1_purse_seining'] * (1.0 - has_purse)
    ).astype(np.float32)
    # FIX 3: Removed joint_* self-prob products to prevent Stage-2 CV/LB stacking leakage
    return df

X_tr_s2 = add_stage2_features(X_tr, tr_prob_df, pg_tr['best_partner_id'].reindex(X_tr.index).fillna('NONE').values, tr_prob_df)
X_te_s2 = add_stage2_features(X_te, bob_prob_df.loc[X_te.index], pg_bob['best_partner_id'].reindex(X_te.index).fillna('NONE').values, bob_prob_df)
del X_un, X_un_kin, dkin_un; gc.collect()
print(f"Stage-2 Graph Matrix: Train {X_tr_s2.shape} | Test {X_te_s2.shape}")

# ==============================================================================
# 7. STAGE 2 5-MODEL DIVERSE ENSEMBLE (LGB + CB GPU + XGB GPU + RF + ET)
# ==============================================================================
# 7A. LightGBM (2 depths/seeds)
s2_l1, pt_l1, _ = run_lgb_multi(X_tr_s2, y, w_final, X_te_s2, seed=2026, leaves=63, lr=0.025, rounds=3000, es=80)
s2_l2, pt_l2, _ = run_lgb_multi(X_tr_s2, y, w_final, X_te_s2, seed=777,  leaves=31, lr=0.030, rounds=3000, es=80)
s2_lgb, pt_lgb  = 0.5 * s2_l1 + 0.5 * s2_l2, 0.5 * pt_l1 + 0.5 * pt_l2
print(f"[1. Stage-2 LGB]   Spatial-CV Macro-F1: {f1_score(y, s2_lgb.argmax(1), average='macro'):.5f}")

# 7B. CatBoost (RTX 4050 GPU with CPU fallback)
X_tr_cb, X_te_cb = X_tr_s2.copy(), X_te_s2.copy()
for c in cat_cols:
    X_tr_cb[c] = X_tr_cb[c].astype(str).fillna('MISSING')
    X_te_cb[c] = X_te_cb[c].astype(str).fillna('MISSING')

s2_cb = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_cb = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_cb, y, groups=spatial_groups)):
    try:
        cb = CatBoostClassifier(iterations=3000, learning_rate=0.045, depth=6, loss_function='MultiClass',
                                task_type='GPU', random_seed=100 + fold, verbose=False)
        cb.fit(X_tr_cb.iloc[tr_i], y[tr_i], sample_weight=w_final[tr_i], cat_features=cat_cols,
               eval_set=(X_tr_cb.iloc[va_i], y[va_i]), early_stopping_rounds=100, verbose=False)
    except Exception:
        cb = CatBoostClassifier(iterations=1500, learning_rate=0.06, depth=6, loss_function='MultiClass',
                                task_type='CPU', thread_count=-1, random_seed=100 + fold, verbose=False)
        cb.fit(X_tr_cb.iloc[tr_i], y[tr_i], sample_weight=w_final[tr_i], cat_features=cat_cols,
               eval_set=(X_tr_cb.iloc[va_i], y[va_i]), early_stopping_rounds=70, verbose=False)
    s2_cb[va_i] = cb.predict_proba(X_tr_cb.iloc[va_i])
    pt_cb      += cb.predict_proba(X_te_cb) / 5.0
print(f"[2. Stage-2 CB]    Spatial-CV Macro-F1: {f1_score(y, s2_cb.argmax(1), average='macro'):.5f}")

# 7C. XGBoost (RTX 4050 GPU with CPU fallback)
s2_xgb = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_xgb = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_s2, y, groups=spatial_groups)):
    xgb_p = dict(n_estimators=2500, learning_rate=0.03, max_depth=6, min_child_weight=8,
                 subsample=0.80, colsample_bytree=0.65, reg_alpha=0.8, reg_lambda=4.0,
                 tree_method='hist', enable_categorical=True, eval_metric='mlogloss',
                 early_stopping_rounds=80, random_state=300 + fold, n_jobs=-1)
    try:
        xm = xgb.XGBClassifier(**xgb_p, device='cuda')
        xm.fit(X_tr_s2.iloc[tr_i], y[tr_i], sample_weight=w_final[tr_i],
               eval_set=[(X_tr_s2.iloc[va_i], y[va_i])], verbose=False)
    except Exception:
        xm = xgb.XGBClassifier(**xgb_p, device='cpu')
        xm.fit(X_tr_s2.iloc[tr_i], y[tr_i], sample_weight=w_final[tr_i],
               eval_set=[(X_tr_s2.iloc[va_i], y[va_i])], verbose=False)
    s2_xgb[va_i] = xm.predict_proba(X_tr_s2.iloc[va_i])
    pt_xgb      += xm.predict_proba(X_te_s2) / 5.0
print(f"[3. Stage-2 XGB]   Spatial-CV Macro-F1: {f1_score(y, s2_xgb.argmax(1), average='macro'):.5f}")

# 7D. Bagging Diversity (RandomForest + ExtraTrees)
X_tr_rf, X_te_rf = X_tr_s2.copy(), X_te_s2.copy()
for c in cat_cols:
    X_tr_rf[c] = X_tr_rf[c].cat.codes
    X_te_rf[c] = X_te_rf[c].cat.codes
X_tr_rf = X_tr_rf.fillna(-999.0).values
X_te_rf = X_te_rf.fillna(-999.0).values

s2_bag = np.zeros((len(X_tr_s2), n_cls), dtype=np.float64)
pt_bag = np.zeros((len(X_te_s2), n_cls), dtype=np.float64)
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_rf, y, groups=spatial_groups)):
    rf = RandomForestClassifier(n_estimators=350, min_samples_leaf=8, max_features='sqrt',
                                class_weight='balanced_subsample', n_jobs=-1, random_state=42 + fold)
    et = ExtraTreesClassifier(n_estimators=350, min_samples_leaf=8, max_features='sqrt',
                              class_weight='balanced_subsample', n_jobs=-1, random_state=42 + fold)
    rf.fit(X_tr_rf[tr_i], y[tr_i], sample_weight=clean_w[tr_i])
    et.fit(X_tr_rf[tr_i], y[tr_i], sample_weight=clean_w[tr_i])
    s2_bag[va_i] = 0.5 * rf.predict_proba(X_tr_rf[va_i]) + 0.5 * et.predict_proba(X_tr_rf[va_i])
    pt_bag      += (0.5 * rf.predict_proba(X_te_rf) + 0.5 * et.predict_proba(X_te_rf)) / 5.0
print(f"[4. Stage-2 RF+ET] Spatial-CV Macro-F1: {f1_score(y, s2_bag.argmax(1), average='macro'):.5f}")

# ==============================================================================
# 8. OOF-VERIFIED WEIGHT SEARCH + v5 ANCHOR + NESTED MACRO-F1 CALIBRATION
# ==============================================================================
# FIX 2: Dynamic OOF-verified ensemble weights instead of hardcoded 0.14 on RF+ET
best_w, best_raw = (0.40, 0.35, 0.20, 0.05), -1.0
for w_bag in [0.00, 0.05, 0.10, 0.15]:
    rem = 1.0 - w_bag
    for w_lgb in [0.35, 0.45, 0.55]:
        for w_cb in [0.25, 0.35, 0.45]:
            w_xgb = round(1.0 - w_lgb - w_cb, 4)
            if w_xgb < 0.05 or w_xgb > 0.35:
                continue
            w = (w_lgb * rem, w_cb * rem, w_xgb * rem, w_bag)
            blend = w[0]*s2_lgb + w[1]*s2_cb + w[2]*s2_xgb + w[3]*s2_bag
            sc = f1_score(y, blend.argmax(1), average='macro')
            if sc > best_raw:
                best_raw, best_w = sc, w

print(f"\n[Optimal Weights]  LGB={best_w[0]:.2f}, CB={best_w[1]:.2f}, XGB={best_w[2]:.2f}, RF+ET={best_w[3]:.2f}")
oof_v6 = best_w[0]*s2_lgb + best_w[1]*s2_cb + best_w[2]*s2_xgb + best_w[3]*s2_bag
pt_v6  = best_w[0]*pt_lgb + best_w[1]*pt_cb + best_w[2]*pt_xgb + best_w[3]*pt_bag
raw_v6 = best_raw
print(f"[v6 5-Model Raw]   Spatial-CV Macro-F1: {raw_v6:.5f}")

# Anchor with saved v5 (0.3751) if present so CV strictly improves
v5_npz = os.path.join(CACHE, 'v5_oof_pt.npz')
if os.path.exists(v5_npz):
    v5_d = np.load(v5_npz)
    oof_v5, pt_v5 = v5_d['oof'], v5_d['pt']
    best_a, best_f1 = 1.0, raw_v6
    for a in np.linspace(0.5, 1.0, 11):
        sc = f1_score(y, (a * oof_v6 + (1 - a) * oof_v5).argmax(1), average='macro')
        if sc > best_f1:
            best_f1 = sc; best_a = a
    print(f"[v6 + v5 Anchor]   alpha_v6={best_a:.2f} | Spatial-CV Macro-F1: {best_f1:.5f}")
    oof_ens = best_a * oof_v6 + (1 - best_a) * oof_v5
    pt_ens  = best_a * pt_v6  + (1 - best_a) * pt_v5
else:
    oof_ens, pt_ens = oof_v6, pt_v6

def fit_class_mults(probs, y_true):
    mults   = np.ones(probs.shape[1], dtype=np.float64)
    best_f1 = f1_score(y_true, probs.argmax(1), average='macro')
    grid    = np.linspace(0.55, 1.85, 27)
    for _ in range(2):
        for c in range(probs.shape[1]):
            best_m = mults[c]
            for m in grid:
                mults[c] = m
                sc = f1_score(y_true, (probs * mults).argmax(1), average='macro')
                if sc > best_f1 + 1e-5:
                    best_f1 = sc; best_m = m
            mults[c] = best_m
    return mults

oof_cal = np.zeros(len(y), dtype=int)
f_mults = []
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tr_s2, y, groups=spatial_groups)):
    fm = fit_class_mults(oof_ens[tr_i], y[tr_i])
    f_mults.append(fm)
    oof_cal[va_i] = (oof_ens[va_i] * fm).argmax(1)

raw_f1 = f1_score(y, oof_ens.argmax(1), average='macro')
cal_f1 = f1_score(y, oof_cal, average='macro')
print(f"[v6 Final Calib]   Spatial-CV Macro-F1: {cal_f1:.5f} (delta {cal_f1 - raw_f1:+.5f})")

use_cal     = cal_f1 > raw_f1
final_mults = np.mean(f_mults, axis=0) if use_cal else np.ones(n_cls)
final_preds = (pt_ens * final_mults).argmax(1)

print("\n=== v6 MASTER PER-CLASS SPATIAL-CV F1 (PASTE THIS BACK!) ===")
print(classification_report(y, oof_cal if use_cal else oof_ens.argmax(1), target_names=classes, digits=4))

# Save probabilities & submission
np.savez(os.path.join(CACHE, 'v6_master_oof_pt.npz'), oof=oof_ens, pt=pt_ens, mults=final_mults)
sub = pd.DataFrame({'id': X_te_s2.index, 'label': np.array(classes)[final_preds]})
assert len(sub) == 15000 and list(sub.columns) == ['id', 'label']
out_path = os.path.join(DATA, 'submission_v6_master.csv')
sub.to_csv(out_path, index=False)
print(f"\nSaved valid submission: {out_path} (Total time: {(time.time()-T_START)/60:.1f} min)")

# Sanity-check class shift vs v5 (0.3751)
v5_csv = os.path.join(DATA, 'submission_v5_surgical.csv')
if os.path.exists(v5_csv):
    v5_sub = pd.read_csv(v5_csv).set_index('id').reindex(X_te_s2.index)
    print(f"Agreement with v5 (0.3751): {(sub.set_index('id')['label'] == v5_sub['label']).mean()*100:.2f}%")
    cmp = pd.DataFrame({'v6_master': sub['label'].value_counts(), 'v5_03751': v5_sub['label'].value_counts()}).fillna(0).astype(int)
    cmp['delta'] = cmp['v6_master'] - cmp['v5_03751']
    print("\nClass Shift (v6_master vs v5_03751):")
    print(cmp.sort_values('delta'))