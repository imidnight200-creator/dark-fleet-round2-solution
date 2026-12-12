r"""
Dark Fleet Round 2 - v18 FINAL GRAND-ENSEMBLE PUSH (ALL 373 FEATURES + RTX 4050 GPU)
Upgrades over v17 (6:50 AM IST -> finishes ~7:25 AM, leaving 2.5+ hrs for final 2 slots!):
  1. v18_Trans373: Multimodal Dilated Conv1D + 2-Layer Transformer + Gated Tabular ResNet on ALL
     373 features + 18-ch AIS sequences, soft-distilled from 0.3911 v16+v17 teacher (~12m GPU)
  2. v18_BoB_CB373: CatBoost 1.2.10 GPU Depth=7 on all 373 features (~10m GPU)
  3. v18_BoB_OvR373: 18-Class Binary OvR Specialists on all 373 features (~3.5m CPU)
  4. 3-Restart Multi-Start Nested Macro-F1 Calibration + Low-DOF Grand Super-Pool
  5. Surgical Pro v5: Locks going_dark (~500-515), unlicensed_fishing (~485-505), tanker_transit
     (<=1965), rendezvous_wait (<=745), sanctions_tanker (>=202 AFTER dim_jump!), mpa_fishing (~315-340)
"""
import os, gc, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import log_loss, classification_report

warnings.filterwarnings('ignore')
T_START = time.time()

DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")
os.makedirs(CACHE, exist_ok=True)

DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = (DEVICE.type == 'cuda')
if USE_AMP:
    torch.backends.cudnn.benchmark = True
print(f"[v18 Final Push Hardware] PyTorch={DEVICE} | GPU={torch.cuda.get_device_name(0) if USE_AMP else 'CPU'}")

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

# ==============================================================================
# 1. FAST LOAD FULL CACHED 373-FEATURE MATRIX (<2 SECONDS!)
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
del X_tr_270, X_te_270, X_un_270, F17_tr, F17_te, F17_un; gc.collect()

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
        cats  = cats.union(pd.Index(s_str.unique()))
    for d in dfs_all:
        s_str = d[c].astype(str).replace({'nan': 'MISSING', 'None': 'MISSING', '<NA>': 'MISSING'})
        d[c]  = pd.Categorical(s_str, categories=cats)
for d in dfs_all:
    d[num_cols] = d[num_cols].replace([np.inf, -np.inf], np.nan).astype(np.float32)

splits = list(GroupKFold(n_splits=5).split(X_tr, y, groups=spatial_groups))
counts = np.bincount(y, minlength=n_cls)
cls_w  = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)
w_base = (cls_w[y] * clean_w * w_dom).astype(np.float32)
print(f"[Loaded 373-Feat Matrix in {time.time()-T_START:.1f}s] Train {X_tr.shape} | Test {X_te.shape}")

# Load prior model caches
v17f = np.load(os.path.join(CACHE, 'v17_master_final_oof_pt.npz'))
v17m = np.load(os.path.join(CACHE, 'v17_models_oof_pt.npz'))
v16f = np.load(os.path.join(CACHE, 'v16_titan_final_oof_pt.npz'))
v16m = np.load(os.path.join(CACHE, 'v16_models_oof_pt.npz'))
v16b = np.load(os.path.join(CACHE, 'v16_ckpt_base_lgb.npz'))
v12m = np.load(os.path.join(CACHE, 'v12_models_oof_pt.npz'))
v11s = np.load(os.path.join(CACHE, 'v11_seq_oof_pt.npz'))
v15a = np.load(os.path.join(CACHE, 'v15a_transformer_oof_pt.npz'))

# ==============================================================================
# 2. FAMILY 1: v18 373-FEAT MULTIMODAL CONV1D + TRANSFORMER (~12 MIN ON RTX 4050!)
# ==============================================================================
ck_tr373 = os.path.join(CACHE, 'v18_ckpt_trans373.npz')
if os.path.exists(ck_tr373):
    d = np.load(ck_tr373)
    oof_tr373, pt_tr373 = d['oof'], d['pt']
    oof_tr373_tab, pt_tr373_tab = d['oof_tab'], d['pt_tab']
    print(f"[1. v18 Trans373 (RESUMED)] Main={fast_macro_f1(y, oof_tr373.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_tr373)):.5f}")
else:
    t0 = time.time()
    seq_tr_d = np.load(os.path.join(CACHE, 'train_v11_seq160_18ch.npz'))
    seq_te_d = np.load(os.path.join(CACHE, 'test_v11_seq160_18ch.npz'))
    X_seq_tr, M_seq_tr = seq_tr_d['X_seq'], seq_tr_d['M_seq']
    X_seq_te, M_seq_te = seq_te_d['X_seq'], seq_te_d['M_seq']

    # Soft-distillation teacher = 50% v16 (0.3911 LB) + 50% v17 Saerens posteriors!
    P_bob_kd = norm_p(0.50 * v16f['P_bob_te'] + 0.50 * v17f['P_bob_te'])
    top1_kd  = P_bob_kd.argmax(1); maxp_kd = P_bob_kd.max(1)
    sel_kd   = []
    for c in range(n_cls):
        ic = np.where(top1_kd == c)[0]
        if len(ic) == 0: sel_kd.append(np.argsort(-P_bob_kd[:, c])[:35])
        else:
            cf = ic[maxp_kd[ic] >= 0.42]
            sel_kd.append(cf[np.argsort(-maxp_kd[cf])[:520]] if len(cf) >= 40 else ic[np.argsort(-maxp_kd[ic])[:min(len(ic), 45)]])
    kd_idx   = np.unique(np.concatenate(sel_kd))
    P_kd_sel = P_bob_kd[kd_idx].astype(np.float32)
    W_kd_sel = np.clip(maxp_kd[kd_idx], 0.35, 0.85).astype(np.float32)

    cat_tr_l, cat_te_l, cat_cards = [], [], []
    for c in cat_cols:
        ctr_ = X_tr[c].cat.codes.to_numpy(dtype=np.int64) + 1
        cte_ = X_te[c].cat.codes.to_numpy(dtype=np.int64) + 1
        cat_tr_l.append(ctr_); cat_te_l.append(cte_); cat_cards.append(int(max(ctr_.max(), cte_.max())) + 1)
    X_cat_tr = np.column_stack(cat_tr_l); X_cat_te = np.column_stack(cat_te_l)
    X_num_tr = X_tr[num_cols].to_numpy(dtype=np.float32)
    X_num_te = X_te[num_cols].to_numpy(dtype=np.float32)

    class MultiScaleConvBlock(nn.Module):
        def __init__(self, in_ch, out_ch, dilations=(1, 2, 4, 8), dropout=0.15):
            super().__init__()
            b_ch = out_ch // len(dilations)
            self.branches = nn.ModuleList([
                nn.Sequential(nn.Conv1d(in_ch, b_ch, 3, padding=d, dilation=d, bias=False), nn.BatchNorm1d(b_ch), nn.GELU())
                for d in dilations
            ])
            self.proj = nn.Sequential(nn.Conv1d(b_ch * len(dilations), out_ch, 1, bias=False), nn.BatchNorm1d(out_ch), nn.Dropout(dropout))
            self.skip = nn.Conv1d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        def forward(self, x):
            return F.gelu(self.proj(torch.cat([b(x) for b in self.branches], dim=1)) + self.skip(x))

    class AttentiveStatsPool(nn.Module):
        def __init__(self, dim, hidden=128):
            super().__init__()
            self.att = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        def forward(self, x, mask):
            x = x.float(); mask = mask.float()
            valid = mask > 0.5; has_any = valid.any(dim=1, keepdim=True)
            scores = self.att(x).squeeze(-1).masked_fill(~valid, -1e4)
            w = torch.softmax(scores, dim=1) * valid.float()
            w = (w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)).unsqueeze(-1)
            mu = (x * w).sum(dim=1)
            sd = torch.sqrt(((x - mu.unsqueeze(1))**2 * w).sum(dim=1).clamp(min=1e-6))
            mp = x.masked_fill(~valid.unsqueeze(-1), -1e4).max(dim=1).values
            z0 = torch.zeros_like(mu)
            return torch.cat([torch.where(has_any, mu, z0), torch.where(has_any, sd, z0), torch.where(has_any, mp, z0)], dim=-1)

    class TabResBlock(nn.Module):
        def __init__(self, dim, dropout=0.28):
            super().__init__()
            self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GLU(dim=-1),
                                     nn.Dropout(dropout), nn.Linear(dim, dim), nn.Dropout(dropout * 0.5))
        def forward(self, x): return x + self.net(x)

    class DarkFleetV18TransformerNet(nn.Module):
        def __init__(self, seq_ch, tab_dim, c_cards, n_c=18, d_model=128):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv1d(seq_ch, 64, 3, padding=1, bias=False), nn.BatchNorm1d(64), nn.GELU())
            self.ms1  = MultiScaleConvBlock(64, d_model, (1, 2, 4, 8), 0.15)
            self.down = nn.MaxPool1d(2, 2)
            self.ms2  = MultiScaleConvBlock(d_model, d_model, (1, 2, 4, 8), 0.15)
            self.pos_emb = nn.Parameter(torch.randn(1, 80, d_model) * 0.02)
            el = nn.TransformerEncoderLayer(d_model, 4, d_model * 3, 0.15, 'gelu', batch_first=True, norm_first=True)
            self.transformer = nn.TransformerEncoder(el, 2, enable_nested_tensor=False)
            self.pool     = AttentiveStatsPool(d_model, 128)
            self.seq_proj = nn.Sequential(nn.LayerNorm(d_model * 3), nn.Linear(d_model * 3, 192), nn.GELU(), nn.Dropout(0.25))
            self.aux_head = nn.Linear(192, n_c)
            self.embs     = nn.ModuleList([nn.Embedding(cd + 1, min(24, max(4, int(round(cd**0.5))*2))) for cd in c_cards])
            emb_tot       = sum(e.embedding_dim for e in self.embs)
            self.tab_in   = nn.Sequential(nn.Dropout(0.10), nn.Linear(tab_dim + emb_tot, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(0.28))
            self.tab_blks = nn.Sequential(TabResBlock(384, 0.28), TabResBlock(384, 0.28))
            self.tab_proj = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 192), nn.GELU())
            self.tab_head = nn.Linear(192, n_c)
            self.gate     = nn.Sequential(nn.Linear(384, 384), nn.Sigmoid())
            self.fusion   = nn.Sequential(nn.LayerNorm(384), nn.Dropout(0.25), nn.Linear(384, 256), nn.GELU(), nn.Dropout(0.20), nn.Linear(256, n_c))

        def forward(self, x_seq, m_seq, x_tab, x_cat):
            h = self.down(self.ms1(self.stem(x_seq)))
            m_down = F.max_pool1d(m_seq.unsqueeze(1), 2, 2).squeeze(1)
            h = self.ms2(h).transpose(1, 2) + self.pos_emb
            kp = (m_down < 0.5); ap = kp.all(dim=1)
            if ap.any(): kp = kp.clone(); kp[ap, 0] = False
            h = self.transformer(h, src_key_padding_mask=kp)
            sv = self.seq_proj(self.pool(h, m_down))
            cv = [emb(x_cat[:, i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.embs)]
            tv = self.tab_proj(self.tab_blks(self.tab_in(torch.cat([x_tab] + cv, dim=-1))))
            fz = torch.cat([sv, tv], dim=-1); fz = fz * self.gate(fz)
            return self.fusion(fz), self.aux_head(sv), self.tab_head(tv)

    def aug_batch(xs, ms, xt, p_drop=0.28, n_std=0.04):
        B, _, L = xs.shape
        rates = torch.rand(B, 1, device=xs.device) * p_drop
        m_n   = ms * (torch.rand(B, L, device=xs.device) > rates).float()
        wp    = (ms.sum(dim=1) > 0.5) & (m_n.sum(dim=1) < 0.5)
        if wp.any(): m_n[wp, 0] = ms[wp, 0]
        return xs * m_n.unsqueeze(1), m_n, xt + torch.randn_like(xt) * n_std

    @torch.no_grad()
    def pred_tta(model, Xs, Ms, Zt, Ct, bs=256, drops=(0.0, 0.14, 0.24)):
        model.eval(); N = len(Zt)
        pm = np.zeros((N, n_cls)); pt = np.zeros((N, n_cls))
        ws = [0.50, 0.25, 0.25] if len(drops) == 3 else [1.0 / len(drops)] * len(drops)
        for pi, (dr, wp) in enumerate(zip(drops, ws)):
            gen = torch.Generator(device=DEVICE).manual_seed(8001 + pi * 97)
            for st in range(0, N, bs):
                en = min(st + bs, N)
                xs = torch.from_numpy(Xs[st:en]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                ms = torch.from_numpy(Ms[st:en]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xt = torch.from_numpy(Zt[st:en]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xc = torch.from_numpy(Ct[st:en]).to(DEVICE, dtype=torch.long, non_blocking=True)
                if dr > 0.0:
                    mn = ms * (torch.rand(ms.shape, generator=gen, device=DEVICE) > dr).float()
                    w_ = (ms.sum(dim=1) > 0.5) & (mn.sum(dim=1) < 0.5)
                    if w_.any(): mn[w_, 0] = ms[w_, 0]
                    xs = xs * mn.unsqueeze(1); ms = mn
                with torch.amp.autocast('cuda', enabled=USE_AMP):
                    lm, _, lt = model(xs, ms, xt, xc)
                pm[st:en] += wp * torch.softmax(lm.float(), dim=-1).cpu().numpy()
                pt[st:en] += wp * torch.softmax(lt.float(), dim=-1).cpu().numpy()
        return pm, pt

    cls_w_nn = (cls_w ** 0.55); cls_w_nn = (cls_w_nn / cls_w_nn.mean()).astype(np.float32)
    cls_w_t  = torch.from_numpy(cls_w_nn).to(DEVICE)
    sw_nn    = (clean_w * w_dom).astype(np.float32)
    X_seq_kd = X_seq_te[kd_idx]; M_seq_kd = M_seq_te[kd_idx]; X_cat_kd = X_cat_te[kd_idx]

    oof_tr373 = np.zeros((len(y), n_cls)); pt_tr373 = np.zeros((len(X_te), n_cls))
    oof_tr373_tab = np.zeros_like(oof_tr373); pt_tr373_tab = np.zeros_like(pt_tr373)

    EPOCHS = 24; BS_S = 160; BS_B = 80
    torch.manual_seed(1801); np.random.seed(1801)
    if USE_AMP: torch.cuda.manual_seed_all(1801)

    for fold, (tr_i, va_i) in enumerate(splits):
        t_f = time.time()
        med = np.nanmedian(X_num_tr[tr_i], axis=0); med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
        qt  = QuantileTransformer(n_quantiles=800, output_distribution='normal', subsample=20000, random_state=180 + fold)
        Ztr = np.clip(qt.fit_transform(np.where(np.isnan(X_num_tr[tr_i]), med, X_num_tr[tr_i])), -5.0, 5.0).astype(np.float32)
        Zva = np.clip(qt.transform(np.where(np.isnan(X_num_tr[va_i]),     med, X_num_tr[va_i])), -5.0, 5.0).astype(np.float32)
        Zte = np.clip(qt.transform(np.where(np.isnan(X_num_te),           med, X_num_te)),       -5.0, 5.0).astype(np.float32)
        Zkd = Zte[kd_idx]

        Xs_tr, Ms_tr = X_seq_tr[tr_i], M_seq_tr[tr_i]
        Xs_va, Ms_va = X_seq_tr[va_i], M_seq_tr[va_i]
        C_tr,  C_va  = X_cat_tr[tr_i], X_cat_tr[va_i]
        y_tr,  y_va  = y[tr_i], y[va_i]; w_tr = sw_nn[tr_i]

        model  = DarkFleetV18TransformerNet(X_seq_tr.shape[1], len(num_cols), cat_cards, n_cls, 128).to(DEVICE)
        opt    = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.8e-2)
        scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
        n_tr = len(tr_i); n_kd = len(kd_idx)
        s_ep = int(np.ceil(n_tr / BS_S)); tot_s = EPOCHS * s_ep; warm = 3 * s_ep
        sc_ = 0; top3 = []; rng_f = np.random.default_rng(1800 + fold)

        for ep in range(EPOCHS):
            model.train()
            ptr = rng_f.permutation(n_tr); pkd = rng_f.permutation(n_kd); bp = 0
            for st in range(0, n_tr, BS_S):
                sc_ += 1
                lr_n = 1.5e-3 * (sc_ / max(warm, 1)) if sc_ <= warm else 3e-5 + 0.5 * (1.5e-3 - 3e-5) * (1.0 + np.cos(np.pi * (sc_ - warm) / max(tot_s - warm, 1)))
                for pg in opt.param_groups: pg['lr'] = lr_n
                ib = ptr[st:st+BS_S]
                xs = torch.from_numpy(Xs_tr[ib]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                ms = torch.from_numpy(Ms_tr[ib]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xt = torch.from_numpy(Ztr[ib]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xc = torch.from_numpy(C_tr[ib]).to(DEVICE, dtype=torch.long, non_blocking=True)
                yb = torch.from_numpy(y_tr[ib]).to(DEVICE, dtype=torch.long, non_blocking=True)
                wb = torch.from_numpy(w_tr[ib]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xs, ms, xt = aug_batch(xs, ms, xt, 0.28, 0.04)

                if bp + BS_B > n_kd: pkd = rng_f.permutation(n_kd); bp = 0
                bk = pkd[bp:bp+BS_B]; bp += BS_B
                xbs = torch.from_numpy(X_seq_kd[bk]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                mbs = torch.from_numpy(M_seq_kd[bk]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xbt = torch.from_numpy(Zkd[bk]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xbc = torch.from_numpy(X_cat_kd[bk]).to(DEVICE, dtype=torch.long, non_blocking=True)
                pbs = torch.from_numpy(P_kd_sel[bk]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                wbs = torch.from_numpy(W_kd_sel[bk]).to(DEVICE, dtype=torch.float32, non_blocking=True)
                xbs, mbs, xbt = aug_batch(xbs, mbs, xbt, 0.15, 0.03)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=USE_AMP):
                    lm, ls, lt = model(xs, ms, xt, xc)
                    lmb, _, ltb = model(xbs, mbs, xbt, xbc)

                l_sup = (
                    (F.cross_entropy(lm.float(), yb, weight=cls_w_t, label_smoothing=0.04, reduction='none') * wb).mean() +
                    0.18 * (F.cross_entropy(ls.float(), yb, weight=cls_w_t, label_smoothing=0.04, reduction='none') * wb).mean() +
                    0.22 * (F.cross_entropy(lt.float(), yb, weight=cls_w_t, label_smoothing=0.04, reduction='none') * wb).mean()
                )
                T_kd = 1.5
                pt_  = torch.softmax(torch.log(pbs.clamp(min=1e-7)) / T_kd, dim=-1)
                klm  = (F.kl_div(F.log_softmax(lmb.float() / T_kd, dim=-1), pt_, reduction='none').sum(dim=-1) * wbs).mean() * (T_kd * T_kd)
                klt  = (F.kl_div(F.log_softmax(ltb.float() / T_kd, dim=-1), pt_, reduction='none').sum(dim=-1) * wbs).mean() * (T_kd * T_kd)
                loss = l_sup + 0.42 * klm + 0.12 * klt

                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt); scaler.update()

            if ep >= 6:
                pvm, _ = pred_tta(model, Xs_va, Ms_va, Zva, C_va, bs=256, drops=(0.0,))
                vf1 = fast_macro_f1(y_va, pvm.argmax(1), n_cls)
                if len(top3) < 3 or vf1 > top3[-1][0]:
                    top3.append((vf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
                    top3.sort(key=lambda x: -x[0]); top3 = top3[:3]

        vam = np.zeros((len(va_i), n_cls)); vat = np.zeros_like(vam)
        tem = np.zeros((len(X_te), n_cls)); tet = np.zeros_like(tem)
        for _, sdc in top3:
            model.load_state_dict({k: v.to(DEVICE) for k, v in sdc.items()})
            vm, vt = pred_tta(model, Xs_va, Ms_va, Zva, C_va, 256, (0.0, 0.14, 0.24))
            tm, tt = pred_tta(model, X_seq_te, M_seq_te, Zte, X_cat_te, 256, (0.0, 0.14, 0.24))
            vam += vm / len(top3); vat += vt / len(top3)
            tem += tm / len(top3); tet += tt / len(top3)

        oof_tr373[va_i] = vam; oof_tr373_tab[va_i] = vat
        pt_tr373 += tem / 5.0; pt_tr373_tab += tet / 5.0
        print(f"  [v18 Trans373 Fold {fold+1}/5] Top1={top3[0][0]:.5f} | Top3+TTA3={fast_macro_f1(y_va, vam.argmax(1), n_cls):.5f} | NLL={log_loss(y_va, norm_p(vam)):.5f} | {time.time()-t_f:.1f}s")
        del model, opt, scaler, top3; gc.collect()
        if USE_AMP: torch.cuda.empty_cache()

    np.savez(ck_tr373, oof=oof_tr373, pt=pt_tr373, oof_tab=oof_tr373_tab, pt_tab=pt_tr373_tab)
    print(f"[1. v18 Trans373 COMPLETE] Main={fast_macro_f1(y, oof_tr373.argmax(1), n_cls):.5f} (vs v15a 0.36377) | Tab={fast_macro_f1(y, oof_tr373_tab.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_tr373)):.5f} | {(time.time()-t0)/60:.1f}m")
    del X_seq_tr, M_seq_tr, X_seq_te, M_seq_te, X_seq_kd, M_seq_kd, X_num_tr, X_num_te; gc.collect()

# ==============================================================================
# 3. BUILD v18 BoB CONSENSUS POOL (v17 + v16 + v18_Trans373!)
# ==============================================================================
P_te_1 = saerens_prior_align(v16f['P_as_te'],     fleet_adj_priors, damp=0.70)
P_te_2 = saerens_prior_align(v17f['P_as_te'],     fleet_adj_priors, damp=0.70)
P_te_3 = saerens_prior_align(pt_tr373,            fleet_adj_priors, damp=0.70)
P_te_4 = saerens_prior_align(v17m['pt_bob_lgb'],  fleet_adj_priors, damp=0.70)
P_te_c = norm_p(0.32 * P_te_1 + 0.32 * P_te_2 + 0.18 * P_te_3 + 0.18 * P_te_4)
ag_te  = sum((P.argmax(1) == P_te_c.argmax(1)).astype(np.int32) for P in (P_te_1, P_te_2, P_te_3, P_te_4))

if has_un and 'pu' in v16b:
    P_un_1 = saerens_prior_align(v16b['pu'], fleet_adj_priors, damp=0.70)
    if 's1_pu' in meta and len(meta['s1_pu']) == len(X_un):
        P_un_2 = saerens_prior_align(meta['s1_pu'], fleet_adj_priors, damp=0.70)
        P_un_c = norm_p(0.72 * P_un_1 + 0.28 * P_un_2)
        ag_un  = 1 + (P_un_1.argmax(1) == P_un_2.argmax(1)).astype(np.int32) * 3
    else:
        P_un_c = P_un_1; ag_un = np.full(len(X_un), 3, dtype=np.int32)
    X_bob_pool = pd.concat([X_te, X_un], axis=0)
    P_bob_cons = np.vstack([P_te_c, P_un_c])
    agree_bob  = np.concatenate([ag_te, ag_un])
else:
    X_bob_pool = X_te; P_bob_cons = P_te_c; agree_bob = ag_te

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
print(f"[v18 BoB Consensus Pool] Selected {len(bob_idx)} ships covering {len(np.unique(bob_y))}/18 classes")

# ==============================================================================
# 4. FAMILY 2: v18 373-FEAT BoB CATBOOST GPU (DEPTH=7, ~10 MIN)
# ==============================================================================
ck_cb373 = os.path.join(CACHE, 'v18_ckpt_cb373.npz')
if os.path.exists(ck_cb373):
    d = np.load(ck_cb373); oof_cb373, pt_cb373 = d['oof'], d['pt']
    print(f"[2. v18 BoB CB373 (RESUMED)] OOF={fast_macro_f1(y, oof_cb373.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_cb373)):.5f}")
else:
    t0 = time.time()
    def make_cb_df(df):
        out = df.copy()
        for c in cat_cols: out[c] = out[c].astype(str).fillna('MISSING')
        return out
    X_cb_tr = make_cb_df(X_tr); X_cb_te = make_cb_df(X_te); X_cb_bob = make_cb_df(X_bob_sel)
    cb_te_pool = Pool(X_cb_te, cat_features=cat_cols)
    oof_cb373 = np.zeros((len(y), n_cls)); pt_cb373 = np.zeros((len(X_te), n_cls))

    for fold, (tr_i, va_i) in enumerate(splits):
        Xc = pd.concat([X_cb_tr.iloc[tr_i], X_cb_bob], axis=0)
        yc = np.concatenate([y[tr_i], bob_y]); wc = np.concatenate([w_base[tr_i], w_bob_fin])
        tp_ = Pool(Xc, yc, cat_features=cat_cols, weight=wc)
        vp_ = Pool(X_cb_tr.iloc[va_i], y[va_i], cat_features=cat_cols)
        cb  = CatBoostClassifier(iterations=2200, learning_rate=0.042, depth=7, l2_leaf_reg=8.5,
                                 loss_function='MultiClass', eval_metric='MultiClass',
                                 task_type='GPU' if USE_AMP else 'CPU', gpu_ram_part=0.75, border_count=128,
                                 random_seed=1820 + fold, early_stopping_rounds=90, verbose=False)
        cb.fit(tp_, eval_set=vp_, use_best_model=True)
        oof_cb373[va_i] = cb.predict_proba(vp_)
        pt_cb373       += cb.predict_proba(cb_te_pool) / 5.0
        del cb, tp_, vp_; gc.collect()
    np.savez(ck_cb373, oof=oof_cb373, pt=pt_cb373)
    print(f"[2. v18 BoB CB373 (GPU D=7)] OOF={fast_macro_f1(y, oof_cb373.argmax(1), n_cls):.5f} (vs v16 0.34778) | NLL={log_loss(y, norm_p(oof_cb373)):.5f} | {(time.time()-t0)/60:.1f}m")
    del X_cb_tr, X_cb_te, X_cb_bob, cb_te_pool; gc.collect()

# ==============================================================================
# 5. FAMILY 3: v18 373-FEAT 18-CLASS BINARY OvR SPECIALISTS (~3.5 MIN)
# ==============================================================================
ck_ovr373 = os.path.join(CACHE, 'v18_ckpt_ovr373.npz')
if os.path.exists(ck_ovr373):
    d = np.load(ck_ovr373)
    oof_ovr373, pt_ovr373 = d['oof'], d['pt']
    oof_ovr373_bin, pt_ovr373_bin = d['oof_bin'], d['pt_bin']
    print(f"[3. v18 OvR373 (RESUMED)] OOF={fast_macro_f1(y, oof_ovr373.argmax(1), n_cls):.5f} | NLL={log_loss(y, oof_ovr373):.5f}")
else:
    t0 = time.time()
    oof_ovr373_bin = np.zeros((len(y), n_cls)); pt_ovr373_bin = np.zeros((len(X_te), n_cls))
    w_ot = (clean_w * w_dom).astype(np.float32); w_ob = (bob_w * 0.60).astype(np.float32)
    for c in range(n_cls):
        yb_t = (y == c).astype(np.int8); yb_b = (bob_y == c).astype(np.int8)
        for fold, (tr_i, va_i) in enumerate(splits):
            pos = max(int(yb_t[tr_i].sum()), 1); neg = max(len(tr_i) - pos, 1)
            spw = float(np.clip(np.sqrt(neg / pos), 1.0, 8.0))
            Xc  = pd.concat([X_tr.iloc[tr_i], X_bob_sel], axis=0)
            yc  = np.concatenate([yb_t[tr_i], yb_b]); wc = np.concatenate([w_ot[tr_i], w_ob])
            Pb  = dict(objective='binary', metric='binary_logloss', learning_rate=0.04, num_leaves=47,
                       min_child_samples=20, feature_fraction=0.48, bagging_fraction=0.80, bagging_freq=1,
                       lambda_l1=1.0, lambda_l2=5.5, scale_pos_weight=spw, verbose=-1, n_jobs=-1, seed=1850 + c*10 + fold)
            bm  = lgb.train(Pb, lgb.Dataset(Xc, yc, weight=wc), 1200,
                            valid_sets=[lgb.Dataset(X_tr.iloc[va_i], yb_t[va_i])],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
            oof_ovr373_bin[va_i, c] = bm.predict(X_tr.iloc[va_i], num_iteration=bm.best_iteration)
            pt_ovr373_bin[:, c]    += bm.predict(X_te, num_iteration=bm.best_iteration) / 5.0
    po = np.clip(oof_ovr373_bin, 1e-6, 1.0 - 1e-6); pt = np.clip(pt_ovr373_bin, 1e-6, 1.0 - 1e-6)
    oof_ovr373 = norm_p(po / (1.0 - po)); pt_ovr373 = norm_p(pt / (1.0 - pt))
    np.savez(ck_ovr373, oof=oof_ovr373, pt=pt_ovr373, oof_bin=oof_ovr373_bin, pt_bin=pt_ovr373_bin)
    print(f"[3. v18 18-Class BoB OvR373] OOF={fast_macro_f1(y, oof_ovr373.argmax(1), n_cls):.5f} | NLL={log_loss(y, oof_ovr373):.5f} | {(time.time()-t0)/60:.1f}m")

# ==============================================================================
# 6. GRAND LOW-DOF POOLING + 3-RESTART MULTI-START NESTED MACRO-F1 CALIBRATION
# ==============================================================================
def fit_geom_pool(prob_list, y_true, l2_b=1e-3, l2_w=5e-3):
    lps = [np.log(norm_p(P)) - np.log(norm_p(P)).mean(axis=1, keepdims=True) for P in prob_list]
    M_ = len(lps); n, k = lps[0].shape; r_idx = np.arange(n)
    def fn(params):
        w, b = params[:M_], params[M_:]
        z = np.empty((n, k), dtype=np.float64); z[:] = b[None, :]
        for m in range(M_): z += w[m] * lps[m]
        zm = z.max(axis=1, keepdims=True); ez = np.exp(z - zm); se = ez.sum(axis=1, keepdims=True); q = ez / se
        loss = -(z[r_idx, y_true] - zm[:, 0] - np.log(se[:, 0])).mean() + 0.5 * l2_b * np.sum(b*b) + 0.5 * l2_w * np.sum(w*w)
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
        return -np.log(mix).mean() + 0.5 * l2_u * float(np.sum(u*u)), w * (gw - np.dot(w, gw)) + l2_u * u
    res = minimize(fn, np.zeros(M_), jac=True, method='L-BFGS-B')
    eu = np.exp(res.x - res.x.max())
    return eu / eu.sum()

def fit_mults_multistart(probs, y_true, lo=0.22, hi=8.5, n_rounds=5):
    log_p = np.log(np.clip(probs, 1e-9, 1.0))
    cnts  = np.bincount(y_true, minlength=n_cls)
    inv_l = -np.log(np.maximum(cnts / len(y_true), 1e-5)); inv_l -= np.median(inv_l)
    coarse = np.linspace(np.log(lo), np.log(hi), 43)
    orders = [np.argsort(cnts), np.argsort(-cnts), np.random.default_rng(42).permutation(n_cls)]

    best_global_f1 = -1.0; best_global_bias = np.zeros(n_cls)
    for ri, order in enumerate(orders):
        bias = np.zeros(n_cls, dtype=np.float64)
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
        if best_f1 > best_global_f1:
            best_global_f1 = best_f1; best_global_bias = bias.copy()
    best_global_bias -= np.median(best_global_bias)
    return np.exp(best_global_bias)

# 12-Model Ultimate Curated Pool across ALL architectures (all 373-feat heavyweights + strongest anchors!)
p_names = [
    'v18_Trans373', 'v18_CB373',   'v18_OvR373',
    'v17_BoB_LGB',  'v17_Hier',    'v17_ET185',  'v17_XGB', 'v17_TabM',
    'v16_BoB_LGB',  'v16_BoB_XGB', 'v12_BoB_ET', 'v11_NN'
]
tr_all = [
    norm_p(oof_tr373), norm_p(oof_cb373), norm_p(oof_ovr373),
    norm_p(v17m['oof_bob_lgb']), norm_p(v17m['oof_hier']), norm_p(v17m['oof_bob_et']), norm_p(v17m['oof_bob_xgb']), norm_p(v17m['oof_tabm']),
    norm_p(v16m['oof_bob_lgb']), norm_p(v16m['oof_bob_xgb']), norm_p(v12m['oof_bob_et']), norm_p(v11s['oof'])
]
te_all = [
    norm_p(pt_tr373),  norm_p(pt_cb373),  norm_p(pt_ovr373),
    norm_p(v17m['pt_bob_lgb']),  norm_p(v17m['pt_hier']),  norm_p(v17m['pt_bob_et']),  norm_p(v17m['pt_bob_xgb']),  norm_p(v17m['pt_tabm']),
    norm_p(v16m['pt_bob_lgb']),  norm_p(v16m['pt_bob_xgb']),  norm_p(v12m['pt_bob_et']),  norm_p(v11s['pt'])
]

def pool_sub(idxs, label):
    str_ = [tr_all[i] for i in idxs]; ste_ = [te_all[i] for i in idxs]; snm_ = [p_names[i] for i in idxs]
    og = np.zeros_like(str_[0]); pg = np.zeros_like(ste_[0])
    ol = np.zeros_like(str_[0]); pl = np.zeros_like(ste_[0])
    wl_f = []
    for tr_i, va_i in splits:
        wg, bg = fit_geom_pool([P[tr_i] for P in str_], y[tr_i])
        og[va_i] = apply_geom_pool([P[va_i] for P in str_], wg, bg)
        pg      += apply_geom_pool(ste_, wg, bg) / 5.0
        ctr, cva, cte = [], [], []
        for Ptr, Pte in zip(str_, ste_):
            tm, bm = fit_temp_bias(Ptr[tr_i], y[tr_i])
            ctr.append(apply_temp_bias(Ptr[tr_i], tm, bm))
            cva.append(apply_temp_bias(Ptr[va_i], tm, bm))
            cte.append(apply_temp_bias(Pte,       tm, bm))
        wl = fit_linear_simplex(ctr, y[tr_i])
        wl_f.append(wl)
        ol[va_i] = sum(wl[m] * cva[m] for m in range(len(str_)))
        pl      += sum(wl[m] * cte[m] for m in range(len(str_))) / 5.0
    oh = norm_p(0.55 * og + 0.45 * ol); ph = norm_p(0.55 * pg + 0.45 * pl)
    print(f"  [{label:24s}] Lin w=", {nm: round(float(v), 3) for nm, v in zip(snm_, np.mean(wl_f, 0)) if v >= 0.01})
    return oh, ph

print("\n=== v18 ULTIMATE LOW-DOF POOLING (3-RESTART NESTED SPATIAL-CV) ===")
# Pool A: Trees + Hier + OvR + TabM + v11_NN (NO Trans373 dominance)
Po_noTr, Pt_noTr = pool_sub([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], "v18_11Mod_NoTrans373")
# Pool B: Full 12-Model Ultimate Pool (includes v18_Trans373!)
Po_full, Pt_full = pool_sub(list(range(12)), "v18_12Mod_Full_wTr373")

# Fold-calibrated v18_Trans373 for bounded 15% injection (best NLL + BoB tree stability!)
oof_t373_cal = np.zeros_like(Po_noTr); pt_t373_cal = np.zeros_like(Pt_noTr)
for tr_i, va_i in splits:
    tm, bm = fit_temp_bias(oof_tr373[tr_i], y[tr_i])
    oof_t373_cal[va_i] = apply_temp_bias(oof_tr373[va_i], tm, bm)
    pt_t373_cal       += apply_temp_bias(pt_tr373,        tm, bm) / 5.0

Po_v16, Pt_v16 = norm_p(v16f['P_as_oof']), norm_p(v16f['P_as_te'])

S10_PATH = find_csv('submission_10_c.csv')
s10_raw  = pd.read_csv(S10_PATH); orig_id_order = s10_raw['id'].values
s10_idx  = s10_raw.set_index('id')['label'].reindex(X_te.index).map(cls_to_i).values.astype(np.int64)
s7_fp    = find_csv('submission_07_c.csv')
s7_idx   = pd.read_csv(s7_fp).set_index('id')['label'].reindex(X_te.index).map(cls_to_i).values.astype(np.int64) if s7_fp else None
v16p_fp  = find_csv('submission_v16_PRO3_11pct_PHYS.csv')
v16p_idx = pd.read_csv(v16p_fp).set_index('id')['label'].reindex(X_te.index).map(cls_to_i).values.astype(np.int64) if v16p_fp else None

cands = []
def eval_c(name, Po, Pt):
    fold_lm = [np.log(fit_mults_multistart(Po[tr_i], y[tr_i])) for tr_i, _ in splits]
    best_sh, best_cal, best_pr, best_m = 1.0, -1.0, None, None
    for sh in (1.00, 0.94, 0.88, 0.82):
        oc = np.zeros(len(y), dtype=np.int64)
        for fi, (_, va_i) in enumerate(splits):
            oc[va_i] = (Po[va_i] * np.exp(sh * fold_lm[fi])).argmax(1)
        sc = fast_macro_f1(y, oc, n_cls)
        if sc > best_cal:
            best_sh, best_cal, best_pr = sh, sc, oc
            best_m = np.exp(sh * np.mean(fold_lm, axis=0))
    nll_v = log_loss(y, Po)
    ag16 = f" | BoB_v16={(Pt.argmax(1)==v16p_idx).mean()*100:.1f}%" if v16p_idx is not None else ""
    print(f"  [{name:28s}] NLL={nll_v:.5f} | Nested Spatial-CV={best_cal:.5f} (sh={best_sh:.2f}){ag16}")
    cands.append((name, best_cal, nll_v, Po, Pt, best_pr, best_m))

eval_c("v16_Anchor_03911LB",          Po_v16,  Pt_v16)
eval_c("v18_11Mod_NoTrans373",        Po_noTr, Pt_noTr)
eval_c("v18_12Mod_Full_wTr373",       Po_full, Pt_full)
eval_c("v18_11Mod_Plus16pctTr373",    norm_p(0.84 * Po_noTr + 0.16 * oof_t373_cal),
                                      norm_p(0.84 * Pt_noTr + 0.16 * pt_t373_cal))
eval_c("Ultimate_55v18_30v16_15Tr",   norm_p(0.55 * Po_noTr + 0.30 * Po_v16 + 0.15 * oof_t373_cal),
                                      norm_p(0.55 * Pt_noTr + 0.30 * Pt_v16 + 0.15 * pt_t373_cal))
eval_c("Ultimate_50Full_50NoTr",      norm_p(0.50 * Po_full + 0.50 * Po_noTr),
                                      norm_p(0.50 * Pt_full + 0.50 * Pt_noTr))

v18_cands = [c for c in cands if c[0] != "v16_Anchor_03911LB"]
win_name, win_cv, win_nll, P_as_oof, P_as_te, oof_win_pr, win_mults = max(v18_cands, key=lambda x: (round(x[1], 5), -x[2]))
print(f"\n>>> v18 ULTIMATE WINNER: {win_name} | Honest Spatial-CV={win_cv:.5f} (vs v16 {cands[0][1]:.5f}: {win_cv-cands[0][1]:+.5f}) | NLL={win_nll:.5f}")
print("\n=== v18 WINNER PER-CLASS SPATIAL-CV F1 ===")
print(classification_report(y, oof_win_pr, target_names=classes, digits=4))

# ==============================================================================
# 7. SAERENS EM + SURGICAL PRO v5 (LOCKS EVERY SINGLE v17 DISTRIBUTION FLAW!)
# ==============================================================================
P_bob_te = saerens_prior_align(P_as_te, fleet_adj_priors, damp=0.72, clip_ratio=(0.35, 2.50))
Q_te_bob = norm_p(P_bob_te * win_mults)
pt_ovr_comb = 0.55 * pt_ovr373_bin + 0.45 * v16m['pt_ovr_bin']
np.savez(os.path.join(CACHE, 'v18_ultimate_final_oof_pt.npz'),
         P_as_oof=P_as_oof, P_as_te=P_as_te, P_bob_te=P_bob_te, mults=win_mults, Q_te_bob=Q_te_bob)

fleet_exp_15k = fleet_adj_priors * len(X_te)
dim_j_te = F16_te['v16_dim_jump_max'].to_numpy(dtype=np.float32)
t80_te   = F16_te['v16_T_far80_sum'].to_numpy(dtype=np.float32)
id_i     = cls_to_i['identity_swap']
gps_i    = cls_to_i['gps_spoofing']
hard_id_mask  = (dim_j_te > 10.0) | ((dim_j_te > 2.0) & (P_bob_te[:, id_i] >= 0.45))
hard_gps_mask = (t80_te > 0.0)

s10_counts = np.bincount(s10_idx, minlength=n_cls).astype(np.float64)
bloat      = s10_counts / np.maximum(fleet_exp_15k, 1.0)
row_ar     = np.arange(len(s10_idx))
Q_friend   = np.zeros_like(Q_te_bob)
Q_friend[row_ar, s10_idx] = 1.0

def surgical_pro_v5(base_beta):
    dest_mult = np.ones(n_cls, dtype=np.float64)
    dest_mult[cls_to_i['going_dark']]         = 0.52  # HARD BLOCK refilling bloated going_dark!
    dest_mult[cls_to_i['unlicensed_fishing']] = 0.70  # clean unlicensed_fishing (~485-505, right on fleet_exp=480)
    dest_mult[cls_to_i['tanker_transit']]     = 0.91  # STOP cargo->tanker churn (keeps tanker <= 1965!)
    dest_mult[cls_to_i['rendezvous_wait']]    = 0.90  # STOP rendezvous_wait bloat (keeps ~710-745!)
    dest_mult[cls_to_i['longlining']]         = 0.86
    dest_mult[cls_to_i['research_survey']]    = 0.86
    dest_mult[cls_to_i['trawling']]           = 1.12
    dest_mult[cls_to_i['mpa_fishing']]        = 1.10

    Q_mod = Q_te_bob * dest_mult[None, :]
    Q_mod[row_ar, s10_idx] = Q_te_bob[row_ar, s10_idx]
    Q_eff = Q_mod / np.maximum(Q_mod.sum(axis=1, keepdims=True), 1e-9)

    beta_cls = np.clip(base_beta * np.power(np.clip(bloat, 0.25, 2.50), -0.80), 0.012, 0.62)
    # Slightly LOWER beta on bloated going_dark so v18 cleanly prunes s10's 696 down to ~500-515!
    gd_i = cls_to_i['going_dark']
    beta_cls[gd_i] = min(beta_cls[gd_i], max(0.012, base_beta * 0.45))

    for cname, min_b in [
        ('sanctions_tanker',   0.60),
        ('drifting_breakdown', 0.36),
        ('fuel_transfer',      0.48),
        ('gps_spoofing',       0.48),
        ('identity_swap',      0.52),
        ('mpa_fishing',        0.38),
        ('rendezvous_wait',    0.28),
        ('trawling',           0.28),
    ]:
        ci = cls_to_i[cname]
        beta_cls[ci] = max(beta_cls[ci], min_b)

    beta_row    = beta_cls[s10_idx][:, None]
    blend_score = (1.0 - beta_row) * Q_eff + beta_row * Q_friend
    cand        = blend_score.argmax(1)

    pure_top1 = Q_te_bob.argmax(1)
    for cname, p_floor, ovr_floor, max_add in [
        ('identity_swap', 0.16, 0.35, 26),
        ('gps_spoofing',  0.25, 0.45, 50),
        ('fuel_transfer', 0.28, 0.45, 55),
        ('mpa_fishing',   0.26, 0.40, 150),
    ]:
        ci = cls_to_i[cname]
        elig = np.where((pure_top1 == ci) & (cand != ci) &
                        ((P_bob_te[:, ci] >= p_floor) | (pt_ovr_comb[:, ci] >= ovr_floor)))[0]
        if len(elig) > 0:
            rk = 0.65 * P_bob_te[elig, ci] + 0.35 * pt_ovr_comb[elig, ci]
            cand[elig[np.argsort(-rk)[:max_add]]] = ci

    # Longlining cap (going-dark-safe)
    ll_i   = cls_to_i['longlining']
    max_ll = int(round(fleet_exp_15k[ll_i] * 1.135))
    cur_ll = int((cand == ll_i).sum())
    if cur_ll > max_ll:
        added_ll = np.where((s10_idx != ll_i) & (cand == ll_i))[0]
        if len(added_ll) > 0:
            excess = min(cur_ll - max_ll, len(added_ll))
            src_bloat = bloat[s10_idx[added_ll]]
            keep_prio = (blend_score[added_ll, ll_i] - blend_score[added_ll, s10_idx[added_ll]]) + 0.25 * np.maximum(src_bloat - 1.20, 0.0)
            weak = added_ll[np.argsort(keep_prio)[:excess]]
            alt_scores = blend_score[weak].copy(); alt_scores[:, ll_i] = -1e9
            cand[weak] = alt_scores.argmax(1)

    # s7 guard
    if s7_idx is not None:
        chg_s7 = (s7_idx != s10_idx)
        margin = Q_eff[row_ar, cand] - Q_eff[row_ar, s10_idx]
        guard  = chg_s7 & (cand == s7_idx) & (margin < 0.65)
        cand[guard] = s10_idx[guard]

    # Apply hard physics FIRST, then protect non-physics rare-class floors so sanctions_tanker NEVER dips < 202!
    cand[hard_id_mask]  = id_i
    cand[hard_gps_mask] = gps_i

    for cname, min_c in [
        ('catch_transshipment', 368),
        ('unlicensed_fishing',  470),
        ('sanctions_tanker',    202),
        ('rescue_assist',       72),
    ]:
        ci = cls_to_i[cname]
        cur_c = int((cand == ci).sum())
        if cur_c < min_c:
            pruned = np.where((s10_idx == ci) & (cand != ci) & (~hard_id_mask) & (~hard_gps_mask))[0]
            if len(pruned) > 0:
                need = min(min_c - cur_c, len(pruned))
                margins = blend_score[pruned, cand[pruned]] - blend_score[pruned, ci]
                cand[pruned[np.argsort(margins)[:need]]] = ci
    return cand

def cal_b5(target_ovr):
    best_b, best_d = 0.06, 999.0
    for b in np.linspace(0.01, 0.25, 97):
        cb = surgical_pro_v5(b)
        d = abs((cb != s10_idx).mean() - target_ovr)
        if d < best_d: best_d, best_b = d, b
    return best_b

b11 = cal_b5(0.115); b13 = cal_b5(0.135); b15 = cal_b5(0.155)
p11 = surgical_pro_v5(b11); p13 = surgical_pro_v5(b13); p15 = surgical_pro_v5(b15)

print("\n=== v18 ULTIMATE SURGICAL PRO v5 SAFETY AUDIT ===")
for arr, fname in [
    (p11, 'submission_v18_PRO5_115pct.csv'),
    (p13, 'submission_v18_PRO5_135pct.csv'),
    (p15, 'submission_v18_PRO5_155pct.csv'),
]:
    s   = pd.Series(np.array(classes)[arr], index=X_te.index).reindex(orig_id_order)
    out = pd.DataFrame({'id': orig_id_order, 'label': s.values})
    assert len(out) == 15000 and list(out.columns) == ['id', 'label'] and out['label'].isna().sum() == 0
    out.to_csv(os.path.join(DATA, fname), index=False)
    v16_s = f" | vs v16_03911={(arr==v16p_idx).mean()*100:.2f}% ({(arr!=v16p_idx).sum()} diff)" if v16p_idx is not None else ""
    print(f"  {fname:34s}: vs s10={(arr==s10_idx).mean()*100:.2f}% ({(arr!=s10_idx).sum():4d} ovr){v16_s}")

audit = pd.DataFrame({
    'fleet_exp': fleet_exp_15k.round(0).astype(int),
    's10_03826': s10_counts.astype(int),
    'v16_03911': np.bincount(v16p_idx, minlength=n_cls) if v16p_idx is not None else 0,
    'v18_115%':  np.bincount(p11, minlength=n_cls),
    'v18_135%':  np.bincount(p13, minlength=n_cls),
    'v18_155%':  np.bincount(p15, minlength=n_cls),
}, index=classes)
print("\n=== v18 ULTIMATE CLASS DISTRIBUTION AUDIT ===")
print(audit.to_string())

if v16p_idx is not None:
    dm = p11 != v16p_idx
    print(f"\n=== TOP 15 FLIPS (v16_03911 -> v18_115%) [total={dm.sum()}] ===")
    print(pd.DataFrame({'v16_03911': np.array(classes)[v16p_idx[dm]], 'v18_115%': np.array(classes)[p11[dm]]}).value_counts().head(15).to_string())

print(f"\n>>> v18 ULTIMATE PUSH COMPLETE! Total runtime: {(time.time()-T_START)/60:.1f} min")
