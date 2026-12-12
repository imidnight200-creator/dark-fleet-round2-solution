r"""
Dark Fleet Round 2 - v15c GPU-ONLY PLR-TabM (Periodic Embeddings + 8-Head BatchEnsemble)
Ultra-low RAM (<350 MB), 1 CPU thread (zero interference with v15b), ~4-6 min on RTX 4050.
Saves: cache_v1/v15c_plr_tabm_oof_pt.npz
"""
import os, gc, time, warnings
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss

warnings.filterwarnings('ignore')
torch.set_num_threads(1)
T_START = time.time()

DATA  = r"D:\ml project round 2"
CACHE = os.path.join(DATA, "cache_v1")
DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = (DEVICE.type == 'cuda')
assert USE_AMP, "CUDA GPU not available!"
print(f"[v15c PLR-TabM] Device={torch.cuda.get_device_name(0)} | CPU threads=1")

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

# 1. Load cached 270-feature parquets (<1s, <350 MB RAM)
X_tr = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_tr.parquet'))
X_te = pd.read_parquet(os.path.join(CACHE, 'v15_tab270_te.parquet'))
meta = np.load(os.path.join(CACHE, 'v15_meta.npz'))
y              = meta['y'].astype(np.int64)
spatial_groups = meta['spatial_groups']
clean_w        = meta['clean_w'].astype(np.float32)
w_dom          = meta['w_dom'].astype(np.float32)
n_cls          = int(y.max()) + 1

cat_cols = ['v_vessel_type', 'v_flag', 'partner_vtype']
num_cols = [c for c in X_tr.columns if c not in cat_cols]

cat_tr_l, cat_te_l, cat_cards = [], [], []
for c in cat_cols:
    s_tr = X_tr[c].astype(str).replace({'nan': 'MISSING', 'None': 'MISSING', '<NA>': 'MISSING'})
    s_te = X_te[c].astype(str).replace({'nan': 'MISSING', 'None': 'MISSING', '<NA>': 'MISSING'})
    cats = pd.Index(['MISSING']).union(pd.Index(s_tr.unique())).union(pd.Index(s_te.unique()))
    c_tr = pd.Categorical(s_tr, categories=cats).codes.astype(np.int64) + 1
    c_te = pd.Categorical(s_te, categories=cats).codes.astype(np.int64) + 1
    cat_tr_l.append(c_tr); cat_te_l.append(c_te); cat_cards.append(int(len(cats)) + 1)

X_cat_tr = np.column_stack(cat_tr_l).astype(np.int64)
X_cat_te = np.column_stack(cat_te_l).astype(np.int64)
X_num_tr = X_tr[num_cols].replace([np.inf, -np.inf], np.nan).values.astype(np.float32)
X_num_te = X_te[num_cols].replace([np.inf, -np.inf], np.nan).values.astype(np.float32)
del X_tr, X_te; gc.collect()

# 2. Load Saerens-aligned BoB soft-distillation teacher
v12_d = np.load(os.path.join(CACHE, 'v12_final_oof_pt.npz'))
v11_d = np.load(os.path.join(CACHE, 'v11_unlocked_oof_pt.npz'))
P_bob_teacher = norm_p(0.72 * v12_d['P_bob_te'] + 0.28 * v11_d['P_bob_te'])
top1_t = P_bob_teacher.argmax(1)
maxp_t = P_bob_teacher.max(1)
sel_bob = []
for c in range(n_cls):
    idx_c = np.where(top1_t == c)[0]
    if len(idx_c) == 0:
        sel_bob.append(np.argsort(-P_bob_teacher[:, c])[:35])
    else:
        conf = idx_c[maxp_t[idx_c] >= 0.42]
        sel_bob.append(conf[np.argsort(-maxp_t[conf])[:520]] if len(conf) >= 40 else idx_c[np.argsort(-maxp_t[idx_c])[:min(len(idx_c), 45)]])
bob_idx = np.unique(np.concatenate(sel_bob))
P_bob_sel = P_bob_teacher[bob_idx].astype(np.float32)
W_bob_sel = np.clip(maxp_t[bob_idx], 0.35, 0.85).astype(np.float32)
del v12_d, v11_d; gc.collect()

# 3. Robust Arcsinh + Missingness-Flag Preprocessing (distinct from QuantileTransformer!)
def fit_transform_robust_arcsinh(Xtr, Xva, Xte):
    nan_rates = np.isnan(Xtr).mean(axis=0)
    nan_cols  = np.where((nan_rates > 0.005) & (nan_rates < 0.995))[0]
    med = np.where(np.isnan(np.nanmedian(Xtr, axis=0)), 0.0, np.nanmedian(Xtr, axis=0)).astype(np.float32)
    iqr = np.nanpercentile(Xtr, 75, axis=0) - np.nanpercentile(Xtr, 25, axis=0)
    iqr = np.where(np.isnan(iqr), 0.0, iqr).astype(np.float32)
    sd  = np.where(np.isnan(np.nanstd(Xtr, axis=0)), 0.0, np.nanstd(Xtr, axis=0)).astype(np.float32)
    scale = np.where(iqr > 1e-6, iqr / 1.349, np.where(sd > 1e-6, sd, 1.0)).astype(np.float32)
    def _xf(X):
        fl = np.isnan(X[:, nan_cols]).astype(np.float32) if len(nan_cols) > 0 else np.empty((len(X), 0), dtype=np.float32)
        Xf = np.where(np.isnan(X), med[None, :], X)
        Z  = np.clip(np.nan_to_num(np.arcsinh((Xf - med[None, :]) / scale[None, :]), nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0).astype(np.float32)
        return np.hstack([Z, fl]).astype(np.float32) if fl.shape[1] > 0 else Z
    return _xf(Xtr), _xf(Xva), _xf(Xte)

# 4. PLR-TabM Architecture (Periodic Embeddings + 8-Head Rank-1 BatchEnsemble)
class PeriodicEmbeddings(nn.Module):
    def __init__(self, n_features, n_freqs=8, sigma=0.20, d_out=4):
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(n_features, n_freqs) * sigma)
        self.proj  = nn.Parameter(torch.randn(n_features, 2 * n_freqs, d_out) * (1.0 / np.sqrt(2 * n_freqs)))
        self.bias  = nn.Parameter(torch.zeros(n_features, d_out))

    def forward(self, x):
        ang = 2.0 * np.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        sc  = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return F.silu(torch.einsum('bfm,fmd->bfd', sc, self.proj) + self.bias.unsqueeze(0)).flatten(1)

class TabMLinear(nn.Module):
    def __init__(self, in_dim, out_dim, k=8):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
        self.bias   = nn.Parameter(torch.zeros(k, out_dim))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        self.r = nn.Parameter(torch.ones(k, in_dim)  + torch.randn(k, in_dim)  * 0.10)
        self.s = nn.Parameter(torch.ones(k, out_dim) + torch.randn(k, out_dim) * 0.10)

    def forward(self, x):
        return F.linear(x * self.r.unsqueeze(0), self.weight) * self.s.unsqueeze(0) + self.bias.unsqueeze(0)

class TabMBlock(nn.Module):
    def __init__(self, dim, k=8, dropout=0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1  = TabMLinear(dim, dim, k=k)
        self.drop = nn.Dropout(dropout)
        self.fc2  = TabMLinear(dim, dim, k=k)

    def forward(self, x):
        return x + self.drop(self.fc2(self.drop(F.silu(self.fc1(self.norm(x))))))

class DarkFleetPLRTabM(nn.Module):
    def __init__(self, n_num, cat_cards, n_cls=18, k=8, d_hidden=384):
        super().__init__()
        self.k   = k
        self.plr = PeriodicEmbeddings(n_num, n_freqs=8, sigma=0.20, d_out=4)
        self.embs = nn.ModuleList([nn.Embedding(card + 1, min(20, max(4, int(round(card ** 0.5)) * 2))) for card in cat_cards])
        in_tot = n_num + n_num * 4 + sum(e.embedding_dim for e in self.embs)
        self.in_drop  = nn.Dropout(0.15)
        self.in_proj  = TabMLinear(in_tot, d_hidden, k=k)
        self.blocks   = nn.Sequential(TabMBlock(d_hidden, k, 0.25), TabMBlock(d_hidden, k, 0.25), TabMBlock(d_hidden, k, 0.20))
        self.out_norm = nn.LayerNorm(d_hidden)
        self.head     = TabMLinear(d_hidden, n_cls, k=k)

    def forward(self, x_num, x_cat):
        cat_v = torch.cat([emb(x_cat[:, i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.embs)], dim=-1)
        x = self.in_drop(torch.cat([x_num, self.plr(x_num), cat_v], dim=-1)).unsqueeze(1).expand(-1, self.k, -1)
        return self.head(self.out_norm(self.blocks(F.silu(self.in_proj(x)))))

# 5. Train 2 Seeds x 5 Folds entirely in RTX 4050 VRAM (~4-6 min total)
splits   = list(GroupKFold(n_splits=5).split(X_num_tr, y, groups=spatial_groups))
counts   = np.bincount(y, minlength=n_cls)
cls_w    = (len(y) / (n_cls * np.maximum(counts, 1))).astype(np.float32)
cls_w_nn = (cls_w ** 0.55); cls_w_nn = (cls_w_nn / cls_w_nn.mean()).astype(np.float32)
cls_w_t  = torch.from_numpy(cls_w_nn).to(DEVICE)
sample_w = (clean_w * w_dom).astype(np.float32)

SEEDS  = [1501, 2027]
EPOCHS = 32
BS_SUP = 256
BS_BOB = 128
K_HEAD = 8

oof_all = np.zeros((len(y), n_cls), dtype=np.float64)
pt_all  = np.zeros((len(X_num_te), n_cls), dtype=np.float64)

for fold, (tr_i, va_i) in enumerate(splits):
    t_f = time.time()
    Z_tr, Z_va, Z_te = fit_transform_robust_arcsinh(X_num_tr[tr_i], X_num_tr[va_i], X_num_te)
    n_feat = Z_tr.shape[1]

    # Pin fold directly in VRAM (~50 MB total -> zero CPU overhead!)
    Z_tr_g = torch.from_numpy(Z_tr).to(DEVICE); C_tr_g = torch.from_numpy(X_cat_tr[tr_i]).to(DEVICE)
    y_tr_g = torch.from_numpy(y[tr_i]).to(DEVICE); w_tr_g = torch.from_numpy(sample_w[tr_i]).to(DEVICE)
    Z_va_g = torch.from_numpy(Z_va).to(DEVICE); C_va_g = torch.from_numpy(X_cat_tr[va_i]).to(DEVICE)
    Z_te_g = torch.from_numpy(Z_te).to(DEVICE); C_te_g = torch.from_numpy(X_cat_te).to(DEVICE)
    Z_bb_g = Z_te_g[bob_idx]; C_bb_g = C_te_g[bob_idx]
    P_bb_g = torch.from_numpy(P_bob_sel).to(DEVICE); W_bb_g = torch.from_numpy(W_bob_sel).to(DEVICE)
    y_va_np = y[va_i]

    va_fold_acc = np.zeros((len(va_i), n_cls), dtype=np.float64)
    te_fold_acc = np.zeros((len(X_num_te), n_cls), dtype=np.float64)

    for seed in SEEDS:
        torch.manual_seed(seed + fold); torch.cuda.manual_seed_all(seed + fold)
        model  = DarkFleetPLRTabM(n_feat, cat_cards, n_cls=n_cls, k=K_HEAD, d_hidden=384).to(DEVICE)
        opt    = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2.5e-2)
        scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

        n_tr = len(tr_i); n_bob = len(bob_idx)
        steps_ep = int(np.ceil(n_tr / BS_SUP)); tot_steps = EPOCHS * steps_ep; warm = 3 * steps_ep
        step_c = 0; top2 = []

        for ep in range(EPOCHS):
            model.train()
            perm_tr  = torch.randperm(n_tr, device=DEVICE)
            perm_bob = torch.randperm(n_bob, device=DEVICE)
            b_ptr = 0
            for st in range(0, n_tr, BS_SUP):
                step_c += 1
                lr_now = 2.0e-3 * (step_c / max(warm, 1)) if step_c <= warm else 3e-5 + 0.5 * (2.0e-3 - 3e-5) * (1.0 + np.cos(np.pi * (step_c - warm) / max(tot_steps - warm, 1)))
                for pg in opt.param_groups: pg['lr'] = lr_now

                idx_s = perm_tr[st:st + BS_SUP]
                xn = Z_tr_g[idx_s] + torch.randn_like(Z_tr_g[idx_s]) * 0.03
                xc = C_tr_g[idx_s]; yb = y_tr_g[idx_s]; wb = w_tr_g[idx_s]

                if b_ptr + BS_BOB > n_bob:
                    perm_bob = torch.randperm(n_bob, device=DEVICE); b_ptr = 0
                idx_b = perm_bob[b_ptr:b_ptr + BS_BOB]; b_ptr += BS_BOB
                xbn = Z_bb_g[idx_b] + torch.randn_like(Z_bb_g[idx_b]) * 0.02
                xbc = C_bb_g[idx_b]; pbs = P_bb_g[idx_b]; wbs = W_bb_g[idx_b]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=USE_AMP):
                    lg_s = model(xn, xc)    # (B, K, C)
                    lg_b = model(xbn, xbc)  # (Bb, K, C)

                lg_sf = lg_s.float(); lg_bf = lg_b.float()
                B_now = lg_sf.shape[0]
                loss_k = F.cross_entropy(
                    lg_sf.reshape(B_now * K_HEAD, n_cls),
                    yb.unsqueeze(1).expand(B_now, K_HEAD).reshape(B_now * K_HEAD),
                    weight=cls_w_t, label_smoothing=0.04, reduction='none'
                ).reshape(B_now, K_HEAD).mean(dim=1)
                loss_sup = (loss_k * wb).mean()

                T_kd = 1.5
                p_t  = torch.softmax(torch.log(pbs.clamp(min=1e-7)) / T_kd, dim=-1).unsqueeze(1).expand(-1, K_HEAD, -1)
                kl_k = F.kl_div(F.log_softmax(lg_bf / T_kd, dim=-1), p_t, reduction='none').sum(dim=-1).mean(dim=1)
                loss = loss_sup + 0.45 * (kl_k * wbs).mean() * (T_kd * T_kd)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt)
                scaler.update()

            if ep >= 8:
                model.eval()
                with torch.no_grad():
                    pv = np.zeros((len(va_i), n_cls), dtype=np.float64)
                    for st in range(0, len(va_i), 512):
                        with torch.amp.autocast('cuda', enabled=USE_AMP):
                            lg = model(Z_va_g[st:st+512], C_va_g[st:st+512])
                        pv[st:st+512] = torch.softmax(lg.float(), dim=-1).mean(dim=1).cpu().numpy()
                vf1 = fast_macro_f1(y_va_np, pv.argmax(1), n_cls)
                if len(top2) < 2 or vf1 > top2[-1][0]:
                    top2.append((vf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
                    top2.sort(key=lambda x: -x[0]); top2 = top2[:2]

        model.eval()
        with torch.no_grad():
            for _, sd in top2:
                model.load_state_dict({k: v.to(DEVICE) for k, v in sd.items()})
                for st in range(0, len(va_i), 512):
                    with torch.amp.autocast('cuda', enabled=USE_AMP):
                        lg = model(Z_va_g[st:st+512], C_va_g[st:st+512])
                    va_fold_acc[st:st+512] += torch.softmax(lg.float(), dim=-1).mean(dim=1).cpu().numpy() / (len(SEEDS) * len(top2))
                for st in range(0, len(X_num_te), 512):
                    with torch.amp.autocast('cuda', enabled=USE_AMP):
                        lg = model(Z_te_g[st:st+512], C_te_g[st:st+512])
                    te_fold_acc[st:st+512] += torch.softmax(lg.float(), dim=-1).mean(dim=1).cpu().numpy() / (len(SEEDS) * len(top2))
        del model, opt, scaler, top2

    oof_all[va_i] = va_fold_acc
    pt_all       += te_fold_acc / 5.0
    print(f"  [Fold {fold+1}/5] 2-Seed PLR-TabM Macro-F1={fast_macro_f1(y_va_np, va_fold_acc.argmax(1), n_cls):.5f} | NLL={log_loss(y_va_np, norm_p(va_fold_acc)):.5f} | {time.time()-t_f:.1f}s")
    del Z_tr_g, C_tr_g, y_tr_g, w_tr_g, Z_va_g, C_va_g, Z_te_g, C_te_g, Z_bb_g, C_bb_g, P_bb_g, W_bb_g
    torch.cuda.empty_cache(); gc.collect()

print(f"\n>>> [v15c PLR-TabM COMPLETE] OOF Macro-F1={fast_macro_f1(y, oof_all.argmax(1), n_cls):.5f} | NLL={log_loss(y, norm_p(oof_all)):.5f} | Total={(time.time()-T_START)/60:.1f} min")
np.savez(os.path.join(CACHE, 'v15c_plr_tabm_oof_pt.npz'), oof=oof_all, pt=pt_all)
print("Saved cache_v1/v15c_plr_tabm_oof_pt.npz")
