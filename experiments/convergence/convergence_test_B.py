#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Convergence order test for Deep Picard on 2D circle, Setting A.
Usage:
  python convergence_test.py --ds 5e-3 --mc 16 --tag ds5e-3_mc16
"""
import argparse, os, sys

# ---- Parse args BEFORE heavy imports so --help is fast ----
parser = argparse.ArgumentParser()
parser.add_argument('--ds', type=float, required=True)
parser.add_argument('--mc', type=int, required=True)
parser.add_argument('--tag', type=str, required=True)
parser.add_argument('--picard_iters', type=int, default=10)
parser.add_argument('--eta', type=float, default=0.6)
args = parser.parse_args()

import math, numpy as np, torch, torch.nn as nn, torch.optim as optim
from dataclasses import dataclass
from typing import Literal, Tuple
from scipy.special import gamma, betaincinv
from tqdm import tqdm

# ============================================================
# Geometry / utilities
# ============================================================
def inside_unit_disk_np(x):
    return np.sum(x*x, axis=-1) < 1.0

def sample_uniform_in_unit_disk(batch, rng):
    U = rng.random(batch); V = rng.random(batch)
    r = np.sqrt(U); th = 2*math.pi*V
    return np.stack([r*np.cos(th), r*np.sin(th)], axis=-1).astype(np.float64)

def sample_uniform_time(batch, T, rng):
    t = np.maximum(rng.random(batch)*T, 1e-8)
    return t.astype(np.float64)

# ============================================================
# Exact solution
# ============================================================
def phi_np(x, alpha):
    r2 = np.sum(x*x, axis=-1); v = 1.0-r2
    out = np.zeros_like(v); m = v>0; out[m] = v[m]**(alpha/2); return out

def phi_torch(x, alpha):
    r2 = torch.sum(x*x, dim=-1); v = 1.0-r2
    return torch.where(v>0, torch.pow(v, alpha/2), torch.zeros_like(v))

def C_2_alpha(alpha):
    return (2**alpha)*(gamma(1+alpha/2)**2)

def exact_u_np(t, x, alpha, beta):
    ph = phi_np(x, alpha); out = np.zeros_like(ph); m = t>0
    out[m] = (t[m]**beta)*ph[m]; return out


def fB_torch(t, u, x, alpha, beta, kappa):
    ph = phi_torch(x, alpha); out = torch.zeros_like(ph); m = (t>0)&(ph>0)
    if m.any():
        out[m] = kappa*(u[m]-u[m]**3)+float(gamma(beta+1))*ph[m]+(t[m]**beta)*float(C_2_alpha(alpha))-kappa*((t[m]**beta)*ph[m]-(t[m]**(3*beta))*(ph[m]**3))
    return out
def fA_torch(t, u, x, alpha, beta, lam):
    ph = phi_torch(x, alpha); out = torch.zeros_like(ph); m = (t>0)&(ph>0)
    if m.any():
        out[m] = lam*(u[m]**2)+float(gamma(beta+1))*ph[m]+(t[m]**beta)*float(C_2_alpha(alpha))-lam*(t[m]**(2*beta))*(ph[m]**2)
    return out

# ============================================================
# Stable samplers & WoS
# ============================================================
def sample_positive_stable_subordinator(beta, rng, size):
    U = rng.uniform(0, math.pi, size); E = rng.exponential(size=size)
    sinb = np.sin(beta*U); sinu = np.maximum(np.sin(U), 1e-16)
    sin1b = np.sin((1-beta)*U)
    return sinb/(sinu**(1/beta))*(sin1b/E)**((1-beta)/beta)

def mean_exit_time_constant(n, alpha):
    return gamma(n/2)/(2**alpha*gamma(1+alpha/2)*gamma((n+alpha)/2))

def H_transform(U, alpha, r):
    z = betaincinv(1-alpha/2, alpha/2, 1-U)
    return r/np.sqrt(1-z)

def sample_wos_jump_2d(alpha, r, rng, size):
    U = rng.random(size); rho = H_transform(U, alpha, r).astype(np.float64)
    theta = rng.uniform(0, 2*math.pi, size)
    return np.stack([np.cos(theta)*rho, np.sin(theta)*rho], axis=-1)

# ============================================================
# Network
# ============================================================
class ValueNet(nn.Module):
    def __init__(self, hidden=128, blocks=3, alpha=1.5):
        super().__init__()
        self.alpha = alpha
        self.fc_in = nn.Linear(3, hidden); self.act = nn.Tanh()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,hidden)) for _ in range(blocks)])
        self.fc_out = nn.Linear(hidden, 1)
    def forward(self, tx):
        x = tx[:,1:]; bc = phi_torch(x, self.alpha)
        h = self.act(self.fc_in(tx))
        for blk in self.blocks: h = self.act(h+blk(h))
        return self.fc_out(h)*bc[:,None]

class ZeroNet(nn.Module):
    def forward(self, tx):
        return torch.zeros((tx.shape[0],1), device=tx.device, dtype=tx.dtype)

# ============================================================
# Config
# ============================================================
@dataclass
class TrainConfig:
    alpha: float = 1.5; beta: float = 0.6; lam: float = 1.0
    T: float = 1.0; ds: float = args.ds; n: int = 2
    picard_iters: int = args.picard_iters; picard_relax_eta: float = args.eta
    mc_paths_per_point: int = args.mc
    label_batch_points: int = 256; max_steps_factor: float = 6.0
    points_per_picard: int = 32768; train_batch_size: int = 512
    inner_steps: int = 8000; lr: float = 1e-4
    hidden: int = 128; blocks: int = 3
    grid_n: int = 201; grid_extent: float = 0.95
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir: str = f"results_conv_{args.tag}"

cfg = TrainConfig()

# ============================================================
# Path simulation
# ============================================================
def simulate_paths(t0, x0, cfg, rng):
    B = t0.shape[0]; alpha, beta, ds = cfg.alpha, cfg.beta, cfg.ds
    c_exit = mean_exit_time_constant(cfg.n, alpha); r = (ds/c_exit)**(1/alpha)
    max_steps = int(cfg.max_steps_factor*cfg.T/ds)+50
    X = x0.copy(); Y = np.zeros(B, dtype=np.float64)
    t_path = np.zeros((B, max_steps), dtype=np.float64)
    x_path = np.zeros((B, max_steps, 2), dtype=np.float64)
    mask = np.zeros((B, max_steps), dtype=bool)
    term_type = np.zeros(B, dtype=np.int32)
    term_t = np.zeros(B, dtype=np.float64)
    term_x = np.zeros((B,2), dtype=np.float64)
    alive = np.ones(B, dtype=bool)
    for k in range(max_steps):
        if not np.any(alive): break
        idx = np.where(alive)[0]; m = idx.size
        dY = (ds**(1/beta))*sample_positive_stable_subordinator(beta, rng, m)
        Y_new = Y[idx]+dY
        dX = sample_wos_jump_2d(alpha, r, rng, m)
        X_new = X[idx]+dX
        ok_time = Y_new<t0[idx]; ok_space = inside_unit_disk_np(X_new)
        ok = ok_time & ok_space
        acc = idx[ok]
        if acc.size>0:
            t_path[acc,k] = t0[acc]-Y_new[ok]; x_path[acc,k,:] = X_new[ok]
            mask[acc,k] = True; X[acc] = X_new[ok]; Y[acc] = Y_new[ok]
        rej_mask = ~ok; rej_idx = idx[rej_mask]
        if rej_idx.size>0:
            time_fail = ~ok_time[rej_mask]
            if np.any(time_fail):
                rr = rej_idx[time_fail]; term_type[rr]=1; term_t[rr]=0; term_x[rr]=X[rr]
            space_fail = ok_time[rej_mask] & (~ok_space[rej_mask])
            if np.any(space_fail):
                rr = rej_idx[space_fail]; term_type[rr]=2
                term_t[rr] = t0[rr]-Y_new[rej_mask][space_fail]
                term_x[rr] = X_new[rej_mask][space_fail]
        alive[rej_idx] = False
    return t_path, x_path, mask, term_type, term_t, term_x

# ============================================================
# Label generation
# ============================================================
@torch.no_grad()
def compute_labels_mc(u_prev, t0, x0, cfg, rng):
    device = cfg.device; B = t0.shape[0]; M = cfg.mc_paths_per_point
    u_prev.eval(); y_accum = np.zeros(B, dtype=np.float64)
    for _ in range(M):
        t_path, x_path, mask, term_type, term_t, term_x = simulate_paths(t0, x0, cfg, rng)
        K2 = t_path.shape[1]
        payoff = np.zeros(B, dtype=np.float64)
        # u0=0, g=0 => payoff stays 0
        mask_flat = mask.reshape(-1)
        if np.any(mask_flat):
            t_flat_np = t_path.reshape(-1)[mask_flat]
            x_flat_np = x_path.reshape(-1,2)[mask_flat]
            batch_idx = (np.nonzero(mask_flat)[0]//K2).astype(np.int64)
            tx_flat = torch.from_numpy(np.concatenate([t_flat_np[:,None], x_flat_np],1)).to(device, dtype=torch.float32)
            u_flat = u_prev(tx_flat).squeeze(-1)
            f_flat = fB_torch(tx_flat[:,0], u_flat, tx_flat[:,1:], cfg.alpha, cfg.beta, 1.0)
            contrib = (f_flat*cfg.ds).float()
            rhs = torch.zeros(B, device=device, dtype=torch.float32)
            rhs.index_add_(0, torch.from_numpy(batch_idx).to(device), contrib)
            rhs_np = rhs.cpu().numpy().astype(np.float64)
        else:
            rhs_np = np.zeros(B, dtype=np.float64)
        y_accum += payoff+rhs_np
    y = y_accum/M
    eta = cfg.picard_relax_eta
    if eta < 1.0:
        tx0 = torch.from_numpy(np.concatenate([t0[:,None], x0],1)).to(device, dtype=torch.float32)
        u0_prev = u_prev(tx0).squeeze(-1).detach().cpu().numpy().astype(np.float64)
        y = (1-eta)*u0_prev + eta*y
    return y

def generate_labels(u_prev, t_all, x_all, cfg, rng):
    N = t_all.shape[0]; y = np.zeros(N, dtype=np.float64)
    bs = cfg.label_batch_points
    for i in tqdm(range(0, N, bs), desc="labeling", leave=False):
        j = min(i+bs, N); y[i:j] = compute_labels_mc(u_prev, t_all[i:j], x_all[i:j], cfg, rng)
    return y

# ============================================================
# Training
# ============================================================
def supervised_train(u_init, t_train, x_train, y_train, cfg):
    device = cfg.device
    model = ValueNet(hidden=cfg.hidden, blocks=cfg.blocks, alpha=cfg.alpha).to(device)
    if isinstance(u_init, ValueNet): model.load_state_dict(u_init.state_dict())
    opt = optim.Adam(model.parameters(), lr=cfg.lr)
    N = t_train.shape[0]; bs = cfg.train_batch_size
    t_t = torch.from_numpy(t_train).to(device, dtype=torch.float32)
    x_t = torch.from_numpy(x_train).to(device, dtype=torch.float32)
    y_t = torch.from_numpy(y_train).to(device, dtype=torch.float32)
    model.train()
    for step in range(1, cfg.inner_steps+1):
        idx = torch.randint(0, N, (bs,), device=device)
        tx = torch.cat([t_t[idx,None], x_t[idx]], dim=1)
        loss = torch.mean((model(tx).squeeze(-1)-y_t[idx])**2)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

# ============================================================
# Error metrics
# ============================================================
@torch.no_grad()
def compute_slice_rmse(model, cfg, t_val):
    model.eval(); n = cfg.grid_n; ext = cfg.grid_extent
    xs = np.linspace(-ext, ext, n)
    X1, X2 = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([X1.ravel(), X2.ravel()], axis=-1)
    inside = inside_unit_disk_np(pts); pts_in = pts[inside]; N_in = pts_in.shape[0]
    if N_in == 0: return 0.0
    t_arr = np.full(N_in, t_val, dtype=np.float64)
    tx = np.concatenate([t_arr[:,None], pts_in], axis=1)
    u_pred = model(torch.from_numpy(tx).to(cfg.device, dtype=torch.float32)).squeeze(-1).cpu().numpy().astype(np.float64)
    u_ex = exact_u_np(t_arr, pts_in, cfg.alpha, cfg.beta)
    return float(np.sqrt(np.mean((u_pred-u_ex)**2)))

@torch.no_grad()
def compute_spacetime_rmse(model, cfg, rng):
    model.eval(); t_vals = np.linspace(0.1, 1.0, 10)
    all_pred, all_exact = [], []
    for tv in t_vals:
        x_pts = sample_uniform_in_unit_disk(1000, rng)
        t_arr = np.full(1000, tv, dtype=np.float64)
        tx = np.concatenate([t_arr[:,None], x_pts], axis=1)
        u_pred = model(torch.from_numpy(tx).to(cfg.device, dtype=torch.float32)).squeeze(-1).cpu().numpy().astype(np.float64)
        all_pred.append(u_pred); all_exact.append(exact_u_np(t_arr, x_pts, cfg.alpha, cfg.beta))
    return float(np.sqrt(np.mean((np.concatenate(all_pred)-np.concatenate(all_exact))**2)))

# ============================================================
# Main
# ============================================================
def main():
    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.manual_seed(0); np_rng = np.random.default_rng(1234)
    eval_rng = np.random.default_rng(9999)

    print(f"=== Convergence test: ds={cfg.ds}, M={cfg.mc_paths_per_point}, eta={cfg.picard_relax_eta}, K={cfg.picard_iters} ===")
    print(f"device={cfg.device}, out_dir={cfg.out_dir}")

    u_prev = ZeroNet().to(cfg.device)
    for k in range(cfg.picard_iters):
        print(f"\n--- Picard {k+1}/{cfg.picard_iters} ---")
        t_train = sample_uniform_time(cfg.points_per_picard, cfg.T, np_rng)
        x_train = sample_uniform_in_unit_disk(cfg.points_per_picard, np_rng)
        y_train = generate_labels(u_prev, t_train, x_train, cfg, np_rng)
        u_init = u_prev if isinstance(u_prev, ValueNet) else ValueNet(hidden=cfg.hidden, blocks=cfg.blocks, alpha=cfg.alpha).to(cfg.device)
        u_prev = supervised_train(u_init, t_train, x_train, y_train, cfg)
        s_rmse = compute_slice_rmse(u_prev, cfg, cfg.T)
        st_rmse = compute_spacetime_rmse(u_prev, cfg, eval_rng)
        print(f"  Slice RMSE = {s_rmse:.6e}, Spacetime RMSE = {st_rmse:.6e}")
    
    # Save final results
    torch.save(u_prev.state_dict(), os.path.join(cfg.out_dir, "model_final.pt"))
    print(f"\nFINAL: ds={cfg.ds}, M={cfg.mc_paths_per_point}, Slice RMSE={s_rmse:.6e}, Spacetime RMSE={st_rmse:.6e}")

if __name__ == "__main__":
    main()
