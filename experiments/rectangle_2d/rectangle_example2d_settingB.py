# rectangle_example2d_settingB.py
# -*- coding: utf-8 -*-
"""
Deep Picard solver for 2D nonlinear space-time fractional PDE
on the rectangular domain Omega = (-1,1)^2.
Setting B: cubic nonlinearity f_B = kappa*(u - u^3) + manufactured terms.

Exact solution: u_ex(t,x) = t^beta * phi_R(x)
where phi_R(x) = (1-x1^2)_+^2 * (1-x2^2)_+^2.

Hard boundary constraint: u_theta(t,x) = phi_R(x) * v_theta(t,x).
"""

from __future__ import annotations
import os, math
from dataclasses import dataclass
from typing import Tuple, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from scipy.special import gamma, betaincinv
from scipy.interpolate import RegularGridInterpolator
from tqdm import tqdm


# ============================================================
# 0) Geometry / utilities
# ============================================================

def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def inside_rectangle_np(x: np.ndarray, a: float = 1.0, b: float = 1.0) -> np.ndarray:
    return (np.abs(x[..., 0]) < a) & (np.abs(x[..., 1]) < b)


def sample_uniform_in_rectangle(batch: int, rng: np.random.Generator,
                                 a: float = 1.0, b: float = 1.0) -> np.ndarray:
    x1 = rng.uniform(-a, a, size=batch)
    x2 = rng.uniform(-b, b, size=batch)
    return np.stack([x1, x2], axis=-1).astype(np.float64)


def sample_uniform_time(batch: int, T: float, rng: np.random.Generator) -> np.ndarray:
    t = rng.random(batch) * T
    t = np.maximum(t, 1e-8)
    return t.astype(np.float64)


# ============================================================
# 1) Spatial profile phi_R and exact solution
# ============================================================

def phi_R_np(x: np.ndarray) -> np.ndarray:
    """phi_R(x) = (1 - x1^2)_+^2 * (1 - x2^2)_+^2"""
    v1 = np.maximum(1.0 - x[..., 0] ** 2, 0.0)
    v2 = np.maximum(1.0 - x[..., 1] ** 2, 0.0)
    return (v1 ** 2) * (v2 ** 2)


def phi_R_torch(x: torch.Tensor) -> torch.Tensor:
    v1 = torch.clamp(1.0 - x[..., 0] ** 2, min=0.0)
    v2 = torch.clamp(1.0 - x[..., 1] ** 2, min=0.0)
    return (v1 ** 2) * (v2 ** 2)


def exact_u_np(t: np.ndarray, x: np.ndarray, beta: float) -> np.ndarray:
    ph = phi_R_np(x)
    out = np.zeros_like(ph)
    m = t > 0.0
    out[m] = (t[m] ** beta) * ph[m]
    return out


# ============================================================
# 2) Fractional Laplacian normalization constant
# ============================================================

def frac_lap_const_2d(alpha: float) -> float:
    """c_{2,alpha} = 2^alpha * (alpha/2) * Gamma(1+alpha/2) / (pi * Gamma(1-alpha/2))"""
    s = alpha / 2.0
    return (2.0 ** alpha) * s * gamma(1.0 + s) / (math.pi * gamma(1.0 - s))


# ============================================================
# 3) Precompute q_{alpha,R}(x) = (-Delta)^{alpha/2} phi_R(x)
# ============================================================

def _dist_to_rect_boundary(x1: float, x2: float, cos_th: np.ndarray, sin_th: np.ndarray,
                            a: float = 1.0, b: float = 1.0) -> np.ndarray:
    """Distance from (x1,x2) to boundary of [-a,a]x[-b,b] in directions (cos_th, sin_th)."""
    n = cos_th.shape[0]
    d = np.full(n, np.inf)
    # right wall x1 = a
    m = cos_th > 1e-14
    d[m] = np.minimum(d[m], (a - x1) / cos_th[m])
    # left wall x1 = -a
    m = cos_th < -1e-14
    d[m] = np.minimum(d[m], (-a - x1) / cos_th[m])
    # top wall x2 = b
    m = sin_th > 1e-14
    d[m] = np.minimum(d[m], (b - x2) / sin_th[m])
    # bottom wall x2 = -b
    m = sin_th < -1e-14
    d[m] = np.minimum(d[m], (-b - x2) / sin_th[m])
    return d


def _compute_q_on_grid_single_res(alpha: float, xs: np.ndarray,
                                    quad_n: int, n_theta: int) -> np.ndarray:
    """Compute q on evaluation grid xs with a single quadrature resolution.
    Uses h-grid centered at 0 for correct PV symmetry.
    Returns flattened q values (grid_n^2,).
    """
    c = frac_lap_const_2d(alpha)
    L = 2.0
    grid_n = xs.size

    if quad_n % 2 == 0:
        quad_n += 1
    hh = np.linspace(-L, L, quad_n)
    dh = hh[1] - hh[0]
    H1q, H2q = np.meshgrid(hh, hh, indexing='ij')
    H1f = H1q.ravel()
    H2f = H2q.ravel()
    r2_h = H1f ** 2 + H2f ** 2
    Q = H1f.size

    exp = 1.0 + alpha / 2.0
    kernel = np.zeros(Q, dtype=np.float64)
    nz = r2_h > 0
    kernel[nz] = 1.0 / (r2_h[nz] ** exp)

    # Tail: integral over R^2 \ [-L,L]^2
    dth = 2.0 * math.pi / n_theta
    theta = np.linspace(dth / 2, 2 * math.pi - dth / 2, n_theta)
    cos_th = np.cos(theta)
    sin_th = np.sin(theta)
    d_box = _dist_to_rect_boundary(0.0, 0.0, cos_th, sin_th, a=L, b=L)
    tail_factor = (1.0 / alpha) * np.sum(d_box ** (-alpha)) * dth

    X1e, X2e = np.meshgrid(xs, xs, indexing='ij')
    X1ef = X1e.ravel()
    X2ef = X2e.ravel()
    P = X1ef.size
    phi_x = phi_R_np(np.stack([X1ef, X2ef], axis=-1))

    # Exterior integral per eval point (exact via angle integration)
    ext_int = np.zeros(P)
    for i in range(P):
        d = _dist_to_rect_boundary(X1ef[i], X2ef[i], cos_th, sin_th)
        ext_int[i] = (1.0 / alpha) * np.sum(d ** (-alpha)) * dth

    # Interior PV integral with h-grid
    chunk = max(1, min(P, 64))
    pv_int = np.zeros(P)

    for i0 in range(0, P, chunk):
        i1 = min(i0 + chunk, P)
        nc = i1 - i0
        Y1 = X1ef[i0:i1, None] + H1f[None, :]
        Y2 = X2ef[i0:i1, None] + H2f[None, :]
        phi_y = phi_R_np(np.stack([Y1.ravel(), Y2.ravel()], axis=-1)).reshape(nc, Q)
        in_omega = (np.abs(Y1) < 1.0) & (np.abs(Y2) < 1.0)
        diff = phi_x[i0:i1, None] - phi_y
        integrand = np.where(in_omega, diff * kernel[None, :], 0.0)
        pv_int[i0:i1] = np.sum(integrand, axis=1) * dh * dh

    return c * (pv_int + phi_x * ext_int)


def precompute_q_alpha_R(alpha: float, grid_n: int = 51, quad_n: int = 201,
                          n_theta: int = 512) -> RegularGridInterpolator:
    """Precompute q_{alpha,R}(x) with Richardson extrapolation for high accuracy.

    Computes q with quad_n and 2*quad_n resolutions, then extrapolates
    assuming O(h^p) convergence with p ≈ 0.5 (empirically verified).
    """
    xs = np.linspace(-0.99, 0.99, grid_n)

    print(f"  Precomputing q_{{alpha,R}} on {grid_n}x{grid_n} grid (alpha={alpha}) ...")
    print(f"    Richardson extrapolation: quad_n={quad_n} and {2*quad_n}")

    # Coarse resolution
    q_coarse = _compute_q_on_grid_single_res(alpha, xs, quad_n, n_theta)
    # Fine resolution (2x)
    q_fine = _compute_q_on_grid_single_res(alpha, xs, 2 * quad_n, n_theta)

    # Richardson extrapolation with p=0.5 (empirically verified convergence order)
    # q_exact ≈ (2^p * q_fine - q_coarse) / (2^p - 1)
    p = 0.5
    r = 2.0 ** p  # = sqrt(2)
    q_extrap = (r * q_fine - q_coarse) / (r - 1.0)

    q_vals = q_extrap.reshape(grid_n, grid_n)
    interp = RegularGridInterpolator((xs, xs), q_vals, method='linear',
                                      bounds_error=False, fill_value=0.0)
    print(f"  q_{{alpha,R}} precomputed. Range: [{q_vals.min():.6f}, {q_vals.max():.6f}]")
    return interp


def q_alpha_R_eval(x: np.ndarray, interp: RegularGridInterpolator) -> np.ndarray:
    """Evaluate q_{alpha,R} at points x (N,2) using precomputed interpolator."""
    return interp(x)


# ============================================================
# 4) Forcing term
# ============================================================

def fR_np(t: np.ndarray, u: np.ndarray, x: np.ndarray,
          beta: float, kappa: float, q_interp: RegularGridInterpolator) -> np.ndarray:
    """f_B(t,u,x) = kappa*(u-u^3) + Gamma(beta+1)*phi_R(x) + t^beta*q_{alpha,R}(x)
                   - kappa*(t^beta*phi_R(x) - t^{3beta}*phi_R(x)^3)"""
    ph = phi_R_np(x)
    q = q_alpha_R_eval(x, q_interp)
    out = np.zeros_like(ph)
    m = (t > 0.0) & (ph > 0.0)
    if np.any(m):
        out[m] = (
            kappa * (u[m] - u[m] ** 3)
            + gamma(beta + 1.0) * ph[m]
            + (t[m] ** beta) * q[m]
            - kappa * ((t[m] ** beta) * ph[m] - (t[m] ** (3.0 * beta)) * (ph[m] ** 3))
        )
    return out


class QAlphaRTorch:
    """Wraps the numpy interpolator for use in torch computations."""
    def __init__(self, interp: RegularGridInterpolator):
        self.interp = interp

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.detach().cpu().numpy().astype(np.float64)
        q_np = self.interp(x_np)
        return torch.from_numpy(q_np).to(device=x.device, dtype=x.dtype)


def fR_torch(t: torch.Tensor, u: torch.Tensor, x: torch.Tensor,
             beta: float, kappa: float, q_torch: QAlphaRTorch) -> torch.Tensor:
    ph = phi_R_torch(x)
    q = q_torch(x)
    out = torch.zeros_like(ph)
    m = (t > 0) & (ph > 0)
    if m.any():
        out[m] = (
            kappa * (u[m] - u[m] ** 3)
            + float(gamma(beta + 1.0)) * ph[m]
            + (t[m] ** beta) * q[m]
            - kappa * ((t[m] ** beta) * ph[m] - (t[m] ** (3.0 * beta)) * (ph[m] ** 3))
        )
    return out


# ============================================================
# 5) Stable samplers
# ============================================================

def sample_positive_stable_subordinator(beta: float, rng: np.random.Generator, size: int) -> np.ndarray:
    U = rng.uniform(0.0, math.pi, size=size)
    E = rng.exponential(size=size)
    sinb = np.sin(beta * U)
    sinu = np.maximum(np.sin(U), 1e-16)
    sin1b = np.sin((1.0 - beta) * U)
    left = sinb / (sinu ** (1.0 / beta))
    right = (sin1b / E) ** ((1.0 - beta) / beta)
    return left * right


# ============================================================
# 6) WOS / ball-chain (same jump kernel, rectangle exit check)
# ============================================================

def mean_exit_time_constant(n: int, alpha: float) -> float:
    return gamma(n / 2.0) / (2.0 ** alpha * gamma(1.0 + alpha / 2.0) * gamma((n + alpha) / 2.0))


def H_transform(U: np.ndarray, alpha: float, r: float) -> np.ndarray:
    k = 1.0 - U
    a = 1.0 - alpha / 2.0
    b = alpha / 2.0
    z = betaincinv(a, b, k)
    return r / np.sqrt(1.0 - z)


def sample_wos_jump_2d(alpha: float, r: float, rng: np.random.Generator, size: int) -> np.ndarray:
    U = rng.random(size=size)
    rho = H_transform(U, alpha, r).astype(np.float64)
    theta = rng.uniform(0.0, 2.0 * math.pi, size=size)
    return np.stack([np.cos(theta) * rho, np.sin(theta) * rho], axis=-1)


# ============================================================
# 7) Neural network with hard boundary constraint
# ============================================================

class ValueNet(nn.Module):
    """
    Residual MLP for u(t,x1,x2). Input dim=3.
    Hard BC: u_theta(t,x) = phi_R(x) * v_theta(t,x).
    """
    def __init__(self, hidden=128, blocks=3):
        super().__init__()
        self.fc_in = nn.Linear(3, hidden)
        self.act = nn.Tanh()
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
            for _ in range(blocks)
        ])
        self.fc_out = nn.Linear(hidden, 1)

    def forward(self, tx: torch.Tensor) -> torch.Tensor:
        x = tx[:, 1:]  # (B, 2)
        bc = phi_R_torch(x)  # (B,)
        h = self.act(self.fc_in(tx))
        for blk in self.blocks:
            h = self.act(h + blk(h))
        raw = self.fc_out(h)  # (B,1)
        return raw * bc[:, None]  # (B,1)


class ZeroNet(nn.Module):
    def forward(self, tx: torch.Tensor) -> torch.Tensor:
        return torch.zeros((tx.shape[0], 1), device=tx.device, dtype=tx.dtype)


# ============================================================
# 8) Config
# ============================================================

@dataclass
class TrainConfig:
    alpha: float = 1.5
    beta: float = 0.6
    kappa: float = 1.0
    T: float = 1.0
    ds: float = 2e-3
    n: int = 2

    picard_iters: int = 10
    picard_relax_eta: float = 0.5

    mc_paths_per_point: int = 16
    label_batch_points: int = 256
    max_steps_factor: float = 6.0

    points_per_picard: int = 8192 * 4
    train_batch_size: int = 512
    inner_steps: int = 8000
    lr: float = 1e-4

    hidden: int = 128
    blocks: int = 3

    # q_{alpha,R} precomputation
    q_grid_n: int = 101
    q_quad_n: int = 401
    q_n_theta: int = 512

    viz_every_picard: int = 1
    grid_n: int = 201
    grid_extent: float = 0.99

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir: str = "results_rect_2d_settingB"


CFG = TrainConfig()


# ============================================================
# 9) Path sampler: subordinator + WOS with rectangle domain
# ============================================================

def simulate_paths_given_start_np(
    t0: np.ndarray,
    x0: np.ndarray,
    cfg: TrainConfig,
    rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    B = t0.shape[0]
    alpha, beta, ds = cfg.alpha, cfg.beta, cfg.ds

    c_exit = mean_exit_time_constant(cfg.n, alpha)
    r = (ds / c_exit) ** (1.0 / alpha)

    max_steps = int(cfg.max_steps_factor * cfg.T / ds) + 50

    X = x0.copy()
    Y = np.zeros((B,), dtype=np.float64)

    t_path = np.zeros((B, max_steps), dtype=np.float64)
    x_path = np.zeros((B, max_steps, 2), dtype=np.float64)
    mask = np.zeros((B, max_steps), dtype=bool)

    term_type = np.zeros((B,), dtype=np.int32)
    term_t = np.zeros((B,), dtype=np.float64)
    term_x = np.zeros((B, 2), dtype=np.float64)

    alive = np.ones((B,), dtype=bool)

    for k in range(max_steps):
        if not np.any(alive):
            break

        idx = np.where(alive)[0]
        m = idx.size

        dY = (ds ** (1.0 / beta)) * sample_positive_stable_subordinator(beta, rng, size=m)
        Y_new = Y[idx] + dY

        dX = sample_wos_jump_2d(alpha, r, rng, size=m)
        X_new = X[idx] + dX

        ok_time = (Y_new < t0[idx])
        ok_space = inside_rectangle_np(X_new)
        ok = ok_time & ok_space

        acc = idx[ok]
        if acc.size > 0:
            t_phys = t0[acc] - Y_new[ok]
            t_path[acc, k] = t_phys
            x_path[acc, k, :] = X_new[ok]
            mask[acc, k] = True
            X[acc] = X_new[ok]
            Y[acc] = Y_new[ok]

        rej = idx[~ok]
        if rej.size > 0:
            rej_mask = ~ok
            rej_idx = idx[rej_mask]
            rej_Ynew = Y_new[rej_mask]
            rej_Xnew = X_new[rej_mask]
            rej_ok_time = ok_time[rej_mask]

            # time exit
            time_fail = ~rej_ok_time
            if np.any(time_fail):
                rr = rej_idx[time_fail]
                term_type[rr] = 1
                term_t[rr] = 0.0
                term_x[rr] = X[rr]

            # space exit
            rej_exit = rej_ok_time & (~ok_space[rej_mask])
            if np.any(rej_exit):
                rr = rej_idx[rej_exit]
                term_type[rr] = 2
                term_t[rr] = t0[rr] - rej_Ynew[rej_exit]
                term_x[rr] = rej_Xnew[rej_exit]

        alive[idx[~ok]] = False

    return t_path, x_path, mask, term_type, term_t, term_x


# ============================================================
# 10) Terminal payoff
# ============================================================

def u0_np(x: np.ndarray) -> np.ndarray:
    return np.zeros((x.shape[0],), dtype=np.float64)

def g_np(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.zeros((x.shape[0],), dtype=np.float64)


# ============================================================
# 11) Deep Picard: label generation
# ============================================================

@torch.no_grad()
def compute_labels_mc(
    u_prev: nn.Module,
    t0: np.ndarray,
    x0: np.ndarray,
    cfg: TrainConfig,
    rng: np.random.Generator,
    q_torch: QAlphaRTorch
) -> np.ndarray:
    device = cfg.device
    B = t0.shape[0]
    M = cfg.mc_paths_per_point

    u_prev.eval()
    y_accum = np.zeros((B,), dtype=np.float64)

    for _ in range(M):
        t_path, x_path, mask, term_type, term_t, term_x = simulate_paths_given_start_np(t0, x0, cfg, rng)
        B2, K = t_path.shape

        payoff = np.zeros((B,), dtype=np.float64)
        m_time = term_type == 1
        if np.any(m_time):
            payoff[m_time] = u0_np(term_x[m_time])
        m_exit = term_type == 2
        if np.any(m_exit):
            payoff[m_exit] = g_np(term_t[m_exit], term_x[m_exit])

        mask_flat = mask.reshape(-1)
        if np.any(mask_flat):
            t_flat_np = t_path.reshape(-1)[mask_flat]
            x_flat_np = x_path.reshape(-1, 2)[mask_flat]

            flat_indices = np.nonzero(mask_flat)[0]
            batch_idx = (flat_indices // K).astype(np.int64)

            t_flat = torch.from_numpy(t_flat_np).to(device=device, dtype=torch.float32)
            x_flat = torch.from_numpy(x_flat_np).to(device=device, dtype=torch.float32)
            tx_flat = torch.cat([t_flat[:, None], x_flat], dim=1)

            u_flat = u_prev(tx_flat).squeeze(-1)

            f_flat = fR_torch(t_flat, u_flat, x_flat, cfg.beta, cfg.kappa, q_torch)

            contrib = (f_flat * cfg.ds).to(dtype=torch.float32)

            rhs = torch.zeros((B,), device=device, dtype=torch.float32)
            rhs.index_add_(0, torch.from_numpy(batch_idx).to(device=device), contrib)
            rhs_np = rhs.detach().cpu().numpy().astype(np.float64)
        else:
            rhs_np = np.zeros((B,), dtype=np.float64)

        y_accum += payoff + rhs_np

    y = y_accum / float(M)

    eta = cfg.picard_relax_eta
    if eta < 1.0:
        t_t = torch.from_numpy(t0).to(device=device, dtype=torch.float32)
        x_t = torch.from_numpy(x0).to(device=device, dtype=torch.float32)
        tx0 = torch.cat([t_t[:, None], x_t], dim=1)
        u0_prev = u_prev(tx0).squeeze(-1).detach().cpu().numpy().astype(np.float64)
        y = (1.0 - eta) * u0_prev + eta * y

    return y


def generate_dataset_labels(
    u_prev: nn.Module,
    t_all: np.ndarray,
    x_all: np.ndarray,
    cfg: TrainConfig,
    rng: np.random.Generator,
    q_torch: QAlphaRTorch
) -> np.ndarray:
    N = t_all.shape[0]
    y_all = np.zeros((N,), dtype=np.float64)
    bs = cfg.label_batch_points
    for i in tqdm(range(0, N, bs), desc="labeling", leave=False):
        j = min(i + bs, N)
        y_all[i:j] = compute_labels_mc(u_prev, t_all[i:j], x_all[i:j], cfg, rng, q_torch)
    return y_all


# ============================================================
# 12) Supervised training for one Picard iteration
# ============================================================

def supervised_train_one_picard(
    u_init: nn.Module,
    t_train: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    cfg: TrainConfig,
) -> nn.Module:
    device = cfg.device

    model = ValueNet(hidden=cfg.hidden, blocks=cfg.blocks).to(device)
    if isinstance(u_init, ValueNet):
        model.load_state_dict(u_init.state_dict())

    opt = optim.Adam(model.parameters(), lr=cfg.lr)

    N = t_train.shape[0]
    bs = cfg.train_batch_size

    t_torch = torch.from_numpy(t_train).to(device=device, dtype=torch.float32)
    x_torch = torch.from_numpy(x_train).to(device=device, dtype=torch.float32)
    y_torch = torch.from_numpy(y_train).to(device=device, dtype=torch.float32)

    model.train()
    for step in tqdm(range(1, cfg.inner_steps + 1), desc="inner-train", leave=False):
        idx = torch.randint(low=0, high=N, size=(bs,), device=device)
        tx = torch.cat([t_torch[idx, None], x_torch[idx]], dim=1)
        pred = model(tx).squeeze(-1)
        loss = torch.mean((pred - y_torch[idx]) ** 2)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 200 == 0 or step == 1:
            print(f"    [inner step {step:5d}] supervised loss = {loss.item():.6e}")

    return model


# ============================================================
# 13) Error metrics
# ============================================================

@torch.no_grad()
def compute_slice_rmse(model: nn.Module, cfg: TrainConfig, t_val: float) -> float:
    model.eval()
    n = cfg.grid_n
    ext = cfg.grid_extent
    xs = np.linspace(-ext, ext, n)
    X1, X2 = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([X1.reshape(-1), X2.reshape(-1)], axis=-1)
    inside = inside_rectangle_np(pts)

    pts_in = pts[inside]
    N_in = pts_in.shape[0]
    if N_in == 0:
        return 0.0

    t_arr = np.full((N_in,), t_val, dtype=np.float64)
    tx = np.concatenate([t_arr[:, None], pts_in], axis=1)
    tx_t = torch.from_numpy(tx).to(cfg.device, dtype=torch.float32)
    u_pred = model(tx_t).squeeze(-1).detach().cpu().numpy().astype(np.float64)
    u_ex = exact_u_np(t_arr, pts_in, cfg.beta)

    return float(np.sqrt(np.mean((u_pred - u_ex) ** 2)))


@torch.no_grad()
def compute_spacetime_rmse(model: nn.Module, cfg: TrainConfig, rng: np.random.Generator) -> float:
    model.eval()
    t_vals = np.linspace(0.1, 1.0, 10)
    all_pred = []
    all_exact = []

    for tv in t_vals:
        x_pts = sample_uniform_in_rectangle(1000, rng)
        t_arr = np.full((1000,), tv, dtype=np.float64)
        tx = np.concatenate([t_arr[:, None], x_pts], axis=1)
        tx_t = torch.from_numpy(tx).to(cfg.device, dtype=torch.float32)
        u_pred = model(tx_t).squeeze(-1).detach().cpu().numpy().astype(np.float64)
        u_ex = exact_u_np(t_arr, x_pts, cfg.beta)
        all_pred.append(u_pred)
        all_exact.append(u_ex)

    all_pred = np.concatenate(all_pred)
    all_exact = np.concatenate(all_exact)
    return float(np.sqrt(np.mean((all_pred - all_exact) ** 2)))


def plot_error_convergence(slice_rmse_history, spacetime_rmse_history, out_dir):
    ensure_dir(out_dir)
    iters = list(range(1, len(slice_rmse_history) + 1))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogy(iters, slice_rmse_history, 'o-', label='Slice RMSE (t=T)')
    ax.semilogy(iters, spacetime_rmse_history, 's-', label='Spacetime RMSE')
    ax.set_xlabel('Picard iteration')
    ax.set_ylabel('RMSE')
    ax.set_title('Error convergence (Rectangle)')
    ax.legend()
    ax.grid(True, which='both', ls='--', alpha=0.5)
    out = os.path.join(out_dir, "error_convergence.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] saved: {out}")


# ============================================================
# 14) Visualization
# ============================================================

@torch.no_grad()
def visualize_slice(model: nn.Module, cfg: TrainConfig, picard_k: int, t_vis: float):
    ensure_dir(cfg.out_dir)
    model.eval()

    n = cfg.grid_n
    ext = cfg.grid_extent

    xs = np.linspace(-ext, ext, n)
    X1, X2 = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([X1.reshape(-1), X2.reshape(-1)], axis=-1)
    inside = inside_rectangle_np(pts)

    tx = np.concatenate([np.full((pts.shape[0], 1), t_vis, dtype=np.float64), pts], axis=1)
    tx_t = torch.from_numpy(tx).to(cfg.device, dtype=torch.float32)
    u_pred = model(tx_t).squeeze(-1).detach().cpu().numpy().astype(np.float64)

    t_all = np.full((pts.shape[0],), t_vis, dtype=np.float64)
    u_ex = exact_u_np(t_all, pts, cfg.beta)

    u_pred_m = np.full_like(u_pred, np.nan)
    u_ex_m = np.full_like(u_ex, np.nan)
    u_pred_m[inside] = u_pred[inside]
    u_ex_m[inside] = u_ex[inside]

    U_pred = u_pred_m.reshape(n, n)
    U_ex = u_ex_m.reshape(n, n)
    Err = np.abs(U_pred - U_ex)

    vmin = np.nanmin([np.nanmin(U_ex), np.nanmin(U_pred)])
    vmax = np.nanmax([np.nanmax(U_ex), np.nanmax(U_pred)])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)

    im0 = axes[0].imshow(U_pred, origin="lower", extent=[-ext, ext, -ext, ext], vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Pred (Picard {picard_k}) @ t={t_vis:.3f}")
    axes[0].set_xlabel("x1"); axes[0].set_ylabel("x2")

    im1 = axes[1].imshow(U_ex, origin="lower", extent=[-ext, ext, -ext, ext], vmin=vmin, vmax=vmax)
    axes[1].set_title("Exact")
    axes[1].set_xlabel("x1"); axes[1].set_ylabel("x2")

    cbar = fig.colorbar(im1, ax=[axes[0], axes[1]], shrink=0.95)
    cbar.set_label("u value")

    im2 = axes[2].imshow(Err, origin="lower", extent=[-ext, ext, -ext, ext])
    axes[2].set_title("|pred - exact|")
    axes[2].set_xlabel("x1"); axes[2].set_ylabel("x2")
    fig.colorbar(im2, ax=axes[2], shrink=0.95)

    tag = fr"Rect: $\alpha$={cfg.alpha}, $\beta$={cfg.beta}, $\kappa$={cfg.kappa}, ds={cfg.ds}"
    fig.suptitle(tag, y=1.02)

    out = os.path.join(cfg.out_dir, f"picard_{picard_k:02d}_t{t_vis:.3f}.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] saved: {out}")


# ============================================================
# 15) Main Deep Picard loop
# ============================================================

def train_deep_picard(cfg: TrainConfig) -> nn.Module:
    ensure_dir(cfg.out_dir)

    torch.manual_seed(0)
    np_rng = np.random.default_rng(1234)

    print(f"device = {cfg.device}")
    print(f"alpha={cfg.alpha}, beta={cfg.beta}, T={cfg.T}, ds={cfg.ds}")
    print(f"kappa={cfg.kappa}")
    print(f"Picard iters = {cfg.picard_iters}, relax eta = {cfg.picard_relax_eta}")
    print(f"N(points/iter)={cfg.points_per_picard}, M(paths/point)={cfg.mc_paths_per_point}, inner_steps={cfg.inner_steps}")

    # Precompute q_{alpha,R}
    q_interp = precompute_q_alpha_R(cfg.alpha, cfg.q_grid_n, cfg.q_quad_n, cfg.q_n_theta)
    q_torch = QAlphaRTorch(q_interp)

    u_prev: nn.Module = ZeroNet().to(cfg.device)

    slice_rmse_history = []
    spacetime_rmse_history = []
    eval_rng = np.random.default_rng(9999)

    for k in range(cfg.picard_iters):
        print(f"\n========== Picard iteration {k+1}/{cfg.picard_iters} ==========")

        # 1) sample training points
        N = cfg.points_per_picard
        t_train = sample_uniform_time(N, cfg.T, np_rng)
        x_train = sample_uniform_in_rectangle(N, np_rng)

        # 2) label generation
        print("  -> generating labels ...")
        y_train = generate_dataset_labels(u_prev, t_train, x_train, cfg, np_rng, q_torch)

        # 3) supervised train
        print("  -> supervised training ...")
        u_init = u_prev if isinstance(u_prev, ValueNet) else ValueNet(hidden=cfg.hidden, blocks=cfg.blocks).to(cfg.device)
        u_new = supervised_train_one_picard(u_init, t_train, x_train, y_train, cfg)

        # 4) update
        u_prev = u_new

        # 5) error metrics
        s_rmse = compute_slice_rmse(u_prev, cfg, cfg.T)
        st_rmse = compute_spacetime_rmse(u_prev, cfg, eval_rng)
        slice_rmse_history.append(s_rmse)
        spacetime_rmse_history.append(st_rmse)
        print(f"  -> Slice RMSE(t=T) = {s_rmse:.6e},  Spacetime RMSE = {st_rmse:.6e}")

        # 6) error convergence plot
        plot_error_convergence(slice_rmse_history, spacetime_rmse_history, cfg.out_dir)

        # 7) visualize
        if cfg.viz_every_picard > 0 and ((k + 1) % cfg.viz_every_picard == 0):
            visualize_slice(u_prev, cfg, picard_k=k + 1, t_vis=cfg.T)
            visualize_slice(u_prev, cfg, picard_k=k + 1, t_vis=0.5 * cfg.T)

        # save checkpoint
        ckpt = os.path.join(cfg.out_dir, f"model_picard_{k+1:02d}.pt")
        torch.save(u_prev.state_dict(), ckpt)
        print(f"  -> saved: {ckpt}")

    final = os.path.join(cfg.out_dir, "model_final.pt")
    torch.save(u_prev.state_dict(), final)
    print(f"\nSaved final model: {final}")
    return u_prev


if __name__ == "__main__":
    train_deep_picard(CFG)
