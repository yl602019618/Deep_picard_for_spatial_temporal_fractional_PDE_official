# picard_100d_exp2.py
# -*- coding: utf-8 -*-
"""
Deep Picard solver for nonlinear space-time fractional PDEs in 100D
Problem B: kappa * (u - u^3) + manufactured correction

Main accelerations (while keeping the numerical principle unchanged):
  1) H_transform(U) is precomputed ONCE using scipy.special.betaincinv
     and then evaluated by torch-side linear interpolation.
  2) Label-generation states rhs_sum / X / Y / t0_rep / alive are all torch tensors.
  3) The one-sided beta-stable subordinator sampler is implemented in torch
     using the SAME Kanter formula.

We still use:
  - time: one-sided beta-stable subordinator
  - space: alpha-stable WOS-like jump with the SAME H_transform definition
  - right-point quadrature on operational time s with step ds
  - functional Picard iteration:
        u_{k+1}(t,x) = E[ G(terminal) + int f(t_s, u_k(t_s,X_s), X_s) ds ]

Boundary condition:
  Hard homogeneous Dirichlet boundary via
      u_theta(t,x) = phi(x) * v_theta(t,x),
  where phi(x) = (1 - ||x||^2)_+^{alpha/2}.

Author: accelerated version adapted from 50D implementation
"""

from __future__ import annotations
import os
import math
from dataclasses import dataclass
from typing import Tuple, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from scipy.special import gamma, betaincinv
from tqdm import tqdm


# ============================================================
# 0) Geometry / utilities (nD)
# ============================================================

def ensure_dir(path: str) -> None:
    if path and (not os.path.exists(path)):
        os.makedirs(path, exist_ok=True)


def inside_unit_ball_np(x: np.ndarray) -> np.ndarray:
    return np.sum(x * x, axis=-1) < 1.0


def sample_uniform_in_unit_ball(batch: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(batch, dim))
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    norm = np.maximum(norm, 1e-16)
    direction = z / norm
    U = rng.random(batch)[:, None]
    r = U ** (1.0 / dim)
    x = r * direction
    return x.astype(np.float64)


def sample_radial_stratified_in_unit_ball(
    batch: int,
    dim: int,
    rng: np.random.Generator,
    radial_mode: str = "uniform_radius",
) -> np.ndarray:
    assert batch >= 1
    assert dim >= 1

    z = rng.normal(size=(batch, dim))
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    norm = np.maximum(norm, 1e-16)
    direction = z / norm

    edges = np.linspace(0.0, 1.0, batch + 1, dtype=np.float64)
    r_lo = edges[:-1]
    r_hi = edges[1:]
    U = rng.random(batch)

    if radial_mode == "uniform_radius":
        r = r_lo + (r_hi - r_lo) * U
    elif radial_mode == "uniform_volume":
        v_lo = r_lo ** dim
        v_hi = r_hi ** dim
        v = v_lo + (v_hi - v_lo) * U
        r = v ** (1.0 / dim)
    else:
        raise ValueError(f"Unknown radial_mode={radial_mode}")

    perm = rng.permutation(batch)
    r = r[perm]
    direction = direction[perm]

    x = direction * r[:, None]
    return x.astype(np.float64)


def sample_uniform_time(batch: int, T: float, rng: np.random.Generator) -> np.ndarray:
    t = rng.random(batch) * T
    t = np.maximum(t, 1e-8)
    return t.astype(np.float64)


# ============================================================
# 1) Example data: phi, exact, constants, nonlinear forcing (nD)
# ============================================================

def phi_np(x: np.ndarray, alpha: float) -> np.ndarray:
    r2 = np.sum(x * x, axis=-1)
    v = 1.0 - r2
    out = np.zeros_like(v)
    m = v > 0.0
    out[m] = v[m] ** (alpha / 2.0)
    return out


def C_d_alpha(d: int, alpha: float) -> float:
    return (2.0 ** alpha) * (
        gamma((d + alpha) / 2.0) * gamma(1.0 + alpha / 2.0) / gamma(d / 2.0)
    )


def exact_u_np(t: np.ndarray, x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    ph = phi_np(x, alpha)
    out = np.zeros_like(ph)
    m = t > 0.0
    out[m] = (t[m] ** beta) * ph[m]
    return out


# ============================================================
# 2) Stable samplers
# ============================================================

def sample_positive_stable_subordinator(beta: float, rng: np.random.Generator, size: int) -> np.ndarray:
    U = rng.uniform(0.0, math.pi, size=size)
    E = rng.exponential(size=size)
    sinb = np.sin(beta * U)
    sinu = np.sin(U)
    sin1b = np.sin((1.0 - beta) * U)
    sinu = np.maximum(sinu, 1e-16)
    left = sinb / (sinu ** (1.0 / beta))
    right = (sin1b / E) ** ((1.0 - beta) / beta)
    return left * right


def sample_positive_stable_subordinator_torch(
    beta: float,
    size: int,
    device: str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    U = torch.rand(size, device=device, dtype=dtype) * math.pi
    V = torch.rand(size, device=device, dtype=dtype)
    V = torch.clamp(V, min=1e-12)
    E = -torch.log(V)
    sinb = torch.sin(beta * U)
    sinu = torch.sin(U)
    sin1b = torch.sin((1.0 - beta) * U)
    sinu = torch.clamp(sinu, min=1e-16)
    left = sinb / torch.pow(sinu, 1.0 / beta)
    right = torch.pow(sin1b / E, (1.0 - beta) / beta)
    return left * right


# ============================================================
# 3) WOS jump in nD via H-transform
# ============================================================

def mean_exit_time_constant(n: int, alpha: float) -> float:
    return gamma(n / 2.0) / (
        2.0 ** alpha * gamma(1.0 + alpha / 2.0) * gamma((n + alpha) / 2.0)
    )


def H_transform(U: np.ndarray, alpha: float, r: float) -> np.ndarray:
    k = 1.0 - U
    a = 1.0 - alpha / 2.0
    b = alpha / 2.0
    if a <= 0.0 or b <= 0.0:
        raise ValueError("alpha must be in (0,2) for H_transform.")
    z = betaincinv(a, b, k)
    return r / np.sqrt(1.0 - z)


def precompute_h_transform_table(
    alpha: float,
    r: float,
    table_size: int,
    eps: float,
    device: str,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    u_grid_np = np.linspace(eps, 1.0 - eps, table_size, dtype=np.float64)
    rho_grid_np = H_transform(u_grid_np, alpha, r).astype(np.float32)
    u_grid_t = torch.from_numpy(u_grid_np.astype(np.float32)).to(device=device, dtype=dtype)
    rho_grid_t = torch.from_numpy(rho_grid_np).to(device=device, dtype=dtype)
    return u_grid_t, rho_grid_t


def h_transform_lookup_torch(
    U: torch.Tensor,
    u_grid: torch.Tensor,
    rho_grid: torch.Tensor,
) -> torch.Tensor:
    eps_lo = u_grid[0]
    eps_hi = u_grid[-1]
    Uc = torch.clamp(U, min=eps_lo.item(), max=eps_hi.item())
    idx_hi = torch.bucketize(Uc, u_grid)
    idx_hi = torch.clamp(idx_hi, min=1, max=u_grid.numel() - 1)
    idx_lo = idx_hi - 1
    u_lo = u_grid[idx_lo]
    u_hi = u_grid[idx_hi]
    rho_lo = rho_grid[idx_lo]
    rho_hi = rho_grid[idx_hi]
    w = (Uc - u_lo) / (u_hi - u_lo + 1e-12)
    rho = rho_lo + w * (rho_hi - rho_lo)
    return rho


def sample_wos_jump_nd(alpha: float, r: float, dim: int, rng: np.random.Generator, size: int) -> np.ndarray:
    U = rng.random(size=size)
    rho = H_transform(U, alpha, r).astype(np.float64)
    z = rng.normal(size=(size, dim))
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    norm = np.maximum(norm, 1e-16)
    direction = z / norm
    return direction * rho[:, None]


def sample_wos_jump_nd_torch(
    dim: int,
    size: int,
    device: str,
    u_grid: torch.Tensor,
    rho_grid: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    U = torch.rand(size, device=device, dtype=dtype)
    rho = h_transform_lookup_torch(U, u_grid, rho_grid)
    z = torch.randn(size, dim, device=device, dtype=dtype)
    norm = torch.linalg.norm(z, dim=-1, keepdim=True)
    norm = torch.clamp(norm, min=1e-16)
    direction = z / norm
    jump = direction * rho[:, None]
    return jump


# ============================================================
# 4) Neural network u_theta(t,x) in nD
# ============================================================

def phi_torch(x: torch.Tensor, alpha: float) -> torch.Tensor:
    r2 = torch.sum(x * x, dim=-1)
    v = 1.0 - r2
    return torch.where(v > 0, torch.pow(v, alpha / 2.0), torch.zeros_like(v))


class ValueNet(nn.Module):
    def __init__(self, in_dim: int, alpha: float, hidden: int = 128, blocks: int = 3):
        super().__init__()
        self.alpha = float(alpha)
        self.fc_in = nn.Linear(in_dim, hidden)
        self.act = nn.Tanh()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
            )
            for _ in range(blocks)
        ])
        self.fc_out = nn.Linear(hidden, 1)

    def forward(self, tx: torch.Tensor) -> torch.Tensor:
        x = tx[:, 1:]
        bc = phi_torch(x, self.alpha)
        h = self.act(self.fc_in(tx))
        for blk in self.blocks:
            h = self.act(h + blk(h))
        raw = self.fc_out(h)
        u = raw * bc[:, None]
        return u


class ZeroNet(nn.Module):
    def forward(self, tx: torch.Tensor) -> torch.Tensor:
        return torch.zeros((tx.shape[0], 1), device=tx.device, dtype=tx.dtype)


# ============================================================
# 5) Config
# ============================================================

ProblemType = Literal["A", "B"]


@dataclass
class TrainConfig:
    # dimension
    n: int = 100

    # fractional params
    alpha: float = 1.5
    beta: float = 0.6

    # nonlinear params
    lam: float = 1.0
    kappa: float = 2.0
    problem: ProblemType = "B"

    # time horizon
    T: float = 1.0

    # operational time discretization
    ds: float = 5e-4

    # Deep Picard outer iterations
    picard_iters: int = 10
    picard_relax_eta: float = 0.7

    # label generation
    mc_paths_per_point: int = 512
    label_batch_points: int = 256
    max_steps_factor: float = 6.0

    # supervised dataset per Picard iter
    points_per_picard: int = 8192 * 64
    train_batch_size: int = 2048
    inner_steps: int = 10000
    lr: float = 1e-4

    # visualization
    grid_n: int = 101
    grid_extent: float = 0.9

    # network
    hidden: int = 1024
    blocks: int = 5

    # H-transform lookup table
    h_table_size: int = 200000
    h_table_eps: float = 1e-8

    # runtime
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir: str = "results_100d_exp2_halfmc_relax"


CFG = TrainConfig()


# ============================================================
# 6) Torch versions of f (nD)
# ============================================================

def fA_torch(
    t: torch.Tensor,
    u: torch.Tensor,
    x: torch.Tensor,
    d: int,
    alpha: float,
    beta: float,
    lam: float,
) -> torch.Tensor:
    ph = phi_torch(x, alpha)
    out = torch.zeros_like(ph)
    m = (t > 0) & (ph > 0)
    if m.any():
        out[m] = (
            lam * (u[m] ** 2)
            + float(gamma(beta + 1.0)) * ph[m]
            + (t[m] ** beta) * float(C_d_alpha(d, alpha))
            - lam * (t[m] ** (2.0 * beta)) * (ph[m] ** 2)
        )
    return out


def fB_torch(
    t: torch.Tensor,
    u: torch.Tensor,
    x: torch.Tensor,
    d: int,
    alpha: float,
    beta: float,
    kappa: float,
) -> torch.Tensor:
    ph = phi_torch(x, alpha)
    out = torch.zeros_like(ph)
    m = (t > 0) & (ph > 0)
    if m.any():
        out[m] = (
            kappa * (u[m] - u[m] ** 3)
            + float(gamma(beta + 1.0)) * ph[m]
            + (t[m] ** beta) * float(C_d_alpha(d, alpha))
            - kappa * ((t[m] ** beta) * ph[m] - (t[m] ** (3.0 * beta)) * (ph[m] ** 3))
        )
    return out


# ============================================================
# 7) Torch-only streaming MC label generation
# ============================================================

@torch.no_grad()
def compute_labels_mc_streaming(
    u_prev: nn.Module,
    t0: np.ndarray,
    x0: np.ndarray,
    cfg: TrainConfig,
    u_grid: torch.Tensor,
    rho_grid: torch.Tensor,
) -> np.ndarray:
    device = cfg.device
    dtype = torch.float32

    B = t0.shape[0]
    M = cfg.mc_paths_per_point
    dim = cfg.n
    beta = cfg.beta
    ds = float(cfg.ds)

    u_prev.eval()

    max_steps = int(cfg.max_steps_factor * cfg.T / ds) + 50

    t0_t = torch.from_numpy(t0.astype(np.float32)).to(device=device, dtype=dtype)
    x0_t = torch.from_numpy(x0.astype(np.float32)).to(device=device, dtype=dtype)

    BM = B * M
    t0_rep = t0_t.repeat_interleave(M)
    X = x0_t.repeat_interleave(M, dim=0).clone()
    Y = torch.zeros(BM, device=device, dtype=dtype)
    alive = torch.ones(BM, device=device, dtype=torch.bool)
    rhs_sum = torch.zeros(BM, device=device, dtype=dtype)

    for _step in range(max_steps):
        if not torch.any(alive):
            break

        idx = torch.nonzero(alive, as_tuple=False).squeeze(-1)
        m = idx.numel()
        if m == 0:
            break

        dY = (ds ** (1.0 / beta)) * sample_positive_stable_subordinator_torch(
            beta=beta, size=m, device=device, dtype=dtype,
        )
        Y_new = Y[idx] + dY

        dX = sample_wos_jump_nd_torch(
            dim=dim, size=m, device=device,
            u_grid=u_grid, rho_grid=rho_grid, dtype=dtype,
        )
        X_new = X[idx] + dX

        ok_time = Y_new < t0_rep[idx]
        ok_space = torch.sum(X_new * X_new, dim=-1) < 1.0
        ok = ok_time & ok_space

        if torch.any(ok):
            acc_idx = idx[ok]
            t_phys = t0_rep[acc_idx] - Y_new[ok]
            x_phys = X_new[ok]

            tx = torch.cat([t_phys[:, None], x_phys], dim=1)
            u_val = u_prev(tx).squeeze(-1)

            if cfg.problem == "A":
                f_val = fA_torch(t_phys, u_val, x_phys, cfg.n, cfg.alpha, cfg.beta, cfg.lam)
            elif cfg.problem == "B":
                f_val = fB_torch(t_phys, u_val, x_phys, cfg.n, cfg.alpha, cfg.beta, cfg.kappa)
            else:
                raise ValueError("Unknown problem")

            rhs_sum[acc_idx] += f_val * ds
            X[acc_idx] = x_phys
            Y[acc_idx] = Y_new[ok]

        rej_idx = idx[~ok]
        if rej_idx.numel() > 0:
            alive[rej_idx] = False

    y = rhs_sum.view(B, M).mean(dim=1)

    eta = cfg.picard_relax_eta
    if eta < 1.0:
        tx0 = torch.cat([t0_t[:, None], x0_t], dim=1)
        u0_prev = u_prev(tx0).squeeze(-1)
        y = (1.0 - eta) * u0_prev + eta * y

    return y.detach().cpu().numpy().astype(np.float64)


def generate_dataset_labels_streaming(
    u_prev: nn.Module,
    t_all: np.ndarray,
    x_all: np.ndarray,
    cfg: TrainConfig,
    u_grid: torch.Tensor,
    rho_grid: torch.Tensor,
) -> np.ndarray:
    N = t_all.shape[0]
    y_all = np.zeros((N,), dtype=np.float64)
    bs = cfg.label_batch_points

    for i in tqdm(range(0, N, bs), desc="labeling(stream)", leave=False):
        j = min(i + bs, N)
        y_all[i:j] = compute_labels_mc_streaming(
            u_prev=u_prev, t0=t_all[i:j], x0=x_all[i:j],
            cfg=cfg, u_grid=u_grid, rho_grid=rho_grid,
        )
    return y_all


# ============================================================
# 8) Supervised training for one Picard iteration
# ============================================================

def supervised_train_one_picard(
    u_init: nn.Module,
    t_train: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    cfg: TrainConfig,
) -> nn.Module:
    device = cfg.device
    in_dim = 1 + cfg.n

    model = ValueNet(
        in_dim=in_dim, alpha=cfg.alpha,
        hidden=cfg.hidden, blocks=cfg.blocks,
    ).to(device)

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
# 9) Error metrics
# ============================================================

@torch.no_grad()
def compute_slice_rmse(model: nn.Module, cfg: TrainConfig, t_vis: float = None) -> float:
    """
    Slice RMSE at t=t_vis on the (x1, x2) grid, other dims=0, inside unit disk.
    """
    if t_vis is None:
        t_vis = cfg.T
    model.eval()
    ngrid = cfg.grid_n
    ext = cfg.grid_extent
    xs = np.linspace(-ext, ext, ngrid)
    X1, X2 = np.meshgrid(xs, xs, indexing="ij")
    pts2 = np.stack([X1.ravel(), X2.ravel()], axis=-1)
    pts = np.zeros((pts2.shape[0], cfg.n), dtype=np.float64)
    pts[:, :2] = pts2
    inside = (pts2[:, 0] ** 2 + pts2[:, 1] ** 2) < 1.0
    tx = np.concatenate([np.full((pts.shape[0], 1), t_vis), pts], axis=1)
    tx_t = torch.from_numpy(tx.astype(np.float32)).to(cfg.device)
    u_pred = model(tx_t).squeeze(-1).cpu().numpy()
    u_ex = exact_u_np(np.full(pts.shape[0], t_vis), pts, cfg.alpha, cfg.beta)
    return float(np.sqrt(np.mean((u_pred[inside] - u_ex[inside]) ** 2)))


@torch.no_grad()
def compute_spacetime_rmse(model: nn.Module, cfg: TrainConfig, n_time: int = 10, n_space: int = 1000, rng=None) -> float:
    """
    Spacetime RMSE: n_time times [0.1,...,T] x n_space random points in 100D unit ball.
    """
    if rng is None:
        rng = np.random.default_rng(9999)
    model.eval()
    times = np.linspace(0.1, cfg.T, n_time)
    all_err2 = []
    for t_val in times:
        x_pts = sample_uniform_in_unit_ball(n_space, cfg.n, rng)
        t_arr = np.full(n_space, t_val)
        tx = np.concatenate([t_arr[:, None], x_pts], axis=1)
        tx_t = torch.from_numpy(tx.astype(np.float32)).to(cfg.device)
        u_pred = model(tx_t).squeeze(-1).cpu().numpy()
        u_ex = exact_u_np(t_arr, x_pts, cfg.alpha, cfg.beta)
        all_err2.append((u_pred - u_ex) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(all_err2))))


# ============================================================
# 10) Visualization: only t=T and x1-x2 slice, others = 0
# ============================================================

@torch.no_grad()
def visualize_slice_2d_first_two(model: nn.Module, cfg: TrainConfig, picard_k: int):
    ensure_dir(cfg.out_dir)
    model.eval()

    t_vis = cfg.T
    ngrid = cfg.grid_n
    ext = cfg.grid_extent

    xs = np.linspace(-ext, ext, ngrid)
    X1, X2 = np.meshgrid(xs, xs, indexing="ij")
    pts2 = np.stack([X1.reshape(-1), X2.reshape(-1)], axis=-1)

    pts = np.zeros((pts2.shape[0], cfg.n), dtype=np.float64)
    pts[:, 0:2] = pts2

    inside = (pts2[:, 0] ** 2 + pts2[:, 1] ** 2) < 1.0

    tx = np.concatenate([np.full((pts.shape[0], 1), t_vis, dtype=np.float64), pts], axis=1)
    tx_t = torch.from_numpy(tx).to(cfg.device, dtype=torch.float32)

    u_pred = model(tx_t).squeeze(-1).detach().cpu().numpy().astype(np.float64)

    t_all = np.full((pts.shape[0],), t_vis, dtype=np.float64)
    u_ex = exact_u_np(t_all, pts, cfg.alpha, cfg.beta)

    u_pred_m = np.full_like(u_pred, np.nan)
    u_ex_m = np.full_like(u_ex, np.nan)
    u_pred_m[inside] = u_pred[inside]
    u_ex_m[inside] = u_ex[inside]

    U_pred = u_pred_m.reshape(ngrid, ngrid)
    U_ex = u_ex_m.reshape(ngrid, ngrid)
    Err = np.abs(U_pred - U_ex)

    vmin = np.nanmin([np.nanmin(U_ex), np.nanmin(U_pred)])
    vmax = np.nanmax([np.nanmax(U_ex), np.nanmax(U_pred)])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)

    im0 = axes[0].imshow(U_pred, origin="lower", extent=[-ext, ext, -ext, ext], vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Pred (Picard {picard_k}) @ t={t_vis:.3f}")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")

    im1 = axes[1].imshow(U_ex, origin="lower", extent=[-ext, ext, -ext, ext], vmin=vmin, vmax=vmax)
    axes[1].set_title("Exact (slice x3..=0)")
    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("x2")

    cbar = fig.colorbar(im1, ax=[axes[0], axes[1]], shrink=0.95)
    cbar.set_label("u value")

    im2 = axes[2].imshow(Err, origin="lower", extent=[-ext, ext, -ext, ext])
    axes[2].set_title("|pred - exact|")
    axes[2].set_xlabel("x1")
    axes[2].set_ylabel("x2")
    fig.colorbar(im2, ax=axes[2], shrink=0.95)

    tag = fr"n={cfg.n}, ExB: $\alpha$={cfg.alpha}, $\beta$={cfg.beta}, $\kappa$={cfg.kappa}, ds={cfg.ds}"

    fig.suptitle(tag, y=1.02)

    out = os.path.join(cfg.out_dir, f"picard_{picard_k:02d}_t{t_vis:.3f}_slice12.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] saved: {out}")


def plot_error_convergence(slice_rmse_list, spacetime_rmse_list, cfg: TrainConfig):
    """Save error convergence plot with two curves on log scale."""
    ensure_dir(cfg.out_dir)
    iters = np.arange(1, len(slice_rmse_list) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(iters, slice_rmse_list, "o-", label="Slice RMSE (t=T, x1-x2)")
    ax.semilogy(iters, spacetime_rmse_list, "s-", label="Spacetime RMSE")
    ax.set_xlabel("Picard iteration")
    ax.set_ylabel("RMSE (log scale)")
    ax.set_title(f"Error convergence (n={cfg.n}, Problem {cfg.problem})")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.5)

    out = os.path.join(cfg.out_dir, "error_convergence.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved: {out}")


# ============================================================
# 11) Main Deep Picard loop
# ============================================================

def train_deep_picard(cfg: TrainConfig) -> nn.Module:
    ensure_dir(cfg.out_dir)

    torch.manual_seed(0)
    np_rng = np.random.default_rng(1234)

    print(f"device = {cfg.device}")
    print(f"Problem = {cfg.problem}")
    print(f"n={cfg.n}, alpha={cfg.alpha}, beta={cfg.beta}, T={cfg.T}, ds={cfg.ds}")
    if cfg.problem == "A":
        print(f"lambda={cfg.lam}")
    else:
        print(f"kappa={cfg.kappa}")
    print(f"Picard iters = {cfg.picard_iters}, relax eta = {cfg.picard_relax_eta}")
    print(f"N(points/iter)={cfg.points_per_picard}, M(paths/point)={cfg.mc_paths_per_point}, inner_steps={cfg.inner_steps}")

    # precompute H-transform lookup table ONCE
    c_exit = mean_exit_time_constant(cfg.n, cfg.alpha)
    r = (cfg.ds / c_exit) ** (1.0 / cfg.alpha)

    print(f"Precomputing H-transform lookup table: size={cfg.h_table_size}, eps={cfg.h_table_eps}")
    u_grid, rho_grid = precompute_h_transform_table(
        alpha=cfg.alpha, r=r, table_size=cfg.h_table_size,
        eps=cfg.h_table_eps, device=cfg.device, dtype=torch.float32,
    )

    u_prev: nn.Module = ZeroNet().to(cfg.device)

    slice_rmse_list = []
    spacetime_rmse_list = []

    for k in range(cfg.picard_iters):
        print(f"\n========== Picard iteration {k+1}/{cfg.picard_iters} ==========")

        # 1) sample training points
        N = cfg.points_per_picard
        t_train = sample_uniform_time(N, cfg.T, np_rng)
        x_train = sample_radial_stratified_in_unit_ball(N, cfg.n, np_rng)

        # 2) label generation
        print("  -> generating labels (streaming, torch-only) ...")
        y_train = generate_dataset_labels_streaming(
            u_prev=u_prev, t_all=t_train, x_all=x_train,
            cfg=cfg, u_grid=u_grid, rho_grid=rho_grid,
        )

        # 3) supervised training
        print("  -> supervised training ...")
        in_dim = 1 + cfg.n
        u_init = (
            u_prev
            if isinstance(u_prev, ValueNet)
            else ValueNet(
                in_dim=in_dim, alpha=cfg.alpha,
                hidden=cfg.hidden, blocks=cfg.blocks,
            ).to(cfg.device)
        )
        u_new = supervised_train_one_picard(u_init, t_train, x_train, y_train, cfg)

        # 4) update Picard
        u_prev = u_new

        # 5) compute error metrics
        print("  -> computing error metrics ...")
        s_rmse = compute_slice_rmse(u_prev, cfg)
        st_rmse = compute_spacetime_rmse(u_prev, cfg)
        slice_rmse_list.append(s_rmse)
        spacetime_rmse_list.append(st_rmse)
        print(f"  [error] Slice RMSE = {s_rmse:.6e}, Spacetime RMSE = {st_rmse:.6e}")

        # 6) visualize
        visualize_slice_2d_first_two(u_prev, cfg, picard_k=k + 1)

        # 7) error convergence plot
        plot_error_convergence(slice_rmse_list, spacetime_rmse_list, cfg)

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
