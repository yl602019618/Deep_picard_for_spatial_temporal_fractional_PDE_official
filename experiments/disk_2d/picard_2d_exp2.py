# picard_2d_exp2.py
# -*- coding: utf-8 -*-
"""
Deep Picard solver for 2D nonlinear space-time fractional PDE,
Example B (cubic nonlinearity f_B = kappa(u - u^3) + manufactured terms).

Hard boundary constraint: u_theta(t,x) = phi(x) * v_theta(t,x)
Two error metrics: slice RMSE at t=T and spacetime RMSE.
"""

from __future__ import annotations
import os, math
from dataclasses import dataclass
from typing import Callable, Tuple, Optional, Literal, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from scipy.special import gamma, betaincinv
from tqdm import tqdm


# ============================================================
# 0) Geometry / utilities
# ============================================================

def ensure_dir(path: str) -> None:
    if path and (not os.path.exists(path)):
        os.makedirs(path, exist_ok=True)

def inside_unit_disk_np(x: np.ndarray) -> np.ndarray:
    return np.sum(x*x, axis=-1) < 1.0

def sample_uniform_in_unit_disk(batch: int, rng: np.random.Generator) -> np.ndarray:
    U = rng.random(batch)
    V = rng.random(batch)
    r = np.sqrt(U)
    th = 2.0 * math.pi * V
    return np.stack([r*np.cos(th), r*np.sin(th)], axis=-1).astype(np.float64)

def sample_uniform_time(batch: int, T: float, rng: np.random.Generator) -> np.ndarray:
    t = rng.random(batch) * T
    t = np.maximum(t, 1e-8)
    return t.astype(np.float64)


# ============================================================
# 1) Example data: phi, exact, constants, nonlinear forcing
# ============================================================

def phi_np(x: np.ndarray, alpha: float) -> np.ndarray:
    r2 = np.sum(x*x, axis=-1)
    v = 1.0 - r2
    out = np.zeros_like(v)
    m = v > 0.0
    out[m] = v[m] ** (alpha/2.0)
    return out

def C_2_alpha(alpha: float) -> float:
    return (2.0 ** alpha) * (gamma(1.0 + alpha/2.0) ** 2)

def exact_u_np(t: np.ndarray, x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    ph = phi_np(x, alpha)
    out = np.zeros_like(ph)
    m = t > 0.0
    out[m] = (t[m] ** beta) * ph[m]
    return out

def fB_np(t: np.ndarray, u: np.ndarray, x: np.ndarray, alpha: float, beta: float, kappa: float) -> np.ndarray:
    ph = phi_np(x, alpha)
    out = np.zeros_like(ph)
    m = (t > 0.0) & (ph > 0.0)
    if np.any(m):
        out[m] = (
            kappa * (u[m] - u[m]**3)
            + gamma(beta + 1.0) * ph[m]
            + (t[m] ** beta) * C_2_alpha(alpha)
            - kappa * ((t[m] ** beta) * ph[m] - (t[m] ** (3.0*beta)) * (ph[m] ** 3))
        )
    return out


# ============================================================
# 2) Stable samplers (Kanter sampler for one-sided beta-stable)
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


# ============================================================
# 3) WOS / ball-chain
# ============================================================

def mean_exit_time_constant(n: int, alpha: float) -> float:
    return gamma(n / 2.0) / (2.0 ** alpha * gamma(1.0 + alpha / 2.0) * gamma((n + alpha) / 2.0))

def H_transform(U: np.ndarray, alpha: float, r: float) -> np.ndarray:
    k = 1.0 - U
    a = 1.0 - alpha / 2.0
    b = alpha / 2.0
    if a <= 0.0 or b <= 0.0:
        raise ValueError("alpha must be in (0,2) for H_transform.")
    z = betaincinv(a, b, k)
    return r / np.sqrt(1.0 - z)

def sample_wos_jump_2d(alpha: float, r: float, rng: np.random.Generator, size: int) -> np.ndarray:
    U = rng.random(size=size)
    rho = H_transform(U, alpha, r).astype(np.float64)
    theta = rng.uniform(0.0, 2.0 * math.pi, size=size)
    return np.stack([np.cos(theta) * rho, np.sin(theta) * rho], axis=-1)


# ============================================================
# 4) Neural network u_theta(t,x) with hard boundary constraint
# ============================================================

def phi_torch(x: torch.Tensor, alpha: float) -> torch.Tensor:
    r2 = torch.sum(x*x, dim=-1)
    v = 1.0 - r2
    return torch.where(v > 0, torch.pow(v, alpha/2.0), torch.zeros_like(v))


class ValueNet(nn.Module):
    """
    Residual MLP with hard Dirichlet BC:
      u_theta(t,x) = phi(x) * v_theta(t,x)
    Input dim = 3 (t, x1, x2).
    """
    def __init__(self, hidden=128, blocks=3, alpha=1.5):
        super().__init__()
        self.alpha = alpha
        self.fc_in = nn.Linear(3, hidden)
        self.act = nn.Tanh()
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
            for _ in range(blocks)
        ])
        self.fc_out = nn.Linear(hidden, 1)

    def forward(self, tx: torch.Tensor) -> torch.Tensor:
        x = tx[:, 1:]
        bc = phi_torch(x, self.alpha)  # (B,)
        h = self.act(self.fc_in(tx))
        for blk in self.blocks:
            h = self.act(h + blk(h))
        raw = self.fc_out(h)  # (B,1)
        return raw * bc[:, None]  # (B,1)


class ZeroNet(nn.Module):
    """u_0(t,x)=0 initializer for Picard."""
    def forward(self, tx: torch.Tensor) -> torch.Tensor:
        return torch.zeros((tx.shape[0], 1), device=tx.device, dtype=tx.dtype)


# ============================================================
# 5) Config
# ============================================================

ProblemType = Literal["A", "B"]

@dataclass
class TrainConfig:
    alpha: float = 1.5
    beta: float = 0.6
    kappa: float = 1.0
    problem: ProblemType = "B"
    T: float = 1.0
    ds: float = 5e-3
    n: int = 2

    picard_iters: int = 20
    picard_relax_eta: float = 0.6

    mc_paths_per_point: int = 16
    label_batch_points: int = 256
    max_steps_factor: float = 6.0

    points_per_picard: int = 8192 * 4
    train_batch_size: int = 512
    inner_steps: int = 8000
    lr: float = 1e-4

    hidden: int = 128
    blocks: int = 3

    viz_every_picard: int = 1
    grid_n: int = 201
    grid_extent: float = 0.9

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir: str = "results_2d_exp2_v3"


CFG = TrainConfig()


# ============================================================
# 6) Torch version of f_B
# ============================================================

def fB_torch(t: torch.Tensor, u: torch.Tensor, x: torch.Tensor, alpha: float, beta: float, kappa: float) -> torch.Tensor:
    ph = phi_torch(x, alpha)
    out = torch.zeros_like(ph)
    m = (t > 0) & (ph > 0)
    if m.any():
        out[m] = (
            kappa * (u[m] - u[m]**3)
            + float(gamma(beta + 1.0)) * ph[m]
            + (t[m] ** beta) * float(C_2_alpha(alpha))
            - kappa * ((t[m] ** beta) * ph[m] - (t[m] ** (3.0*beta)) * (ph[m] ** 3))
        )
    return out


# ============================================================
# 7) Payoff: homogeneous BCs
# ============================================================

def u0_np(x: np.ndarray) -> np.ndarray:
    return np.zeros((x.shape[0],), dtype=np.float64)

def g_np(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.zeros((x.shape[0],), dtype=np.float64)


# ============================================================
# 8) Path simulation (numpy)
# ============================================================

TerminalType = Literal["none", "time", "exit"]

def simulate_paths_given_start_np(
    t0: np.ndarray,
    x0: np.ndarray,
    cfg: TrainConfig,
    rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    assert t0.ndim == 1 and x0.ndim == 2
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
        ok_space = inside_unit_disk_np(X_new)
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
            rej_ok_time = ok_time[~ok]
            time_fail = ~rej_ok_time

            if np.any(time_fail):
                rr = rej[time_fail]
                term_type[rr] = 1
                term_t[rr] = 0.0
                term_x[rr] = X[rr]

            rej_mask = ~ok
            if np.any(rej_mask):
                rej_idx = idx[rej_mask]
                rej_Ynew = Y_new[rej_mask]
                rej_Xnew = X_new[rej_mask]
                rej_ok_time2 = ok_time[rej_mask]
                rej_exit = rej_ok_time2 & (~ok_space[rej_mask])
                if np.any(rej_exit):
                    rr = rej_idx[rej_exit]
                    term_type[rr] = 2
                    term_t[rr] = t0[rr] - rej_Ynew[rej_exit]
                    term_x[rr] = rej_Xnew[rej_exit]

        alive[idx[~ok]] = False

    return t_path, x_path, mask, term_type, term_t, term_x


# ============================================================
# 9) Label generation
# ============================================================

@torch.no_grad()
def compute_labels_mc(
    u_prev: nn.Module,
    t0: np.ndarray,
    x0: np.ndarray,
    cfg: TrainConfig,
    rng: np.random.Generator
) -> np.ndarray:
    device = cfg.device
    B = t0.shape[0]
    M = cfg.mc_paths_per_point

    u_prev.eval()

    y_accum = np.zeros((B,), dtype=np.float64)

    for _ in range(M):
        t_path, x_path, mask, term_type, term_t, term_x = simulate_paths_given_start_np(t0, x0, cfg, rng)
        B2, K = t_path.shape
        assert B2 == B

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

            f_flat = fB_torch(t_flat, u_flat, x_flat, cfg.alpha, cfg.beta, cfg.kappa)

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
    rng: np.random.Generator
) -> np.ndarray:
    N = t_all.shape[0]
    y_all = np.zeros((N,), dtype=np.float64)

    bs = cfg.label_batch_points
    for i in tqdm(range(0, N, bs), desc="labeling", leave=False):
        j = min(i + bs, N)
        y_all[i:j] = compute_labels_mc(u_prev, t_all[i:j], x_all[i:j], cfg, rng)

    return y_all


# ============================================================
# 10) Supervised training
# ============================================================

def supervised_train_one_picard(
    u_init: nn.Module,
    t_train: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    cfg: TrainConfig,
) -> nn.Module:
    device = cfg.device

    model = ValueNet(hidden=cfg.hidden, blocks=cfg.blocks, alpha=cfg.alpha).to(device)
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
# 11) Error metrics
# ============================================================

@torch.no_grad()
def compute_slice_rmse(model: nn.Module, cfg: TrainConfig, t_vis: float) -> float:
    """RMSE at a single time slice t=t_vis on interior grid points."""
    model.eval()
    n = cfg.grid_n
    ext = cfg.grid_extent
    xs = np.linspace(-ext, ext, n)
    X1, X2 = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([X1.reshape(-1), X2.reshape(-1)], axis=-1)
    inside = inside_unit_disk_np(pts)

    pts_in = pts[inside]
    t_arr = np.full((pts_in.shape[0],), t_vis, dtype=np.float64)

    tx = np.concatenate([t_arr[:, None], pts_in], axis=1)
    tx_t = torch.from_numpy(tx).to(cfg.device, dtype=torch.float32)
    u_pred = model(tx_t).squeeze(-1).detach().cpu().numpy().astype(np.float64)

    u_ex = exact_u_np(t_arr, pts_in, cfg.alpha, cfg.beta)

    rmse = np.sqrt(np.mean((u_pred - u_ex) ** 2))
    return float(rmse)


@torch.no_grad()
def compute_spacetime_rmse(model: nn.Module, cfg: TrainConfig, rng: np.random.Generator) -> float:
    """Spacetime RMSE: 10 time points x 1000 spatial points in unit disk."""
    model.eval()
    t_vals = np.linspace(0.1, 1.0, 10)
    all_pred = []
    all_exact = []

    for tv in t_vals:
        x_pts = sample_uniform_in_unit_disk(1000, rng)
        t_arr = np.full((1000,), tv, dtype=np.float64)
        tx = np.concatenate([t_arr[:, None], x_pts], axis=1)
        tx_t = torch.from_numpy(tx).to(cfg.device, dtype=torch.float32)
        u_pred = model(tx_t).squeeze(-1).detach().cpu().numpy().astype(np.float64)
        u_ex = exact_u_np(t_arr, x_pts, cfg.alpha, cfg.beta)
        all_pred.append(u_pred)
        all_exact.append(u_ex)

    all_pred = np.concatenate(all_pred)
    all_exact = np.concatenate(all_exact)
    rmse = np.sqrt(np.mean((all_pred - all_exact) ** 2))
    return float(rmse)


def plot_error_convergence(slice_hist, spacetime_hist, out_dir):
    ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(8, 5))
    iters = list(range(1, len(slice_hist) + 1))
    ax.semilogy(iters, slice_hist, 'o-', label='Slice RMSE (t=T)')
    ax.semilogy(iters, spacetime_hist, 's-', label='Spacetime RMSE')
    ax.set_xlabel('Picard iteration')
    ax.set_ylabel('RMSE')
    ax.set_title('Error convergence')
    ax.legend()
    ax.grid(True, which='both', ls='--', alpha=0.5)
    out = os.path.join(out_dir, "error_convergence.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] saved: {out}")


# ============================================================
# 12) Visualization (3-panel heatmap)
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
    inside = inside_unit_disk_np(pts)

    tx = np.concatenate([np.full((pts.shape[0], 1), t_vis, dtype=np.float64), pts], axis=1)
    tx_t = torch.from_numpy(tx).to(cfg.device, dtype=torch.float32)
    u_pred = model(tx_t).squeeze(-1).detach().cpu().numpy().astype(np.float64)

    t_all = np.full((pts.shape[0],), t_vis, dtype=np.float64)
    u_ex = exact_u_np(t_all, pts, cfg.alpha, cfg.beta)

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

    tag = fr"ExB: $\alpha$={cfg.alpha}, $\beta$={cfg.beta}, $\kappa$={cfg.kappa}, ds={cfg.ds}"
    fig.suptitle(tag, y=1.02)

    out = os.path.join(cfg.out_dir, f"picard_{picard_k:02d}_t{t_vis:.3f}.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] saved: {out}")


# ============================================================
# 13) Main Deep Picard loop
# ============================================================

def train_deep_picard(cfg: TrainConfig) -> nn.Module:
    ensure_dir(cfg.out_dir)

    torch.manual_seed(0)
    np_rng = np.random.default_rng(1234)

    print(f"device = {cfg.device}")
    print(f"Problem = {cfg.problem}")
    print(f"alpha={cfg.alpha}, beta={cfg.beta}, T={cfg.T}, ds={cfg.ds}")
    print(f"kappa={cfg.kappa}")
    print(f"Picard iters = {cfg.picard_iters}, relax eta = {cfg.picard_relax_eta}")
    print(f"N(points/iter)={cfg.points_per_picard}, M(paths/point)={cfg.mc_paths_per_point}, inner_steps={cfg.inner_steps}")
    print(f"hidden={cfg.hidden}, blocks={cfg.blocks}")

    u_prev: nn.Module = ZeroNet().to(cfg.device)

    slice_rmse_history = []
    spacetime_rmse_history = []

    # Separate RNG for error evaluation to not disturb training randomness
    eval_rng = np.random.default_rng(9999)

    for k in range(cfg.picard_iters):
        print(f"\n========== Picard iteration {k+1}/{cfg.picard_iters} ==========")

        # 1) sample training points
        N = cfg.points_per_picard
        t_train = sample_uniform_time(N, cfg.T, np_rng)
        x_train = sample_uniform_in_unit_disk(N, np_rng)

        # 2) label generation
        print("  -> generating labels ...")
        y_train = generate_dataset_labels(u_prev, t_train, x_train, cfg, np_rng)

        # 3) supervised train
        print("  -> supervised training ...")
        u_init = u_prev if isinstance(u_prev, ValueNet) else ValueNet(hidden=cfg.hidden, blocks=cfg.blocks, alpha=cfg.alpha).to(cfg.device)
        u_new = supervised_train_one_picard(u_init, t_train, x_train, y_train, cfg)

        # 4) update Picard
        u_prev = u_new

        # 5) compute error metrics
        s_rmse = compute_slice_rmse(u_prev, cfg, cfg.T)
        st_rmse = compute_spacetime_rmse(u_prev, cfg, eval_rng)
        slice_rmse_history.append(s_rmse)
        spacetime_rmse_history.append(st_rmse)
        print(f"  -> Slice RMSE(t=T) = {s_rmse:.6e}, Spacetime RMSE = {st_rmse:.6e}")

        # 6) error convergence plot
        plot_error_convergence(slice_rmse_history, spacetime_rmse_history, cfg.out_dir)

        # 7) visualize
        if cfg.viz_every_picard > 0 and ((k+1) % cfg.viz_every_picard == 0):
            visualize_slice(u_prev, cfg, picard_k=k+1, t_vis=cfg.T)
            visualize_slice(u_prev, cfg, picard_k=k+1, t_vis=0.5*cfg.T)

        # save checkpoint
        ckpt = os.path.join(cfg.out_dir, f"model_picard_{k+1:02d}.pt")
        torch.save(u_prev.state_dict(), ckpt)
        print(f"  -> saved: {ckpt}")

    final = os.path.join(cfg.out_dir, "model_final.pt")
    torch.save(u_prev.state_dict(), final)
    print(f"\nSaved final model: {final}")
    print(f"\nSlice RMSE history: {slice_rmse_history}")
    print(f"Spacetime RMSE history: {spacetime_rmse_history}")
    return u_prev


if __name__ == "__main__":
    train_deep_picard(CFG)
