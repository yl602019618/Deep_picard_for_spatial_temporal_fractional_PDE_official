# Deep Picard Iteration for High-Dimensional Nonlinear Space-Time Fractional PDEs

Official implementation of the paper:

> **Solving High-dimensional Nonlinear Spatial-temporal Fractional PDEs via Deep-Picard Iteration**  
> Zhijun Zeng, Zhitong Chen, Ling Qin, Yi Zhu  
> Department of Mathematical Sciences & Yau Mathematical Sciences Center, Tsinghua University

## Overview

We propose a mesh-free deep learning method for solving high-dimensional nonlinear space-time fractional PDEs of the form

$$\partial_t^\beta u + (-\Delta)^{\alpha/2} u = f(t, u, x), \quad (t,x) \in (0,T] \times \Omega$$

with Dirichlet boundary conditions on bounded domains $\Omega \subset \mathbb{R}^d$.

The method combines:
- **Picard fixed-point iteration** to handle the nonlinear Feynman-Kac representation
- **Monte Carlo path simulation** using a coupled $\beta$-stable subordinator and $\alpha$-stable Walk-on-Spheres (WoS) process
- **Neural network regression** with hard boundary constraints $u_\theta(t,x) = \varphi(x) \cdot v_\theta(t,x)$
- **Picard relaxation** $\widetilde{y}^{(k)} = (1-\eta) u^{(k)} + \eta \, \widehat{y}^{(k)}$ to stabilize convergence under strong nonlinearity

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
└── experiments/
    ├── disk_2d/                    # 2D unit disk (closed-form fractional Laplacian)
    │   ├── picard_2d_exp1.py       #   Setting A (λu²), unrelaxed (η=1.0, M=8)
    │   ├── picard_2d_exp1_relax.py #   Setting A (λu²), relaxed (η=0.6, M=16)
    │   └── picard_2d_exp2.py       #   Setting B (κ(u-u³)), relaxed (η=0.6, M=16)
    ├── rectangle_2d/               # 2D unit square (Richardson-extrapolated fractional Laplacian)
    │   ├── rectangle_example2d.py          #   Setting A (λu²), relaxed (η=0.5, M=16)
    │   └── rectangle_example2d_settingB.py #   Setting B (κ(u-u³)), relaxed (η=0.5, M=16)
    ├── disk_20d/                   # 20D unit ball
    │   ├── picard_20d_exp1_halfmc.py       #   Setting A, unrelaxed (η=1.0, M=128)
    │   ├── picard_20d_exp1_halfmc_relax.py #   Setting A, relaxed (η=0.7, M=128)
    │   ├── picard_20d_exp2_halfmc.py       #   Setting B, unrelaxed (η=1.0, M=128)
    │   └── picard_20d_exp2_halfmc_relax.py #   Setting B, relaxed (η=0.7, M=128)
    ├── disk_50d/                   # 50D unit ball
    │   ├── picard_50d_exp1_halfmc.py       #   Setting A, unrelaxed (η=1.0, M=256)
    │   ├── picard_50d_exp1_halfmc_relax.py #   Setting A, relaxed (η=0.7, M=256)
    │   ├── picard_50d_exp2_halfmc.py       #   Setting B, unrelaxed (η=1.0, M=256)
    │   └── picard_50d_exp2_halfmc_relax.py #   Setting B, relaxed (η=0.7, M=256)
    ├── disk_100d/                  # 100D unit ball
    │   ├── picard_100d_exp1_halfmc.py       #   Setting A, unrelaxed (η=1.0, M=512)
    │   ├── picard_100d_exp1_halfmc_relax.py #   Setting A, relaxed (η=0.7, M=512)
    │   ├── picard_100d_exp2_halfmc.py       #   Setting B, unrelaxed (η=1.0, M=512)
    │   └── picard_100d_exp2_halfmc_relax.py #   Setting B, relaxed (η=0.7, M=512)
    └── convergence/                # Convergence order tests
        ├── convergence_test.py     #   Setting A: parameterized script for ds/M sweeps
        └── convergence_test_B.py   #   Setting B: parameterized script for ds/M sweeps
```

## Problem Settings

All experiments use the manufactured exact solution $u_{\mathrm{ex}}(t,x) = t^\beta \varphi(x)$ on the unit ball $\Omega = B_1(0)$ with $\alpha = 1.5$, $\beta = 0.6$, and $T = 1.0$.

| Setting | Nonlinearity $f(t,u,x)$ | Parameter |
|---------|------------------------|-----------|
| **A** (quadratic) | $\lambda u^2 + g_A(t,x)$ | $\lambda = 1.0$ |
| **B** (cubic) | $\kappa(u - u^3) + g_B(t,x)$ | $\kappa = 1.0$ |

where $g_A, g_B$ are manufactured source terms ensuring $u_{\mathrm{ex}}$ is the exact solution.

## Hyperparameter Configuration

| Dimension | $\Delta s$ | $M$ | $\eta$ | Hidden | Blocks | $N$ (pts/iter) | $K$ (iters) |
|-----------|-----------|-----|--------|--------|--------|----------------|-------------|
| 2D (disk) | $5 \times 10^{-3}$ | 16 | 0.6 | 128 | 3 | 32,768 | 10 |
| 2D (rect) | $2 \times 10^{-3}$ | 16 | 0.5 | 128 | 3 | 32,768 | 10 |
| 20D | $2 \times 10^{-3}$ | 128 | 0.7 | 512 | 4 | 131,072 | 10 |
| 50D | $10^{-3}$ | 256 | 0.7 | 1024 | 4 | 262,144 | 10 |
| 100D | $5 \times 10^{-4}$ | 512 | 0.7 | 1024 | 5 | 524,288 | 10 |

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Running Experiments

Each experiment is a self-contained script. For example, to run the 2D disk Setting A with relaxation:

```bash
cd experiments/disk_2d
python picard_2d_exp1_relax.py
```

For high-dimensional experiments (requires GPU with sufficient memory):

```bash
cd experiments/disk_100d
CUDA_VISIBLE_DEVICES=0 python picard_100d_exp1_halfmc_relax.py
```

### Convergence Order Tests

The convergence test script accepts command-line arguments for parameter sweeps:

```bash
cd experiments/convergence

# Step-size convergence (fix M=16, vary ds)
python convergence_test.py --ds 2e-2 --mc 16 --tag ds2e-2_mc16
python convergence_test.py --ds 1e-2 --mc 16 --tag ds1e-2_mc16
python convergence_test.py --ds 5e-3 --mc 16 --tag ds5e-3_mc16

# MC path convergence (fix ds=2e-3, vary M)
python convergence_test.py --ds 2e-3 --mc 4  --tag ds2e-3_mc4
python convergence_test.py --ds 2e-3 --mc 8  --tag ds2e-3_mc8
python convergence_test.py --ds 2e-3 --mc 16 --tag ds2e-3_mc16
python convergence_test.py --ds 2e-3 --mc 32 --tag ds2e-3_mc32
```

## Output

Each experiment produces:
- **Model checkpoints**: `model_picard_01.pt`, ..., `model_final.pt`
- **Solution visualizations**: predicted vs. exact solution heatmaps at $t = T$
- **Error convergence plot**: `error_convergence.png` (Slice RMSE and Spacetime RMSE vs. Picard iteration)

## Key Results

| Dimension | Setting A (Spacetime RMSE) | Setting B (Spacetime RMSE) |
|-----------|---------------------------|---------------------------|
| 2D (disk) | $8.00 \times 10^{-3}$ | $8.50 \times 10^{-3}$ |
| 2D (rect) | $3.66 \times 10^{-3}$ | $2.86 \times 10^{-3}$ |
| 20D | $3.93 \times 10^{-3}$ | $3.66 \times 10^{-3}$ |
| 50D | $2.74 \times 10^{-3}$ | $2.80 \times 10^{-3}$ |
| 100D | $1.70 \times 10^{-3}$ | $1.69 \times 10^{-3}$ |

## Hardware

Experiments were conducted on NVIDIA RTX 4090 GPUs. The 2D experiments complete in approximately 30 minutes; high-dimensional experiments (50D, 100D) require several hours per run.

## Citation

```bibtex
@article{zeng2025deeppicard,
  title={Solving High-dimensional Nonlinear Spatial-temporal Fractional PDEs via Deep-Picard Iteration},
  author={Zeng, Zhijun and Chen, Zhitong and Qin, Ling and Zhu, Yi},
  journal={arXiv preprint},
  year={2025}
}
```

## License

This project is released under the MIT License.
