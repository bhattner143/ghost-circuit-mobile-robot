"""
fpk_scalar_ou.py — Runnable companion for Section II (Eqs. 1–14)
Demonstrates Euler–Maruyama trajectories vs. exact Fokker–Planck probability
cloud evolution for dv = -a * v * dt + sigma * dW_t.
"""
import numpy as np


def simulate_ou_ensemble(a=1.5, sigma=0.8, v0=2.0, T=3.0, dt=0.01, n_paths=4000, seed=42):
    rng = np.random.default_rng(seed)
    n_steps = int(round(T / dt))
    t = np.linspace(0.0, T, n_steps + 1)
    v = np.zeros((n_paths, n_steps + 1))
    v[:, 0] = v0

    # Eq. (2): Euler-Maruyama step dv ~= -a*v*dt + sigma*sqrt(dt)*eps
    sqrt_dt = np.sqrt(dt)
    for k in range(n_steps):
        eps = rng.standard_normal(n_paths)
        v[:, k + 1] = v[:, k] - a * v[:, k] * dt + sigma * sqrt_dt * eps

    # Eqs. (13)-(14): Exact FPK analytical mean and variance
    mean_exact = v0 * np.exp(-a * t)
    var_exact = (sigma ** 2) / (2.0 * a) * (1.0 - np.exp(-2.0 * a * t))
    return t, v, mean_exact, var_exact


if __name__ == "__main__":
    a, sigma, v0, T = 1.5, 0.8, 2.0, 3.0
    t, v, mean_ex, var_ex = simulate_ou_ensemble(a=a, sigma=sigma, v0=v0, T=T)
    print(f"=== Scalar FPK Demo (a={a}, sigma={sigma}, v0={v0}) ===")
    for idx in [0, 50, 100, 300]:
        print(
            f"t={t[idx]:4.2f}s | Emp Mean={v[:, idx].mean():+.4f} (Exact={mean_ex[idx]:+.4f}) | "
            f"Emp Var={v[:, idx].var():.4f} (Exact={var_ex[idx]:.4f})"
        )
    print(f"Stationary variance sigma^2/(2a) = {sigma**2 / (2*a):.4f}")
