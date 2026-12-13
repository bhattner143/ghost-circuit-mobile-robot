"""
wake_power.py — Runnable companion for Section VIII (Eqs. 83–90)
Computes exact stationary wake power absorbed by a single torsional joint
in a noisy vortex wake and verifies Eq. (89) against Euler–Maruyama simulation.
"""
import numpy as np


def analytic_wake_power(k, I=0.002, c=0.012, Tw=0.025, fs=1.5, D_gamma=0.0):
    """Eq. (89): Exact stationary mean absorbed wake power Pw (Watts)."""
    Omega_s = 2.0 * np.pi * fs
    s = D_gamma - 1j * Omega_s
    # B = E[beta * exp(i*gamma)], U = s * B
    resp = s / (k + c * s + I * (s ** 2))
    return 0.5 * (Tw ** 2) * np.real(resp)


def monte_carlo_wake_power(k, I=0.002, c=0.012, Tw=0.025, fs=1.5, D_gamma=2.0,
                           T=25.0, dt=0.002, n_paths=400, seed=7):
    """Euler–Maruyama verification of Eqs. (63) & (83)."""
    rng = np.random.default_rng(seed)
    Omega_s = 2.0 * np.pi * fs
    n_steps = int(round(T / dt))
    beta = np.zeros(n_paths)
    u = np.zeros(n_paths)
    gamma = rng.uniform(0.0, 2.0 * np.pi, size=n_paths)

    burn_in = n_steps // 3
    power_acc = 0.0
    count = 0
    sqrt_2D_dt = np.sqrt(2.0 * D_gamma * dt)

    for step in range(n_steps):
        torque_w = Tw * np.cos(gamma)
        if step >= burn_in:
            power_acc += float(np.mean(torque_w * u))
            count += 1
        du = (-k * beta - c * u + torque_w) / I * dt
        beta = beta + u * dt
        u = u + du
        gamma = (gamma + Omega_s * dt + sqrt_2D_dt * rng.standard_normal(n_paths)) % (2.0 * np.pi)

    return power_acc / count


if __name__ == "__main__":
    I, c, Tw, fs = 0.002, 0.012, 0.025, 1.5
    Omega_s = 2.0 * np.pi * fs
    k_res = I * (Omega_s ** 2)
    print(f"Resonant stiffness k_res = I * Omega_s^2 = {k_res:.5f} N*m/rad")
    for Dg in [0.0, 2.0, 8.0]:
        pw_ex = analytic_wake_power(k_res, I, c, Tw, fs, Dg) * 1e3
        pw_mc = monte_carlo_wake_power(k_res, I, c, Tw, fs, Dg) * 1e3
        print(f"D_gamma={Dg:4.1f} rad^2/s | Exact Eq.(89)={pw_ex:6.3f} mW | Monte Carlo={pw_mc:6.3f} mW")
