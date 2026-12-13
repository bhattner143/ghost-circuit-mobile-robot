"""
fish_fpk_simulation.py — Runnable companion for Sections IV–VII & IX (Eqs. 38–98, Alg. 2)
Implements the free planar 4-link articulated fish in a stochastic travelling-wave
vortex wake using Gauss quadrature drag, semi-implicit Euler integration, and
Particle FPK outer-loop morphological learning (tuning 3 springs + 3 dampers).
"""
import numpy as np

# Physical constants from Section IX
N_LINKS = 4
N_JOINTS = 3
L_LINK = 0.075          # m (total fish length = 0.30 m)
M_LINK = 0.08           # kg
I_LINK = M_LINK * (L_LINK ** 2) / 12.0
RHO = 1000.0            # kg/m^3
CT_AT = 0.0015          # m^2 (tangential drag area per link)
CN_AN = 0.0080          # m^2 (normal drag area per link)

# Wake parameters from Section IX (Eqs. 61-65)
W_ENV = 0.10            # m
U0 = 0.08               # m/s
KAPPA = 2.0 * np.pi / 0.28
AW = 0.22 / KAPPA       # m^2/s (cross-flow amplitude 0.22 m/s)

# Parameter bounds (Section IX.B, Eqs. 77-78)
K_MIN, K_MAX = 0.006, 0.120
C_MIN, C_MAX = 0.0008, 0.018
THETA_MIN = np.array([K_MIN]*3 + [C_MIN]*3)
THETA_MAX = np.array([K_MAX]*3 + [C_MAX]*3)

S_MAT = np.zeros((3, 6))
S_MAT[:, 3:] = np.eye(3)

# 2-point Gauss quadrature offsets along each link: [-1/(2*sqrt(3)), +1/(2*sqrt(3))] * L
GAUSS_S = np.array([0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0)])


def xi_to_theta(xi):
    """Eq. (78): Log-normalised box [0,1]^6 -> physical (k1,k2,k3,c1,c2,c3)."""
    return THETA_MIN * np.exp(xi * np.log(THETA_MAX / THETA_MIN))


def theta_to_xi(theta):
    """Eq. (77): Physical (k,c) -> log-normalised box [0,1]^6."""
    return np.log(theta / THETA_MIN) / np.log(THETA_MAX / THETA_MIN)


def kinematics_and_jacobians(q):
    """Eqs. (38)-(42): Compute link angles, centres, and centre/angular Jacobians."""
    x, y, psi, b1, b2, b3 = q
    betas = [b1, b2, b3]
    phis = np.zeros(N_LINKS)
    phis[0] = psi
    for i in range(1, N_LINKS):
        phis[i] = phis[i - 1] + betas[i - 1]

    cos_p = np.cos(phis)
    sin_p = np.sin(phis)
    t_vecs = np.stack([cos_p, sin_p], axis=1)        # (4, 2)
    n_vecs = np.stack([-sin_p, cos_p], axis=1)       # (4, 2)

    # Angular Jacobians h_i = grad_q(phi_i), shape (4, 6)
    H_ang = np.zeros((N_LINKS, 6))
    H_ang[:, 2] = 1.0
    for i in range(1, N_LINKS):
        H_ang[i, 3:3 + i] = 1.0

    # Link joint origins and centres of mass
    origins = np.zeros((N_LINKS, 2))
    origins[0] = [x, y]
    for i in range(1, N_LINKS):
        origins[i] = origins[i - 1] + L_LINK * t_vecs[i - 1]

    # Jacobian of Any point at fraction alpha along link i: J_{i,alpha}
    def point_pos_and_jac(i, alpha):
        pos = origins[i] + alpha * L_LINK * t_vecs[i]
        J = np.zeros((2, 6))
        J[0, 0] = 1.0
        J[1, 1] = 1.0
        for j in range(i):
            J[0, :] += -L_LINK * sin_p[j] * H_ang[j]
            J[1, :] +=  L_LINK * cos_p[j] * H_ang[j]
        J[0, :] += -alpha * L_LINK * sin_p[i] * H_ang[i]
        J[1, :] +=  alpha * L_LINK * cos_p[i] * H_ang[i]
        return pos, J

    # Mass matrix Eq. (42)
    M = np.zeros((6, 6))
    for i in range(N_LINKS):
        _, Ji = point_pos_and_jac(i, 0.5)
        M += M_LINK * (Ji.T @ Ji) + I_LINK * np.outer(H_ang[i], H_ang[i])

    return phis, t_vecs, n_vecs, H_ang, point_pos_and_jac, M


def coriolis_bias_analytic(q, v):
    """Eqs. (42) & (47): Fast exact M(q) and Christoffel Coriolis bias H(q,v)."""
    _, _, _, H_ang, pt_jac, M0 = kinematics_and_jacobians(q)
    phis = np.array([q[2], q[2]+q[3], q[2]+q[3]+q[4], q[2]+q[3]+q[4]+q[5]])
    cp, sp = np.cos(phis), np.sin(phis)

    Js = [pt_jac(i, 0.5)[1] for i in range(N_LINKS)]
    dM = np.zeros((6, 6, 6))  # dM[k, a, b] = d M_{ab} / d q_k
    for k in range(2, 6):
        for i in range(N_LINKS):
            dJi = np.zeros((2, 6))
            for j in range(i):
                if H_ang[j, k] != 0.0:
                    dJi[0, :] += -L_LINK * cp[j] * H_ang[j, k] * H_ang[j]
                    dJi[1, :] += -L_LINK * sp[j] * H_ang[j, k] * H_ang[j]
            if H_ang[i, k] != 0.0:
                dJi[0, :] += -0.5 * L_LINK * cp[i] * H_ang[i, k] * H_ang[i]
                dJi[1, :] += -0.5 * L_LINK * sp[i] * H_ang[i, k] * H_ang[i]
            term = M_LINK * (dJi.T @ Js[i] + Js[i].T @ dJi)
            dM[k] += term

    H = np.zeros(6)
    for i in range(6):
        Gamma_i = 0.5 * (dM[:, i, :].T + dM[:, i, :] - dM[i])
        H[i] = v @ Gamma_i @ v
    return M0, H


def wake_velocity(pos, gamma):
    """Eqs. (64)-(65): Travelling-wave incompressible cross-flow velocity."""
    x, y = pos
    fy = np.exp(-(y ** 2) / (2.0 * (W_ENV ** 2)))
    dfy = -(y / (W_ENV ** 2)) * fy
    uwx = U0 + AW * dfy * np.cos(KAPPA * x - gamma)
    uwy = AW * KAPPA * fy * np.sin(KAPPA * x - gamma)
    return np.array([uwx, uwy])


def simulate_trial(theta, seed, D_gamma=0.15, T=4.0, dt=0.008):
    """Run one 4-second free-swimming trial (Eqs. 91-98)."""
    rng = np.random.default_rng(seed)
    k_vec, c_vec = theta[:3], theta[3:]
    K_mat = np.diag(k_vec)
    C_mat = np.diag(c_vec)

    q = np.zeros(6)
    v = np.zeros(6)
    gamma = rng.uniform(0.0, 2.0 * np.pi)
    fs = rng.uniform(1.3 * 0.88, 1.3 * 1.12)
    Omega_s = 2.0 * np.pi * fs

    n_steps = int(round(T / dt))
    rm = 0.0
    bm = 0.0
    running_cost = 0.0
    pos_work = 0.0

    for step in range(n_steps):
        t = step * dt
        x, y, psi = q[0], q[1], q[2]
        beta = q[3:]
        bdot = v[3:]

        # Eqs. (91)-(92): Fixed active swimming torque law
        amp = np.clip(0.28 + 1.3 * x, 0.12, 0.75)
        d_off = np.array([np.clip(-1.2 * y - 0.45 * np.sin(psi), -0.4, 0.4), 0.0, 0.0])
        idx = np.arange(3)
        beta_d = amp * np.sin(2.0 * np.pi * 1.3 * t - 0.9 * idx) + d_off
        tau = np.clip(0.055 * (beta_d - beta) - 0.004 * bdot, -0.035, 0.035)

        # Running behavioural cost rate Eq. (93)
        p_act = float(np.sum(np.maximum(0.0, tau * bdot)))
        r_sq = x * x + y * y
        bend_ex = float(np.sum(np.maximum(0.0, np.abs(beta) - 1.2) ** 2))
        ell = (p_act + 1.5 * r_sq + 0.04 * (1.0 - np.cos(psi))
               + 0.015 * (v[0] ** 2 + v[1] ** 2) + 0.12 * bend_ex)
        running_cost += ell * dt
        pos_work += p_act * dt

        # Eqs. (94)-(95): 2-point Gauss quadrature fluid resistance per link
        _, t_vecs, n_vecs, _, pt_jac, _ = kinematics_and_jacobians(q)
        M, H = coriolis_bias_analytic(q, v)
        Qw = np.zeros(6)
        Df = np.zeros((6, 6))
        for i in range(N_LINKS):
            ti = t_vecs[i]
            ni = n_vecs[i]
            for alpha in GAUSS_S:
                pos_a, Ja = pt_jac(i, alpha)
                uw = wake_velocity(pos_a, gamma)
                w_rel = uw - Ja @ v
                wt = abs(float(ti @ w_rel))
                wn = abs(float(ni @ w_rel))
                # Half link area per quadrature point -> 0.5 * (0.5 * rho * C * A) = 0.25 * rho * CA
                R_ia = 0.25 * RHO * (CT_AT * wt * np.outer(ti, ti) + CN_AN * wn * np.outer(ni, ni))
                Qw += Ja.T @ (R_ia @ uw)
                Df += Ja.T @ R_ia @ Ja

        # Eqs. (96)-(98): Semi-implicit first-order integration step
        M_step = M + dt * (S_MAT.T @ C_mat @ S_MAT + Df) + (dt ** 2) * (S_MAT.T @ K_mat @ S_MAT)
        rhs = M @ v + dt * (S_MAT.T @ tau - S_MAT.T @ K_mat @ beta + Qw - H)
        v = np.linalg.solve(M_step, rhs)
        q = q + dt * v
        gamma = (gamma + Omega_s * dt + np.sqrt(2.0 * D_gamma * dt) * rng.standard_normal()) % (2.0 * np.pi)

        r_now = float(np.hypot(q[0], q[1]))
        rm = max(rm, r_now)
        bm = max(bm, float(np.max(np.abs(q[3:]))))

    # Terminal penalty Phi in Eq. (93)
    rT_sq = q[0] ** 2 + q[1] ** 2
    phi = 1.5 * rT_sq + 3.0 * (max(0.0, rm - 0.25) ** 2) + (max(0.0, bm - 1.2) ** 2)
    total_cost = running_cost + phi
    success = float((rm <= 0.25) and (bm <= 1.2))
    return total_cost, pos_work, rm, success


def evaluate_ensemble(xi, seeds, D_gamma=0.15):
    theta = xi_to_theta(xi)
    res = np.array([simulate_trial(theta, s, D_gamma=D_gamma) for s in seeds])
    return res.mean(axis=0)  # [mean_cost, mean_work, mean_rm, success_rate]


def run_algorithm_2(n_updates=16, n_particles=12, a_pert=0.035):
    """Algorithm 2 (Section IX.B): Particle FPK morphology learning in [0,1]^6."""
    theta0 = np.array([0.065, 0.065, 0.065, 0.010, 0.010, 0.010])
    xi = theta_to_xi(theta0)
    train_seeds = [10 + r for r in range(n_particles)]
    history = []

    J_curr = evaluate_ensemble(xi, train_seeds)[0]
    history.append((0, J_curr, xi_to_theta(xi).copy()))

    for m in range(n_updates):
        # Step 3: Paired Common-Random-Number central differences (Eq. 82)
        g_hat = np.zeros(6)
        for i in range(6):
            xi_p = xi.copy(); xi_p[i] = min(1.0, xi[i] + a_pert)
            xi_m = xi.copy(); xi_m[i] = max(0.0, xi[i] - a_pert)
            Jp = evaluate_ensemble(xi_p, train_seeds)[0]
            Jm = evaluate_ensemble(xi_m, train_seeds)[0]
            g_hat[i] = (Jp - Jm) / (xi_p[i] - xi_m[i])

        d_dir = g_hat / (np.linalg.norm(g_hat) + 1e-12)

        # Steps 4-5: Line search over eta in {0.22, 0.11, 0.055}
        best_J = J_curr
        best_xi = xi
        for eta in (0.22, 0.11, 0.055):
            cand_xi = np.clip(xi - eta * d_dir, 0.0, 1.0)
            Jc = evaluate_ensemble(cand_xi, train_seeds)[0]
            if Jc < best_J - 1e-7:
                best_J = Jc
                best_xi = cand_xi

        xi = best_xi
        J_curr = best_J
        history.append((m + 1, J_curr, xi_to_theta(xi).copy()))

    return xi_to_theta(xi), history


if __name__ == "__main__":
    theta0 = np.array([0.065, 0.065, 0.065, 0.010, 0.010, 0.010])
    theta_paper = np.array([0.120, 0.120, 0.04386, 0.00532, 0.018, 0.00147])

    test_seeds = list(range(100, 164))  # 64 independent test seeds
    base_coh = evaluate_ensemble(theta_to_xi(theta0), test_seeds, D_gamma=0.15)
    lrn_coh = evaluate_ensemble(theta_to_xi(theta_paper), test_seeds, D_gamma=0.15)

    print("=== 64-Trial Coherent-Wake Evaluation (fish_fpk_simulation.py) ===")
    print(f"Baseline: Cost={base_coh[0]:.4f} J-eq | Work={base_coh[1]:.4f} J | "
          f"PeakErr={base_coh[2]:.4f} m | Success={base_coh[3]*100:.2f}%")
    print(f"Learned : Cost={lrn_coh[0]:.4f} J-eq | Work={lrn_coh[1]:.4f} J | "
          f"PeakErr={lrn_coh[2]:.4f} m | Success={lrn_coh[3]*100:.2f}%")
    print(f"Relative changes: Cost {(lrn_coh[0]-base_coh[0])/base_coh[0]*100:+.1f}%, "
          f"Work {(lrn_coh[1]-base_coh[1])/base_coh[1]*100:+.1f}%")
