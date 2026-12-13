"""
linear_ghost_circuit.py — Runnable companion for Section III (Eqs. 26–37, Alg. 1)
Reproduces the exact stationary FPK synthesis of two coupled linear systems:
cost drops from 1.2607 to 0.9310 (-26.2%) while preserving stability margins.
"""
import numpy as np


def solve_lyapunov(M, Q_rhs):
    """Solve M @ X + X @ M.T + Q_rhs = 0 for X using Kronecker product."""
    n = M.shape[0]
    I = np.eye(n)
    # vec(M X + X M^T) = (I kron M + M kron I) vec(X)
    K_mat = np.kron(I, M) + np.kron(M, I)
    vec_X = np.linalg.solve(K_mat, -Q_rhs.ravel(order="F"))
    X = vec_X.reshape((n, n), order="F")
    return 0.5 * (X + X.T)


def spectral_abscissa(M):
    """Return alpha(M) = max_j Re(lambda_j(M))."""
    return float(np.max(np.real(np.linalg.eigvals(M))))


def assemble_system(theta):
    """Eq. (37): Assemble A(theta), B(theta), F(theta) from theta = (a12, a21, b12, b21)."""
    a12, a21, b12, b21 = theta
    A = np.array([[-0.35, a12], [a21, -1.20]], dtype=float)
    B = np.array([[1.0, b12], [b21, 1.0]], dtype=float)
    K0 = np.diag([0.65, 0.25])
    F = A - B @ K0
    return A, B, K0, F


def evaluate_cost_and_grad(theta, D, R, Q, lam=0.04):
    """Eqs. (30), (32), (33), (36): Exact FPK stationary cost and adjoint gradient."""
    A, B, K0, F = assemble_system(theta)
    L = R + K0.T @ Q @ K0
    Sigma = solve_lyapunov(F, D)        # Eq. (32): F Sigma + Sigma F^T + D = 0
    P = solve_lyapunov(F.T, L)          # Eq. (33): F^T P + P F + L = 0
    J = float(np.trace(L @ Sigma) + lam * np.dot(theta, theta))

    # Eq. (36): gi = tr(P (Fi Sigma + Sigma Fi^T)) + 2 * lam * theta_i
    dA_list = [
        np.array([[0.0, 1.0], [0.0, 0.0]]),  # dA/da12
        np.array([[0.0, 0.0], [1.0, 0.0]]),  # dA/da21
        np.zeros((2, 2)),
        np.zeros((2, 2)),
    ]
    dB_list = [
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        np.array([[0.0, 1.0], [0.0, 0.0]]),  # dB/db12
        np.array([[0.0, 0.0], [1.0, 0.0]]),  # dB/db21
    ]
    grad = np.zeros(4)
    for i in range(4):
        Fi = dA_list[i] - dB_list[i] @ K0
        grad[i] = np.trace(P @ (Fi @ Sigma + Sigma @ Fi.T)) + 2.0 * lam * theta[i]
    return J, grad, Sigma, P


def run_algorithm_1(n_updates=80, lam=0.04, delta=0.05, box=1.5):
    D = np.array([[0.60, 0.18], [0.18, 0.20]])
    R = np.diag([4.0, 0.5])
    Q = 0.2 * np.eye(2)
    theta = np.zeros(4)  # [a12, a21, b12, b21]
    history = []

    for m in range(n_updates + 1):
        A, B, K0, F = assemble_system(theta)
        J, grad, Sigma, P = evaluate_cost_and_grad(theta, D, R, Q, lam)
        history.append((m, J, theta.copy(), spectral_abscissa(A), spectral_abscissa(F)))
        if m == n_updates:
            break

        # Algorithm 1: Projected backtracking line search with stability check
        eta = 0.8
        accepted = False
        L = R + K0.T @ Q @ K0
        for _ in range(20):
            cand = np.clip(theta - eta * grad, -box, box)
            Ac, Bc, _, Fc = assemble_system(cand)
            if max(spectral_abscissa(Ac), spectral_abscissa(Fc)) > -delta:
                eta *= 0.5
                continue
            Sig_c = solve_lyapunov(Fc, D)
            Jc = float(np.trace(L @ Sig_c) + lam * np.dot(cand, cand))
            if Jc < J - 1e-12:
                theta = cand
                accepted = True
                break
            eta *= 0.5
        if not accepted:
            theta = theta.copy()
    return theta, history


if __name__ == "__main__":
    D = np.array([[0.60, 0.18], [0.18, 0.20]])
    R = np.diag([4.0, 0.5])
    Q = 0.2 * np.eye(2)

    # Check numeric vs analytic gradient at initial theta=0
    J0, g0, Sig0, P0 = evaluate_cost_and_grad(np.zeros(4), D, R, Q)
    eps = 1e-6
    g_num = np.zeros(4)
    for i in range(4):
        e = np.zeros(4); e[i] = eps
        Jp, _, _, _ = evaluate_cost_and_grad(e, D, R, Q)
        Jm, _, _, _ = evaluate_cost_and_grad(-e, D, R, Q)
        g_num[i] = (Jp - Jm) / (2 * eps)

    print("Initial Sigma(0):\n", Sig0)
    print("Initial P(0):\n", P0)
    print(f"Initial Cost J(0) = {J0:.6f}")
    print("Analytic grad g(0):", np.round(g0, 6))
    print("Numeric  grad g(0):", np.round(g_num, 6))

    theta_star, hist = run_algorithm_1()
    _, J_final, th_f, alpha_A, alpha_F = hist[-1]
    print(f"\nAfter 80 updates:")
    print(f"  Cost: {J0:.4f} -> {J_final:.4f} ({(J_final - J0)/J0 * 100:.1f}%)")
    print(f"  Learned (a12, a21, b12, b21) = {np.round(th_f, 4)}")
    print(f"  Stability: alpha(A) = {alpha_A:.4f}, alpha(F) = {alpha_F:.4f} (limit -0.05)")
