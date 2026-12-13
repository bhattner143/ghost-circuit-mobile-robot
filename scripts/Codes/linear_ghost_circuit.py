"""Two stable linear subsystems + FPK/Lyapunov morphological synthesis.

Run: python linear_ghost_circuit.py --output linear_results
Dependencies: numpy, scipy, matplotlib.
All coefficients are illustrative, dimensionless. No external model/API needed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
import matplotlib.pyplot as plt

# Individual systems are stable. Only the off-diagonal terms can adapt.
A0 = np.diag([-0.35, -1.20])
B0 = np.eye(2)
K = np.diag([0.65, 0.25])       # fixed state-feedback gain, u = -K x
R = np.diag([4.0, 0.5])        # state penalty, first state more important
Q = np.diag([0.2, 0.2])        # input penalty
L = R + K.T @ Q @ K
D = np.array([[0.60, 0.18], [0.18, 0.20]])  # correlated external disturbances
REG = 0.04                    # cost of establishing strong coupling
BOUND = 1.5
MARGIN = 0.05

# Four independently adjustable directed coupling coefficients.
E12 = np.array([[0., 1.], [0., 0.]])
E21 = E12.T
DF = np.array([E12, E21, -E12 @ K, -E21 @ K])


def matrices(theta):
    """theta = [a12, a21, b12, b21]; xdot = A x + B u + noise."""
    a12, a21, b12, b21 = theta
    A = A0 + a12 * E12 + a21 * E21
    B = B0 + b12 * E12 + b21 * E21
    return A, B, A - B @ K


def spectral_abscissa(M):
    return float(np.max(np.linalg.eigvals(M).real))


def evaluate(theta, diffusion=D, gradient=False):
    """Stationary FPK is Gaussian; solve the covariance equation exactly.

    Cost per unit time: E[x' R x + u' Q u] + REG*||theta||^2.
    Reject unstable open-loop or closed-loop compound designs.
    """
    A, B, F = matrices(theta)
    if max(spectral_abscissa(A), spectral_abscissa(F)) > -MARGIN:
        return (np.inf, None, None) if gradient else np.inf
    # SciPy solves F Sigma + Sigma F' = -D.
    Sigma = solve_continuous_lyapunov(F, -diffusion)
    J = float(np.trace(L @ Sigma) + REG * theta @ theta)
    if not gradient:
        return J
    # Backward generator/adjoint for relative running cost:
    # F' P + P F = -L. dJ/dtheta = tr[P(dF Sigma+Sigma dF')] + 2 REG theta.
    P = solve_continuous_lyapunov(F.T, -L)
    g = np.array([np.trace(P @ (d @ Sigma + Sigma @ d.T)) for d in DF])
    return J, g + 2 * REG * theta, Sigma


def learn(steps):
    """Projected gradient descent with a stability check and backtracking."""
    theta = np.zeros(4)
    history = []
    for i in range(steps + 1):
        J, g, Sigma = evaluate(theta, gradient=True)
        A, B, F = matrices(theta)
        history.append([i, J, *theta, spectral_abscissa(A), spectral_abscissa(F)])
        if i == steps:
            break
        eta = 0.8
        for _ in range(20):
            candidate = np.clip(theta - eta*g, -BOUND, BOUND)
            if evaluate(candidate) < J - 1e-12:
                theta = candidate
                break
            eta *= 0.5
    return theta, np.asarray(history)


def sample_cost(theta, seed=41, n=256, dt=0.01, duration=30.0):
    """Independent Euler-Maruyama check of the stationary Lyapunov prediction.
    Initialise in the exact stationary distribution to avoid burn-in bias.
    """
    _, _, F = matrices(theta)
    _, _, S = evaluate(theta, gradient=True)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2)) @ np.linalg.cholesky(S).T
    G = np.linalg.cholesky(D)
    trace, t = [], []
    total = np.zeros(n)
    steps = int(duration / dt)
    for j in range(steps):
        u = -x @ K.T
        total += (np.einsum('ni,ij,nj->n', x, R, x)
                  + np.einsum('ni,ij,nj->n', u, Q, u))*dt
        if j % 20 == 0:
            trace.append(x[0].copy())
            t.append(j*dt)
        x += dt * (x @ F.T) + np.sqrt(dt) * rng.standard_normal(x.shape) @ G.T
    costs = total / duration + REG * theta @ theta
    return float(costs.mean()), float(costs.std(ddof=1)/np.sqrt(n)), np.array(t), np.array(trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=80)
    parser.add_argument('--output', default='linear_results')
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    initial = np.zeros(4)
    theta, h = learn(args.steps)
    # Verify analytic derivatives against finite differences at initial design.
    analytic = evaluate(initial, gradient=True)[1]
    eps = 1e-5
    numerical = np.array([(evaluate(initial+eps*e)-evaluate(initial-eps*e))/(2*eps) for e in np.eye(4)])
    np.testing.assert_allclose(analytic, numerical, rtol=1e-5, atol=1e-7)
    assert np.all(np.diff(h[:,1]) <= 1e-10)
    mc0, se0, t, x0 = sample_cost(initial)
    mc1, se1, _, x1 = sample_cost(theta)
    results = dict(initial_cost=evaluate(initial), final_cost=evaluate(theta),
                   theta=theta.tolist(), initial_mc=mc0, initial_mc_se=se0,
                   final_mc=mc1, final_mc_se=se1,
                   open_loop_max_real=spectral_abscissa(matrices(theta)[0]),
                   closed_loop_max_real=spectral_abscissa(matrices(theta)[2]),
                   # Alternative fixed disturbance covariance, not used by learning.
                   validation_initial=evaluate(initial, diffusion=np.array([[.5,.12],[.12,.3]])),
                   validation_final=evaluate(theta, diffusion=np.array([[.5,.12],[.12,.3]])))
    (out/'linear_summary.json').write_text(json.dumps(results, indent=2))
    np.savetxt(out/'linear_history.csv', h, delimiter=',',
               header='iteration,cost,a12,a21,b12,b21,open_max_real,closed_max_real', comments='')
    fig, ax = plt.subplots(3, 1, figsize=(6.5,6.6), sharex=True)
    ax[0].plot(h[:,0], h[:,1], lw=2); ax[0].set_ylabel('Expected cost rate')
    for j, label in enumerate(['$a_{12}$','$a_{21}$','$b_{12}$','$b_{21}$']):
        ax[1].plot(h[:,0], h[:,2+j], label=label)
    ax[1].legend(ncol=4, frameon=False); ax[1].set_ylabel('Coupling')
    ax[2].plot(h[:,0],h[:,6],label='Open loop'); ax[2].plot(h[:,0],h[:,7],label='Closed loop')
    ax[2].axhline(-MARGIN, color='0.45', ls=':', label='Stability limit')
    ax[2].legend(frameon=False,loc='best'); ax[2].set_ylabel('Max Re(eigenvalue)'); ax[2].set_xlabel('Morphology update')
    for a in ax: a.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out/'linear_learning.pdf'); fig.savefig(out/'linear_learning.png',dpi=180); plt.close(fig)
    fig, ax = plt.subplots(2,1,figsize=(6.5,4),sharex=True)
    for j in range(2):
        ax[j].plot(t,x0[:,j],alpha=.7,label='Uncoupled')
        ax[j].plot(t,x1[:,j],alpha=.8,label='Learned')
        ax[j].set_ylabel(f'$x_{j+1}$'); ax[j].grid(alpha=.2)
    ax[0].legend(frameon=False); ax[-1].set_xlabel('Time');fig.tight_layout()
    fig.savefig(out/'linear_trajectories.png',dpi=180);plt.close(fig)
    print(json.dumps(results,indent=2))

if __name__ == '__main__':
    main()
