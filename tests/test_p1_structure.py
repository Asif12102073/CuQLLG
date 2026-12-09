"""P1 test 6: structure preservation, tested on the equations themselves rather than on the projected state.

The library resets the spectrum to its initial value every step (rho = V Lambda_0 V^H), so checks of trace, purity,
Hermiticity and positivity on the *projected* state hold by construction. What can fail on a physics error is
(a) the right-hand side, (b) the energy law, and (c) how much the projection changes the step. Tested here:

  A. rho_dot from `_compute_rhs` solves the operator equation (residual ~1e-16), also with hbar != 1, for ranks 1-4,
     degenerate weights and a full-rank state (empty complement):
        q-LLG: rho_dot = (i/hbar)[rho,H] + i k [rho, rho_dot]
        q-LL : rho_dot = (i/hbar)[rho,H] - (k/hbar)[rho,[rho,H]]
  B. rho_dot is Hermitian, traceless and tangent to the isospectral manifold: Tr(rho^m rho_dot) = 0 for all m.
  C. Energy law:  q-LLG  dE/dt = -hbar k Tr(rho_dot^2);   q-LL  dE/dt = -(k/hbar) ||[H,rho]||_F^2   (both <= 0).
  D. Energy is non-increasing along a trajectory.
  E. A dense, unprojected RK4 step drifts in spectrum only at the local-error order h^5, and differs from the library's
     projected step at the same order, so the projection does not degrade the order-4 integrator.
  F. Results do not depend on the basis chosen inside a degenerate eigenspace.
  G. hbar enters only through H/hbar.
"""
import numpy as np
import pytest
from qllg import SpinSystem, StateBuilder, QSpinSolver, expectation_value
from qllg.states import LowRankState

KAPPA = 0.5


def ham(n, seed=1, D=0.3):
    B = tuple(np.random.default_rng(seed).uniform(-1, 1, 3))
    return SpinSystem(n, 0.5).build_heisenberg_hamiltonian(J=1.0, D_z=D, B=B).tocsr()


def rand_state(N, r, seed, lam=None):
    rng = np.random.default_rng(seed)
    V, _ = np.linalg.qr(rng.standard_normal((N, r)) + 1j * rng.standard_normal((N, r)))
    if lam is None:
        lam = rng.random(r) + 0.1
        lam = lam / lam.sum()
    return LowRankState(V=V, lambda_vec=np.asarray(lam, float))


def dense(V, lam):
    return (V * lam) @ V.conj().T


def rho_dot(sol, V, lam):
    Z, W = sol._compute_rhs(V, lam)
    return Z @ V.conj().T + V @ W.conj().T


def comm(a, b):
    return a @ b - b @ a


CASES = [(4, 1, None), (4, 2, None), (4, 3, None), (4, 4, None), (4, 3, [0.4, 0.4, 0.2]),
         (2, 4, None)]                                     # last: full rank on N = 4 (empty complement)
CASE_IDS = ["r1", "r2", "r3", "r4", "r3_degenerate", "full_rank_N4"]


@pytest.fixture(params=[("qllg", 1.0), ("qllg", 0.658), ("qll", 1.0), ("qll", 0.658)], ids=lambda p: f"{p[0]}-hbar{p[1]}")
def eqh(request):
    return request.param


@pytest.fixture(params=CASES, ids=CASE_IDS)
def case(request):
    return request.param


def setup(eqh, case):
    eq, hbar = eqh
    n, r, lam = case
    H = ham(n)
    sol = QSpinSolver(H=H, equation=eq, kappa=KAPPA, hbar=hbar)
    st = rand_state(2 ** n, r, 10 + r, lam)
    return eq, hbar, H.toarray(), sol, st, dense(st.V, st.lambda_vec), rho_dot(sol, st.V, st.lambda_vec)


# ---------------------------------------------------------------------------------------------- A, B, C
def test_rhs_solves_the_operator_equation(eqh, case):
    eq, hbar, H, sol, st, rho, rd = setup(eqh, case)
    if eq == "qllg":
        res = rd - (1j / hbar) * comm(rho, H) - 1j * KAPPA * comm(rho, rd)
    else:
        res = rd - (1j / hbar) * comm(rho, H) + (KAPPA / hbar) * comm(rho, comm(rho, H))
    assert np.abs(res).max() < 1e-12


def test_rhs_is_hermitian_traceless_and_isospectral(eqh, case):
    *_, rho, rd = setup(eqh, case)
    assert np.abs(rd - rd.conj().T).max() < 1e-12
    assert abs(np.trace(rd)) < 1e-12
    for m in (1, 2, 3, 4):
        assert abs(np.trace(np.linalg.matrix_power(rho, m) @ rd)) < 1e-12      # d/dt Tr rho^(m+1) = 0


def test_energy_law(eqh, case):
    eq, hbar, H, sol, st, rho, rd = setup(eqh, case)
    dE = np.real(np.trace(H @ rd))
    expected = -hbar * KAPPA * np.real(np.trace(rd @ rd)) if eq == "qllg" else -(KAPPA / hbar) * np.linalg.norm(comm(H, rho)) ** 2
    assert abs(dE - expected) < 1e-12
    assert dE <= 1e-14


# ---------------------------------------------------------------------------------------------- D
@pytest.mark.parametrize("eq", ["qllg", "qll"])
@pytest.mark.parametrize("rank", [2, 3])
def test_energy_non_increasing_along_trajectory(eq, rank):
    n = 6
    H = ham(n, seed=2)
    st = StateBuilder.antiferromagnetic(n_spins=n, rank=2) if rank == 2 else rand_state(2 ** n, 3, 5, [0.5, 0.3, 0.2])
    sol = QSpinSolver(H=H, equation=eq, kappa=0.2, backend="cpu")
    E = []
    sol.solve(st, t_span=(0, 1.0), dt=0.005, callback=lambda t, x: E.append(expectation_value(H, x, sol.backend)))
    E = np.array(E)
    assert np.all(np.diff(E) < 1e-12)
    assert E[-1] < E[0] - 1e-4                      # and it actually relaxes


# ---------------------------------------------------------------------------------------------- E
def _dense_unprojected_rk4(sol, rho, h, r):
    def f(K):
        w, v = np.linalg.eigh(0.5 * (K + K.conj().T))
        idx = np.argsort(w)[::-1][:r]
        return rho_dot(sol, v[:, idx], w[idx])           # eigenvalues of the *current* stage, not the initial ones
    k1 = f(rho); k2 = f(rho + 0.5 * h * k1); k3 = f(rho + 0.5 * h * k2); k4 = f(rho + h * k3)
    return rho + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@pytest.mark.parametrize("eq", ["qllg", "qll"])
@pytest.mark.parametrize("r,lam", [(2, [0.7, 0.3]), (3, [0.5, 0.3, 0.2])])
def test_unprojected_step_drifts_only_at_local_error_order(eq, r, lam):
    H = ham(4, seed=3)
    sol = QSpinSolver(H=H, equation=eq, kappa=KAPPA, backend="cpu")
    st = rand_state(16, r, 11, lam)
    rho0 = dense(st.V, st.lambda_vec)
    hs = np.array([0.1, 0.05, 0.025, 0.0125])
    drift, diff = [], []
    for h in hs:
        ru = _dense_unprojected_rk4(sol, rho0, h, r)
        drift.append(np.abs(np.sort(np.linalg.eigvalsh(ru))[::-1][:r] - st.lambda_vec).max())
        new = sol.step(st, h)
        diff.append(np.abs(dense(new.V, new.lambda_vec) - ru).max())
    for name, y in (("spectrum drift", drift), ("projected - unprojected", diff)):
        slope = np.polyfit(np.log(hs), np.log(y), 1)[0]
        assert 4.4 < slope < 5.6, f"{name}: slope {slope:.2f}, values {y}"
    assert max(drift) < 1e-5 and max(diff) < 1e-5


# ---------------------------------------------------------------------------------------------- F, G
@pytest.mark.parametrize("eq", ["qllg", "qll"])
def test_basis_independence_inside_degenerate_subspace(eq):
    H = ham(4, seed=4)
    sol = QSpinSolver(H=H, equation=eq, kappa=KAPPA, backend="cpu")
    st = rand_state(16, 3, 21, [0.4, 0.4, 0.2])
    U = np.eye(3, dtype=complex)
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    U[:2, :2] = q                                       # rotate inside the two-fold degenerate eigenspace only
    st2 = LowRankState(V=st.V @ U, lambda_vec=st.lambda_vec)
    assert np.abs(dense(st.V, st.lambda_vec) - dense(st2.V, st2.lambda_vec)).max() < 1e-14
    assert np.abs(rho_dot(sol, st.V, st.lambda_vec) - rho_dot(sol, st2.V, st2.lambda_vec)).max() < 1e-12
    a, b = sol.step(st, 0.05), sol.step(st2, 0.05)
    assert np.abs(dense(a.V, a.lambda_vec) - dense(b.V, b.lambda_vec)).max() < 1e-11


@pytest.mark.parametrize("eq", ["qllg", "qll"])
def test_hbar_enters_only_through_H_over_hbar(eq):
    hbar = 0.658
    H = ham(4, seed=5)
    st = rand_state(16, 2, 31, [0.7, 0.3])
    a = QSpinSolver(H=H, equation=eq, kappa=KAPPA, hbar=hbar, backend="cpu").step(st, 0.05)
    b = QSpinSolver(H=H / hbar, equation=eq, kappa=KAPPA, hbar=1.0, backend="cpu").step(st, 0.05)
    assert np.abs(dense(a.V, a.lambda_vec) - dense(b.V, b.lambda_vec)).max() < 1e-12
