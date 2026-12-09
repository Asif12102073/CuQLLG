"""P1 tests 4 and 5: exact limits of the solver.

Test 4: kappa = 0 must reproduce exact unitary (von Neumann) evolution for both equations, for mixed rank-2/3 states.
Test 5: for a rank-1 state the equations have closed-form solutions,
    q-LLG (CPC Eq. 6.3):   psi(t) ~ exp(-i H_t t) psi0,  H_t = (1 - i k)/(1 + k^2) H
    q-LL  (LREI Eq. 1.4):  psi(t) ~ exp(-i (1 - i k) H t) psi0
(normalised), and RK4 must converge to them with slope 4 in dt.
"""
import numpy as np
import pytest
import scipy.sparse.linalg as sla
from qllg import SpinSystem, StateBuilder, QSpinSolver
from qllg.states import LowRankState

N_SPINS = 6
FIELDS = {"weak": (0.8, 0.3, 0.5), "stiff": (8.0, 3.0, 5.0)}


def ham(B, n=N_SPINS):
    return SpinSystem(n, 0.5).build_heisenberg_hamiltonian(J=1.0, D_z=0.3, B=B).tocsr()


def dense(state, backend):
    V, lam = backend.to_host(state.V), backend.to_host(state.lambda_vec)
    return (V * lam) @ V.conj().T


def exact_rho(H, V0, lam, t, mode, kappa=0.0):
    out = 0
    for k in range(V0.shape[1]):
        Hc = {"unitary": H, "qllg": (1 - 1j * kappa) / (1 + kappa ** 2) * H, "qll": (1 - 1j * kappa) * H}[mode]
        psi = sla.expm_multiply(-1j * Hc * t, V0[:, k]) if t > 0 else V0[:, k]
        if mode != "unitary":
            psi = psi / np.linalg.norm(psi)
        out = out + lam[k] * np.outer(psi, psi.conj())
    return out


def neel_pure(n=N_SPINS):
    psi = np.zeros(2 ** n, dtype=complex)
    psi[sum(1 << b for b in range(0, n, 2))] = 1.0
    return StateBuilder.pure_state(psi)


def random_rank3(n=N_SPINS, seed=5):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((2 ** n, 3)) + 1j * rng.standard_normal((2 ** n, 3))
    V, _ = np.linalg.qr(A)
    return LowRankState(V=V, lambda_vec=np.array([0.5, 0.3, 0.2]))


def kappa0_error(eq, state, dt, T=1.0):
    H = ham(FIELDS["weak"])
    V0, lam0 = np.asarray(state.V), np.asarray(state.lambda_vec)
    sol = QSpinSolver(H=H, equation=eq, kappa=0.0, backend="cpu")
    errs = []
    every = int(round(0.1 / dt))
    k = [0]

    def cb(t, x):
        if k[0] % every == 0:
            errs.append(np.abs(dense(x, sol.backend) - exact_rho(H, V0, lam0, t, "unitary")).max())
        k[0] += 1

    sol.solve(state, t_span=(0, T), dt=dt, callback=cb)
    return max(errs)


# ----------------------------------------------------------------------------- test 4
@pytest.mark.parametrize("eq", ["qllg", "qll"])
@pytest.mark.parametrize("make_state", [lambda: StateBuilder.antiferromagnetic(n_spins=N_SPINS, rank=2), random_rank3],
                         ids=["rank2_neel", "rank3_random"])
def test_kappa_zero_matches_unitary_evolution(eq, make_state):
    assert kappa0_error(eq, make_state(), dt=0.005) < 1e-8      # observed ~3e-10


@pytest.mark.parametrize("eq", ["qllg", "qll"])
def test_kappa_zero_error_scales_as_dt4(eq):
    e1 = kappa0_error(eq, StateBuilder.antiferromagnetic(n_spins=N_SPINS, rank=2), dt=0.01)
    e2 = kappa0_error(eq, StateBuilder.antiferromagnetic(n_spins=N_SPINS, rank=2), dt=0.005)
    assert 12 < e1 / e2 < 20                                     # 2^4 = 16


# ----------------------------------------------------------------------------- test 5
def pure_error(eq, B, dt, kappa=0.1, T=1.0):
    H, st = ham(B), neel_pure()
    sol = QSpinSolver(H=H, equation=eq, kappa=kappa, backend="cpu")
    fin = sol.solve(st, t_span=(0, T), dt=dt)
    return np.linalg.norm(dense(fin, sol.backend) - exact_rho(H, np.asarray(st.V), np.array([1.0]), T, eq, kappa))


@pytest.mark.parametrize("field", ["weak", "stiff"])
@pytest.mark.parametrize("eq", ["qllg", "qll"])
def test_pure_state_convergence_slope_is_4(eq, field):
    dts = np.array([0.04, 0.02, 0.01, 0.005])
    errs = np.array([pure_error(eq, FIELDS[field], dt) for dt in dts])
    assert np.all(errs > 1e-9)                                   # stay above round-off
    slope = np.polyfit(np.log(dts), np.log(errs), 1)[0]
    assert 3.8 < slope < 4.2, f"slope {slope:.2f}, errors {errs}"


@pytest.mark.parametrize("field", ["weak", "stiff"])
def test_practical_step_rule_dt_times_normH(field):
    """Choose dt = T / ceil(T ||H|| / 0.3), so dt ||H|| <= 0.3 and dt divides T: error < 1e-3 (observed 1e-4 level).

    The error is a universal function of x = dt ||H|| for both fields: x = 0.2 -> 3e-5, 0.4 -> 4e-4,
    0.8 -> 6e-3, 1.6 -> 9e-2, 3 -> O(1). (dt must divide T: otherwise the run ends at the wrong time.)
    """
    H = ham(FIELDS[field]); ev = np.linalg.eigvalsh(H.toarray()); normH = max(abs(ev[0]), abs(ev[-1]))
    dt = 1.0 / np.ceil(normH / 0.3)
    assert pure_error("qllg", FIELDS[field], dt=dt) < 1e-3


def test_large_step_degrades_gracefully_no_blowup():
    """At dt*||H|| ~ 3 the answer is wrong (O(1) error) but stays a valid state: the projection prevents blow-up."""
    B = FIELDS["stiff"]; H = ham(B); st = neel_pure()
    sol = QSpinSolver(H=H, equation="qllg", kappa=0.1, backend="cpu")
    fin = sol.solve(st, t_span=(0, 1.0), dt=0.1)
    rho = dense(fin, sol.backend)
    assert np.all(np.isfinite(rho)) and abs(np.trace(rho) - 1) < 1e-10
    assert np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))[0] > -1e-10
