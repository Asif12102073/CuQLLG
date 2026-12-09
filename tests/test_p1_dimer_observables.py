"""Dimer observables used for PRL Figs. 2-4: Bloch vectors, correlation matrix T_kl, Bell nonlocality B(rho)."""
import numpy as np
import pytest
from qllg.backend import Backend
from qllg.states import LowRankState
from qllg.observables import (dimer_pauli_coefficients, correlation_matrix_dimer, bell_nonlocality_dimer,
                              chsh_bell_parameter_dimer, wootters_concurrence_dimer)

BK = Backend(use_gpu=False)
s2 = np.sqrt(2)
BELL = {"Psi-": [0, 1, -1, 0], "Psi+": [0, 1, 1, 0], "Phi+": [1, 0, 0, 1], "Phi-": [1, 0, 0, -1]}


def pure(psi):
    psi = np.asarray(psi, dtype=complex); psi = psi / np.linalg.norm(psi)
    return LowRankState(V=psi.reshape(4, 1), lambda_vec=np.array([1.0]))


def from_rho(rho):
    w, v = np.linalg.eigh(rho); k = w > 1e-12
    return LowRankState(V=v[:, k], lambda_vec=w[k])


def random_state(rng, r):
    A = rng.standard_normal((4, r)) + 1j * rng.standard_normal((4, r)); rho = A @ A.conj().T
    return from_rho(rho / np.trace(rho))


def test_singlet_and_triplet_correlation_matrices():
    assert np.allclose(correlation_matrix_dimer(pure(BELL["Psi-"]), BK), -np.eye(3), atol=1e-12)    # PRL Fig. 2a limit
    assert np.allclose(correlation_matrix_dimer(pure(BELL["Psi+"]), BK), np.diag([1, 1, -1]), atol=1e-12)
    assert np.allclose(correlation_matrix_dimer(pure(BELL["Phi+"]), BK), np.diag([1, -1, 1]), atol=1e-12)


def test_product_state_up_down():
    r1, r2, T = dimer_pauli_coefficients(pure([0, 1, 0, 0]), BK)      # |up, down>
    assert np.allclose(r1, [0, 0, 1]) and np.allclose(r2, [0, 0, -1])
    assert np.allclose(T, np.diag([0, 0, -1]))
    assert bell_nonlocality_dimer(pure([0, 1, 0, 0]), BK) == 0.0


@pytest.mark.parametrize("name", list(BELL))
def test_bell_states_are_maximally_nonlocal(name):
    s = pure(BELL[name])
    assert abs(bell_nonlocality_dimer(s, BK) - 1.0) < 1e-12
    assert abs(chsh_bell_parameter_dimer(s, BK) - 2 * s2) < 1e-12
    for r in dimer_pauli_coefficients(s, BK)[:2]:
        assert np.abs(r).max() < 1e-12                                 # reduced states fully mixed: Bloch vector 0


@pytest.mark.parametrize("p", [0.5, 0.7, 1 / s2, 0.72, 0.9, 1.0])
def test_werner_nonlocality_threshold(p):
    """Werner state: T = -p*1, B = sqrt(max(2p^2 - 1, 0)); nonlocal iff p > 1/sqrt(2) (PRL ref. 25)."""
    v = np.array(BELL["Psi-"]) / s2
    s = from_rho((1 - p) / 4 * np.eye(4) + p * np.outer(v, v))
    assert abs(bell_nonlocality_dimer(s, BK) - np.sqrt(max(2 * p ** 2 - 1, 0))) < 1e-7
    assert (bell_nonlocality_dimer(s, BK) > 1e-6) == (p > 1 / s2 + 1e-9)


def test_random_states_consistency_and_local_unitary_invariance():
    rng = np.random.default_rng(3)
    for _ in range(200):
        s = random_state(rng, int(rng.integers(1, 5)))
        B = bell_nonlocality_dimer(s, BK); S = chsh_bell_parameter_dimer(s, BK)
        assert 0 <= B <= 1 + 1e-9
        if S > 2 + 1e-12:
            assert abs(S - 2 * np.sqrt(1 + B ** 2)) < 1e-9   # S = 2 sqrt(1 + B^2) whenever CHSH is violated
        else:
            assert B < 1e-6
        # local unitaries U1 (x) U2 leave the singular values of T, hence B, unchanged
        U1, _ = np.linalg.qr(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
        U2, _ = np.linalg.qr(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
        U = np.kron(U1, U2)
        s2_ = LowRankState(V=U @ s.V, lambda_vec=s.lambda_vec)
        assert abs(bell_nonlocality_dimer(s2_, BK) - B) < 1e-9
        assert abs(wootters_concurrence_dimer(s2_, BK) - wootters_concurrence_dimer(s, BK)) < 1e-7


def test_wrong_size_raises():
    with pytest.raises(ValueError):
        correlation_matrix_dimer(LowRankState(V=np.eye(8, 1, dtype=complex), lambda_vec=np.array([1.0])), BK)
