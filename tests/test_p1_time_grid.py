"""QSpinSolver.solve must end exactly at t_span[1] (no overshoot, no spurious extra step)."""
import numpy as np
import pytest
from qllg import SpinSystem, StateBuilder, QSpinSolver

N = 4


def run(t_span, dt):
    H = SpinSystem(N, 0.5).build_heisenberg_hamiltonian(J=1.0, D_z=0.2, B=(0.5, 0.2, 0.3)).tocsr()
    st = StateBuilder.antiferromagnetic(n_spins=N, rank=2)
    sol = QSpinSolver(H=H, equation="qllg", kappa=0.2, backend="cpu")
    times = []
    sol.solve(st, t_span=t_span, dt=dt, callback=lambda t, x: times.append(t))
    return np.array(times)


@pytest.mark.parametrize("t_span,dt", [((0.0, 1.0), 0.01),
                                       ((0.0, 1.11), 0.01),      # 1.11/0.01 = 111.00000000000001 in floating point
                                       ((0.0, 4.44), 0.01),
                                       ((0.0, 1.0), 0.0671),     # dt does not divide the span
                                       ((0.5, 1.5), 0.3),
                                       ((0.0, 0.9), 0.1),        # naive `while t < tf` loop takes an extra ~1e-16 step here
                                       ((0.0, 6.0), 0.1),
                                       ((0.0, 4.8), 0.1)])
def test_run_ends_exactly_at_tf(t_span, dt):
    times = run(t_span, dt)
    assert abs(times[-1] - t_span[1]) < 1e-12, f"ended at {times[-1]!r}, expected {t_span[1]}"
    d = np.diff(times)
    assert np.all(d > 1e-6 * dt) and np.all(d <= dt + 1e-12)        # no zero-length (or overlong) steps
    assert len(times) == int(np.ceil((t_span[1] - t_span[0]) / dt - 1e-9)) + 1   # minimal number of steps


# ---- additional time-grid tests --------------------------------------------------------------
def test_tiny_time_units_remainder_not_dropped():
    """Scale-free tolerance: span = 3.5e-14, dt = 1e-14 -> 3 full steps plus a half step, ending at tf."""
    times = run((0.0, 3.5e-14), 1e-14)
    assert len(times) == 5
    assert abs(times[-1] - 3.5e-14) <= 1e-9 * 3.5e-14


@pytest.mark.parametrize("t_span,dt", [((0.0, 1.0), 0.01), ((0.0, 6.0), 0.1), ((0.0, 0.9), 0.1),
                                       ((0.0, 1.0), 0.0671), ((0.5, 1.5), 0.3), ((0.0, 1.11), 0.01)])
def test_last_callback_time_is_exactly_tf(t_span, dt):
    assert run(t_span, dt)[-1] == t_span[1]


@pytest.mark.parametrize("bad_dt", [0.0, -0.1, np.nan, np.inf])
def test_invalid_dt_raises(bad_dt):
    with pytest.raises(ValueError):
        run((0.0, 1.0), bad_dt)


@pytest.mark.parametrize("bad_span", [(1.0, 0.0), (0.0, np.nan), (np.nan, 1.0), (0.0, np.inf)])
def test_invalid_t_span_raises(bad_span):
    with pytest.raises(ValueError):
        run(bad_span, 0.1)


def test_zero_span_returns_initial_state_with_single_callback():
    times = run((0.3, 0.3), 0.1)
    assert list(times) == [0.3]
