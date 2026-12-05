import numpy as np
import pytest

from diagnostics import record_loss_history, track_convergence


def test_record_loss_history_matches_param_history():
    def quadratic(w):
        return float(np.sum(w**2))

    history = [np.array([2.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 0.0])]
    losses = record_loss_history(quadratic, history)
    assert losses == [4.0, 1.0, 0.0]


def test_track_convergence_computes_stats_and_total_change():
    losses = [10.0, 6.0, 3.0, 1.0]
    stats = track_convergence(losses, window=2, tol=1e-4)

    assert stats["initial_loss"] == 10.0
    assert stats["final_loss"] == 1.0
    assert stats["total_change"] == pytest.approx(-9.0)
    assert stats["total_change"] == pytest.approx(float(np.sum(np.diff(losses))))
    assert stats["last_delta"] == pytest.approx(-2.0)
    assert len(stats["moving_avg"]) == len(losses)
    assert stats["converged"] is False


def test_track_convergence_detects_plateau():
    losses = [5.0, 2.0, 1.00001, 1.0]
    stats = track_convergence(losses, window=2, tol=1e-3)
    assert stats["converged"] is True


def test_track_convergence_rejects_empty_history():
    with pytest.raises(ValueError):
        track_convergence([])
