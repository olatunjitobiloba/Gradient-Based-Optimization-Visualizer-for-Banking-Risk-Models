import sys
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.quiver import Quiver

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from visualization import compute_vector_field, plot_vector_field


def quadratic(x):
    return float(np.sum(x**2))


def test_vector_field_shapes():
    X, Y, U, V = compute_vector_field(quadratic, (-2.0, 2.0), (-2.0, 2.0), resolution=10)
    assert X.shape == (10, 10)
    assert Y.shape == (10, 10)
    assert U.shape == (10, 10)
    assert V.shape == (10, 10)


def test_vector_field_matches_analytical_gradient():
    X, Y, U, V = compute_vector_field(quadratic, (-2.0, 2.0), (-2.0, 2.0), resolution=5)
    assert np.allclose(U, 2 * X, atol=1e-3)
    assert np.allclose(V, 2 * Y, atol=1e-3)


def test_vector_field_default_resolution_is_20():
    X, _Y, U, V = compute_vector_field(quadratic, (-1.0, 1.0), (-1.0, 1.0))
    assert X.shape == (20, 20)
    assert U.shape == (20, 20)
    assert V.shape == (20, 20)


def test_plot_vector_field_returns_figure_with_quiver():
    import matplotlib.pyplot as plt

    fig = plot_vector_field(quadratic, (-2.0, 2.0), (-2.0, 2.0), resolution=8)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) >= 1
        ax = fig.axes[0]
        assert any(isinstance(artist, Quiver) for artist in ax.collections)
    finally:
        plt.close(fig)


def test_plot_vector_field_with_history_overlays_path():
    import matplotlib.pyplot as plt

    history = np.array([[-1.5, 1.5], [-0.5, 0.5], [0.0, 0.0]])
    fig = plot_vector_field(
        quadratic, (-2.0, 2.0), (-2.0, 2.0), resolution=8, history=history
    )
    try:
        ax = fig.axes[0]
        assert len(ax.lines) >= 1
    finally:
        plt.close(fig)
