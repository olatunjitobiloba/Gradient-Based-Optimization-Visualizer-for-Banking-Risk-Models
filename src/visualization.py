import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


def compute_vector_field(loss_fn, x_range, y_range, resolution=20, h=1e-5):
    """Compute gradient vectors (U, V) over a meshgrid of (x, y) points.

    Returns X, Y, U, V where each is shape (resolution, resolution).
    U and V are the partial derivatives (d/dx, d/dy) of loss_fn at each grid point.
    """
    x = np.linspace(x_range[0], x_range[1], resolution)
    y = np.linspace(y_range[0], y_range[1], resolution)
    X, Y = np.meshgrid(x, y)

    U = np.zeros_like(X)
    V = np.zeros_like(Y)

    for i in range(resolution):
        for j in range(resolution):
            p = np.array([X[i, j], Y[i, j]], dtype=float)

            p_plus = p.copy()
            p_plus[0] += h
            p_minus = p.copy()
            p_minus[0] -= h
            U[i, j] = (loss_fn(p_plus) - loss_fn(p_minus)) / (2.0 * h)

            p_plus = p.copy()
            p_plus[1] += h
            p_minus = p.copy()
            p_minus[1] -= h
            V[i, j] = (loss_fn(p_plus) - loss_fn(p_minus)) / (2.0 * h)

    return X, Y, U, V


def plot_vector_field(
    loss_fn,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    resolution: int = 20,
    h: float = 1e-5,
    history: np.ndarray | list | None = None,
) -> Figure:
    """Plot loss contours with an overlaid gradient vector field quiver plot."""
    X, Y, U, V = compute_vector_field(loss_fn, x_range, y_range, resolution=resolution, h=h)
    Z = np.array(
        [
            [loss_fn(np.array([X[i, j], Y[i, j]], dtype=float)) for j in range(resolution)]
            for i in range(resolution)
        ]
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    contour = ax.contourf(X, Y, Z, levels=25, cmap="viridis", alpha=0.8)
    fig.colorbar(contour, ax=ax, label="loss")
    ax.quiver(X, Y, U, V, color="white", alpha=0.9)

    if history is not None:
        pts = np.asarray(history, dtype=float)
        if pts.ndim == 2 and len(pts) > 0:
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                color="red",
                marker="o",
                markersize=3,
                linewidth=1.5,
                label="Optimizer Path",
            )
            ax.legend()

    ax.set_xlabel("weight 1")
    ax.set_ylabel("weight 2")
    ax.set_title("Gradient Vector Field & Loss Contours")
    return fig
