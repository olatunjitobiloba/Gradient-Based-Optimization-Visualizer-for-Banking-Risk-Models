import numpy as np
import streamlit as st


def record_loss_history(loss_fn, param_history) -> list[float]:
    """Evaluate and record the loss value at each optimization step."""
    return [float(loss_fn(np.asarray(params, dtype=float))) for params in param_history]


def track_convergence(
    loss_history, window: int = 5, tol: float = 1e-4
) -> dict[str, float | list[float] | bool]:
    """Compute convergence metrics and a rolling moving average from loss values."""
    losses = np.asarray(loss_history, dtype=float)
    if losses.size == 0:
        raise ValueError("loss_history must not be empty")

    deltas = np.diff(losses)
    total_change = float(losses[-1] - losses[0])
    last_delta = float(deltas[-1]) if deltas.size > 0 else 0.0
    k = max(1, window)
    moving_avg = [
        float(np.mean(losses[max(0, i - k + 1) : i + 1])) for i in range(len(losses))
    ]

    return {
        "initial_loss": float(losses[0]),
        "final_loss": float(losses[-1]),
        "total_change": total_change,
        "last_delta": last_delta,
        "moving_avg": moving_avg,
        "converged": bool(deltas.size > 0 and abs(last_delta) < tol),
    }


def render_convergence_chart(loss_history) -> None:
    """Render the loss-over-iterations chart and convergence summary in Streamlit."""
    stats = track_convergence(loss_history)
    st.subheader("Convergence Diagnostics (Loss over Iterations)")
    st.line_chart(
        {
            "Loss": [float(x) for x in loss_history],
            "Moving Average": stats["moving_avg"],
        }
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Final Loss", f"{stats['final_loss']:.4f}")
    col2.metric("Total Change", f"{stats['total_change']:.4f}")
    col3.metric("Status", "Converged" if stats["converged"] else "Still Moving")
