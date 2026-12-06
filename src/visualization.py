from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Save plots without opening a GUI window.
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (n, q), group in results.groupby(["n", "q_target"], sort=True):
        successful = group.loc[group["status"] == "converged", "iterations"]
        rows.append({
            "n": n, "q_target": q, "runs": len(group),
            "converged_runs": len(successful),
            "max_iterations_runs": int((group["status"] == "max_iterations").sum()),
            "numerical_error_runs": int((group["status"] == "numerical_error").sum()),
            "convergence_rate": len(successful) / len(group),
            "iterations_median": successful.median(),
            "iterations_p25": successful.quantile(0.25),
            "iterations_p75": successful.quantile(0.75),
            "rho_median": group["rho"].median(),
            "rho_p25": group["rho"].quantile(0.25),
            "rho_p75": group["rho"].quantile(0.75),
            "final_error_median_converged": group.loc[group["status"] == "converged", "final_error"].median(),
        })
    return pd.DataFrame(rows)


def save_plots(summary: pd.DataFrame, history_path: Path, output_dir: Path, example_seed: int):
    output_dir = Path(output_dir)
    save_iteration_plot(summary, output_dir)
    save_spectral_plot(summary, output_dir)
    save_error_plot(history_path, output_dir, example_seed)


def save_spectral_plot(summary: pd.DataFrame, output_dir: Path):
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for n, group in summary.groupby("n", sort=True):
        q = group["q_target"].to_numpy()
        line, = ax.plot(q, group["rho_median"], "o-", label=f"n={n}")
        ax.fill_between(q, group["rho_p25"], group["rho_p75"], color=line.get_color(), alpha=0.15)
    ax.axhline(1.0, color="black", linestyle="--", label="rho = 1")
    ax.set(xlabel="q target", ylabel="Spectral radius of B_GS", title=f"spectral radius, median and IQR across seeds")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(Path(output_dir) / "q_vs_spectral_radius.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_iteration_plot(summary: pd.DataFrame, output_dir: Path):
    """Spread the upper plot on a log scale; keep the lower plot linear.

    Symlog is linear between -1 and 1 so an initial-guess success at zero
    completed sweeps remains representable rather than being hidden.
    """
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True, layout="constrained")
    for n, group in summary.groupby("n", sort=True):
        q = group["q_target"].to_numpy()
        line, = axes[0].plot(q, group["iterations_median"], "o-", label=f"n={n}")
        axes[0].fill_between(q, group["iterations_p25"], group["iterations_p75"], color=line.get_color(), alpha=0.15)
        axes[1].plot(q, group["convergence_rate"], "o-", label=f"n={n}")
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].yaxis.set_major_formatter(ScalarFormatter())
    axes[0].set(ylabel="Completed sweeps (log scale above 1)", title=f"median and IQR among runs meeting tolerance")
    axes[1].set(xlabel="q target", ylabel="Fraction meeting tolerance", ylim=(-0.05, 1.05))
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(Path(output_dir) / "q_vs_iterations.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_error_plot(
    history_path: Path,
    output_dir: Path,
    example_seed: int,
    *,
    error_ceiling: float = 10.0,
    error_floor: float = 1e-12,
):
    """Plot existing history within a readable display range; never edit CSV.

    Stop each displayed curve at its first upper-limit crossing and mark it
    with a triangle, rather than drawing a misleading flat convergence tail.
    Values below error_floor are clipped for the logarithmic display only.
    """
    if not (np.isfinite(error_floor) and np.isfinite(error_ceiling)
            and 0 < error_floor < error_ceiling):
        raise ValueError("Display limits must be finite and 0 < floor < ceiling.")
    selected = []
    for chunk in pd.read_csv(history_path, chunksize=100000):
        selected.append(chunk.loc[chunk["seed"] == example_seed])
    history = pd.concat(selected, ignore_index=True)
    if history.empty:
        raise ValueError(f"No history for seed={example_seed}.")
    ns = sorted(history["n"].unique())
    fig, axes = plt.subplots(len(ns), 1, figsize=(10, 3.8 * len(ns)), squeeze=False, layout="constrained")
    for ax, n in zip(axes[:, 0], ns):
        group = history.loc[history["n"] == n]
        crossing_labels = 0
        q_values = sorted(group["q_target"].unique())
        indices = np.unique(np.linspace(0, len(q_values) - 1, min(5, len(q_values)), dtype=int))
        for idx in indices:
            q = q_values[idx]
            curve = group.loc[group["q_target"] == q].sort_values("iteration")
            error = curve["error"].to_numpy(dtype=float)
            iterations = curve["iteration"].to_numpy()
            crossings = np.flatnonzero(error > error_ceiling)
            # Positive infinity is also a crossing; NaN remains a data gap.
            stop = int(crossings[0]) + 1 if crossings.size else len(error)
            error, iterations = error[:stop], iterations[:stop]
            valid = (np.isfinite(error) & (error >= 0)) | np.isposinf(error)
            displayed = np.where(valid, np.clip(error, error_floor, error_ceiling), np.nan)
            line, = ax.semilogy(iterations, displayed, label=f"q={q:g}")
            if crossings.size:
                ax.plot(iterations[-1], error_ceiling, marker="^",
                        color=line.get_color(), markersize=7, linestyle="none")
                ax.annotate(f"q={q:g}: error > {error_ceiling:g}; curve truncated",
                            xy=(iterations[-1], error_ceiling),
                            xytext=(0.02, 0.96 - 0.07 * crossing_labels),
                            textcoords="axes fraction", va="top",
                            color=line.get_color(), fontsize=9)
                crossing_labels += 1
        ax.set(title=f"same off-diagonal matrix, n={n}, seed={example_seed}", xlabel="Completed sweeps", ylabel="Infinity-norm solution error")
        ax.set_ylim(error_floor, error_ceiling * 3)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(
        f"Display clipped to [{error_floor:g}, {error_ceiling:g}]; "
        "triangles mark upper-limit crossings. CSV values unchanged.",
        fontsize=10,
    )
    fig.savefig(Path(output_dir) / "error_vs_iterations.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

