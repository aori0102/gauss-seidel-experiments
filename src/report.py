"""Build four report figures and compact tables from the two saved runs.

Read-only with respect to experiment data. Overlapping q>=1 cases are checked
for agreement and counted once, never treated as independent repetitions.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from visualization import plt, ScalarFormatter, summarize


CASE_KEY = ["n", "seed", "q_target"]
ERROR_FLOOR = 1e-12
ERROR_CEILING = 10.0


def load_consistent_runs(q_dir: Path, non_dir: Path):
    """Check that the second run really is a matching q>=1 subset."""
    q_dir, non_dir = Path(q_dir), Path(non_dir)
    all_cases = pd.read_csv(q_dir / "results.csv")
    non_cases = pd.read_csv(non_dir / "results.csv")
    configs = [json.loads((folder / "config.json").read_text(encoding="utf-8")) for folder in [q_dir, non_dir]]
    for frame in [all_cases, non_cases]:
        if frame.empty or frame.duplicated(CASE_KEY).any():
            raise ValueError("Report inputs must contain nonempty, unique experiment cases.")
    if configs[0].get("mode") != "q-variants" or configs[1].get("mode") != "non-diag-dominance":
        raise ValueError("Report inputs have incorrect experiment modes.")
    for setting in ["sizes", "seeds", "tol", "max_iter", "configured_q_values"]:
        if configs[0].get(setting) != configs[1].get(setting):
            raise ValueError(f"Cannot combine runs with different {setting}.")
    if not non_cases["q_target"].ge(1).all():
        raise ValueError("non-diag-dominance contains q < 1.")
    expected = all_cases.loc[all_cases["q_target"] >= 1].sort_values(CASE_KEY).reset_index(drop=True)
    actual = non_cases.sort_values(CASE_KEY).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(expected, actual, check_exact=False, rtol=1e-12, atol=1e-14)
    except AssertionError as error:
        raise ValueError("The q>=1 cases do not agree between the two runs.") from error
    # All rows of non_cases have just been checked against this unique set.
    return all_cases, non_cases, configs


def save_figure(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def set_count_axis(ax, summary):
    ax.set_yscale("symlog", linthresh=1)
    ax.yaxis.set_major_formatter(ScalarFormatter())
    values = summary[["iterations_p25", "iterations_median", "iterations_p75"]].to_numpy(dtype=float)
    values = values[np.isfinite(values) & (values >= 0)]
    ax.set_ylim(bottom=float(values.min()) * 0.8 if values.size else 0)


def plot_q_variants(summary, output):
    summary = summary.loc[summary["q_target"] < 1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for n, group in summary.groupby("n", sort=True):
        group = group.sort_values("q_target")
        q = group["q_target"].to_numpy()
        label = f"n={n}"
        line, = axes[0].plot(q, group["iterations_median"], "o-", markersize=4, label=label)
        axes[0].fill_between(q, group["iterations_p25"], group["iterations_p75"], color=line.get_color(), alpha=.13)
        axes[1].plot(q, group["convergence_rate"], "o-", markersize=4, color=line.get_color(), label=label)
    set_count_axis(axes[0], summary)
    axes[0].set(xlabel="q", ylabel="Completed sweeps (log above 1)", title="(a) Median and IQR of successful runs")
    axes[1].set(xlabel="q", ylabel="Fraction meeting tolerance", ylim=(-.04, 1.06), title="(b) Success fraction across seeds")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Strict diagonal dominance (q < 1): effect on convergence speed")
    save_figure(fig, output / "01_q_vs_iterations.png")


def plot_error_history(history_path, n, seed, q_values, output):
    pieces = []
    for chunk in pd.read_csv(history_path, chunksize=100000):
        pieces.append(chunk.loc[(chunk["n"] == n) & (chunk["seed"] == seed) & chunk["q_target"].isin(q_values)])
    history = pd.concat(pieces, ignore_index=True)
    if history.empty:
        raise ValueError("No history for the report's selected case.")
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    crossings = 0
    for q in q_values:
        curve = history.loc[history["q_target"] == q].sort_values("iteration")
        if curve.empty:
            raise ValueError(f"Missing error history for q={q}.")
        x, y = curve["iteration"].to_numpy(), curve["error"].to_numpy(dtype=float)
        crossed = np.flatnonzero(y > ERROR_CEILING)
        stop = int(crossed[0]) + 1 if crossed.size else len(y)
        x, y = x[:stop], y[:stop]
        valid = (np.isfinite(y) & (y >= 0)) | np.isposinf(y)
        displayed = np.where(valid, np.clip(y, ERROR_FLOOR, ERROR_CEILING), np.nan)
        line, = ax.semilogy(x, displayed, label=f"q={q:g}")
        if crossed.size:
            ax.plot(x[-1], ERROR_CEILING, marker="^", color=line.get_color(), linestyle="none")
            ax.text(.02, .95 - .075 * crossings, f"q={q:g}: error > 10; curve truncated", transform=ax.transAxes,
                    va="top", fontsize=8, color=line.get_color(), bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))
            crossings += 1
    ax.set(xlabel="Completed sweeps", ylabel="Infinity-norm solution error", ylim=(ERROR_FLOOR, ERROR_CEILING * 3),
           title=f"Same off-diagonal matrix: n={n}, seed={seed}")
    ax.grid(alpha=.2)
    ax.legend(fontsize=9)
    save_figure(fig, output / "02_error_vs_iterations.png")


def plot_non_diagonal(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for n, group in summary.groupby("n", sort=True):
        group = group.sort_values("q_target")
        q = group["q_target"].to_numpy()
        label = f"n={n}"
        line, = axes[0].plot(q, group["rho_median"], "o-", markersize=4, label=label)
        axes[0].fill_between(q, group["rho_p25"], group["rho_p75"], color=line.get_color(), alpha=.13)
        axes[1].plot(q, group["convergence_rate"], "o-", markersize=4, color=line.get_color(), label=label)
    axes[0].axhline(1, color="black", linestyle="--", label="rho = 1")
    axes[0].set(xlabel="q", ylabel="Spectral radius of B_GS", title="(a) Median and IQR across seeds")
    axes[1].set(xlabel="q", ylabel="Fraction meeting tolerance", ylim=(-.04, 1.06), title="(b) Success fraction across seeds")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Cases with q >= 1 (q=1 is the non-strict boundary)")
    save_figure(fig, output / "03_non_diag_dominance.png")


def summarize_strict_spectral(all_cases):
    """Include every q<1 case, regardless of stopping status.

    Maxima and explicit counts supplement medians/IQR so an outlying
    spectral radius at or above one cannot be hidden by aggregation.
    """
    strict = all_cases.loc[all_cases["q_target"] < 1]
    if strict.empty:
        raise ValueError("The spectral comparison needs at least one q < 1.")
    if not np.isfinite(strict["rho"].to_numpy(dtype=float)).all():
        raise ValueError("Strict spectral radii must be finite.")
    return strict.groupby(["n", "q_target"], sort=True)["rho"].agg(
        runs="size", rho_min="min", rho_median="median",
        rho_p25=lambda values: values.quantile(.25),
        rho_p75=lambda values: values.quantile(.75), rho_max="max",
        rho_below_one_runs=lambda values: int((values < 1).sum()),
        rho_at_or_above_one_runs=lambda values: int((values >= 1).sum()),
    ).reset_index()


def plot_strict_spectral(spectral_summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for n, group in spectral_summary.groupby("n", sort=True):
        group = group.sort_values("q_target")
        q = group["q_target"].to_numpy()
        line, = axes[0].plot(q, group["rho_median"], "o-", markersize=4, label=f"n={n}")
        axes[0].fill_between(q, group["rho_p25"], group["rho_p75"],
                             color=line.get_color(), alpha=.13)
        axes[1].plot(q, group["rho_max"], "o-", markersize=4,
                     color=line.get_color(), label=f"n={n}")
    axes[0].set(title="(a) Median and IQR across all seeds")
    axes[1].set(title="(b) Maximum across all seeds")
    for ax in axes:
        ax.axhline(1, color="black", linestyle="--", label="rho = 1")
        ax.set(xlabel="q", ylabel="Spectral radius of B_GS", ylim=(0, max(1.06, spectral_summary["rho_max"].max() * 1.06)))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Strict diagonal dominance (q < 1): spectral radius")
    save_figure(fig, output / "04_strict_spectral_radius.png")


def build_report_bundle(q_dir: Path, non_dir: Path, output_dir: Path) -> Path:
    q_dir, non_dir, output_dir = Path(q_dir), Path(non_dir), Path(output_dir)
    all_cases, non_cases, configs = load_consistent_runs(q_dir, non_dir)
    if not all_cases["q_target"].lt(1).any():
        raise ValueError("The speed comparison needs at least one q < 1.")
    # Fixed rule, independent of measured outcomes: smallest size, first seed.
    n = int(all_cases["n"].min())
    seed = int(configs[0]["seeds"][0])
    available_q = sorted(all_cases["q_target"].unique())
    curve_q = sorted({float(min(available_q, key=lambda q: abs(q-target))) for target in [.1, .9, 1.2, 1.8]})
    summary = summarize(all_cases)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_q_variants(summary, output_dir)
    plot_error_history(q_dir / "convergence_history.csv", n, seed, curve_q, output_dir)
    plot_non_diagonal(summarize(non_cases), output_dir)
    strict_spectral = summarize_strict_spectral(all_cases)
    plot_strict_spectral(strict_spectral, output_dir)
    strict_spectral.to_csv(output_dir / "strict_spectral_summary.csv", index=False)
    summary.to_csv(output_dir / "q_summary.csv", index=False)

    regimes = []
    for size, group in all_cases.groupby("n", sort=True):
        for name, mask in [("q<1", group["q_target"] < 1), ("q=1", group["q_target"] == 1), ("q>1", group["q_target"] > 1)]:
            subset = group.loc[mask]
            if subset.empty:
                continue
            regimes.append(dict(n=int(size), regime=name, runs=len(subset), converged=int(subset["success"].sum()),
                                convergence_rate=float(subset["success"].mean()),
                                max_iterations=int(subset["status"].eq("max_iterations").sum()),
                                numerical_error=int(subset["status"].eq("numerical_error").sum())))
    pd.DataFrame(regimes).to_csv(output_dir / "convergence_by_regime.csv", index=False)

    # One attained/not-attained example per regime, q>1 before the boundary.
    # Selection is explicit in provenance; raw results include every case.
    examples = []
    for boundary in [False, True]:
        pool = non_cases.loc[non_cases["q_target"].eq(1) == boundary]
        for success in [True, False]:
            candidates = pool.loc[pool["success"] == success]
            if not candidates.empty:
                examples.append(candidates.sort_values(CASE_KEY).iloc[0].to_dict())
    pd.DataFrame(examples, columns=non_cases.columns).to_csv(output_dir / "non_diagonal_examples.csv", index=False)
    # Cross-tab the measured stopping outcome with the spectral criterion.
    spectral = non_cases.copy()
    spectral["regime"] = np.where(spectral["q_target"].eq(1), "q=1", "q>1")
    spectral["spectral_condition"] = np.select(
        [spectral["rho"] < 1 - 1e-10, spectral["rho"] > 1 + 1e-10],
        ["rho<1", "rho>1"], default="rho near 1")
    spectral.groupby(["regime", "spectral_condition", "status"]).size().rename("runs").reset_index().to_csv(
        output_dir / "spectral_vs_outcome.csv", index=False)
    provenance = {
        "sources": {"q-variants": Path(os.path.relpath(q_dir.resolve(), output_dir.resolve())).as_posix(),
                    "non-diag-dominance": Path(os.path.relpath(non_dir.resolve(), output_dir.resolve())).as_posix()},
        "source_cases": {"q-variants": len(all_cases), "non-diag-dominance": len(non_cases)},
        "total_executions": len(all_cases) + len(non_cases), "unique_cases": len(all_cases),
        "overlapping_cases_verified_and_counted_once": len(non_cases),
        "report_sizes": sorted(int(size) for size in all_cases["n"].unique()),
        "error_history_size": n, "error_history_seed": seed,
        "error_history_selection": "smallest size and first configured seed, independent of outcomes",
        "error_history_q_values": curve_q, "error_display_limits": [ERROR_FLOOR, ERROR_CEILING],
        "examples_selection": "first case sorted by n, seed, q for each q>1/q=1 and success/failure group",
        "strict_spectral_selection": "all q_target<1 cases, independent of stopping status; exact rho<1 comparison",
        "strict_spectral_cases": int(strict_spectral["runs"].sum()),
        "strict_spectral_maximum": float(strict_spectral["rho_max"].max()),
        "spectral_near_one_tolerance": 1e-10,
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    notes = f'''BỘ HÌNH VÀ SỐ LIỆU CHO HAI CÂU HỎI CỦA ĐỀ TÀI

01_q_vs_iterations.png: tốc độ hội tụ khi chéo trội nghiêm ngặt (q<1). Mỗi đường là một kích thước; trung vị và khoảng tứ phân vị số vòng chỉ dùng các lần đạt ngưỡng, ô bên phải cho tỷ lệ đạt ngưỡng.
02_error_vs_iterations.png: lịch sử sai số với n={n}, seed={seed}, cùng phần ngoài đường chéo khi đổi q. Quy tắc chọn cố định là kích thước nhỏ nhất và seed đầu tiên. Sai số hiển thị trong [1e-12,10]; tam giác đánh dấu vượt ngưỡng, không sửa CSV. Điều kiện dừng dùng phần dư, không dùng sai số nghiệm.
03_non_diag_dominance.png: bán kính phổ và tỷ lệ đạt ngưỡng với q>=1, so sánh theo kích thước. q=1 vẫn chéo trội không nghiêm ngặt; q>1 mới không chéo trội trong cách sinh này. Trung vị rho<1 không bảo đảm mọi seed đều có rho<1.

04_strict_spectral_radius.png: q<1; ô trái là trung vị/khoảng tứ phân vị rho, ô phải là rho lớn nhất qua mọi seed trong từng nhóm (n,q), không lọc theo trạng thái dừng. Cả hai ô có đường rho=1. Dùng cực đại để kiểm tra mọi trường hợp, không suy từ trung vị.

Lý thuyết: rho(B_GS)<1 là điều kiện cần và đủ để GS hội tụ với mọi nghiệm khởi đầu. Chéo trội nghiêm ngặt là điều kiện đủ. q>=1 không tự suy ra phân kỳ. max_iterations chỉ là hết ngân sách vòng lặp; numerical_error là lỗi số học. Không dùng riêng hai trạng thái này để chứng minh phân kỳ. Với rho gần 1 cần lưu ý sai số làm tròn.

strict_spectral_summary.csv: số trường hợp, min/trung vị/tứ phân vị/max rho và số rho<1, rho>=1 cho từng (n,q) với q<1.
q_summary.csv: thống kê theo n và q, không trộn kích thước.
convergence_by_regime.csv: thống kê q<1, q=1, q>1 theo từng n.
non_diagonal_examples.csv: tối đa bốn ví dụ thực tế đạt/không đạt ngưỡng, tách q>1 và q=1.
spectral_vs_outcome.csv: đối chiếu rho<1 / rho gần 1 / rho>1 với trạng thái dừng; vùng gần 1 có sai khác không quá 1e-10.

Hai bộ có {len(non_cases)} trường hợp trùng, đã đối chiếu toàn bộ và chỉ đếm một lần: {len(all_cases)} trường hợp duy nhất. provenance.json dùng đường dẫn tương đối từ thư mục chứa nó và ghi quy tắc chọn hình, ví dụ.
'''
    (output_dir / "HUONG-DAN.txt").write_text(notes, encoding="utf-8")
    return output_dir
