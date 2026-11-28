#!/usr/bin/env python3
"""
compare_best_scenes.py

Compare the best MapNet training run from multiple dataset scenes.

Default scenes:
    v2_0, v2_2, v2_3, v3_1

Selection:
    Selects the run with the lowest position_mean_m in each scene.

Reads:
    eval_results/<dataset>/<scene>/training_analysis/summary.csv

Outputs:
    eval_results/<dataset>/cross_scene_comparison/
        best_runs.csv
        best_runs_comparison.png
        position_error_comparison.png
        orientation_error_comparison.png
        position_error_distributions.png
        orientation_error_distributions.png
        report.md

Usage:
    python src/analysis/compare_best_scenes.py

    python src/analysis/compare_best_scenes.py \
        --dataset Bebop \
        --scenes v2_0 v2_2 v2_3 v3_1

    python src/analysis/compare_best_scenes.py \
        --selection-metric position_rmse_m
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATASET = "Bebop"

DEFAULT_SCENES = [
    "v2_0",
    "v2_2",
    "v2_3",
    "v3_1",
]


# ============================================================
# UTILITIES
# ============================================================

def print_section(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def safe_float(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else np.nan
    except (TypeError, ValueError):
        return np.nan


def format_number(value, decimals=4):
    value = safe_float(value)

    if not np.isfinite(value):
        return "N/A"

    return f"{value:.{decimals}f}"


def save_figure(fig, output):
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved: {output.name}")


# ============================================================
# LOAD AND SELECT BEST RUNS
# ============================================================

def load_scene_summary(dataset_dir, scene):
    summary_path = (
        dataset_dir
        / scene
        / "training_analysis"
        / "summary.csv"
    )

    if not summary_path.is_file():
        print(f"[!] Missing summary: {summary_path}")
        return pd.DataFrame()

    try:
        summary = pd.read_csv(summary_path)
    except Exception as error:
        print(f"[!] Could not read {summary_path}: {error}")
        return pd.DataFrame()

    if "experiment" not in summary.columns:
        print(f"[!] Missing experiment column in {summary_path}")
        return pd.DataFrame()

    summary["scene"] = scene

    return summary


def select_best_run(summary, selection_metric):
    """
    Select the best run using the requested metric.

    Validation evaluations are preferred.
    Test evaluations are excluded.
    Unknown split labels are retained with a warning.
    """

    if summary.empty:
        return None

    if selection_metric not in summary.columns:
        print(f"[!] Missing metric: {selection_metric}")
        return None

    data = summary.copy()

    data[selection_metric] = pd.to_numeric(
        data[selection_metric],
        errors="coerce",
    )

    data = data.dropna(subset=[selection_metric])

    if "evaluation_available" in data.columns:
        data = data[
            data["evaluation_available"].astype(str).str.lower()
            .isin(["true", "1"])
        ]

    if "split" in data.columns:
        splits = data["split"].fillna("unknown").astype(str).str.lower()

        # Do not select test results.
        data = data[splits != "test"]

        unknown = data[
            data["split"].isna()
            | data["split"].astype(str).str.lower().isin(
                ["unknown", "none", "nan", ""]
            )
        ]

        if not unknown.empty:
            print(
                "[!] Some runs have unknown split metadata. "
                "They will be considered if no split information is available."
            )

    if data.empty:
        return None

    # Lowest error is best.
    best = data.loc[data[selection_metric].idxmin()]

    return best.to_dict()


def collect_best_runs(dataset_dir, scenes, selection_metric):
    best_runs = []

    print_section("SELECTING BEST RUN FROM EACH SCENE")

    for scene in scenes:
        print(f"\nScene: {scene}")

        summary = load_scene_summary(dataset_dir, scene)

        if summary.empty:
            print("  [!] No usable summary.")
            continue

        best = select_best_run(
            summary,
            selection_metric,
        )

        if best is None:
            print("  [!] No valid evaluated training runs.")
            continue

        best_runs.append(best)

        print(f"  Best experiment: {best['experiment']}")
        print(
            f"  {selection_metric}: "
            f"{format_number(best.get(selection_metric))}"
        )
        print(
            f"  Position mean: "
            f"{format_number(best.get('position_mean_m'))} m"
        )
        print(
            f"  Orientation mean: "
            f"{format_number(best.get('orientation_mean_deg'))} deg"
        )

    return pd.DataFrame(best_runs)


# ============================================================
# TERMINAL REPORT
# ============================================================

def print_comparison_table(best_runs):
    if best_runs.empty:
        print("[!] No selected runs to compare.")
        return

    columns = [
        "scene",
        "experiment",
        "num_images_used_for_metrics",
        "position_mean_m",
        "position_median_m",
        "position_std_m",
        "position_rmse_m",
        "position_p95_m",
        "orientation_mean_deg",
        "orientation_median_deg",
        "orientation_std_deg",
        "orientation_p95_deg",
    ]

    available = [
        column for column in columns
        if column in best_runs.columns
    ]

    table = best_runs[available].copy()

    table = table.rename(columns={
        "scene": "Scene",
        "experiment": "Best experiment",
        "num_images_used_for_metrics": "N images",
        "position_mean_m": "Pos. mean (m)",
        "position_median_m": "Pos. median (m)",
        "position_std_m": "Pos. std (m)",
        "position_rmse_m": "Pos. RMSE (m)",
        "position_p95_m": "Pos. P95 (m)",
        "orientation_mean_deg": "Ori. mean (deg)",
        "orientation_median_deg": "Ori. median (deg)",
        "orientation_std_deg": "Ori. std (deg)",
        "orientation_p95_deg": "Ori. P95 (deg)",
    })

    numeric_columns = table.select_dtypes(
        include="number"
    ).columns

    for column in numeric_columns:
        table[column] = table[column].map(
            lambda value: (
                f"{value:.4f}"
                if pd.notna(value)
                else "N/A"
            )
        )

    print_section("BEST MAPNET RUN — CROSS-SCENE COMPARISON")

    print(table.to_string(index=False))

    print("\nPosition: meters | Orientation: degrees")
    print("Std.: standard deviation | P95: 95th percentile")


# ============================================================
# PLOT 01 — POSITION ERROR
# ============================================================

def plot_position_comparison(best_runs, output):
    data = best_runs.dropna(
        subset=["position_mean_m"]
    ).copy()

    if data.empty:
        print("[!] Position comparison omitted.")
        return

    data = data.sort_values("position_mean_m")

    scenes = data["scene"].tolist()
    means = data["position_mean_m"].to_numpy(float)
    stds = data["position_std_m"].fillna(0).to_numpy(float)

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(
        scenes,
        means,
        yerr=stds,
        capsize=5,
        label="Mean ± standard deviation",
    )

    ax.set_ylabel("Position error (m)")
    ax.set_xlabel("Dataset scene")
    ax.set_title("Best MapNet runs — Position error comparison")

    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    save_figure(fig, output)


# ============================================================
# PLOT 02 — ORIENTATION ERROR
# ============================================================

def plot_orientation_comparison(best_runs, output):
    data = best_runs.dropna(
        subset=["orientation_mean_deg"]
    ).copy()

    if data.empty:
        print("[!] Orientation comparison omitted.")
        return

    data = data.sort_values("orientation_mean_deg")

    scenes = data["scene"].tolist()
    means = data["orientation_mean_deg"].to_numpy(float)
    stds = data["orientation_std_deg"].fillna(0).to_numpy(float)

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(
        scenes,
        means,
        yerr=stds,
        capsize=5,
        label="Mean ± standard deviation",
    )

    ax.set_ylabel("Orientation error (degrees)")
    ax.set_xlabel("Dataset scene")
    ax.set_title("Best MapNet runs — Orientation error comparison")

    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    save_figure(fig, output)


# ============================================================
# PER-IMAGE ERROR DISTRIBUTIONS
# ============================================================

def load_selected_errors(dataset_dir, best_runs):
    position_data = []
    orientation_data = []
    labels = []

    for _, row in best_runs.iterrows():
        scene = row["scene"]
        experiment = row["experiment"]

        errors_path = (
            dataset_dir
            / scene
            / experiment
            / "per_image_errors.csv"
        )

        if not errors_path.is_file():
            print(f"[!] Missing per-image errors: {errors_path}")
            continue

        try:
            df = pd.read_csv(errors_path)
        except Exception as error:
            print(f"[!] Could not read {errors_path}: {error}")
            continue

        required = {
            "translation_error_m",
            "orientation_error_deg",
        }

        if not required.issubset(df.columns):
            print(f"[!] Invalid columns in {errors_path}")
            continue

        position = pd.to_numeric(
            df["translation_error_m"],
            errors="coerce",
        ).dropna().to_numpy(float)

        orientation = pd.to_numeric(
            df["orientation_error_deg"],
            errors="coerce",
        ).dropna().to_numpy(float)

        if not len(position) or not len(orientation):
            continue

        labels.append(scene)
        position_data.append(position)
        orientation_data.append(orientation)

    return labels, position_data, orientation_data


def plot_error_distributions(labels, data, ylabel, title, output):
    if not labels:
        print(f"[!] {title} omitted: no per-image data.")
        return

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.boxplot(
        data,
        tick_labels=labels,
        showfliers=True,
    )

    ax.set_xlabel("Dataset scene")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.grid(True, axis="y", alpha=0.3)

    save_figure(fig, output)


# ============================================================
# CSV AND REPORT
# ============================================================

def save_best_runs(best_runs, output):
    best_runs.to_csv(
        output,
        index=False,
        float_format="%.8f",
    )

    print(f"  Saved: {output.name}")


def save_report(best_runs, output, selection_metric):
    lines = [
        "# MapNet — Best training run per scene",
        "",
        f"- Selection criterion: `{selection_metric}`",
        f"- Number of scenes compared: **{len(best_runs)}**",
        "",
        "## Selected runs",
        "",
        "| Scene | Best experiment | Position mean (m) | "
        "Position std (m) | Orientation mean (°) | "
        "Orientation std (°) | Images |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for _, row in best_runs.iterrows():
        lines.append(
            f"| {row['scene']} "
            f"| {row['experiment']} "
            f"| {format_number(row.get('position_mean_m'))} "
            f"| {format_number(row.get('position_std_m'))} "
            f"| {format_number(row.get('orientation_mean_deg'))} "
            f"| {format_number(row.get('orientation_std_deg'))} "
            f"| {format_number(row.get('num_images_used_for_metrics'), 0)} |"
        )

    lines += [
        "",
        "## Interpretation",
        "",
        "- Each scene contributes its best evaluated training run.",
        "- The default selection criterion is the lowest mean position error.",
        "- Standard deviation describes the dispersion of per-image errors.",
        "- Position errors are expressed in meters.",
        "- Orientation errors are expressed in degrees.",
        "- The error distributions are calculated from per-image evaluation CSV files.",
        "- The scenes have different validation datasets; results are not "
        "a direct image-by-image comparison.",
        "- Error bars in the comparison plots represent standard deviation, "
        "not confidence intervals.",
        "",
    ]

    output.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"  Saved: {output.name}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compare the best MapNet training run from each scene."
    )

    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--scenes",
        nargs="+",
        default=DEFAULT_SCENES,
    )

    parser.add_argument(
        "--selection-metric",
        default="position_mean_m",
        choices=[
            "position_mean_m",
            "position_median_m",
            "position_rmse_m",
        ],
        help="Metric used to select the best run in each scene.",
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output directory.",
    )

    args = parser.parse_args()

    dataset_folder = (
        "7scenes" if args.dataset == "7Scenes" else args.dataset
    )

    dataset_dir = (
        PROJECT_ROOT
        / "eval_results"
        / dataset_folder
    )

    output_dir = (
        args.out.expanduser().resolve()
        if args.out
        else dataset_dir / "cross_scene_comparison"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print_section("MAPNET CROSS-SCENE COMPARISON")

    print(f"Project root:      {PROJECT_ROOT}")
    print(f"Dataset:           {args.dataset}")
    print(f"Scenes:            {', '.join(args.scenes)}")
    print(f"Selection metric:  {args.selection_metric}")
    print(f"Output:             {output_dir}")

    best_runs = collect_best_runs(
        dataset_dir,
        args.scenes,
        args.selection_metric,
    )

    if best_runs.empty:
        raise RuntimeError(
            "No valid training runs were found. "
            "Check that each scene has a training_analysis/summary.csv."
        )

    print_comparison_table(best_runs)

    print_section("GENERATING COMPARISON PLOTS")

    plot_position_comparison(
        best_runs,
        output_dir / "position_error_comparison.png",
    )

    plot_orientation_comparison(
        best_runs,
        output_dir / "orientation_error_comparison.png",
    )

    labels, position_data, orientation_data = load_selected_errors(
        dataset_dir,
        best_runs,
    )

    plot_error_distributions(
        labels,
        position_data,
        "Position error (m)",
        "Best MapNet runs — Position error distributions",
        output_dir / "position_error_distributions.png",
    )

    plot_error_distributions(
        labels,
        orientation_data,
        "Orientation error (degrees)",
        "Best MapNet runs — Orientation error distributions",
        output_dir / "orientation_error_distributions.png",
    )

    print_section("SAVING RESULTS")

    save_best_runs(
        best_runs,
        output_dir / "best_runs.csv",
    )

    save_report(
        best_runs,
        output_dir / "report.md",
        args.selection_metric,
    )

    print_section("COMPARISON COMPLETED")

    for path in sorted(output_dir.iterdir()):
        if path.is_file():
            print(f"  {path.name}")

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()