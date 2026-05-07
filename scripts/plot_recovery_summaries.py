#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/matplotlib-codex")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = (
    ARTIFACT_ROOT
    / "data/revised-manuscript-benchmark/phases/fischer2025-full-manuscript/data"
)
FIGURE_DIR = ARTIFACT_ROOT / "figures"

FAMILIES = (
    ("c3-multiscale-dyadic-tail", "C3", "#3b78b5"),
    ("h1-heavy-tail-shoulder-guard-dust", "H1", "#b44b3c"),
    ("g1-exponential-profile", "G1", "#3b8a58"),
    ("g2-power-law-profile", "G2", "#6f49a8"),
)
MAIN_FAMILY_NAMES = {family for family, _, _ in FAMILIES}


@dataclass(frozen=True)
class SummaryConfig:
    tier: str
    condition_prefix: str
    output: Path
    description: str


SUMMARY_CONFIGS = {
    "full-support": SummaryConfig(
        tier="full-support",
        condition_prefix="full-n",
        output=FIGURE_DIR / "full-support-recovery-summary.pdf",
        description="main full-support recovery summary",
    ),
    "embedded": SummaryConfig(
        tier="dimensionally-hidden",
        condition_prefix="hidden-n",
        output=FIGURE_DIR / "embedded-recovery-summary.pdf",
        description="main embedded recovery summary",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot a recovery summary figure for the revised manuscript."
    )
    parser.add_argument(
        "--summary",
        choices=sorted(SUMMARY_CONFIGS),
        default="full-support",
        help="Which manuscript recovery summary figure to generate.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def is_main_summary(row: dict[str, str], config: SummaryConfig) -> bool:
    return (
        row["tier"] == config.tier
        and row["condition_id"].startswith(config.condition_prefix)
        and row["signal_family"] in MAIN_FAMILY_NAMES
    )


def open_text_csv(path: Path) -> TextIO:
    if path.exists():
        return path.open(newline="")
    gz_path = path.with_suffix(path.suffix + ".gz")
    if gz_path.exists():
        return gzip.open(gz_path, mode="rt", newline="")
    raise FileNotFoundError(f"Missing {path} or {gz_path}")


def read_condition_medians(
    data_dir: Path,
    config: SummaryConfig,
) -> dict[str, dict[str, np.ndarray]]:
    values = {family: {"rk": [], "r3k": []} for family, _, _ in FAMILIES}
    with open_text_csv(data_dir / "condition-summary.csv") as handle:
        for row in csv.DictReader(handle):
            if not is_main_summary(row, config):
                continue
            family_values = values[row["signal_family"]]
            family_values["rk"].append(float(row["median_r"]))
            family_values["r3k"].append(float(row["median_r_3k"]))
    return {
        family: {
            metric: np.asarray(items, dtype=float)
            for metric, items in metrics.items()
        }
        for family, metrics in values.items()
    }


def read_trial_values(
    data_dir: Path,
    config: SummaryConfig,
) -> dict[str, dict[str, np.ndarray]]:
    values = {family: {"rk": [], "r3k": []} for family, _, _ in FAMILIES}
    with open_text_csv(data_dir / "trials.csv") as handle:
        for row in csv.DictReader(handle):
            if not is_main_summary(row, config):
                continue
            family_values = values[row["signal_family"]]
            family_values["rk"].append(float(row["normalized_l2_over_tail"]))
            family_values["r3k"].append(float(row["normalized_l2_over_tail_3k"]))
    return {
        family: {
            metric: positive_finite(np.asarray(items, dtype=float))
            for metric, items in metrics.items()
        }
        for family, metrics in values.items()
    }


def positive_finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values) & (values > 0)]


def decimal_tick(value: float, _position: int) -> str:
    if value < 1:
        return f"{value:g}"
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value))}"
    return f"{value:g}"


def plot_strip_summary(
    ax: plt.Axes,
    values: dict[str, dict[str, np.ndarray]],
    metric: str,
    title: str,
) -> None:
    rng = np.random.default_rng(20260507)
    for index, (family, label, color) in enumerate(FAMILIES):
        y = positive_finite(values[family][metric])
        x = index + rng.uniform(-0.22, 0.22, size=len(y))
        q1, median, q3 = np.percentile(y, [25, 50, 75])
        ax.add_patch(
            Rectangle(
                (index - 0.27, q1),
                0.54,
                q3 - q1,
                facecolor=color,
                edgecolor="none",
                alpha=0.13,
                zorder=1,
            )
        )
        ax.scatter(x, y, s=13, color=color, alpha=0.18, linewidths=0, zorder=2)
        ax.plot(
            [index - 0.31, index + 0.31],
            [median, median],
            color=color,
            lw=3.0,
            solid_capstyle="round",
            zorder=3,
        )

    ax.axhline(1.0, color="0.35", lw=0.8, ls=(0, (5, 4)), zorder=0)
    ax.set_title(title, fontsize=12, pad=8)
    ax.set_xticks(range(len(FAMILIES)))
    ax.set_xticklabels([label for _, label, _ in FAMILIES])
    ax.set_yscale("log")
    ax.set_ylim(0.08, 18.0)
    ax.set_xlim(-0.55, len(FAMILIES) - 0.45)
    ax.grid(True, axis="y", which="major", color="0.80", lw=0.7)
    ax.grid(True, axis="y", which="minor", color="0.90", lw=0.5)
    ax.yaxis.set_major_formatter(FuncFormatter(decimal_tick))
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_distribution(
    ax: plt.Axes,
    values: dict[str, dict[str, np.ndarray]],
    metric: str,
    title: str,
) -> None:
    all_values: list[np.ndarray] = []
    family_values: list[tuple[str, str, str, np.ndarray]] = []
    for family, label, color in FAMILIES:
        x = values[family][metric]
        all_values.append(x)
        family_values.append((family, label, color, x))

    combined = np.concatenate(all_values)
    left = min(0.8, float(np.min(combined)) * 0.9)
    right = float(np.max(combined)) * 1.12
    bins = np.geomspace(left, right, 34)

    for _family, label, color, x in family_values:
        counts, edges = np.histogram(x, bins=bins)
        probabilities = counts.astype(float) / len(x)
        ax.stairs(probabilities, edges, color=color, lw=2.0, label=label)
        ax.fill_between(
            edges[:-1],
            probabilities,
            step="post",
            color=color,
            alpha=0.08,
            linewidth=0,
        )

    ax.axvline(1.0, color="0.35", lw=0.8, ls=(0, (5, 4)), zorder=0)
    ax.set_title(title, fontsize=12, pad=8)
    ax.set_xscale("log")
    ax.set_xlim(left, right)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, axis="both", which="major", color="0.84", lw=0.7)
    ax.grid(True, axis="x", which="minor", color="0.91", lw=0.45)
    ax.xaxis.set_major_formatter(FuncFormatter(decimal_tick))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Probability per bin")


def main() -> None:
    args = parse_args()
    config = SUMMARY_CONFIGS[args.summary]
    output = args.output if args.output is not None else config.output
    condition_medians = read_condition_medians(args.data_dir, config)
    trial_values = read_trial_values(args.data_dir, config)

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.2), constrained_layout=True)

    plot_strip_summary(axes[0, 0], condition_medians, "rk", r"$R_k$")
    plot_strip_summary(axes[0, 1], condition_medians, "r3k", r"$R_{3k}$")
    axes[0, 0].set_ylabel("Condition median tail-normalized error")
    axes[0, 1].tick_params(labelleft=False)

    plot_distribution(axes[1, 0], trial_values, "rk", r"Trial-level distribution of $R_k$")
    plot_distribution(axes[1, 1], trial_values, "r3k", r"Trial-level distribution of $R_{3k}$")
    bottom_ymax = max(axes[1, 0].get_ylim()[1], axes[1, 1].get_ylim()[1])
    axes[1, 0].set_ylim(0.0, bottom_ymax)
    axes[1, 1].set_ylim(0.0, bottom_ymax)
    axes[1, 0].set_xlabel(r"$R_k$")
    axes[1, 1].set_xlabel(r"$R_{3k}$")
    axes[1, 1].set_ylabel("")
    axes[1, 1].tick_params(labelleft=False)
    axes[1, 1].legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=9)

    for ax in axes.ravel():
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)


if __name__ == "__main__":
    main()
