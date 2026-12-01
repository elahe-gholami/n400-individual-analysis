"""Render the manuscript and supplementary figures without changing scientific data.

This module is deliberately conservative: plot types, source values, analysis
windows, task/method ordering, and scientific annotations are fixed to the
validated release.  Only presentation properties (palette, typography, line
weights, margins, and legend placement) are standardized.

Figures 1, 4, S2 and S4 require participant-level derived inputs that are not
included in the public repository.  Supply the root of the external validation
bundle with ``--input-dir``.  No participant-level input is copied into the
public repository.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Public labels used in final manuscript/release.
TASKS = ["Active semantic judgment", "Ignored speech"]
METHODS = [
    "Fixed-window amplitude test",
    "Latency-adaptive amplitude test",
    "Combined permutation test",
    "Spatiotemporal matched filter",
]
# Frozen legacy labels in private participant-level validation inputs.
PRIVATE_TASK = {"Active semantic judgment": "Active judgment", "Ignored speech": "Ignore speech"}
PRIVATE_METHOD = {
    "Fixed-window amplitude test": "Fixed window",
    "Latency-adaptive amplitude test": "Latency adaptive",
}

# One fixed, color-vision-friendly article palette.
BLUE = "#4477AA"
CYAN = "#66CCEE"
PURPLE = "#AA3377"
ORANGE = "#EE7733"
TEXT = "#2F2F2F"
NEUTRAL = "#666666"
LIGHT_NEUTRAL = "#D9D9D9"
GRID = "#E8E8E8"
TASK_COLORS = {"Active semantic judgment": BLUE, "Ignored speech": ORANGE}
METHOD_COLORS = {
    "Fixed-window amplitude test": BLUE,
    "Latency-adaptive amplitude test": CYAN,
    "Combined permutation test": PURPLE,
    "Spatiotemporal matched filter": ORANGE,
}
CI_ALPHA = 0.14
LINEWIDTH = 1.9
MARKER_SIZE = 5.5
BOOTSTRAPS = 10000
SEED = 20261024

# Sequential probability map derived from the same article palette.
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "n400_probability",
    ["#F7FBFF", "#DCEEF5", "#A9D6E5", CYAN, BLUE, "#78589A", PURPLE],
    N=256,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.labelsize": 11,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": TEXT,
    "axes.linewidth": 0.9,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def _style_axis(ax, grid_axis=None):
    ax.tick_params(direction="out", length=4, width=0.8, pad=4)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.65, zorder=0)
    ax.set_axisbelow(True)


def _save(fig, name):
    png = FIG / f"{name}.png"
    pdf = FIG / f"{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _private_data_dir(input_dir: Path | None) -> Path:
    if input_dir is None:
        candidate = ROOT / "data"
    else:
        candidate = Path(input_dir) / "data" if (Path(input_dir) / "data").is_dir() else Path(input_dir)
    return candidate


def _require(path: Path, description: str):
    if not path.is_file():
        raise FileNotFoundError(
            f"{description} is required to render this figure but is not in the public release: {path}. "
            "Use --input-dir with the external validation bundle described in docs/external_input_contract.md."
        )


def figure1_waveforms(input_dir: Path | None):
    """Figure 1. Same data, averaging, bootstrap and 300-500 ms window as validated release."""
    data_dir = _private_data_dir(input_dir)
    npz = data_dir / "roi_average_waveforms.npz"
    _require(npz, "Regional participant waveforms")
    rng = np.random.default_rng(SEED)
    with np.load(npz, allow_pickle=False) as z:
        subjects = z["subjects"].astype(str)
        tasks = z["tasks"].astype(str)
        times = z["times_ms"].astype(float)
        legacy_a = PRIVATE_TASK[TASKS[0]]
        legacy_b = PRIVATE_TASK[TASKS[1]]
        common = sorted(set(subjects[tasks == legacy_a]) & set(subjects[tasks == legacy_b]))
        if len(common) != 20:
            raise RuntimeError(f"Figure 1 expected 20 participants with both tasks, found {len(common)}")
        sampled = rng.integers(0, len(common), size=(BOOTSTRAPS, len(common)))
        fig, ax = plt.subplots(figsize=(9.0, 4.8))
        for task in TASKS:
            legacy = PRIVATE_TASK[task]
            ix = [int(np.flatnonzero((subjects == s) & (tasks == legacy))[0]) for s in common]
            waves = z["incongruent"][ix].astype(float) - z["congruent"][ix].astype(float)
            means = np.concatenate([waves[batch].mean(axis=1) for batch in np.array_split(sampled, 100)])
            low, high = np.quantile(means, [0.025, 0.975], axis=0)
            c = TASK_COLORS[task]
            ax.plot(times, waves.mean(axis=0), label=task, color=c, lw=LINEWIDTH, zorder=3)
            ax.fill_between(times, low, high, color=c, alpha=CI_ALPHA, lw=0, zorder=1)
        ax.axvspan(300, 500, color=LIGHT_NEUTRAL, alpha=0.52, zorder=0)
        ax.axhline(0, color=NEUTRAL, lw=0.75, zorder=2)
        ax.axvline(0, color=NEUTRAL, lw=0.75, zorder=2)
        ax.invert_yaxis()
        ax.set_xlim(-200, 800)
        ax.set_xlabel("Time from final-word onset (ms)")
        ax.set_ylabel("Incongruent - congruent (µV)")
        ax.legend(frameon=False, loc="lower right", handlelength=2.8)
        _style_axis(ax)
        fig.subplots_adjust(left=0.105, right=0.985, bottom=0.17, top=0.97)
        _save(fig, "paired_difference_waveforms")


def figure2_detection():
    """Figure 2. Exact empirical counts and exact binomial intervals from release table."""
    d = pd.read_csv(ROOT / "results" / "individual_detection.csv")
    y = np.arange(4)[::-1]
    offset = 0.15
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    for j, task in enumerate(TASKS):
        g = d[d.task == task].set_index("method").loc[METHODS]
        yy = y + (offset if j == 0 else -offset)
        x = g.proportion.to_numpy(float)
        lo = g.ci_low.to_numpy(float)
        hi = g.ci_high.to_numpy(float)
        ax.errorbar(
            x, yy, xerr=np.vstack([x - lo, hi - x]), fmt="o", capsize=4,
            lw=1.45, ms=6.0, color=TASK_COLORS[task], ecolor=TASK_COLORS[task],
            label=task, zorder=3,
        )
        # Place count text to the right of the CI, not on top of markers/whiskers.
        for h, yyy, (_, row) in zip(hi, yy, g.iterrows()):
            tx = min(float(h) + 0.025, 0.985)
            ha = "left" if tx < 0.945 else "right"
            ax.text(tx, yyy, f"{int(row.detected)}/{int(row.n)}\nBH {int(row.detected_after_bh)}/{int(row.n)}",
                    color=TASK_COLORS[task], fontsize=8.2, ha=ha, va="center",
                    linespacing=1.0, clip_on=False)
    ax.set_yticks(y, METHODS)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.55, 3.55)
    ax.set_xlabel("Proportion with individual detection")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
              handletextpad=0.6, columnspacing=2.2)
    _style_axis(ax, "x")
    fig.subplots_adjust(left=0.31, right=0.985, bottom=0.16, top=0.86)
    _save(fig, "individual_detection")


def figure3_injection():
    """Figure 3. Matched-injection performance plus archived zero-amplitude calibration."""
    p = pd.read_csv(ROOT / "results" / "simulation_participant_bootstrap.csv")
    null = pd.read_csv(ROOT / "results" / "null_calibration.csv")
    styles = {
        METHODS[0]: dict(marker="o", ls="-"),
        METHODS[1]: dict(marker="s", ls="--"),
        METHODS[2]: dict(marker="^", ls="-."),
        METHODS[3]: dict(marker="D", ls="-"),
    }
    fig = plt.figure(figsize=(14.5, 9.6))
    gs = fig.add_gridspec(
        3, 2, height_ratios=[6.25, 0.55, 2.65], hspace=0.18, wspace=0.27
    )

    for col, task in enumerate(TASKS):
        ax = fig.add_subplot(gs[0, col])
        for method in METHODS:
            g = p[(p.task == task) & (p.method == method) &
                  p.scenario.str.startswith("matched_")].sort_values("amplitude_peak_uv")
            if g.empty:
                raise RuntimeError(f"Missing matched-injection rows for {task} / {method}")
            c = METHOD_COLORS[method]
            st = styles[method]
            ax.plot(g.amplitude_peak_uv, g.detection_probability, color=c, lw=LINEWIDTH,
                    marker=st["marker"], ls=st["ls"], markersize=MARKER_SIZE,
                    label=method, zorder=3)
            ax.fill_between(g.amplitude_peak_uv, g.ci_low, g.ci_high,
                            color=c, alpha=CI_ALPHA, lw=0, zorder=1)
        ax.set_title(task)
        ax.set_xlabel("Injected peak amplitude (µV)")
        ax.set_xlim(0.20, 2.03)
        ax.set_ylim(0, 1.03)
        _style_axis(ax, "y")
        if col == 0:
            ax.set_ylabel("Detection probability")

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.985),
        ncol=2, frameon=False, columnspacing=2.4, handlelength=2.7
    )

    short_labels = ["Fixed-window", "Latency-adaptive", "Combined", "Matched filter"]
    for col, task in enumerate(TASKS):
        ax = fig.add_subplot(gs[2, col])
        ax.axvspan(0.02, 0.08, color=LIGHT_NEUTRAL, alpha=0.75, zorder=0)
        ax.axvline(0.05, linestyle="--", linewidth=1.0, color=NEUTRAL, zorder=1)
        yy = np.arange(len(METHODS))
        for y0, method in zip(yy, METHODS):
            row = null[(null.task == task) & (null.method == method)].iloc[0]
            x = float(row.detection_probability)
            lo = float(row.ci_low)
            hi = float(row.ci_high)
            n = int(row.n_participants) * int(row.repetitions_per_participant)
            count = int(round(x * n))
            ax.errorbar(
                x, y0, xerr=[[x - lo], [hi - x]],
                fmt=styles[method]["marker"], color=METHOD_COLORS[method],
                markersize=5.8, capsize=2.2, elinewidth=1.15,
                markeredgecolor="white", markeredgewidth=0.4, zorder=3
            )
            ax.text(hi + 0.003, y0, f"{100*x:.1f}% ({count}/{n})",
                    va="center", ha="left", fontsize=7.6)
        ax.set_yticks(yy, short_labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 0.16)
        ax.set_xticks([0, 0.05, 0.10, 0.15])
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("False-positive rate", fontsize=8.5)
        ax.set_title(task, fontsize=9.5, pad=4)
        _style_axis(ax, "x")

    fig.text(
        0.5, 0.018,
        "Zero-amplitude estimates: 420 tests per procedure/task (21 EEG backgrounds × 20 repetitions). "
        "Error bars: participant-bootstrap 95% intervals. Shading = locked 2–8% descriptive band; "
        "dashed line = nominal 5%.",
        ha="center", fontsize=7.8
    )
    fig.subplots_adjust(left=0.09, right=0.985, top=0.88, bottom=0.075)
    _save(fig, "matched_injection_power")

def _panel_limits(values, fraction=0.055, floor=None):
    vmin = float(np.nanmin(values)); vmax = float(np.nanmax(values))
    span = max(vmax - vmin, 1e-9)
    lo = vmin - fraction * span
    hi = vmax + fraction * span
    if floor is not None:
        lo = max(floor, lo)
    return lo, hi


def figure4_precision(input_dir: Path | None):
    """Figure 4. Participant-level points are unchanged; axis scales remain panel-specific."""
    data_dir = _private_data_dir(input_dir)
    csv_path = data_dir / "measurement_precision.csv"
    _require(csv_path, "Participant-level measurement-precision table")
    precision = pd.read_csv(csv_path)
    expected_rows = 84
    if len(precision) != expected_rows:
        raise RuntimeError(f"Figure 4 expected {expected_rows} participant-method rows, found {len(precision)}")
    markers = {"Active semantic judgment": "o", "Ignored speech": "s"}
    private_task_map = {v: k for k, v in PRIVATE_TASK.items()}
    private_method_map = {v: k for k, v in PRIVATE_METHOD.items()}
    precision = precision.assign(
        task_public=precision.task.map(private_task_map),
        method_public=precision.method.map(private_method_map),
    )
    if precision.task_public.isna().any() or precision.method_public.isna().any():
        raise RuntimeError("Unexpected task/method label in measurement_precision.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), gridspec_kw={"width_ratios": [1, 1]})
    for ax, method in zip(axes, METHODS[:2]):
        panel = precision[precision.method_public == method]
        if len(panel) != 42:
            raise RuntimeError(f"Figure 4 expected 42 rows for {method}, found {len(panel)}")
        for task in TASKS:
            g = panel[panel.task_public == task]
            if len(g) != 21:
                raise RuntimeError(f"Figure 4 expected 21 points for {task}/{method}, found {len(g)}")
            ax.scatter(g.observed_effect_uv, g.bootstrap_sme_effect_uv,
                       color=TASK_COLORS[task], marker=markers[task], alpha=0.82,
                       s=34, edgecolors="white", linewidths=0.45,
                       label=task, zorder=3)
        # Preserve distinct measurement scales: each estimator gets its own data-derived limits.
        xlo, xhi = _panel_limits(panel.observed_effect_uv.to_numpy(float), fraction=0.06)
        ylo, yhi = _panel_limits(panel.bootstrap_sme_effect_uv.to_numpy(float), fraction=0.06, floor=0)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.axvline(0, color=NEUTRAL, lw=0.8, zorder=2)
        ax.set_title(method.replace(" amplitude test", ""))
        ax.set_xlabel("Incongruent - congruent (µV)")
        _style_axis(ax)
    axes[0].set_ylabel("Bootstrap standardized measurement error (µV)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2,
               frameon=False, columnspacing=2.5)
    # Equal physical panel dimensions, independent scientific scales.
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.20, top=0.90, wspace=0.16)
    _save(fig, "measurement_precision")


def figure5_transfer():
    """Figure 5. Exact empirical and matched 0.5-uV values, with original dumbbell structure."""
    d = pd.read_csv(ROOT / "results" / "individual_detection.csv")
    p = pd.read_csv(ROOT / "results" / "simulation_participant_bootstrap.csv")
    sim = p[(p.scenario == "matched_a0p50") & p.method.isin(METHODS)]
    y = np.arange(4)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.8), sharex=True, sharey=True,
                             gridspec_kw={"width_ratios": [1, 1]})
    for ax, task in zip(axes, TASKS):
        e = d[d.task == task].set_index("method").loc[METHODS]
        s = sim[sim.task == task].set_index("method").loc[METHODS]
        # Original visual cue for the matched-filter row.
        ax.axhspan(-0.4, 0.4, color="#F4F4F4", zorder=0)
        for yy, method in zip(y, METHODS):
            xe = float(e.loc[method, "proportion"])
            xs = float(s.loc[method, "detection_probability"])
            ax.plot([xe, xs], [yy, yy], color="#BDBDBD", lw=1.8, zorder=1)
            ax.scatter(xe, yy, color=BLUE, s=48, zorder=3)
            ax.scatter(xs, yy, color=ORANGE, marker="D", s=54, zorder=3)
        ax.set_title(task)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(-0.55, 3.55)
        ax.set_xlabel("Detection proportion / probability")
        _style_axis(ax, "x")
    axes[0].set_yticks(y, METHODS)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor=BLUE,
               markersize=7, label="Empirical detection"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=ORANGE, markeredgecolor=ORANGE,
               markersize=7, label="Matched injection (0.5 µV)"),
    ]
    fig.suptitle("Simulation-to-empirical transfer gap", fontsize=13, fontweight="semibold", y=0.98)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2,
               frameon=False, columnspacing=2.8)
    fig.subplots_adjust(left=0.30, right=0.985, bottom=0.20, top=0.86, wspace=0.12)
    _save(fig, "simulation_empirical_transfer")


def supplementary_heatmap():
    """S1. Exact 16x7 probability matrices; layout prevents clipping/overlap."""
    p = pd.read_csv(ROOT / "results" / "simulation_participant_bootstrap.csv")
    scenario_order = [
        "null_a0p00", "matched_a0p25", "matched_a0p50", "matched_a0p75", "matched_a1p00", "matched_a2p00",
        "jitter40_a0p50", "jitter40_a1p00", "jitter40_a2p00", "jitter80_a1p00", "jitter80_a2p00",
        "lateral_a0p50", "lateral_a1p00", "lateral_a2p00", "diffuse_a1p00", "diffuse_a2p00",
    ]
    scenario_labels = [
        "Null, 0.00", "Matched, 0.25", "Matched, 0.50", "Matched, 0.75", "Matched, 1.00", "Matched, 2.00",
        "Jitter 40 ms, 0.50", "Jitter 40 ms, 1.00", "Jitter 40 ms, 2.00", "Jitter 80 ms, 1.00", "Jitter 80 ms, 2.00",
        "Lateral CP2, 0.50", "Lateral CP2, 1.00", "Lateral CP2, 2.00", "Diffuse, 1.00", "Diffuse, 2.00",
    ]
    methods = METHODS + [
        "Mixed spatial template 75 percent",
        "Mixed spatial template 50 percent",
        "Adaptive spatial template",
    ]
    method_labels = [
        "Fixed-window", "Latency-adaptive", "Combined", "Matched filter",
        "Mixed spatial\n75%", "Mixed spatial\n50%", "Adaptive\nspatial",
    ]

    fig = plt.figure(figsize=(14.6, 8.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.045], wspace=0.14,
                          left=0.16, right=0.95, bottom=0.19, top=0.92)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    cax = fig.add_subplot(gs[0, 2])
    im = None
    for i, (ax, task) in enumerate(zip(axes, TASKS)):
        pivot = (p[p.task == task].pivot(index="scenario", columns="method", values="detection_probability")
                 .reindex(index=scenario_order, columns=methods))
        if pivot.shape != (16, 7) or pivot.isna().any().any():
            raise RuntimeError(f"S1 expected complete 16x7 matrix for {task}; got {pivot.shape}, NaN={pivot.isna().any().any()}")
        vals = pivot.to_numpy(float)
        im = ax.imshow(vals, aspect="auto", vmin=0, vmax=1, cmap=HEATMAP_CMAP, interpolation="nearest")
        for rr in range(vals.shape[0]):
            for cc in range(vals.shape[1]):
                val = float(vals[rr, cc])
                rgba = HEATMAP_CMAP(val)
                lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                ax.text(cc, rr, f"{val:.2f}", ha="center", va="center", fontsize=6.9,
                        color="black" if lum > 0.58 else "white", clip_on=True)
        ax.set_title(task)
        ax.set_xticks(np.arange(len(methods)), method_labels, rotation=34, ha="right", rotation_mode="anchor", fontsize=8)
        ax.set_xlabel("Analysis procedure")
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlim(-0.5, 6.5)
        ax.set_ylim(15.5, -0.5)
        if i == 1:
            ax.tick_params(labelleft=False)
    axes[0].set_yticks(np.arange(len(scenario_order)), scenario_labels, fontsize=8)
    axes[0].set_ylabel("Injection scenario and peak amplitude (µV)")
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Detection probability", labelpad=8)
    cbar.set_ticks(np.linspace(0, 1, 6))
    _save(fig, "supplementary_simulation_heatmap")


def supplementary_pair_counts(input_dir: Path | None):
    data_dir = _private_data_dir(input_dir)
    csv_path = data_dir / "paired_item_results.csv"
    _require(csv_path, "Participant-level complete-item-pair table")
    d = pd.read_csv(csv_path)
    private_task_map = {v: k for k, v in PRIVATE_TASK.items()}
    d = d.assign(task_public=d.task.map(private_task_map))
    g = d[["subject", "task_public", "n_item_pairs"]].drop_duplicates()
    if g.task_public.isna().any() or len(g) != 42:
        raise RuntimeError(f"S2 expected 42 participant-task recordings; found {len(g)}")
    fig, ax = plt.subplots(figsize=(9.3, 4.3))
    marker = {TASKS[0]: "o", TASKS[1]: "s"}
    for task in TASKS:
        vals = np.sort(g[g.task_public == task].n_item_pairs.to_numpy(float))
        x = np.arange(1, len(vals) + 1)
        ax.scatter(x, vals, s=34, marker=marker[task], color=TASK_COLORS[task],
                   edgecolors="white", linewidths=0.45, label=task, zorder=3)
    median = float(g.n_item_pairs.median())
    ax.axhline(median, color=NEUTRAL, ls="--", lw=0.85, label=f"Median = {median:.0f}")
    ax.set_xlabel("Recording rank within task")
    ax.set_ylabel("Complete congruent-incongruent\nitem pairs")
    _style_axis(ax, "y")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8.5)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.24, top=0.96)
    _save(fig, "supplementary_pair_counts")


def supplementary_alpha_thresholds():
    d = pd.read_csv(ROOT / "results" / "alpha_threshold_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharex=True, sharey=True,
                             gridspec_kw={"width_ratios": [1, 1]})
    for ax, task in zip(axes, TASKS):
        g = d[d.task == task].sort_values("alpha")
        ax.plot(g.alpha, g.combined_detected, marker="o", lw=LINEWIDTH, ms=MARKER_SIZE,
                color=PURPLE, label="Combined permutation test")
        ax.plot(g.alpha, g.filter_detected, marker="D", lw=LINEWIDTH, ms=MARKER_SIZE,
                color=ORANGE, label="Spatiotemporal matched filter")
        ax.axvline(0.05, color=NEUTRAL, ls="--", lw=0.85)
        ax.set_title(task)
        ax.set_xlabel("Individual p-value threshold")
        ax.set_xlim(0.005, 0.105)
        ax.set_xticks([0.01, 0.025, 0.05, 0.075, 0.10])
        _style_axis(ax, "y")
    axes[0].set_ylabel("Number of recordings meeting threshold")
    axes[0].set_ylim(-0.5, 21.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2,
               frameon=False, columnspacing=2.4)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.21, top=0.90, wspace=0.12)
    _save(fig, "supplementary_alpha_threshold_sensitivity")


def _temporal_bank(times):
    mask = (times >= 250) & (times <= 600)
    t = times[mask]
    centered, raw = [], []
    for center in [320.0, 360.0, 400.0, 440.0, 480.0]:
        for sigma in [45.0, 70.0, 100.0]:
            g = -np.exp(-0.5 * ((t - center) / sigma) ** 2)
            raw.append(g / max(np.linalg.norm(g), 1e-12))
            gc = g - g.mean()
            centered.append(gc / max(np.linalg.norm(gc), 1e-12))
    return mask, np.asarray(centered), np.asarray(raw)


def supplementary_template_match(input_dir: Path | None):
    data_dir = _private_data_dir(input_dir)
    npz = data_dir / "roi_average_waveforms.npz"
    _require(npz, "Regional participant waveforms")
    with np.load(npz, allow_pickle=False) as z:
        times = z["times_ms"].astype(float)
        tasks = z["tasks"].astype(str)
        waves = z["incongruent"].astype(float) - z["congruent"].astype(float)
    mask, centered, raw = _temporal_bank(times)
    t = times[mask]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.45), sharex=True, sharey=True,
                             gridspec_kw={"width_ratios": [1, 1]})
    for ax, task in zip(axes, TASKS):
        legacy = PRIVATE_TASK[task]
        w = waves[tasks == legacy][:, mask].mean(axis=0)
        wn = w / max(np.linalg.norm(w), 1e-12)
        cc = centered @ w / max(np.linalg.norm(w), 1e-12)
        rr = raw @ w / max(np.linalg.norm(w), 1e-12)
        ci = int(np.argmax(cc)); ri = int(np.argmax(rr))
        cplot = centered[ci] / max(np.max(np.abs(centered[ci])), 1e-12)
        rplot = raw[ri] / max(np.max(np.abs(raw[ri])), 1e-12)
        wplot = wn / max(np.max(np.abs(wn)), 1e-12)
        ax.plot(t, wplot, lw=2.0, color=TEXT, label="Observed regional difference")
        ax.plot(t, cplot, lw=1.7, ls="--", color=ORANGE,
                label="Mean-centered template")
        ax.plot(t, rplot, lw=1.45, ls=":", color=NEUTRAL,
                label="Uncentered Gaussian")
        ax.axhline(0, color="#AFAFAF", lw=0.75)
        ax.set_title(task, pad=22)
        ax.text(0.5, 1.015, f"max cosine: centered = {cc[ci]:.2f}; uncentered = {rr[ri]:.2f}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8.2, color=NEUTRAL)
        ax.set_xlabel("Time (ms)")
        ax.set_xlim(250, 600)
        _style_axis(ax, "x")
    axes[0].set_ylabel("Shape-normalized amplitude")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3,
               frameon=False, fontsize=8.3, columnspacing=1.7)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.22, top=0.86, wspace=0.12)
    _save(fig, "supplementary_template_match")


def validate_numeric_sources(input_dir: Path | None):
    """Fail fast if source tables no longer match the fixed scientific structure."""
    report = {}
    det = pd.read_csv(ROOT / "results" / "individual_detection.csv")
    expected_det = {
        ("Active semantic judgment", "Fixed-window amplitude test"): 14,
        ("Active semantic judgment", "Latency-adaptive amplitude test"): 11,
        ("Active semantic judgment", "Combined permutation test"): 12,
        ("Active semantic judgment", "Spatiotemporal matched filter"): 3,
        ("Ignored speech", "Fixed-window amplitude test"): 2,
        ("Ignored speech", "Latency-adaptive amplitude test"): 5,
        ("Ignored speech", "Combined permutation test"): 6,
        ("Ignored speech", "Spatiotemporal matched filter"): 2,
    }
    got = {(r.task, r.method): int(r.detected) for r in det.itertuples()}
    if got != expected_det:
        raise RuntimeError(f"Individual-detection table does not match frozen release counts: {got}")
    report["figure2_detection_counts"] = "PASS"

    p = pd.read_csv(ROOT / "results" / "simulation_participant_bootstrap.csv")
    check = p[(p.scenario == "matched_a0p50") & (p.method.isin(["Combined permutation test", "Spatiotemporal matched filter"]))]
    # Manuscript-defining 0.5-uV values, to displayed precision.
    expected = {
        ("Active semantic judgment", "Combined permutation test"): 0.081,
        ("Active semantic judgment", "Spatiotemporal matched filter"): 0.700,
        ("Ignored speech", "Combined permutation test"): 0.105,
        ("Ignored speech", "Spatiotemporal matched filter"): 0.838,
    }
    for key, target in expected.items():
        row = check[(check.task == key[0]) & (check.method == key[1])]
        if len(row) != 1 or abs(float(row.iloc[0].detection_probability) - target) > 0.0015:
            raise RuntimeError(f"0.5-uV simulation value mismatch for {key}")
    report["figure3_figure5_key_simulation_values"] = "PASS"

    data_dir = _private_data_dir(input_dir)
    mp = data_dir / "measurement_precision.csv"
    rw = data_dir / "roi_average_waveforms.npz"
    pi = data_dir / "paired_item_results.csv"
    for path, label in [(mp, "measurement_precision"), (rw, "roi_average_waveforms"), (pi, "paired_item_results")]:
        _require(path, label)
    m = pd.read_csv(mp)
    if len(m) != 84:
        raise RuntimeError("Participant-level measurement precision must contain 84 rows")
    report["figure4_participant_points"] = "PASS (84 rows; 21/task/method)"
    with np.load(rw, allow_pickle=False) as z:
        subjects = z["subjects"].astype(str); tasks = z["tasks"].astype(str)
        common = set(subjects[tasks == PRIVATE_TASK[TASKS[0]]]) & set(subjects[tasks == PRIVATE_TASK[TASKS[1]]])
        if len(common) != 20:
            raise RuntimeError("Waveform source does not contain expected 20 paired participants")
    report["figure1_paired_participants"] = "PASS (20 paired participants)"

    # Heatmap matrix completeness and bounds.
    scenarios = ["null_a0p00","matched_a0p25","matched_a0p50","matched_a0p75","matched_a1p00","matched_a2p00","jitter40_a0p50","jitter40_a1p00","jitter40_a2p00","jitter80_a1p00","jitter80_a2p00","lateral_a0p50","lateral_a1p00","lateral_a2p00","diffuse_a1p00","diffuse_a2p00"]
    methods = METHODS + ["Mixed spatial template 75 percent","Mixed spatial template 50 percent","Adaptive spatial template"]
    for task in TASKS:
        pivot = p[p.task == task].pivot(index="scenario", columns="method", values="detection_probability").reindex(index=scenarios, columns=methods)
        if pivot.shape != (16, 7) or pivot.isna().any().any():
            raise RuntimeError(f"Incomplete S1 heatmap matrix for {task}")
        if np.nanmin(pivot.to_numpy()) < 0 or np.nanmax(pivot.to_numpy()) > 1:
            raise RuntimeError(f"Out-of-range heatmap probability for {task}")
    report["supplementary_heatmap"] = "PASS (16x7 per task; all probabilities in [0,1])"
    return report


def main():
    global FIG
    ap = argparse.ArgumentParser(description="Render full publication figures using public aggregates and external participant-level inputs.")
    ap.add_argument("--input-dir", type=Path, required=True,
                    help="External validation-bundle root or its data/ directory for participant-level figure inputs.")
    ap.add_argument("--output-dir", type=Path, required=True,
                    help="Output directory outside the public repository.")
    args = ap.parse_args()
    FIG = args.output_dir.resolve()
    FIG.mkdir(parents=True, exist_ok=True)
    report = validate_numeric_sources(args.input_dir)
    figure1_waveforms(args.input_dir)
    figure2_detection()
    figure3_injection()
    figure4_precision(args.input_dir)
    figure5_transfer()
    supplementary_heatmap()
    supplementary_pair_counts(args.input_dir)
    supplementary_alpha_thresholds()
    supplementary_template_match(args.input_dir)
    print("Rendered 5 manuscript figures and 4 supplementary figures (S1-S4). Supplementary Figure S5 is distributed as a static asset because the source waveform array is not part of the public release.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
