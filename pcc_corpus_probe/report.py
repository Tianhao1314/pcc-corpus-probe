"""Figures and Markdown summaries for a corpus comparison.

The figure has three panels because three questions come up every time:
*how dense is each corpus at each scale*, *where do they disagree most*, and
*what does the disagreement actually look like* at that scale.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .occupancy_stats import MAX_CHILDREN, ScaleProfile  # noqa: E402
from .shift import MIN_PARENTS_FOR_PEAK, ShiftReport, corpus_shift  # noqa: E402

__all__ = ["plot_shift", "markdown_summary", "write_report"]

# Same palette as pcc-eval-toolkit, so figures from the two repositories sit
# together in a slide deck without a colour clash.
_A_COLOR = "#2a5f9e"
_B_COLOR = "#eb6834"
_ACCENT = "#1baf7a"


def plot_shift(a: ScaleProfile, b: ScaleProfile, report: ShiftReport | None = None,
               out="corpus_shift.png", title: str | None = None, dpi: int = 160):
    """Draw the three-panel comparison; return the output path."""
    report = report if report is not None else corpus_shift(a, b)
    levels = report.levels
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    # (a) occupancy density per level, with a +/- 1 sigma band
    ax = axes[0]
    for prof, color, label in ((a, _A_COLOR, report.a_label), (b, _B_COLOR, report.b_label)):
        mean, std = prof.density, prof.density_std
        ax.plot(levels, mean, "o-", color=color, lw=1.8, ms=5, label=label)
        ax.fill_between(levels, mean - std, mean + std, color=color, alpha=0.15, lw=0)
    ax.axhline(MAX_CHILDREN, color="0.6", lw=0.8, ls=":")
    ax.text(levels[0], MAX_CHILDREN, " fully occupied (8)", color="0.45",
            fontsize=8, va="bottom")
    ax.set_ylim(0.8, MAX_CHILDREN + 0.6)
    ax.set_xlabel("octree level (coarse to fine)")
    ax.set_ylabel("occupied children per occupied parent")
    ax.set_title("(a) occupancy density per scale", fontsize=11)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=9, frameon=False)

    # (b) where the two corpora disagree
    ax = axes[1]
    ax.bar(levels, report.wasserstein, color=_ACCENT, width=0.62)
    peak = report.peak_level
    if peak > 0:
        ax.bar([peak], [report.peak_wasserstein], color="#d03b3b", width=0.62,
               label=f"peak: level {peak}")
        ax.legend(fontsize=9, frameon=False)
    ax.set_xlabel("octree level (coarse to fine)")
    ax.set_ylabel("1-Wasserstein distance (children)")
    ax.set_title("(b) distribution shift per scale", fontsize=11)
    ax.grid(alpha=0.25, lw=0.6, axis="y")

    # (c) the child-count distributions at the level that disagrees most
    ax = axes[2]
    k = np.arange(1, MAX_CHILDREN + 1)
    idx = max(0, peak - 1) if peak > 0 else 0
    ax.bar(k - 0.19, a.density_pmf[idx], width=0.38, color=_A_COLOR, label=report.a_label)
    ax.bar(k + 0.19, b.density_pmf[idx], width=0.38, color=_B_COLOR, label=report.b_label)
    ax.set_xticks(k)
    ax.set_xlabel("occupied children of an occupied parent")
    ax.set_ylabel("fraction of occupied parents")
    ax.set_title(f"(c) child-count distribution, level {peak}", fontsize=11)
    ax.grid(alpha=0.25, lw=0.6, axis="y")
    ax.legend(fontsize=9, frameon=False)

    fig.suptitle(title or f"{report.a_label}  vs  {report.b_label}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def _fmt(value, spec=".3f"):
    return "-" if value is None or (isinstance(value, float) and np.isnan(value)) \
        else format(value, spec)


def markdown_summary(a: ScaleProfile, b: ScaleProfile,
                     report: ShiftReport | None = None) -> str:
    """Per-level comparison as a Markdown document."""
    report = report if report is not None else corpus_shift(a, b)
    lines = [
        "# Corpus shift report",
        "",
        "| corpus | label | clouds | points | occupied voxels (finest) | points/voxel |",
        "|---|---|---:|---:|---:|---:|",
        f"| A | `{report.a_label}` | {a.n_clouds} | {a.n_points:,} | "
        f"{a.occupied[-1]:,} | {a.saturation:.2f} |",
        f"| B | `{report.b_label}` | {b.n_clouds} | {b.n_points:,} | "
        f"{b.occupied[-1]:,} | {b.saturation:.2f} |",
        "",
        f"Octree depth {a.depth}; each cloud voxelised into its own cubic bounding box.",
        "",
    ]

    thin = [lbl for prof, lbl in ((a, report.a_label), (b, report.b_label))
            if prof.undersampled()]
    if thin:
        lines += [
            f"> **Warning -- undersampled at this depth: {', '.join(thin)}.**",
            "> Fewer than two points per occupied voxel at the finest level means",
            "> the grid is finer than the sampling, so the occupancy density there",
            "> is driven towards 1 by the point count rather than by the geometry.",
            f"> Re-run at a smaller `--depth` (currently {a.depth}) before reading",
            "> the fine levels of this report.",
            "",
        ]

    lines += [
        "## Headline",
        "",
        f"- **mean 1-Wasserstein across levels: {report.mean_wasserstein:.3f} children**",
        f"- parent-weighted mean: {report.weighted_wasserstein:.3f} children "
        f"(dominated by the fine levels, where almost all parents live)",
        f"- largest well-supported disagreement at **level {report.peak_level}**: "
        f"{report.peak_wasserstein:.3f} children "
        f"(levels with under {MIN_PARENTS_FOR_PEAK} occupied parents are too "
        f"thin to nominate and are skipped here, though they still appear in "
        f"the table below)",
        "",
        "## Per level",
        "",
        "| level | grid | occupied A | occupied B | density A | density B | "
        "1-Wasserstein | Cohen's d |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, lvl in enumerate(report.levels):
        lines.append(
            f"| {lvl} | {2 ** int(lvl)}^3 | {a.occupied[lvl]:,} | {b.occupied[lvl]:,} | "
            f"{_fmt(report.density_a[i])} | {_fmt(report.density_b[i])} | "
            f"{_fmt(report.wasserstein[i])} | {_fmt(report.cohens_d[i], '+.3f')} |"
        )
    lines += [
        "",
        "`density` is the mean number of occupied children per occupied parent, "
        "in `(1, 8]`. `1-Wasserstein` is in the same units. Positive `Cohen's d` "
        "means corpus A is the denser of the two at that level.",
        "",
        "## What this does and does not tell you",
        "",
        "- It compares **occupancy structure**. It is not a rate-distortion "
        "result and does not predict one.",
        "- A small shift is evidence that two corpora are similarly structured; "
        "it is not evidence that a model trained on one will transfer to the "
        "other, only that occupancy statistics are not the reason it would not.",
        "- A large shift at fine levels usually means different surface sampling "
        "density. A large shift that persists into coarse levels means the "
        "corpora differ in overall geometry.",
    ]
    return "\n".join(lines) + "\n"


def write_report(a: ScaleProfile, b: ScaleProfile, outdir="corpus_shift_report",
                 title: str | None = None) -> dict:
    """Write ``shift.png``, ``shift.md`` and ``shift.json``; return their paths."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    report = corpus_shift(a, b)

    png = plot_shift(a, b, report, out=outdir / "shift.png", title=title)
    md = outdir / "shift.md"
    md.write_text(markdown_summary(a, b, report), encoding="utf-8")
    js = outdir / "shift.json"
    js.write_text(json.dumps(
        {"a": a.as_dict(), "b": b.as_dict(), "shift": report.as_dict()},
        indent=2), encoding="utf-8")

    return {"figure": Path(png), "markdown": md, "json": js}
