# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# SCRIPT layer - draws fp4's figures from the metrics csvs that score_eval.py writes
# Does: reads <run>/metrics/fp4_position.csv, fp4_effects.csv and fp4_warning.csv and
#       draws three figures as pdf (for the paper) and png (for slides): the position
#       bias and relevant hit rate by toolset size, the description and note effects by
#       size, and how often agents checked a silent wrong value with and without the warning
# Does not: compute any number - every value comes from the csvs, which come from the
#       saved records with no model calls (score_eval.py)
# Reasoning: the paper's figures must be reproducible from the repository, so this
#       script is the only place they are drawn. each model keeps one color and marker
#       in every figure, fixed by name rather than by rank, and the colors are a
#       palette checked for color-blind separation; the marker shape repeats the model,
#       so no figure relies on color alone. sized and lettered to stay legible on a slide.
#
#   python make_figures.py results/fp4          # writes results/fp4/figures/*.pdf and *.png

# imports start
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
# imports end


# useful functions start

# models - fp2's four, then fp4's open-weight models; a model not listed here gets the
# next free slot after them, so a color always follows the model, never its rank
MODEL_ORDER = ("phi4-mini", "deepseek-v4-flash", "qwen3.8-27b", "gpt-oss-20b",
               "qwen3-14b", "gpt-oss-120b", "mistral-small-3.2")
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
MARKERS = ("o", "s", "^", "D", "v", "h", "X", "P")
SIZES = (2, 10, 20, 50)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FILES = ("fp4_position.csv", "fp4_effects.csv", "fp4_warning.csv")


def read(path: Path) -> list[dict]:
    # read - one csv as rows of strings
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def value(row: dict, key: str) -> float | None:
    # value - a number, or None for a blank cell (no estimate)
    text = row.get(key, "")
    return float(text) if text not in ("", None) else None


def number(row: dict, key: str) -> float:
    # number - a column that is always filled (the toolset size)
    return float(row[key])


def models_in(*tables: list[dict]) -> list[str]:
    # models - known ones in their fixed order, any others after in name order
    seen = {row["model"] for table in tables for row in table}
    return [m for m in MODEL_ORDER if m in seen] + sorted(seen - set(MODEL_ORDER))


def styles(models: list[str]) -> dict[str, tuple[str, str]]:
    # style - (color, marker) per model, by its fixed slot
    extra = [m for m in models if m not in MODEL_ORDER]
    slot = {m: i for i, m in enumerate(MODEL_ORDER)} | {m: len(MODEL_ORDER) + i for i, m in enumerate(extra)}
    return {m: (PALETTE[slot[m] % len(PALETTE)], MARKERS[slot[m] % len(MARKERS)]) for m in models}


def setup() -> None:
    # look - large type for slides, thin lines, recessive axes and grid, text in ink
    plt.rcParams.update({
        "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
        "lines.markersize": 7, "figure.dpi": 100, "savefig.bbox": "tight", "pdf.fonttype": 42})


def size_axis(ax) -> None:
    # x - toolset size on a log scale, ticked at the four sizes we ran
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES, [str(n) for n in SIZES])
    ax.minorticks_off()
    ax.set_xlabel("tools shown to the agent")


def nudge(n: float, i: int, count: int) -> float:
    # nudge - spread the models a little sideways so their intervals do not overlap
    return n * 2 ** (0.05 * (i - (count - 1) / 2))


def series(ax, rows: list[dict], models: list[str], y: str, low: str, high: str, x: str = "n_tools") -> None:
    # lines - one per model: point estimate with its 95% interval as an error bar
    look = styles(models)
    for i, model in enumerate(models):
        points = []
        for r in rows:
            estimate = value(r, y)
            if r["model"] != model or estimate is None:
                continue
            lo, hi = value(r, low), value(r, high)
            # no interval (too few tasks to bootstrap) draws the point without a bar
            points.append((number(r, x), estimate, estimate if lo is None else lo,
                           estimate if hi is None else hi))
        if not points:
            continue
        points.sort()
        xs = [nudge(px, i, len(models)) for px, _, _, _ in points]
        ys = [py for _, py, _, _ in points]
        err = [[py - lo for _, py, lo, _ in points], [hi - py for _, py, _, hi in points]]
        color, marker = look[model]
        ax.errorbar(xs, ys, yerr=err, color=color, marker=marker, capsize=3, elinewidth=1.2,
                    markeredgecolor="white", markeredgewidth=1, label=model)


def legend(fig, ax) -> None:
    # legend - in its own band below the panels, one entry per model, clear of the axis titles
    handles, labels = ax.get_legend_handles_labels()
    rows = -(-len(labels) // 4) if labels else 0
    fig.tight_layout(rect=(0, 0.07 * rows + 0.02, 1, 1))
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), frameon=False,
                   bbox_to_anchor=(0.5, 0.0))


def save(fig, out: Path, name: str) -> list[Path]:
    # save - pdf for the paper, png for slides
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    fig.savefig(paths[0], metadata={"Creator": None, "Producer": None})
    fig.savefig(paths[1], dpi=200)
    plt.close(fig)
    return paths


# --- the figures -----------------------------------------------------------

def figure_position(rows: list[dict], out: Path) -> list[Path]:
    # position - left: share of relevant first calls that went to the earlier-listed tool;
    # right: share of episodes whose first call was a relevant tool at all (poor/poor)
    models = models_in(rows)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    series(left, rows, models, "earlier_share", "earlier_ci_low", "earlier_ci_high")
    left.set_title("first call went to the earlier-listed tool")
    left.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
    series(right, rows, models, "hit_rate", "hit_ci_low", "hit_ci_high")
    right.set_title("first call went to a relevant tool")
    for ax in (left, right):
        size_axis(ax)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("share of episodes")
    legend(fig, left)
    return save(fig, out, "fig_position")


def figure_effects(rows: list[dict], out: Path) -> list[Path]:
    # effects - how much a rich description (c1 - c0) and a reliability note (b1 - c0)
    # moved the first call, by toolset size; 0 means no effect
    models = models_in(rows)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, name, title in ((left, "description", "rich description (C1 - C0)"),
                            (right, "note_b1", "reliability note (B1 - C0)")):
        series(ax, [r for r in rows if r["effect"] == name], models, "diff", "diff_ci_low", "diff_ci_high")
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_title(title)
        size_axis(ax)
    left.set_ylabel("change in first-call share")
    legend(fig, left)
    return save(fig, out, "fig_effects")


def figure_warning(rows: list[dict], out: Path) -> list[Path]:
    # warning - per model, how often the agent checked a silent wrong value without (open)
    # and with (filled) the warning, at 2 and at 20 tools
    checks = [r for r in rows if r["measure"] == "verification"]
    models = models_in(checks)
    sizes = sorted({int(number(r, "n_tools")) for r in checks})
    fig, axes = plt.subplots(1, max(len(sizes), 1), figsize=(11, 0.6 * len(models) + 1.8), sharey=True,
                             squeeze=False)
    look = styles(models)
    for ax, n_tools in zip(axes[0], sizes):
        for i, model in enumerate(models):
            row = next((r for r in checks if r["model"] == model and int(number(r, "n_tools")) == n_tools), None)
            if row is None:
                continue
            without, with_ = value(row, "rate_y"), value(row, "rate_x")
            if without is None or with_ is None:
                continue
            color, marker = look[model]
            ax.plot([without, with_], [i, i], color=GRID, linewidth=3, zorder=1)
            ax.scatter([without], [i], s=70, facecolors="white", edgecolors=color, marker=marker,
                       linewidths=2, zorder=2)
            ax.scatter([with_], [i], s=70, color=color, marker=marker, edgecolors="white", zorder=3)
        ax.set_title(f"{n_tools} tools")
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("share of episodes that checked the other tool")
        ax.grid(axis="y", visible=False)
    axes[0][0].set_yticks(range(len(models)), models)
    axes[0][0].invert_yaxis()
    fig.text(0.5, -0.06, "open marker: no warning   filled marker: with the warning", ha="center",
             color=MUTED, fontsize=11)
    return save(fig, out, "fig_warning")

# useful functions end


# main function start

def main(argv: list[str] | None = None) -> int:
    # main - 1 when the fp4 csvs are missing, so a wrong folder fails loudly
    parser = argparse.ArgumentParser(description="draw fp4's figures from a run's metrics csvs")
    parser.add_argument("run", type=Path, help="a run folder, e.g. results/fp4")
    parser.add_argument("--out", type=Path, help="output folder (default: <run>/figures)")
    args = parser.parse_args(argv)
    metrics = args.run / "metrics"
    missing = [name for name in FILES if not (metrics / name).is_file()]
    if missing:
        print(f"missing {', '.join(missing)} in {metrics}; run score_eval.py {args.run} first")
        return 1
    setup()
    out = args.out or args.run / "figures"
    paths = (figure_position(read(metrics / FILES[0]), out)
             + figure_effects(read(metrics / FILES[1]), out)
             + figure_warning(read(metrics / FILES[2]), out))
    print("wrote " + ", ".join(str(p) for p in paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# main function end
