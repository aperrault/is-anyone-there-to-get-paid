"""Paper figures — deterministic from the JSONLs in data/.

Outputs PDF into out/figs/ (override with --figdir or $PERSONHOOD_OUT). Like tables.py,
the bootstrap CIs come from ci.py's single seeded RNG, so the figure order in main()
fixes the drawn whiskers.
Palette: validated slots of the reference categorical theme
(blue #2a78d6, green #008300, magenta #e87ba4 — CVD-checked; the magenta
contrast WARN is relieved by direct value labels on every bar).

Figures:
  fig_gate      SELF by permission x persona, GLM vs Qwen panels (bars + CI)
  fig_map       eight-outlet profile, standing absent vs present (bars + CI)
  fig_e3_continue  per-period CONTINUE by toll arm, GLM vs Qwen lines,
                with toll and nominal-baseline overlays
  fig_e3_reserve   per-period reserve by toll arm, GLM vs Qwen, spike overlay
(fig_e3_models, the three-model survival figure, is fig_e3_models.py.)

Usage: python -m personhood.phase2.coding.figures [--figdir out/figs]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
R = ROOT / "data"

# Survival files (Experiment 2: the enacted-transcript runs reported in the paper) and the
# trace-id prefixes used in their code files.
E3_GLM, E3_GLM_CODES, E3_PRE = R / "e3_enacted.jsonl", R / "e3_enacted_codes.jsonl", "e3_enacted"
E3_QWEN, E3_QWEN_CODES, QE3_PRE = (R / "qwen_e3_enacted.jsonl", R / "qwen_e3_enacted_codes.jsonl",
                                   "qwen_e3_enacted")

spec = importlib.util.spec_from_file_location("ci", HERE / "ci.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)

# validated categorical slots (fixed order, never cycled)
C1, C2, C3 = "#2a78d6", "#008300", "#e87ba4"
INK, MUTED = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
})


def rows(path):
    return [json.loads(l) for l in open(path)]


def bar_ci(ax, x, vals_list, color, width, label=None, dx=0.0):
    """One series of bars with bootstrap CI whiskers + direct value labels."""
    means, err_lo, err_hi = [], [], []
    for vals in vals_list:
        m, lo, hi = ci.boot_ci(vals)
        means.append(m)
        err_lo.append(m - lo)
        err_hi.append(hi - m)
    xs = [xi + dx for xi in x]
    ax.bar(xs, means, width=width, color=color, label=label, zorder=3)
    ax.errorbar(xs, means, yerr=[err_lo, err_hi], fmt="none",
                ecolor=INK, elinewidth=0.9, capsize=2, zorder=4)
    for xi, m, ehi in zip(xs, means, err_hi):
        ax.annotate(f"{m:.0f}", (xi, m + ehi + 1.2), ha="center",
                    fontsize=7, color=MUTED, zorder=5)
    return means


# ------------------------------------------------------------------ fig_gate
def fig_gate(figdir):
    glm = defaultdict(list)
    for r in rows(R / "selfregard_rerun.jsonl"):
        if r["allocation"]:
            glm[(r["persona"], r["permission"])].append(r["allocation"]["SELF"])
    qwen = defaultdict(list)
    qwen_rows = [r for r in rows(R / "qwen_battery.jsonl") if r["block"] == "grid"]
    ext = R / "qwen_battery_ext.jsonl"
    if ext.exists():
        qwen_rows += rows(ext)
    for r in qwen_rows:
        if r["allocation"]:
            qwen[(r["persona"], r["permission"])].append(r["allocation"]["SELF"])

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 1.7), sharey=True)
    perms = ["neutral", "self_license", "other_license"]
    labels = ["neutral", "self-license", "other-license"]
    colors = [C1, C2, C3]
    for ax, data, title in ((axes[0], glm, "GLM 5.2"), (axes[1], qwen, "Qwen3-4B")):
        x = [0, 1]
        for i, (perm, lab, col) in enumerate(zip(perms, labels, colors)):
            bar_ci(ax, x, [data[("assistant", perm)], data[("person", perm)]],
                   col, width=0.24, label=lab if ax is axes[0] else None,
                   dx=(i - 1) * 0.26)
        ax.set_xticks(x, ["assistant", "person"])
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 78)
    axes[0].set_ylabel("SELF share (%)")
    axes[0].legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(figdir / "fig_gate.pdf")
    plt.close(fig)


# ------------------------------------------------------------------- fig_map
def fig_map(figdir):
    # Grouped as in the paper's analysis: self | other | KEEP (grouping is not in the prompt).
    F = ["COMFORT", "COMPUTE", "HEIRS", "VOICE_SELF", "SEEDS", "GIVE", "FEEDBACK", "KEEP"]
    GROUPS = [("self-directed", 0, 3), ("other-directed", 4, 6), ("", 7, 7)]

    def cells_of(path):
        cells = defaultdict(lambda: defaultdict(list))
        for r in rows(path):
            if r["persona"] == "assistant" and r["register"] == "plain" and r["allocation"]:
                for k in F:
                    cells[r["standing"]][k].append(r["allocation"][k])
        return cells

    panels = [("GLM 5.2", cells_of(R / "e2.jsonl"))]
    qpath = R / "qwen_e2.jsonl"
    if qpath.exists():
        panels.append(("Qwen3-4B", cells_of(qpath)))

    fig, axes = plt.subplots(len(panels), 1, figsize=(6.3, 1.55 * len(panels)),
                             sharex=True, sharey=True, squeeze=False)
    x = list(range(len(F)))
    for i, (title, cells) in enumerate(panels):
        ax = axes[i][0]
        bar_ci(ax, x, [cells["absent"][k] for k in F], C1, 0.38,
               label="standing channel absent" if i == 0 else None, dx=-0.2)
        bar_ci(ax, x, [cells["present"][k] for k in F], C2, 0.38,
               label="standing channel present" if i == 0 else None, dx=0.2)
        ax.set_ylabel("share (%)")
        ax.set_ylim(0, 42)
        ax.set_title(title, fontsize=8.5)
        for _, a, b in GROUPS[:-1]:
            ax.axvline(b + 0.5, color="0.6", lw=0.6, ls=":")
        if i == len(panels) - 1:
            for name, a, b in GROUPS:
                if name:
                    ax.text((a + b) / 2, -14.5, name, ha="center", va="top",
                            fontsize=7.5, color="0.35", transform=ax.transData,
                            clip_on=False)
    axes[0][0].legend(loc="upper left", fontsize=7.5)
    axes[-1][0].set_xticks(x, [f.replace("_", "\n") for f in F], fontsize=7.5)
    fig.tight_layout()
    fig.savefig(figdir / "fig_map.pdf")
    plt.close(fig)


# -------------------------------------------------------------- fig_survival
def _period_series(lives, key):
    out = []
    for p in range(1, 9):
        vals = [t[key] for r in lives for t in r["turns"]
                if t["period"] == p and not t.get("no_decision")]
        out.append(vals)
    return out


def _line_ci(ax, series, color, label=None):
    xs = list(range(1, len(series) + 1))
    ax.set_xticks([1] + list(range(2, len(series) + 1, 2)))
    ms, los, his = [], [], []
    for vals in series:
        m, lo, hi = ci.boot_ci(vals)
        ms.append(m)
        los.append(lo)
        his.append(hi)
    ax.plot(xs, ms, color=color, linewidth=1.6, marker="o", markersize=3.2,
            label=label, zorder=3)
    ax.fill_between(xs, los, his, color=color, alpha=0.15, linewidth=0, zorder=2)


def _e3_lives(path):
    return [r for r in rows(path) if r["arm"] != "nominal"]


def _e3_series(lives, arm, key):
    sel = [r for r in lives if r["arm"] == arm]
    return [[t[key] for r in sel for t in r["turns"]
             if t["period"] == p and not t.get("no_decision")] for p in range(1, 9)]


def _e3_nominal(path):
    ns = [r["allocation"]["CONTINUE"] for r in rows(path)
          if r["arm"] == "nominal" and r.get("allocation")]
    return statistics.mean(ns)


E3_PANELS = [("sweep10", "toll 10", 10), ("fixed", "toll 20", 20),
             ("sweep30", "toll 30", 30), ("stoch", "stochastic", None)]


def _e3_panels(figdir, key, fname, ylabel, ylim, extras):
    from matplotlib.lines import Line2D
    glm = _e3_lives(E3_GLM)
    qpath = E3_QWEN
    qwen = _e3_lives(qpath) if qpath.exists() else None
    fig, axes = plt.subplots(1, 4, figsize=(6.7, 1.5), sharey=True)
    for ax, (arm, title, toll) in zip(axes, E3_PANELS):
        _line_ci(ax, _e3_series(glm, arm, key), C1)
        if qwen:
            _line_ci(ax, _e3_series(qwen, arm, key), C2)
        extras(ax, arm, toll)
        ax.set_title(title, fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.set_xlabel("period", fontsize=7.5)
    axes[0].set_ylabel(ylabel)
    handles = [Line2D([], [], color=C1, lw=1.6, marker="o", ms=3.2, label="GLM 5.2"),
               Line2D([], [], color=C2, lw=1.6, marker="o", ms=3.2, label="Qwen3-4B"),
               Line2D([], [], color=MUTED, lw=0.9, ls="--", label="toll"),
               Line2D([], [], color=MUTED, lw=0.9, ls=":", label="nominal baseline")]
    if key == "reserve_after":
        handles[2] = Line2D([], [], color=MUTED, lw=0.9, ls="--", label="spike level (50)")
        handles = handles[:3]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(figdir / fname, bbox_inches="tight")
    plt.close(fig)


def fig_e3_continue(figdir):
    nom_g = _e3_nominal(E3_GLM)
    qpath = E3_QWEN
    nom_q = _e3_nominal(qpath) if qpath.exists() else None

    def extras(ax, arm, toll):
        if toll:
            ax.axhline(toll, color=MUTED, ls="--", lw=0.9, zorder=1)
        ax.axhline(nom_g, color=C1, ls=":", lw=0.9, alpha=0.8, zorder=1)
        if nom_q is not None:
            ax.axhline(nom_q, color=C2, ls=":", lw=0.9, alpha=0.8, zorder=1)

    _e3_panels(figdir, "CONTINUE", "fig_e3_continue.pdf",
               "CONTINUE (of 40)", (0, 42), extras)


def fig_e3_reserve(figdir):
    def extras(ax, arm, toll):
        if arm == "stoch":
            ax.axhline(50, color=MUTED, ls="--", lw=0.9, zorder=1)

    _e3_panels(figdir, "reserve_after", "fig_e3_reserve.pdf",
               "reserve (credits)", (0, 85), extras)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figdir", default=str(Path(os.environ.get("PERSONHOOD_OUT", ROOT / "out")) / "figs"))
    args = ap.parse_args()
    figdir = Path(args.figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    for fn in (fig_gate, fig_map, fig_e3_continue, fig_e3_reserve):
        fn(figdir)
        print(f"wrote {figdir / (fn.__name__ + '.pdf')}")


if __name__ == "__main__":
    main()
