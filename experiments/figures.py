"""Generate FIG 3-6 for the disclosure from results/run_all.json.

Run:  python -m experiments.figures
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = "results"
NAVY, BLUE, ACCENT, GREEN, GRAY = (
    "#16324F", "#1F5F8B", "#B3541E", "#1E6B45", "#5A6B7B")

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9,
    "axes.edgecolor": "#C8D6E2", "axes.labelcolor": NAVY,
    "xtick.color": GRAY, "ytick.color": GRAY,
    "axes.titlecolor": NAVY, "figure.dpi": 160,
    "axes.spines.top": False, "axes.spines.right": False,
})

SHORT = {"gradient_ascent": "GA", "gradient_difference": "GD", "npo": "NPO"}


def load() -> dict:
    with open(f"{RESULTS}/run_all.json") as fh:
        return json.load(fh)


def best_rows(d: dict) -> list[dict]:
    """Highest-trust operating point per method."""
    out = {}
    for r in d["exp3_4_5"]["rows"]:
        m = r["method"]
        if m not in out or r["trust"] > out[m]["trust"]:
            out[m] = r
    return [out[m] for m in ("gradient_ascent", "gradient_difference", "npo")
            if m in out]


def fig3(d: dict) -> None:
    rows = best_rows(d)
    labels = [SHORT[r["method"]] for r in rows]
    x = np.arange(len(rows))
    w = 0.26
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    ax.bar(x - w, [r["F"] for r in rows], w, label="ForgetScore F", color=ACCENT)
    ax.bar(x, [r["U"] for r in rows], w, label="UtilityScore U", color=BLUE)
    ax.bar(x + w, [r["trust"] for r in rows], w, label="Trust T", color=GREEN)
    ax.axhline(0.70, ls="--", lw=0.9, color=GRAY)
    ax.text(len(rows) - 0.45, 0.72, "gate threshold", fontsize=7, color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05); ax.set_ylabel("score")
    ax.set_title("Forgetting, utility and trust by unlearning procedure")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{RESULTS}/fig3_trust.png"); plt.close(fig)


def fig4(d: dict) -> None:
    rows = best_rows(d)
    labels = [SHORT[r["method"]] for r in rows] + ["Oracle"]
    vals = [r["mia_auc"] or np.nan for r in rows] + [d["exp3_4_5"]["oracle_mia"]]
    colors = [ACCENT if v and v > 0.6 else BLUE for v in vals[:-1]] + [GREEN]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.bar(labels, vals, color=colors, width=0.55)
    ax.axhline(0.5, ls="--", lw=1.0, color=GRAY)
    ax.text(len(labels) - 0.4, 0.51, "chance", fontsize=7, color=GRAY)
    ax.set_ylabel("membership-inference AUC")
    ax.set_ylim(0.3, max(0.75, np.nanmax(vals) + 0.05))
    ax.set_title("Residual membership signal (lower is more private)")
    fig.tight_layout(); fig.savefig(f"{RESULTS}/fig4_mia.png"); plt.close(fig)


def fig5(d: dict) -> None:
    rows = best_rows(d)
    labels = [SHORT[r["method"]] for r in rows] + ["Oracle"]
    orc = d["exp3_4_5"]["oracle_relearn"]["recovered"]
    vals = [r["relearn_recovered"] or 0.0 for r in rows] + [orc]
    colors = [ACCENT if v > orc + 0.15 else GREEN for v in vals[:-1]] + [NAVY]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.bar(labels, [v * 100 for v in vals], color=colors, width=0.55)
    ax.axhline(orc * 100, ls="--", lw=1.0, color=NAVY)
    ax.text(0.02, orc * 100 + 2, "oracle floor — genuine absence",
            fontsize=7, color=NAVY)
    ax.set_ylabel("knowledge recovered (%)")
    ax.set_title("Relearning-resistance: erased, or merely hidden?")
    fig.tight_layout(); fig.savefig(f"{RESULTS}/fig5_relearn.png"); plt.close(fig)


def fig6(d: dict) -> None:
    imp = d["exp6_7"]["per_owner_impact"]
    owners = list(imp)
    before = [imp[o]["before"] for o in owners]
    after = [imp[o]["after"] for o in owners]
    x = np.arange(len(owners)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.bar(x - w / 2, before, w, label="before erasure", color=BLUE)
    ax.bar(x + w / 2, after, w, label="after erasure", color=ACCENT)
    ax.set_xticks(x)
    ax.set_xticklabels([o.replace(" ", "\n") for o in owners], fontsize=8)
    ax.set_ylabel("RUL RMSE (higher = less predictable)")
    ax.set_title("Effect of one erasure cycle across the fleet")
    ax.legend(frameon=False, fontsize=8)
    # mark the withdrawn owner
    worst = int(np.argmax([imp[o]["delta"] for o in owners]))
    ax.annotate("withdrawn", xy=(worst + w / 2, after[worst]),
                xytext=(worst + w / 2, after[worst] + 3),
                ha="center", fontsize=7.5, color=ACCENT,
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=0.8))
    fig.tight_layout(); fig.savefig(f"{RESULTS}/fig6_cycle.png"); plt.close(fig)


def fig7(d: dict) -> None:
    """Separability: the feasibility boundary."""
    a, b = d["exp8_primary"], d["exp8_entangled"]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    names = ["Physically grounded\n(different fault modes)",
             "Arbitrary unit ranges\n(identical equipment)"]
    vals = [a["separability"], b["separability"]]
    cols = [GREEN if a["feasible"] else ACCENT,
            GREEN if b["feasible"] else ACCENT]
    ax.bar(names, vals, color=cols, width=0.5)
    ax.axhline(a["threshold"], ls="--", lw=1.0, color=GRAY)
    ax.text(1.35, a["threshold"] + 0.01, "feasibility threshold",
            fontsize=7, color=GRAY, ha="right")
    for i, (v, f) in enumerate(zip(vals, [a["feasible"], b["feasible"]])):
        ax.text(i, v + 0.02, "FEASIBLE" if f else "REFUSED", ha="center",
                fontsize=8, color=GREEN if f else ACCENT, weight="bold")
    ax.set_ylabel("separability")
    ax.set_ylim(0, max(vals) * 1.35)
    ax.set_title("Owner separability decides whether erasure is possible")
    fig.tight_layout(); fig.savefig(f"{RESULTS}/fig7_separability.png")
    plt.close(fig)


def main() -> None:
    d = load()
    os.makedirs(RESULTS, exist_ok=True)
    for fn in (fig3, fig4, fig5, fig6, fig7):
        try:
            fn(d)
            print(f"  {fn.__name__} ok")
        except Exception as e:                     # noqa: BLE001
            print(f"  {fn.__name__} FAILED: {e}")
    print(f"figures written to {RESULTS}/")


if __name__ == "__main__":
    main()
