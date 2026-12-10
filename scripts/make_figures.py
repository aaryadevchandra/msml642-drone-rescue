"""
Draw the main result figures and print the result tables, from the recorded
per-episode results in reference/ (no simulation; a few seconds).

    python scripts/make_figures.py                  # writes figures/*.png
    python scripts/make_figures.py --out somewhere

Figures:
  results_single_course.png         one drone per course: success / crash / timeout
  results_three_drones_one_course.png   three drones in one course: course model alone vs
                                        trained with three drones
  results_combined_field.png        three drones in the combined field: every controller
                                    of the ablation and the final hybrid

All rates are over the recorded test episodes, with 95% Wilson intervals; the paired
p-values are two-sided sign tests on the episodes where exactly one of two
controllers rescued every target. scripts/reproduce.py re-runs the models and checks
that these recorded results still come out.
"""
import argparse
import csv
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "configs", "final_models.json")))

BLUE, GREY, ORANGE, RED, INK = "#2f6db5", "#9aa3ad", "#d9822b", "#c0392b", "#222222"


def rows_of(entry):
    rows = []
    for ref in entry["reference"]:
        with open(os.path.join(ROOT, ref), newline="") as f:
            rows += list(csv.DictReader(f))
    return rows


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def rate(rows, outcome="success"):
    k = sum(r["outcome"] == outcome for r in rows)
    lo, hi = wilson(k, len(rows))
    return k / len(rows), lo, hi


def sign_test(a, b):
    """Two-sided sign test on episodes where exactly one of a, b succeeded."""
    key = lambda r: (r["seed"], r["layout"], r["rep"])  # noqa: E731
    A = {key(r): r["outcome"] == "success" for r in a}
    B = {key(r): r["outcome"] == "success" for r in b}
    w = sum(A[k] and not B[k] for k in A)
    l = sum(B[k] and not A[k] for k in A)
    n = w + l
    if n == 0:
        return w, l, 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(w, l) + 1)) / 2 ** n
    return w, l, min(1.0, 2 * tail)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    ax.tick_params(colors="#444444", labelsize=9)
    ax.grid(axis="x" if ax.get_xlim()[1] <= 1.01 else "y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def single_course(out):
    M = CFG["models"]
    names = [("scattered_debris", "Scattered debris\n(with safety filter)"),
             ("aperture_field", "Aperture field"), ("narrow_channel", "Narrow channel")]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    print("\nOne drone, one course")
    print("| course | success [95% CI] | crash | timeout | episodes |")
    print("|---|---|---|---|---|")
    for i, (k, label) in enumerate(names):
        rows = rows_of(M[k])
        s, lo, hi = rate(rows)
        c = rate(rows, "crash")[0]
        t = rate(rows, "timeout")[0]
        y = len(names) - 1 - i
        ax.barh(y, s, color=BLUE, height=0.55)
        ax.barh(y, c, left=s, color=RED, height=0.55)
        ax.barh(y, t, left=s + c, color=GREY, height=0.55)
        ax.errorbar(s, y, xerr=[[s - lo], [hi - s]], color=INK, capsize=3, lw=1)
        ax.text(0.01, y, f"{s:.1%}", va="center", ha="left", color="white", fontsize=9, weight="bold")
        print(f"| {k} | {s:.1%} [{lo:.0%}, {hi:.0%}] | {c:.1%} | {t:.1%} | {len(rows)} |")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([l for _, l in names][::-1])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("share of test episodes")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="success"), Patch(color=RED, label="crash"),
                       Patch(color=GREY, label="timeout")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "results_single_course.png"), dpi=200)
    plt.close(fig)


def three_drones_one_course(out):
    M = CFG["models"]
    groups = [("scattered_debris", "Scattered debris"), ("aperture_field", "Aperture field")]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    print("\nThree drones, three targets, one course (all 3 rescued)")
    print("| course | course model, no extra training | trained with three drones | paired W / L, p |")
    print("|---|---|---|---|")
    x = 0
    ticks, labels = [], []
    for k, label in groups:
        base, tr = rows_of(M[f"three_drone_{k}_base"]), rows_of(M[f"three_drone_{k}"])
        vals = []
        for j, (rows, col) in enumerate(((base, GREY), (tr, BLUE))):
            s, lo, hi = rate(rows)
            ax.bar(x + j * 0.38, s, width=0.34, color=col)
            ax.errorbar(x + j * 0.38, s, yerr=[[s - lo], [hi - s]], color=INK, capsize=3, lw=1)
            ax.text(x + j * 0.38, 0.62, f"{s:.1%}", ha="center", color="white", fontsize=9, weight="bold")
            vals.append(f"{s:.1%} [{lo:.0%}, {hi:.0%}]")
        w, l, p = sign_test(tr, base)
        ax.text(x + 0.19, 1.02, f"{w} vs {l} episodes, p = {p:.2g}", ha="center", fontsize=8, color="#555555")
        print(f"| {k} | {vals[0]} | {vals[1]} | {w} / {l}, p = {p:.2g} |")
        ticks.append(x + 0.19)
        labels.append(label)
        x += 1.1
    ch = rows_of(M["three_drone_narrow_channel"])
    s, lo, hi = rate(ch)
    ax.bar(x + 0.19, s, width=0.34, color=GREY)
    ax.errorbar(x + 0.19, s, yerr=[[s - lo], [hi - s]], color=INK, capsize=3, lw=1)
    ax.text(x + 0.19, 0.62, f"{s:.1%}", ha="center", color="white", fontsize=9, weight="bold")
    ax.text(x + 0.19, 1.02, "single file, no training", ha="center", fontsize=8, color="#555555")
    print(f"| narrow_channel (single file) | {s:.1%} [{lo:.0%}, {hi:.0%}] | not trained | |")
    ticks.append(x + 0.19)
    labels.append("Narrow channel")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.5, 1.08)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("all 3 targets rescued")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREY, label="course model, no extra training"),
                       Patch(color=BLUE, label="trained with three drones (shared policy)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)
    style(ax)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "results_three_drones_one_course.png"), dpi=200)
    plt.close(fig)


def combined_field(out):
    A, M = CFG["ablations"], CFG["models"]
    order = [  # (config entry, label, trained in the combined field?)
        ("ablation_no_transit", "course models, no transit", False),
        ("ablation_ippo_run1_no_transit", "IPPO run 1, no transit", True),
        ("ablation_ippo_run2_learned_transit", "IPPO run 2, learned transit", True),
        ("ablation_escape", "course models + escape legs", False),
        ("ablation_ippo_run1_escape", "IPPO run 1 + escape legs", True),
        ("ablation_path_follower_no_handoff", "course models + path follower", False),
        ("ablation_ippo_run1_hybrid", "IPPO run 1 + path follower + hand-off", True),
        ("multi_drone", "course models + path follower + hand-off (final)", False),
    ]
    final = rows_of(M["multi_drone"])
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    print("\nThree drones in the combined field (all 3 rescued; same 256 episodes)")
    print("| controller | all 3 rescued [95% CI] | final vs this, W / L |")
    print("|---|---|---|")
    for i, (k, label, ippo) in enumerate(order):
        rows = rows_of(A.get(k) or M[k])
        s, lo, hi = rate(rows)
        y = len(order) - 1 - i
        col = ORANGE if ippo else (BLUE if k == "multi_drone" else "#7fa7d9")
        ax.barh(y, s, color=col, height=0.6)
        ax.errorbar(s, y, xerr=[[s - lo], [hi - s]], color=INK, capsize=2.5, lw=1)
        ax.text(hi + 0.01, y, f"{s:.1%}", va="center", fontsize=8.5, color=INK)
        w, l, _ = sign_test(final, rows)
        print(f"| {label} | {s:.1%} [{lo:.0%}, {hi:.0%}] | {'' if k == 'multi_drone' else f'{w} / {l}'} |")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([l for _, l, _ in order][::-1], fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("episodes with all 3 targets rescued")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#7fa7d9", label="single-course models"),
                       Patch(color=ORANGE, label="trained with IPPO (combined field)"),
                       Patch(color=BLUE, label="final controller")],
              loc="lower center", bbox_to_anchor=(0.3, 1.0), ncol=3, frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "results_combined_field.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    single_course(a.out)
    three_drones_one_course(a.out)
    combined_field(a.out)
    print(f"\nfigures in {a.out}")


if __name__ == "__main__":
    main()
