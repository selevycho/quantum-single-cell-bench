"""Figures of the README from the tables in results/summary/.

    python scripts/make_figures.py            # -> docs/figures/*.png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUM, OUT = os.path.join(ROOT, "results", "summary"), os.path.join(ROOT, "docs", "figures")
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
FAMILY = {"classical": "#257de0", "classical (compiles to a circuit)": "#257de0",
          "quantum circuit": "#f47230", "quantum circuit (no entanglement)": "#00b894"}

plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": TEXT,
                     "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def fig_paired():
    df = pd.read_csv(os.path.join(SUM, "paired_low_data.csv"))
    df = df[df.cells <= 1000].iloc[::-1].reset_index(drop=True)
    colors = {"r3": "#f47230", "r4": "#257de0"}
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=160)
    y = range(len(df))
    for i, r in df.iterrows():
        ax.errorbar(r.mean_diff, i, xerr=r.sd, fmt="o", ms=7, color=colors[r.run], ecolor=colors[r.run], elinewidth=2, capsize=0,
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.text(0.5, i, f"quantum wins {r.target_wins}/{r.splits}", va="center", ha="right", color=MUTED, fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(list(y))
    labels = {"NLL-trained classical baselines": "r3: vs NLL-trained classical",
              "+ classical mixtures trained with the same MMD loss": "r4: + same MMD loss",
              "+ same MMD loss + early stopping for every arm": "r4: + MMD loss + early stopping"}
    ax.set_yticklabels([f"{labels[r.setting]}  ·  {r.cells} cells" for _, r in df.iterrows()])
    ax.set_xlim(-0.52, 0.5)
    ax.xaxis.set_label_coords(0.5, -0.12)
    ax.set_xlabel("held-out NLL: mixture-IQP minus best classical model of the same split\n(bits per cell, mean ± sd over 5 data splits)")
    ax.text(-0.5, len(df) - 0.35, "← quantum better", color=MUTED, fontsize=9)
    ax.text(0.02, len(df) - 0.35, "classical better →", color=MUTED, fontsize=9)
    ax.set_ylim(-0.6, len(df) - 0.1)
    style(ax)
    fig.suptitle("The low-data lead of the quantum model disappears under a fair control", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "paired_low_data.png"))


def fig_dots(df, col, sd, xlabel, title, name, fams, xlim):
    """one dot per arm (best at the top), error bar = sd over seeds; dots need no zero baseline"""
    df = df.sort_values(col, ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.2, 0.36 * len(df) + 1.6), dpi=160)
    for i, r in df.iterrows():
        e = r[sd] if sd else None
        ax.errorbar(r[col], i, xerr=e, fmt="o", ms=8, color=FAMILY[r.family], ecolor=FAMILY[r.family], elinewidth=2,
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.text(xlim[1], i, f"{r[col]:.3f}" + (f" ± {e:.3f}" if e else ""), va="center", ha="right", fontsize=8.5, color=MUTED)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([f"{a}  ({p:,} params)" for a, p in zip(df.arm, df.params)])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(df) - 0.4)
    ax.set_xlabel(xlabel)
    style(ax)
    from matplotlib.lines import Line2D

    ax.legend([Line2D([], [], marker="o", ls="", ms=8, color=FAMILY[f]) for f in fams], fams, frameon=False, fontsize=9,
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(fams), borderaxespad=0.2, handletextpad=0.3)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))


def main():
    os.makedirs(OUT, exist_ok=True)
    fig_paired()
    fig_dots(pd.read_csv(os.path.join(SUM, "flow_latent.csv")), "gap_latent_2000", "sd_2000",
             "c2st gap in the 8-dim latent, 2,000 cells (0 = like real cells; mean ± sd, 3 seeds)",
             "Flow matching: the circuit lands at the level of the smallest MLP", "flow_latent.png",
             ["classical", "quantum circuit", "quantum circuit (no entanglement)"], (-0.02, 0.2))
    df = pd.read_csv(os.path.join(SUM, "bits16_uncond_all_cells.csv"))
    fig_dots(df[df.arm != "bern"], "nll_bits_per_cell", None,
             "held-out NLL, bits per cell (lower = better; bern = 15.04 not shown)",
             "16 marker genes as qubits, all cells: mixtures win, circuit or not", "bits16_nll.png", ["classical", "quantum circuit"],
             (9.3, 13.0))
    print("figures in", OUT)


if __name__ == "__main__":
    main()
