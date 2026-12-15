"""Create vector figures and the numerical tables used in the four-page paper."""

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE, AMBER, INK, MID, GRID = "#12577e", "#b44d13", "#172d3d", "#435462", "#d9e1e6"


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def export(out):
    def read(name):
        return pd.read_csv(out / (name + ".csv"))

    r = read("rolling")
    comparison = read("table_II")
    pooled = r.groupby("model")[["hits", "slots", "fails"]].sum()
    comparison["hits_2022_25"] = comparison.method.map(pooled.hits)
    comparison["precision_2022_25"] = comparison.method.map(pooled.hits / pooled.slots)
    comparison["recall_2022_25"] = comparison.method.map(pooled.hits / pooled.fails)
    comparison.to_csv(out / "table_II.csv", index=False)
    t = r[r.model == "LR"][
        ["year", "train_n", "visits", "fails", "days", "slots"]
    ].copy()
    t["first_fit"] = 2019
    for new, offset in [("last_fit", 3), ("selection", 2), ("calibration", 1)]:
        t[new] = t.year - offset
    t.to_csv(out / "table_I.csv", index=False)
    b = read("budgets").drop(columns=["year"]).groupby("quota").sum()
    b["precision"] = b.hits / b.slots
    b["recall"] = b.hits / b.failures
    b["moved_fraction"] = b.exchanged / b.slots
    b["lift_vs_29"] = b.hits - b.without_licenses
    b.to_csv(out / "table_III.csv")
    sub = read("term_by_year")
    sub["group"] = sub.group.replace({"End unknown": "Other", "No history": "Other"})
    sub = (
        sub[sub.model.isin(["29", "LR"])]
        .groupby(["model", "group"])[["n", "failures", "slots", "hits"]]
        .sum()
        .reset_index()
    )
    sub["precision"] = sub.hits / sub.slots
    sub["recall"] = sub.hits / sub.failures
    sub["selection"] = sub.slots / sub.n
    sub["fpr"] = (sub.slots - sub.hits) / (sub.n - sub.failures)
    sub.to_csv(out / "table_IV.csv", index=False)
    d = read("contrasts")
    d = d[(d.unit == "day") & (d.year != "All")].set_index(["year", "contrast"])
    with plt.rc_context(
        {
            "font.size": 8,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.labelcolor": INK,
            "xtick.color": MID,
            "ytick.color": MID,
            "text.color": INK,
            "axes.edgecolor": MID,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.major.size": 2,
            "ytick.major.size": 0,
            "grid.linewidth": 0.5,
            "grid.color": GRID,
            "axes.axisbelow": True,
        }
    ):
        fig, ax = plt.subplots(figsize=(3.5, 1.99))
        fig.subplots_adjust(left=0.144, right=0.825, top=0.824, bottom=0.225)
        years = ["2022", "2023", "2024", "2025"]
        ax.set(xlim=(-32, 72), ylim=(-0.5, 3.5), xticks=[-20, 0, 20, 40, 60])
        ax.grid(axis="x")
        ax.axvline(0, color="#657885", lw=0.8)
        ax.set_yticks(range(4), years[::-1])
        for i in (0.5, 1.5, 2.5):
            ax.axhline(i, color=GRID, lw=0.45)
        for j, (comparison, color, marker) in enumerate(
            [("LR - Smoothed", BLUE, "o"), ("LR - 29", AMBER, "D")]
        ):
            for pos, year in enumerate(years[::-1]):
                y = pos + 0.175 - 0.35 * j
                row = d.loc[(year, comparison)]
                ax.hlines(y, row.lower, row.upper, color=color, lw=1.2)
                ax.vlines(
                    [row.lower, row.upper], y - 0.068, y + 0.068, color=color, lw=0.8
                )
                ax.plot(
                    row.estimate, y, marker, color=color, ms=4.2, mec="white", mew=0.4
                )
                ax.text(
                    1.22,
                    y,
                    f"{row.estimate:+.1f}".replace("-", "−"),
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=7.4,
                    color=color,
                )
        ax.set_xlabel("Additional failures in priority slots", labelpad=2)
        handles = [
            Line2D([0], [0], color=c, marker=m, ms=4, lw=1.2)
            for c, m in [(BLUE, "o"), (AMBER, "D")]
        ]
        fig.legend(
            handles,
            ["Full LR vs. smoothed rate", "Full LR vs. LR without licenses"],
            frameon=False,
            ncol=2,
            loc="upper center",
            handlelength=1.1,
            handletextpad=0.35,
            fontsize=7.35,
            columnspacing=1.1,
            borderaxespad=0.45,
        )
        save(fig, out / "fig1_rolling.pdf")
        mat = sub.pivot(index="group", columns="model", values="hits")
        v = (
            (mat.LR - mat["29"])
            .reindex(["Recorded term expired", "In recorded term", "Other"])
            .to_list()
        )
        v.append(sum(v))
        fig, ax = plt.subplots(figsize=(3.5, 1.77))
        fig.subplots_adjust(left=0.162, right=0.99, top=0.887, bottom=0.229)
        ax.set(ylim=(-12, 160), xlim=(-0.50, 3.5), yticks=[0, 40, 80, 120, 160])
        ax.grid(axis="y")
        ax.spines["bottom"].set_visible(False)
        ax.axhline(0, color=MID, lw=0.65)
        level = 0.0
        for i, delta in enumerate(v):
            start = level if i < 3 else 0
            finish = start + delta
            c = BLUE if delta > 0 else AMBER
            ax.bar(i, delta, width=0.68, bottom=start, color=c, zorder=3)
            if i < 3:
                level = finish
                ax.hlines(finish, i + 0.34, i + 0.66, lw=0.7, color=MID, zorder=4)
            label = f"{delta:+.2f}".rstrip("0").rstrip(".").replace("-", "−")
            ax.text(
                i,
                max(start, finish) + 5,
                label,
                fontsize=7.8,
                fontweight="bold",
                color=c,
                ha="center",
                va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.3),
            )
        ax.set_ylabel("Failures in priority slots", labelpad=2, fontsize=7.5)
        ax.set_xticks(
            range(4),
            ["After term\nend", "Within\nterm", "Unknown\nterm", "Net\nchange"],
        )
        ax.tick_params(axis="x", length=0, pad=2)
        save(fig, out / "fig3_reallocation.pdf")
