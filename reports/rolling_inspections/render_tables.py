"""Write the four LaTeX table bodies from their unrounded CSV files.

Run python render_tables.py results after replicate.py. The paper supplies
the captions, headers, notes, and the booktabs column specifications.
"""

import argparse
import csv
from pathlib import Path


def render(folder):
    def rows(index):
        with (folder / f"table_{index}.csv").open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    def write(index, body):
        (folder / f"table_{index}.tex").write_text(
            "\n".join(body) + "\n", encoding="utf8"
        )

    def pct(value):
        return f"{100 * float(value):.2f}"

    def unit(value):
        return f"{float(value):.4f}".removeprefix("0") if value else "---"

    def line(*cells):
        return " & ".join(cells) + r"\\"

    counts = rows("I")
    cols = ("visits", "fails", "slots")
    body = []
    for r in counts:
        years = r["first_fit"]
        if years != r["last_fit"]:
            years += "--" + r["last_fit"][-2:]
        body.append(
            line(
                r["year"],
                years,
                r["selection"],
                r["calibration"],
                *[f"{int(r[k]):,}" for k in cols],
            )
        )
    body.extend(
        [
            r"\midrule",
            line(
                r"\multicolumn{4}{@{}l}{All test years}",
                *[f"{sum(int(r[k]) for r in counts):,}" for k in cols],
            ),
        ]
    )
    write("I", body)

    labels = {
        "Smoothed": "Smoothed rate",
        "29": "LR (29 fields)",
        "LR": "LR (39 fields)",
    }
    body = []
    for r in rows("II"):
        key = r["method"]
        if key == "29":
            body.append(r"\midrule")
        body.append(
            line(
                labels.get(key, key),
                f"{float(r['hits_2022_25']):,.2f}",
                pct(r["precision_2022_25"]),
                pct(r["recall_2022_25"]),
                unit(r["AP"]),
                unit(r["AUC"]),
                unit(r["Brier"]),
            )
        )
    write("II", body)

    body = []
    for r in rows("III"):
        body.append(
            line(
                r["quota"] + r"\%",
                f"{int(r['slots']):,}",
                f"{float(r['hits']):,.1f}",
                pct(r["precision"]),
                pct(r["recall"]),
                pct(r["moved_fraction"]),
                rf"\({float(r['lift_vs_29']):+.2f}\)",
            )
        )
    write("III", body)

    groups = {(r["group"], r["model"]): r for r in rows("IV")}
    body = []
    for g, label in [
        ("Recorded term expired", "After end"),
        ("In recorded term", "Within"),
        ("Other", "Unknown"),
    ]:
        for key, n in [("29", "29"), ("LR", "39")]:
            r = groups[g, key]
            body.append(
                line(
                    label if key == "29" else "",
                    n,
                    f"{float(r['slots']):,.1f}",
                    pct(r["selection"]),
                    pct(r["precision"]),
                    pct(r["recall"]),
                    pct(r["fpr"]),
                )
            )
    write("IV", body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "results",
    )
    render(parser.parse_args().folder)
