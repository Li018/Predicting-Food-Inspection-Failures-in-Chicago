"""Check the reported results using Python's standard library only."""

from pathlib import Path
import math
import json
import csv
import sys

root = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent / "results"
)
checks = 0


def check(ok, label):
    global checks
    if not ok:
        raise ValueError(label)
    checks += 1


def near(value, target, digits=6):
    check(
        math.isclose(
            float(value), target, abs_tol=0.5 * (10**-digits) + 1e-10, rel_tol=0
        ),
        f"Expected {target} to {digits} decimals, got {value}",
    )


def rows(name, **where):
    with (root / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        return [
            r
            for r in csv.DictReader(f)
            if all(r[k] == str(v) for k, v in where.items())
        ]


def one(name, **where):
    data = rows(name, **where)
    check(len(data) == 1, f"Expected one row of {name} with {where}")
    return data[0]


def total(name, key, **where):
    return math.fsum(float(r[key]) for r in rows(name, **where))


def interval(label, expected, unit="day", year="All", digits=2):
    row = one("contrasts", unit=unit, year=year, contrast=label)
    for key, v in zip(("estimate", "lower", "upper"), expected):
        near(row[key], v, digits)


def read(name):
    return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))


summary = read("summary")
for name, expected in [("inspections.parquet", 6098957), ("licenses.parquet", 4985210)]:
    check(summary["snapshots"][name]["bytes"] == expected, "Snapshot size")
for record in rows("table_II"):
    h = total("rolling", "hits", model=record["method"])
    near(record["hits_2022_25"], h)
    near(record["precision_2022_25"], h / 3536)
    near(record["recall_2022_25"], h / 7704)
near(one("table_II", method="Smoothed")["AP"], 0.2927, 4)
near(summary["pooled"]["LR_minus_smoothed_AP"]["estimate"], 0.0218, 4)
check(
    summary["day_draws"] == summary["week_draws"] == 10000
    and summary["entity_draws"] == 500,
    "Draw counts",
)
settings = read("settings")
for y, n, f, d, k, m in [
    (2022, 6640, 1811, 247, 778, 10),
    (2023, 7277, 2011, 245, 844, 50),
    (2024, 8590, 1996, 244, 966, 10),
    (2025, 8363, 1886, 245, 948, 50),
]:
    a = one("table_I", year=y)
    for key, v in zip(
        ("visits", "fails", "days", "slots", "last_fit", "selection", "calibration"),
        (n, f, d, k, y - 3, y - 2, y - 1),
    ):
        near(a[key], v)
    cfg = settings[str(y)]
    check(
        cfg["LR"]["settings"] == cfg["29"]["settings"] == cfg["NoExpiry"]["settings"],
        "Matched LR settings",
    )
    check(cfg["Smoothed"]["prior_strength"] == m, "Smoothing strength")
    check(
        cfg["LR"]["validation_AP"] > cfg["LightGBM"]["validation_AP"],
        "Validation selection",
    )
    for r in rows("rolling", year=y):
        near(r["slots"], k)
        near(float(r["hits"]) / k, float(r["precision"]))
for key, v in zip(("visits", "fails", "days", "slots"), (30870, 7704, 981, 3536)):
    near(total("table_I", key), v)
for model, val in {
    "Constant": 883.97,
    "Rule B": 1219.07,
    "Smoothed": 1250.25,
    "13": 1296.33,
    "29": 1349.08,
    "NoExpiry": 1348.0,
    "LR": 1351.0,
    "LightGBM": 1304.50,
}.items():
    near(total("rolling", "hits", model=model), val, 2)
for label, values in {
    "LR - Smoothed": (100.75, 50.33, 152.83),
    "LR - 29": (1.92, -34.84, 38.67),
    "29 - Smoothed": (98.83, 45.91, 151),
    "LR - NoExpiry": (3, -20, 27),
    "LightGBM - LR": (-46.5, -96, 3),
    "LR - 13": (54.67, 9.33, 101.33),
    "LR - 29 at 5%": (14, -17.5, 45.5),
    "LR - 29 at 20%": (-16.50, -60.33, 26.67),
}.items():
    interval(label, values)
interval("LR - Smoothed", (100.75, 44.33, 154.75), "week")
interval("LR - 29", (1.92, -36.42, 39.75), "week")
interval("LR - Rule B", (33.89, 4.23, 64.14), year=2025)
interval("LightGBM - LR", (16, -9, 41), year=2025)
for row in rows("table_II"):
    r = one("rolling", year=2025, model=row["method"])
    for a, b in [
        ("AP", "AP"),
        ("AUC", "AUC"),
        ("daily_hits", "hits"),
        ("daily_precision", "precision"),
    ]:
        near(row[a], float(r[b]))
    if row["Brier"]:
        near(row["Brier"], float(r["Brier"]))
for quota, slots, hits, precision, recall, share, net in [
    (5, 2028, 823, 40.58, 10.68, 26.22, 14),
    (10, 3536, 1351, 38.21, 17.54, 21.64, 1.92),
    (20, 6576, 2323.5, 35.33, 30.16, 15.72, -16.50),
]:
    row = one("table_III", quota=quota)
    near(row["slots"], slots)
    near(row["hits"], hits)
    near(100 * hits / slots, precision, 2)
    near(100 * hits / 7704, recall, 2)
    near(100 * float(row["exchanged"]) / slots, share, 2)
    near(float(row["enter_hits"]) - float(row["exit_hits"]), net, 2)
    near(hits - float(row["without_licenses"]), net, 2)
for key, v in {"moved_days": 621, "better": 152, "worse": 151}.items():
    near(total("changed_days", key, comparison="29 to LR"), v)
for change, value in [("in", 273.42), ("out", 271.50), ("retained", 1077.58)]:
    near(total("changes", "hits", comparison="29 to LR", change=change), value, 2)
for change in ["in", "out"]:
    near(total("changes", "slots", comparison="29 to LR", change=change), 765.17, 2)

after, within = "Recorded term expired", "In recorded term"
for label, n, delta in [
    (after, 1699, 132),
    (within, 22602, -86.58),
    ("Other", 6569, -43.50),
]:
    r = one("table_IV", model="LR", group=label)
    b = one("table_IV", model="29", group=label)
    near(r["n"], n)
    near(float(r["hits"]) - float(b["hits"]), delta, 2)
    for v in (b, r):
        slots, hits, fails = map(float, (v["slots"], v["hits"], v["failures"]))
        for field, rate in [
            ("selection", slots / n),
            ("recall", hits / fails),
            ("precision", hits / slots),
            ("fpr", (slots - hits) / (n - fails)),
        ]:
            near(v[field], rate)
for key, v in [("29", 261), ("NoExpiry", 442), ("LR", 627)]:
    near(total("term_by_year", "slots", model=key, group=after), v)
near(total("license_groups", "selected", model="LR", cutoff="annual"), 837)
for group, n, s, h in [(after, 470, 145, 58), (within, 6182, 561, 202)]:
    r = one("license_groups", model="LR", cutoff="annual", group=group)
    for key, val in [("n", n), ("selected", s), ("hits", h), ("precision", h / s)]:
        near(r[key], val)
for scope, days, counts in [
    ("all", 30, (1671, 409, 35, 150)),
    ("added", 30, (367, 68, 3, 28)),
    ("all", 90, (1568, 607, 35, 212)),
]:
    for key, num in zip(("eligible", "renewed", "same_day", "renewed_hits"), counts):
        near(total("renewals", key, scope=scope, horizon=days), num)
for field, v in [("raw", 0.026), ("calibrated", 0.021)]:
    cal = rows("calibration_LR")
    ece = (
        sum(
            abs(float(r["observed"]) - float(r[field])) * float(r["visits"])
            for r in cal
        )
        / 8363
    )
    near(ece, v, 3)
    near(ece, summary["calibration"]["LR"]["ece"][field])
for metric, values in [
    ("matched_license_AP", (0.0014, -0.0036, 0.0060)),
    ("LightGBM_minus_LR_AP", (0.0069, -0.0034, 0.0164)),
    ("after_minus_within_precision_pp", (4, -5.4, 13.6)),
]:
    stat = summary["pooled"][metric]
    for val, target in zip([stat["estimate"], *stat["ci95"]], values):
        near(val, target, 1 if metric.endswith("pp") else 4)
check(summary["shap_max_probability_error"] < 1e-10, "SHAP reconstruction")
for g, v in [("license_background", 0.071), ("historical_failure_evidence", 0.328)]:
    near(one("shap_2025", group=g)["mean_abs_group_shap"], v, 3)
for name in (
    "fig1_rolling",
    "fig2_precision_recall",
    "fig3_reallocation",
    "marginal_2025",
    "shap_2025",
):
    content = (root / (name + ".pdf")).read_bytes()
    check(content.startswith(b"%PDF-") and b"%%EOF" in content[-100:], name)
print(
    f"PASS. {checks} checks on the four temporal tests, daily lists, annual cutoff, renewals, calibration, attribution and figure files."
)
