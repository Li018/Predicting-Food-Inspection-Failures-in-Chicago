"""Expanding-window tests and a matched ablation for the Chicago study."""

from pathlib import Path
import json
import sys
import subprocess
import argparse
from importlib.metadata import version
from analysis_core import (
    historical_snapshot,
    PARAMS,
    explain,
    buckets,
    bootstrap_entities,
    license_audit,
    tables,
    plots,
)
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from analysis_core import (
    fit_all,
    source,
    LR,
    GB,
    RULE,
    AFTER,
    WITHIN,
    daily_weights,
    ap,
    check,
)


def rolling_fits(frame, cfg):
    from chicago_food.models import temporal_splits
    from chicago_food.heuristics import rule_scores

    for year in range(2022, 2026):
        windows = dict(cfg)
        for split, val in [
            ("train", year - 3),
            ("validation", year - 2),
            ("calibration", year - 1),
            ("test", year),
        ]:
            windows[split + "_end"] = f"{val}-12-31"
            if split != "train":
                windows[split + "_start"] = f"{val}-01-01"
        print("Forecast year", year, flush=True)
        s = temporal_splits(frame, windows)
        with threadpool_limits(limits=cfg["n_jobs"]):
            scores, raw, selected, primary = fit_all(s, windows, extra=True)
        test = s["test"]
        rules = rule_scores(test)
        scores.update(
            {
                "Rule A": rules["prior_last_fail"],
                RULE: rules["prior_fail_rate"],
                "Rule C": rules["prior_failed_days"],
                "Constant": np.full(len(test), s["calibration"].target.mean()),
            }
        )
        base = s["train"].target.mean()

        def shrink(t, m):
            return (t.prior_fail_days.to_numpy() + base * m) / (
                t.prior_scored_days.to_numpy() + m
            )

        grid = [1, 5, 10, 20, 50]
        v = s["validation"]
        weight = max(grid, key=lambda m: ap(v.target, shrink(v, m)))
        scores["Smoothed"] = shrink(test, weight)
        selected["Smoothed"] = dict(
            training_rate=base,
            prior_strength=weight,
            validation_AP=ap(v.target, shrink(v, weight)),
        )
        yield year, s, scores, raw, selected, primary


def load_renewals(repo):
    from chicago_food.data import load_licenses
    from analysis_core import sha
    from tempfile import TemporaryDirectory

    snap = repo / "data/snapshots"
    with TemporaryDirectory() as temp:
        path = snap / "licenses.parquet"
        if not path.is_file():
            path = Path(temp) / "licenses.parquet"
            path.write_bytes(historical_snapshot(repo, "licenses.parquet"))
        expected = json.loads((snap / "manifest.json").read_text())["files"][
            "licenses.parquet"
        ]["sha256"]
        check(sha(path) == expected, "Wrong license snapshot")
        records = load_licenses(path)
    records = records[
        (records.application_type == "RENEW") & records.address_key.ne("")
    ].copy()
    records["entity_id"] = (
        "license:" + records.license_number + "|" + records.address_key
    )
    return records[
        ["entity_id", "date_issued", "license_start_date", "expiration_date"]
    ]


def audit_renewals(test, transactions):
    """Retrospective audit only. Day zero is the inspection day, after the feature cutoff."""
    after = test.loc[
        test.license_term_status.eq(AFTER),
        ["inspection_id", "entity_id", "inspection_date"],
    ]
    m = after.merge(transactions, on="entity_id", how="inner")
    m = m.loc[
        (m.date_issued >= m.inspection_date)
        & (m.license_start_date <= m.inspection_date)
        & (m.expiration_date >= m.inspection_date)
    ].copy()
    m["delay"] = (m.date_issued - m.inspection_date).dt.days
    lookup = m.groupby("inspection_id").delay.min()
    return test.inspection_id.map(lookup)


def groups(test, w):
    y = test.target.to_numpy()
    for name, ix in test.groupby("license_term_status").indices.items():
        n = len(ix)
        failures = int(y[ix].sum())
        slots = w[ix].sum()
        hits = w[ix] @ y[ix]
        yield dict(
            group=name,
            n=n,
            failures=failures,
            slots=slots,
            hits=hits,
            selection=slots / n,
            recall=hits / failures if failures else None,
            precision=hits / slots if slots else None,
            fpr=(slots - hits) / (n - failures) if n > failures else None,
        )


def bootstrap(year_days, seed, reps=10000):
    """Year-stratified paired bootstrap. One item is a full active day or an active calendar week."""
    rng = np.random.default_rng(seed)
    output = []
    for unit in ("day", "week"):
        totals = 0
        point = 0
        for year, daily in year_days.items():
            f = (
                daily
                if unit == "day"
                else daily.groupby(daily.index.to_period("W-SUN")).sum()
            )
            x = f.to_numpy()
            draws = np.empty((reps, x.shape[1]))
            for start in range(0, reps, 250):
                idx = rng.integers(0, len(x), size=(min(250, reps - start), len(x)))
                draws[start : start + len(idx)] = x[idx].sum(axis=1)
            point += x.sum(axis=0)
            totals += draws
            for key, est, lo, hi in zip(
                f.columns, x.sum(axis=0), *np.quantile(draws, [0.025, 0.975], axis=0)
            ):
                output.append([unit, str(year), key, est, lo, hi])
        for key, est, lo, hi in zip(
            f.columns, point, *np.quantile(totals, [0.025, 0.975], axis=0)
        ):
            output.append([unit, "All", key, est, lo, hi])
    return pd.DataFrame(
        output, columns=["unit", "year", "contrast", "estimate", "lower", "upper"]
    )


def evaluate_rolling(folds, renewals, seed, dest):
    from sklearn.metrics import roc_auc_score

    out, flow, sub, follow, days, tuning, chg = [], [], [], [], {}, {}, []
    budgets = []
    for year, s, scores, raw, selected, primary in folds:
        tuning[year] = selected
        test = s["test"]
        y = test.target.to_numpy()
        date = test.inspection_date
        w = {k: daily_weights(date, z) for k, z in scores.items()}
        kw = int(round(w[LR].sum()))
        check(all(np.isclose(v.sum(), kw) for v in w.values()), "Inconsistent capacity")
        for k, z in scores.items():
            out.append(
                dict(
                    year=year,
                    model=k,
                    train_n=len(s["train"]),
                    visits=len(y),
                    fails=int(y.sum()),
                    days=date.nunique(),
                    slots=kw,
                    hits=w[k] @ y,
                    precision=w[k] @ y / kw,
                    recall=w[k] @ y / y.sum(),
                    AP=ap(y, z),
                    AUC=roc_auc_score(y, z),
                    Brier=np.mean((y - z) ** 2)
                    if k in raw or k == "Constant"
                    else None,
                )
            )
            if k in ("27", "29", "37", "NoExpiry", LR):
                sub.extend(dict(year=year, model=k, **r) for r in groups(test, w[k]))
        deltas = {
            f"{a} - {b}": (w[a] - w[b]) * y
            for a, b in [
                (LR, RULE),
                (LR, "Smoothed"),
                (LR, "29"),
                ("29", "Smoothed"),
                (GB, LR),
                ("37", "27"),
                (LR, "13"),
                (LR, "NoExpiry"),
                ("NoExpiry", "29"),
            ]
        }
        days[year] = pd.DataFrame(deltas).groupby(date, sort=True).sum()
        for b in (5, 10, 20):
            wb = {
                k: daily_weights(date, scores[k], b)
                for k in [LR, "29", "Smoothed", RULE]
            }
            sums = [v.sum() for v in wb.values()]
            check(np.allclose(sums, sums[0]), "Budget mismatch")
            slots = wb[LR].sum()
            diff = wb[LR] - wb["29"]
            gain = np.maximum(diff, 0)
            loss = np.maximum(-diff, 0)
            check(
                np.isclose(gain.sum(), loss.sum()),
                "Lost and added weight do not balance",
            )
            budgets.append(
                dict(
                    year=year,
                    quota=b,
                    slots=round(slots),
                    failures=int(y.sum()),
                    hits=wb[LR] @ y,
                    without_licenses=wb["29"] @ y,
                    smoothed=wb["Smoothed"] @ y,
                    raw_rule=wb[RULE] @ y,
                    exchanged=gain.sum(),
                    enter_hits=gain @ y,
                    exit_hits=loss @ y,
                )
            )
            if b != 10:
                for k in ["29", "Smoothed"]:
                    days[year][f"LR - {k} at {b}%"] = (
                        pd.Series((wb[LR] - wb[k]) * y).groupby(date).sum()
                    )
        after = test.license_term_status.eq(AFTER).to_numpy()
        within = test.license_term_status.eq(WITHIN).to_numpy()
        for a, b in [("29", LR), ("27", "37"), ("NoExpiry", LR), ("29", "NoExpiry")]:
            diff = w[b] - w[a]
            for label, v in [
                ("retained", np.minimum(w[b], w[a])),
                ("in", np.maximum(diff, 0)),
                ("out", np.maximum(-diff, 0)),
            ]:
                flow.append(
                    dict(
                        year=year,
                        comparison=f"{a} to {b}",
                        change=label,
                        slots=v.sum(),
                        hits=v @ y,
                        after_slots=v[after].sum(),
                        after_hits=v[after] @ y[after],
                        within_slots=v[within].sum(),
                        within_hits=v[within] @ y[within],
                    )
                )
            net = pd.Series(diff * y).groupby(date).sum()
            chg.append(
                dict(
                    year=year,
                    comparison=f"{a} to {b}",
                    moved_days=int(
                        (pd.Series(abs(diff)).groupby(date).sum() > 1e-8).sum()
                    ),
                    better=int((net > 1e-8).sum()),
                    worse=int((net < -1e-8).sum()),
                    same=int((abs(net) <= 1e-8).sum()),
                )
            )
        delay = audit_renewals(test, renewals)
        for h in [7, 30, 90]:
            eligible = (
                after
                & (date <= pd.Timestamp("2025-12-31") - pd.Timedelta(days=h)).to_numpy()
            )
            match = eligible & delay.between(0, h).to_numpy()
            for key, v in [
                ("all", np.ones(len(y))),
                ("full", w[LR]),
                ("no_license", w["29"]),
                ("added", np.maximum(w[LR] - w["29"], 0)),
            ]:
                follow.append(
                    dict(
                        year=year,
                        horizon=h,
                        scope=key,
                        eligible=v[eligible].sum(),
                        renewed=v[match].sum(),
                        same_day=v[eligible & delay.eq(0).to_numpy()].sum(),
                        eligible_hits=v[eligible] @ y[eligible],
                        renewed_hits=v[match] @ y[match],
                    )
                )
    ci = bootstrap(days, seed)
    for name, rows in [
        ("budgets", budgets),
        ("rolling", out),
        ("changes", flow),
        ("term_by_year", sub),
        ("renewals", follow),
        ("changed_days", chg),
        ("contrasts", ci),
    ]:
        pd.DataFrame(rows).to_csv(dest / (name + ".csv"), index=False)
    (dest / "settings.json").write_text(
        json.dumps(tuning, indent=2, allow_nan=False) + "\n"
    )
    return year, s, scores, raw, selected, primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, required=True, help="Full clone of the study repository"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("rerun"), help="New output directory"
    )
    parser.add_argument(
        "--cache", type=Path, help="Optional SHA-256 verified study features"
    )
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    check(not out.exists() or not any(out.iterdir()), "Use an empty output directory.")
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "diff",
            "--exit-code",
            "--quiet",
            "HEAD",
            "--",
            "src",
            "config",
            "data/snapshots/manifest.json",
        ],
        check=True,
    )
    sys.path.insert(0, str(repo / "src"))

    cfg = json.loads((repo / "config/topic1.json").read_text())
    frame = source(repo, cfg, args.cache)
    out.mkdir(parents=True, exist_ok=True)
    folds = rolling_fits(frame, cfg)
    year, splits, scores, raw, selected, primary = evaluate_rolling(
        folds, load_renewals(repo), cfg["random_seed"], out
    )
    check(year == 2025, "Final fold must be 2025")
    test = splits["test"]
    dates, y = test.inspection_date, test.target.to_numpy()
    check(
        (len(test), y.sum(), dates.nunique(), test.entity_id.nunique())
        == (8363, 1886, 245, 8028),
        "The study cohort differs from the 2025 holdout.",
    )
    with threadpool_limits(limits=cfg["n_jobs"]):
        group, detail, error = explain(primary, splits["train"], test, scores[LR])
    daily = {key: daily_weights(dates, s) for key, s in scores.items()}
    check(
        all(abs(w.sum() - 948) < 1e-7 for w in daily.values()),
        "Unexpected daily capacity",
    )
    sub = license_audit(test, y, scores, daily)
    intervals = pd.read_csv(out / "contrasts.csv")
    day_2025 = intervals[(intervals.unit == "day") & (intervals.year == "2025")]
    summary = dict(
        snapshots=json.loads((repo / "data/snapshots/manifest.json").read_text())[
            "files"
        ],
        packages={k: version(k) for k in PARAMS},
        selected=selected,
        test_visits=len(y),
        establishments=int(test.entity_id.nunique()),
        days=int(dates.nunique()),
        seed=cfg["random_seed"],
        entity_draws=cfg["bootstrap_replicates"],
        day_draws=10000,
        week_draws=10000,
        shap_max_probability_error=error,
        daily={
            r.contrast: dict(estimate=r.estimate, ci95=[r.lower, r.upper])
            for r in day_2025.itertuples()
        },
        pooled=bootstrap_entities(test, y, scores, cfg),
        calibration={},
    )
    out.mkdir(parents=True, exist_ok=True)
    for k in [LR, GB]:
        bins, ece = buckets(y, raw[k], scores[k])
        bins.to_csv(out / f"calibration_{k}.csv", index_label="decile")
        summary["calibration"][k] = dict(
            ece=ece,
            raw_Brier=np.mean((y - raw[k]) ** 2),
            calibrated_Brier=np.mean((y - scores[k]) ** 2),
            raw_mean=raw[k].mean(),
            calibrated_mean=scores[k].mean(),
        )
    tables(splits, scores, daily, out)
    plots(test, scores, group, out)
    group.to_csv(out / "shap_2025.csv", index=False)
    detail.to_csv(out / "license_shap.csv")
    sub.to_csv(out / "license_groups.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    from graphics import export

    export(out)
    print(json.dumps({k: summary[k] for k in ["daily", "pooled"]}, indent=2))
    print("Saved aggregate tables, intervals and figures to", out)


if __name__ == "__main__":
    main()
