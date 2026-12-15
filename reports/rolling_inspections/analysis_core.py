"""Model fitting, historical features, 2025 diagnostics and supplementary figures.

Run with the study repository and the checksum-verified source snapshots. See README.md.
No record-level information, identifiers, models or feature caches are written to output.
"""

from __future__ import annotations


import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score as ap,
    roc_auc_score,
    precision_recall_curve,
)


AFTER, WITHIN = "Recorded term expired", "In recorded term"
LR, GB, RULE = "LR", "LightGBM", "Rule B"
PARAMS = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "pyarrow",
    "lightgbm",
    "matplotlib",
    "joblib",
    "threadpoolctl",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def historical_snapshot(repo, name):
    """Locate a deleted projection in local Git history and match its manifest digest."""
    path = "data/snapshots/" + name
    git = ["git", "-C", str(repo)]
    expected = json.loads((repo / "data/snapshots/manifest.json").read_text())["files"][
        name
    ]["sha256"]
    versions = subprocess.check_output(
        git + ["log", "--format=%H", "--diff-filter=AM", "--", path], text=True
    )
    for version in versions.splitlines():
        data = subprocess.check_output(git + ["show", f"{version}:{path}"])
        if hashlib.sha256(data).hexdigest() == expected:
            return data
    raise ValueError(f"Missing {name}. Use a full clone of the repository.")


def source(repo, cfg, cache):
    from chicago_food.data import load_inspections, load_licenses
    from chicago_food.features import build_features

    snap = repo / "data/snapshots"
    manifest = json.loads((snap / "manifest.json").read_text())
    if cache:
        expected = json.loads(
            (repo / "reports/metrics/heuristic_baselines.json").read_text()
        )
        check(
            sha(cache) == expected["input_sha256"][".local/features.parquet"],
            "Feature checksum differs. Omit --cache to rebuild from source.",
        )
        return pd.read_parquet(cache)
    with tempfile.TemporaryDirectory() as folder:
        files = {}
        for name in ["inspections.parquet", "licenses.parquet"]:
            path = snap / name
            if not path.is_file():
                content = historical_snapshot(repo, name)
                path = Path(folder) / name
                path.write_bytes(content)
            check(
                sha(path) == manifest["files"][name]["sha256"],
                f"Wrong snapshot: {name}",
            )
            files[name] = path
        print("Both snapshot checksums verified. Building histories...", flush=True)
        x, _ = build_features(
            load_inspections(files["inspections.parquet"]),
            load_licenses(files["licenses.parquet"]),
            lag_days=cfg["observation_lag_days"],
            start_date=cfg["train_start"],
            end_date=cfg["test_end"],
        )
        return x


def fit_all(splits, cfg, extra=False):
    from chicago_food.ablation import ABLATION_STAGES, stage_features
    from chicago_food.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES
    from chicago_food.models import (
        make_pipeline,
        fit_pipeline,
        LOGISTIC_CANDIDATES,
        LIGHTGBM_CANDIDATES,
        MonotoneSigmoidCalibrator,
    )

    train, val, cal, test = [
        splits[k] for k in ("train", "validation", "calibration", "test")
    ]
    stages = [
        (str(len(n) + len(c)), n, c)
        for _, _, groups in ABLATION_STAGES
        for n, c in [stage_features(groups)]
    ]
    if extra:
        num, cat = stage_features(
            ("historical_failure_evidence", "inspection_exposure_time", "facility_risk")
        )
        stages.append(("29", num, cat))
        # Leave all other license fields in place to test the two explicit expiry fields.
        stages.append(
            (
                "NoExpiry",
                [k for k in NUMERIC_FEATURES if k != "days_to_license_term_end"],
                [k for k in CATEGORICAL_FEATURES if k != "license_term_status"],
            )
        )
    stages.extend([(k, NUMERIC_FEATURES, CATEGORICAL_FEATURES) for k in (LR, GB)])
    scores, raw, selected = {}, {}, {}
    for key, num, cat in stages:
        cols = num + cat
        family = "lightgbm" if key == GB else "logistic_regression"
        grid = LIGHTGBM_CANDIDATES if key == GB else LOGISTIC_CANDIDATES
        best = -np.inf
        for params in grid:
            p = make_pipeline(
                family,
                num,
                cat,
                seed=cfg["random_seed"],
                n_jobs=cfg["n_jobs"],
                parameters=params,
            )
            fit_pipeline(p, family, train[cols], train.target, num, cat)
            v = ap(val.target, p.predict_proba(val[cols])[:, 1])
            if v > best:
                best, model, chosen = v, p, params
        adjust = MonotoneSigmoidCalibrator().fit(
            model.predict_proba(cal[cols])[:, 1], cal.target
        )
        raw[key] = model.predict_proba(test[cols])[:, 1]
        scores[key] = adjust.predict(raw[key])
        selected[key] = dict(
            fields=len(cols),
            validation_AP=best,
            settings=chosen,
            slope=adjust.slope_,
            intercept=adjust.intercept_,
        )
        if key == LR:
            primary = model, adjust, num, cat
        print(
            f"{key}: validation AP {best:.6f}, test AP {ap(test.target, scores[key]):.6f}",
            flush=True,
        )
    return scores, raw, selected, primary


def explain(primary, train, test, scores):
    """Analytic interventional linear SHAP around training means on calibrated logits."""
    from chicago_food.feature_groups import FEATURE_GROUPS
    from chicago_food.audit import grouped_shap

    model, adjust, num, cat = primary
    prep, logreg = model.named_steps["preprocess"], model.named_steps["model"]

    def dense(x):
        a = prep.transform(x)
        return a.toarray() if hasattr(a, "toarray") else np.asarray(a)

    mean = dense(train).mean(axis=0)
    beta = logreg.coef_[0] * adjust.slope_
    base = logreg.intercept_[0] * adjust.slope_ + adjust.intercept_ + mean @ beta
    phi = pd.DataFrame(0.0, index=test.index, columns=num + cat)
    encoded = (dense(test) - mean) * beta
    for i, name in enumerate(prep.get_feature_names_out()):
        part, label = name.split("__", 1)
        if part == "num":
            field = label.removeprefix("missingindicator_")
        else:
            field = max((f for f in cat if label.startswith(f + "_")), key=len)
        phi[field] += encoded[:, i]
    error = np.max(np.abs(expit(base + phi.sum(axis=1).to_numpy()) - scores))
    check(error < 1e-9, "SHAP reconstruction failed")
    grouped, summary, _ = grouped_shap(phi, list(phi), FEATURE_GROUPS)
    detail = pd.DataFrame(
        {
            "license_fields": grouped[
                :, list(FEATURE_GROUPS).index("license_background")
            ],
            "term_status": phi.license_term_status,
        }
    )
    return summary, detail.groupby(test.license_term_status).mean(), float(error)


def top(s):
    from chicago_food.metrics import capacity_weights

    return capacity_weights(s, (len(s) + 9) // 10)


def daily_weights(dates, scores, pct=10):
    from chicago_food.metrics import capacity_weights

    w = np.zeros(len(scores))
    for ix in dates.groupby(dates, sort=True).indices.values():
        w[ix] = capacity_weights(scores[ix], (pct * len(ix) + 99) // 100)
    return w


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def bootstrap_entities(test, y, scores, cfg):
    """Re-rank the resampled visits at the pooled cutoff on every draw."""
    code, ids = pd.factorize(test.entity_id, sort=True)
    after = test.license_term_status.eq(AFTER).to_numpy()
    within = test.license_term_status.eq(WITHIN).to_numpy()
    index = np.arange(len(y))

    def stats(ix):
        labels = y[ix]
        w = top(scores[LR][ix])

        def prec(mask):
            q = w * mask[ix]
            return q @ labels / q.sum()

        def avg(key):
            return ap(labels, scores[key][ix])

        a = avg(LR)
        return dict(
            annual_precision=w @ labels / w.sum(),
            LR_AP=a,
            LightGBM_minus_LR_AP=avg(GB) - a,
            license_increment_AP=avg("37") - avg("27"),
            LR_minus_smoothed_AP=a - avg("Smoothed"),
            matched_license_AP=avg(LR) - avg("29"),
            after_minus_within_precision_pp=100 * (prec(after) - prec(within)),
        )

    point = stats(index)
    rng = np.random.default_rng(cfg["random_seed"])
    draws = []
    for _ in range(cfg["bootstrap_replicates"]):
        m = np.bincount(rng.integers(0, len(ids), size=len(ids)), minlength=len(ids))
        draws.append(stats(np.repeat(index, m[code])))
    return {
        k: dict(estimate=v, ci95=interval([r[k] for r in draws]))
        for k, v in point.items()
    }


def buckets(y, raw, calibrated):
    b = pd.qcut(raw, 10, labels=False, duplicates="drop")
    t = pd.DataFrame(dict(observed=y, raw=raw, calibrated=calibrated))
    q = t.groupby(b).mean()
    q["visits"] = t.groupby(b).size()
    q.index = q.index + 1
    return q, {
        k: np.average(abs(q[k] - q.observed), weights=q.visits)
        for k in ("raw", "calibrated")
    }


def license_audit(test, y, scores, daily):
    rows = []
    for name in ("27", "29", "37", LR):
        for kind, w in [("annual", top(scores[name])), ("daily", daily[name])]:
            for group, ix in test.groupby("license_term_status").indices.items():
                n, pos, k, hit = len(ix), y[ix].sum(), w[ix].sum(), w[ix] @ y[ix]
                rows.append(
                    dict(
                        model=name,
                        cutoff=kind,
                        group=group,
                        n=n,
                        failures=pos,
                        selected=k,
                        hits=hit,
                        prevalence=pos / n,
                        selection_rate=k / n,
                        precision=hit / k if k else None,
                        recall=hit / pos if pos else None,
                    )
                )
    return pd.DataFrame(rows)


def tables(splits, scores, daily, out):
    test = splits["test"]
    y = test.target.to_numpy()
    stage = [
        dict(
            stage=k,
            first_year=v.inspection_date.dt.year.min(),
            last_year=v.inspection_date.dt.year.max(),
            visits=len(v),
            failures=v.target.sum(),
            failure_rate=v.target.mean(),
        )
        for k, v in splits.items()
    ]
    pd.DataFrame(stage).to_csv(out / "split_2025.csv", index=False)
    rows = []
    for name in ("Constant", "Rule A", RULE, "Rule C", "Smoothed", "29", LR, GB):
        s = scores[name]
        w = top(s)
        rows.append(
            dict(
                method=name,
                AP=ap(y, s),
                AUC=roc_auc_score(y, s),
                Brier=None
                if name.startswith("Rule") or name == "Smoothed"
                else np.mean((s - y) ** 2),
                annual_precision=w @ y / w.sum(),
                daily_hits=daily[name] @ y,
                daily_precision=daily[name] @ y / daily[name].sum(),
            )
        )
    pd.DataFrame(rows).to_csv(out / "table_II.csv", index=False)
    series = pd.DataFrame(
        [
            dict(fields=n, AP=ap(y, scores[k]), Brier=np.mean((scores[k] - y) ** 2))
            for n, k in [(13, "13"), (27, "27"), (37, "37"), (39, LR)]
        ]
    )
    series["delta_AP"] = series.AP.diff()
    series.to_csv(out / "nested_2025.csv", index=False)
    w = top(scores[LR])
    rows = []
    for selected in (True, False):
        for fail in (1, 0):
            weights = (w if selected else 1 - w) * (y == fail)
            row = dict(priority=selected, failure=fail, visits=weights.sum())
            for col in [
                "prior_fail_days",
                "days_since_last_inspection",
                "observed_history_years",
                "license_history_available",
            ]:
                a = test[col].to_numpy()
                ix = np.isfinite(a)
                row[col] = np.average(a[ix], weights=weights[ix])
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "profile_2025.csv", index=False)


def plots(test, scores, shap, out):
    y, d = test.target.to_numpy(), test.inspection_date
    blue, orange, grey, light = "#12577e", "#bd5009", "#495364", "#b5d5e7"
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#505861",
            "axes.axisbelow": True,
            "grid.color": "#d6dee6",
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "path.simplify": False,
        }
    )

    def save(fig, name):
        fig.savefig(
            out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None}
        )
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 1.76))
    fig.subplots_adjust(left=0.145, right=0.985, top=0.75, bottom=0.233)
    rows = []
    prev, baseline = np.zeros(len(y)), np.zeros(len(y))
    for pct in (5, 10, 20):
        rank = daily_weights(d, scores[LR], pct)
        rand = daily_weights(d, scores["Constant"], pct)
        w = rank - prev
        rows.append(
            dict(
                quota_percent=pct,
                new_slots=w.sum(),
                new_hits=w @ y,
                precision=w @ y / w.sum(),
                random_precision=(rand - baseline) @ y / w.sum(),
            )
        )
        prev, baseline = rank, rand
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "marginal_2025.csv", index=False)
    x = np.arange(len(rows))
    b = ax.bar(x, frame.precision, 0.64, color=blue, label="LR")
    for color, lw in [("white", 3.7), (orange, 1.9)]:
        h = ax.hlines(frame.random_precision, x - 0.40, x + 0.40, color=color, lw=lw)
    for i, p in enumerate(frame.precision):
        ax.text(
            i,
            p + 0.012,
            f"{p:.2%}",
            ha="center",
            va="bottom",
            color="#192d3c",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.2),
        )
    ax.set(ylim=(0, 0.44), yticks=np.arange(0, 0.41, 0.1))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="y")
    ax.set_xticks(
        x,
        [
            f"{t}\n{r.new_hits:.0f} / {r.new_slots:.0f}"
            for t, r in zip(["First 5%", "5% to 10%", "10% to 20%"], frame.itertuples())
        ],
    )
    fig.legend(
        [b, h],
        ["LR", "Same-day random"],
        frameon=False,
        ncol=2,
        loc="upper center",
        handlelength=1.5,
        handletextpad=0.6,
    )
    save(fig, "marginal_2025")
    fig, ax = plt.subplots(figsize=(3.5, 1.92))
    fig.subplots_adjust(left=0.195, right=0.940, top=0.95, bottom=0.245)
    for k, c, style in [(LR, blue, "-"), (GB, orange, "--"), ("Smoothed", grey, "-.")]:
        pr, rc, _ = precision_recall_curve(y, scores[k])
        ax.step(
            rc,
            pr,
            where="post",
            color=c,
            ls=style,
            lw=1.05,
            label=f"{'Smoothed rate' if k == 'Smoothed' else k}   AP {ap(y, scores[k]):.4f}",
        )
    ax.axhline(
        y.mean(),
        color="#354355",
        ls=":",
        lw=1.15,
        label=f"Failure rate  {y.mean():.2%}",
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="Recall",
        ylabel="Precision",
        xticks=np.linspace(0, 1, 6),
        yticks=np.linspace(0, 1, 6),
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid()
    ax.legend(
        framealpha=1,
        edgecolor="none",
        loc="upper right",
        borderaxespad=0.05,
        fontsize=7.5,
        handlelength=2.5,
        labelspacing=0.23,
    )
    save(fig, "fig2_precision_recall")
    fig, ax = plt.subplots(figsize=(3.5, 1.995))
    fig.subplots_adjust(left=0.33, right=0.99, top=0.80, bottom=0.225)
    for shift, field, color, label in [
        (-0.195, "sum_feature_mean_abs_shap", light, "Separate fields"),
        (0.195, "mean_abs_group_shap", blue, "Net group"),
    ]:
        y_pos = np.arange(4) + shift
        ax.barh(y_pos, shap[field], 0.36, color=color, label=label)
        for j, v in zip(y_pos, shap[field]):
            ax.text(
                v + 0.012, j, f"{v:.3f}", va="center", fontsize=7.4, color="#192d3c"
            )
    ax.set_yticks(
        np.arange(4),
        [
            "Past outcomes",
            "Exposure\nand timing",
            "Facility type\nand risk",
            "Licenses",
        ],
    )
    ax.set(
        xlim=(0, 1.18),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        xlabel="Absolute contribution (log-odds)",
    )
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    fig.legend(
        ncol=2, frameon=False, loc="upper center", handlelength=1.5, handletextpad=0.5
    )
    save(fig, "shap_2025")
