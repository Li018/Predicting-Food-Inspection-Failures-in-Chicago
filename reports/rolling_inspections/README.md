# Chicago routine food inspections under daily capacity constraints

Four rolling tests cover 30,870 visits on 981 inspection days from 2022 through 2025. Each daily list has room for 10% of scheduled visits, rounded up. A tie at the cutoff shares the remaining slots evenly, so the expected number of failures can be fractional.

| Ranking | Expected failures in 3,536 slots | Precision | Recall |
| --- | ---: | ---: | ---: |
| Smoothed historical rate | 1,250.25 | 35.36% | 16.23% |
| Logistic regression with 29 inspection fields | 1,349.08 | 38.15% | 17.51% |
| Logistic regression with all 39 fields | 1,351.00 | 38.21% | 17.54% |
| LightGBM | 1,304.50 | 36.89% | 16.93% |

Adding license fields changes 21.6% of slots. Incoming visits fail at 35.73% and displaced visits at 35.48%, for a net difference of 1.92 expected failures. The 95% paired interval spans −34.84 to 38.67. Later renewals cover the inspection date for 409 of the 1,671 visits after term end with complete 30-day follow-up. Of 68 newly prioritized visits with such renewals, 28 failed inspection.

## Reproduce the analysis

Use a full Git clone so the script can retrieve the original data projections from repository history. The following commands start in the repository root. They were tested on Linux with Python 3.12 and OpenMP.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r reports/rolling_inspections/requirements.txt
python reports/rolling_inspections/replicate.py --repo . --out .local/rolling_rerun
python reports/rolling_inspections/verify.py .local/rolling_rerun
python reports/rolling_inspections/render_tables.py .local/rolling_rerun
```

The last command converts the unrounded CSV values into the four LaTeX table bodies used by the paper. Choose a new or empty output directory for the analysis. The program checks SHA-256 digests against the snapshot manifest before rebuilding historical features. The optional argument `--cache .local/features.parquet` accepts the verified study feature cache. The renewal audit reads the original license transactions on both paths. The default run rebuilds the features from the two source projections.

To check the published aggregates offline, run `python reports/rolling_inspections/verify.py` from the repository root. This command uses only the Python standard library. The checks cover the sample sizes, daily capacity, paired intervals, slot changes, calibration, renewal outcomes and the presence of the figures.

## Tables and figures

| Paper item | Data and vector figures |
| --- | --- |
| Table I. Test windows | [Counts and years](results/table_I.csv) |
| Table II. Four-year daily results and 2025 model diagnostics | [Model comparison](results/table_II.csv) |
| Table III. Quotas and exchanges | [Quota comparison](results/table_III.csv) |
| Table IV. Recorded license terms | [Group comparison](results/table_IV.csv) |
| Fig. 1. Annual paired contrasts | [Plot](results/fig1_rolling.pdf) · [Intervals](results/contrasts.csv) |
| Fig. 2. Final-year precision and recall | [Plot](results/fig2_precision_recall.pdf) · [Average precision](results/table_II.csv) |
| Fig. 3. Net change in priority failures | [Plot](results/fig3_reallocation.pdf) · [Flows](results/changes.csv) |
| Renewal audit | [Results for 7, 30 and 90 days](results/renewals.csv) |

The fields ending in `_2022_25` in Table II aggregate counts over all four tests. Other columns in that file refer to the 2025 test. Rates in the CSV files are proportions. The additional 2025 annual-cutoff results are supplementary diagnostics. The main comparisons use daily lists throughout.

## Methods and file guide

- For test year Y, fitting spans 2019 through Y minus 3. Selection and calibration each use one subsequent calendar year. The final year supplies the held-out scores. The main benchmark shrinks the historical failure rate toward the training prevalence. Its weight is selected by validation average precision. See [settings](results/settings.json) and [yearly results](results/rolling.csv).
- Model 13 uses prior outcomes. Model 27 adds timing and exposure. Model 29 also includes prior facility type and risk. Full LR adds ten license fields to model 29. NoExpiry removes only term status and days to expiration from full LR. The separate model 37 adds all license fields to model 27.
- Both members of a comparison use identical rosters. The positive and negative parts of the difference in selection probability give incoming and outgoing weights. For the 29-to-LR comparison, 152 days gained failures, 151 lost failures and 318 changed lists without changing yield. The same column in [daily counts](results/changed_days.csv) also includes days on which the lists were identical.
- Each of 10,000 paired bootstrap draws resamples days within each year and sums differences across years. A second run uses calendar weeks. The 2025 average precision intervals use 500 paired establishment draws. Models remain fixed throughout. The seed is 20261119. See [inference and calibration](results/summary.json).
- [License contributions](results/license_shap.csv) are signed linear SHAP values on the calibrated log-odds scale. [Group magnitudes](results/shap_2025.csv) distinguish summing signed contributions before taking absolute values from adding separate magnitudes.
- For the audit, renewals must match on license number and normalized address and cover the inspection date. Each visit counts once at the earliest qualifying issue date. Windows include day zero and require complete follow-up through December 31, 2025. The added scope uses the positive change in selection weight for visits after term end. Renewal records issued on or after the visit enter only this retrospective analysis for that visit.
