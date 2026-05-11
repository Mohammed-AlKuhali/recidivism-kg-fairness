"""Run a Fairlearn audit on the KG-embeddings classifier and on the
COMPAS decile score, broken down by race subgroup.

Why three predictors are compared
---------------------------------
- `kg_pred` : the logistic regression on FastRP embeddings produced by
  src/analysis.py.
- `compas_high_risk` : binary recoding of the published COMPAS decile score
  (decile >= 7 → flagged "high risk"). This is the threshold used in the
  original ProPublica investigation.
- `priors_baseline` : a deliberately naive baseline that flags anyone with
  priors_count >= 4. Included so the reader can see what "trivial" looks like
  alongside the other two.

The Kleinberg / Chouldechova incompatibility (calibration vs equalised
false-positive rates) is a mathematical result, not an opinion. This script
surfaces it on real data rather than pretending the trade-off can be avoided.
"""

from __future__ import annotations

import json
import logging
import sys

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import accuracy_score


MIN_GROUP_SIZE = 30  # subgroups smaller than this give unstable fairness metrics

from .config import COMPAS_CLEAN, RESULTS_DIR


log = logging.getLogger(__name__)


PREDICTIONS_CSV = RESULTS_DIR / "predictions.csv"
AUDIT_CSV = RESULTS_DIR / "fairness_audit.csv"
AUDIT_SUMMARY = RESULTS_DIR / "fairness_summary.json"


def build_predictor_table() -> pd.DataFrame:
    """Join the KG predictions with the full COMPAS table, then add baselines."""
    preds = pd.read_csv(PREDICTIONS_CSV)
    compas = pd.read_csv(COMPAS_CLEAN)
    compas = compas.rename(columns={"id": "defendant_id"})
    # only keep the test-set rows
    joined = preds.merge(
        compas[["defendant_id", "priors_count"]],
        on="defendant_id",
        how="left",
        suffixes=("", "_compas"),
    )
    joined["compas_high_risk"] = (joined["decile_score"] >= 7).astype(int)
    joined["priors_baseline"] = (joined["priors_count"] >= 4).astype(int)
    return joined


def audit_predictor(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: pd.Series,
) -> dict:
    """Compute fairness metrics across all subgroups and a 'robust' version
    that restricts to subgroups with at least MIN_GROUP_SIZE test-set rows.
    Tiny subgroups (e.g., Native American with n=1) produce unstable metrics
    and should not drive the overall summary."""
    mf = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
            "accuracy": accuracy_score,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )
    by_group = mf.by_group.copy()
    by_group["count"] = sensitive.value_counts()
    by_group = by_group.reset_index()

    # All-subgroup metrics
    dp_diff_all = demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)
    eo_diff_all = equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)

    # Robust metrics: restrict to subgroups with enough data
    valid_groups = by_group.loc[by_group["count"] >= MIN_GROUP_SIZE, "race"].tolist()
    mask = sensitive.isin(valid_groups).values
    if mask.sum() > 0:
        dp_diff_robust = demographic_parity_difference(
            y_true[mask], y_pred[mask], sensitive_features=sensitive[mask]
        )
        eo_diff_robust = equalized_odds_difference(
            y_true[mask], y_pred[mask], sensitive_features=sensitive[mask]
        )
    else:
        dp_diff_robust = float("nan")
        eo_diff_robust = float("nan")

    return {
        "predictor": name,
        "by_group": by_group.to_dict(orient="records"),
        "overall": {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "selection_rate_overall": float(selection_rate(y_true, y_pred)),
            "demographic_parity_difference_all": float(dp_diff_all),
            "equalized_odds_difference_all": float(eo_diff_all),
            "demographic_parity_difference_robust": float(dp_diff_robust),
            "equalized_odds_difference_robust": float(eo_diff_robust),
            "robust_groups": valid_groups,
        },
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    df = build_predictor_table()
    sensitive = df["race"]
    y_true = df["two_year_recid"].astype(int).values

    audits = {}
    for col, label in [
        ("kg_pred", "KG embeddings + logistic regression"),
        ("compas_high_risk", "COMPAS decile >= 7"),
        ("priors_baseline", "Priors >= 4 (naive baseline)"),
    ]:
        log.info("Auditing predictor: %s", label)
        audits[col] = audit_predictor(label, y_true, df[col].astype(int).values, sensitive)

    # Flat CSV for human reading
    flat_rows = []
    for col, audit in audits.items():
        for group_row in audit["by_group"]:
            flat_rows.append(
                {
                    "predictor": col,
                    "race": group_row["race"],
                    "count": group_row["count"],
                    "selection_rate": group_row["selection_rate"],
                    "tpr": group_row["tpr"],
                    "fpr": group_row["fpr"],
                    "accuracy": group_row["accuracy"],
                }
            )
    pd.DataFrame(flat_rows).to_csv(AUDIT_CSV, index=False)
    log.info("Wrote per-group audit → %s", AUDIT_CSV)

    # JSON summary with the headline scalars per predictor
    summary = {col: a["overall"] for col, a in audits.items()}
    AUDIT_SUMMARY.write_text(json.dumps(summary, indent=2))
    log.info("Wrote summary scalars → %s", AUDIT_SUMMARY)

    # Print a compact view to stdout. Robust metrics drop sub-30 subgroups.
    print()
    print(f"{'predictor':>18s}  {'acc':>5s}  {'sel':>5s}  {'DP_robust':>9s}  {'EO_robust':>9s}")
    for col, a in audits.items():
        print(
            f"{col:>18s}  "
            f"{a['overall']['accuracy']:.3f}  "
            f"{a['overall']['selection_rate_overall']:.3f}  "
            f"{a['overall']['demographic_parity_difference_robust']:>9.3f}  "
            f"{a['overall']['equalized_odds_difference_robust']:>9.3f}"
        )
    print(f"(robust subgroups: {audits['kg_pred']['overall']['robust_groups']})")


if __name__ == "__main__":
    sys.exit(main())
