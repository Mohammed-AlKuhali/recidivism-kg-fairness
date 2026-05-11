"""Plot the fairness audit results into results/."""

from __future__ import annotations

import logging
import sys

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import pandas as pd

from .config import RESULTS_DIR


log = logging.getLogger(__name__)


AUDIT_CSV = RESULTS_DIR / "fairness_audit.csv"
FPR_PLOT = RESULTS_DIR / "fpr_by_race.png"
SELECTION_PLOT = RESULTS_DIR / "selection_rate_by_race.png"


def grouped_bar(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    ylabel: str,
    out_path,
) -> None:
    pivot = df.pivot(index="race", columns="predictor", values=value_col)
    ax = pivot.plot(
        kind="bar",
        figsize=(10, 6),
        edgecolor="black",
        linewidth=0.5,
    )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Race subgroup (COMPAS labels)")
    ax.legend(title="Predictor", loc="upper right")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info("Wrote %s", out_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = pd.read_csv(AUDIT_CSV)
    grouped_bar(
        df,
        "fpr",
        "False-positive rate by race subgroup",
        "False-positive rate",
        FPR_PLOT,
    )
    grouped_bar(
        df,
        "selection_rate",
        "Selection rate by race subgroup",
        "Selection rate (P(prediction = 1))",
        SELECTION_PLOT,
    )


if __name__ == "__main__":
    sys.exit(main())
