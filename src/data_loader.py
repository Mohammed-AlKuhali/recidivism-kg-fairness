"""Download and clean the ProPublica COMPAS dataset.

The cleaning rules follow ProPublica's own published methodology so that the
sample population matches the one used in the original "Machine Bias"
investigation. See:
https://github.com/propublica/compas-analysis/blob/master/Compas%20Analysis.ipynb
"""

from __future__ import annotations

import logging
import sys

import pandas as pd
import requests

from .config import COMPAS_CLEAN, COMPAS_CSV, COMPAS_URL


log = logging.getLogger(__name__)


def download_raw() -> None:
    if COMPAS_CSV.exists():
        log.info("Raw COMPAS CSV already present at %s", COMPAS_CSV)
        return
    log.info("Downloading COMPAS dataset from ProPublica…")
    response = requests.get(COMPAS_URL, timeout=60)
    response.raise_for_status()
    COMPAS_CSV.write_bytes(response.content)
    log.info("Wrote %s (%d bytes)", COMPAS_CSV, len(response.content))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply ProPublica's published filters to the raw COMPAS data."""
    # The published filter set: drop rows where the arrest gap is unrealistic,
    # the case was ordinary traffic, or the recidivism label is missing.
    cleaned = df[
        (df["days_b_screening_arrest"].between(-30, 30))
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "N/A")
    ].copy()
    keep_cols = [
        "id",
        "sex",
        "age",
        "age_cat",
        "race",
        "juv_fel_count",
        "juv_misd_count",
        "juv_other_count",
        "priors_count",
        "c_charge_degree",
        "c_charge_desc",
        "decile_score",
        "score_text",
        "two_year_recid",
    ]
    cleaned = cleaned[keep_cols].reset_index(drop=True)
    cleaned["c_charge_desc"] = cleaned["c_charge_desc"].fillna("Unknown")
    return cleaned


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    download_raw()
    raw = pd.read_csv(COMPAS_CSV)
    cleaned = clean(raw)
    cleaned.to_csv(COMPAS_CLEAN, index=False)
    log.info(
        "Cleaned dataset: %d rows, %d columns → %s",
        len(cleaned),
        len(cleaned.columns),
        COMPAS_CLEAN,
    )


if __name__ == "__main__":
    sys.exit(main())
