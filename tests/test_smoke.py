"""Minimal smoke tests. These verify the data-loader cleaning logic and the
shape of the predictions table. They do not require a running Neo4j instance.

Run with:  python -m pytest tests/
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_loader import clean


def _toy_compas_row(**overrides):
    base = {
        "id": 1,
        "sex": "Male",
        "age": 30,
        "age_cat": "25 - 45",
        "race": "African-American",
        "juv_fel_count": 0,
        "juv_misd_count": 0,
        "juv_other_count": 0,
        "priors_count": 2,
        "c_charge_degree": "F",
        "c_charge_desc": "Battery",
        "decile_score": 5,
        "score_text": "Medium",
        "two_year_recid": 0,
        "days_b_screening_arrest": 1,
        "is_recid": 0,
    }
    base.update(overrides)
    return base


def test_clean_drops_ordinary_traffic():
    df = pd.DataFrame([_toy_compas_row(c_charge_degree="O")])
    assert clean(df).empty


def test_clean_drops_missing_recid_label():
    df = pd.DataFrame([_toy_compas_row(is_recid=-1)])
    assert clean(df).empty


def test_clean_drops_out_of_window_arrest():
    df = pd.DataFrame([_toy_compas_row(days_b_screening_arrest=200)])
    assert clean(df).empty


def test_clean_keeps_valid_row():
    df = pd.DataFrame([_toy_compas_row()])
    result = clean(df)
    assert len(result) == 1
    assert result.iloc[0]["race"] == "African-American"


def test_clean_fills_missing_charge_desc():
    df = pd.DataFrame([_toy_compas_row(c_charge_desc=None)])
    result = clean(df)
    assert result.iloc[0]["c_charge_desc"] == "Unknown"
