"""Tests for the Stage 2 cleaning step. These need no files: they build a tiny fake table."""  # Docstring.
import pandas as pd  # Tables.

from src.data import clean  # The function we are testing.


def make_raw() -> pd.DataFrame:  # Builds two fake raw customers that look like the real CSV.
    return pd.DataFrame({  # One column per field, two rows each.
        "customerID": ["0001-AAAA", "0002-BBBB"],  # Random IDs, like the real data.
        "SeniorCitizen": [0, 1],  # 0/1, like the real data.
        "TotalCharges": [" ", "150.5"],  # The first one is blank, like the 11 new customers.
        "Churn": ["No", "Yes"],  # The answer column as text.
    })  # Closes the table.


def test_drops_customer_id():  # pytest runs every function whose name starts with "test_".
    assert "customerID" not in clean(make_raw()).columns  # assert = "this must be true, or the test fails".


def test_blank_total_charges_become_zero():  # Checks the TotalCharges fix.
    df = clean(make_raw())  # Clean the fake data.
    assert df["TotalCharges"].tolist() == [0.0, 150.5]  # Blank -> 0.0, and the text "150.5" -> the number 150.5.


def test_senior_citizen_becomes_yes_no():  # Checks the SeniorCitizen fix.
    assert clean(make_raw())["SeniorCitizen"].tolist() == ["No", "Yes"]  # 0 -> "No", 1 -> "Yes".


def test_churn_becomes_zero_one():  # Checks the target conversion.
    assert clean(make_raw())["Churn"].tolist() == [0, 1]  # "No" -> 0, "Yes" -> 1.


def test_original_is_not_changed():  # clean() must not change the table it was given.
    raw = make_raw()  # Build the fake data.
    clean(raw)  # Clean it, ignoring the result.
    assert "customerID" in raw.columns  # The original still has its ID column, so df.copy() did its job.
