"""Tests for the Stage 4 prediction and explanation code."""  # Docstring.
import pytest  # The testing tool.

from src.predict import predict_customer, risk_level  # The functions we are testing.
from tests.conftest import needs_model  # The "skip if no model" marker.


def test_risk_level_bands():  # The labels must match the agreed cut-offs. Needs no model.
    assert risk_level(0.10) == "Low"  # Under 0.3.
    assert risk_level(0.30) == "Medium"  # 0.3 is the start of Medium.
    assert risk_level(0.59) == "Medium"  # Just under 0.6.
    assert risk_level(0.60) == "High"  # 0.6 is the start of High.


@needs_model  # Skip this test if the model has not been trained.
def test_prediction_has_expected_shape(customer):  # "customer" comes from the fixture in conftest.py.
    result = predict_customer(customer)  # Predict for the example customer.
    assert 0.0 <= result["risk_score"] <= 1.0  # A score must be between 0 and 1.
    assert result["risk_level"] in {"Low", "Medium", "High"}  # Only these three labels exist.
    assert set(result) == {"risk_score", "risk_level", "will_churn", "raises_risk", "lowers_risk"}  # No missing or extra keys.


@needs_model  # Skip if there is no model.
def test_loyal_customer_scores_lower(customer):  # A common-sense check: the model should agree with the data.
    loyal = dict(customer, tenure=60, TotalCharges=5000.0, Contract="Two year", TechSupport="Yes")  # Same customer, but long-term with a 2-year contract.
    assert predict_customer(loyal)["risk_score"] < predict_customer(customer)["risk_score"]  # Must be less risky than the new month-to-month customer.


@needs_model  # Skip if there is no model.
def test_missing_field_gives_clear_error(customer):  # Bad input must fail loudly, not quietly.
    del customer["Contract"]  # Remove one field.
    with pytest.raises(ValueError, match="Contract"):  # Expect a ValueError that names the missing field.
        predict_customer(customer)  # This call should raise it.
