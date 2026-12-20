"""Shared test helpers. pytest loads this file automatically before the tests."""  # Docstring.
import pytest  # The testing tool.

from src.config import MODEL_PATH  # Where the trained model should be.


@pytest.fixture  # A fixture is a ready-made value that any test can ask for by name.
def customer() -> dict:  # A typical high-risk new customer, used by several tests.
    return {  # All 19 fields the model needs.
        "tenure": 2, "MonthlyCharges": 85.0, "TotalCharges": 170.0, "gender": "Female", "SeniorCitizen": "No",  # Numbers and personal details.
        "Partner": "No", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",  # Household and services.
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",  # Add-ons.
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",  # Contract and billing.
    }  # Closes the dictionary.


needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="Train the model first: python -m src.train")  # Skip model tests, with a clear reason, if there is no model yet.
