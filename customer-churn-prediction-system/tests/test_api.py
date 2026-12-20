"""Tests for the Stage 5 API, using FastAPI's built-in test client (no real server needed)."""  # Docstring.
from fastapi.testclient import TestClient  # Sends fake web requests to the API inside the test.

from api.main import app  # The API we are testing.
from tests.conftest import needs_model  # The "skip if no model" marker.


@needs_model  # The API loads the model at start-up, so skip if there is none.
def test_health():  # The health check must say "ok".
    with TestClient(app) as client:  # "with" starts the app (running its start-up code) and stops it after.
        response = client.get("/health")  # Visit /health.
    assert response.status_code == 200  # 200 means "OK" in web language.
    assert response.json() == {"status": "ok"}  # The exact message we expect.


@needs_model  # Skip if there is no model.
def test_predict_returns_score(customer):  # A valid customer gets a score back.
    with TestClient(app) as client:  # Start the app.
        response = client.post("/predict", json=customer)  # Send the customer as JSON.
    assert response.status_code == 200  # Success.
    assert 0.0 <= response.json()["risk_score"] <= 1.0  # A sensible score.


@needs_model  # Skip if there is no model.
def test_rejects_unknown_contract(customer):  # Wrong values must be refused before they reach the model.
    customer["Contract"] = "Weekly"  # Not one of the three allowed contracts.
    with TestClient(app) as client:  # Start the app.
        response = client.post("/predict", json=customer)  # Send the bad customer.
    assert response.status_code == 422  # 422 means "your data is invalid".


@needs_model  # Skip if there is no model.
def test_rejects_negative_tenure(customer):  # Negative months make no sense.
    customer["tenure"] = -5  # Impossible value.
    with TestClient(app) as client:  # Start the app.
        response = client.post("/predict", json=customer)  # Send it.
    assert response.status_code == 422  # Refused.
