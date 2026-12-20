"""Stage 4: predict one customer's churn risk and explain the reasons."""  # Docstring: says what this file does.
from functools import lru_cache  # Remembers a function's result, so the model is loaded from disk only once.

import joblib  # Loads the saved model file.
import numpy as np  # Fast maths on arrays of numbers.
import pandas as pd  # Builds a one-row table for the customer.
import shap  # SHAP: works out how much each column pushed the prediction up or down.

from src.config import CATEGORICAL_FEATURES, MODEL_PATH, NUMERIC_FEATURES  # Column lists and the model file path.

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES  # All 19 input columns, in the order the model expects.

CHOICES = {  # The allowed answers for every text column. The web page uses these for its drop-down menus.
    "gender": ["Female", "Male"],  # Customer's gender.
    "SeniorCitizen": ["No", "Yes"],  # 65 or older?
    "Partner": ["No", "Yes"],  # Has a partner?
    "Dependents": ["No", "Yes"],  # Has dependents?
    "PhoneService": ["No", "Yes"],  # Has a phone line?
    "MultipleLines": ["No", "No phone service", "Yes"],  # More than one line?
    "InternetService": ["DSL", "Fiber optic", "No"],  # Internet type.
    "OnlineSecurity": ["No", "No internet service", "Yes"],  # Security add-on?
    "OnlineBackup": ["No", "No internet service", "Yes"],  # Backup add-on?
    "DeviceProtection": ["No", "No internet service", "Yes"],  # Device protection add-on?
    "TechSupport": ["No", "No internet service", "Yes"],  # Tech support add-on?
    "StreamingTV": ["No", "No internet service", "Yes"],  # Streams TV?
    "StreamingMovies": ["No", "No internet service", "Yes"],  # Streams movies?
    "Contract": ["Month-to-month", "One year", "Two year"],  # Contract length.
    "PaperlessBilling": ["No", "Yes"],  # Online bills?
    "PaymentMethod": [  # How they pay.
        "Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check",  # The four options.
    ],  # Closes the list.
}  # Closes the dictionary.


@lru_cache(maxsize=1)  # Run this function once; afterwards, hand back the same loaded model instantly.
def load_model():  # Loads the trained pipeline (preparation + model) from Stage 3.
    if not MODEL_PATH.exists():  # If the model file is missing...
        raise FileNotFoundError("Model not found. Run: python -m src.train")  # ...stop with a clear instruction instead of a confusing error.
    return joblib.load(MODEL_PATH)  # Read the saved pipeline from disk.


@lru_cache(maxsize=1)  # Build the explainer once and reuse it.
def load_explainer():  # Creates the SHAP explainer that matches the chosen model.
    model = load_model().named_steps["model"]  # Take the model part out of the pipeline.
    if hasattr(model, "estimators_"):  # Tree ensembles (like Random Forest) have a list of trees called estimators_.
        return shap.TreeExplainer(model)  # TreeExplainer is fast and exact for tree models.
    raise ValueError("This explainer supports tree models only.")  # Our chosen model is a Random Forest, so this should not happen.


def original_column(prepared_name: str) -> str:  # Maps a prepared column name back to the original column.
    short = prepared_name.split("__", 1)[1]  # Drop the "num__" or "cat__" prefix, e.g. "Contract_Month-to-month".
    return next(c for c in FEATURES if short == c or short.startswith(c + "_"))  # The original column it came from, e.g. "Contract".


def to_frame(customer: dict) -> pd.DataFrame:  # Turns one customer (a dictionary) into the one-row table the model expects.
    missing = [c for c in FEATURES if c not in customer]  # List any of the 19 columns that were not given.
    if missing:  # If something is missing...
        raise ValueError(f"Missing fields: {missing}")  # ...say exactly which fields.
    return pd.DataFrame([customer])[FEATURES]  # One row, columns in the right order. Extra keys are ignored.


def positive_class(values: np.ndarray) -> np.ndarray:  # SHAP gives values for both classes; keep only "left" (class 1).
    values = np.asarray(values)  # Make sure it is a NumPy array.
    return values[..., 1] if values.ndim == 3 else values  # Shape (rows, columns, 2) -> take class 1. Otherwise it is already one class.


def risk_level(score: float) -> str:  # Turns a 0-1 risk score into a simple label.
    if score >= 0.6:  # On the test set, about 57% of customers in this band really left.
        return "High"  # High risk.
    if score >= 0.3:  # About 27% left in this band, close to the overall 26.5%.
        return "Medium"  # Medium risk.
    return "Low"  # Under 0.3, only about 6% left.


def predict_customer(customer: dict, top_n: int = 3) -> dict:  # The main function the API and web page call.
    pipe = load_model()  # The trained pipeline.
    row = to_frame(customer)  # The customer as a one-row table.
    score = float(pipe.predict_proba(row)[0, 1])  # The risk score for "left" (class 1), between 0 and 1.

    prep = pipe.named_steps["prep"]  # The preparation step (scaling + one-hot).
    row_prepared = prep.transform(row)  # The customer after preparation: the numbers the model really sees.
    if hasattr(row_prepared, "toarray"):  # Sometimes the result is a "sparse" matrix (mostly zeros, stored compactly)...
        row_prepared = row_prepared.toarray()  # ...so turn it into a normal array SHAP can read.
    contributions = positive_class(load_explainer().shap_values(row_prepared))[0]  # How much each prepared column pushed the risk up (+) or down (-).

    names = prep.get_feature_names_out()  # Names of the prepared columns, e.g. "cat__Contract_Month-to-month".
    per_column = {}  # Will add the pieces back together for each original column.
    for name, value in zip(names, contributions):  # Go through every prepared column and its contribution.
        original = original_column(name)  # Find which original column it came from (e.g. "Contract").
        per_column[original] = per_column.get(original, 0.0) + float(value)  # Add it to that column's total.

    ranked = sorted(per_column.items(), key=lambda kv: kv[1], reverse=True)  # Sort columns from "raises risk most" to "lowers risk most".
    raises = [{"feature": c, "value": customer[c], "effect": round(v, 3)} for c, v in ranked[:top_n] if v > 0]  # Top reasons pushing risk up.
    lowers = [{"feature": c, "value": customer[c], "effect": round(v, 3)} for c, v in ranked[::-1][:top_n] if v < 0]  # Top reasons pulling risk down.

    return {  # Everything the caller needs, as a dictionary.
        "risk_score": round(score, 3),  # 0 to 1.
        "risk_level": risk_level(score),  # Low, Medium or High.
        "will_churn": score >= 0.5,  # The model's yes/no decision (same 0.5 cut-off as Stage 3).
        "raises_risk": raises,  # Reasons the risk is higher.
        "lowers_risk": lowers,  # Reasons the risk is lower.
    }  # Closes the dictionary.


if __name__ == "__main__":  # Run this file directly to try it on one example customer.
    example = {  # A made-up new customer on a month-to-month plan with fiber internet.
        "tenure": 2, "MonthlyCharges": 85.0, "TotalCharges": 170.0,  # New, with a high bill.
        "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",  # Personal details.
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",  # Phone and internet.
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",  # No add-ons.
        "StreamingTV": "Yes", "StreamingMovies": "No",  # Streaming.
        "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",  # Contract and billing.
    }  # Closes the example.
    result = predict_customer(example)  # Predict and explain.
    print(f"Risk score: {result['risk_score']} ({result['risk_level']})")  # Show the score and label.
    print("Raises risk:")  # Heading.
    for r in result["raises_risk"]:  # Each reason that pushes risk up.
        print(f"  {r['feature']} = {r['value']}  (+{r['effect']})")  # Column, its value, and how much it added.
    print("Lowers risk:")  # Heading.
    for r in result["lowers_risk"]:  # Each reason that pulls risk down.
        print(f"  {r['feature']} = {r['value']}  ({r['effect']})")  # Column, its value, and how much it took away.
