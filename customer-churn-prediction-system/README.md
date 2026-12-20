# Customer Churn Prediction System

Predicts which telecom customers are likely to leave and explains **why** for each customer.

**Live demo:** LIVE_DEMO_URL: https://customer-churn-predictor-p3wa.onrender.com
(Due to free hosting, the first visit after a quiet spell can take about a minute to wake up.)

![Churn rate by contract type](reports/figures/churn_by_contract.png)

## What it does

- Takes 19 details about a customer (contract, tenure, monthly bill, services, and so on)
- Gives a **risk score** from 0 to 1 and a label: Low, Medium, or High
- Lists the **main reasons** behind the score, using SHAP
- Works as a **web page** (Gradio) and as a **web API** (FastAPI)

## Results

Data: 7,043 customers from IBM's Telco Customer Churn sample dataset, 26.5% of whom left.
The model was chosen with 5-fold cross-validation on the training set, then tested once on 1,409 held-out customers.

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (always "stays") | 0.500 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.842 | 0.504 | 0.783 | 0.614 |
| **Random Forest (chosen)** | **0.842** | **0.536** | **0.773** | **0.633** |

On the test set, the Random Forest **caught 289 of 374 customers who left (77% recall)**.

What the risk levels mean on the test set:

| Risk level | Score | Customers | Share who really left |
|---|---|---|---|
| Low | under 0.30 | 627 | 5.7% |
| Medium | 0.30 to 0.60 | 360 | 26.9% |
| High | 0.60 and above | 422 | 57.1% |

## What drives churn

![What drives churn the most](reports/figures/shap_importance.png)

- **Contract type matters most.** About 43% of month-to-month customers left, against under 3% of two-year customers.
- **New customers leave most.** Risk falls sharply as tenure grows.
- **Fiber optic internet, no online security and no tech support** all raise risk.
- **Paying by electronic check** is linked to higher risk than automatic payment.

![How each feature pushes risk up or down](reports/figures/shap_beeswarm.png)

## How it works

~~~
Raw CSV -> clean (src/data.py) -> train and choose model (src/train.py) -> saved pipeline
                                                                                  |
                                     predict + SHAP reasons (src/predict.py) <-----
                                                  |                    |
                                      Web page (app/app.py)    Web API (api/main.py)
~~~

The saved model is a scikit-learn `Pipeline` (scaling + one-hot encoding + Random Forest), so new customers always go through exactly the same preparation as the training data.

## Project structure

~~~
customer-churn-prediction-system/
|-- src/
|   |-- config.py      Paths and settings
|   |-- download.py    Downloads the dataset
|   |-- explore.py     Stage 1: first look at the data and charts
|   |-- data.py        Stage 2: cleaning
|   |-- train.py       Stage 3: training, cross-validation, test scores
|   |-- predict.py     Stage 4: one-customer prediction with SHAP reasons
|   `-- explain.py     Stage 4: SHAP charts across many customers
|-- api/main.py        Stage 5: FastAPI service
|-- app/app.py         Stage 6: Gradio web page
|-- tests/             Stage 7: automatic tests (pytest)
`-- reports/           Charts and metrics.json
~~~

## Run it on your computer

~~~powershell
cd customer-churn-prediction-system
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # On Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.download
python -m src.data
python -m src.train
python -m src.explain
python -m app.app                     # Web page at http://127.0.0.1:7860
~~~

Run the API instead with `uvicorn api.main:app`, then open http://127.0.0.1:8000/docs.

Run the tests with `python -m pytest -v`.

## Use the API

`POST /predict` with one customer as JSON:

~~~json
{
  "tenure": 2, "MonthlyCharges": 85.0, "TotalCharges": 170.0,
  "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
  "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
  "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
  "StreamingTV": "Yes", "StreamingMovies": "No",
  "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check"
}
~~~

Response:

~~~json
{
  "risk_score": 0.889, "risk_level": "High", "will_churn": true,
  "raises_risk": [{"feature": "Contract", "value": "Month-to-month", "effect": 0.081}, "..."],
  "lowers_risk": [{"feature": "MultipleLines", "value": "No", "effect": -0.018}, "..."]
}
~~~

Invalid values (for example `"Contract": "Weekly"` or a negative tenure) are rejected with status 422.

## Limitations

- **Scores are rankings, not exact probabilities.** The model was trained with balanced class weights to catch more leavers, which pushes scores upward. The risk-level table above shows what each band means in practice.
- **One dataset.** It is a sample from one US telecom company, so the patterns may not carry over to other companies or countries without retraining.
- **A snapshot in time.** There are no dates, so the model cannot say *when* a customer will leave.
- **Linear and tree models scored almost the same**, which suggests the main churn drivers are simple, strong patterns.

## Dataset

IBM Telco Customer Churn sample dataset: https://github.com/IBM/telco-customer-churn-on-icp4d
