"""Stage 5: a web API that returns a customer's churn risk."""  # Docstring: says what this file does.
from contextlib import asynccontextmanager  # Lets us run set-up code once when the server starts.
from typing import Literal  # Literal lets us list the only allowed values for a field.

from fastapi import FastAPI  # FastAPI builds the web API.
from pydantic import BaseModel, Field  # Pydantic checks that incoming data has the right fields and types.

from src.predict import load_explainer, load_model, predict_customer  # Reuse the Stage 4 prediction code.

YesNo = Literal["No", "Yes"]  # A short name for "only No or Yes is allowed".
InternetExtra = Literal["No", "No internet service", "Yes"]  # Allowed values for the internet add-on columns.


@asynccontextmanager  # Marks the function below as "run at start-up, then wait until shutdown".
async def lifespan(app: FastAPI):  # FastAPI calls this once when the server starts.
    load_model()  # Load the model into memory now, so the first request is not slow.
    load_explainer()  # Build the SHAP explainer now, for the same reason.
    yield  # The server runs while we wait here. Code after yield would run at shutdown.


app = FastAPI(  # Create the API. Its title and description appear on the /docs page.
    title="Customer Churn Prediction API",  # Page title.
    description="Send one customer's details; get their churn risk and the main reasons.",  # Short description.
    version="1.0.0",  # Version number of this API.
    lifespan=lifespan,  # Use the start-up function above.
)  # Closes the call.


class Customer(BaseModel):  # Describes exactly what one customer must look like. Wrong data is rejected automatically.
    tenure: int = Field(ge=0, le=100, examples=[2], description="Months as a customer")  # ge/le = allowed range (greater-or-equal, less-or-equal).
    MonthlyCharges: float = Field(ge=0, examples=[85.0], description="Monthly bill in dollars")  # Cannot be negative.
    TotalCharges: float = Field(ge=0, examples=[170.0], description="Total paid so far in dollars")  # Cannot be negative.
    gender: Literal["Female", "Male"] = Field(examples=["Female"])  # Only these two values pass.
    SeniorCitizen: YesNo = Field(examples=["No"])  # 65 or older?
    Partner: YesNo = Field(examples=["No"])  # Has a partner?
    Dependents: YesNo = Field(examples=["No"])  # Has dependents?
    PhoneService: YesNo = Field(examples=["Yes"])  # Has a phone line?
    MultipleLines: Literal["No", "No phone service", "Yes"] = Field(examples=["No"])  # More than one line?
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(examples=["Fiber optic"])  # Internet type.
    OnlineSecurity: InternetExtra = Field(examples=["No"])  # Security add-on?
    OnlineBackup: InternetExtra = Field(examples=["No"])  # Backup add-on?
    DeviceProtection: InternetExtra = Field(examples=["No"])  # Device protection add-on?
    TechSupport: InternetExtra = Field(examples=["No"])  # Tech support add-on?
    StreamingTV: InternetExtra = Field(examples=["Yes"])  # Streams TV?
    StreamingMovies: InternetExtra = Field(examples=["No"])  # Streams movies?
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(examples=["Month-to-month"])  # Contract length.
    PaperlessBilling: YesNo = Field(examples=["Yes"])  # Online bills?
    PaymentMethod: Literal[  # How they pay.
        "Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"  # The four options.
    ] = Field(examples=["Electronic check"])  # Example shown on /docs.


@app.get("/health")  # A simple "are you alive?" address. Hosting services call it to check the server.
def health() -> dict:  # Returns a tiny status message.
    return {"status": "ok"}  # If you can see this, the server is running.


@app.post("/predict")  # The main address. POST means the caller sends data (the customer) with the request.
def predict(customer: Customer) -> dict:  # FastAPI checks the data against Customer before this runs.
    return predict_customer(customer.model_dump())  # Turn it into a plain dictionary and reuse the Stage 4 function.
