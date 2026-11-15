"""Project paths and settings in one place.""" 
from pathlib import Path 
ROOT = Path(__file__).resolve().parent.parent 
RAW_DATA = ROOT / "data" / "raw" / "telco_churn.csv" 
CLEAN_DATA = ROOT / "data" / "processed" / "telco_clean.csv" 
MODEL_DIR = ROOT / "models" 
MODEL_PATH = MODEL_DIR / "churn_model.joblib" 
FIGURES_DIR = ROOT / "reports" / "figures"

# --- Settings ---
TARGET = "Churn"  # The column we want to predict - did the customer leave or stay?
RANDOM_STATE = 42  # A fixed seed, so random steps give the same result every run. Any number works; 42 is a habit.
TEST_SIZE = 0.2  # Keep 20% of customers hidden from training, to test the model fairly later.

# --- Columns or features the model will learn from ---

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]  
# Number columns, months as a customer, monthly bill, total paid so far.
CATEGORICAL_FEATURES = [  
# Text columns with a few fixed choices (categories). The model needs them turned into numbers later.
    "gender",            # Male or Female.
    "SeniorCitizen",     # Is the customer 65 or older?
    "Partner",           # Has a husband, wife or partner?
    "Dependents",        # Has children or others who depend on them?
    "PhoneService",      # Has a phone line?
    "MultipleLines",     # Has more than one phone line?
    "InternetService",   # Internet type: DSL, Fiber optic, or none.
    "OnlineSecurity",    # Pays for online security add-on?
    "OnlineBackup",      # Pays for online backup add-on?
    "DeviceProtection",  # Pays for device protection add-on?
    "TechSupport",       # Pays for tech support add-on?
    "StreamingTV",       # Streams TV through the company?
    "StreamingMovies",   # Streams movies through the company?
    "Contract",          # Month-to-month, One year, or Two year.
    "PaperlessBilling",  # Gets bills online instead of on paper?
    "PaymentMethod",     # How they pay: electronic check, mailed check, bank transfer, or credit card.
]  
