"""Stage 2: clean the raw data and save a tidy copy."""  # Docstring: says what this file does.
import pandas as pd  # pandas reads and changes tables.

from src.config import CLEAN_DATA, RAW_DATA, TARGET  # Reuse the file paths and target name from config.py.


def clean(df: pd.DataFrame) -> pd.DataFrame:  # A function: takes the raw table in, gives a clean table back. Other files will reuse it.
    """Fix the data problems and return a clean copy."""  # Docstring for the function.
    df = df.copy()  # Work on a copy, so the original table is never changed by accident.
    df = df.drop(columns=["customerID"])  # Remove the ID column. It is just a random code, so it cannot help predict anything.

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # Turn the text column into numbers. errors="coerce" turns blanks into NaN (empty) instead of crashing.
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)  # Blanks belong to brand-new customers (tenure 0) who have paid nothing yet, so 0 is the honest value.

    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})  # This column uses 0/1 while similar columns use No/Yes. Make it match the others.

    df[TARGET] = (df[TARGET] == "Yes").astype(int)  # Models need numbers, so turn the answer into 1 (left) and 0 (stayed).
    return df  # Give the clean table back.


def load_clean() -> pd.DataFrame:  # A small helper so later stages can load the clean data in one line.
    return pd.read_csv(CLEAN_DATA)  # Read the cleaned CSV file.


def main() -> None:  # Runs when you start this file directly.
    raw = pd.read_csv(RAW_DATA)  # Load the raw downloaded data.
    df = clean(raw)  # Clean it with the function above.
    CLEAN_DATA.parent.mkdir(parents=True, exist_ok=True)  # Create the data/processed folder if it does not exist yet.
    df.to_csv(CLEAN_DATA, index=False)  # Save the clean table. index=False stops pandas adding an extra row-number column.

    print(f"Clean data: {df.shape[0]} rows, {df.shape[1]} columns")  # Show the new size. One column fewer, because customerID is gone.
    print(f"Missing values left: {int(df.isna().sum().sum())}")  # Count every empty cell in the whole table. Should be 0.
    print(f"TotalCharges type: {df['TotalCharges'].dtype}")  # Should now be a number type (float64), not text.
    print(f"Churn values: {sorted(df[TARGET].unique().tolist())}")  # Should be [0, 1].
    print(f"Saved to {CLEAN_DATA}")  # Tell the user where the file went.


if __name__ == "__main__":  # Only run main() when this file is started directly.
    main()  # Run it.
