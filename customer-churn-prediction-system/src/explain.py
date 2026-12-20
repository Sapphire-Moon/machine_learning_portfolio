"""Stage 4: explain what drives churn across many customers, with SHAP charts."""  # Docstring: says what this file does.
import matplotlib  # Charting library.
matplotlib.use("Agg")  # Save charts to files without opening a window.
import matplotlib.pyplot as plt  # Easy chart commands.
import pandas as pd  # Tables.
import shap  # Explains model predictions.
from sklearn.model_selection import train_test_split  # Same split as Stage 3, so we explain the hidden test customers.

from src.config import FIGURES_DIR, NUMERIC_FEATURES, CATEGORICAL_FEATURES, RANDOM_STATE, TARGET, TEST_SIZE  # Settings.
from src.data import load_clean  # Loads the clean data.
from src.predict import load_explainer, load_model, original_column, positive_class  # Reuse the helpers from predict.py.


def main() -> None:  # Runs when you start this file directly.
    df = load_clean()  # Clean data from Stage 2.
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]  # Inputs.
    y = df[TARGET]  # Answers.
    _, X_test, _, _ = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)  # The exact same hidden test set as Stage 3. "_" means "we don't need this part".
    sample = X_test.sample(500, random_state=RANDOM_STATE)  # 500 test customers is plenty for clear charts and keeps it quick.

    prep = load_model().named_steps["prep"]  # The preparation step from the saved pipeline.
    prepared = prep.transform(sample)  # The 500 customers as the model sees them.
    if hasattr(prepared, "toarray"):  # If it is a compact "sparse" matrix...
        prepared = prepared.toarray()  # ...turn it into a normal array.
    names = prep.get_feature_names_out()  # Prepared column names, e.g. "cat__Contract_Month-to-month".

    values = positive_class(load_explainer().shap_values(prepared))  # SHAP value of every column for every customer, for class "left".
    shap_table = pd.DataFrame(values, columns=names)  # Put them in a table: one row per customer, one column per prepared column.

    by_column = shap_table.abs().T.groupby(original_column).sum().T.mean().sort_values()  # Add the pieces back into the 19 original columns, then average the size of the effect.
    print("Average impact on churn risk (bigger = more important):")  # Heading.
    for col, val in by_column[::-1].head(10).items():  # The top 10, biggest first.
        print(f"  {col:<18} {val:.3f}")  # Column name and its average impact.

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)  # Make sure the charts folder exists.
    ax = by_column.tail(10).plot(kind="barh", color="#4C72B0", figsize=(7, 5))  # Bar chart of the top 10 columns.
    ax.set_xlabel("Average impact on churn risk (mean |SHAP value|)")  # Axis label.
    ax.set_title("What drives churn the most")  # Title.
    plt.tight_layout()  # Stop labels being cut off.
    plt.savefig(FIGURES_DIR / "shap_importance.png", dpi=120)  # Save it.
    plt.close()  # Free memory.

    nice_names = [n.split("__", 1)[1].replace("_", " = ", 1) if n.startswith("cat__") else n.split("__", 1)[1] for n in names]  # Readable labels, e.g. "Contract = Month-to-month".
    shap.summary_plot(values, prepared, feature_names=nice_names, max_display=12, show=False)  # The "beeswarm" chart: one dot per customer per feature.
    plt.title("How each feature pushes risk up or down")  # Title.
    plt.tight_layout()  # Tidy spacing.
    plt.savefig(FIGURES_DIR / "shap_beeswarm.png", dpi=120)  # Save it.
    plt.close()  # Free memory.

    print(f"\nCharts saved to {FIGURES_DIR}")  # Tell the user where the charts went.


if __name__ == "__main__":  # Only run main() when this file is started directly.
    main()  # Run it.
