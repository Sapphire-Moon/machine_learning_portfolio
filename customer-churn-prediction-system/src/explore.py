"""Stage 1: look at the raw data and save a few charts."""  # Docstring: says what this script does.
import matplotlib  # The main charting library.
matplotlib.use("Agg")  # "Agg" draws charts straight into image files without opening a window. Must come before pyplot is imported.
import matplotlib.pyplot as plt  # pyplot gives easy chart commands. "plt" is the usual short name.
import pandas as pd  # pandas reads and works with tables (DataFrames). "pd" is the usual short name.

from src.config import FIGURES_DIR, RAW_DATA, TARGET  # Reuse the paths and target name from config.py instead of typing them again.


def main() -> None:  # All the work happens inside main(). "-> None" means it returns nothing.
    df = pd.read_csv(RAW_DATA)  # Load the CSV file into a table called df (short for DataFrame).
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)  # Create the charts folder. parents=True makes missing parent folders; exist_ok=True means no error if it already exists.

    print(f"Rows: {len(df)}, Columns: {df.shape[1]}")  # How big is the data? len(df) = rows; df.shape[1] = columns.
    print("\nChurn counts:")  # Heading. "\n" adds an empty line before it.
    print(df[TARGET].value_counts())  # Count how many customers said Yes (left) and No (stayed).
    print(f"\nChurn rate: {(df[TARGET] == 'Yes').mean():.1%}")  # (== 'Yes') gives True/False; the mean of True/False is the share of Yes. ".1%" shows it as a percent with 1 decimal.

    blank_total = (df["TotalCharges"].str.strip() == "").sum()  # TotalCharges is stored as text. Strip spaces, find empty values, and count them.
    print(f"\nBlank TotalCharges values: {blank_total}")  # Show how many are blank. These are a data problem we fix in Stage 2.

    print("\nChurn rate by contract type:")  # Heading for the next result.
    by_contract = df.groupby("Contract")[TARGET].apply(lambda s: (s == "Yes").mean())  # Split customers by contract type, then work out the churn rate inside each group.
    print(by_contract.round(3))  # Print the three rates, rounded to 3 decimals.

    ax = by_contract.sort_values().plot(kind="barh", color="#4C72B0")  # Sort rates low to high and draw a horizontal bar chart. ax is the chart area.
    ax.set_xlabel("Churn rate")  # Label the horizontal axis.
    ax.set_title("Churn rate by contract type")  # Give the chart a title.
    plt.tight_layout()  # Adjust spacing so labels are not cut off.
    plt.savefig(FIGURES_DIR / "churn_by_contract.png", dpi=120)  # Save the chart as a PNG image. dpi=120 sets the sharpness.
    plt.close()  # Close the chart so the next one starts on a fresh canvas.

    fig, ax = plt.subplots()  # Start a new, empty chart. fig is the whole image; ax is the drawing area.
    for label, group in df.groupby(TARGET):  # Loop twice: once for customers who left (Yes), once for those who stayed (No).
        ax.hist(group["tenure"], bins=30, alpha=0.6, label=f"Churn = {label}")  # Draw a histogram of tenure for this group. bins=30 = 30 bars; alpha=0.6 makes bars see-through so both groups show.
    ax.set_xlabel("Tenure (months)")  # Label the horizontal axis.
    ax.set_ylabel("Customers")  # Label the vertical axis.
    ax.set_title("Tenure: customers who left vs stayed")  # Give the chart a title.
    ax.legend()  # Show the colour key ("Churn = Yes" / "Churn = No").
    plt.tight_layout()  # Adjust spacing so labels are not cut off.
    plt.savefig(FIGURES_DIR / "tenure_by_churn.png", dpi=120)  # Save the second chart.
    plt.close()  # Close it to free memory.

    print(f"\nCharts saved to {FIGURES_DIR}")  # Tell the user where the charts are.


if __name__ == "__main__":  # True only when this file is run directly (python -m src.explore), not when another file imports it.
    main()  # Run the main function.
