"""Stage 8: download the dataset with Python, so it works on any computer or server."""  # Docstring.
import urllib.request  # Python's built-in tool for downloading files. No extra package needed.

from src.config import RAW_DATA  # Where the dataset should be saved.

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"  # IBM's official copy of the dataset.


def main() -> None:  # Runs when you start this file directly.
    if RAW_DATA.exists():  # If we already have it...
        print(f"Dataset already at {RAW_DATA}")  # ...say so...
        return  # ...and stop, so we do not download it twice.
    RAW_DATA.parent.mkdir(parents=True, exist_ok=True)  # Create data/raw if needed.
    urllib.request.urlretrieve(URL, RAW_DATA)  # Download the file and save it.
    print(f"Downloaded dataset to {RAW_DATA}")  # Confirm.


if __name__ == "__main__":  # Only run main() when this file is started directly.
    main()  # Run it.
