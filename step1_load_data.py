# ============================================================
#  SALES ANALYTICS SYSTEM
#  Step 1 : Load Dataset
#  Dataset : Online Retail Dataset (Kaggle)
#  Source  : https://www.kaggle.com/datasets/vijayuv/onlineretail
# ============================================================

import pandas as pd
import os

# ------------------------------------------------------------------
# INSTRUCTIONS:
#   1. Download "OnlineRetail.xlsx" from Kaggle (link above)
#   2. Place the file inside the  "data/"  folder of this project
#   3. Run this script
# ------------------------------------------------------------------

DATA_PATH = os.path.join("data", "OnlineRetail.xlsx")


def load_dataset(path: str) -> pd.DataFrame:
    """Load the Online Retail Excel dataset from the given path."""

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found at '{path}'.\n"
            "Please download 'OnlineRetail.xlsx' from Kaggle and place it in the 'data/' folder."
        )

    print(f"Loading dataset from: {path}")
    df = pd.read_excel(path, engine="openpyxl")
    print(f"Dataset loaded successfully!")
    print(f"  Rows    : {df.shape[0]}")
    print(f"  Columns : {df.shape[1]}")
    print(f"  Column names : {list(df.columns)}\n")
    return df


def show_overview(df: pd.DataFrame) -> None:
    """Print a basic overview and data quality report of the raw dataset."""

    print("=" * 55)
    print("        RAW DATASET OVERVIEW")
    print("=" * 55)
    print(df.info())

    print("\nMissing values per column:")
    print(df.isnull().sum().to_string())

    print("\nDuplicate rows :", df.duplicated().sum())

    print("\nFirst 5 rows:")
    print(df.head().to_string())

    print("\nBasic statistics:")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    df_raw = load_dataset(DATA_PATH)
    show_overview(df_raw)
