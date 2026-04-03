# ============================================================
#  SALES ANALYTICS SYSTEM
#  Step 2 : Data Cleaning & Preprocessing
# ============================================================

import pandas as pd
import os

DATA_PATH = os.path.join("data", "OnlineRetail.xlsx")


def load_raw(path: str) -> pd.DataFrame:
    """Load raw Excel dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"[ERROR] File not found: '{path}'. "
            "Place OnlineRetail.xlsx inside the data/ folder."
        )
    return pd.read_excel(path, engine="openpyxl")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all cleaning steps to the raw Online Retail dataset.

    Steps performed:
        1. Remove duplicate rows
        2. Drop rows with missing CustomerID
        3. Remove cancelled orders (InvoiceNo starts with 'C')
        4. Remove rows with Quantity <= 0 or UnitPrice <= 0
        5. Create TotalPrice = Quantity * UnitPrice
        6. Convert InvoiceDate to datetime
    """

    print("=" * 55)
    print("        DATA CLEANING REPORT")
    print("=" * 55)
    print(f"\nBEFORE CLEANING")
    print(f"  Rows              : {len(df)}")
    print(f"  Duplicate rows    : {df.duplicated().sum()}")
    print(f"  Missing values    : {df.isnull().sum().sum()}")
    print(f"  Negative Quantity : {(df['Quantity'] <= 0).sum()}")
    print(f"  Negative Price    : {(df['UnitPrice'] <= 0).sum()}")

    # Step 1 – Remove duplicates
    df = df.drop_duplicates()

    # Step 2 – Drop rows with no CustomerID (cannot be clustered)
    df = df.dropna(subset=["CustomerID"])

    # Step 3 – Remove cancelled orders
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

    # Step 4 – Keep only valid Quantity and UnitPrice
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]

    # Step 5 – Engineer TotalPrice
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    # Step 6 – Parse InvoiceDate
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    df = df.reset_index(drop=True)

    print(f"\nAFTER CLEANING")
    print(f"  Rows              : {len(df)}")
    print(f"  Duplicate rows    : {df.duplicated().sum()}")
    print(f"  Missing values    : {df.isnull().sum().sum()}")
    print(f"\nCleaning complete!")

    return df


def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build an RFM (Recency, Frequency, Monetary) table
    aggregated per customer.

        Recency   – days since last purchase (lower = better)
        Frequency – number of unique invoices (higher = better)
        Monetary  – total amount spent      (higher = better)
    """

    ref_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate",  lambda x: (ref_date - x.max()).days),
            Frequency=("InvoiceNo",  "nunique"),
            Monetary=("TotalPrice",  "sum"),
        )
        .reset_index()
    )

    rfm["Monetary"] = rfm["Monetary"].round(2)

    print("\n" + "=" * 55)
    print("        RFM FEATURE TABLE")
    print("=" * 55)
    print(f"Total unique customers : {len(rfm)}")
    print("\nFirst 10 rows:")
    print(rfm.head(10).to_string(index=False))
    print("\nRFM Statistics:")
    print(rfm[["Recency", "Frequency", "Monetary"]].describe().round(2).to_string())

    return rfm


def save_cleaned(df: pd.DataFrame, rfm: pd.DataFrame) -> None:
    """Save cleaned dataset and RFM table to the outputs/ folder."""
    os.makedirs("outputs", exist_ok=True)

    cleaned_path = os.path.join("outputs", "cleaned_data.csv")
    rfm_path     = os.path.join("outputs", "rfm_table.csv")

    df.to_csv(cleaned_path, index=False)
    rfm.to_csv(rfm_path,    index=False)

    print(f"\nFiles saved:")
    print(f"  {cleaned_path}  ({len(df)} rows)")
    print(f"  {rfm_path}  ({len(rfm)} rows)")


if __name__ == "__main__":
    df_raw  = load_raw(DATA_PATH)
    df_clean = clean_data(df_raw)
    rfm      = build_rfm(df_clean)
    save_cleaned(df_clean, rfm)
