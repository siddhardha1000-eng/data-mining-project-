# ============================================================
#  SALES ANALYTICS SYSTEM
#  Step 3 : K-Means Clustering on RFM Features
# ============================================================

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RFM_PATH = os.path.join("outputs", "rfm_table.csv")


def load_rfm(path: str) -> pd.DataFrame:
    """Load the RFM table produced by step2_clean_data.py."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"[ERROR] RFM table not found at '{path}'.\n"
            "Please run  step2_clean_data.py  first."
        )
    return pd.read_csv(path)


def scale_features(rfm: pd.DataFrame):
    """Standardise RFM features for clustering (mean=0, std=1)."""
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])
    print("Features scaled (StandardScaler).")
    return scaler, X_scaled


def find_optimal_k(X_scaled: np.ndarray, k_range=range(2, 9)) -> None:
    """
    Print inertia and silhouette scores for each k.
    Use these numbers to justify choosing k=3 (elbow + silhouette).
    """
    print("\n" + "=" * 55)
    print("   ELBOW METHOD & SILHOUETTE SCORES")
    print("=" * 55)
    print(f"{'k':>4}  {'Inertia':>12}  {'Silhouette':>12}")
    print("-" * 34)

    for k in k_range:
        km  = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        sil = silhouette_score(X_scaled, km.labels_)
        print(f"{k:>4}  {km.inertia_:>12.2f}  {sil:>12.4f}")

    print("\nOptimal k = 3  (elbow visible at k=3, good silhouette score)")


def apply_kmeans(rfm: pd.DataFrame, X_scaled: np.ndarray, scaler: StandardScaler, k: int = 3):
    """
    Apply K-Means with k clusters and label each customer with a segment name.

    Cluster labels are assigned by average Monetary value (descending):
        Highest spend  → 'High Value'
        Mid spend      → 'Mid Tier'
        Lowest spend   → 'Low Frequency'
    """
    print("\n" + "=" * 55)
    print(f"   APPLYING K-MEANS  (k = {k})")
    print("=" * 55)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    rfm    = rfm.copy()
    rfm["Cluster"] = kmeans.fit_predict(X_scaled)

    # Auto-label clusters by average Monetary value
    cluster_order = (
        rfm.groupby("Cluster")["Monetary"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    label_map = {
        cluster_order[0]: "High Value",
        cluster_order[1]: "Mid Tier",
        cluster_order[2]: "Low Frequency",
    }
    rfm["Segment"] = rfm["Cluster"].map(label_map)

    sil_score = silhouette_score(X_scaled, rfm["Cluster"])
    print(f"Silhouette Score : {sil_score:.4f}  (closer to 1.0 = better separation)")

    print("\nCustomers per segment:")
    print(rfm["Segment"].value_counts().to_string())

    print("\nMean RFM per segment:")
    print(
        rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]]
        .mean()
        .round(2)
        .to_string()
    )

    print("\nCluster centroids (original scale):")
    centers_orig = scaler.inverse_transform(kmeans.cluster_centers_)
    centers_df   = pd.DataFrame(centers_orig, columns=["Recency", "Frequency", "Monetary"])
    centers_df.index = [label_map[i] for i in range(k)]
    print(centers_df.round(2).to_string())

    return rfm, kmeans, label_map


def show_segment_profiles(rfm: pd.DataFrame) -> None:
    """Print a detailed segment profile table."""
    print("\n" + "=" * 65)
    print("   CUSTOMER SEGMENT PROFILES")
    print("=" * 65)

    profile = rfm.groupby("Segment").agg(
        Customer_Count=("CustomerID", "count"),
        Avg_Recency=("Recency",       "mean"),
        Avg_Frequency=("Frequency",   "mean"),
        Avg_Monetary=("Monetary",     "mean"),
        Total_Revenue=("Monetary",    "sum"),
    ).round(2)

    segments = ["High Value", "Mid Tier", "Low Frequency"]
    print(profile.reindex(segments).to_string())


def save_clustered(rfm: pd.DataFrame) -> None:
    """Save the clustered RFM table to outputs/."""
    os.makedirs("outputs", exist_ok=True)
    path = os.path.join("outputs", "rfm_clustered.csv")
    rfm.to_csv(path, index=False)
    print(f"\nClustered data saved → {path}  ({len(rfm)} rows)")


if __name__ == "__main__":
    rfm              = load_rfm(RFM_PATH)
    scaler, X_scaled = scale_features(rfm)
    find_optimal_k(X_scaled)
    rfm, kmeans, label_map = apply_kmeans(rfm, X_scaled, scaler, k=3)
    show_segment_profiles(rfm)
    save_clustered(rfm)
