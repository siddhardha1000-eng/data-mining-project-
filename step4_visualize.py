# ============================================================
#  SALES ANALYTICS SYSTEM
#  Step 4 : Visualizations — 5 Chart Types After K-Means
#
#  Charts produced:
#    Chart 1 – Scatter Plot  : Frequency vs Monetary (clusters)
#    Chart 2 – Bar Chart     : Avg RFM metrics per segment
#    Chart 3 – Pie & Donut   : Customer share & revenue share
#    Chart 4 – Box Plot      : Monetary & Recency distributions
#    Chart 5 – 3D Scatter    : Recency × Frequency × Monetary
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

# ── paths ─────────────────────────────────────────────────────
RFM_PATH     = os.path.join("outputs", "rfm_clustered.csv")
OUTPUT_DIR   = "outputs"

# ── colour palette & segment order ────────────────────────────
COLORS   = {
    "High Value"   : "#3266ad",
    "Mid Tier"     : "#1D9E75",
    "Low Frequency": "#D85A30",
}
SEGMENTS = ["High Value", "Mid Tier", "Low Frequency"]


# ── helpers ───────────────────────────────────────────────────

def load_clustered(path: str) -> pd.DataFrame:
    """Load the clustered RFM table produced by step3_kmeans_clustering.py."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"[ERROR] Clustered file not found: '{path}'.\n"
            "Please run  step3_kmeans_clustering.py  first."
        )
    return pd.read_csv(path)


def refit_kmeans(rfm: pd.DataFrame):
    """Re-fit scaler & K-Means so we can access cluster centroids."""
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])
    kmeans   = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    return scaler, kmeans


def save_fig(fig: plt.Figure, filename: str) -> None:
    """Save figure to the outputs/ folder."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved → {path}")


# ══════════════════════════════════════════════════════════════
#  CHART 1 — SCATTER PLOT
#  Frequency vs Monetary, coloured by cluster
#  Cluster centroids marked with a star (★)
# ══════════════════════════════════════════════════════════════

def chart1_scatter(rfm: pd.DataFrame, scaler, kmeans) -> None:
    print("\nGenerating Chart 1 — Scatter Plot ...")

    fig, ax = plt.subplots(figsize=(11, 7))

    for seg in SEGMENTS:
        mask = rfm["Segment"] == seg
        ax.scatter(
            rfm.loc[mask, "Frequency"],
            rfm.loc[mask, "Monetary"],
            c=COLORS[seg], label=seg,
            alpha=0.65, s=55,
            edgecolors="white", linewidths=0.4,
        )

    # Centroids (inverse-transformed back to original scale)
    centers_orig = scaler.inverse_transform(kmeans.cluster_centers_)
    seg_order    = (
        rfm.groupby("Cluster")["Monetary"]
        .mean().sort_values(ascending=False).index.tolist()
    )
    for rank, cluster_id in enumerate(seg_order):
        seg = SEGMENTS[rank]
        cx  = centers_orig[cluster_id, 1]   # Frequency
        cy  = centers_orig[cluster_id, 2]   # Monetary
        ax.scatter(cx, cy, c=COLORS[seg], s=350, marker="*",
                   edgecolors="black", linewidths=0.8, zorder=6)
        ax.annotate(
            f"Centroid\n({cx:.1f}, {cy:,.0f})",
            xy=(cx, cy), xytext=(cx + 0.4, cy + 150),
            fontsize=9, color=COLORS[seg], fontweight="bold",
        )

    ax.set_title(
        "Chart 1 — Scatter Plot: Purchase Frequency vs Monetary Value\n(K-Means Clusters, k=3)",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.set_xlabel("Purchase Frequency (number of unique orders)", fontsize=11)
    ax.set_ylabel("Monetary Value (Total Spend)", fontsize=11)
    ax.legend(title="Segment", fontsize=10)
    ax.grid(True, alpha=0.25)

    save_fig(fig, "chart1_scatter.png")
    plt.show()


# ══════════════════════════════════════════════════════════════
#  CHART 2 — BAR CHART
#  Average Recency, Frequency, Monetary per segment
# ══════════════════════════════════════════════════════════════

def chart2_bar(rfm: pd.DataFrame) -> None:
    print("Generating Chart 2 — Bar Chart ...")

    rfm_means  = rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean().reindex(SEGMENTS)
    color_list = [COLORS[s] for s in SEGMENTS]
    metrics    = [
        ("Recency",   "Days since last purchase"),
        ("Frequency", "Number of unique orders"),
        ("Monetary",  "Total spend"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.suptitle(
        "Chart 2 — Bar Chart: Average RFM Metrics by Customer Segment",
        fontsize=13, fontweight="bold",
    )

    for i, (metric, ylabel) in enumerate(metrics):
        vals = rfm_means[metric]
        bars = axes[i].bar(
            SEGMENTS, vals,
            color=color_list, edgecolor="white", linewidth=0.8, width=0.55,
        )
        for bar, val in zip(bars, vals):
            axes[i].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + vals.max() * 0.01,
                f"{val:,.1f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold",
            )
        axes[i].set_title(metric, fontsize=12, fontweight="bold")
        axes[i].set_ylabel(ylabel, fontsize=10)
        axes[i].set_xticklabels(SEGMENTS, rotation=15, ha="right", fontsize=10)
        axes[i].grid(axis="y", alpha=0.3)
        axes[i].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "chart2_bar.png")
    plt.show()


# ══════════════════════════════════════════════════════════════
#  CHART 3 — PIE + DONUT CHART
#  Left  : % share of customers per segment  (Pie)
#  Right : % share of total revenue per segment (Donut)
# ══════════════════════════════════════════════════════════════

def chart3_pie_donut(rfm: pd.DataFrame) -> None:
    print("Generating Chart 3 — Pie & Donut Chart ...")

    seg_counts = rfm["Segment"].value_counts().reindex(SEGMENTS)
    seg_rev    = rfm.groupby("Segment")["Monetary"].sum().reindex(SEGMENTS)
    colors     = [COLORS[s] for s in SEGMENTS]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Chart 3 — Pie & Donut: Customer Share vs Revenue Share per Segment",
        fontsize=13, fontweight="bold",
    )

    # Pie — customer count
    _, _, autotexts = axes[0].pie(
        seg_counts, labels=SEGMENTS, colors=colors,
        autopct="%1.1f%%", startangle=140, explode=[0.05] * 3,
        textprops={"fontsize": 11},
    )
    for at in autotexts:
        at.set_fontweight("bold")
    axes[0].set_title("Customer Count Share  (Pie)", fontsize=11)

    # Donut — revenue share
    _, _, autotexts2 = axes[1].pie(
        seg_rev, labels=SEGMENTS, colors=colors,
        autopct="%1.1f%%", startangle=140, explode=[0.05] * 3,
        wedgeprops=dict(width=0.55),
        textprops={"fontsize": 11},
    )
    for at in autotexts2:
        at.set_fontweight("bold")
    axes[1].set_title("Revenue Share  (Donut)", fontsize=11)

    plt.tight_layout()
    save_fig(fig, "chart3_pie_donut.png")
    plt.show()


# ══════════════════════════════════════════════════════════════
#  CHART 4 — BOX PLOT
#  Monetary and Recency value distributions per segment
#  Shows median, IQR, whiskers, and outliers
# ══════════════════════════════════════════════════════════════

def chart4_boxplot(rfm: pd.DataFrame) -> None:
    print("Generating Chart 4 — Box Plot ...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Chart 4 — Box Plot: Monetary & Recency Distribution by Segment",
        fontsize=13, fontweight="bold",
    )

    bp_props = dict(medianprops=dict(color="black", linewidth=2))

    for ax, metric, ylabel in [
        (axes[0], "Monetary", "Total Spend"),
        (axes[1], "Recency",  "Days since last purchase"),
    ]:
        data = [rfm.loc[rfm["Segment"] == s, metric].values for s in SEGMENTS]
        bp   = ax.boxplot(data, patch_artist=True, labels=SEGMENTS, **bp_props)

        for patch, seg in zip(bp["boxes"], SEGMENTS):
            patch.set_facecolor(COLORS[seg])
            patch.set_alpha(0.75)

        ax.set_title(f"{metric} Distribution", fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticklabels(SEGMENTS, rotation=15, ha="right")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "chart4_boxplot.png")
    plt.show()


# ══════════════════════════════════════════════════════════════
#  CHART 5 — 3D SCATTER PLOT
#  Three axes: Recency (X) · Frequency (Y) · Monetary (Z)
#  Gives a full 3-dimensional view of RFM clusters
# ══════════════════════════════════════════════════════════════

def chart5_3d_scatter(rfm: pd.DataFrame, scaler, kmeans) -> None:
    print("Generating Chart 5 — 3D Scatter Plot ...")

    fig = plt.figure(figsize=(12, 8))
    ax  = fig.add_subplot(111, projection="3d")

    for seg in SEGMENTS:
        mask = rfm["Segment"] == seg
        ax.scatter(
            rfm.loc[mask, "Recency"],
            rfm.loc[mask, "Frequency"],
            rfm.loc[mask, "Monetary"],
            c=COLORS[seg], label=seg,
            alpha=0.6, s=50, edgecolors="none",
        )

    # Centroids in 3D
    centers_orig = scaler.inverse_transform(kmeans.cluster_centers_)
    seg_order    = (
        rfm.groupby("Cluster")["Monetary"]
        .mean().sort_values(ascending=False).index.tolist()
    )
    for rank, cluster_id in enumerate(seg_order):
        seg = SEGMENTS[rank]
        ax.scatter(
            centers_orig[cluster_id, 0],
            centers_orig[cluster_id, 1],
            centers_orig[cluster_id, 2],
            c=COLORS[seg], s=400, marker="*",
            edgecolors="black", linewidths=0.8, zorder=10,
        )

    ax.set_xlabel("Recency (days)",      fontsize=10, labelpad=8)
    ax.set_ylabel("Frequency (orders)",  fontsize=10, labelpad=8)
    ax.set_zlabel("Monetary (spend)",    fontsize=10, labelpad=8)
    ax.set_title(
        "Chart 5 — 3D Scatter Plot: Recency × Frequency × Monetary\n(K-Means Clusters, k=3)",
        fontsize=13, fontweight="bold", pad=15,
    )

    handles = [mpatches.Patch(color=COLORS[s], label=s) for s in SEGMENTS]
    ax.legend(handles=handles, loc="upper left", fontsize=10)
    ax.view_init(elev=20, azim=135)

    plt.tight_layout()
    save_fig(fig, "chart5_3d_scatter.png")
    plt.show()


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("   SALES ANALYTICS — 5 VISUALIZATIONS")
    print("=" * 55)

    rfm            = load_clustered(RFM_PATH)
    scaler, kmeans = refit_kmeans(rfm)

    chart1_scatter(rfm, scaler, kmeans)
    chart2_bar(rfm)
    chart3_pie_donut(rfm)
    chart4_boxplot(rfm)
    chart5_3d_scatter(rfm, scaler, kmeans)

    print("\nAll 5 charts saved to the outputs/ folder!")
