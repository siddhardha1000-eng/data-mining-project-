# ============================================================
#  SALES ANALYTICS SYSTEM
#  main.py — Run the full pipeline end-to-end
#
#  Pipeline:
#    Step 1 → Load raw dataset (OnlineRetail.xlsx from Kaggle)
#    Step 2 → Clean data & build RFM features
#    Step 3 → Apply K-Means clustering (k=3)
#    Step 4 → Generate 5 visualisation charts
#    Step 5 → Print strategic insights & save report
#
#  Usage:
#    python main.py
# ============================================================

import sys
import os

# ── ensure project root is on path ────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from step2_clean_data       import load_raw, clean_data, build_rfm, save_cleaned
from step3_kmeans_clustering import scale_features, find_optimal_k, apply_kmeans, show_segment_profiles, save_clustered
from step4_visualize         import load_clustered, refit_kmeans, chart1_scatter, chart2_bar, chart3_pie_donut, chart4_boxplot, chart5_3d_scatter
from step5_insights          import print_report, save_report

DATA_PATH = os.path.join("data", "OnlineRetail.xlsx")


def main():
    print("\n" + "=" * 60)
    print("   SALES ANALYTICS SYSTEM — FULL PIPELINE")
    print("   From Raw Data to Strategic Insights")
    print("   K-Means Clustering on RFM Features (k=3)")
    print("=" * 60)

    # ── STEP 1 & 2 : Load → Clean → RFM ──────────────────────
    print("\n[STEP 1 & 2]  Loading and cleaning dataset ...")
    df_raw   = load_raw(DATA_PATH)
    df_clean = clean_data(df_raw)
    rfm      = build_rfm(df_clean)
    save_cleaned(df_clean, rfm)

    # ── STEP 3 : K-Means Clustering ───────────────────────────
    print("\n[STEP 3]  Applying K-Means clustering ...")
    scaler, X_scaled = scale_features(rfm)
    find_optimal_k(X_scaled)
    rfm, kmeans, label_map = apply_kmeans(rfm, X_scaled, scaler, k=3)
    show_segment_profiles(rfm)
    save_clustered(rfm)

    # ── STEP 4 : Visualizations ───────────────────────────────
    print("\n[STEP 4]  Generating 5 charts ...")
    scaler, kmeans = refit_kmeans(rfm)
    chart1_scatter(rfm, scaler, kmeans)
    chart2_bar(rfm)
    chart3_pie_donut(rfm)
    chart4_boxplot(rfm)
    chart5_3d_scatter(rfm, scaler, kmeans)

    # ── STEP 5 : Strategic Insights ───────────────────────────
    print("\n[STEP 5]  Generating strategic insights report ...")
    print_report(rfm)
    save_report(rfm)

    print("\n" + "=" * 60)
    print("   PIPELINE COMPLETE")
    print("   All outputs saved in the  outputs/  folder:")
    print("     cleaned_data.csv      — cleaned transaction data")
    print("     rfm_table.csv         — RFM features per customer")
    print("     rfm_clustered.csv     — RFM + cluster labels")
    print("     segment_report.csv    — segment summary report")
    print("     chart1_scatter.png    — Scatter plot")
    print("     chart2_bar.png        — Bar chart")
    print("     chart3_pie_donut.png  — Pie & Donut chart")
    print("     chart4_boxplot.png    — Box plot")
    print("     chart5_3d_scatter.png — 3D Scatter plot")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
