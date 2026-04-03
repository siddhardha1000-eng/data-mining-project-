# ============================================================
#  SALES ANALYTICS SYSTEM
#  Step 5 : Strategic Insights & Final Report
# ============================================================

import pandas as pd
import os

RFM_PATH = os.path.join("outputs", "rfm_clustered.csv")
SEGMENTS = ["High Value", "Mid Tier", "Low Frequency"]


def load_clustered(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"[ERROR] File not found: '{path}'.\n"
            "Please run step3_kmeans_clustering.py first."
        )
    return pd.read_csv(path)


def segment_profile(rfm: pd.DataFrame) -> pd.DataFrame:
    """Build a summary profile table for all segments."""
    profile = rfm.groupby("Segment").agg(
        Customer_Count=("CustomerID",  "count"),
        Avg_Recency=("Recency",        "mean"),
        Avg_Frequency=("Frequency",    "mean"),
        Avg_Monetary=("Monetary",      "mean"),
        Total_Revenue=("Monetary",     "sum"),
        Max_Spend=("Monetary",         "max"),
        Min_Spend=("Monetary",         "min"),
    ).reindex(SEGMENTS).round(2)
    return profile


def print_report(rfm: pd.DataFrame) -> None:
    """Print the full strategic insights report to the console."""

    profile = segment_profile(rfm)

    print("\n" + "=" * 68)
    print("       SALES ANALYTICS SYSTEM — FINAL STRATEGIC REPORT")
    print("       Data Mining Mini Project | K-Means Clustering (k=3)")
    print("=" * 68)

    # ── overall summary ──────────────────────────────────────
    total_customers = len(rfm)
    total_revenue   = rfm["Monetary"].sum()
    avg_monetary    = rfm["Monetary"].mean()
    avg_frequency   = rfm["Frequency"].mean()

    print("\n OVERALL SUMMARY")
    print(f"  Total customers   : {total_customers}")
    print(f"  Total revenue     : {total_revenue:,.2f}")
    print(f"  Avg spend/customer: {avg_monetary:,.2f}")
    print(f"  Avg order freq.   : {avg_frequency:.2f} orders")

    # ── segment profiles ─────────────────────────────────────
    print("\n" + "=" * 68)
    print(" CUSTOMER SEGMENT PROFILES")
    print("=" * 68)
    print(profile.to_string())

    # ── revenue contribution ──────────────────────────────────
    print("\n" + "=" * 68)
    print(" REVENUE CONTRIBUTION BY SEGMENT")
    print("=" * 68)
    print(f"  {'Segment':<18}  {'Customers':>10}  {'% Customers':>12}  {'Total Revenue':>14}  {'% Revenue':>10}")
    print("  " + "-" * 66)
    for seg in SEGMENTS:
        row      = profile.loc[seg]
        cust_pct = row["Customer_Count"] / total_customers * 100
        rev_pct  = row["Total_Revenue"]  / total_revenue   * 100
        print(
            f"  {seg:<18}  {int(row['Customer_Count']):>10}  "
            f"{cust_pct:>11.1f}%  {row['Total_Revenue']:>14,.2f}  {rev_pct:>9.1f}%"
        )

    # ── strategic insights ────────────────────────────────────
    insights = {
        "High Value": {
            "icon"   : "PREMIUM",
            "finding": (
                "Highest spenders with most frequent purchases and recent activity. "
                "Although fewest in count, they contribute the lion's share of revenue."
            ),
            "actions": [
                "Launch a VIP loyalty program with exclusive rewards.",
                "Offer early access to new products and premium deals.",
                "Assign dedicated customer-success or relationship managers.",
                "Send personalised thank-you messages to reinforce brand loyalty.",
            ],
        },
        "Mid Tier": {
            "icon"   : "GROWTH",
            "finding": (
                "Moderate spenders with decent frequency. "
                "Strong untapped potential — a small nudge can move them to High Value."
            ),
            "actions": [
                "Targeted email campaigns with personalised product recommendations.",
                "Bundle offers and limited-time discounts to increase order value.",
                "Introduce a points-based reward system to encourage repeat buying.",
                "A/B test promotional messaging to find highest-converting offers.",
            ],
        },
        "Low Frequency": {
            "icon"   : "RE-ENGAGE",
            "finding": (
                "Infrequent buyers with high recency values (last purchase was long ago). "
                "At risk of churning — require re-engagement before they are lost."
            ),
            "actions": [
                "Send win-back email campaigns with compelling discounts.",
                "Use push notifications or SMS reminders for dormant customers.",
                "Highlight new arrivals or best-sellers to rekindle interest.",
                "Survey churned customers to understand reasons for disengagement.",
            ],
        },
    }

    print("\n" + "=" * 68)
    print(" STRATEGIC INSIGHTS & RECOMMENDATIONS")
    print("=" * 68)

    for seg, data in insights.items():
        count = int(profile.loc[seg, "Customer_Count"])
        rev   = profile.loc[seg, "Avg_Monetary"]
        print(f"\n  [{data['icon']}]  {seg}  —  {count} customers | Avg spend: {rev:,.2f}")
        print(f"  Finding : {data['finding']}")
        print("  Actions :")
        for action in data["actions"]:
            print(f"    •  {action}")

    # ── conclusion ────────────────────────────────────────────
    print("\n" + "=" * 68)
    print(" CONCLUSION")
    print("=" * 68)
    print(
        "\n  K-Means clustering (k=3) on RFM features successfully segmented\n"
        "  customers into three actionable groups. The High Value segment\n"
        "  drives the majority of revenue despite being the smallest group,\n"
        "  while the Low Frequency segment represents the biggest opportunity\n"
        "  for recovery through targeted re-engagement strategies.\n"
        "\n  Key takeaway: Focus retention efforts on High Value customers\n"
        "  and conversion campaigns on Mid Tier customers for maximum ROI.\n"
    )
    print("=" * 68)
    print("  Analysis complete — Sales Analytics System")
    print("=" * 68)


def save_report(rfm: pd.DataFrame) -> None:
    """Save the segment profile as a CSV report."""
    os.makedirs("outputs", exist_ok=True)
    profile = segment_profile(rfm)
    path    = os.path.join("outputs", "segment_report.csv")
    profile.to_csv(path)
    print(f"\nSegment report saved → {path}")


if __name__ == "__main__":
    rfm = load_clustered(RFM_PATH)
    print_report(rfm)
    save_report(rfm)
