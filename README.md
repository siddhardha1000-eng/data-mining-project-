# Sales Analytics System
### From Raw Data to Strategic Insights — Data Mining Mini Project

A complete **Sales Analytics System** that loads a real-world retail dataset, cleans it, builds RFM (Recency, Frequency, Monetary) features, applies **K-Means Clustering** to segment customers, and visualises the results in **5 different chart types**.

---

## Project Pipeline

```
Raw Dataset (Kaggle)
      ↓
Step 1 — Load Data          (step1_load_data.py)
      ↓
Step 2 — Clean & Build RFM  (step2_clean_data.py)
      ↓
Step 3 — K-Means Clustering (step3_kmeans_clustering.py)
      ↓
Step 4 — 5 Visualizations   (step4_visualize.py)
      ↓
Step 5 — Strategic Insights (step5_insights.py)
```

---

## Dataset

**Online Retail Dataset** from Kaggle:  
https://www.kaggle.com/datasets/vijayuv/onlineretail

Download `OnlineRetail.xlsx` and place it in the `data/` folder before running.

---

## Project Structure

```
sales-analytics-system/
│
├── data/
│   └── OnlineRetail.xlsx        ← place downloaded dataset here
│
├── outputs/                     ← auto-created when scripts run
│   ├── cleaned_data.csv
│   ├── rfm_table.csv
│   ├── rfm_clustered.csv
│   ├── segment_report.csv
│   ├── chart1_scatter.png
│   ├── chart2_bar.png
│   ├── chart3_pie_donut.png
│   ├── chart4_boxplot.png
│   └── chart5_3d_scatter.png
│
├── step1_load_data.py           ← load & inspect raw dataset
├── step2_clean_data.py          ← clean data + build RFM features
├── step3_kmeans_clustering.py   ← elbow method + K-Means (k=3)
├── step4_visualize.py           ← 5 chart types
├── step5_insights.py            ← strategic report
├── main.py                      ← run entire pipeline at once
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add the dataset
Place `OnlineRetail.xlsx` inside the `data/` folder.

### 3. Run the full pipeline
```bash
python main.py
```

Or run each step separately:
```bash
python step1_load_data.py
python step2_clean_data.py
python step3_kmeans_clustering.py
python step4_visualize.py
python step5_insights.py
```

---

## Data Cleaning Steps

| Step | Action |
|------|--------|
| 1 | Remove duplicate rows |
| 2 | Drop rows with missing CustomerID |
| 3 | Remove cancelled orders (InvoiceNo starting with 'C') |
| 4 | Remove rows with Quantity ≤ 0 or UnitPrice ≤ 0 |
| 5 | Create TotalPrice = Quantity × UnitPrice |
| 6 | Parse InvoiceDate to datetime |

---

## RFM Feature Engineering

| Feature | Description |
|---------|-------------|
| **Recency** | Days since last purchase (lower = more recent) |
| **Frequency** | Number of unique orders placed |
| **Monetary** | Total amount spent by the customer |

---

## K-Means Clustering

- Features standardised using `StandardScaler`
- Optimal **k=3** selected using Elbow Method and Silhouette Score
- Three customer segments identified:

| Segment | Description |
|---------|-------------|
| **High Value** | Frequent, high-spending, recently active customers |
| **Mid Tier** | Moderate spenders with growth potential |
| **Low Frequency** | Infrequent buyers at risk of churning |

---

## 5 Visualizations

| Chart | Type | What it shows |
|-------|------|---------------|
| Chart 1 | **Scatter Plot** | Frequency vs Monetary, coloured by cluster |
| Chart 2 | **Bar Chart** | Average Recency, Frequency, Monetary per segment |
| Chart 3 | **Pie & Donut** | Customer share and revenue share per segment |
| Chart 4 | **Box Plot** | Spread of Monetary and Recency per segment |
| Chart 5 | **3D Scatter Plot** | Full RFM view: Recency × Frequency × Monetary |

---

## Tools & Libraries

- **Python 3.x**
- **pandas** — data loading and preprocessing
- **numpy** — numerical operations
- **scikit-learn** — StandardScaler, KMeans, silhouette_score
- **matplotlib** — all 5 chart types including 3D
- **openpyxl** — reading Excel files
- **Google Colab** (optional) — for running in browser

---

## Results & Strategic Insights

- **High Value** customers: highest spend, most frequent, should be retained via loyalty programs
- **Mid Tier** customers: growth potential, respond to targeted discounts and bundles
- **Low Frequency** customers: at churn risk, need re-engagement campaigns

---

*Mini Project — Data Mining | K-Means Clustering*
