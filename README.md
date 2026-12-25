# Customer Segmentation (Clustering)

## Internship Details
- **INTERN ID:** 7125 *(CodTech account ID — verify against your Offer Letter)*
- **FULL NAME:** M Mohamed Nufail
- **NO. OF WEEKS:** 4 Weeks *(verify against your Offer Letter)*
- **PROJECT NAME:** Customer Segmentation (Clustering)
- **DOMAIN:** Data Science Intern — CODTECH IT SOLUTIONS
- **PROJECT SCOPE:** Segment retail mall customers into actionable groups using K-Means clustering on Annual Income and Spending Score, determine the optimal number of clusters with the Elbow Method and Silhouette Score, profile each segment, and generate business-ready visualizations.

## Project Structure
```
task4-customer-segmentation-clustering/
├── data/
│   └── mall_customers.csv
├── outputs/
│   ├── segmented_customers.csv
│   ├── segment_summary.txt
│   ├── 01_elbow_and_silhouette.png
│   ├── 02_customer_segments.png
│   ├── 03_segment_profiles.png
│   └── 04_segment_counts.png
├── main.py
├── requirements.txt
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt
python main.py
```

## Outputs & Visualizations

### 1. Elbow Method & Silhouette Score
![Elbow and Silhouette](outputs/01_elbow_and_silhouette.png)

### 2. Customer Segments Scatter Plot
![Customer Segments](outputs/02_customer_segments.png)

### 3. Average Age & Spending Score per Segment
![Segment Profiles](outputs/03_segment_profiles.png)

### 4. Customer Distribution Across Segments
![Segment Counts](outputs/04_segment_counts.png)

## Methodology
1. Scales `Annual_Income_k$` and `Spending_Score` with `StandardScaler`.
2. Evaluates `k = 2..10` using Within-Cluster Sum of Squares (Inertia) and Silhouette Score.
3. Selects the optimal `k` maximizing Silhouette Score and assigns descriptive segment names (`VIP / High-Value`, `Affluent / Careful`, `Young / Impulsive`, `Budget-Conscious`, `Standard / Core`).
4. Exports the labeled dataset (`outputs/segmented_customers.csv`) and summary report (`outputs/segment_summary.txt`).
