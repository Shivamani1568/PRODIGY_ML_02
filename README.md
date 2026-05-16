# PRODIGY_ML_02 — Customer Segmentation using K-Means

Machine Learning Task 02 — Prodigy InfoTech Internship.

Group retail-store customers into segments based on their purchase
history using the K-Means clustering algorithm.

## Dataset

A synthetic dataset of 350 customers generated inside the script
using RFM-style features: Recency, Frequency, Monetary, AvgOrderValue.

## Approach

1. Scale features with StandardScaler.
2. Choose k using the Elbow Method and Silhouette Score.
3. Fit K-Means (k = 5).
4. Profile and visualize each segment.

## Results

The algorithm recovered 348 of 350 customers (99.4%) into their
true underlying segments: VIP / Champions, Loyal Regulars,
Big-Ticket Rare, New / Low Value, and At-Risk / Lapsed.

## Visualizations

- 01_choosing_k.png — Elbow + Silhouette
- 02_clusters_pca.png — Clusters in 2D (PCA)
- 03_cluster_profiles.png — Average feature values per cluster
- 04_frequency_vs_spend.png — Frequency vs total spend

## How to Run

\`\`\`bash
python3 -m venv venv
source venv/bin/activate
pip install numpy pandas matplotlib scikit-learn
python task2.py
\`\`\`

## Author

Shivamani1568 — Prodigy InfoTech ML Internship
