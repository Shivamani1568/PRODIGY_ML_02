"""
K-Means Customer Segmentation
Groups retail-store customers based on their purchase history (RFM-style features).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def generate_customer_data(n_per_segment=70):
    """Build a synthetic purchase-history dataset from 5 hidden customer types."""
    segments = {
        "VIP / Champions":      dict(recency=(15, 8),  freq=(28, 5),  monetary=(4200, 600)),
        "Loyal Regulars":       dict(recency=(35, 12), freq=(16, 4),  monetary=(1900, 350)),
        "Big-Ticket Rare":      dict(recency=(70, 20), freq=(5, 1.2), monetary=(2600, 500)),
        "New / Low Value":      dict(recency=(20, 10), freq=(3, 1.5), monetary=(280, 90)),
        "At-Risk / Lapsed":     dict(recency=(220, 45), freq=(6, 2),  monetary=(650, 200)),
    }

    rows = []
    cid = 1000
    for name, p in segments.items():
        recency = np.random.normal(*p["recency"], n_per_segment).clip(1, 365)
        freq = np.random.normal(*p["freq"], n_per_segment).clip(2, None).round()
        monetary = np.random.normal(*p["monetary"], n_per_segment).clip(50, None)
        for r, f, m in zip(recency, freq, monetary):
            rows.append({
                "CustomerID": cid,
                "Recency": round(r),
                "Frequency": int(f),
                "Monetary": round(m, 2),
                "AvgOrderValue": round(m / f, 2),
                "TrueSegment": name,
            })
            cid += 1

    df = pd.DataFrame(rows).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return df


def find_optimal_k(X, k_range=range(2, 9)):
    """Run elbow (inertia) and silhouette analysis to pick k.

    Also records the smallest cluster size for each k so we can reject
    solutions that only 'win' by isolating a couple of outliers.
    """
    inertias, silhouettes, min_sizes = [], [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, labels))
        min_sizes.append(np.bincount(labels).min())
    return list(k_range), inertias, silhouettes, min_sizes


def main():
    # 1. Data
    df = generate_customer_data()
    features = ["Recency", "Frequency", "Monetary", "AvgOrderValue"]
    X = df[features].values

    # 2. Scale (K-means is distance based -> features must be comparable)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Choose k -> highest silhouette, but ignore solutions whose smallest
    #    cluster is tiny (< 2% of customers): those are outlier traps, not segments.
    ks, inertias, silhouettes, min_sizes = find_optimal_k(X_scaled)
    min_allowed = 0.02 * len(df)
    candidates = [(s, k) for s, k, m in zip(silhouettes, ks, min_sizes)
                  if m >= min_allowed]
    best_k = max(candidates)[1]
    print(f"Best k by silhouette score (with min-size guard): {best_k}")

    # 4. Final model
    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    # 5. Cluster profile
    profile = df.groupby("Cluster")[features].mean().round(1)
    profile["Customers"] = df["Cluster"].value_counts().sort_index()
    print("\nCluster profiles (averages):")
    print(profile)

    # ---------- PLOTS ----------
    plt.style.use("seaborn-v0_8-whitegrid")

    # Plot 1: Elbow + Silhouette
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(ks, inertias, "o-", color="#2563eb", lw=2)
    ax[0].axvline(best_k, ls="--", color="#dc2626", alpha=.7)
    ax[0].set_title("Elbow Method (Inertia)")
    ax[0].set_xlabel("Number of clusters (k)")
    ax[0].set_ylabel("Inertia")

    ax[1].plot(ks, silhouettes, "o-", color="#16a34a", lw=2)
    ax[1].axvline(best_k, ls="--", color="#dc2626", alpha=.7,
                  label=f"chosen k = {best_k}")
    ax[1].set_title("Silhouette Score")
    ax[1].set_xlabel("Number of clusters (k)")
    ax[1].set_ylabel("Silhouette score")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig("01_choosing_k.png", dpi=130, bbox_inches="tight")
    plt.close()

    # Plot 2: PCA 2D scatter of clusters
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X_scaled)
    centers_pca = pca.transform(kmeans.cluster_centers_)

    plt.figure(figsize=(9, 7))
    palette = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2"]
    for c in sorted(df["Cluster"].unique()):
        mask = df["Cluster"] == c
        plt.scatter(pcs[mask, 0], pcs[mask, 1], s=45, alpha=.7,
                    color=palette[c % len(palette)], label=f"Cluster {c}")
    plt.scatter(centers_pca[:, 0], centers_pca[:, 1], s=320, marker="*",
                c="black", edgecolor="white", linewidth=1.2, label="Centroids")
    var = pca.explained_variance_ratio_ * 100
    plt.xlabel(f"PC 1 ({var[0]:.0f}% variance)")
    plt.ylabel(f"PC 2 ({var[1]:.0f}% variance)")
    plt.title("Customer Clusters (PCA projection)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_clusters_pca.png", dpi=130, bbox_inches="tight")
    plt.close()

    # Plot 3: Cluster profile bar charts
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, feat in zip(axes.ravel(), features):
        vals = profile[feat]
        bars = ax.bar(vals.index.astype(str), vals.values,
                       color=[palette[i % len(palette)] for i in vals.index])
        ax.set_title(f"Average {feat} by Cluster")
        ax.set_xlabel("Cluster")
        ax.bar_label(bars, fmt="%.0f", padding=3)
    plt.suptitle("Cluster Profiles", fontsize=15, y=1.0)
    plt.tight_layout()
    plt.savefig("03_cluster_profiles.png", dpi=130, bbox_inches="tight")
    plt.close()

    # Plot 4: Frequency vs Monetary, colored by cluster
    plt.figure(figsize=(9, 7))
    for c in sorted(df["Cluster"].unique()):
        mask = df["Cluster"] == c
        plt.scatter(df.loc[mask, "Frequency"], df.loc[mask, "Monetary"],
                    s=45, alpha=.7, color=palette[c % len(palette)],
                    label=f"Cluster {c}")
    plt.xlabel("Purchase Frequency (orders / year)")
    plt.ylabel("Monetary (total spend $)")
    plt.title("Frequency vs Total Spend by Cluster")
    plt.legend()
    plt.tight_layout()
    plt.savefig("04_frequency_vs_spend.png", dpi=130, bbox_inches="tight")
    plt.close()

    # 6. Save segmented data
    df.to_csv("customer_data_segmented.csv", index=False)
    print("\nSaved: customer_data_segmented.csv + 4 PNG charts")

    return df, profile


if __name__ == "__main__":
    main()