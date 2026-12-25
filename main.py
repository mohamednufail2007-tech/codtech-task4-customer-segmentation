"""
CODTECH IT SOLUTIONS - Data Science Internship
Task 4: Customer Segmentation (Clustering)

Segments mall customers using K-Means clustering (pure NumPy/Pandas/Seaborn):
- Generates a realistic customer dataset (Age, Gender, Annual Income, Spending Score)
- Finds optimal cluster count using Elbow Method (Inertia) and Silhouette Score
- Fits K-Means++ clustering and labels actionable customer segments
- Exports segmented dataset, cluster profiles, and 4 publication-quality charts
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="tab10")


def generate_customers(path: str, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    archetypes = [
        (26, 6, 20, 8, 45, 55),   # Budget-Conscious
        (26, 6, 78, 9, 26, 55),   # Young / Impulsive
        (55, 10, 50, 8, 42, 80),  # Standard / Core
        (88, 12, 82, 9, 32, 60),  # VIP / High-Value
        (88, 12, 18, 8, 41, 50),  # Affluent / Careful
    ]
    rows, cid = [], 1
    for inc_m, inc_s, sp_m, sp_s, age_m, cnt in archetypes:
        income = np.clip(rng.normal(inc_m, inc_s, cnt), 15, 140).round(0).astype(int)
        spend = np.clip(rng.normal(sp_m, sp_s, cnt), 1, 99).round(0).astype(int)
        age = np.clip(rng.normal(age_m, 10, cnt), 18, 70).round(0).astype(int)
        gender = rng.choice(["Female", "Male"], size=cnt, p=[0.56, 0.44])
        for g, a, inc, sp in zip(gender, age, income, spend):
            rows.append({
                "CustomerID": cid,
                "Gender": g,
                "Age": a,
                "Annual_Income_k$": inc,
                "Spending_Score": sp,
            })
            cid += 1
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.to_csv(path, index=False)
    return df


def kmeans_plusplus(X: np.ndarray, k: int, n_init: int = 8, max_iter: int = 200, seed: int = 42):
    rng = np.random.default_rng(seed)
    best_inertia = np.inf
    best_labels, best_centers = None, None
    n = len(X)
    for _ in range(n_init):
        centers = [X[rng.integers(n)]]
        for _ in range(1, k):
            d2 = np.min(np.linalg.norm(X[:, None, :] - np.array(centers)[None, :, :], axis=2) ** 2, axis=1)
            probs = d2 / d2.sum()
            centers.append(X[rng.choice(n, p=probs)])
        centers = np.array(centers)
        for _ in range(max_iter):
            dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)
            new_centers = np.array([
                X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
                for j in range(k)
            ])
            if np.allclose(new_centers, centers):
                break
            centers = new_centers
        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()
    return best_labels, best_centers, best_inertia


def silhouette_score_np(X: np.ndarray, labels: np.ndarray) -> float:
    n = len(X)
    dmat = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return 0.0
    sil = np.zeros(n)
    for i in range(n):
        own = labels == labels[i]
        a = dmat[i, own].sum() / max(own.sum() - 1, 1)
        b = min(dmat[i, labels == c].mean() for c in unique_labels if c != labels[i])
        sil[i] = (b - a) / max(a, b, 1e-9)
    return float(sil.mean())


def main() -> None:
    df = generate_customers(os.path.join(DATA_DIR, "mall_customers.csv"))
    features = ["Annual_Income_k$", "Spending_Score"]
    X_raw = df[features].to_numpy(dtype=float)
    mean, std = X_raw.mean(axis=0), X_raw.std(axis=0)
    X_scaled = (X_raw - mean) / std

    k_range = list(range(2, 11))
    inertias, silhouettes = [], []
    for k in k_range:
        labels, _, inertia = kmeans_plusplus(X_scaled, k=k)
        inertias.append(inertia)
        silhouettes.append(silhouette_score_np(X_scaled, labels))

    best_k = k_range[int(np.argmax(silhouettes))]
    best_sil = max(silhouettes)
    labels, centers_scaled, _ = kmeans_plusplus(X_scaled, k=best_k, n_init=12)
    df["Cluster"] = labels

    profile = df.groupby("Cluster")[["Age", "Annual_Income_k$", "Spending_Score"]].mean().round(1)
    med_inc = df["Annual_Income_k$"].median()
    med_sp = df["Spending_Score"].median()
    label_map = {}
    for cid, row in profile.iterrows():
        inc, sp = row["Annual_Income_k$"], row["Spending_Score"]
        if inc >= med_inc and sp >= med_sp:
            label_map[cid] = "VIP / High-Value"
        elif inc >= med_inc and sp < med_sp:
            label_map[cid] = "Affluent / Careful"
        elif inc < med_inc and sp >= med_sp:
            label_map[cid] = "Young / Impulsive"
        elif inc < med_inc * 0.75 and sp < med_sp * 0.75:
            label_map[cid] = "Budget-Conscious"
        else:
            label_map[cid] = "Standard / Core"

    df["Segment"] = df["Cluster"].map(label_map)
    df.to_csv(os.path.join(OUT_DIR, "segmented_customers.csv"), index=False)

    seg_summary = df.groupby(["Cluster", "Segment"]).agg(
        Count=("CustomerID", "count"),
        Avg_Age=("Age", "mean"),
        Avg_Income_k=("Annual_Income_k$", "mean"),
        Avg_Spending_Score=("Spending_Score", "mean"),
    ).round(1)

    lines = [
        "=== CUSTOMER SEGMENTATION (K-MEANS CLUSTERING) ===",
        f"Total Customers: {len(df)}",
        f"Optimal Clusters (by Silhouette Score): k = {best_k}",
        f"Best Silhouette Score: {best_sil:.4f}",
        "",
        "--- Cluster Evaluation (k=2..10) ---",
    ]
    for k, iner, sil in zip(k_range, inertias, silhouettes):
        lines.append(f"k={k:2d} | Inertia={iner:7.2f} | Silhouette={sil:.4f}")
    lines += [
        "",
        "--- Customer Segment Profiles ---",
        seg_summary.to_string(),
    ]
    with open(os.path.join(OUT_DIR, "segment_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Plot 1: Elbow Method & Silhouette Score
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(k_range, inertias, marker="o", linewidth=2)
    axes[0].set_title("Elbow Method (Inertia vs k)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")

    axes[1].plot(k_range, silhouettes, marker="s", color="darkorange", linewidth=2)
    axes[1].axvline(best_k, color="red", linestyle="--", label=f"Optimal k={best_k}")
    axes[1].set_title("Silhouette Score vs k", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "01_elbow_and_silhouette.png"), dpi=150)
    plt.close(fig)

    # Plot 2: Customer Segments Scatter Plot
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=df, x="Annual_Income_k$", y="Spending_Score", hue="Segment", s=70, alpha=0.88, ax=ax)
    centers = centers_scaled * std + mean
    ax.scatter(centers[:, 0], centers[:, 1], s=260, c="black", marker="X", label="Centroids", zorder=5)
    ax.set_title("Customer Segments (Annual Income vs Spending Score)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1–100)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "02_customer_segments.png"), dpi=150)
    plt.close(fig)

    # Plot 3: Average Age & Spending Score per Segment
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    seg_plot = df.groupby("Segment")[["Age", "Spending_Score"]].mean().reset_index()
    sns.barplot(data=seg_plot, x="Segment", y="Age", hue="Segment", legend=False, ax=axes[0])
    axes[0].set_title("Average Age per Segment", fontsize=12, fontweight="bold")
    plt.setp(axes[0].get_xticklabels(), rotation=20, ha="right")

    sns.barplot(data=seg_plot, x="Segment", y="Spending_Score", hue="Segment", legend=False, ax=axes[1])
    axes[1].set_title("Average Spending Score per Segment", fontsize=12, fontweight="bold")
    plt.setp(axes[1].get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "03_segment_profiles.png"), dpi=150)
    plt.close(fig)

    # Plot 4: Customer Count per Segment
    fig, ax = plt.subplots(figsize=(8, 4.8))
    counts = df["Segment"].value_counts()
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, legend=False, ax=ax)
    ax.set_title("Customer Distribution Across Segments", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Customers")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "04_segment_counts.png"), dpi=150)
    plt.close(fig)

    print(f"Customer segmentation complete! Optimal k={best_k}, Silhouette={best_sil:.4f}")


if __name__ == "__main__":
    main()
