import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import os

# Ensure outputs folder exists
os.makedirs("outputs", exist_ok=True)

# ------------------------------
# 1. Load Data
# ------------------------------
df = pd.read_csv("data/ifood_df.csv")  # Adjust filename if needed
print("✅ Data loaded successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# ------------------------------
# 2. Feature Selection (RFM-like)
# ------------------------------
features = ["Recency", "NumStorePurchases", "MntTotal"]

rfm = df[features].copy()
rfm = rfm.rename(columns={
    "NumStorePurchases": "Frequency",
    "MntTotal": "Monetary"
})

print("\n✅ Using features for segmentation:", rfm.columns.tolist())

# ------------------------------
# 3. Scaling
# ------------------------------
scaler = StandardScaler()
X = scaler.fit_transform(rfm)

# ------------------------------
# 4. Optimal K (Elbow + Silhouette)
# ------------------------------
sse = []
sil_scores = {}

K = range(2, 11)
for k in K:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    sse.append(km.inertia_)
    sil = silhouette_score(X, labels)
    sil_scores[k] = sil

# Plot Elbow Method
plt.figure(figsize=(6,4))
plt.plot(K, sse, 'bo-')
plt.xlabel("Number of clusters (k)")
plt.ylabel("SSE (Inertia)")
plt.title("Elbow Method for Optimal k")
plt.xticks(K)
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/elbow_method.png")
plt.close()

print("\n✅ Elbow Method plot saved: outputs/elbow_method.png")
print("Silhouette Scores by k:")
for k, score in sil_scores.items():
    print(f"  k={k}: {score:.3f}")

best_k = max(sil_scores, key=sil_scores.get)
print(f"\n✅ Best k by silhouette score: {best_k}")

# ------------------------------
# 5. Final KMeans Clustering
# ------------------------------
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
rfm['Cluster'] = kmeans.fit_predict(X)

print("\n✅ Clustering complete. Cluster counts:\n", rfm['Cluster'].value_counts())

# ------------------------------
# 6. Visualization
# ------------------------------
pca = PCA(2)
comps = pca.fit_transform(X)
rfm['PC1'] = comps[:, 0]
rfm['PC2'] = comps[:, 1]

plt.figure(figsize=(8,6))
plt.scatter(rfm['PC1'], rfm['PC2'], c=rfm['Cluster'], cmap='viridis', alpha=0.7)
plt.title(f"Customer Segments (PCA, k={best_k})")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.savefig("outputs/customer_segments_pca.png")
plt.close()

# Cluster summary
cluster_summary = rfm.groupby('Cluster').agg({
    'Recency':'mean',
    'Frequency':'mean',
    'Monetary':'mean'
}).round(1)

cluster_summary.to_csv("outputs/cluster_summary.csv")
print("\nCluster Summary:\n", cluster_summary)

# ------------------------------
# 7. Insights
# ------------------------------
print("\n📊 Insights:")
for cluster, row in cluster_summary.iterrows():
    print(f"\nCluster {cluster}:")
    print(f"  Avg Recency: {row['Recency']} days")
    print(f"  Avg Frequency: {row['Frequency']} store purchases")
    print(f"  Avg Monetary: {row['Monetary']} spent")
    if row['Frequency'] > cluster_summary['Frequency'].mean():
        print("  👉 Loyal customers – reward with loyalty benefits.")
    elif row['Recency'] > cluster_summary['Recency'].mean():
        print("  👉 At-risk customers – send re-engagement offers.")
    else:
        print("  👉 Moderate customers – nurture with promotions.")

print("\n✅ Analysis complete! Check the 'outputs' folder for elbow plot, PCA plot, and cluster summary.")
