"""
Step 2: Build a taste profile from Instagram posts.

What this does (and why it's better than v1's binary classifier):

CORE IDEA:
  Instead of treating camera roll photos as "not postable" negatives,
  the model learns WHAT I DO POST and scores camera roll photos by how similar they are to that profile.

SPECIFICALLY:
  1. Build a global taste centroid (mean of all my IG embeddings).
  2. Use KMeans to discover aesthetic clusters in my posts. Each cluster gets its own centroid.
  3. For each camera roll photo, compute:
     a. Cosine similarity to the global centroid
     b. Max cosine similarity across all cluster centroids
     c. A weighted quality score from the engineered features
  4. Combine these into a final postability score.
  5. Visualize the clusters
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
import pickle

# CONFIG

BASE_DIR    = Path(__file__).parent.parent
EMB_DIR     = BASE_DIR / "embeddings_v2"
RESULTS_DIR = BASE_DIR / "results_v2"
RESULTS_DIR.mkdir(exist_ok=True)

N_CLUSTERS  = 4    # How many aesthetic clusters to find

# Weights for combining similarity and quality signals.
SIMILARITY_WEIGHT = 0.65   # weight of visual style match
QUALITY_WEIGHT    = 0.35   # weight of image quality features

# LOAD

print("Loading embeddings and features...")

ig_clip  = np.load(EMB_DIR / "ig_clip.npy")
ig_qf    = np.load(EMB_DIR / "ig_quality.npy")
cr_clip  = np.load(EMB_DIR / "cr_clip.npy")
cr_qf    = np.load(EMB_DIR / "cr_quality.npy")

with open(EMB_DIR / "ig_paths.json") as f:
    ig_paths = json.load(f)
with open(EMB_DIR / "cr_paths.json") as f:
    cr_paths = json.load(f)
with open(EMB_DIR / "quality_feature_names.json") as f:
    feature_names = json.load(f)

print(f"Instagram posts (taste profile): {len(ig_paths)}")
print(f"Camera roll photos to score    : {len(cr_paths)}")

# NORMALIZE CLIP EMBEDDINGS
# L2-normalize so cosine similarity = dot product

ig_clip_norm = normalize(ig_clip, norm="l2")
cr_clip_norm = normalize(cr_clip, norm="l2")

# GLOBAL TASTE CENTROID

global_centroid = ig_clip_norm.mean(axis=0)
global_centroid = global_centroid / np.linalg.norm(global_centroid)
print(f"\nGlobal taste centroid computed from {len(ig_paths)} posts.")

# Cosine similarity of each camera roll photo to global centroid
cr_global_sim = cr_clip_norm @ global_centroid

# AESTHETIC CLUSTERS
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=20)
ig_cluster_labels = kmeans.fit_predict(ig_clip_norm)

# L2-normalize cluster centroids
cluster_centroids = normalize(kmeans.cluster_centers_, norm="l2")

# For each camera roll photo, cosine similarity to EACH cluster centroid
# Then take the max (a photo is postable if it matches ANY of my styles)
cr_cluster_sims = cr_clip_norm @ cluster_centroids.T   # shape: (n_cr, n_clusters)
cr_max_cluster_sim = cr_cluster_sims.max(axis=1)       # best cluster match

print(f"Cluster sizes: {[(ig_cluster_labels == k).sum() for k in range(N_CLUSTERS)]}")

# QUALITY SCORE

print("\nComputing quality scores...")
qf_scaler = StandardScaler()
qf_scaler.fit(ig_qf)   # fit on Instagram posts (their quality is the reference)

ig_qf_scaled = qf_scaler.transform(ig_qf)
cr_qf_scaled = qf_scaler.transform(cr_qf)

# Score = mean of quality features
ig_qf_mean = ig_qf_scaled.mean(axis=0)   # per-feature mean of posted photos

# Distance of each camera roll photo's quality features from my posted-photo average
cr_qf_dists = np.abs(cr_qf_scaled - ig_qf_mean)  # shape: (n_cr, n_features)
cr_qf_score = 1.0 / (1.0 + cr_qf_dists.mean(axis=1)) 

# COMBINED POSTABILITY SCORE 

def minmax_scale(arr):
    mn, mx = arr.min(), arr.max()
    if mx == mn:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)

cr_style_score = 0.5 * minmax_scale(cr_global_sim) + 0.5 * minmax_scale(cr_max_cluster_sim)
cr_final_score = SIMILARITY_WEIGHT * cr_style_score + QUALITY_WEIGHT * cr_qf_score

print("\nScore statistics:")
print(f"  Style score  — min: {cr_style_score.min():.3f}, max: {cr_style_score.max():.3f}, mean: {cr_style_score.mean():.3f}")
print(f"  Quality score — min: {cr_qf_score.min():.3f}, max: {cr_qf_score.max():.3f}, mean: {cr_qf_score.mean():.3f}")
print(f"  FINAL score  — min: {cr_final_score.min():.3f}, max: {cr_final_score.max():.3f}, mean: {cr_final_score.mean():.3f}")

# SAVE RESULTS

ranked_idx    = np.argsort(cr_final_score)[::-1]
ranked_paths  = [cr_paths[i] for i in ranked_idx]
ranked_scores = [float(cr_final_score[i]) for i in ranked_idx]
ranked_style  = [float(cr_style_score[i]) for i in ranked_idx]
ranked_qual   = [float(cr_qf_score[i]) for i in ranked_idx]

ranked_results = [
    {
        "rank": i + 1,
        "path": ranked_paths[i],
        "score": round(ranked_scores[i], 4),
        "style_similarity": round(ranked_style[i], 4),
        "quality_score": round(ranked_qual[i], 4),
    }
    for i in range(len(ranked_paths))
]

with open(RESULTS_DIR / "ranked_v2.json", "w") as f:
    json.dump(ranked_results, f, indent=2)

# Save model artifacts for Step 3
artifacts = {
    "global_centroid": global_centroid,
    "cluster_centroids": cluster_centroids,
    "ig_cluster_labels": ig_cluster_labels,
    "qf_scaler": qf_scaler,
    "ig_qf_mean": ig_qf_mean,
    "feature_names": feature_names,
    "n_clusters": N_CLUSTERS,
    "similarity_weight": SIMILARITY_WEIGHT,
    "quality_weight": QUALITY_WEIGHT,
}
with open(RESULTS_DIR / "taste_profile.pkl", "wb") as f:
    pickle.dump(artifacts, f)

print(f"\nTop 10 recommendations:")
for i in range(min(10, len(ranked_paths))):
    print(f"  #{i+1:2d}  score={ranked_scores[i]:.3f}  "
          f"(style={ranked_style[i]:.3f}, quality={ranked_qual[i]:.3f})  "
          f"{Path(ranked_paths[i]).name}")

# VISUALIZATION 1: AESTHETIC CLUSTERS

print("\nVisualizing aesthetic clusters in Instagram posts...")

def load_thumb(path, size=(120, 120)):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail(size, Image.LANCZOS)
        return img
    except Exception:
        return None

# Show up to 5 examples per cluster
n_per_cluster = 5
fig, axes = plt.subplots(N_CLUSTERS, n_per_cluster + 1, figsize=(16, N_CLUSTERS * 3))
fig.suptitle("Instagram Aesthetic — Discovered Clusters", fontsize=14, fontweight="bold")

for k in range(N_CLUSTERS):
    cluster_indices = np.where(ig_cluster_labels == k)[0]
    # Sort within cluster by similarity to cluster centroid
    sims = ig_clip_norm[cluster_indices] @ cluster_centroids[k]
    sorted_within = cluster_indices[np.argsort(sims)[::-1]]

    # Label column
    ax_label = axes[k, 0]
    ax_label.text(0.5, 0.5, f"Style\n#{k+1}\n({len(cluster_indices)} posts)",
                  ha="center", va="center", fontsize=11, fontweight="bold",
                  transform=ax_label.transAxes)
    ax_label.axis("off")

    for col, idx in enumerate(sorted_within[:n_per_cluster]):
        ax = axes[k, col + 1]
        img = load_thumb(ig_paths[idx])
        if img:
            ax.imshow(img)
        ax.axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "aesthetic_clusters.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {RESULTS_DIR}/aesthetic_clusters.png")

# VISUALIZATION 2: PCA of taste space

print("Visualizing taste space with PCA...")
all_clip = np.vstack([ig_clip_norm, cr_clip_norm])
pca = PCA(n_components=2, random_state=42)
all_2d = pca.fit_transform(all_clip)

ig_2d = all_2d[:len(ig_paths)]
cr_2d = all_2d[len(ig_paths):]

fig2, ax2 = plt.subplots(figsize=(10, 8))

# Color camera roll photos by their final score
sc = ax2.scatter(cr_2d[:, 0], cr_2d[:, 1], c=cr_final_score, cmap="YlOrRd",
                 alpha=0.6, s=30, zorder=2, label="Camera roll (colored by score)")
ax2.scatter(ig_2d[:, 0], ig_2d[:, 1], c="royalblue", alpha=0.8, s=60,
            marker="*", zorder=3, label="Instagram posts")

# Mark cluster centroids
centroids_2d = pca.transform(cluster_centroids)
ax2.scatter(centroids_2d[:, 0], centroids_2d[:, 1], c="blue", s=200,
            marker="X", zorder=4, label="Style cluster centers")

plt.colorbar(sc, ax=ax2, label="Postability Score")
ax2.set_title("Taste Space: Instagram Posts vs Camera Roll (PCA)", fontsize=13)
ax2.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
ax2.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
ax2.legend(fontsize=9)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "taste_space_pca.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {RESULTS_DIR}/taste_space_pca.png")

# VISUALIZATION 3: Score distribution

fig3, axes3 = plt.subplots(1, 3, figsize=(15, 4))
fig3.suptitle("Score Distributions", fontsize=13, fontweight="bold")

for ax, scores, title, color in zip(
    axes3,
    [cr_final_score, cr_style_score, cr_qf_score],
    ["Final Postability Score", "Style Similarity Score", "Quality Score"],
    ["steelblue", "coral", "green"]
):
    ax.hist(scores, bins=30, color=color, edgecolor="white", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel("Score")
    ax.set_ylabel("Number of Photos")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "score_distributions_v2.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {RESULTS_DIR}/score_distributions_v2.png")