"""
Step 3: Generate recommendations and a detailed evaluation report.

  1. Shows top-N recommended photos from my camera roll
  2. Compares them side-by-side with my actual Instagram posts
  3. Produces a per-cluster recommendation grid
     (showing what the model recommends for EACH of my aesthetic styles)
  4. Generates a self-evaluation report with feature analysis
  5. Saves everything for my Process Documentation

"""

import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from PIL import Image
import random

# CONFIG

BASE_DIR    = Path(__file__).parent.parent
EMB_DIR     = BASE_DIR / "embeddings_v2"
RESULTS_DIR = BASE_DIR / "results_v2"

TOP_N = 10   # top recommendations to show overall
TOP_PER_CLUSTER = 4   # top recommendations per cluster

# LOAD

print("Loading results...")

with open(RESULTS_DIR / "ranked_v2.json") as f:
    ranked = json.load(f)

with open(RESULTS_DIR / "taste_profile.pkl", "rb") as f:
    profile = pickle.load(f)

with open(EMB_DIR / "ig_paths.json") as f:
    ig_paths = json.load(f)
with open(EMB_DIR / "cr_paths.json") as f:
    cr_paths = json.load(f)

cr_clip  = np.load(EMB_DIR / "cr_clip.npy")
ig_clip  = np.load(EMB_DIR / "ig_clip.npy")
cr_qf    = np.load(EMB_DIR / "cr_quality.npy")
ig_qf    = np.load(EMB_DIR / "ig_quality.npy")

from sklearn.preprocessing import normalize
cr_clip_norm = normalize(cr_clip, norm="l2")
ig_clip_norm = normalize(ig_clip, norm="l2")

cluster_centroids  = profile["cluster_centroids"]
ig_cluster_labels  = profile["ig_cluster_labels"]
feature_names      = profile["feature_names"]
N_CLUSTERS         = profile["n_clusters"]

# Cluster assignments for camera roll photos
cr_cluster_sims = cr_clip_norm @ cluster_centroids.T
cr_best_cluster = cr_cluster_sims.argmax(axis=1)

# HELPERS

def load_image(path, size=(300, 300)):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail(size, Image.LANCZOS)
        return img
    except Exception:
        return None

# VISUALIZATION 1: TOP-N RECOMMENDATIONS

print(f"\nGenerating top-{TOP_N} recommendations grid...")

top_paths  = [r["path"]  for r in ranked[:TOP_N]]
top_scores = [r["score"] for r in ranked[:TOP_N]]
top_style  = [r["style_similarity"] for r in ranked[:TOP_N]]
top_qual   = [r["quality_score"]    for r in ranked[:TOP_N]]

fig, axes = plt.subplots(2, 5, figsize=(18, 9))
fig.suptitle(
    f"Top {TOP_N} Recommended Photos from Camera Roll (v2 Model)",
    fontsize=14, fontweight="bold", y=1.01
)

for i, ax in enumerate(axes.flat):
    if i >= TOP_N:
        ax.axis("off")
        continue
    img = load_image(top_paths[i])
    if img:
        ax.imshow(img)
    ax.set_title(
        f"#{i+1}  score: {top_scores[i]:.2f}\n"
        f"style: {top_style[i]:.2f}  quality: {top_qual[i]:.2f}",
        fontsize=8
    )
    ax.axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "top_recommendations_v2.png", dpi=150, bbox_inches="tight")
print(f"  Saved: top_recommendations_v2.png")

# VISUALIZATION 2: PER-CLUSTER RECOMMENDATIONS

print("Generating per-cluster recommendations grid...")

fig2, axes2 = plt.subplots(
    N_CLUSTERS * 2,
    max(4, TOP_PER_CLUSTER) + 1,
    figsize=(18, N_CLUSTERS * 6)
)
fig2.suptitle(
    "Per-Style Recommendations: Instagram Posts vs What Model Recommends",
    fontsize=13, fontweight="bold"
)

for k in range(N_CLUSTERS):
    # My actual posts in this cluster
    ig_in_cluster = [i for i, lbl in enumerate(ig_cluster_labels) if lbl == k]
    sample_ig = ig_in_cluster[:TOP_PER_CLUSTER]

    # Camera roll photos best matching this cluster
    cr_in_cluster = np.where(cr_best_cluster == k)[0]
    # Sort by score within this cluster
    cluster_scores = np.array([ranked[i]["score"] for i in range(len(cr_paths))])

    # Get indices of cr photos in this cluster sorted by their final score
    all_ranked_indices = [r["rank"] - 1 for r in ranked]  # original cr index by rank
    cr_for_cluster = [idx for idx in all_ranked_indices if cr_best_cluster[idx] == k]
    top_cr_for_cluster = cr_for_cluster[:TOP_PER_CLUSTER]

    # Row 1: my actual posts for this style
    row_ig = k * 2
    axes2[row_ig, 0].text(
        0.5, 0.5, f"\nStyle #{k+1}\nPosts\n({len(ig_in_cluster)} total)",
        ha="center", va="center", fontsize=9, fontweight="bold",
        color="green", transform=axes2[row_ig, 0].transAxes
    )
    axes2[row_ig, 0].axis("off")

    for col, idx in enumerate(sample_ig[:TOP_PER_CLUSTER]):
        ax = axes2[row_ig, col + 1]
        img = load_image(ig_paths[idx])
        if img:
            ax.imshow(img)
        ax.set_title(Path(ig_paths[idx]).name[:18], fontsize=6)
        ax.axis("off")

    for col in range(len(sample_ig), TOP_PER_CLUSTER):
        axes2[row_ig, col + 1].axis("off")

    # Row 2: camera roll recommendations for this style
    row_cr = k * 2 + 1
    axes2[row_cr, 0].text(
        0.5, 0.5, f"★ Model\nRecommends\nfor Style #{k+1}\n({len(cr_in_cluster)} candidates)",
        ha="center", va="center", fontsize=9, fontweight="bold",
        color="steelblue", transform=axes2[row_cr, 0].transAxes
    )
    axes2[row_cr, 0].axis("off")

    for col, idx in enumerate(top_cr_for_cluster[:TOP_PER_CLUSTER]):
        ax = axes2[row_cr, col + 1]
        img = load_image(cr_paths[idx])
        if img:
            ax.imshow(img)
        score = ranked[all_ranked_indices.index(idx)]["score"] if idx in all_ranked_indices else 0.0
        ax.set_title(f"score: {ranked[idx]['score']:.2f}" if idx < len(ranked) else "?", fontsize=7)
        ax.axis("off")

    for col in range(len(top_cr_for_cluster), TOP_PER_CLUSTER):
        axes2[row_cr, col + 1].axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "per_cluster_recommendations.png", dpi=150, bbox_inches="tight")
print(f"  Saved: per_cluster_recommendations.png")

# VISUALIZATION 3: FEATURE ANALYSIS for top photos

print("Generating feature analysis for top recommendations...")

n_show = min(6, TOP_N)
fig3, axes3 = plt.subplots(2, n_show, figsize=(18, 6))
fig3.suptitle(
    "Feature Analysis: Why the Model Recommends These Photos",
    fontsize=12, fontweight="bold"
)

# Get quality features for top photos and for ig average
qf_scaler = profile["qf_scaler"]
ig_qf_mean_raw = ig_qf.mean(axis=0)  # raw (unscaled) ig mean

# Map ranked paths back to cr indices
path_to_idx = {path: i for i, path in enumerate(cr_paths)}

for col in range(n_show):
    path = top_paths[col]
    cr_idx = path_to_idx.get(path, 0)
    features = cr_qf[cr_idx]

    # Top row: image
    ax_img = axes3[0, col]
    img = load_image(path)
    if img:
        ax_img.imshow(img)
    ax_img.set_title(f"#{col+1}  score: {top_scores[col]:.2f}", fontsize=9)
    ax_img.axis("off")

    # Bottom row: bar chart comparing this photo's features to my IG average
    ax_bar = axes3[1, col]
    selected_features = ["sharpness", "brightness", "saturation", "contrast", "has_face"]
    sel_idx = [feature_names.index(f) for f in selected_features if f in feature_names]
    sel_names = [feature_names[i] for i in sel_idx]

    photo_vals = features[sel_idx]
    ig_avg_vals = ig_qf_mean_raw[sel_idx]

    # Normalize both to 0-1 range using ig stats for readability
    max_vals = ig_qf.max(axis=0)[sel_idx]
    max_vals = np.where(max_vals == 0, 1, max_vals)
    photo_norm = photo_vals / max_vals
    ig_norm = ig_avg_vals / max_vals

    x = np.arange(len(sel_names))
    width = 0.35
    ax_bar.bar(x - width/2, photo_norm, width, label="This photo", color="coral", alpha=0.8)
    ax_bar.bar(x + width/2, ig_norm, width, label="IG avg", color="steelblue", alpha=0.8)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([n[:8] for n in sel_names], rotation=45, fontsize=6)
    ax_bar.set_ylim(0, 1.2)
    if col == 0:
        ax_bar.legend(fontsize=6)
    ax_bar.tick_params(axis='y', labelsize=6)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "feature_analysis.png", dpi=150, bbox_inches="tight")
print(f"  Saved: feature_analysis.png")


print("\n Full Recommendation Summary")
print(f"{'Rank':>4}  {'Score':>6}  {'Style':>6}  {'Qual':>6}  {'Cluster':>7}  Filename")
print("─" * 70)

for r in ranked[:20]:
    cr_idx = path_to_idx.get(r["path"], -1)
    cluster = cr_best_cluster[cr_idx] + 1 if cr_idx >= 0 else "?"
    print(
        f"  #{r['rank']:>3}  {r['score']:>6.3f}  {r['style_similarity']:>6.3f}  "
        f"{r['quality_score']:>6.3f}  Style #{cluster}  {Path(r['path']).name}"
    )

print("\nCluster Statistics")
for k in range(N_CLUSTERS):
    n_ig = (ig_cluster_labels == k).sum()
    n_cr = (cr_best_cluster == k).sum()
    avg_score = np.mean([r["score"] for r in ranked
                         if cr_best_cluster[path_to_idx.get(r["path"], 0)] == k])
    print(f"  Style #{k+1}: {n_ig:3d} Instagram posts | {n_cr:4d} camera roll photos | "
          f"avg score: {avg_score:.3f}")

print("\nFiles saved")
for fname in [
    "ranked_v2.json",
    "top_recommendations_v2.png",
    "per_cluster_recommendations.png",
    "feature_analysis.png",
    "aesthetic_clusters.png",
    "taste_space_pca.png",
    "score_distributions_v2.png",
    "taste_profile.pkl",
]:
    print(f"  {RESULTS_DIR}/{fname}")

