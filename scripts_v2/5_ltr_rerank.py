"""
Step 5: Use self-evaluation labels to learn personalized weights.
"""

import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score

# CONFIG 

BASE_DIR    = Path(__file__).parent.parent
EMB_DIR     = BASE_DIR / "embeddings_v2"
RESULTS_DIR = BASE_DIR / "results_v2"

TOP_N              = 10    # top photos to show in grid
TOP_PER_CLUSTER    = 4     # per cluster
DIVERSITY_THRESHOLD = 0.92  

# LOAD

print("Loading embeddings, taste profile, and self-evaluation labels...")

ig_clip  = np.load(EMB_DIR / "ig_clip.npy")
cr_clip  = np.load(EMB_DIR / "cr_clip.npy")
ig_qf    = np.load(EMB_DIR / "ig_quality.npy")
cr_qf    = np.load(EMB_DIR / "cr_quality.npy")

with open(EMB_DIR / "ig_paths.json") as f:
    ig_paths = json.load(f)
with open(EMB_DIR / "cr_paths.json") as f:
    cr_paths = json.load(f)
with open(EMB_DIR / "quality_feature_names.json") as f:
    feature_names = json.load(f)

with open(RESULTS_DIR / "taste_profile.pkl", "rb") as f:
    profile = pickle.load(f)

eval_file = RESULTS_DIR / "self_evaluation.json"
if not eval_file.exists():
    raise FileNotFoundError(
        "self_evaluation.json not found. Run 4_self_evaluate.py first."
    )
with open(eval_file) as f:
    eval_data = json.load(f)

print(f"  Instagram posts         : {len(ig_paths)}")
print(f"  Camera roll photos      : {len(cr_paths)}")
print(f"  Self-evaluation labels  : {len(eval_data)}")

# REBUILD FEATURE MATRIX FOR ALL CAMERA ROLL PHOTOS
# We need the same features that v2 used, plus CLIP-based similarity scores,
# all combined into a single feature vector per photo.

print("\nBuilding feature matrix...")

ig_clip_norm = normalize(ig_clip, norm="l2")
cr_clip_norm = normalize(cr_clip, norm="l2")

global_centroid   = profile["global_centroid"]
cluster_centroids = profile["cluster_centroids"]
qf_scaler         = profile["qf_scaler"]
ig_qf_mean        = profile["ig_qf_mean"]
N_CLUSTERS        = profile["n_clusters"]

# Similarity features
cr_global_sim    = cr_clip_norm @ global_centroid  
cr_cluster_sims  = cr_clip_norm @ cluster_centroids.T 
cr_max_sim       = cr_cluster_sims.max(axis=1) 
cr_mean_sim      = cr_cluster_sims.mean(axis=1)
cr_best_cluster  = cr_cluster_sims.argmax(axis=1) 

# Quality features (scaled relative to IG posts)
cr_qf_scaled = qf_scaler.transform(cr_qf)
cr_qf_dists  = np.abs(cr_qf_scaled - ig_qf_mean)
cr_qf_score  = 1.0 / (1.0 + cr_qf_dists.mean(axis=1))

# Build full feature matrix 
# Features: global_sim, max_cluster_sim, mean_cluster_sim, per-cluster sims,
#           quality score, raw quality features
feature_matrix = np.column_stack([
    cr_global_sim,              # 1 feature: global aesthetic match
    cr_max_sim,                 # 1 feature: best cluster match
    cr_mean_sim,                # 1 feature: avg cluster match
    cr_cluster_sims,            # N_CLUSTERS features: per-cluster sims
    cr_qf_score.reshape(-1,1),  # 1 feature: overall quality score
    cr_qf_scaled,               # n_quality features: individual quality dimensions
])

all_feature_names = (
    ["global_sim", "max_cluster_sim", "mean_cluster_sim"]
    + [f"cluster_{k}_sim" for k in range(N_CLUSTERS)]
    + ["quality_score"]
    + [f"qf_{n}" for n in feature_names]
)

print(f"  Feature vector dimension: {feature_matrix.shape[1]}")
print(f"  Features: {all_feature_names}")

# BUILD TRAINING SET FROM SELF-EVALUATION

print("\nBuilding training set from self-evaluation labels...")

# Map cr_paths to indices for quick lookup
path_to_cr_idx = {path: i for i, path in enumerate(cr_paths)}

X_train, y_train, labeled_indices = [], [], []
would_post_paths, skip_paths = [], []

for path, info in eval_data.items():
    cr_idx = path_to_cr_idx.get(path)
    if cr_idx is None:
        print(f"  [WARN] Path not found in camera roll: {Path(path).name}")
        continue
    X_train.append(feature_matrix[cr_idx])
    y_train.append(1 if info["would_post"] else 0)
    labeled_indices.append(cr_idx)
    if info["would_post"]:
        would_post_paths.append(path)
    else:
        skip_paths.append(path)

X_train = np.array(X_train)
y_train = np.array(y_train)

n_pos = y_train.sum()
n_neg = len(y_train) - n_pos
print(f"  Training labels — would_post: {n_pos}, skip: {n_neg}")

if n_pos < 2 or n_neg < 2:
    raise ValueError(
        f"Need at least 2 positive and 2 negative examples to train. "
        f"Got {n_pos} positive, {n_neg} negative. "
        f"Run 4_self_evaluate.py and label more photos."
    )

# TRAIN LOGISTIC REGRESSION (LTR) 
# With only 20 examples and ~15+ features, Logistic Regression with strong
# regularization is more appropriate than XGBoost (which needs more data).
# C=0.1 = strong regularization to prevent overfitting on 20 samples.
# class_weight='balanced' handles the imbalance if marked more "no" than "yes".

print("\nTraining personalized preference model (Logistic Regression with L2)...")

feat_scaler = StandardScaler()
X_train_scaled = feat_scaler.fit_transform(X_train)

# Cross-validation to check if the model is actually learning something
if len(X_train) >= 5:
    cv_scores = cross_val_score(
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000),
        X_train_scaled, y_train, cv=min(5, len(X_train) // 2), scoring="roc_auc"
    )
    print(f"  Cross-validation AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"  (0.5 = random, >0.6 = learning something real with {len(X_train)} samples)")

ltr_model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
ltr_model.fit(X_train_scaled, y_train)

# SCORE ALL CAMERA ROLL PHOTOS

print("\nScoring all camera roll photos with learned model...")
X_all_scaled = feat_scaler.transform(feature_matrix)
ltr_scores = ltr_model.predict_proba(X_all_scaled)[:, 1]  # P(would_post)

print(f"  Score range: [{ltr_scores.min():.3f}, {ltr_scores.max():.3f}]  "
      f"mean: {ltr_scores.mean():.3f}")

# DIVERSITY FILTER
# After ranking by score, filter out near-duplicate photos.
# Walk down the ranked list; skip any photo that's too similar to an already-selected one.

print(f"\nApplying diversity filter (similarity threshold: {DIVERSITY_THRESHOLD})...")

ranked_by_score = np.argsort(ltr_scores)[::-1]

selected_indices = []
selected_embeddings = []

for idx in ranked_by_score:
    emb = cr_clip_norm[idx]
    # Check similarity against all already-selected photos
    if selected_embeddings:
        sims = np.array(selected_embeddings) @ emb
        if sims.max() > DIVERSITY_THRESHOLD:
            continue  # too similar to something we already picked
    selected_indices.append(idx)
    selected_embeddings.append(emb)

print(f"  Before diversity filter: {len(ranked_by_score)} photos")
print(f"  After diversity filter : {len(selected_indices)} photos")
print(f"  (Photos removed as near-duplicates: {len(ranked_by_score) - len(selected_indices)})")

# BUILD RANKED RESULTS

# Compute v2-style style/quality scores for reference
def minmax_scale(arr):
    mn, mx = arr.min(), arr.max()
    return (arr - mn) / (mx - mn + 1e-9)

cr_style_score_v2 = 0.5 * minmax_scale(cr_global_sim) + 0.5 * minmax_scale(cr_max_sim)

ranked_results_v3 = []
for rank, idx in enumerate(selected_indices):
    ranked_results_v3.append({
        "rank": rank + 1,
        "path": cr_paths[idx],
        "ltr_score": round(float(ltr_scores[idx]), 4),
        "style_similarity": round(float(cr_style_score_v2[idx]), 4),
        "quality_score": round(float(cr_qf_score[idx]), 4),
        "best_cluster": int(cr_best_cluster[idx]),
        "diversity_filtered": False,
    })

with open(RESULTS_DIR / "ranked_v3.json", "w") as f:
    json.dump(ranked_results_v3, f, indent=2)

print(f"\nTop 10 recommendations (v3):")
print(f"  {'Rank':>4}  {'LTR':>6}  {'Style':>6}  {'Qual':>6}  {'Cluster':>7}  Filename")
print("  " + "─" * 65)
for r in ranked_results_v3[:10]:
    print(f"  #{r['rank']:>3}  {r['ltr_score']:>6.3f}  {r['style_similarity']:>6.3f}  "
          f"{r['quality_score']:>6.3f}  Style #{r['best_cluster']+1}  "
          f"{Path(r['path']).name}")

# FEATURE IMPORTANCE 

print("\nComputing feature importance...")
coefficients = ltr_model.coef_[0]
feat_importance = np.abs(coefficients)
sorted_feat_idx = np.argsort(feat_importance)[::-1]

top_n_feats = min(12, len(all_feature_names))
fig_fi, ax_fi = plt.subplots(figsize=(10, 5))
colors = ["#e74c3c" if coefficients[i] > 0 else "#3498db"
          for i in sorted_feat_idx[:top_n_feats]]
ax_fi.barh(
    range(top_n_feats),
    feat_importance[sorted_feat_idx[:top_n_feats]],
    color=colors, alpha=0.85
)
ax_fi.set_yticks(range(top_n_feats))
ax_fi.set_yticklabels([all_feature_names[i] for i in sorted_feat_idx[:top_n_feats]], fontsize=9)
ax_fi.set_xlabel("Feature Importance (|coefficient|)")
ax_fi.set_title("What the Model Learned About Your Preferences\n"
                "(red = higher value → more likely to post,  blue = higher value → less likely)",
                fontsize=11)
ax_fi.invert_yaxis()

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#e74c3c', alpha=0.85, label='More → more postable'),
    Patch(facecolor='#3498db', alpha=0.85, label='More → less postable'),
]
ax_fi.legend(handles=legend_elements, loc="lower right", fontsize=8)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "feature_importance_v3.png", dpi=150, bbox_inches="tight")
print(f"  Saved: feature_importance_v3.png")

# Print top features
print(f"\n  Most important features learned:")
for i in sorted_feat_idx[:6]:
    direction = "↑ prefer more" if coefficients[i] > 0 else "↓ prefer less"
    print(f"    {all_feature_names[i]:25s}  importance: {feat_importance[i]:.3f}  ({direction})")

# VISUALIZATION 1: TOP-N GRID 

def load_image(path, size=(300, 300)):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail(size, Image.LANCZOS)
        return img
    except Exception:
        return None

print(f"\nGenerating top-{TOP_N} recommendations grid (v3)...")

top_results = ranked_results_v3[:TOP_N]
fig, axes = plt.subplots(2, 5, figsize=(18, 9))
fig.suptitle(
    f"Top {TOP_N} Recommended Photos — v3 Model (Learned Preferences + Diversity Filter)",
    fontsize=13, fontweight="bold", y=1.01
)

for i, ax in enumerate(axes.flat):
    if i >= TOP_N:
        ax.axis("off")
        continue
    r = top_results[i]
    img = load_image(r["path"])
    if img:
        ax.imshow(img)
    ax.set_title(
        f"#{r['rank']}  score: {r['ltr_score']:.2f}\n"
        f"style: {r['style_similarity']:.2f}  qual: {r['quality_score']:.2f}",
        fontsize=8
    )
    ax.axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "top_recommendations_v3.png", dpi=150, bbox_inches="tight")
print(f"  Saved: top_recommendations_v3.png")

# VISUALIZATION 2: PER-CLUSTER

print("Generating per-cluster recommendations grid (v3, bug fixed)...")

# Build cluster → [ranked results] mapping, ordered by ltr_score
cluster_results = {k: [] for k in range(N_CLUSTERS)}
# Use diversity-filtered list to keep things clean
for r in ranked_results_v3:
    cluster_results[r["best_cluster"]].append(r)
# Each cluster list is already sorted by rank (which = ltr_score order)

ig_cluster_labels = profile["ig_cluster_labels"]

fig2, axes2 = plt.subplots(N_CLUSTERS * 2, TOP_PER_CLUSTER + 1, figsize=(16, N_CLUSTERS * 5))
fig2.suptitle(
    "Per-Style Recommendations (v3): Instagram Posts vs Model Suggestions\n"
    "(filtered by learned preference score, not just cluster similarity)",
    fontsize=11, fontweight="bold"
)

def load_thumb(path, size=(120, 120)):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail(size, Image.LANCZOS)
        return img
    except Exception:
        return None

for k in range(N_CLUSTERS):
    ig_in_cluster = [i for i, lbl in enumerate(ig_cluster_labels) if lbl == k]
    cr_for_cluster = cluster_results[k][:TOP_PER_CLUSTER]

    # Row 1: my actual Instagram posts for this aesthetic
    row_ig = k * 2
    axes2[row_ig, 0].text(
        0.5, 0.5, f"\nStyle #{k+1}\nPosts\n({len(ig_in_cluster)} total)",
        ha="center", va="center", fontsize=9, fontweight="bold",
        color="green", transform=axes2[row_ig, 0].transAxes
    )
    axes2[row_ig, 0].axis("off")

    for col, idx in enumerate(ig_in_cluster[:TOP_PER_CLUSTER]):
        ax = axes2[row_ig, col + 1]
        img = load_thumb(ig_paths[idx])
        if img:
            ax.imshow(img)
        ax.axis("off")
    for col in range(len(ig_in_cluster[:TOP_PER_CLUSTER]), TOP_PER_CLUSTER):
        axes2[row_ig, col + 1].axis("off")

    # Row 2: model recommendations for this style (filtered by LTR score)
    row_cr = k * 2 + 1
    n_candidates = (cr_best_cluster == k).sum()
    axes2[row_cr, 0].text(
        0.5, 0.5,
        f"★ Model\nRecommends\nStyle #{k+1}\n({n_candidates} candidates\nafter filter)",
        ha="center", va="center", fontsize=8, fontweight="bold",
        color="steelblue", transform=axes2[row_cr, 0].transAxes
    )
    axes2[row_cr, 0].axis("off")

    for col, r in enumerate(cr_for_cluster):
        ax = axes2[row_cr, col + 1]
        img = load_thumb(r["path"])
        if img:
            ax.imshow(img)
        ax.set_title(f"score: {r['ltr_score']:.2f}", fontsize=7)
        ax.axis("off")
    for col in range(len(cr_for_cluster), TOP_PER_CLUSTER):
        axes2[row_cr, col + 1].axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "per_cluster_v3.png", dpi=150, bbox_inches="tight")
print(f"  Saved: per_cluster_v3.png")

# SAVE MODEL

ltr_artifacts = {
    "ltr_model": ltr_model,
    "feat_scaler": feat_scaler,
    "feature_names": all_feature_names,
    "diversity_threshold": DIVERSITY_THRESHOLD,
    "n_training_samples": len(X_train),
    "cv_auc_mean": float(cv_scores.mean()) if len(X_train) >= 5 else None,
    "cv_auc_std": float(cv_scores.std()) if len(X_train) >= 5 else None,
}
with open(RESULTS_DIR / "ltr_model_v3.pkl", "wb") as f:
    pickle.dump(ltr_artifacts, f)

# SUMMARY

print("\n── v3 Pipeline Complete ─────────────────────────────────────────")
print(f"  Model trained on: {len(X_train)} labeled photos ({n_pos} would post, {n_neg} skip)")
if len(X_train) >= 5:
    print(f"  CV AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
print(f"  Diversity filter removed {len(ranked_by_score) - len(selected_indices)} near-duplicate photos")
print(f"\n  Files saved (all with _v3 suffix, v2 files untouched):")
for fname in [
    "ranked_v3.json",
    "top_recommendations_v3.png",
    "per_cluster_v3.png",
    "feature_importance_v3.png",
    "ltr_model_v3.pkl",
]:
    print(f"    results_v2/{fname}")
