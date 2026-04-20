"""
Step 3: Score and rank camera roll photos by predicted postability.
Outputs a visual grid showing top recommendations.
"""

import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from PIL import Image

# CONFIG 

BASE_DIR    = Path(__file__).parent.parent
EMB_DIR     = BASE_DIR / "embeddings"
RESULTS_DIR = BASE_DIR / "results"

TOP_N = 10   # How many top recommendations to show

# LOAD

print("Loading model and embeddings...")

with open(RESULTS_DIR / "model.pkl", "rb") as f:
    model = pickle.load(f)

cr_emb = np.load(EMB_DIR / "camera_roll_embeddings.npy")

with open(EMB_DIR / "camera_roll_paths.json") as f:
    cr_paths = json.load(f)

with open(EMB_DIR / "instagram_paths.json") as f:
    ig_paths = json.load(f)

# SCORE

print(f"Scoring {len(cr_paths)} camera roll photos...")
scores = model.predict_proba(cr_emb)[:, 1]   # probability of being "postable"

# Sort by score descending
ranked_indices = np.argsort(scores)[::-1]
ranked_paths   = [cr_paths[i] for i in ranked_indices]
ranked_scores  = [scores[i]   for i in ranked_indices]

# Save full ranked list
ranked_results = [
    {"rank": i+1, "path": ranked_paths[i], "score": round(float(ranked_scores[i]), 4)}
    for i in range(len(ranked_paths))
]
with open(RESULTS_DIR / "ranked_recommendations.json", "w") as f:
    json.dump(ranked_results, f, indent=2)

print(f"\nTop {TOP_N} recommendations:")
for i in range(TOP_N):
    print(f"  #{i+1:2d}  score={ranked_scores[i]:.3f}  {Path(ranked_paths[i]).name}")

# VISUALIZE: TOP RECOMMENDATIONS 

def load_image(path, size=(300, 300)):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail(size, Image.LANCZOS)
        return img
    except Exception:
        return None

print(f"\nGenerating top {TOP_N} recommendations grid...")
fig, axes = plt.subplots(2, 5, figsize=(18, 8))
fig.suptitle(
    f"Top {TOP_N} Recommended Photos from Camera Roll",
    fontsize=15, fontweight="bold", y=1.01
)

for i, ax in enumerate(axes.flat):
    if i >= TOP_N:
        ax.axis("off")
        continue
    img = load_image(ranked_paths[i])
    if img:
        ax.imshow(img)
    ax.set_title(f"#{i+1}  score: {ranked_scores[i]:.2f}", fontsize=10)
    ax.axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "top_recommendations.png", dpi=150, bbox_inches="tight")
print(f"Saved to {RESULTS_DIR}/top_recommendations.png")

# VISUALIZE: SCORE DISTRIBUTION 

print("Generating score distribution plot...")
fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.hist(scores, bins=30, color="steelblue", edgecolor="white", alpha=0.85)
ax2.axvline(x=0.5, color="red", linestyle="--", label="Decision threshold (0.5)")
ax2.set_xlabel("Postability Score", fontsize=12)
ax2.set_ylabel("Number of Photos", fontsize=12)
ax2.set_title("Distribution of Postability Scores — Camera Roll", fontsize=13)
ax2.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "score_distribution.png", dpi=150, bbox_inches="tight")
print(f"Saved to {RESULTS_DIR}/score_distribution.png")

# VISUALIZE: COMPARISON (posted vs recommended)

print("Generating comparison grid (posted vs recommended)...")
n_compare = 5

fig3 = plt.figure(figsize=(18, 8))
fig3.suptitle(
    "What I Posted vs. What the Model Recommends",
    fontsize=14, fontweight="bold"
)

gs = gridspec.GridSpec(2, n_compare, figure=fig3, hspace=0.4)

# Top row: sample of my actual posted photos
import random
sample_ig = random.sample(ig_paths, min(n_compare, len(ig_paths)))
for col, path in enumerate(sample_ig):
    ax = fig3.add_subplot(gs[0, col])
    img = load_image(path)
    if img:
        ax.imshow(img)
    if col == 0:
        ax.set_ylabel("✓ Actually\nPosted", fontsize=10, color="green", fontweight="bold")
    ax.set_title(Path(path).name[:20], fontsize=7)
    ax.axis("off")

# Bottom row: top model recommendations
for col in range(n_compare):
    ax = fig3.add_subplot(gs[1, col])
    img = load_image(ranked_paths[col])
    if img:
        ax.imshow(img)
    if col == 0:
        ax.set_ylabel(f"★ Model\nRecommends", fontsize=10, color="steelblue", fontweight="bold")
    ax.set_title(f"score: {ranked_scores[col]:.2f}", fontsize=9)
    ax.axis("off")

plt.savefig(RESULTS_DIR / "comparison_grid.png", dpi=150, bbox_inches="tight")
print(f"Saved to {RESULTS_DIR}/comparison_grid.png")

print("\ All outputs saved to results/")
print(f"  ranked_recommendations.json  — full ranked list")
print(f"  top_recommendations.png      — visual grid of top {TOP_N}")
print(f"  score_distribution.png       — histogram of all scores")
print(f"  comparison_grid.png          — posted vs recommended")
