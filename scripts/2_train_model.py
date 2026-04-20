"""
Step 2: Train a classifier on top of CLIP embeddings.
Uses Logistic Regression with class weighting to handle imbalance.
Saves the trained model and evaluation results.
"""

import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

# CONFIG

BASE_DIR    = Path(__file__).parent.parent
EMB_DIR     = BASE_DIR / "embeddings"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# LOAD DATA

print("Loading embeddings...")
ig_emb = np.load(EMB_DIR / "instagram_embeddings.npy")   # positives
cr_emb = np.load(EMB_DIR / "camera_roll_embeddings.npy") # negatives

# Labels: 1 = postable (Instagram), 0 = not postable (camera roll)
X = np.vstack([ig_emb, cr_emb])
y = np.array([1] * len(ig_emb) + [0] * len(cr_emb))

print(f"Positive examples (posted)    : {len(ig_emb)}")
print(f"Negative examples (not posted): {len(cr_emb)}")
print(f"Total                         : {len(X)}")
print(f"Class ratio                   : 1 : {len(cr_emb)/len(ig_emb):.1f}")

# MODEL
# class_weight="balanced" handles the imbalance automatically
# C=0.1 adds regularization (important with small datasets)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(
        C=0.1,
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# CROSS-VALIDATION
# With only 65 positives, I use 5-fold stratified CV
# cross_val_predict gives us out-of-fold predictions for honest evaluation

print("\nRunning 5-fold cross-validation...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_pred  = cross_val_predict(pipeline, X, y, cv=cv)
y_proba = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]

# METRICS

print("\n Classification Report")
report = classification_report(y, y_pred, target_names=["Not Postable", "Postable"])
print(report)

auc = roc_auc_score(y, y_proba)
print(f"ROC-AUC Score: {auc:.3f}")

# Save metrics
with open(RESULTS_DIR / "cv_metrics.json", "w") as f:
    json.dump({
        "roc_auc": round(auc, 4),
        "n_positive": int(len(ig_emb)),
        "n_negative": int(len(cr_emb)),
        "report": report
    }, f, indent=2)

# PLOTS

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Postability Classifier — Evaluation", fontsize=14, fontweight="bold")

# Confusion matrix
cm = confusion_matrix(y, y_pred)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
    xticklabels=["Not Postable", "Postable"],
    yticklabels=["Not Postable", "Postable"]
)
axes[0].set_title("Confusion Matrix (5-fold CV)")
axes[0].set_ylabel("True Label")
axes[0].set_xlabel("Predicted Label")

# ROC curve
fpr, tpr, _ = roc_curve(y, y_proba)
axes[1].plot(fpr, tpr, color="steelblue", lw=2, label=f"ROC curve (AUC = {auc:.2f})")
axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random baseline")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curve")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "evaluation_plots.png", dpi=150, bbox_inches="tight")
print(f"\nPlots saved to {RESULTS_DIR}/evaluation_plots.png")

# After evaluating with CV, train on the full dataset for the recommender

print("\nTraining final model on full dataset...")
pipeline.fit(X, y)

with open(RESULTS_DIR / "model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print(f"Model saved to {RESULTS_DIR}/model.pkl")
