# Postability Scorer

A personalized photo recommendation system that learns your Instagram aesthetic from your posting history and ranks photos from your camera roll by how likely you are to post them.

## What it does

Everyone has thousands of photos sitting on their phone that never get posted. This model figures out which ones you'd actually want to post, based on what you've already shared on Instagram. Instead of ranking by generic image quality, it builds a personal aesthetic profile from your posts and scores your camera roll photos by how closely they match that profile.

## How it works

The pipeline has two versions. V1 (in `scripts/`) was my first attempt using binary classification, which turned out to be conceptually wrong. V2 (in `scripts_v2/`) is the final version using similarity-based ranking.

**V1 approach (deprecated):** Treated Instagram posts as "postable" (label 1) and camera roll photos as "not postable" (label 0). The problem is that camera roll photos aren't bad photos, they're just unposted. The model ended up learning file format differences between Instagram-compressed images and raw camera files rather than anything about aesthetic taste. ROC-AUC looked good (0.83) but only 2/10 recommendations felt right.

**V2 approach (current):** No binary labels. The model learns what your posts look like using CLIP embeddings, finds clusters of visual styles in your posting history using KMeans, and scores each camera roll photo by how closely it matches those clusters. Also uses six engineered quality features (sharpness, brightness, saturation, contrast, face detection, composition) normalized to your own posting standards, not some universal benchmark. Precision@10 = 0.60, compared to ~0.20 for v1.

## Project structure

```
mini_capstone/
├── results/              # v1 outputs
├── results_v2/           # v2 outputs: ranked list, visualizations, self-evaluation
├── scripts/              # v1 pipeline (kept for documentation purposes)
│   ├── 1_process_data.py
│   ├── 2_train_model.py
│   └── 3_recommend.py
└── scripts_v2/           # v2 pipeline (current)
    ├── 1_embed.py
    ├── 2_build_taste_profile.py
    ├── 3_recommend_v2.py
    ├── 4_self_evaluate.py
    ├── 4_self_evaluate_v3.py
    └── 5_ltr_rerank.py   # v3 experiment (learned re-ranker)
```

Note: `camera_roll/`, `instagram_posts/`, and `embeddings*/` folders are excluded from the repo via `.gitignore` since they contain personal photos and large binary files. You will need to supply your own data to run the pipeline.

## Setup

```bash
pip install torch torchvision
pip install git+https://github.com/openai/CLIP.git
pip install numpy pillow opencv-python scikit-learn matplotlib tqdm seaborn
```

Requires Python 3.8+. CLIP requires a compatible PyTorch version, check the [CLIP repo](https://github.com/openai/CLIP) for specifics.

## Running the pipeline

**Step 1: Organize your data**

Put your Instagram posts in `instagram_posts/` (subfolders by date are fine, the script scans recursively) and your camera roll photos in `camera_roll/`.

**Step 2: Extract embeddings and quality features**

```bash
python scripts_v2/1_embed.py
```

This takes a few minutes depending on how many photos you have. Saves everything to `embeddings_v2/`.

**Step 3: Build taste profile and score camera roll**

```bash
python scripts_v2/2_build_taste_profile.py
```

Outputs `results_v2/ranked_v2.json` with the full ranked list, plus three diagnostic plots.

**Step 4: Generate recommendation visualizations**

```bash
python scripts_v2/3_recommend_v2.py
```

Outputs the top-10 grid, per-cluster recommendations, and feature analysis charts.

**Step 5: Self-evaluation (optional but recommended)**

```bash
python scripts_v2/4_self_evaluate.py
```

Goes through your top 20 recommendations one by one and records which ones you'd actually post. Computes Precision@K.

## Results

My results with 65 Instagram posts and ~200 camera roll photos:

| Model | Precision@10 | Precision@20 |
|-------|-------------|-------------|
| v1 (binary classifier) | ~0.20 | ~0.20 |
| v2 (similarity + quality) | 0.60 | 0.60 |

V3 (`5_ltr_rerank.py`) trains a learned re-ranker on top of self-evaluation labels and adds a diversity filter to avoid near-duplicate recommendations. With only 20 labeled examples the re-ranker is likely to overfit, so v2 remains the recommended pipeline unless you have substantially more labeled data.

## Notes

- V1 scripts are kept in `scripts/` intentionally as documentation of the failed approach
- Tunable parameters are at the top of each script (number of clusters, similarity vs. quality weight, diversity threshold, etc.)
