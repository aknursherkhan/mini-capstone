"""
Step 1: Extract CLIP embeddings from Instagram posts and camera roll photos.
"""

import os
import json
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import clip

BASE_DIR         = Path(__file__).parent.parent   # mini_capstone/
INSTAGRAM_DIR    = BASE_DIR / "instagram_posts"   # positive examples
CAMERA_ROLL_DIR  = BASE_DIR / "camera_roll"       # negative examples
OUTPUT_DIR       = BASE_DIR / "embeddings"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# SETUP

OUTPUT_DIR.mkdir(exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

print("Loading CLIP model (ViT-B/32)...")
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()

# HELPERS

def collect_images(folder: Path) -> list:
    """Recursively collect all image paths from a folder."""
    paths = []
    for f in folder.rglob("*"):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
            paths.append(f)
    return sorted(paths)


def embed_images(image_paths: list, label: str):
    """Extract CLIP embeddings for a list of image paths."""
    embeddings, valid_paths = [], []
    print(f"\nEmbedding {len(image_paths)} {label} images...")
    for path in tqdm(image_paths):
        try:
            img = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = model.encode_image(img)
            embeddings.append(emb.cpu().numpy().flatten())
            valid_paths.append(str(path))
        except Exception as e:
            print(f"  [WARN] Skipped {path.name}: {e}")
    return np.array(embeddings), valid_paths

# MAIN

def main():
    # Collect paths
    ig_paths = collect_images(INSTAGRAM_DIR)
    cr_paths = collect_images(CAMERA_ROLL_DIR)

    print(f"Found {len(ig_paths)} Instagram (positive) images")
    print(f"Found {len(cr_paths)} camera roll (negative) images")

    if len(ig_paths) == 0:
        raise ValueError("No Instagram images found. Check INSTAGRAM_DIR path.")
    if len(cr_paths) == 0:
        raise ValueError("No camera roll images found. Check CAMERA_ROLL_DIR path.")

    # Extract embeddings
    ig_emb,  ig_valid  = embed_images(ig_paths,  "Instagram (positive)")
    cr_emb,  cr_valid  = embed_images(cr_paths,  "camera roll (negative)")

    # Save to disk
    print("\nSaving embeddings...")
    np.save(OUTPUT_DIR / "instagram_embeddings.npy",  ig_emb)
    np.save(OUTPUT_DIR / "camera_roll_embeddings.npy", cr_emb)

    with open(OUTPUT_DIR / "instagram_paths.json", "w") as f:
        json.dump(ig_valid, f, indent=2)
    with open(OUTPUT_DIR / "camera_roll_paths.json", "w") as f:
        json.dump(cr_valid, f, indent=2)

    # Summary
    print("\n Summary")
    print(f"  Instagram images embedded : {len(ig_valid)}")
    print(f"  Camera roll images embedded: {len(cr_valid)}")
    print(f"  Embedding dimension        : {ig_emb.shape[1]}")
    print(f"  Saved to                   : {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
