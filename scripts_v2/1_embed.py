"""
Step 1: Extract CLIP embeddings from Instagram posts and camera roll photos.

What changed from v1:
- Same CLIP embedding extraction, but now I keep the two sets strictly SEPARATE.
  We no longer label camera_roll as "not postable", that was conceptually wrong.
  The camera roll is the SET TO SCORE, not a negative training set.
- We also save some basic image quality features alongside embeddings.
"""

import os
import json
import torch
import numpy as np
from PIL import Image, ImageStat
import cv2
from pathlib import Path
from tqdm import tqdm
import clip

# CONFIG

BASE_DIR         = Path(__file__).parent.parent
INSTAGRAM_DIR    = BASE_DIR / "instagram_posts"
CAMERA_ROLL_DIR  = BASE_DIR / "camera_roll"
OUTPUT_DIR       = BASE_DIR / "embeddings_v2"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# SETUP

OUTPUT_DIR.mkdir(exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

print("Loading CLIP model (ViT-B/32)...")
clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

# HELPERS

def collect_images(folder: Path) -> list:
    """Recursively collect all image paths."""
    paths = []
    for f in folder.rglob("*"):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
            paths.append(f)
    return sorted(paths)


def compute_quality_features(path: Path) -> dict:
    """
    Computes image quality/aesthetic features beyond CLIP embeddings.
    These capture things CLIP misses: sharpness, exposure, color richness.
    Returns a dict of scalar features.
    """
    try:
        pil_img = Image.open(path).convert("RGB")
        width, height = pil_img.size
        aspect_ratio = width / height

        # Sharpness through Laplacian variance
        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
        # Resize for speed
        cv_small = cv2.resize(cv_img, (256, 256))
        sharpness = cv2.Laplacian(cv_small, cv2.CV_64F).var()

        # Brightness and contrast from PIL
        stat = ImageStat.Stat(pil_img)
        # Mean brightness (across R, G, B channels)
        brightness = sum(stat.mean) / 3.0
        # Contrast (std dev across channels)
        contrast = sum(stat.stddev) / 3.0

        # Color saturation (through HSV conversion)
        hsv = cv2.cvtColor(np.array(pil_img.resize((128, 128))), cv2.COLOR_RGB2HSV)
        saturation = float(hsv[:, :, 1].mean())  # S channel mean

        # Rule-of-thirds proxy: is subject off-center?
        # I use the variance of a center crop vs full image brightness
        center_box = (width // 4, height // 4, 3 * width // 4, 3 * height // 4)
        center_crop = pil_img.crop(center_box)
        center_stat = ImageStat.Stat(center_crop)
        center_brightness = sum(center_stat.mean) / 3.0
        # A face/subject in center = higher center brightness difference from edges
        center_contrast_ratio = abs(center_brightness - brightness) / (brightness + 1e-6)

        # Approximate face presence through Haar cascade
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        small_gray = cv2.resize(cv_img, (320, 320))
        faces = face_cascade.detectMultiScale(small_gray, scaleFactor=1.1, minNeighbors=4)
        has_face = 1.0 if len(faces) > 0 else 0.0
        face_count = float(len(faces))

        return {
            "sharpness": float(sharpness),
            "brightness": float(brightness),
            "contrast": float(contrast),
            "saturation": float(saturation),
            "center_contrast_ratio": float(center_contrast_ratio),
            "has_face": has_face,
            "face_count": face_count,
            "aspect_ratio": float(aspect_ratio),
            "width": float(width),
            "height": float(height),
        }

    except Exception as e:
        print(f"  [WARN] Quality features failed for {path.name}: {e}")
        return {k: 0.0 for k in [
            "sharpness", "brightness", "contrast", "saturation",
            "center_contrast_ratio", "has_face", "face_count",
            "aspect_ratio", "width", "height"
        ]}


def embed_and_featurize(image_paths: list, label: str):
    """Extract CLIP embeddings + quality features for all images."""
    clip_embeddings = []
    quality_features = []
    valid_paths = []

    print(f"\nProcessing {len(image_paths)} {label} images...")
    for path in tqdm(image_paths):
        try:
            # CLIP embedding
            img_tensor = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = clip_model.encode_image(img_tensor)
            clip_embeddings.append(emb.cpu().numpy().flatten())

            # Quality features
            qf = compute_quality_features(path)
            quality_features.append(list(qf.values()))

            valid_paths.append(str(path))

        except Exception as e:
            print(f"  [WARN] Skipped {path.name}: {e}")

    return (
        np.array(clip_embeddings),
        np.array(quality_features),
        list(qf.keys()),   # feature names
        valid_paths
    )

# MAIN

def main():
    ig_paths = collect_images(INSTAGRAM_DIR)
    cr_paths = collect_images(CAMERA_ROLL_DIR)

    print(f"Found {len(ig_paths)} Instagram images")
    print(f"Found {len(cr_paths)} camera roll images")

    if len(ig_paths) == 0:
        raise ValueError("No Instagram images found. Check INSTAGRAM_DIR path.")
    if len(cr_paths) == 0:
        raise ValueError("No camera roll images found. Check CAMERA_ROLL_DIR path.")

    # Process Instagram posts (my taste profile source)
    ig_clip, ig_qf, feature_names, ig_valid = embed_and_featurize(ig_paths, "Instagram (taste profile)")

    # Process camera roll (photos to score)
    cr_clip, cr_qf, _, cr_valid = embed_and_featurize(cr_paths, "camera roll (to score)")

    # Save everything
    print("\nSaving embeddings and features...")
    np.save(OUTPUT_DIR / "ig_clip.npy",       ig_clip)
    np.save(OUTPUT_DIR / "ig_quality.npy",    ig_qf)
    np.save(OUTPUT_DIR / "cr_clip.npy",       cr_clip)
    np.save(OUTPUT_DIR / "cr_quality.npy",    cr_qf)

    with open(OUTPUT_DIR / "ig_paths.json", "w") as f:
        json.dump(ig_valid, f, indent=2)
    with open(OUTPUT_DIR / "cr_paths.json", "w") as f:
        json.dump(cr_valid, f, indent=2)
    with open(OUTPUT_DIR / "quality_feature_names.json", "w") as f:
        json.dump(feature_names, f, indent=2)

    print("\n Summary")
    print(f"  Instagram images processed : {len(ig_valid)}")
    print(f"  Camera roll images processed: {len(cr_valid)}")
    print(f"  CLIP embedding dimension   : {ig_clip.shape[1]}")
    print(f"  Quality features per image : {len(feature_names)}")
    print(f"    → {', '.join(feature_names)}")
    print(f"  Saved to                   : {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
