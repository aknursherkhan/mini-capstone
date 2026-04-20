"""
Step 4: Qualitative Self-Evaluation
"""

import json
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("TkAgg")

# CONFIG

BASE_DIR    = Path(__file__).parent.parent
RESULTS_DIR = BASE_DIR / "results_v2"
EVAL_FILE   = RESULTS_DIR / "self_evaluation.json"
TOP_K       = 20  # how many top recommendations to evaluate

# LOAD

with open(RESULTS_DIR / "ranked_v2.json") as f:
    ranked = json.load(f)

if EVAL_FILE.exists():
    with open(EVAL_FILE) as f:
        eval_results = json.load(f)
    print(f"Resuming evaluation ({len(eval_results)} photos already evaluated).")
else:
    eval_results = {}

# EVALUATION LOOP

to_evaluate = ranked[:TOP_K]

print(f"\n Postability Self-Evaluation")
print(f"You will be shown the top {TOP_K} recommended photos.")
print(f"For each, press Y (would post) or N (would not post), then Enter.")
print(f"Press Ctrl+C to stop and save your progress.\n")

try:
    for item in to_evaluate:
        path = item["path"]
        rank = item["rank"]

        if path in eval_results:
            continue   # Already evaluated

        # Show the image
        try:
            img = Image.open(path).convert("RGB")
            plt.figure(figsize=(5, 5))
            plt.imshow(img)
            plt.title(
                f"#{rank}  score={item['score']:.3f}  "
                f"style={item['style_similarity']:.3f}  quality={item['quality_score']:.3f}",
                fontsize=10
            )
            plt.axis("off")
            plt.tight_layout()
            plt.show(block=False)
            plt.pause(0.5)
        except Exception as e:
            print(f"  (Could not display image: {e})")

        # Get user verdict
        while True:
            answer = input(f"#{rank} — Would you post this? (y/n): ").strip().lower()
            if answer in ("y", "n", "yes", "no"):
                would_post = answer in ("y", "yes")
                eval_results[path] = {
                    "rank": rank,
                    "score": item["score"],
                    "would_post": would_post
                }
                plt.close("all")
                break
            else:
                print("  Please enter y or n.")

except KeyboardInterrupt:
    print("\nStopped early. Progress saved.")

# SAVE AND REPORT

with open(EVAL_FILE, "w") as f:
    json.dump(eval_results, f, indent=2)

# Compute precision metrics
evaluated = list(eval_results.values())
if evaluated:
    evaluated.sort(key=lambda x: x["rank"])

    print(f"\n── Evaluation Results ────────────────────────────────────────")
    print(f"Photos evaluated: {len(evaluated)}")
    would_post_count = sum(1 for e in evaluated if e["would_post"])
    print(f"Would post: {would_post_count}/{len(evaluated)} = {would_post_count/len(evaluated)*100:.1f}%")

    # Precision at different K values
    print(f"\nPrecision@K (fraction of top K you'd actually post):")
    for k in [5, 10, 15, 20]:
        topk = [e for e in evaluated if e["rank"] <= k]
        if topk:
            prec = sum(1 for e in topk if e["would_post"]) / len(topk)
            print(f"  Precision@{k:2d}: {prec:.2f}  ({sum(1 for e in topk if e['would_post'])}/{len(topk)})")

    print(f"\nResults saved to: {EVAL_FILE}")
else:
    print("No evaluations recorded yet.")
