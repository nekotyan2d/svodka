"""Run the current Base classifier locally."""
import argparse
import json
from pathlib import Path

from .paths import MODEL_DIR

LABELS = ["politics", "society", "business", "science", "technology", "sport", "entertainment", "health"]


def load(directory=MODEL_DIR, device="cpu"):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    directory = Path(directory)
    config = json.loads((directory / "encoder.json").read_text(encoding="utf8"))
    model = AutoModelForSequenceClassification.from_pretrained(
        directory / "encoder", local_files_only=True
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(directory / "encoder", local_files_only=True)
    if (config["labels"] != LABELS or len(config["thresholds"]) != len(LABELS)
            or [model.config.id2label[i] for i in range(model.config.num_labels)] != LABELS):
        raise ValueError(f"Incompatible labels or thresholds in {directory}")
    return model, tokenizer, config["thresholds"]


def encode(tokenizer, rows):
    return tokenizer([row["title"] for row in rows], [row.get("description") or "" for row in rows],
                     padding=True, truncation=True, max_length=128, return_tensors="pt")


def encoder_scores(model, tokenizer, rows):
    import numpy as np
    import torch

    if not rows:
        return np.empty((0, len(LABELS)), dtype=np.float32)
    with torch.inference_mode():
        return np.concatenate([
            model(**encode(tokenizer, rows[i:i + 32]).to(model.device)).logits.sigmoid().cpu().numpy()
            for i in range(0, len(rows), 32)
        ])


def load_predictor(directory=MODEL_DIR):
    """Load once on CPU and return a callable that classifies a list of articles."""
    import torch

    torch.set_num_threads(2)
    model, tokenizer, thresholds = load(directory)

    def predict(rows):
        probabilities = encoder_scores(model, tokenizer, rows)
        return [
            {label: round(float(score), 4) for label, score, threshold in
             zip(LABELS, scores, thresholds, strict=True) if score >= threshold}
            for scores in probabilities
        ]

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--results-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    if args.title.strip() or args.description.strip():
        result, = load_predictor(args.results_dir)([dict(title=args.title, description=args.description)])
    else:
        result = {}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
