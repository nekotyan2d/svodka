"""Train the first supervised Russian Base checkpoint from pretrained weights."""
import argparse
import json
from pathlib import Path

from ml.worker import classifier as inference
from ml.worker.classifier import LABELS

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import CHECKPOINTS_DIR, DATASETS_DIR, RUNS_DIR

PRETRAINED = CHECKPOINTS_DIR / "pretrained"
SEED = 741
# Tie breakers used by the original stage-one training run.
TRAINING_SEED_THRESHOLDS = [
    .6749999999999998, .5249999999999999, .5249999999999999, .7749999999999999,
    .6499999999999999, .47499999999999987, .6249999999999999, .32499999999999996,
]


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]


def targets(rows):
    return np.array([[label in row["labels"] for label in LABELS] for row in rows], dtype=np.float32)


def evaluate(truth, predicted):
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, average=None, zero_division=0)
    return dict(n=len(truth), macro=float(f1.mean()),
                micro=float(f1_score(truth, predicted, average="micro", zero_division=0)),
                classes={label: dict(precision=float(p), recall=float(r), f1=float(f), support=int(n))
                         for label, p, r, f, n in zip(LABELS, precision, recall, f1, support, strict=True)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR / "base-stage1-next")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    original = read_rows(DATASETS_DIR / "categories-v4.jsonl")
    additional = read_rows(DATASETS_DIR / "categories-v5-supplement.jsonl")
    training = [r for r in original + additional if r["split"] == "train"]
    validation = [r for r in original if r["split"] == "validation"]
    assert len({r["id"] for r in training + validation}) == len(training) + len(validation)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED)
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
        problem_type="multi_label_classification").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, fused=device == "cuda")
    truth = torch.tensor(targets(training), device=device)
    count = truth.sum(0)
    weights = ((len(training) - count) / count.clamp(min=1)).sqrt().clamp(.5, 4)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weights)
    validation_truth = targets(validation)
    rng = np.random.default_rng(SEED)
    best = -1
    grid = np.arange(.15, .96, .025)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(training))
        for offset in range(0, len(order), 16):
            ids = order[offset:offset + 16].tolist()
            inputs = inference.encode(tokenizer, [training[i] for i in ids]).to(device)
            optimizer.zero_grad()
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = loss_fn(model(**inputs).logits, truth[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        model.eval()
        scores = inference.encoder_scores(model, tokenizer, validation)
        thresholds = [float(max(grid, key=lambda threshold: (
            f1_score(validation_truth[:, i], scores[:, i] >= threshold, zero_division=0),
            -abs(threshold - reference)))) for i, reference in enumerate(TRAINING_SEED_THRESHOLDS)]
        score = evaluate(validation_truth, scores >= thresholds)["macro"]
        print(f"epoch {epoch}: validation macro-F1 {score:.4f}", flush=True)
        if score > best:
            best = score
            config = dict(labels=LABELS, thresholds=thresholds, epoch=epoch, learning_rate=2e-5,
                          taxonomy_version="2", max_length=128, seed=SEED, base=str(PRETRAINED),
                          model_version="rubert-base-stage1", validation_macro_f1=score,
                          base_revision=(PRETRAINED / "revision.txt").read_text().strip())
            model.save_pretrained(args.output_dir / "encoder")
            tokenizer.save_pretrained(args.output_dir / "encoder")
            (args.output_dir / "encoder.json").write_text(json.dumps(config, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
