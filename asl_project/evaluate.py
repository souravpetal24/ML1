"""
evaluate.py
-----------
Re-evaluates saved models on the held-out test files and saves a
confusion-matrix PNG for each task.
"""

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

from landmark_utils import load_dataset, normalize_landmarks

MODELS_DIR = Path("models")
DATA_DIR = Path("data")

TASKS = {
    "alphabet": DATA_DIR / "alphabet_testing_data.xlsx",
    "numbers":  DATA_DIR / "numbers_testing_data.xlsx",
}


def evaluate(task: str, test_path: Path):
    with open(MODELS_DIR / f"{task}_model.pkl", "rb") as f:
        bundle = pickle.load(f)

    X_raw, y = load_dataset(str(test_path))
    X = normalize_landmarks(X_raw)
    if bundle["uses_scaler"]:
        X = bundle["scaler"].transform(X)

    le = bundle["label_encoder"]
    y_enc = le.transform(y)
    preds = bundle["model"].predict(X)

    acc = accuracy_score(y_enc, preds)
    print(f"\n=== {task.upper()} ===")
    print(f"Model: {bundle['model_name']}")
    print(f"Test accuracy: {acc:.4f}\n")
    print(classification_report(
        y_enc, preds, target_names=le.classes_.tolist(),
        zero_division=0, digits=3,
    ))

    # Plot confusion matrix
    cm = confusion_matrix(y_enc, preds)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="magma")
    ax.set_xticks(range(len(le.classes_)))
    ax.set_yticks(range(len(le.classes_)))
    ax.set_xticklabels(le.classes_, rotation=45, ha="right")
    ax.set_yticklabels(le.classes_)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{task.title()} — Confusion Matrix ({acc*100:.1f}% test accuracy)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        fontsize=8,
                        color="white" if cm[i, j] < cm.max() * 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    out = MODELS_DIR / f"{task}_confusion.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix -> {out}")


def main():
    for task, path in TASKS.items():
        if (MODELS_DIR / f"{task}_model.pkl").exists() and path.exists():
            evaluate(task, path)


if __name__ == "__main__":
    main()
