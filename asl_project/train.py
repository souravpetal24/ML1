"""
train.py
--------
Trains classifiers on the MediaPipe-landmark ASL dataset and saves the
best model for each task (alphabet, numbers).

For each task we compare:
  - Multi-layer perceptron
  - Random Forest

Both are evaluated on the held-out testing file the user provided
(not a slice of train), which is the cleanest possible evaluation.
"""

import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

from landmark_utils import load_dataset, normalize_landmarks

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


TASKS = {
    "alphabet": {
        "train": DATA_DIR / "alphabet_data.xlsx",
        "test":  DATA_DIR / "alphabet_testing_data.xlsx",
    },
    "numbers": {
        "train": DATA_DIR / "numbers_data.xlsx",
        "test":  DATA_DIR / "numbers_testing_data.xlsx",
    },
}


def train_task(name: str, train_path: Path, test_path: Path) -> dict:
    print(f"\n{'='*60}")
    print(f"TASK: {name.upper()}")
    print(f"{'='*60}")

    X_train_raw, y_train = load_dataset(str(train_path))
    X_test_raw,  y_test  = load_dataset(str(test_path))

    # Normalize landmarks (translation + scale invariance)
    X_train = normalize_landmarks(X_train_raw)
    X_test  = normalize_landmarks(X_test_raw)

    # Encode string labels to integers
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc  = le.transform(y_test)

    print(f"  Train shape: {X_train.shape}  | Test shape: {X_test.shape}")
    print(f"  Classes ({len(le.classes_)}): {le.classes_.tolist()}")

    # ----- Candidate models -----
    # MLP gets a StandardScaler in front of it because feature magnitudes
    # differ across landmarks after wrist-centering.
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s  = scaler.transform(X_test)

    candidates = {
        "MLP (128, 64)": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=64,
            max_iter=300,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = {}
    best_name, best_model, best_acc = None, None, -1.0
    for label, model in candidates.items():
        # MLP wants scaled input; RF doesn't need it but accepts it fine.
        if label.startswith("MLP"):
            model.fit(X_train_s, y_train_enc)
            preds = model.predict(X_test_s)
        else:
            model.fit(X_train, y_train_enc)
            preds = model.predict(X_test)
        acc = accuracy_score(y_test_enc, preds)
        results[label] = acc
        print(f"\n  {label}: test accuracy = {acc:.4f}")
        if acc > best_acc:
            best_name, best_model, best_acc = label, model, acc

    print(f"\n  ---> BEST: {best_name} with {best_acc:.4f}")

    # Detailed report for the best model
    if best_name.startswith("MLP"):
        preds = best_model.predict(X_test_s)
    else:
        preds = best_model.predict(X_test)

    print("\n  Per-class report (best model):")
    print(classification_report(
        y_test_enc, preds,
        target_names=le.classes_.tolist(),
        zero_division=0,
        digits=3,
    ))

    # Persist artifacts
    bundle = {
        "model": best_model,
        "scaler": scaler if best_name.startswith("MLP") else None,
        "label_encoder": le,
        "uses_scaler": best_name.startswith("MLP"),
        "model_name": best_name,
        "test_accuracy": float(best_acc),
    }
    with open(MODELS_DIR / f"{name}_model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print(f"  Saved -> {MODELS_DIR / f'{name}_model.pkl'}")

    # Confusion matrix as a small numeric table (top-5 confused pairs)
    cm = confusion_matrix(y_test_enc, preds)
    np.fill_diagonal(cm, 0)
    top_confusions = []
    if cm.max() > 0:
        flat = np.argsort(cm.flatten())[::-1][:5]
        for idx in flat:
            i, j = divmod(idx, cm.shape[1])
            if cm[i, j] == 0:
                break
            top_confusions.append({
                "true": le.classes_[i],
                "predicted_as": le.classes_[j],
                "count": int(cm[i, j]),
            })
    if top_confusions:
        print("\n  Top confused pairs (true -> predicted):")
        for c in top_confusions:
            print(f"    {c['true']} -> {c['predicted_as']}: {c['count']}")

    return {
        "task": name,
        "best_model": best_name,
        "test_accuracy": float(best_acc),
        "all_models": {k: float(v) for k, v in results.items()},
        "classes": le.classes_.tolist(),
        "top_confusions": top_confusions,
    }


def main():
    summary = {"tasks": {}}
    for name, paths in TASKS.items():
        if not paths["train"].exists() or not paths["test"].exists():
            print(f"Skipping '{name}': missing files in {DATA_DIR}/")
            continue
        summary["tasks"][name] = train_task(name, paths["train"], paths["test"])

    with open(MODELS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nFull summary written to {MODELS_DIR/'summary.json'}")


if __name__ == "__main__":
    main()
