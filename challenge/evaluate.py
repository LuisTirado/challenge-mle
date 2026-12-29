"""Held-out evaluation: python -m challenge.evaluate [output.json]

The challenge's own test fits on all the data and scores part of it. Here every
model is fitted only on the training side of the split.
"""
import json
import sys
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from challenge.model import DATA_PATH, DelayModel


def score(target: np.ndarray, probability: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(target, probability >= 0.5).ravel()
    return {
        "n_test": int(len(target)),
        "delay_rate": round(float(target.mean()), 4),
        "roc_auc": round(float(roc_auc_score(target, probability)), 4),
        "average_precision": round(float(average_precision_score(target, probability)), 4),
        "recall_delay": round(tp / (tp + fn), 4),
        "precision_delay": round(tp / (tp + fp), 4),
        "accuracy": round((tp + tn) / len(target), 4),
    }


def evaluate() -> Dict[str, Dict[str, float]]:
    data = pd.read_csv(DATA_PATH, low_memory=False)
    features, target = DelayModel().preprocess(data, target_column="delay")
    rows = np.arange(len(data))
    splits = {
        "random_33pct": train_test_split(rows, test_size=0.33, random_state=42),
        "october_to_december": (rows[data["MES"] <= 9], rows[data["MES"] >= 10]),
    }
    results = {}
    for name, (train, test) in splits.items():
        model = DelayModel()
        model.fit(features.iloc[train], target.iloc[train])
        probability = model._model.predict_proba(features.iloc[test])[:, 1]
        results[name] = score(target["delay"].to_numpy()[test], probability)
    return results


if __name__ == "__main__":
    report = json.dumps(evaluate(), indent=2)
    print(report)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as output:
            output.write(report + "\n")
