import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             f1_score, precision_recall_curve)

DATASETS = ["arrhythmia", "cardio", "satellite", "thyroid"]
SEEDS = range(30)
rows = []

def best_f1(y, score):
    # F1 optimal sur tous les seuils : mesure la qualité du classement seul
    p, r, _ = precision_recall_curve(y, score)
    return (2 * p * r / (p + r + 1e-12)).max()

def run(name, X, y, exp, seed, **params):
    m = IsolationForest(random_state=seed, **params).fit(X)
    score = -m.score_samples(X)                 # plus élevé = plus anormal
    pred = (m.predict(X) == -1).astype(int)
    rows.append({"exp": exp, "dataset": name, "seed": seed, **params,
                 "auc": roc_auc_score(y, score),
                 "ap": average_precision_score(y, score),
                 "f1": f1_score(y, pred),
                 "f1_star": best_f1(y, score)})

for name in DATASETS:
    d = np.load(f"data/processed/{name}.npz")
    X, y = d["X"], d["y"]
    rate = y.mean()
    for seed in SEEDS:
        for factor in [0.5, 1.0, 2.0]:
            c = float(np.clip(rate * factor, 1e-3, 0.5))
            run(name, X, y, f"contamination_x{factor}", seed, contamination=c)
        for ms in [32, 64, 128, 256, len(X)]:
            run(name, X, y, "max_samples", seed, max_samples=ms, n_estimators=100)
        for nt in [50, 100, 200, 500]:
            run(name, X, y, "n_estimators", seed, max_samples=256, n_estimators=nt)

df = pd.DataFrame(rows)
df.to_csv("results/results_v2.csv", index=False)
print(df.groupby(["exp", "dataset"])[["auc", "ap", "f1", "f1_star"]].mean().round(3).to_string())