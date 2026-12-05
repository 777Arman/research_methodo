import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, f1_score

DATASETS = ["arrhythmia", "cardio", "satellite", "thyroid"]
SEEDS = range(10)
rows = []

def run(name, X, y, exp, seed, **params):
    m = IsolationForest(random_state=seed, **params).fit(X)
    score = -m.score_samples(X)                  # plus élevé = plus anormal
    pred = (m.predict(X) == -1).astype(int)
    rows.append({"exp": exp, "dataset": name, "seed": seed, **params,
                 "auc": roc_auc_score(y, score), "f1": f1_score(y, pred)})

for name in DATASETS:
    d = np.load(f"data/processed/{name}.npz")
    X, y = d["X"], d["y"]
    rate = y.mean()
    for seed in SEEDS:
        # Expérience 1 : contamination mal spécifiée (taux réel x 0,5 / x 1 / x 2)
        for factor in [0.5, 1.0, 2.0]:
            c = float(np.clip(rate * factor, 1e-3, 0.5))
            run(name, X, y, f"contamination_x{factor}", seed, contamination=c)
        # Expérience 2 : taille des sous-échantillons
        for ms in [32, 64, 128, 256, len(X)]:
            run(name, X, y, "max_samples", seed, max_samples=ms, n_estimators=100)
        # Expérience 2 bis : nombre d'arbres
        for nt in [50, 100, 200, 500]:
            run(name, X, y, "n_estimators", seed, max_samples=256, n_estimators=nt)

df = pd.DataFrame(rows)
df.to_csv("results/results.csv", index=False)
print(df.groupby(["exp", "dataset"])[["auc", "f1"]].agg(["mean", "std"]).round(3))