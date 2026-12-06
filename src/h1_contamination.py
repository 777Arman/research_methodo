"""H1 : le paramètre de contamination change le seuil, pas le classement.

Même protocole que src/protocole_v3.py (30 graines, découpage 50/25/25 stratifié).
Pour chaque détecteur, on ajuste trois modèles qui ne diffèrent que par la
contamination : 'auto', 0,05 et le vrai taux d'anomalies du jeu de données.
On compare l'AUC et l'AP sur le test (indépendants du seuil) et le F1 obtenu
avec predict() (qui dépend du seuil).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

DATASETS = ["arrhythmia", "cardio", "satellite", "thyroid"]
SEEDS = range(30)
Path("results").mkdir(exist_ok=True)

rows = []
for name in DATASETS:
    d = np.load(f"data/processed/{name}.npz")
    X, y = d["X"], d["y"].astype(int)
    settings = {"auto": "auto", "0.05": 0.05, "true rate": float(y.mean())}
    for seed in SEEDS:
        X_tr, X_rest, y_tr, y_rest = train_test_split(
            X, y, test_size=0.5, stratify=y, random_state=seed)
        X_va, X_te, y_va, y_te = train_test_split(
            X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)
        for det in ["IF", "LOF"]:
            for lab, c in settings.items():
                if det == "IF":
                    m = IsolationForest(contamination=c, random_state=seed).fit(X_tr)
                else:
                    m = LocalOutlierFactor(novelty=True, contamination=c).fit(X_tr)
                s = -m.score_samples(X_te)
                pred = (m.predict(X_te) == -1).astype(int)
                rows.append({"dataset": name, "seed": seed, "detecteur": det,
                             "contamination": lab,
                             "auc": roc_auc_score(y_te, s),
                             "ap": average_precision_score(y_te, s),
                             "f1": f1_score(y_te, pred, zero_division=0)})

R = pd.DataFrame(rows)
R.to_csv("results/h1_contamination.csv", index=False)
spread = R.groupby(["dataset", "detecteur", "seed"])[["auc", "ap", "f1"]].agg(lambda v: v.max() - v.min())
print("Écart max (sur les graines) entre réglages de contamination :")
print(spread.groupby(["dataset", "detecteur"]).max().round(6).to_string())
print(R.groupby(["dataset", "detecteur", "contamination"])["f1"].mean().round(3).unstack().to_string())
