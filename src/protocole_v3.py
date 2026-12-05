from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

DATASETS = ["arrhythmia", "cardio", "satellite", "thyroid"]
SEEDS = range(30)
PRIOR = 0.05
Path("results").mkdir(exist_ok=True)

def f1_np(ss, y, t):
    pred = ss < t
    tp = np.sum(pred & (y == 1))
    fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1))
    den = 2 * tp + fp + fn
    return 2 * tp / den if den > 0 else 0.0

def best_t_f1(ss, y):
    cands = np.unique(ss) + 1e-12
    scores = [f1_np(ss, y, t) for t in cands]
    return cands[int(np.argmax(scores))]

rows, hrows = [], []
for name in DATASETS:
    d = np.load(f"data/processed/{name}.npz")
    X, y = d["X"], d["y"].astype(int)
    rate_true = y.mean()
    for seed in SEEDS:
        X_tr, X_rest, y_tr, y_rest = train_test_split(
            X, y, test_size=0.5, stratify=y, random_state=seed)
        X_va, X_te, y_va, y_te = train_test_split(
            X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)
        n_tr = len(X_tr)
        cap = min(256, n_tr)

        # Expérience A : deux détecteurs × quatre stratégies de seuil
        for det in ["IF", "LOF"]:
            if det == "IF":
                m = IsolationForest(random_state=seed).fit(X_tr)
            else:
                m = LocalOutlierFactor(novelty=True).fit(X_tr)
            ss_va = m.score_samples(X_va)
            ss_te = m.score_samples(X_te)
            th = {"auto": m.offset_,
                  "prior_5pct": np.quantile(ss_va, PRIOR),
                  "val_f1": best_t_f1(ss_va, y_va),
                  "oracle_taux": np.quantile(ss_va, rate_true)}
            ref = max(f1_np(ss_te, y_te, t) for t in np.unique(ss_te) + 1e-12)
            for strat, t in th.items():
                f1 = f1_np(ss_te, y_te, t)
                rows.append({"dataset": name, "seed": seed, "detecteur": det,
                             "strategie": strat, "f1": f1, "f1_star": ref,
                             "gap": ref - f1,
                             "ap": average_precision_score(y_te, -ss_te),
                             "auc": roc_auc_score(y_te, -ss_te)})

        # Expérience B : sensibilité d'Isolation Forest (seuil choisi sur validation)
        def eval_if(params, parametre, niveau):
            m = IsolationForest(random_state=seed, **params).fit(X_tr)
            ss_va = m.score_samples(X_va)
            ss_te = m.score_samples(X_te)
            t = best_t_f1(ss_va, y_va)
            hrows.append({"dataset": name, "seed": seed, "parametre": parametre,
                          "niveau": niveau,
                          "ap": average_precision_score(y_te, -ss_te),
                          "f1": f1_np(ss_te, y_te, t)})

        for ms, lab in [(32, "32"), (64, "64"), (128, "128"), (cap, "256"), (n_tr, "toutes")]:
            eval_if({"max_samples": ms, "n_estimators": 100}, "max_samples", lab)
        for nt in [50, 100, 200, 500]:
            eval_if({"max_samples": cap, "n_estimators": nt}, "n_estimators", str(nt))

pd.DataFrame(rows).to_csv("results/protocole_v3_strategies.csv", index=False)
pd.DataFrame(hrows).to_csv("results/protocole_v3_hyper.csv", index=False)
R = pd.DataFrame(rows)
print(R.groupby(["dataset", "detecteur", "strategie"])[["f1", "f1_star", "gap", "ap"]].mean().round(3).to_string())