from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import wilcoxon

DATASETS = ["arrhythmia", "cardio", "satellite", "thyroid"]
SEEDS = range(30)
PRIOR = 0.05
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)
rng = np.random.default_rng(0)

def f1_np(ss, y, t):
    # anomalie si score_samples < t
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

def pval(a, b):
    if np.allclose(a - b, 0):
        return 1.0
    return wilcoxon(a, b).pvalue

def boot_ci(d, n=10000):
    idx = rng.integers(0, len(d), size=(n, len(d)))
    return np.percentile(d[idx].mean(axis=1), [2.5, 97.5])

def holm(p):
    p = np.asarray(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj

# ---- Expérience : séparation entraînement / validation / test ----
rows = []
for name in DATASETS:
    d = np.load(f"data/processed/{name}.npz")
    X, y = d["X"], d["y"].astype(int)
    rate_true = y.mean()
    for seed in SEEDS:
        X_tr, X_rest, y_tr, y_rest = train_test_split(
            X, y, test_size=0.5, stratify=y, random_state=seed)
        X_va, X_te, y_va, y_te = train_test_split(
            X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)

        # Entraînement non supervisé : les étiquettes ne servent pas à ajuster la forêt
        m = IsolationForest(random_state=seed).fit(X_tr)
        ss_tr = m.score_samples(X_tr)
        ss_va = m.score_samples(X_va)
        ss_te = m.score_samples(X_te)

        thresholds = {
            "auto": m.offset_,
            "prior_5pct": np.quantile(ss_tr, PRIOR),
            "val_f1": best_t_f1(ss_va, y_va),
            "oracle_taux": np.quantile(ss_tr, rate_true),
        }

        ref = max(f1_np(ss_te, y_te, t) for t in np.unique(ss_te) + 1e-12)  # F1* sur le test
        for strat, t in thresholds.items():
            f1 = f1_np(ss_te, y_te, t)
            rows.append({"dataset": name, "seed": seed, "strategie": strat,
                         "f1": f1, "f1_star": ref, "gap": ref - f1,
                         "ap": average_precision_score(y_te, -ss_te),
                         "auc": roc_auc_score(y_te, -ss_te)})

R = pd.DataFrame(rows)
R.to_csv("results/protocole_seuil.csv", index=False)
print(R.groupby(["dataset", "strategie"])[["f1", "f1_star", "gap", "ap", "auc"]].mean().round(3).to_string())

# ---- Comparaisons appariées par graine ----
def g(ds, strat, col="gap"):
    return R[(R.dataset == ds) & (R.strategie == strat)].sort_values("seed")[col].to_numpy()

comps = [("auto", "val_f1", "gap auto − gap val-F1"),
         ("prior_5pct", "val_f1", "gap prior 5 % − gap val-F1"),
         ("val_f1", "oracle_taux", "gap val-F1 − gap oracle")]
srows = []
for ds in DATASETS:
    for a, b, label in comps:
        x, z = g(ds, a), g(ds, b)
        diff = x - z                 # positif = la stratégie a est moins bonne que b
        lo, hi = boot_ci(diff)
        srows.append({"dataset": ds, "comparaison": label, "diff": diff.mean(),
                      "ic_lo": lo, "ic_hi": hi, "p": pval(x, z)})
S = pd.DataFrame(srows)
S["p_holm"] = holm(S["p"].to_numpy())
S.round(4).to_csv("results/protocole_stats.csv", index=False)
print(S.round(4).to_string(index=False))

# ---- Figure ----
strats = ["auto", "prior_5pct", "val_f1", "oracle_taux"]
labels = ["auto (scikit-learn)", "prior 5 %", "seuil choisi sur validation", "oracle (taux réel)"]
colors = ["#7f7f7f", "#ff7f0e", "#2ca02c", "#1f77b4"]
x = np.arange(len(DATASETS))
w = 0.2
fig, ax = plt.subplots(figsize=(11, 6))
for k, (s, lab) in enumerate(zip(strats, labels)):
    means, el, eh = [], [], []
    for ds in DATASETS:
        v = g(ds, s)
        lo, hi = boot_ci(v)
        mu = v.mean()
        means.append(mu)
        el.append(max(mu - lo, 0))
        eh.append(max(hi - mu, 0))
    ax.bar(x + (k - 1.5) * w, means, w, label=lab, color=colors[k], yerr=[el, eh], capsize=4)
ax.set_xticks(x)
ax.set_xticklabels(DATASETS)
ax.set_xlabel("Jeu de données")
ax.set_ylabel("Écart au F1 optimal (points de F1, sur le test)")
ax.set_title("Protocole avec séparation : perte de F1 selon la stratégie de seuil\n"
             "(moyenne et IC 95 % bootstrap, 30 graines)")
ax.legend()
fig.tight_layout()
fig.savefig("figures/protocole_seuil.png", dpi=150)
plt.close(fig)
print("Figure enregistrée : figures\\protocole_seuil.png")