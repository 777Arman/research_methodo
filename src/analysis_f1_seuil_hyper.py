"""Compare l'effet du seuil et l'effet des hyperparamètres sur le F1 (Isolation Forest).

Entrées : results/protocole_v3_strategies.csv et results/protocole_v3_hyper.csv
(produits par src/protocole_v3.py). Aucune nouvelle expérience n'est lancée.

Pour chaque jeu de données et chaque graine, on mesure l'étendue du F1 sur le test
(max - min) quand on fait varier un seul facteur, les autres étant fixés :
  - seuil           : stratégies auto, prior 5 %, val-F1 (psi = min(256, n), 100 arbres) ;
  - taille psi      : 32, 64, 128, 256, toutes (100 arbres, seuil val-F1) ;
  - nombre d'arbres : 50, 100, 200, 500 (psi = min(256, n), seuil val-F1).
L'oracle n'est pas inclus dans le facteur seuil, car il utilise les étiquettes.
Les étendues sont comparées par paires de graines (Wilcoxon, IC bootstrap, Holm).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

DATASETS = ["arrhythmia", "cardio", "satellite", "thyroid"]
STRATS = ["auto", "prior_5pct", "val_f1"]
Path("figures").mkdir(exist_ok=True)
rng = np.random.default_rng(0)

A = pd.read_csv("results/protocole_v3_strategies.csv")
B = pd.read_csv("results/protocole_v3_hyper.csv")
B["niveau"] = B["niveau"].astype(str)
A = A[A.detecteur == "IF"]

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

def etendue(df, col_facteur, niveaux):
    sub = df[df[col_facteur].isin(niveaux)]
    g = sub.groupby("seed")["f1"]
    return (g.max() - g.min()).sort_index().to_numpy()

# Vérification : le modèle par défaut de l'expérience A (seuil val-F1) est le même
# que le niveau psi = 256 / 100 arbres de l'expérience B, graine par graine.
chk = A[A.strategie == "val_f1"].set_index(["dataset", "seed"])["f1"]
ref = B[(B.parametre == "max_samples") & (B.niveau == "256")].set_index(["dataset", "seed"])["f1"]
print("Cohérence expériences A et B :", "OK" if np.allclose(chk.sort_index(), ref.sort_index()) else "ÉCHEC")

rows, ranges = [], {}
for ds in DATASETS:
    r_seuil = etendue(A[A.dataset == ds], "strategie", STRATS)
    hb = B[B.dataset == ds]
    r_psi = etendue(hb[hb.parametre == "max_samples"], "niveau", ["32", "64", "128", "256", "toutes"])
    r_arb = etendue(hb[hb.parametre == "n_estimators"], "niveau", ["50", "100", "200", "500"])
    ranges[ds] = {"threshold rule": r_seuil, "sub-sample size": r_psi, "number of trees": r_arb}
    for lab, other in [("seuil - psi", r_psi), ("seuil - arbres", r_arb)]:
        d = r_seuil - other
        lo, hi = boot_ci(d)
        rows.append({"dataset": ds, "comparaison": f"étendue F1 {lab}",
                     "etendue_seuil": r_seuil.mean(), "etendue_autre": other.mean(),
                     "diff": d.mean(), "ic_lo": lo, "ic_hi": hi,
                     "p": wilcoxon(r_seuil, other).pvalue})

S = pd.DataFrame(rows)
S["p_holm"] = holm(S["p"].to_numpy())
S.round(4).to_csv("results/stats_f1_seuil_hyper.csv", index=False)
print(S.round(4).to_string(index=False))

# Moyennes de F1 par niveau (pour le texte de l'article)
print(B.groupby(["dataset", "parametre", "niveau"])["f1"].mean().round(3).unstack(["parametre", "niveau"]).to_string())

# ---- Figure : étendue du F1 selon le facteur ----
facteurs = ["threshold rule", "sub-sample size", "number of trees"]
colors = ["#2ca02c", "#1f77b4", "#9467bd"]
fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(DATASETS))
w = 0.26
for k, (f, c) in enumerate(zip(facteurs, colors)):
    means, el, eh = [], [], []
    for ds in DATASETS:
        v = ranges[ds][f]
        lo, hi = boot_ci(v)
        mu = v.mean()
        means.append(mu)
        el.append(max(mu - lo, 0))
        eh.append(max(hi - mu, 0))
    ax.bar(x + (k - 1) * w, means, w, label=f, color=c, yerr=[el, eh], capsize=3)
ax.set_xticks(x)
ax.set_xticklabels([d.capitalize() for d in DATASETS])
ax.set_ylabel("Range of test F1 (max − min)")
ax.legend(title="Factor varied")
fig.tight_layout()
fig.savefig("figures/v3_f1_threshold_vs_hyper.png", dpi=200)
plt.close(fig)
print("Figure enregistrée : figures/v3_f1_threshold_vs_hyper.png")
