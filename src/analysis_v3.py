from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

DATASETS = ["arrhythmia", "cardio", "satellite", "thyroid"]
Path("figures").mkdir(exist_ok=True)
rng = np.random.default_rng(0)
A = pd.read_csv("results/protocole_v3_strategies.csv")
B = pd.read_csv("results/protocole_v3_hyper.csv")
B["niveau"] = B["niveau"].astype(str)

def vals(df, ds, col, **cond):
    sub = df[df.dataset == ds]
    for c, v in cond.items():
        sub = sub[sub[c] == v]
    return sub.sort_values("seed")[col].to_numpy()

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

# ---- Vérification : AP identique entre stratégies (même modèle, seul le seuil change) ----
nun = A.groupby(["dataset", "detecteur", "seed"])["ap"].nunique().max()
print("AP identique entre stratégies :", "OK" if nun == 1 else "ÉCHEC")

# ---- Tests, par famille ----
rows = []
def add(fam, ds, label, a, b):
    diff = a - b
    lo, hi = boot_ci(diff)
    rows.append({"famille": fam, "dataset": ds, "comparaison": label,
                 "moy_a": a.mean(), "moy_b": b.mean(), "diff": diff.mean(),
                 "ic_lo": lo, "ic_hi": hi, "p": pval(a, b)})

for ds in DATASETS:
    # Famille 1 : détecteurs (seuil val-F1)
    for metric in ["ap", "gap"]:
        add("detecteurs", ds, f"{metric} IF − LOF (seuil val-F1)",
            vals(A, ds, metric, detecteur="IF", strategie="val_f1"),
            vals(A, ds, metric, detecteur="LOF", strategie="val_f1"))
    # Famille 2 : stratégies de seuil, par détecteur (écart au F1 optimal)
    for det in ["IF", "LOF"]:
        for a_s, b_s in [("auto", "val_f1"), ("prior_5pct", "val_f1"), ("val_f1", "oracle_taux")]:
            add("strategies", ds, f"{det} gap {a_s} − gap {b_s}",
                vals(A, ds, "gap", detecteur=det, strategie=a_s),
                vals(A, ds, "gap", detecteur=det, strategie=b_s))
    # Famille 3 : H3 (Isolation Forest, AP)
    ap = lambda p, l: vals(B, ds, "ap", parametre=p, niveau=l)
    add("H3", ds, "AP max_samples 32 vs 256", ap("max_samples", "32"), ap("max_samples", "256"))
    add("H3", ds, "AP max_samples 256 vs toutes", ap("max_samples", "256"), ap("max_samples", "toutes"))
    add("H3", ds, "AP n_estimators 100 vs 500", ap("n_estimators", "100"), ap("n_estimators", "500"))
    add("H3", ds, "AP n_estimators 50 vs 100", ap("n_estimators", "50"), ap("n_estimators", "100"))

S = pd.DataFrame(rows)
S["p_holm"] = np.nan
for fam, idx in S.groupby("famille").groups.items():
    S.loc[idx, "p_holm"] = holm(S.loc[idx, "p"].to_numpy())
S.round(4).to_csv("results/stats_v3.csv", index=False)
print(S.round(4).to_string(index=False))

# ---- Tableau de synthèse : écart moyen au F1 optimal ----
print(A.groupby(["detecteur", "strategie"])["gap"].mean().round(3).unstack().to_string())

# ---- Figure 1 : stratégies par détecteur ----
strats = ["auto", "prior_5pct", "val_f1", "oracle_taux"]
labs = ["auto", "prior 5%", "val-F1", "oracle"]
colors = ["#7f7f7f", "#ff7f0e", "#2ca02c", "#1f77b4"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
x = np.arange(len(DATASETS))
w = 0.2
for ax, det in zip(axes, ["IF", "LOF"]):
    for k, (s, lab) in enumerate(zip(strats, labs)):
        means, el, eh = [], [], []
        for ds in DATASETS:
            v = vals(A, ds, "gap", detecteur=det, strategie=s)
            lo, hi = boot_ci(v)
            mu = v.mean()
            means.append(mu)
            el.append(max(mu - lo, 0))
            eh.append(max(hi - mu, 0))
        ax.bar(x + (k - 1.5) * w, means, w, label=lab, color=colors[k], yerr=[el, eh], capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in DATASETS])
    ax.set_title("Isolation Forest" if det == "IF" else "LOF (reference)")
    ax.set_ylabel("Gap to optimal test F1 ($F_1^* - F_1$)")
axes[0].legend()
fig.tight_layout()
fig.savefig("figures/v3_strategies_detecteurs.png", dpi=200)
plt.close(fig)

# ---- Figure 2 : H3, AP selon les hyperparamètres ----
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for j, ds in enumerate(DATASETS):
    for i, (par, lev) in enumerate([("max_samples", ["32", "64", "128", "256", "toutes"]),
                                    ("n_estimators", ["50", "100", "200", "500"])]):
        ax = axes[i, j]
        means, el, eh = [], [], []
        for l in lev:
            v = vals(B, ds, "ap", parametre=par, niveau=l)
            lo, hi = boot_ci(v)
            mu = v.mean()
            means.append(mu)
            el.append(max(mu - lo, 0))
            eh.append(max(hi - mu, 0))
        ax.errorbar(range(len(lev)), means, yerr=[el, eh], marker="o", capsize=3)
        ax.set_xticks(range(len(lev)))
        ax.set_xticklabels(["all" if l == "toutes" else l for l in lev])
        ax.set_title(ds.capitalize(), fontsize=10)
        ax.set_xlabel(r"sub-sample size $\psi$" if par == "max_samples" else "number of trees", fontsize=9)
        ax.set_ylabel("test AP")
fig.tight_layout()
fig.savefig("figures/v3_h3_hyperparametres.png", dpi=200)
plt.close(fig)
print("Figures enregistrées dans figures\\")