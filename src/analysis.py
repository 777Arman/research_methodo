from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

RES = pd.read_csv("results/results.csv")
DATASETS = ["arrhythmia", "cardio", "satellite", "thyroid"]
Path("figures").mkdir(exist_ok=True)

def get(ds, exp, metric, **cond):
    sub = RES[(RES.dataset == ds) & (RES.exp == exp)]
    for col, val in cond.items():
        sub = sub[sub[col] == val]
    return sub.sort_values("seed")[metric].to_numpy()

def pval(a, b):
    if np.allclose(a - b, 0):      # valeurs identiques : pas de différence
        return 1.0
    return wilcoxon(a, b).pvalue

def holm(p):
    p = np.asarray(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj

# ---- Comparaisons appariées (même graine de part et d'autre) ----
rows = []
for ds in DATASETS:
    full = int(RES[(RES.dataset == ds) & (RES.exp == "max_samples")].max_samples.max())
    comps = [
        ("H1", "auc", ("contamination_x0.5", {}), ("contamination_x1.0", {}), "contamination x0,5 vs x1"),
        ("H1", "auc", ("contamination_x2.0", {}), ("contamination_x1.0", {}), "contamination x2 vs x1"),
        ("H2", "f1", ("contamination_x0.5", {}), ("contamination_x1.0", {}), "contamination x0,5 vs x1"),
        ("H2", "f1", ("contamination_x2.0", {}), ("contamination_x1.0", {}), "contamination x2 vs x1"),
        ("H3", "auc", ("max_samples", {"max_samples": 256}), ("max_samples", {"max_samples": 32}), "max_samples 256 vs 32"),
        ("H3", "auc", ("max_samples", {"max_samples": 256}), ("max_samples", {"max_samples": full}), "max_samples 256 vs totalité"),
        ("H3", "auc", ("n_estimators", {"n_estimators": 100}), ("n_estimators", {"n_estimators": 500}), "n_estimators 100 vs 500"),
    ]
    for hyp, metric, (ea, ca), (eb, cb), label in comps:
        a = get(ds, ea, metric, **ca)
        b = get(ds, eb, metric, **cb)
        rows.append({"hyp": hyp, "dataset": ds, "metric": metric, "comparaison": label,
                     "moyenne_a": a.mean(), "moyenne_b": b.mean(),
                     "diff": a.mean() - b.mean(), "p": pval(a, b)})

stats = pd.DataFrame(rows)
stats["p_holm"] = np.nan
for hyp, idx in stats.groupby("hyp").groups.items():
    stats.loc[idx, "p_holm"] = holm(stats.loc[idx, "p"].to_numpy())
stats.round(4).to_csv("results/stats.csv", index=False)
print(stats.round(4).to_string(index=False))

# ---- Figures ----
def fig_auc_invariance():
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, ds in zip(axes.ravel(), DATASETS):
        data = [get(ds, e, "auc") for e in ["contamination_x0.5", "contamination_x1.0", "contamination_x2.0"]]
        ax.boxplot(data)
        ax.set_xticks([1, 2, 3], ["x0,5", "x1", "x2"])
        ax.set_title(ds); ax.set_ylabel("AUC-ROC")
    fig.suptitle("H1 : AUC selon la contamination (taux réel × facteur)")
    fig.tight_layout(); fig.savefig("figures/h1_auc_contamination.png", dpi=150); plt.close(fig)

def fig_f1_contamination():
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, ds in zip(axes.ravel(), DATASETS):
        data = [get(ds, e, "f1") for e in ["contamination_x0.5", "contamination_x1.0", "contamination_x2.0"]]
        ax.boxplot(data)
        ax.set_xticks([1, 2, 3], ["x0,5", "x1", "x2"])
        ax.set_title(ds); ax.set_ylabel("F1")
    fig.suptitle("H2 : F1 selon la contamination (taux réel × facteur)")
    fig.tight_layout(); fig.savefig("figures/h2_f1_contamination.png", dpi=150); plt.close(fig)

def fig_param(exp, col, fname, xlabel, logx):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, ds in zip(axes.ravel(), DATASETS):
        levels = sorted(RES[(RES.dataset == ds) & (RES.exp == exp)][col].dropna().unique())
        means = [get(ds, exp, "auc", **{col: v}).mean() for v in levels]
        stds = [get(ds, exp, "auc", **{col: v}).std() for v in levels]
        ax.errorbar(levels, means, yerr=stds, marker="o", capsize=3)
        if logx:
            ax.set_xscale("log")
        ax.set_title(ds); ax.set_xlabel(xlabel); ax.set_ylabel("AUC-ROC")
    fig.suptitle(f"H3 : AUC selon {xlabel} (moyenne ± écart-type, 10 graines)")
    fig.tight_layout(); fig.savefig(f"figures/{fname}", dpi=150); plt.close(fig)

fig_auc_invariance()
fig_f1_contamination()
fig_param("max_samples", "max_samples", "h3_max_samples.png", "max_samples", logx=True)
fig_param("n_estimators", "n_estimators", "h3_n_estimators.png", "n_estimators", logx=False)
print("Figures enregistrées dans figures\\")