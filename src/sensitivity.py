from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

RES = pd.read_csv("results/results_v2.csv")
DATASETS = ["arrhythmia", "cardio", "satellite", "thyroid"]
Path("figures").mkdir(exist_ok=True)
rng = np.random.default_rng(0)

def get(ds, exp, metric, **cond):
    sub = RES[(RES.dataset == ds) & (RES.exp == exp)]
    for col, val in cond.items():
        sub = sub[sub[col] == val]
    return sub.sort_values("seed")[metric].to_numpy()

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

PLAGE_COURANTE = [32, 64, 128, 256]
rows, summ = [], []

for ds in DATASETS:
    full = int(RES[(RES.dataset == ds) & (RES.exp == "max_samples")].max_samples.max())

    # F1 optimal par graine, sur chaque niveau de max_samples
    f1_courant = np.vstack([get(ds, "max_samples", "f1_star", max_samples=m)
                            for m in PLAGE_COURANTE])
    f1_full = np.vstack([get(ds, "max_samples", "f1_star", max_samples=m)
                         for m in PLAGE_COURANTE + [full]])
    etendue_courante = f1_courant.max(0) - f1_courant.min(0)
    etendue_full = f1_full.max(0) - f1_full.min(0)

    gaps = {}
    for f in [0.5, 2.0]:
        gaps[f] = np.abs(get(ds, f"contamination_x{f}", "f1_star")
                         - get(ds, f"contamination_x{f}", "f1"))

    for f in [0.5, 2.0]:
        for plage, h in [("32–256", etendue_courante), ("32–toutes", etendue_full)]:
            diff = gaps[f] - h
            lo, hi = boot_ci(diff)
            rows.append({"dataset": ds, "seuil": f"x{f}", "plage_max_samples": plage,
                         "gap_moyen": gaps[f].mean(), "etendue_moyenne": h.mean(),
                         "diff": diff.mean(), "ic_lo": lo, "ic_hi": hi,
                         "p": pval(gaps[f], h)})

    summ.append({"dataset": ds,
                 "Seuil x0,5": gaps[0.5],
                 "Étendue max_samples 32–256": etendue_courante,
                 "Étendue max_samples 32–toutes": etendue_full})

stats = pd.DataFrame(rows)
stats["p_holm"] = holm(stats["p"].to_numpy())   # correction sur l'ensemble de la sensibilité
stats.round(4).to_csv("results/sensibilite_plage.csv", index=False)
print(stats.round(4).to_string(index=False))

# ---- Figure ----
labels = ["Seuil x0,5", "Étendue max_samples 32–256", "Étendue max_samples 32–toutes"]
colors = ["#1f77b4", "#2ca02c", "#7f7f7f"]
x = np.arange(len(DATASETS))
w = 0.25

fig, ax = plt.subplots(figsize=(10, 5.5))
for k, lab in enumerate(labels):
    means, err_lo, err_hi = [], [], []
    for s in summ:
        v = s[lab]
        lo, hi = boot_ci(v)
        m = v.mean()
        means.append(m)
        err_lo.append(max(m - lo, 0))
        err_hi.append(max(hi - m, 0))
    ax.bar(x + (k - 1) * w, means, w, label=lab, color=colors[k],
           yerr=[err_lo, err_hi], capsize=4)

ax.set_xticks(x)
ax.set_xticklabels(DATASETS)
ax.set_xlabel("Jeu de données")
ax.set_ylabel("Ampleur moyenne sur le F1 optimal (points de F1)")
ax.set_title("Sensibilité : effet du seuil contre étendue de max_samples\n"
             "selon la plage testée (moyenne et IC 95 % bootstrap, 30 graines)")
ax.legend()
fig.tight_layout()
fig.savefig("figures/h2_sensibilite_plage.png", dpi=150)
plt.close(fig)
print("Figure enregistrée : figures\\h2_sensibilite_plage.png")