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

rows, summ = [], []

def add_test(hyp, ds, label, a, b):
    diff = a - b
    lo, hi = boot_ci(diff)
    rows.append({"hyp": hyp, "dataset": ds, "comparaison": label,
                 "moyenne_a": a.mean(), "moyenne_b": b.mean(),
                 "diff": diff.mean(), "ic_lo": lo, "ic_hi": hi, "p": pval(a, b)})

for ds in DATASETS:
    full = int(RES[(RES.dataset == ds) & (RES.exp == "max_samples")].max_samples.max())
    ms_levels = [32, 64, 128, 256, full]
    nt_levels = [50, 100, 200, 500]

    # ---- H1 : classement (AUC, AP) invariant au seuil ----
    for metric in ["auc", "ap"]:
        for f in [0.5, 2.0]:
            add_test("H1", ds, f"{metric} contamination x{f} vs x1",
                     get(ds, f"contamination_x{f}", metric),
                     get(ds, "contamination_x1.0", metric))

    # ---- H2 : effet du seuil contre effet des hyperparamètres (sur F1*) ----
    f1s_ms = np.vstack([get(ds, "max_samples", "f1_star", max_samples=m) for m in ms_levels])
    f1s_nt = np.vstack([get(ds, "n_estimators", "f1_star", n_estimators=n) for n in nt_levels])
    hyper_ms = f1s_ms.max(0) - f1s_ms.min(0)       # étendue par graine
    hyper_nt = f1s_nt.max(0) - f1s_nt.min(0)
    gaps = {}
    for f in [0.5, 2.0]:
        gaps[f] = np.abs(get(ds, f"contamination_x{f}", "f1_star")
                         - get(ds, f"contamination_x{f}", "f1"))
        for hname, h in [("max_samples", hyper_ms), ("n_estimators", hyper_nt)]:
            add_test("H2", ds, f"|gap seuil x{f}| vs étendue {hname}", gaps[f], h)

    # ---- H3 : taille des sous-échantillons et nombre d'arbres, sur AP ----
    add_test("H3", ds, "AP max_samples 256 vs 32",
             get(ds, "max_samples", "ap", max_samples=256),
             get(ds, "max_samples", "ap", max_samples=32))
    add_test("H3", ds, "AP max_samples 256 vs totalité",
             get(ds, "max_samples", "ap", max_samples=256),
             get(ds, "max_samples", "ap", max_samples=full))
    add_test("H3", ds, "AP n_estimators 100 vs 500",
             get(ds, "n_estimators", "ap", n_estimators=100),
             get(ds, "n_estimators", "ap", n_estimators=500))
    add_test("H3", ds, "AP n_estimators 50 vs 100",
             get(ds, "n_estimators", "ap", n_estimators=50),
             get(ds, "n_estimators", "ap", n_estimators=100))

    summ.append({"dataset": ds,
                 "Seuil x0,5": gaps[0.5],
                 "Seuil x2": gaps[2.0],
                 "Hyperparamètres : max_samples": hyper_ms,
                 "Hyperparamètres : n_estimators": hyper_nt})

stats = pd.DataFrame(rows)
stats["p_holm"] = np.nan
for hyp, idx in stats.groupby("hyp").groups.items():     # correction par hypothèse
    stats.loc[idx, "p_holm"] = holm(stats.loc[idx, "p"].to_numpy())
stats.round(4).to_csv("results/stats_v2.csv", index=False)
print(stats.round(4).to_string(index=False))

# ---- Figure : seuil contre hyperparamètres, avec IC 95 % ----
labels = ["Seuil x0,5", "Seuil x2",
          "Hyperparamètres : max_samples", "Hyperparamètres : n_estimators"]
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
x = np.arange(len(DATASETS))
width = 0.2

fig, ax = plt.subplots(figsize=(11, 6))
for k, lab in enumerate(labels):
    means, err_lo, err_hi = [], [], []
    for s in summ:
        vals = s[lab]
        lo, hi = boot_ci(vals)
        m = vals.mean()
        means.append(m)
        err_lo.append(max(m - lo, 0))
        err_hi.append(max(hi - m, 0))
    ax.bar(x + (k - 1.5) * width, means, width, label=lab, color=colors[k],
           yerr=[err_lo, err_hi], capsize=4)

ax.set_xticks(x)
ax.set_xticklabels(DATASETS)
ax.set_xlabel("Jeu de données")
ax.set_ylabel("Ampleur moyenne sur le F1 optimal (points de F1)")
ax.set_title("H2 : effet du seuil contre effet des hyperparamètres\n"
             "(moyenne et IC 95 % bootstrap, 30 graines)")
ax.legend()
fig.text(0.01, 0.01,
         "Seuil : |F1* − F1| pour un seuil mal estimé. "
         "Hyperparamètres : étendue par graine sur les niveaux testés (biais à la hausse).",
         fontsize=8)
fig.tight_layout(rect=[0, 0.03, 1, 1])
fig.savefig("figures/h2_seuil_vs_hyperparametres.png", dpi=150)
plt.close(fig)
print("Figure enregistrée : figures\\h2_seuil_vs_hyperparametres.png")