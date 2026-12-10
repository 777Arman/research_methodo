# Decision thresholds vs. forest hyperparameters — Isolation Forest

Code, résultats et article du projet de Research Methodology (Université Jean Monnet).

**Question de recherche.** Une fois la qualité du classement (AUC, AP) séparée de la qualité de la décision (F1), quelle part du F1 final dépend du seuil, et quelle part des hyperparamètres de la forêt ?

**Publication d'origine.** F. T. Liu, K. M. Ting, Z.-H. Zhou, *Isolation-Based Anomaly Detection*, ACM TKDD 6(1), 2012. Ce papier évalue Isolation Forest uniquement avec l'AUC (indépendante du seuil) et recommande ψ = 256 et 100 arbres. Nous testons ce que ces choix changent sur la décision finale.

**Venue visé.** *ACM Transactions on Knowledge Discovery from Data* (TKDD), la revue de la publication d'origine. L'article utilise le template ACM `acmart` (format `acmsmall`).

## Arborescence

```
data/raw/          fichiers UCI bruts (non versionnés, voir ci-dessous)
data/processed/    jeux de données préparés (.npz : X, y)
src/               scripts (voir l'ordre d'exécution)
results/           résultats bruts et tests statistiques (.csv)
figures/           figures générées
paper/             article LaTeX (main.tex, references.bib, figures/) et PDF compilé (main.pdf)
presentation/      slides Beamer (slides.tex, figures/) et PDF compilé (slides.pdf)
paper.zip          export Overleaf de l'article
presentation.zip   export Overleaf de la présentation
venue.txt          venue visée, comment elle a été trouvée et vérifiée
```

## Reproduire les résultats de l'article

```bash
pip install -r requirements.txt
```

1. **Données brutes.** Télécharger les fichiers depuis le UCI Machine Learning Repository et les placer ainsi :

   | Jeu | Source UCI | Fichier(s) attendu(s) |
   |---|---|---|
   | Arrhythmia | https://archive.ics.uci.edu/dataset/5/arrhythmia | `data/raw/arrhythmia/arrhythmia.data` |
   | Cardio | https://archive.ics.uci.edu/dataset/193/cardiotocography | `data/raw/cardio/CTG.xls` |
   | Satellite | https://archive.ics.uci.edu/dataset/146/statlog+landsat+satellite | `data/raw/satellite/sat.trn`, `sat.tst` |
   | Thyroid | https://archive.ics.uci.edu/dataset/102/thyroid+disease | `data/raw/thyroid/ann-train.data` |

2. Lancer les scripts **depuis la racine du dépôt**, dans cet ordre :

   | Script | Rôle | Produit |
   |---|---|---|
   | `src/prepare_data.py` | construit les étiquettes ODDS et vérifie les effectifs | `data/processed/*.npz` |
   | `src/protocole_v3.py` | expériences principales (30 graines, découpage 50/25/25) : stratégies de seuil × détecteurs, grilles ψ et nombre d'arbres | `results/protocole_v3_strategies.csv`, `results/protocole_v3_hyper.csv` |
   | `src/analysis_v3.py` | tests H2, détecteurs, H3 (Wilcoxon, bootstrap, Holm) | `results/stats_v3.csv`, Tableaux 2–3, Figures 1–2 |
   | `src/h1_contamination.py` | H1 : AUC/AP/F1 selon la contamination | `results/h1_contamination.csv`, §5.1 |
   | `src/analysis_f1_seuil_hyper.py` | comparaison seuil vs hyperparamètres sur le F1 | `results/stats_f1_seuil_hyper.csv`, Tableau 4, Figure 3 |

3. Copier les figures générées dans l'article et dans la présentation :

   ```bash
   cp figures/v3_*.png paper/figures/
   cp figures/v3_*.png presentation/figures/
   ```

## Scripts exploratoires (non utilisés dans l'article)

`experiments.py`, `experiments_v2.py`, `analysis.py`, `analysis_v2.py`, `baseline.py`, `sensitivity.py` et `protocole_seuil.py` correspondent à l'analyse exploratoire décrite dans les limites de l'article. Dans cette analyse, les seuils étaient calculés sur toutes les données, sans découpage validation/test. Ces scripts sont conservés pour la traçabilité. Leurs sorties (`results/results*.csv`, `stats.csv`, `stats_v2.csv`, `protocole_seuil.csv`, `protocole_stats.csv`, `sensibilite_plage.csv` et les figures `h1_*`, `h2_*`, `h3_*`, `protocole_seuil.png`) ne sont pas citées dans l'article.

## Compiler l'article

Sur Overleaf : créer un projet vide, puis importer `main.tex`, `references.bib` et le dossier `figures/` en gardant la même arborescence. Compiler avec pdfLaTeX. La classe `acmart` est déjà installée sur Overleaf.

## Environnement

Python 3.12, scikit-learn 1.9.1, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Matplotlib 3.11.2 (voir `requirements.txt`).
