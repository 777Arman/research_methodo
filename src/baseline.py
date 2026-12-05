import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, f1_score

d = np.load("data/processed/thyroid.npz")
X, y = d["X"], d["y"]

model = IsolationForest(random_state=0).fit(X)
score = -model.score_samples(X)                # plus le score est élevé, plus le point est anormal
pred = (model.predict(X) == -1).astype(int)    # décision avec le seuil par défaut

print(f"AUC={roc_auc_score(y, score):.3f}  F1={f1_score(y, pred):.3f}")