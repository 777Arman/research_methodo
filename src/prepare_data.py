from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

def save(name, X, y, expected_n, expected_anom):
    assert X.shape[0] == expected_n, f"{name}: {X.shape[0]} lignes au lieu de {expected_n}"
    assert y.sum() == expected_anom, f"{name}: {y.sum()} anomalies au lieu de {expected_anom}"
    np.savez(OUT / f"{name}.npz", X=X, y=y)
    print(f"{name}: X={X.shape}, anomalies={y.sum()} ({100*y.mean():.1f} %)")

# Arrhythmia : classe en dernière colonne, '?' = valeur manquante
df = pd.read_csv(RAW / "arrhythmia/arrhythmia.data", header=None, na_values="?")
df = df.dropna(axis=1)  # retire les colonnes avec valeurs manquantes
X = df.iloc[:, :-1].to_numpy(float)
y = df.iloc[:, -1].isin([3, 4, 5, 7, 8, 9, 14, 15]).astype(int).to_numpy()
save("arrhythmia", X, y, 452, 66)

# Cardio : feuille 'Raw Data', on garde NSP 1 (normal) et 3 (pathologique)
ctg = pd.read_excel(RAW / "cardio/CTG.xls", sheet_name="Raw Data")
ctg = ctg[ctg["NSP"].isin([1, 3])]
y = (ctg["NSP"] == 3).astype(int).to_numpy()

FEATURES_CTG = ["LB", "AC", "FM", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV",
                "MLTV", "Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean",
                "Median", "Variance", "Tendency"]
X = ctg[FEATURES_CTG].to_numpy(float)
save("cardio", X, y, 1831, 176)

# Satellite : train + test réunis
data = np.vstack([np.loadtxt(RAW / "satellite/sat.trn"), np.loadtxt(RAW / "satellite/sat.tst")])
X = data[:, :36]
y = np.isin(data[:, 36].astype(int), [2, 4, 5]).astype(int)
save("satellite", X, y, 6435, 2036)

# Thyroid : 6 attributs continus (colonnes 0 et 16 à 20), classe en colonne 21
d = np.loadtxt(RAW / "thyroid/ann-train.data")
X = d[:, [0, 16, 17, 18, 19, 20]]
y = (d[:, 21].astype(int) == 1).astype(int)
save("thyroid", X, y, 3772, 93)