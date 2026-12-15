# %% [markdown]
# # Paso 5 · Pliegues estratificados, remuestreo y pesos por clase
# Se comparan cinco estrategias con la **misma** regresión logística y los **mismos**
# 5 pliegues estratificados. El remuestreo está dentro del pipeline (imblearn), así
# que solo se aplica a la parte de entrenamiento de cada pliegue.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path.cwd()))
from src.config import COLORES, FIGURAS, SEMILLA, TABLAS
from src.modelado import ESTRATEGIAS, cargar_datos, metricas, pliegues, predicciones_oof, separar

entrenamiento, _ = cargar_datos()
X, y = separar(entrenamiento)

# %% 1. ¿Por qué estratificar? Positivos por pliegue
normal = [int(y[va].sum()) for _, va in KFold(5, shuffle=True, random_state=7).split(X)]
estrat = [int(y[va].sum()) for _, va in pliegues().split(X, y)]
print("Positivos por pliegue con KFold simple   :", normal)
print("Positivos por pliegue con StratifiedKFold:", estrat)

# %% 2. Pesos por clase: w_k = n / (K · n_k)
w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
n, n1 = len(y), y.sum()
print(f"w_0 = {n} / (2 · {n - n1}) = {w[0]:.2f}   |   w_1 = {n} / (2 · {n1}) = {w[1]:.2f}")
print(f"Cada adolescente fuera de la escuela 'pesa' {w[1] / w[0]:.0f} veces más en la función de pérdida")

# %% 3. Tamaño del conjunto de entrenamiento tras cada remuestreo (un pliegue de ejemplo)
from src.modelado import crear_pipeline
tr, _ = next(pliegues().split(X, y))
for e in ["Submuestreo", "Sobremuestreo", "SMOTE-NC"]:
    Xr, yr = crear_pipeline(e).steps[0][1].fit_resample(X.iloc[tr], y[tr])
    print(f"{e:14s}: {len(yr):6,} filas  ({(yr == 0).sum():,} negativos / {(yr == 1).sum():,} positivos)")

# %% 4. Comparación con validación cruzada (umbral 0,5)
filas, oof = [], {}
for e in ESTRATEGIAS:
    oof[e] = predicciones_oof(e, X, y)
    filas.append({"estrategia": e, **metricas(y, oof[e], 0.5)})
    print(f"{e:14s} listo")
tabla = pd.DataFrame(filas)
tabla.round(4).to_csv(TABLAS / "paso5_estrategias_cv.csv", index=False)
np.savez(TABLAS / "oof_estrategias.npz", **{k.replace("-", "_"): v for k, v in oof.items()})
print(tabla[["estrategia", "exactitud", "sensibilidad", "precision", "F1", "PR_AUC", "VP", "FP"]].round(3).to_string(index=False))

# %% 5. Figura: sensibilidad y precisión por estrategia
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(ESTRATEGIAS))
for k, (met, color) in enumerate([("sensibilidad", COLORES["positivo"]), ("precision", COLORES["negativo"]),
                                  ("F1", "#555555")]):
    vals = tabla[met].to_numpy()
    ax.bar(x + (k - 1) * 0.26, vals, width=0.24, color=color, label=met.replace("precision", "precisión"))
    for xi, v in zip(x + (k - 1) * 0.26, vals):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5)
ax.set_xticks(x, ESTRATEGIAS); ax.set_ylim(0, 1.05); ax.legend(ncol=3, loc="upper center")
ax.set_title("Rebalancear sube la sensibilidad a costa de la precisión (t = 0,5, CV 5 pliegues)")
ax.grid(axis="x", visible=False)
fig.savefig(FIGURAS / "fig06_estrategias_cv.png"); plt.show()
