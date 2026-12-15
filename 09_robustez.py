# %% [markdown]
# # Paso 9 · Robustez: ¿el modelo depende solo de "convive o está casado(a)"?
# La convivencia o el matrimonio adolescente puede ser **consecuencia** del abandono
# y no solo una señal previa. Si el modelo solo funcionara gracias a esa variable,
# sería sospechoso. Se repite el flujo completo (CV → umbral por máximo F1 → prueba
# 2025) quitando esa variable y, además, el parentesco (ser jefe/cónyuge del hogar),
# que está muy ligado a ella.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path.cwd()))
from src.config import CATEGORICAS, COLORES, FIGURAS, NUMERICAS, OBJETIVO, TABLAS
from src.modelado import cargar_datos, metricas, pliegues, umbral_max_f1

entrenamiento, prueba = cargar_datos()
y, yp = entrenamiento[OBJETIVO].to_numpy(), prueba[OBJETIVO].to_numpy()


def logistica(num, cat):
    prep = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat)])
    return Pipeline([("prep", prep), ("modelo", LogisticRegression(max_iter=3000))])


VARIANTES = {
    "Modelo completo": [],
    "Sin convivencia/matrimonio": ["en_union"],
    "Sin convivencia ni parentesco": ["en_union", "parentesco"],
}

# %% Flujo completo para cada variante
filas = []
for nombre, quitar in VARIANTES.items():
    num = [c for c in NUMERICAS if c not in quitar]
    cat = [c for c in CATEGORICAS if c not in quitar]
    X, Xp = entrenamiento[num + cat], prueba[num + cat]
    oof = np.zeros(len(y))
    for tr, va in pliegues().split(X, y):
        oof[va] = logistica(num, cat).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    t = umbral_max_f1(y, oof)                                   # umbral elegido sin ver 2025
    prob = logistica(num, cat).fit(X, y).predict_proba(Xp)[:, 1]
    cv, test = metricas(y, oof, t), metricas(yp, prob, t)
    filas.append({"variante": nombre, "umbral_cv": t, "PR_AUC_cv": cv["PR_AUC"],
                  "ROC_AUC_2025": test["ROC_AUC"], "PR_AUC_2025": test["PR_AUC"],
                  "sensibilidad_2025": test["sensibilidad"], "precision_2025": test["precision"],
                  "F1_2025": test["F1"], "VP_2025": test["VP"], "FP_2025": test["FP"]})
tabla = pd.DataFrame(filas)
tabla.round(4).to_csv(TABLAS / "paso9_robustez.csv", index=False)
print(tabla.round(3).to_string(index=False))

base, sin = tabla.iloc[0], tabla.iloc[1]
print(f"\nSin la variable de convivencia el F1 en 2025 pasa de {base.F1_2025:.3f} a {sin.F1_2025:.3f} "
      f"y la PR-AUC de {base.PR_AUC_2025:.3f} a {sin.PR_AUC_2025:.3f}.")
print("→ El modelo pierde algo de capacidad, pero sigue muy por encima del azar "
      f"({yp.mean():.3f}): edad, rezago, años de estudio y el hogar explican la mayor parte.")

# %% Figura
fig, ax = plt.subplots(figsize=(9.5, 4))
x = np.arange(len(tabla))
for k, (col, etiqueta, color) in enumerate([("PR_AUC_2025", "PR-AUC", COLORES["Umbral"]),
                                            ("F1_2025", "F1 (umbral por CV)", "#333333"),
                                            ("sensibilidad_2025", "sensibilidad", COLORES["positivo"]),
                                            ("precision_2025", "precisión", COLORES["negativo"])]):
    pos = x + (k - 1.5) * 0.2
    ax.bar(pos, tabla[col], width=0.18, color=color, label=etiqueta)
    for xi, v in zip(pos, tabla[col]):
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5)
ax.axhline(yp.mean(), color="#9c9c9c", ls="--", lw=1)
ax.text(-0.48, yp.mean() + 0.012, f"azar = {yp.mean():.3f}", fontsize=9, color="#555555", ha="left")
ax.set_xlim(-0.5, len(tabla) - 0.5); ax.set_xticks(x, tabla.variante); ax.set_ylim(0, 0.85); ax.legend(ncol=4, loc="upper center", fontsize=9)
ax.grid(axis="x", visible=False)
ax.set_title("El modelo sigue funcionando sin la variable de convivencia (prueba 2025)")
fig.savefig(FIGURAS / "fig11_robustez.png"); plt.show()
