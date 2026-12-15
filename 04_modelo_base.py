# %% [markdown]
# # Paso 4 · Modelo base y el problema de la exactitud engañosa
# Regresión logística sin ningún tratamiento del desbalance. Todo se evalúa con
# **validación cruzada estratificada de 5 pliegues** sobre 2022–2024; el año 2025
# queda guardado para la prueba final (paso 8).

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, str(Path.cwd()))
from src.config import COLORES, FIGURAS, TABLAS
from src.modelado import cargar_datos, metricas, predicciones_oof, separar

entrenamiento, _ = cargar_datos()
X, y = separar(entrenamiento)
print(f"Entrenamiento 2022–2024: {len(y):,} adolescentes, {y.sum():,} fuera de la escuela ({y.mean():.1%})")

# %% 1. El clasificador trivial: "nadie abandona"
trivial = metricas(y, np.zeros(len(y)) + 1e-9)
print(f"Siempre 'matriculado' → exactitud = {trivial['exactitud']:.3f}, sensibilidad = {trivial['sensibilidad']:.3f}")

# %% 2. Regresión logística base, umbral 0,5
prob_base = predicciones_oof("Base", X, y)
np.save(TABLAS / "oof_base.npy", prob_base)
m = metricas(y, prob_base, 0.5)
print(f"Base (t = 0,5): exactitud = {m['exactitud']:.3f} | sensibilidad = {m['sensibilidad']:.3f} | "
      f"precisión = {m['precision']:.3f} | F1 = {m['F1']:.3f}")
print(f"Matriz de confusión: VP = {m['VP']}, FN = {m['FN']}, FP = {m['FP']}, VN = {m['VN']}")
pd.DataFrame([{"modelo": "Siempre 0", **trivial}, {"modelo": "Logística base", **m}]).round(4) \
  .to_csv(TABLAS / "paso4_base.csv", index=False)

# %% 3. Figura: exactitud engañosa + matriz de confusión
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1, 1.1]})
ax = axes[0]
etiquetas = ["Exactitud", "Sensibilidad"]
for i, (nombre, met, color) in enumerate([("Siempre 'matriculado'", trivial, "#b8c7da"),
                                          ("Logística base", m, COLORES["Base"])]):
    vals = [met["exactitud"], met["sensibilidad"]]
    pos = np.arange(2) + (i - 0.5) * 0.36
    ax.bar(pos, vals, width=0.34, color=color, label=nombre)
    for x_, v in zip(pos, vals):
        ax.text(x_, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
ax.set_xticks(range(2), etiquetas); ax.set_ylim(0, 1.15); ax.legend(loc="upper right", fontsize=9)
ax.set_title("La exactitud engaña"); ax.grid(axis="x", visible=False)

ax = axes[1]
mat = np.array([[m["VP"], m["FN"]], [m["FP"], m["VN"]]])
ax.imshow([[1, 0], [0, 1]], cmap="Blues", vmin=-1, vmax=3)
for (i, j), v in np.ndenumerate(mat):
    nombre = [["VP", "FN"], ["FP", "VN"]][i][j]
    ax.text(j, i, f"{nombre}\n{v:,}", ha="center", va="center", fontsize=13, fontweight="bold")
ax.set_xticks([0, 1], ["Predice: fuera", "Predice: matriculado"])
ax.set_yticks([0, 1], ["Real: fuera", "Real: matriculado"])
ax.grid(False); ax.set_title("Matriz de confusión (t = 0,5)")
fig.tight_layout(); fig.savefig(FIGURAS / "fig04_exactitud_enganosa.png"); plt.show()

# %% 4. Curva ROC vs curva Precisión–Sensibilidad
fpr, tpr, _ = roc_curve(y, prob_base)
prec, rec, _ = precision_recall_curve(y, prob_base)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(fpr, tpr, color=COLORES["Pesos"], lw=2)
axes[0].plot([0, 1], [0, 1], color="#9c9c9c", ls="--", lw=1)
axes[0].set_title(f"ROC parece excelente: AUC = {m['ROC_AUC']:.3f}")
axes[0].set_xlabel("FP / negativos"); axes[0].set_ylabel("VP / positivos")
axes[1].plot(rec, prec, color=COLORES["positivo"], lw=2)
axes[1].axhline(y.mean(), color="#9c9c9c", ls="--", lw=1)
axes[1].text(0.6, y.mean() + 0.03, f"azar = {y.mean():.3f}", color="#555555")
axes[1].set_title(f"PR dice más: PR-AUC = {m['PR_AUC']:.3f}")
axes[1].set_xlabel("Sensibilidad"); axes[1].set_ylabel("Precisión"); axes[1].set_ylim(0, 1.02)
fig.tight_layout(); fig.savefig(FIGURAS / "fig05_roc_vs_pr.png"); plt.show()
