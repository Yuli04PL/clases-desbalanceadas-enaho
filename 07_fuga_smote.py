# %% [markdown]
# # Paso 7 · Error clásico: aplicar SMOTE antes de validar
# Si se generan los sintéticos con TODO el conjunto y después se hace validación
# cruzada, los pliegues de validación contienen puntos sintéticos fabricados con
# vecinos que están en entrenamiento → la métrica sale inflada (fuga de información).

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline as SkPipeline

sys.path.insert(0, str(Path.cwd()))
from src.config import COLORES, FIGURAS, SEMILLA, TABLAS
from src.modelado import cargar_datos, crear_pipeline, metricas, pliegues, separar

entrenamiento, prueba = cargar_datos()
X, y = separar(entrenamiento)
Xp, yp = separar(prueba)

# %% 1. INCORRECTO: SMOTE-NC sobre todo el entrenamiento y luego validación cruzada
smote = crear_pipeline("SMOTE-NC").steps[0][1]
X_res, y_res = smote.fit_resample(X, y)
sin_remuestreo = crear_pipeline("Base")          # prep + logística
f1_incorrecto = cross_val_score(sin_remuestreo, X_res, y_res, cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA),
                                scoring="f1").mean()

# %% 2. CORRECTO: SMOTE-NC dentro del pipeline (solo en el entrenamiento de cada pliegue)
f1_correcto = cross_val_score(crear_pipeline("SMOTE-NC"), X, y, cv=pliegues(), scoring="f1").mean()

# %% 3. La realidad: entrenar con 2022–2024 y medir en 2025 (datos nunca vistos)
modelo = crear_pipeline("SMOTE-NC").fit(X, y)
f1_real = metricas(yp, modelo.predict_proba(Xp)[:, 1], 0.5)["F1"]

print(f"F1 con SMOTE antes de validar (incorrecto): {f1_incorrecto:.3f}")
print(f"F1 con SMOTE dentro del pipeline (correcto): {f1_correcto:.3f}")
print(f"F1 real en 2025                            : {f1_real:.3f}")
print(f"→ La validación con fuga promete {f1_incorrecto / f1_real:.1f} veces el F1 que realmente se obtiene.")
with open(TABLAS / "paso7_fuga_smote.csv", "w") as f:
    f.write("forma,F1\n")
    f.write(f"SMOTE antes de validar (CV),{f1_incorrecto:.4f}\nSMOTE dentro del pipeline (CV),{f1_correcto:.4f}\n"
            f"Prueba 2025,{f1_real:.4f}\n")

# %% 4. Figura
fig, ax = plt.subplots(figsize=(7.5, 3.8))
nombres = ["SMOTE antes\nde validar", "SMOTE dentro\ndel pipeline", "Prueba real\n2025"]
vals = [f1_incorrecto, f1_correcto, f1_real]
ax.bar(nombres, vals, color=[COLORES["positivo"], COLORES["SMOTE-NC"], "#555555"], width=0.55)
for i, v in enumerate(vals):
    ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=11, fontweight="bold")
ax.text(0, f1_incorrecto / 2, "✗ fuga", ha="center", color="white", fontsize=12, fontweight="bold")
ax.text(1, f1_correcto / 2, "✓", ha="center", color="white", fontsize=16, fontweight="bold")
ax.set_ylim(0, 1.05); ax.set_ylabel("F1"); ax.grid(axis="x", visible=False)
ax.set_title("SMOTE antes de validar infla la métrica")
fig.tight_layout(); fig.savefig(FIGURAS / "fig08_fuga_smote.png"); plt.show()
