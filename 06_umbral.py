# %% [markdown]
# # Paso 6 · Mover el umbral y decidir con costos
# El modelo base ya ordena bien a los adolescentes por riesgo (su PR-AUC es la más alta);
# el problema estaba en cortar en 0,5. Aquí se elige el umbral con las predicciones
# fuera de pliegue del paso 4 (nunca con los datos de prueba).

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path.cwd()))
from src.config import COLORES, COSTO_FN, COSTO_FP, FIGURAS, TABLAS
from src.modelado import cargar_datos, metricas, separar, umbral_max_f1

entrenamiento, _ = cargar_datos()
_, y = separar(entrenamiento)
prob = np.load(TABLAS / "oof_base.npy")
oof = dict(np.load(TABLAS / "oof_estrategias.npz"))

# %% 1. Precisión, sensibilidad y F1 según el umbral
grilla = np.round(np.arange(0.02, 0.91, 0.01), 2)
curvas = pd.DataFrame({
    "umbral": grilla,
    "precision": [precision_score(y, prob >= t, zero_division=0) for t in grilla],
    "sensibilidad": [recall_score(y, prob >= t) for t in grilla],
    "F1": [f1_score(y, prob >= t) for t in grilla],
})
curvas["costo"] = [COSTO_FP * ((prob >= t) & (y == 0)).sum() + COSTO_FN * ((prob < t) & (y == 1)).sum()
                   for t in grilla]
curvas.round(4).to_csv(TABLAS / "paso6_curvas_umbral.csv", index=False)

t_f1 = umbral_max_f1(y, prob)
t_costo = COSTO_FP / (COSTO_FP + COSTO_FN)            # t* = c_FP / (c_FP + c_FN)
t_costo_empirico = float(curvas.loc[curvas.costo.idxmin(), "umbral"])
print(f"Umbral que maximiza F1 (CV)          : {t_f1:.2f}")
print(f"Umbral teórico por costos 1:{COSTO_FN}        : {t_costo:.2f}")
print(f"Umbral con menor costo observado (CV): {t_costo_empirico:.2f}")

# %% 2. Comparar umbrales
filas = []
for nombre, t in [("0,5 (por defecto)", 0.5), ("máx. F1", t_f1), (f"costos 1:{COSTO_FN}", t_costo)]:
    m = metricas(y, prob, t)
    m["costo_total"] = COSTO_FP * m["FP"] + COSTO_FN * m["FN"]
    filas.append({"umbral_regla": nombre, **m})
tabla = pd.DataFrame(filas)
tabla.round(4).to_csv(TABLAS / "paso6_umbrales.csv", index=False)
print(tabla[["umbral_regla", "umbral", "sensibilidad", "precision", "F1", "VP", "FP", "FN", "costo_total"]]
      .round(3).to_string(index=False))

# %% 3. Mover el umbral del modelo base ≈ usar pesos (sin reentrenar)
m_pesos = metricas(y, oof["Pesos"], 0.5)
t_equiv = float(grilla[np.argmin(np.abs(curvas.sensibilidad - m_pesos["sensibilidad"]))])
m_equiv = metricas(y, prob, t_equiv)
print(f"\nPesos (t = 0,5)        : sensibilidad {m_pesos['sensibilidad']:.3f}, precisión {m_pesos['precision']:.3f}")
print(f"Base con t = {t_equiv:.2f}     : sensibilidad {m_equiv['sensibilidad']:.3f}, precisión {m_equiv['precision']:.3f}")
print("→ Los pesos 'mueven' implícitamente el umbral: las probabilidades del modelo con pesos ya no son")
print("  probabilidades reales, por eso la regla t* = c_FP/(c_FP+c_FN) solo vale con el modelo base.")
m_pesos_02 = metricas(y, oof["Pesos"], t_costo)
print(f"Error típico: aplicar t* = {t_costo:.2f} al modelo con pesos → sensibilidad {m_pesos_02['sensibilidad']:.3f}, "
      f"precisión {m_pesos_02['precision']:.3f} (doble corrección)")

# %% 4. Figura
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.plot(curvas.umbral, curvas.precision, color=COLORES["negativo"], lw=2, label="precisión")
ax.plot(curvas.umbral, curvas.sensibilidad, color=COLORES["positivo"], lw=2, label="sensibilidad")
ax.plot(curvas.umbral, curvas.F1, color="#333333", lw=2, label="F1")
for t, txt in [(t_f1, f"máx. F1\nt = {t_f1:.2f}"), (0.5, "t = 0,5")]:
    ax.axvline(t, color="#9c9c9c", ls="--", lw=1)
    ax.text(t + 0.01, 0.93, txt, fontsize=9, va="top")
ax.set_xlabel("Umbral"); ax.set_ylim(0, 1.02); ax.legend(loc="center right")
ax.set_title("Precisión frente a sensibilidad")
ax = axes[1]
ax.plot(curvas.umbral, curvas.costo, color=COLORES["Umbral"], lw=2)
ax.axvline(t_costo, color="#9c9c9c", ls="--", lw=1)
ax.text(t_costo + 0.01, curvas.costo.max() * 0.95, f"t* = 1/(1+{COSTO_FN}) = {t_costo:.2f}", fontsize=9, va="top")
ax.set_xlabel("Umbral"); ax.set_ylabel(f"Costo = FP + {COSTO_FN}·FN")
ax.set_title("Los costos definen el umbral")
fig.tight_layout(); fig.savefig(FIGURAS / "fig07_umbral.png"); plt.show()
