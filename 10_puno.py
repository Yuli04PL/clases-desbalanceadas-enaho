# %% [markdown]
# # Paso 10 · Puno: menos abandono, y por eso necesita su propio umbral
# Se usan predicciones "fuera de muestra" para todos los años: las de validación
# cruzada para 2022–2024 (paso 4) y las del modelo entrenado con 2022–2024 para 2025.
# Así cada adolescente de Puno se predice con un modelo que no lo vio.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from src.config import COLORES, FIGURAS, OBJETIVO, TABLAS
from src.modelado import cargar_datos, crear_pipeline, separar, umbral_max_f1

entrenamiento, prueba = cargar_datos()
X, y = separar(entrenamiento)
Xp, _ = separar(prueba)
oof = np.load(TABLAS / "oof_base.npy")
t_nacional = umbral_max_f1(y, oof)
d = pd.concat([entrenamiento.assign(prob=oof),
               prueba.assign(prob=crear_pipeline("Base").fit(X, y).predict_proba(Xp)[:, 1])], ignore_index=True)
d["region"] = np.where(d.departamento == "21", "Puno", "Resto del Perú")


def tasa(g):
    return (g[OBJETIVO] * g.factor).sum() / g.factor.sum()


# %% 1. Puno frente al resto del país, por año (tasas ponderadas)
por_anio = d.groupby(["anio", "region"]).apply(tasa, include_groups=False).unstack()
por_anio.round(4).to_csv(TABLAS / "paso10_puno_por_anio.csv")
print("Tasa ponderada de adolescentes fuera de la escuela:")
print((por_anio * 100).round(1).to_string())

pu = d[d.region == "Puno"]
print(f"\nMuestra de Puno 2022–2025: {len(pu)} adolescentes, {pu[OBJETIVO].sum()} fuera de la escuela "
      f"({pu[OBJETIVO].mean():.1%} sin ponderar)")
print(f"Perfil en Puno: rural {pu.area.eq('rural').mean():.0%}, lengua materna quechua/aimara "
      f"{pu.lengua_materna.isin(['quechua', 'aimara']).mean():.0%}")

# %% 2. ¿El modelo nacional está bien calibrado para Puno?
calib = d.groupby("region").agg(n=(OBJETIVO, "size"), casos=(OBJETIVO, "sum"),
                                 observado=(OBJETIVO, "mean"), predicho=("prob", "mean"))
calib.round(4).to_csv(TABLAS / "paso10_calibracion_puno.csv")
print("\nRiesgo predicho vs observado (sin ponderar):")
print(calib.round(4).to_string())
r = calib.loc["Puno"]
print(f"→ En Puno el modelo predice {r.predicho:.2%} de riesgo medio pero se observa {r.observado:.2%}: "
      "lo subestima a la mitad. Puno es Sierra Sur, el dominio de menor riesgo, y el modelo aplica esa regla general "
      "a todos sus adolescentes. Ojo: son solo 12 casos, así que es una señal y no una conclusión firme.")

# %% 3. Umbral nacional vs priorización dentro de Puno
filas = []
alertas = pu.prob >= t_nacional
filas.append({"regla": f"Umbral nacional (t = {t_nacional:.2f})", "alertas": int(alertas.sum()),
              "casos_detectados": int((alertas & (pu[OBJETIVO] == 1)).sum())})
for frac in [0.05, 0.10, 0.20]:
    k = int(np.ceil(len(pu) * frac))
    top = pu.nlargest(k, "prob")
    filas.append({"regla": f"Top {frac:.0%} de riesgo dentro de Puno", "alertas": k,
                  "casos_detectados": int(top[OBJETIVO].sum())})
reglas = pd.DataFrame(filas)
reglas["casos_totales"] = int(pu[OBJETIVO].sum())
reglas["esperado_al_azar"] = (reglas.alertas * pu[OBJETIVO].mean()).round(1)
reglas.to_csv(TABLAS / "paso10_reglas_puno.csv", index=False)
print("\n" + reglas.to_string(index=False))
t_puno = float(pu.nlargest(int(np.ceil(len(pu) * 0.10)), "prob").prob.min())
print(f"\n→ Priorizar al 10 % de mayor riesgo de Puno equivale a usar un umbral regional ≈ {t_puno:.3f}, "
      f"mucho menor que el nacional ({t_nacional:.2f}): en Puno el evento es aún más raro.")

# %% 4. Figura
fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
for region, color in [("Resto del Perú", COLORES["negativo"]), ("Puno", COLORES["positivo"])]:
    ax.plot(por_anio.index, por_anio[region] * 100, marker="o", lw=2, color=color, label=region)
ax.set_xticks(por_anio.index, [str(a) for a in por_anio.index]); ax.set_ylabel("% fuera de la escuela (ponderado)")
if por_anio.loc[2023, "Puno"] == 0:
    ax.set_xticks(por_anio.index, [f"{a}*" if a == 2023 else str(a) for a in por_anio.index])
    ax.set_xlabel("* 0 casos en la muestra de Puno 2023", fontsize=9, color="#555555")
ax.set_ylim(0, 5); ax.legend(loc="upper center", ncol=2); ax.set_title("Puno siempre por debajo del país")
ax = axes[1]
ax.barh(reglas.regla[::-1], reglas.casos_detectados[::-1], color=["#b8c7da"] * 3 + [COLORES["Base"]], height=0.55)
for yi, (det, tot, al) in enumerate(zip(reglas.casos_detectados[::-1], reglas.casos_totales[::-1], reglas.alertas[::-1])):
    ax.text(det + 0.15, yi, f"{det} de {tot} casos ({al} alertas)", va="center", fontsize=9.5)
ax.set_xlim(0, reglas.casos_totales.max() * 1.6); ax.grid(axis="y", visible=False)
ax.set_xlabel("Casos reales detectados en Puno, 2022–2025")
ax.set_title("Con el umbral nacional casi no hay alertas en Puno")
fig.tight_layout(); fig.savefig(FIGURAS / "fig12_puno.png"); plt.show()
