# %% [markdown]
# # Paso 8 · Evaluación final en 2025, comparación e interpretación
# Todas las estrategias se entrenan con 2022–2024 y se evalúan **una sola vez** en
# 2025. El umbral de la estrategia "Umbral" se fijó en el paso 6 con validación
# cruzada, no con estos datos. Se agrega un segundo modelo (Gradient Boosting) para
# comparar algoritmos, también con su umbral elegido por validación cruzada.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, str(Path.cwd()))
from src.config import (CATEGORICAS, COLORES, COSTO_FN, COSTO_FP, FIGURAS, NUMERICAS, SEMILLA, TABLAS)
from src.modelado import ESTRATEGIAS, cargar_datos, crear_pipeline, metricas, predicciones_oof, separar, umbral_max_f1

entrenamiento, prueba = cargar_datos()
X, y = separar(entrenamiento)
Xp, yp = separar(prueba)
print(f"Prueba 2025: {len(yp):,} adolescentes, {yp.sum()} fuera de la escuela ({yp.mean():.1%})")

# %% 1. Umbral elegido con validación cruzada (paso 6)
t_umbral = umbral_max_f1(y, np.load(TABLAS / "oof_base.npy"))
gb = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                            l2_regularization=1.0, random_state=SEMILLA)
t_gb = umbral_max_f1(y, predicciones_oof("Base", X, y, modelo=gb()))
print(f"Umbral logística (CV) = {t_umbral:.2f} | umbral Gradient Boosting (CV) = {t_gb:.2f}")

# %% 2. Entrenar y evaluar
prob, filas = {}, []
for e in ESTRATEGIAS:
    prob[e] = crear_pipeline(e).fit(X, y).predict_proba(Xp)[:, 1]
    filas.append({"estrategia": e, **metricas(yp, prob[e], 0.5)})
prob["Umbral"] = prob["Base"]
filas.append({"estrategia": "Umbral", **metricas(yp, prob["Base"], t_umbral)})
prob["GBoost + umbral"] = crear_pipeline("Base", gb()).fit(X, y).predict_proba(Xp)[:, 1]
filas.append({"estrategia": "GBoost + umbral", **metricas(yp, prob["GBoost + umbral"], t_gb)})
tabla = pd.DataFrame(filas)
tabla["costo"] = COSTO_FP * tabla.FP + COSTO_FN * tabla.FN

# %% 3. Intervalos de confianza bootstrap al 95 % (F1 y PR-AUC)
rng = np.random.default_rng(SEMILLA)
idx = [rng.integers(0, len(yp), len(yp)) for _ in range(1000)]
umbrales = dict(zip(tabla.estrategia, tabla.umbral))
for nombre in tabla.estrategia:
    p, t = prob[nombre], umbrales[nombre]
    f1s = [f1_score(yp[i], p[i] >= t) for i in idx]
    aps = [average_precision_score(yp[i], p[i]) for i in idx]
    tabla.loc[tabla.estrategia == nombre, "F1_IC95"] = f"[{np.percentile(f1s, 2.5):.3f}; {np.percentile(f1s, 97.5):.3f}]"
    tabla.loc[tabla.estrategia == nombre, "PR_AUC_IC95"] = f"[{np.percentile(aps, 2.5):.3f}; {np.percentile(aps, 97.5):.3f}]"
tabla.round(4).to_csv(TABLAS / "paso8_resultados_prueba_2025.csv", index=False)
cols = ["estrategia", "umbral", "exactitud", "sensibilidad", "precision", "F1", "F1_IC95", "PR_AUC", "VP", "FP", "FN", "costo"]
print(tabla[cols].round(3).to_string(index=False))

# %% 4. Figura resumen (como la diapositiva 16)
orden = ESTRATEGIAS + ["Umbral"]
t2 = tabla.set_index("estrategia").loc[orden]
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(orden))
ax.bar(x - 0.2, t2.sensibilidad, 0.38, color=COLORES["positivo"], label="sensibilidad")
ax.bar(x + 0.2, t2.precision, 0.38, color=COLORES["negativo"], label="precisión")
ax.plot(x, t2.F1, color="#333333", marker="D", lw=0, ms=8, label="F1")
for xi, (s, p_, f) in enumerate(zip(t2.sensibilidad, t2.precision, t2.F1)):
    ax.text(xi - 0.2, s + 0.015, f"{s:.2f}", ha="center", fontsize=8.5)
    ax.text(xi + 0.2, p_ + 0.015, f"{p_:.2f}", ha="center", fontsize=8.5)
ax.set_xticks(x, [(o if o != "Umbral" else f"Umbral (t = {t_umbral:.2f})") + f"\nF1 = {f:.2f}"
                  for o, f in zip(orden, t2.F1)])
ax.set_ylim(0, 1.05); ax.legend(ncol=3, loc="upper center"); ax.grid(axis="x", visible=False)
ax.set_title("Resultados en datos nunca vistos (ENAHO 2025)")
fig.savefig(FIGURAS / "fig09_resultados_2025.png"); plt.show()

# %% 5. Interpretación: razones de momios (odds ratios) del modelo base
pipe = crear_pipeline("Base").fit(X, y)
nombres = pipe.named_steps["prep"].get_feature_names_out()
coef = pipe.named_steps["modelo"].coef_[0]
orx = pd.DataFrame({"variable": [n.split("__", 1)[1] for n in nombres], "coef": coef, "OR": np.exp(coef)})
orx = orx.reindex(orx.coef.abs().sort_values(ascending=False).index)
orx.round(3).to_csv(TABLAS / "paso8_odds_ratios.csv", index=False)
print("\nVariables más influyentes (numéricas: por cada desviación estándar):")
print(orx.head(12).round(2).to_string(index=False))
ETIQUETAS = {
    "en_union_si": "Convive o está casado(a)", "edad": "Edad (+1 DE)", "anios_estudio": "Años de estudio (+1 DE)",
    "rezago": "Rezago escolar (+1 DE)", "jefe_anios_estudio": "Educación del jefe de hogar (+1 DE)",
    "parentesco_hijo(a)": "Es hijo(a) del jefe", "parentesco_nieto(a)": "Es nieto(a) del jefe",
    "parentesco_jefe/conyuge": "Es jefe(a) o cónyuge", "area_urbana": "Vive en área urbana",
    "sexo_mujer": "Mujer", "jefe_mujer_si": "Jefa de hogar mujer", "tamano_hogar": "Tamaño del hogar (+1 DE)",
}
orx["etiqueta"] = [ETIQUETAS.get(v, v.replace("dominio_", "Dominio: ").replace("lengua_materna_", "Lengua materna: "))
                   for v in orx.variable]
top = orx.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top.etiqueta, top.OR, color=[COLORES["positivo"] if v > 1 else COLORES["negativo"] for v in top.OR], height=0.6)
ax.axvline(1, color="#333333", lw=1); ax.set_xscale("log")
for yi, v in enumerate(top.OR):
    ax.text(v * (1.08 if v > 1 else 0.92), yi, f"{v:.2f}", va="center", ha="left" if v > 1 else "right", fontsize=9)
ax.set_xlim(0.1, 40)
from matplotlib.ticker import FixedLocator, FuncFormatter
ax.xaxis.set_major_locator(FixedLocator([0.1, 0.25, 0.5, 1, 2, 5, 10, 20]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("Razón de momios (escala log): >1 aumenta el riesgo, <1 lo reduce")
ax.set_title("¿Qué se asocia a estar fuera de la escuela?"); ax.grid(axis="y", visible=False)
fig.savefig(FIGURAS / "fig10_odds_ratios.png"); plt.show()

# %% 6. Uso práctico: si solo se puede visitar al 10 % con mayor riesgo
p = prob["Base"]
for frac in [0.05, 0.10, 0.20]:
    k = int(len(p) * frac)
    elegidos = np.argsort(-p)[:k]
    print(f"Visitar al {frac:.0%} de mayor riesgo ({k:,}) detecta {yp[elegidos].sum()} de {yp.sum()} casos "
          f"({yp[elegidos].sum() / yp.sum():.0%}); al azar se detectarían ≈ {yp.sum() * frac:.0f}")

# %% 7. Mirada a Puno (2025)
pu = prueba.assign(prob=p, alerta=(p >= t_umbral).astype(int))
pu = pu[pu.departamento == "21"]
print(f"\nPuno 2025: {len(pu)} adolescentes, {pu.fuera_escuela.sum()} fuera de la escuela; "
      f"riesgo medio predicho {pu.prob.mean():.1%} vs nacional {p.mean():.1%}")
print(f"Alertas emitidas en Puno: {pu.alerta.sum()} | casos reales detectados: "
      f"{int(((pu.alerta == 1) & (pu.fuera_escuela == 1)).sum())} de {pu.fuera_escuela.sum()}")
