# %% [markdown]
# # Paso 2 · Limpieza y construcción de variables
# **Población:** adolescentes de 12 a 17 años que aún **no terminan la secundaria**,
# entrevistados de **abril a diciembre** (en enero–marzo muchos todavía no se matriculan
# y aparecerían como "fuera de la escuela" sin estarlo).
#
# **Variable objetivo** `fuera_escuela` = 1 si respondió que **no está matriculado**
# este año (P306 = 2). Es la clase minoritaria.
#
# Solo se usan predictores que **existen antes** de la decisión de no matricularse
# (no se usan P307/P308 asistencia y grado actual, que serían fuga de información).

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from src.config import ARCHIVO_MODELO, ARCHIVO_PERSONAS, CATEGORICAS, NUMERICAS, OBJETIVO

p = pd.read_csv(ARCHIVO_PERSONAS, dtype=str)
num = lambda c: pd.to_numeric(p[c], errors="coerce")
for c in ["P203", "P204", "P207", "P208A", "P209", "P300A", "P301A", "P301B", "P301C", "P306", "MES", "ESTRATO", "DOMINIO"]:
    p[c] = num(c)
p["FACTOR07"] = num("FACTOR07")


# %% Años de estudio aprobados (escala habitual del INEI)
def anios_estudio(nivel, anio, grado):
    """P301A = nivel alcanzado, P301B = año aprobado, P301C = grado aprobado (primaria)."""
    anio = anio.fillna(0)
    grado = grado.fillna(anio)
    return np.select(
        [nivel.isin([1, 2, 12]), nivel == 3, nivel == 4, nivel == 5, nivel == 6,
         nivel.isin([7, 9]), nivel == 8, nivel == 10, nivel == 11],
        [0, grado, 6, 6 + anio, 11, 11 + anio, 14, 16, 18],
        default=np.nan,
    )


p["anios_estudio"] = anios_estudio(p.P301A, p.P301B, p.P301C)

# %% Variables del hogar (se calculan con TODOS los miembros del hogar)
hogar = ["ANIO", "CONGLOME", "VIVIENDA", "HOGAR"]
miembros = p[p.P204 == 1]   # solo miembros del hogar
agregados = miembros.groupby(hogar).agg(
    tamano_hogar=("CODPERSO", "size"),
    n_menores_6=("P208A", lambda e: (e < 6).sum()),
    n_mayores_65=("P208A", lambda e: (e >= 65).sum()),
).reset_index()

jefe = p[p.P203 == 1][hogar + ["P207", "P208A", "P300A", "anios_estudio"]].rename(columns={
    "P207": "jefe_sexo", "P208A": "jefe_edad", "P300A": "jefe_lengua", "anios_estudio": "jefe_anios_estudio"})
jefe = jefe.drop_duplicates(hogar)

# %% Población de estudio
a = p[(p.P208A.between(12, 17)) & (p.P301A.between(1, 5) | (p.P301A == 12))
      & (p.MES >= 4) & (p.P306.isin([1, 2]))].copy()
a = a.merge(agregados, on=hogar, how="left").merge(jefe, on=hogar, how="left")

lenguas = {4: "castellano", 1: "quechua", 2: "aimara", 3: "amazonica"}
parentesco = {3: "hijo(a)", 5: "nieto(a)", 1: "jefe/conyuge", 2: "jefe/conyuge"}
dominios = {1: "Costa Norte", 2: "Costa Centro", 3: "Costa Sur", 4: "Sierra Norte",
            5: "Sierra Centro", 6: "Sierra Sur", 7: "Selva", 8: "Lima Metropolitana"}

d = pd.DataFrame({
    "anio": a.ANIO.astype(int),
    "departamento": a.UBIGEO.str[:2],
    "factor": a.FACTOR07,
    "edad": a.P208A,
    "sexo": a.P207.map({1: "hombre", 2: "mujer"}),
    "lengua_materna": a.P300A.map(lenguas).fillna("otra"),
    "parentesco": a.P203.map(parentesco).fillna("otro pariente/no pariente"),
    "en_union": np.where(a.P209.isin([1, 2]), "si", "no"),
    "area": np.where(a.ESTRATO >= 6, "rural", "urbana"),
    "dominio": a.DOMINIO.map(dominios),
    "anios_estudio": a.anios_estudio,
    "tamano_hogar": a.tamano_hogar,
    "n_menores_6": a.n_menores_6,
    "n_mayores_65": a.n_mayores_65,
    "jefe_edad": a.jefe_edad,
    "jefe_mujer": np.where(a.jefe_sexo == 2, "si", "no"),
    "jefe_lengua_nativa": np.where(a.jefe_lengua.isin([1, 2, 3]), "si", "no"),
    "jefe_anios_estudio": a.jefe_anios_estudio,
    OBJETIVO: (a.P306 == 2).astype(int),
})
# Rezago escolar: años de atraso respecto a lo esperado para la edad (inicia 1.º a los 6)
d["rezago"] = (d.edad - 7 - d.anios_estudio).clip(lower=0)

antes = len(d)
d = d.dropna(subset=NUMERICAS + CATEGORICAS).reset_index(drop=True)
print(f"Filas con datos completos: {len(d):,} de {antes:,}")

d.to_csv(ARCHIVO_MODELO, index=False)
print(f"Guardado {ARCHIVO_MODELO.name}")
print(d.groupby("anio")[OBJETIVO].agg(["size", "sum", "mean"]).round(4))
