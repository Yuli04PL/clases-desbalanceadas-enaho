# %% [markdown]
# # Paso 1 · Integración de los microdatos de la ENAHO 2022–2025
# Une, para cada año, el **Módulo 200** (características de los miembros del hogar)
# con el **Módulo 300** (educación) mediante la llave de persona
# CONGLOME + VIVIENDA + HOGAR + CODPERSO. Solo se leen las columnas necesarias.
#
# Fuente: INEI, Microdatos ENAHO (Condiciones de Vida y Pobreza), encuesta anual.
# Códigos de encuesta: 2022 = 784, 2023 = 906, 2024 = 966, 2025 = 1031.
# Los CSV originales deben estar en datos/raw/<año>/... (ver README).

# %%
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from src.config import ANIOS, ARCHIVO_PERSONAS, RAW

LLAVE = ["CONGLOME", "VIVIENDA", "HOGAR", "CODPERSO"]
COLS_200 = LLAVE + ["MES", "UBIGEO", "DOMINIO", "ESTRATO", "P203", "P204",
                    "P207", "P208A", "P209", "FACPOB07"]
COLS_300 = LLAVE + ["P300A", "P301A", "P301B", "P301C", "P306", "FACTOR07"]


def buscar(anio: int, modulo: str) -> Path:
    """Encuentra el CSV del módulo sin depender de mayúsculas (Enaho01a / Enaho01A)."""
    candidatos = [p for p in (RAW / str(anio)).rglob("*.csv")
                  if p.name.lower() == f"enaho01{'a' if modulo == '300' else ''}-{anio}-{modulo}.csv"]
    if not candidatos:
        raise FileNotFoundError(f"No se encontró el módulo {modulo} de {anio} en {RAW / str(anio)}")
    return candidatos[0]


def leer(ruta: Path, columnas: list[str]) -> pd.DataFrame:
    """Lee un CSV del INEI: detecta el separador (',' o ';') y la codificación latin-1."""
    with open(ruta, encoding="latin-1") as f:
        sep = ";" if f.readline().count(";") > 5 else ","
    df = pd.read_csv(ruta, sep=sep, encoding="latin-1", dtype=str,
                     usecols=lambda c: c.strip().upper() in columnas)
    df.columns = [c.strip().upper() for c in df.columns]
    df = df.apply(lambda s: s.str.strip()).replace("", pd.NA)
    for c in [c for c in df.columns if c.startswith("FAC")]:
        df[c] = df[c].str.replace(",", ".", regex=False)   # 2025 usa coma decimal
    return df


# %%
partes = []
for anio in ANIOS:
    m200 = leer(buscar(anio, "200"), COLS_200)
    m300 = leer(buscar(anio, "300"), COLS_300)
    unido = m200.merge(m300, on=LLAVE, how="left", validate="one_to_one")
    unido.insert(0, "ANIO", anio)
    partes.append(unido)
    print(f"{anio}: módulo 200 = {len(m200):,} personas | con módulo 300 = {m300.shape[0]:,}")

personas = pd.concat(partes, ignore_index=True)
personas.to_csv(ARCHIVO_PERSONAS, index=False, compression="gzip")
print(f"\nGuardado {ARCHIVO_PERSONAS.name}: {personas.shape[0]:,} filas × {personas.shape[1]} columnas")
