"""Configuración común del proyecto: rutas, semilla, variables y estilo de gráficos."""
from pathlib import Path

import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "datos" / "raw"
INTERIM = RAIZ / "datos" / "interim"
PROCESADOS = RAIZ / "datos" / "procesados"
FIGURAS = RAIZ / "resultados" / "figuras"
TABLAS = RAIZ / "resultados" / "tablas"
for carpeta in (INTERIM, PROCESADOS, FIGURAS, TABLAS):
    carpeta.mkdir(parents=True, exist_ok=True)

SEMILLA = 2026
ANIOS = [2022, 2023, 2024, 2025]
ANIOS_ENTRENAMIENTO = [2022, 2023, 2024]   # el modelo aprende con estos años
ANIO_PRUEBA = 2025                          # y se evalúa con un año que nunca vio

ARCHIVO_PERSONAS = INTERIM / "enaho_personas_2022_2025.csv.gz"
ARCHIVO_MODELO = PROCESADOS / "adolescentes_enaho_2022_2025.csv"

OBJETIVO = "fuera_escuela"
NUMERICAS = [
    "edad", "anios_estudio", "rezago", "tamano_hogar", "n_menores_6",
    "n_mayores_65", "jefe_edad", "jefe_anios_estudio",
]
CATEGORICAS = [
    "sexo", "lengua_materna", "parentesco", "en_union", "area", "dominio",
    "jefe_mujer", "jefe_lengua_nativa",
]

# Costos para el umbral (diapositiva 15): no detectar a un adolescente fuera de
# la escuela (FN) cuesta 4 veces más que una visita de seguimiento innecesaria (FP).
COSTO_FP = 1
COSTO_FN = 4

# Paleta (validada para daltonismo) y estilo sobrio para las figuras del video
COLORES = {
    "Base": "#8c8c8c",
    "Pesos": "#257de0",
    "Submuestreo": "#f47230",
    "Sobremuestreo": "#f2a600",
    "SMOTE-NC": "#00b894",
    "Umbral": "#6a4ce2",
    "positivo": "#ec4647",
    "negativo": "#257de0",
}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333",
    "xtick.color": "#555555", "ytick.color": "#555555",
    "legend.frameon": False,
})
