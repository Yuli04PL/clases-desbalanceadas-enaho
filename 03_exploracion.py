# %% [markdown]
# # Paso 3 · Análisis exploratorio: ¿qué tan desbalanceadas están las clases?
# Las tasas poblacionales usan el factor de expansión del INEI (FACTOR07).

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from src.config import ARCHIVO_MODELO, COLORES, FIGURAS, OBJETIVO, TABLAS

DEPARTAMENTOS = {
    "01": "Amazonas", "02": "Áncash", "03": "Apurímac", "04": "Arequipa", "05": "Ayacucho",
    "06": "Cajamarca", "07": "Callao", "08": "Cusco", "09": "Huancavelica", "10": "Huánuco",
    "11": "Ica", "12": "Junín", "13": "La Libertad", "14": "Lambayeque", "15": "Lima",
    "16": "Loreto", "17": "Madre de Dios", "18": "Moquegua", "19": "Pasco", "20": "Piura",
    "21": "Puno", "22": "San Martín", "23": "Tacna", "24": "Tumbes", "25": "Ucayali",
}
d = pd.read_csv(ARCHIVO_MODELO, dtype={"departamento": str})
d["departamento"] = d["departamento"].str.zfill(2).map(DEPARTAMENTOS)


def tasa(g):
    return (g[OBJETIVO] * g["factor"]).sum() / g["factor"].sum()


# %% 1. Tamaño del desbalance
n1, n = d[OBJETIVO].sum(), len(d)
print(f"Adolescentes en la muestra: {n:,}")
print(f"Fuera de la escuela: {n1:,} ({n1 / n:.1%} sin ponderar; {tasa(d):.1%} ponderado)")
print(f"Razón de desbalance ≈ 1 : {round((n - n1) / n1)}")

fig, ax = plt.subplots(figsize=(7, 3.2))
valores = [n - n1, n1]
ax.barh(["Matriculado (0)", "Fuera de la escuela (1)"], valores,
        color=[COLORES["negativo"], COLORES["positivo"]], height=0.55)
for i, v in enumerate(valores):
    ax.text(v + 300, i, f"{v:,}  ({v / n:.1%})", va="center")
ax.set_xlim(0, n * 1.15); ax.grid(axis="y", visible=False)
ax.set_title(f"Un adolescente fuera de la escuela por cada {round((n - n1) / n1)} matriculados")
ax.set_xlabel("Adolescentes de 12 a 17 años sin secundaria completa · ENAHO 2022–2025")
fig.savefig(FIGURAS / "fig01_desbalance.png"); plt.show()

# %% 2. ¿Dónde ocurre? Tasa por departamento (Puno resaltado)
por_dep = d.groupby("departamento").apply(tasa, include_groups=False).sort_values()
por_dep.rename("tasa_fuera_escuela").to_csv(TABLAS / "tasa_por_departamento.csv")
fig, ax = plt.subplots(figsize=(7, 7))
colores = [COLORES["positivo"] if dep == "Puno" else "#b8c7da" for dep in por_dep.index]
ax.barh(por_dep.index, por_dep.values * 100, color=colores, height=0.7)
ax.axvline(tasa(d) * 100, color="#333333", lw=1, ls="--")
ax.text(tasa(d) * 100 + 0.15, 0.2, f"Perú {tasa(d):.1%}", fontsize=10)
ax.set_xlabel("% de adolescentes fuera de la escuela (ponderado)")
ax.set_title(f"Puno ({por_dep['Puno']:.1%}) está por debajo del promedio nacional")
ax.grid(axis="y", visible=False)
fig.savefig(FIGURAS / "fig02_tasa_departamento.png"); plt.show()
print(por_dep.round(3).to_string())

# %% 3. Perfil: edad, área, unión temprana y lengua materna
perfil = pd.concat({
    c: d.groupby(c).apply(lambda g: pd.Series({"n": len(g), "tasa": tasa(g)}), include_groups=False)
    for c in ["edad", "area", "en_union", "lengua_materna", "parentesco", "sexo"]
})
perfil.round(4).to_csv(TABLAS / "perfil_fuera_escuela.csv")
print(perfil.round(3))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
por_edad = d.groupby(["edad", "area"]).apply(tasa, include_groups=False).unstack()
for area, color in [("urbana", COLORES["negativo"]), ("rural", COLORES["positivo"])]:
    axes[0].plot(por_edad.index, por_edad[area] * 100, marker="o", lw=2, color=color, label=area)
axes[0].set_title("Abandono por edad y área"); axes[0].set_xlabel("Edad"); axes[0].set_ylabel("%")
axes[0].legend()
union = d.groupby("en_union").apply(tasa, include_groups=False) * 100
axes[1].bar(["No convive / no casado", "Convive o casado"], union.values,
            color=["#b8c7da", COLORES["positivo"]], width=0.55)
for i, v in enumerate(union.values):
    axes[1].text(i, v + 1.5, f"{v:.0f} %", ha="center")
axes[1].set_title("La unión temprana se asocia al abandono"); axes[1].set_ylim(0, 85)
axes[1].grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(FIGURAS / "fig03_perfil.png"); plt.show()
