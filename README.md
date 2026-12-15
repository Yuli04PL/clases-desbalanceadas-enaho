# Clases desbalanceadas: ¿qué adolescentes del Perú están fuera de la escuela?

**Ciencia de Datos I · Semana 4 · Clases desbalanceadas**
Universidad Nacional del Altiplano – Puno · Escuela Profesional de Ingeniería Estadística e Informática

Ejemplo original en **Python** (desarrollado en **Positron**) con microdatos reales de la
**ENAHO 2022–2025 (INEI)**. Se construye un modelo de *alerta temprana* para identificar
adolescentes de 12 a 17 años que **no están matriculados** en la escuela, un evento raro
(**3,8 %** de la muestra, ≈ 1 caso por cada 26 adolescentes) y se comparan las técnicas
vistas en clase para tratar el desbalance.

> Video de la exposición: _(enlace de YouTube)_

---

## 1. Problema

En el Perú, cerca de 3 de cada 100 adolescentes que aún no terminan la secundaria están
fuera del sistema educativo. Un modelo que diga "todos están matriculados" acierta el
96 % de las veces y **no encuentra a ninguno**. El objetivo es detectar a la mayor
cantidad posible de adolescentes en riesgo sin saturar de falsas alarmas a quienes
harían el seguimiento (UGEL, municipios, programas sociales).

| | |
|---|---|
| Unidad de análisis | Adolescente de 12–17 años sin secundaria completa, entrevistado de abril a diciembre |
| Variable objetivo | `fuera_escuela` = 1 si **no está matriculado** este año (ENAHO P306 = 2) |
| Muestra | 36 015 adolescentes (1 356 fuera de la escuela) |
| Entrenamiento | 2022, 2023 y 2024 → 27 244 (1 032 positivos) |
| Prueba | **2025**, año que el modelo nunca vio → 8 771 (324 positivos) |
| Predictores (16) | edad, sexo, lengua materna, parentesco con el jefe, convivencia/matrimonio, años de estudio, rezago escolar, área, dominio geográfico, tamaño del hogar, menores de 6 y mayores de 65 en el hogar, edad, sexo, lengua y años de estudio del jefe de hogar |

No se usan la asistencia ni el grado actual (P307, P308) porque solo existen para quienes
están matriculados: serían fuga de información.

## 2. Datos

**Fuente:** INEI – Encuesta Nacional de Hogares, microdatos
(<https://proyectos.inei.gob.pe/microdatos/>), sección *Consulta por encuestas → ENAHO
Metodología ACTUALIZADA → Condiciones de Vida y Pobreza – ENAHO*, periodo **anual**.

| Año | Código de encuesta | Módulos usados |
|-----|--------------------|----------------|
| 2022 | 784 | 02 (Características de los miembros del hogar), 03 (Educación) |
| 2023 | 906 | 02, 03 |
| 2024 | 966 | 02, 03 |
| 2025 | 1031 | 02, 03 |

Los CSV originales pesan más de 100 MB y GitHub no los admite, por eso el repositorio incluye:

- `datos/interim/enaho_personas_2022_2025.csv.gz`: las 21 columnas usadas de los módulos 200 y 300 para las 473 866 personas (salida del paso 1).
- `datos/procesados/adolescentes_enaho_2022_2025.csv`: la base de modelado (salida del paso 2).

Con estos archivos todos los pasos desde el 2 se reproducen sin descargar nada. Para
rehacer también el paso 1, descarga los módulos 02 y 03 en formato CSV y colócalos así:

```
datos/raw/2022/784-Modulo02/Enaho01-2022-200.csv
datos/raw/2022/784-Modulo03/Enaho01a-2022-300.csv
...
datos/raw/2025/1031-Modulo03/Enaho01A-2025-300.csv
```

(El script busca los archivos sin importar mayúsculas y detecta si el separador es `,` o `;`.)

## 3. Proceso (un script y un commit por etapa)

| Paso | Script | Qué hace | Concepto de la clase |
|------|--------|----------|----------------------|
| 1 | `01_integracion.py` | Une módulos 200 y 300 de 2022–2025 | — |
| 2 | `02_limpieza.py` | Población, objetivo, variables del hogar y del jefe | — |
| 3 | `03_exploracion.py` | Tamaño del desbalance, tasas ponderadas por departamento y perfil | Proporción de la clase minoritaria |
| 4 | `04_modelo_base.py` | Regresión logística sin tratamiento | Exactitud engañosa, matriz de confusión, ROC vs PR |
| 5 | `05_remuestreo_y_pesos.py` | Compara pesos, submuestreo, sobremuestreo y SMOTE-NC | Pliegues estratificados, remuestreo, pesos `w_k = n / (K·n_k)` |
| 6 | `06_umbral.py` | Curvas por umbral y umbral por costos | Mover el umbral, `t* = c_FP / (c_FP + c_FN)` |
| 7 | `07_fuga_smote.py` | SMOTE antes vs dentro de la validación | Fuga de información |
| 8 | `08_evaluacion_final.py` | Prueba en 2025, IC bootstrap, odds ratios y uso práctico | Flujo completo |
| 9 | `09_robustez.py` | Repite el flujo sin la variable de convivencia/matrimonio | Validez del modelo |
| 10 | `10_puno.py` | Puno frente al país, calibración y umbral regional | Umbral según el contexto |

## 4. Cómo reproducir (Positron)

Requisitos: Python ≥ 3.10 y [Positron](https://positron.posit.co/).

```bash
git clone https://github.com/Yuli04PL/clases-desbalanceadas-enaho.git
cd clases-desbalanceadas-enaho
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

1. En Positron: **File → Open Folder** y abre la carpeta del proyecto (el directorio de trabajo debe ser la raíz).
2. Selecciona el intérprete `.venv` (esquina superior derecha).
3. Abre los scripts en orden y ejecuta celda por celda (`# %%`) con **Ctrl+Enter**, o todo de una vez:

```bash
python run_all.py          # pasos 2 a 10 (con los datos incluidos)
python run_all.py --desde 1   # incluye el paso 1 si tienes los CSV del INEI en datos/raw
```

Las figuras quedan en `resultados/figuras/` y las tablas en `resultados/tablas/`.
Semilla fija: 2026. Tiempo total ≈ 1 minuto.

## 5. Resultados

**Validación cruzada estratificada (5 pliegues, 2022–2024, umbral 0,5)**

| Estrategia | Exactitud | Sensibilidad | Precisión | F1 | PR-AUC |
|---|---|---|---|---|---|
| Base | 0,970 | 0,359 | 0,720 | 0,480 | 0,546 |
| Pesos por clase | 0,900 | 0,788 | 0,244 | 0,373 | 0,541 |
| Submuestreo | 0,896 | 0,790 | 0,238 | 0,366 | 0,532 |
| Sobremuestreo | 0,899 | 0,789 | 0,243 | 0,371 | 0,541 |
| SMOTE-NC | 0,887 | 0,766 | 0,218 | 0,339 | 0,506 |

**Prueba final en 2025 (datos nunca vistos)**

| Estrategia | Umbral | Sensibilidad | Precisión | F1 [IC 95 %] | PR-AUC | VP | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Base | 0,50 | 0,340 | 0,769 | 0,471 [0,412; 0,526] | 0,543 | 110 | 33 | 214 |
| Pesos | 0,50 | 0,756 | 0,267 | 0,395 [0,358; 0,430] | 0,542 | 245 | 671 | 79 |
| Submuestreo | 0,50 | 0,769 | 0,260 | 0,388 [0,353; 0,423] | 0,538 | 249 | 710 | 75 |
| Sobremuestreo | 0,50 | 0,756 | 0,266 | 0,393 [0,358; 0,427] | 0,541 | 245 | 677 | 79 |
| SMOTE-NC | 0,50 | 0,750 | 0,237 | 0,360 [0,327; 0,393] | 0,538 | 243 | 782 | 81 |
| **Umbral (logística)** | **0,22** | 0,478 | 0,628 | **0,543** [0,492; 0,589] | 0,543 | 155 | 92 | 169 |
| Gradient Boosting + umbral | 0,29 | 0,494 | 0,658 | 0,564 [0,515; 0,611] | 0,558 | 160 | 83 | 164 |

![Resultados 2025](resultados/figuras/fig09_resultados_2025.png)

**Robustez (paso 9, prueba 2025, umbral elegido por CV)**

| Variante | PR-AUC | Sensibilidad | Precisión | F1 |
|---|---|---|---|---|
| Modelo completo | 0,543 | 0,478 | 0,628 | 0,543 |
| Sin convivencia/matrimonio | 0,522 | 0,460 | 0,571 | 0,509 |
| Sin convivencia ni parentesco | 0,501 | 0,432 | 0,581 | 0,496 |

**Puno (paso 10, 951 adolescentes y 12 casos en 2022–2025, predicciones fuera de muestra)**

| Regla de alerta en Puno | Alertas | Casos detectados (de 12) | Esperado al azar |
|---|---|---|---|
| Umbral nacional (t = 0,22) | 5 | 2 | 0,1 |
| 5 % de mayor riesgo dentro de Puno | 48 | 5 | 0,6 |
| 10 % de mayor riesgo dentro de Puno | 96 | 5 | 1,2 |
| 20 % de mayor riesgo dentro de Puno | 191 | 7 | 2,4 |

![Puno](resultados/figuras/fig12_puno.png)

## 6. Interpretación

1. **La exactitud engaña.** Predecir siempre "matriculado" da 96,2 % de exactitud y 0 de sensibilidad; el modelo base sube a 97 % pero solo encuentra a 1 de cada 3 adolescentes fuera de la escuela.
2. **La ROC luce excelente (0,92) pero la PR-AUC (0,55) muestra lo difícil que es el problema** frente al azar (0,038).
3. **Pesos, submuestreo y sobremuestreo dan casi lo mismo:** duplican la sensibilidad (≈ 0,77) pero de cada 4 alertas solo 1 es real. Su PR-AUC no mejora: no ordenan mejor a los adolescentes, solo **corren el umbral implícitamente**. El modelo base con t = 0,04 replica casi exactamente al modelo con pesos.
4. **SMOTE-NC no supera al sobremuestreo simple** en estos datos (mayoría de variables categóricas).
5. **Mover el umbral es la mejor opción:** con t = 0,22 (elegido por validación cruzada, no con 2025) el F1 sube de 0,47 a 0,54 y el costo total con c_FN = 4·c_FP baja de 889 a 768. El umbral teórico por costos, t* = 1/(1+4) = 0,20, coincide con el que minimiza el costo en validación.
6. **Error clásico:** aplicar SMOTE antes de validar promete F1 = 0,86; dentro del pipeline da 0,34 y en 2025 se obtiene 0,36.
7. **Uso práctico:** visitando solo al 10 % de adolescentes con mayor riesgo se encuentran 239 de los 324 casos de 2025 (74 %), frente a ≈ 32 si se eligiera al azar.
8. **Factores asociados** (odds ratios del modelo base): convivir o estar casado(a) multiplica las chances por ≈ 15; cada desviación estándar de edad las multiplica por 3,7; más años de estudio y mayor educación del jefe de hogar las reducen. Son asociaciones, no causas: la convivencia puede ser consecuencia del abandono.
9. **Robustez:** al quitar la convivencia/matrimonio, el F1 en 2025 baja solo de 0,543 a 0,509 y la PR-AUC de 0,543 a 0,522. Quitando también el parentesco, el F1 queda en 0,496 y la PR-AUC en 0,501, unas 13 veces la del azar (0,037). El modelo no depende de una sola variable: edad, rezago, años de estudio y el hogar sostienen la predicción.
10. **Puno:** en los cuatro años su tasa ponderada está por debajo del resto del país (1,8 % frente a 3,2 % en todo el periodo). El modelo nacional le asigna un riesgo medio de 0,63 % cuando se observa 1,26 %: lo subestima, y con el umbral nacional solo emite 5 alertas y detecta 2 de los 12 casos. Si una UGEL de Puno prioriza al 5 % de mayor riesgo **dentro de la región** (umbral regional ≈ 0,01), detecta 5 de 12, unas 8 veces lo esperado al azar. Lección del tema: **el umbral depende de la población donde se aplica**; cuando el evento es todavía más raro, hay que recalcularlo. Con solo 12 casos es una señal, no una conclusión firme.

## 7. Limitaciones

- La ENAHO es una encuesta de hogares: no sigue al mismo estudiante en el tiempo y no incluye notas ni asistencia previa.
- Las métricas no usan el factor de expansión (es un ejercicio predictivo, no una estimación poblacional); las tasas descriptivas sí lo usan.
- "No matriculado" incluye a quienes nunca se matricularon ese año, no solo a quienes abandonaron.

## 8. Estructura

```
├── 01_integracion.py … 08_evaluacion_final.py   un script por etapa
├── run_all.py                                     ejecuta todo en orden
├── src/config.py                                  rutas, semilla, variables, costos, estilo
├── src/modelado.py                                pipelines, métricas, validación cruzada
├── datos/interim/   datos/procesados/             datos incluidos (raw no se sube)
└── resultados/figuras/   resultados/tablas/
```

## Autor

Etzel Yuliza Peralta Lopez · Código 231202 · Ingeniería Estadística e Informática, UNA-Puno
