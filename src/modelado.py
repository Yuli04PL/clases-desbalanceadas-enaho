"""Funciones de modelado reutilizadas por los pasos 4 a 8."""
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ARCHIVO_MODELO, ANIO_PRUEBA, ANIOS_ENTRENAMIENTO, CATEGORICAS, NUMERICAS, OBJETIVO, SEMILLA

# Categorías muy raras pueden faltar en un pliegue submuestreado: se codifican como ceros
warnings.filterwarnings("ignore", message="Found unknown categories")

ESTRATEGIAS = ["Base", "Pesos", "Submuestreo", "Sobremuestreo", "SMOTE-NC"]


def cargar_datos():
    """Partición temporal: entrena con 2022–2024 y prueba con 2025."""
    d = pd.read_csv(ARCHIVO_MODELO, dtype={"departamento": str})
    d["departamento"] = d["departamento"].str.zfill(2)
    entrenamiento = d[d.anio.isin(ANIOS_ENTRENAMIENTO)].reset_index(drop=True)
    prueba = d[d.anio == ANIO_PRUEBA].reset_index(drop=True)
    return entrenamiento, prueba


def separar(df):
    return df[NUMERICAS + CATEGORICAS], df[OBJETIVO].to_numpy()


def preprocesador():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERICAS),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAS),
    ])


def crear_pipeline(estrategia: str, modelo=None) -> Pipeline:
    """Arma el pipeline. El remuestreo va DENTRO del pipeline para que solo
    toque los datos de entrenamiento de cada pliegue (nunca los de validación)."""
    if modelo is None:
        modelo = LogisticRegression(max_iter=3000, C=1.0,
                                    class_weight="balanced" if estrategia == "Pesos" else None)
    pasos = []
    if estrategia == "Submuestreo":
        pasos.append(("remuestreo", RandomUnderSampler(random_state=SEMILLA)))
    elif estrategia == "Sobremuestreo":
        pasos.append(("remuestreo", RandomOverSampler(random_state=SEMILLA)))
    elif estrategia == "SMOTE-NC":
        # SMOTE para datos mixtos: interpola las numéricas y vota la categoría más frecuente
        idx_cat = list(range(len(NUMERICAS), len(NUMERICAS) + len(CATEGORICAS)))
        pasos.append(("remuestreo", SMOTENC(categorical_features=idx_cat, k_neighbors=5,
                                             random_state=SEMILLA)))
    pasos += [("prep", preprocesador()), ("modelo", modelo)]
    return Pipeline(pasos)


def pliegues():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)


def predicciones_oof(estrategia, X, y, modelo=None):
    """Probabilidades 'fuera de pliegue': cada fila se predice con un modelo que no la vio."""
    p = np.zeros(len(y))
    for tr, va in pliegues().split(X, y):
        pipe = crear_pipeline(estrategia, modelo).fit(X.iloc[tr], y[tr])
        p[va] = pipe.predict_proba(X.iloc[va])[:, 1]
    return p


def metricas(y, prob, umbral=0.5):
    pred = (prob >= umbral).astype(int)
    vp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); vn = int(((pred == 0) & (y == 0)).sum())
    return {
        "umbral": umbral,
        "exactitud": accuracy_score(y, pred),
        "sensibilidad": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "exactitud_balanceada": balanced_accuracy_score(y, pred),
        "ROC_AUC": roc_auc_score(y, prob),
        "PR_AUC": average_precision_score(y, prob),
        "VP": vp, "FP": fp, "FN": fn, "VN": vn,
    }


def umbral_max_f1(y, prob):
    grilla = np.round(np.arange(0.02, 0.96, 0.01), 2)
    f1 = [f1_score(y, (prob >= t).astype(int), zero_division=0) for t in grilla]
    return float(grilla[int(np.argmax(f1))])
