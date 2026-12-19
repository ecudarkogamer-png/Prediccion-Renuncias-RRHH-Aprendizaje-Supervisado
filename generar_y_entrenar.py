"""
Tarea Complementaria - Aprendizaje Supervisado (Base de Conocimiento)
Predicción de renuncia de empleados en los próximos 6 meses (RRHH).
Autor: Olmer Mateo Armijos Coronel · ESPOCH · Ingeniería de Software (7mo Semestre)

Este script:
1. Genera un dataset original y coherente de 500 empleados (dataset_renuncias_rrhh.csv).
2. Realiza el Análisis Exploratorio de Datos (EDA) y genera las figuras 1 a 3.
3. Entrena y compara 3 modelos supervisados (Regresión Logística, Random Forest y
   Gradient Boosting) con split 80/20 estratificado y StandardScaler ajustado SOLO en train.
4. Genera las figuras 4 a 6 (Curvas ROC, Matrices de Confusión y Feature Importance).
5. Aplica Stratified 5-Fold Cross-Validation y GridSearchCV (4 hiperparámetros) al mejor modelo.
6. Exporta todas las métricas exactas a resultados_experimentos.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")  # Backend no interactivo para guardar gráficos limpios en disco
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

# ---------------------------------------------------------------------------
# Configuración global y rutas de salida
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = BASE_DIR / "dataset_renuncias_rrhh.csv"
JSON_PATH = BASE_DIR / "resultados_experimentos.json"

RANDOM_STATE = 42
N_REGISTROS = 500

FEATURES = [
    "edad",
    "años_en_empresa",
    "salario_mensual",
    "horas_extra_semana",
    "satisfaccion_laboral",
    "num_proyectos_año",
    "distancia_casa_trabajo_km",
    "ultima_evaluacion_desempeño",
    "capacitaciones_recibidas",
    "tiene_ascenso_ultimos_2_años",
]
FEATURES_BINARIAS = ["tiene_ascenso_ultimos_2_años"]
FEATURES_NUMERICAS = [c for c in FEATURES if c not in FEATURES_BINARIAS]
TARGET = "renuncia"

# Estilo visual uniforme para todos los gráficos
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})


# ---------------------------------------------------------------------------
# 1. Generación del dataset sintético con lógica coherente de RRHH
# ---------------------------------------------------------------------------
def generar_dataset_rrhh(n: int = N_REGISTROS, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Construye un dataset original y verosímil de empleados simulando relaciones
    reales de Recursos Humanos (antigüedad acotada por edad, salario acorde al
    puesto/antigüedad/desempeño y probabilidad de renuncia impulsada por
    insatisfacción, burnout, rezago salarial, sobrecarga y factores protectores).
    """
    rng = np.random.default_rng(seed)

    # 1) Edad entre 22 y 60 años (distribución realista centrada en ~35 años)
    edad = np.clip(np.round(rng.normal(loc=35.5, scale=8.8, size=n)), 22, 60).astype(int)

    # 2) Antigüedad (0 a 20 años), estrictamente coherente con la edad (ingreso >= 21 años)
    max_antiguedad = np.minimum(20, edad - 21)
    prop_antiguedad = rng.beta(a=1.8, b=3.2, size=n)
    años_en_empresa = np.floor(prop_antiguedad * (max_antiguedad + 0.99)).astype(int)
    años_en_empresa = np.clip(años_en_empresa, 0, max_antiguedad)

    # 3) Desempeño reciente en [0.0, 1.0] (concentrado entre 0.45 y 0.98)
    ultima_evaluacion_desempeño = np.round(
        np.clip(rng.beta(a=6.0, b=2.4, size=n), 0.15, 1.00), 2
    )

    # 4) Capacitaciones recibidas al año (0 a 5)
    capacitaciones_recibidas = rng.choice([0, 1, 2, 3, 4, 5], size=n, p=[0.10, 0.22, 0.28, 0.22, 0.12, 0.06])

    # 5) Ascenso en los últimos 2 años (solo si tiene >= 2 años y más probable con buen desempeño)
    prob_ascenso = np.where(
        años_en_empresa < 2,
        0.0,
        np.clip(0.08 + 0.35 * np.maximum(0.0, ultima_evaluacion_desempeño - 0.55) + 0.02 * capacitaciones_recibidas, 0.02, 0.48),
    )
    tiene_ascenso_ultimos_2_años = (rng.random(n) < prob_ascenso).astype(int)

    # 6) Nivel interno de puesto (latente, usado para coherencia salarial)
    # 0 = Junior, 1 = Semi-Senior, 2 = Senior, 3 = Jefatura/Líder
    score_puesto = 0.07 * (edad - 22) + 0.18 * años_en_empresa + 0.9 * tiene_ascenso_ultimos_2_años + rng.normal(0, 0.65, n)
    nivel_puesto = np.digitize(score_puesto, bins=[1.2, 2.5, 4.0])  # 0..3
    base_por_puesto = np.array([850.0, 1450.0, 2250.0, 3250.0])[nivel_puesto]

    # 7) Salario mensual en dólares coherente con puesto, antigüedad, desempeño y ascenso
    salario_esperado = (
        base_por_puesto
        + 42.0 * años_en_empresa
        + 480.0 * (ultima_evaluacion_desempeño - 0.5)
        + 260.0 * tiene_ascenso_ultimos_2_años
    )
    salario_mensual = np.round(
        np.clip(salario_esperado + rng.normal(0, 210.0, size=n), 600.0, 4800.0), 2
    )

    # 8) Número de proyectos anuales (1 a 10)
    num_proyectos_año = np.clip(
        np.round(rng.normal(loc=4.5 + 0.45 * nivel_puesto, scale=2.1, size=n)), 1, 10
    ).astype(int)

    # 9) Horas extra semanales (0 a 20), correlacionadas con la carga de proyectos
    horas_extra_semana = np.clip(
        np.round(rng.normal(loc=2.5 + 1.15 * num_proyectos_año, scale=4.2, size=n)), 0, 20
    ).astype(int)

    # 10) Distancia casa-trabajo en km (1 a 80, sesgada hacia distancias urbanas medias)
    distancia_casa_trabajo_km = np.clip(
        np.round(rng.gamma(shape=2.1, scale=11.5, size=n)), 1, 80
    ).astype(int)

    # 11) Satisfacción laboral (1 a 5): afectada por exceso de horas extra, salario relativo y ascenso
    brecha_salarial = (salario_mensual - salario_esperado) / 300.0
    sat_latente = (
        3.55
        - 0.085 * np.maximum(0, horas_extra_semana - 6)
        + 0.32 * brecha_salarial
        + 0.48 * tiene_ascenso_ultimos_2_años
        + 0.14 * (capacitaciones_recibidas - 2)
        - 0.012 * np.maximum(0, distancia_casa_trabajo_km - 30)
        + rng.normal(0, 0.85, size=n)
    )
    satisfaccion_laboral = np.clip(np.round(sat_latente), 1, 5).astype(int)

    # -----------------------------------------------------------------------
    # Reglas explícitas de generación de la variable objetivo `renuncia`
    # -----------------------------------------------------------------------
    burnout = ((satisfaccion_laboral <= 2) & (horas_extra_semana >= 12)).astype(float)
    sobrecarga = ((num_proyectos_año >= 8) & (horas_extra_semana >= 10)).astype(float)
    alto_desempeño_estancado = (
        (ultima_evaluacion_desempeño >= 0.78)
        & (tiene_ascenso_ultimos_2_años == 0)
        & (salario_mensual < salario_esperado - 80.0)
    ).astype(float)

    logit_renuncia = (
        -1.35                                                 # Intercepto calibrado (~28% renuncia)
        - 1.08 * (satisfaccion_laboral - 3.0)                 # Baja satisfacción aumenta mucho el riesgo
        + 0.14 * (horas_extra_semana - 8.0)                   # Más horas extra elevan el desgaste
        + 1.35 * burnout                                      # Interacción no lineal: burnout severo
        - 0.00085 * (salario_mensual - 1850.0)                # Salario bajo incrementa fuga
        + 0.75 * sobrecarga                                   # Exceso de proyectos + horas extra
        + 0.75 * alto_desempeño_estancado                     # Talento sin ascenso ni ajuste salarial
        + 0.016 * (distancia_casa_trabajo_km - 28.0)          # Desplazamientos largos desgastan
        - 0.90 * tiene_ascenso_ultimos_2_años                 # Ascenso reciente retiene
        - 0.20 * (capacitaciones_recibidas - 2.0)             # Desarrollo profesional retiene
        - 0.05 * (años_en_empresa - 5.0)                      # Mayor arraigo en la empresa
        + rng.normal(0.0, 0.70, size=n)                       # Variabilidad humana no observada
    )
    prob_renuncia = 1.0 / (1.0 + np.exp(-logit_renuncia))
    renuncia = (rng.random(n) < prob_renuncia).astype(int)

    df = pd.DataFrame({
        "edad": edad,
        "años_en_empresa": años_en_empresa,
        "salario_mensual": salario_mensual,
        "horas_extra_semana": horas_extra_semana,
        "satisfaccion_laboral": satisfaccion_laboral,
        "num_proyectos_año": num_proyectos_año,
        "distancia_casa_trabajo_km": distancia_casa_trabajo_km,
        "ultima_evaluacion_desempeño": ultima_evaluacion_desempeño,
        "capacitaciones_recibidas": capacitaciones_recibidas,
        "tiene_ascenso_ultimos_2_años": tiene_ascenso_ultimos_2_años,
        "renuncia": renuncia,
    })

    # Validaciones estrictas de integridad y coherencia
    assert len(df) >= 300, "El dataset debe tener mínimo 300 registros."
    assert df.isna().sum().sum() == 0, "No debe haber valores nulos."
    assert df["edad"].between(22, 60).all()
    assert df["años_en_empresa"].between(0, 20).all()
    assert (df["años_en_empresa"] <= (df["edad"] - 21)).all(), "Incoherencia entre edad y antigüedad."
    assert df["horas_extra_semana"].between(0, 20).all()
    assert df["satisfaccion_laboral"].between(1, 5).all()
    assert df["num_proyectos_año"].between(1, 10).all()
    assert df["distancia_casa_trabajo_km"].between(1, 80).all()
    assert df["ultima_evaluacion_desempeño"].between(0.0, 1.0).all()
    assert df["capacitaciones_recibidas"].between(0, 5).all()
    assert df["tiene_ascenso_ultimos_2_años"].isin([0, 1]).all()
    assert df["renuncia"].isin([0, 1]).all()

    return df


# ---------------------------------------------------------------------------
# 2. Análisis Exploratorio de Datos (EDA) y gráficos 1 a 3
# ---------------------------------------------------------------------------
def ejecutar_eda(df: pd.DataFrame) -> Dict[str, Any]:
    desc = df.describe(percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]).round(3)

    # Correlaciones con la variable objetivo
    corr = df.corr(numeric_only=True)
    corr_target = corr[TARGET].drop(TARGET)
    top3_corr = corr_target.reindex(corr_target.abs().sort_values(ascending=False).index).head(3)

    # Gráfico 1: Heatmap de correlación
    fig, ax = plt.subplots(figsize=(9.2, 6.8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"shrink": 0.82, "label": "Correlación de Pearson"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title("Matriz de correlación entre variables del dataset de RRHH")
    plt.xticks(rotation=35, ha="right", fontsize=8.8)
    plt.yticks(rotation=0, fontsize=8.8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_01_heatmap_correlacion.png", bbox_inches="tight")
    plt.close(fig)

    # Distribución de renuncia
    conteos = df[TARGET].value_counts().sort_index()
    porcentajes = (conteos / len(df) * 100.0).round(2)

    # Gráfico 2: Distribución de la variable objetivo
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    etiquetas = ["Se quedó (0)", "Renunció (1)"]
    colores = ["#1E40AF", "#DC2626"]
    barras = ax.bar(etiquetas, [int(conteos[0]), int(conteos[1])], color=colores, width=0.52, edgecolor="#1E293B")
    for barra, cnt, pct in zip(barras, [int(conteos[0]), int(conteos[1])], [porcentajes[0], porcentajes[1]]):
        ax.text(
            barra.get_x() + barra.get_width() / 2.0,
            cnt + 8,
            f"{cnt} empleados\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_ylim(0, max(conteos) * 1.22)
    ax.set_ylabel("Número de empleados")
    ax.set_title("Distribución de la variable objetivo (renuncia)")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_02_distribucion_renuncia.png", bbox_inches="tight")
    plt.close(fig)

    # Gráfico 3: Boxplots de salario_mensual y satisfaccion_laboral por renuncia
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    df_plot = df.copy()
    df_plot["Estado"] = df_plot[TARGET].map({0: "Se quedó (0)", 1: "Renunció (1)"})
    paleta = {"Se quedó (0)": "#2563EB", "Renunció (1)": "#DC2626"}

    sns.boxplot(data=df_plot, x="Estado", y="salario_mensual", hue="Estado", palette=paleta, legend=False, width=0.5, ax=axes[0])
    axes[0].set_title("Salario mensual según estado de renuncia")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Salario mensual (USD)")

    sns.boxplot(data=df_plot, x="Estado", y="satisfaccion_laboral", hue="Estado", palette=paleta, legend=False, width=0.5, ax=axes[1])
    axes[1].set_title("Satisfacción laboral según estado de renuncia")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Satisfacción laboral (1 = muy insatisfecho, 5 = muy satisfecho)")
    axes[1].set_yticks([1, 2, 3, 4, 5])

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_03_boxplots_salario_satisfaccion.png", bbox_inches="tight")
    plt.close(fig)

    # Estadísticas por clase para salario y satisfacción (para análisis cuantitativo)
    stats_clase = {}
    for col in ["salario_mensual", "satisfaccion_laboral", "horas_extra_semana"]:
        g = df.groupby(TARGET)[col].agg(["mean", "median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
        g.columns = ["media", "mediana", "q25", "q75"]
        stats_clase[col] = {str(k): {m: round(float(v), 2) for m, v in row.items()} for k, row in g.iterrows()}

    return {
        "n_registros": int(len(df)),
        "estadisticas_descriptivas": desc.to_dict(),
        "correlaciones_con_renuncia": {k: round(float(v), 4) for k, v in corr_target.sort_values().items()},
        "top3_correlaciones": [
            {"variable": k, "correlacion": round(float(v), 4)} for k, v in top3_corr.items()
        ],
        "distribucion_renuncia": {
            "clase_0_conteo": int(conteos[0]),
            "clase_0_pct": float(porcentajes[0]),
            "clase_1_conteo": int(conteos[1]),
            "clase_1_pct": float(porcentajes[1]),
        },
        "stats_por_clase": stats_clase,
    }


# ---------------------------------------------------------------------------
# 3. Modelado supervisado (3 algoritmos) + gráficos 4, 5 y 6
# ---------------------------------------------------------------------------
def calcular_metricas(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "auc_roc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "matriz_confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def entrenar_y_optimizar(df: pd.DataFrame) -> Dict[str, Any]:
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Paso 5: División 80% entrenamiento / 20% prueba con estratificación y random_state=42
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # Paso 6: Estandarización ajustada EXCLUSIVAMENTE sobre el conjunto de entrenamiento
    # Se escalan solo las 9 variables numéricas continuas/ordinales; la binaria queda intacta (0/1).
    preprocesador = ColumnTransformer(
        transformers=[("scaler", StandardScaler(), FEATURES_NUMERICAS)],
        remainder="passthrough",
    )
    X_train_scaled = preprocesador.fit_transform(X_train)
    X_test_scaled = preprocesador.transform(X_test)
    sample_weights_train = compute_sample_weight(class_weight="balanced", y=y_train)

    # Definición de los 3 modelos obligatorios (todos con manejo equitativo del desbalance)
    modelos_base = {
        "Regresión Logística": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
    }

    resultados_base: Dict[str, Dict[str, Any]] = {}
    curvas_roc: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    cms: Dict[str, np.ndarray] = {}
    modelos_entrenados: Dict[str, Any] = {}

    for nombre, modelo in modelos_base.items():
        if nombre == "Gradient Boosting":
            modelo.fit(X_train_scaled, y_train, sample_weight=sample_weights_train)
        else:
            modelo.fit(X_train_scaled, y_train)
        y_pred = modelo.predict(X_test_scaled)
        y_proba = modelo.predict_proba(X_test_scaled)[:, 1]
        resultados_base[nombre] = calcular_metricas(y_test.to_numpy(), y_pred, y_proba)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        curvas_roc[nombre] = (fpr, tpr, resultados_base[nombre]["auc_roc"])
        cms[nombre] = confusion_matrix(y_test, y_pred)
        modelos_entrenados[nombre] = modelo

    # Gráfico 4: Curvas ROC de los 3 modelos en una sola figura
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    colores_roc = {
        "Regresión Logística": "#2563EB",
        "Random Forest": "#059669",
        "Gradient Boosting": "#D97706",
    }
    for nombre, (fpr, tpr, auc_val) in curvas_roc.items():
        ax.plot(fpr, tpr, lw=2.3, color=colores_roc[nombre], label=f"{nombre} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", lw=1.4, label="Clasificador aleatorio (AUC = 0.50)")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    ax.set_xlabel("Tasa de Falsos Positivos (FPR)")
    ax.set_ylabel("Tasa de Verdaderos Positivos (TPR / Recall)")
    ax.set_title("Comparación de curvas ROC en el conjunto de prueba (20%)")
    ax.legend(loc="lower right", frameon=True, fontsize=9.2)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_04_curvas_roc.png", bbox_inches="tight")
    plt.close(fig)

    # Gráfico 5: Matrices de confusión de los 3 modelos
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6))
    for ax, (nombre, cm) in zip(axes, cms.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            linewidths=0.8,
            annot_kws={"size": 12, "weight": "bold"},
            xticklabels=["Se quedó (0)", "Renunció (1)"],
            yticklabels=["Se quedó (0)", "Renunció (1)"],
            ax=ax,
        )
        ax.set_title(f"{nombre}\nF1 = {resultados_base[nombre]['f1_score']:.3f} | Recall = {resultados_base[nombre]['recall']:.3f}", fontsize=10)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Valor real")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_05_matrices_confusion.png", bbox_inches="tight")
    plt.close(fig)

    # Gráfico 6: Feature Importance para Random Forest y Gradient Boosting
    rf_imp = pd.Series(modelos_entrenados["Random Forest"].feature_importances_, index=FEATURES).sort_values()
    gb_imp = pd.Series(modelos_entrenados["Gradient Boosting"].feature_importances_, index=FEATURES).sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    rf_imp.plot(kind="barh", color="#059669", edgecolor="#064E3B", ax=axes[0])
    axes[0].set_title("Importancia de variables — Random Forest", fontsize=10.5)
    axes[0].set_xlabel("Importancia relativa (reducción de Gini)")
    for i, v in enumerate(rf_imp.values):
        axes[0].text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8.5)
    axes[0].set_xlim(0, rf_imp.max() * 1.18)

    gb_imp.plot(kind="barh", color="#D97706", edgecolor="#78350F", ax=axes[1])
    axes[1].set_title("Importancia de variables — Gradient Boosting", fontsize=10.5)
    axes[1].set_xlabel("Importancia relativa (ganancia acumulada)")
    for i, v in enumerate(gb_imp.values):
        axes[1].text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8.5)
    axes[1].set_xlim(0, gb_imp.max() * 1.18)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_06_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # 4. Optimización con Cross-Validation (k=5) y GridSearchCV
    # -----------------------------------------------------------------------
    # Evaluamos 5-fold CV (F1) en los 3 modelos sin fuga de datos y con balanceo equitativo por pliegue
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_f1_todos: Dict[str, Dict[str, Any]] = {}
    for nombre, modelo_inst in [
        ("Regresión Logística", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ("Random Forest", RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=RANDOM_STATE)),
        ("Gradient Boosting", GradientBoostingClassifier(random_state=RANDOM_STATE)),
    ]:
        scores_folds = []
        for tr_idx, val_idx in cv.split(X_train, y_train):
            prep_fold = ColumnTransformer(
                transformers=[("scaler", StandardScaler(), FEATURES_NUMERICAS)],
                remainder="passthrough",
            )
            X_tr_f = prep_fold.fit_transform(X_train.iloc[tr_idx])
            X_val_f = prep_fold.transform(X_train.iloc[val_idx])
            y_tr_f = y_train.iloc[tr_idx]
            y_val_f = y_train.iloc[val_idx]
            m_fold = clone(modelo_inst)
            if nombre == "Gradient Boosting":
                sw_fold = compute_sample_weight(class_weight="balanced", y=y_tr_f)
                m_fold.fit(X_tr_f, y_tr_f, sample_weight=sw_fold)
            else:
                m_fold.fit(X_tr_f, y_tr_f)
            scores_folds.append(f1_score(y_val_f, m_fold.predict(X_val_f), zero_division=0))
        scores_arr = np.array(scores_folds)
        cv_f1_todos[nombre] = {
            "folds": [round(float(s), 4) for s in scores_arr],
            "media": round(float(scores_arr.mean()), 4),
            "std": round(float(scores_arr.std()), 4),
        }

    # Selección del mejor modelo por F1 en prueba (desempate por AUC-ROC y F1-CV)
    mejor_nombre = max(
        resultados_base.keys(),
        key=lambda k: (resultados_base[k]["f1_score"], resultados_base[k]["auc_roc"], cv_f1_todos[k]["media"]),
    )

    preproc_cv = ColumnTransformer(
        transformers=[("scaler", StandardScaler(), FEATURES_NUMERICAS)],
        remainder="passthrough",
    )

    if mejor_nombre == "Random Forest":
        pipe_opt = Pipeline([
            ("preproc", preproc_cv),
            ("modelo", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        param_grid = {
            "modelo__n_estimators": [100, 200, 300],
            "modelo__max_depth": [4, 6, 10, None],
            "modelo__min_samples_split": [2, 5, 10],
            "modelo__min_samples_leaf": [1, 2, 4],
        }
    elif mejor_nombre == "Gradient Boosting":
        pipe_opt = Pipeline([
            ("preproc", preproc_cv),
            ("modelo", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ])
        param_grid = {
            "modelo__n_estimators": [80, 150, 250],
            "modelo__learning_rate": [0.03, 0.05, 0.10],
            "modelo__max_depth": [2, 3, 4],
            "modelo__min_samples_leaf": [1, 3, 6],
        }
    else:
        pipe_opt = Pipeline([
            ("preproc", preproc_cv),
            ("modelo", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ])
        param_grid = {
            "modelo__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            "modelo__solver": ["lbfgs", "liblinear"],
            "modelo__class_weight": ["balanced", None, {0: 1, 1: 2.0}, {0: 1, 1: 2.5}],
        }

    grid = GridSearchCV(
        estimator=pipe_opt,
        param_grid=param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)

    y_pred_opt = grid.best_estimator_.predict(X_test)
    y_proba_opt = grid.best_estimator_.predict_proba(X_test)[:, 1]
    metricas_opt = calcular_metricas(y_test.to_numpy(), y_pred_opt, y_proba_opt)

    # 5-fold CV F1 del modelo optimizado
    scores_opt = cross_val_score(grid.best_estimator_, X_train, y_train, cv=cv, scoring="f1")

    # Análisis de sensibilidad por hiperparámetro en cv_results_
    cv_df = pd.DataFrame(grid.cv_results_)
    impacto_params: Dict[str, Dict[str, Any]] = {}
    for p_key in param_grid.keys():
        col_name = f"param_{p_key}"
        etiquetas_param = cv_df[col_name].map(lambda v: "None" if v is None else str(v))
        agrupado = cv_df.groupby(etiquetas_param, dropna=False)["mean_test_score"].mean()
        impacto_params[p_key.replace("modelo__", "")] = {
            "f1_promedio_por_valor": {str(k): round(float(v), 4) for k, v in agrupado.items()},
            "rango_impacto_f1": round(float(agrupado.max() - agrupado.min()), 4),
        }

    # También calculamos el accuracy de un clasificador dummy mayoritario (para pregunta 9 del video)
    mayoria_pct = round(float((y_test == 0).mean()), 4)

    return {
        "split": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_renuncia_pct": round(float(y_train.mean() * 100), 2),
            "test_renuncia_pct": round(float(y_test.mean() * 100), 2),
            "dummy_mayoritario_accuracy_test": mayoria_pct,
        },
        "modelos_base_test": resultados_base,
        "feature_importance": {
            "Random Forest": {k: round(float(v), 4) for k, v in rf_imp.sort_values(ascending=False).items()},
            "Gradient Boosting": {k: round(float(v), 4) for k, v in gb_imp.sort_values(ascending=False).items()},
        },
        "cv_5fold_f1_modelos_base": cv_f1_todos,
        "mejor_modelo_seleccionado": mejor_nombre,
        "grid_search": {
            "param_grid": {k.replace("modelo__", ""): [str(v) if isinstance(v, dict) else v for v in vals] for k, vals in param_grid.items()},
            "n_combinaciones": int(len(cv_df)),
            "mejores_parametros": {k.replace("modelo__", ""): (str(v) if isinstance(v, dict) else v) for k, v in grid.best_params_.items()},
            "mejor_f1_cv": round(float(grid.best_score_), 4),
            "cv_5fold_f1_optimizado": {
                "folds": [round(float(s), 4) for s in scores_opt],
                "media": round(float(scores_opt.mean()), 4),
                "std": round(float(scores_opt.std()), 4),
            },
            "impacto_por_hiperparametro": impacto_params,
        },
        "modelo_optimizado_test": metricas_opt,
    }


def main() -> None:
    print("1. Generando dataset sintético coherente de RRHH (500 registros)...")
    df = generar_dataset_rrhh(n=N_REGISTROS, seed=RANDOM_STATE)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"   Dataset guardado en: {CSV_PATH} ({len(df)} filas, {df.shape[1]} columnas)")

    print("2. Ejecutando Análisis Exploratorio de Datos (EDA) y gráficos 1–3...")
    eda_res = ejecutar_eda(df)
    print(f"   Distribución renuncia: 0={eda_res['distribucion_renuncia']['clase_0_conteo']} "
          f"({eda_res['distribucion_renuncia']['clase_0_pct']}%), "
          f"1={eda_res['distribucion_renuncia']['clase_1_conteo']} "
          f"({eda_res['distribucion_renuncia']['clase_1_pct']}%)")
    print(f"   Top 3 correlaciones con renuncia: {eda_res['top3_correlaciones']}")

    print("3. Entrenando 3 modelos supervisados, gráficos 4–6, 5-Fold CV y GridSearchCV...")
    mod_res = entrenar_y_optimizar(df)
    print(f"   Mejor modelo base seleccionado: {mod_res['mejor_modelo_seleccionado']}")
    for m, vals in mod_res["modelos_base_test"].items():
        print(f"   - {m:20s}: Acc={vals['accuracy']:.4f} | Prec={vals['precision']:.4f} | "
              f"Rec={vals['recall']:.4f} | F1={vals['f1_score']:.4f} | AUC={vals['auc_roc']:.4f}")
    opt = mod_res["modelo_optimizado_test"]
    print(f"   - OPTIMIZADO ({mod_res['mejor_modelo_seleccionado']}): "
          f"Acc={opt['accuracy']:.4f} | Prec={opt['precision']:.4f} | "
          f"Rec={opt['recall']:.4f} | F1={opt['f1_score']:.4f} | AUC={opt['auc_roc']:.4f}")
    print(f"   - Mejores hiperparámetros: {mod_res['grid_search']['mejores_parametros']}")
    print(f"   - F1 5-Fold CV base -> opt: "
          f"{mod_res['cv_5fold_f1_modelos_base'][mod_res['mejor_modelo_seleccionado']]['media']:.4f} "
          f"(±{mod_res['cv_5fold_f1_modelos_base'][mod_res['mejor_modelo_seleccionado']]['std']:.4f}) -> "
          f"{mod_res['grid_search']['cv_5fold_f1_optimizado']['media']:.4f} "
          f"(±{mod_res['grid_search']['cv_5fold_f1_optimizado']['std']:.4f})")

    salida = {"eda": eda_res, "modelado": mod_res}
    JSON_PATH.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"4. Resultados completos exportados a: {JSON_PATH}")


if __name__ == "__main__":
    main()
