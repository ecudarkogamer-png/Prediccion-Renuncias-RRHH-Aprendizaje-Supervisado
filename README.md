# Predicción de Renuncia de Empleados en RRHH mediante Aprendizaje Supervisado

[![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ecudarkogamer-png/Prediccion-Renuncias-RRHH-Aprendizaje-Supervisado/blob/main/Tarea_Supervisado_Renuncias_RRHH.ipynb)

- **Estudiante:** Olmer Mateo Armijos Coronel (Cód. 7604)
- **Institución:** Escuela Superior Politécnica de Chimborazo (ESPOCH) · Carrera de Software (7mo Semestre)
- **Asignatura:** Base de Conocimiento · **Docente:** Ing. Isaac Torres
- **Fecha:** 18 de diciembre de 2026

## Descripción
Sistema de clasificación supervisada para predecir si un empleado renunciará en los próximos 6 meses a partir de un dataset original y coherente de 500 registros (`dataset_renuncias_rrhh.csv`). Compara **Regresión Logística**, **Random Forest** y **Gradient Boosting**, aplica **Stratified 5-Fold Cross-Validation** y optimiza hiperparámetros mediante **GridSearchCV** evitando fuga de datos (*data leakage*) con `StandardScaler` ajustado únicamente sobre el conjunto de entrenamiento.

## Resultados principales (conjunto de prueba 20 %, `n = 100`)

| Modelo | Accuracy | Precisión | Recall | F1-Score | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regresión Logística (base) | 0,7500 | 0,5500 | 0,7586 | 0,6377 | 0,8645 |
| Random Forest (150 árboles) | 0,7800 | 0,6129 | 0,6552 | 0,6333 | 0,8150 |
| Gradient Boosting (`sklearn`) | 0,7700 | 0,6250 | 0,5172 | 0,5660 | 0,8271 |
| **Regresión Logística (optimizada)** | **0,7800** | **0,5946** | **0,7586** | **0,6667** | **0,8679** |

## Estructura del repositorio
- `Tarea_Supervisado_Renuncias_RRHH.ipynb`: Notebook principal autocontenido (compatible con GitHub, VS Code y Google Colab), ejecutado de inicio a fin con `0` errores y gráficos embebidos.
- `generar_y_entrenar.py`: Script Python reproducible que construye el dataset, genera las 6 figuras en alta resolución y exporta las métricas a `resultados_experimentos.json`.
- `dataset_renuncias_rrhh.csv`: Dataset original de 500 empleados y 11 columnas (10 variables obligatorias + `renuncia`).
- `figuras/`: Las 6 visualizaciones requeridas (`fig_01` a `fig_06`).
- `requirements.txt`: Dependencias mínimas (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`).

## Ejecución rápida
```bash
pip install -r requirements.txt
python generar_y_entrenar.py
```
O abrir directamente en Google Colab desde el botón superior.
