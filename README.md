# Predicción de Renuncia de Empleados en RRHH mediante Aprendizaje Supervisado

[![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ecudarkogamer-png/Prediccion-Renuncias-RRHH-Aprendizaje-Supervisado/blob/main/Tarea_Supervisado_Renuncias_RRHH.ipynb)

- **Video demostrativo (pantalla + cámara en vivo):** [Ver / descargar Video_Demostrativo_Aprendizaje_Supervisado.mp4](https://github.com/ecudarkogamer-png/Prediccion-Renuncias-RRHH-Aprendizaje-Supervisado/blob/main/video/Video_Demostrativo_Aprendizaje_Supervisado.mp4)

- **Estudiante:** Olmer Mateo Armijos Coronel (Cód. 7604)
- **Institución:** Escuela Superior Politécnica de Chimborazo (ESPOCH) · Carrera de Software (7mo Semestre)
- **Asignatura:** Base de Conocimiento · **Docente:** Ing. Isaac Torres
- **Fecha:** 18 de diciembre de 2026

## Descripción
Sistema de clasificación supervisada para predecir si un empleado renunciará en los próximos 6 meses a partir de un dataset original y coherente de 500 registros (`dataset_renuncias_rrhh.csv`). Compara **Regresión Logística**, **Random Forest** y **Gradient Boosting** bajo manejo equitativo del desbalance de clases (`class_weight="balanced"` en Regresión Logística y Random Forest; `sample_weight` balanceado con `compute_sample_weight` en Gradient Boosting), aplica **Stratified 5-Fold Cross-Validation** y optimiza hiperparámetros mediante **GridSearchCV** evitando fuga de datos (*data leakage*) mediante `ColumnTransformer` + `StandardScaler` ajustado únicamente sobre las 9 variables numéricas continuas/ordinales de entrenamiento (preservando intacta la variable binaria de ascenso).

## Resultados principales (conjunto de prueba 20 %, `n = 100`)

| Modelo | Accuracy | Precisión | Recall | F1-Score | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regresión Logística (base) | 0,7500 | 0,5500 | 0,7586 | 0,6377 | 0,8679 |
| Random Forest (150 árboles) | 0,7800 | 0,6129 | 0,6552 | 0,6333 | 0,8150 |
| Gradient Boosting (`sklearn`, balanceado) | 0,7700 | 0,5882 | 0,6897 | 0,6349 | 0,8179 |
| **Regresión Logística (optimizada)** | **0,7900** | **0,6053** | **0,7931** | **0,6866** | **0,8737** |

## Estructura del repositorio
- `Tarea_Supervisado_Renuncias_RRHH.ipynb`: Notebook principal autocontenido (compatible con GitHub, VS Code y Google Colab), ejecutado de inicio a fin con `0` errores y gráficos embebidos.
- `generar_y_entrenar.py`: Script Python reproducible que construye el dataset, genera las 6 figuras en alta resolución y exporta las métricas a `resultados_experimentos.json`.
- `dataset_renuncias_rrhh.csv`: Dataset original de 500 empleados y 11 columnas (10 variables obligatorias + `renuncia`).
- `figuras/`: Las 6 visualizaciones requeridas (`fig_01` a `fig_06`).
- `video/Video_Demostrativo_Aprendizaje_Supervisado.mp4`: Video demostrativo sincronizado con cámara y ejecución en vivo del notebook.
- `requirements.txt`: Dependencias mínimas (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`).

## Ejecución rápida
```bash
pip install -r requirements.txt
python generar_y_entrenar.py
```
O abrir directamente en Google Colab desde el botón superior.
