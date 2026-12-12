# Predictor de la disposición al entrenamiento en fútbol de élite

Práctica final de Inteligencia Artificial en las Organizaciones (UC3M, curso 2026/27). Grupo 10.

Predice la disposición para entrenar (*readiness*, de 1 a 10) que una futbolista declarará mañana, con los datos subjetivos de SoccerMon. El planteamiento, los resultados y las conclusiones están en la memoria; este fichero solo explica cómo ejecutar el proyecto.

El proyecto incluye los datos procesados, los modelos guardados por Altair y todas las figuras y tablas, así que la parte de Altair y la de Python se pueden ejecutar por separado y en cualquier orden.

## Requisitos

- **Python 3.12 o 3.13.** Con 3.14 las versiones fijadas en `requirements.txt` no se instalan.
- **Altair AI Studio** (probado con la versión 2026.1.1) con la extensión **Python Scripting**.

## Ejecución en Altair AI Studio

Seguir [`ALTAIR.md`](ALTAIR.md): cómo abrir el proyecto como repositorio de Altair, qué ruta hay que cambiar en los procesos 01 y 03, en qué orden se ejecutan los procesos y qué resultados debe dar cada uno.

## Ejecución en Python

Desde la carpeta del proyecto (la que contiene este fichero), una vez descomprimido el ZIP:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/carga.py
.venv/bin/python src/aed.py
.venv/bin/python src/features.py
.venv/bin/python src/contraste_jugadoras.py   # tarda un minuto
.venv/bin/python src/analisis_errores.py
.venv/bin/python src/explicabilidad.py
.venv/bin/python src/sensibilidad.py          # unos cinco minutos
.venv/bin/python src/clasificacion_referencias.py
.venv/bin/python src/evaluacion_final.py      # entre cinco y quince minutos
```

Si `python3` es otra versión, usar `python3.13` en la primera línea. En Windows, sustituir `.venv/bin/` por `.venv\Scripts\`.

Qué genera cada script:

| Script | Genera |
|---|---|
| `carga.py` | `data/processed/jugadora_dia.csv` a partir de los datos crudos |
| `aed.py` | figuras 01 a 09 y sus tablas (análisis exploratorio) |
| `features.py` | `data/processed/ejemplos.csv` (14.631 ejemplos con 56 características) |
| `contraste_jugadoras.py` | validación por jugadoras de las referencias y los modelos, prueba de Wilcoxon y predicción de cada día |
| `analisis_errores.py` | análisis de errores y figura 14 |
| `explicabilidad.py` | SHAP, figuras 10 a 13 |
| `sensibilidad.py` | validación sin notas repetidas, con la variable de si el equipo entrenó y sin el *strain* |
| `clasificacion_referencias.py` | AUC de las dos reglas de referencia de la clasificación |
| `evaluacion_final.py` | comprobación frente al proceso 07, Wilcoxon por jugadora en clasificación, umbrales de alerta (elegidos en 2020, evaluados en 2021), ablación de la carga y figura 15 |

`src/modelo_altair.py` no se ejecuta directamente: define Ridge y Random Forest con la misma configuración que en Altair y lo usan los demás scripts.

## Estructura

```
data/raw/subjective/   datos originales de SoccerMon (parte subjetiva), sin modificar
data/processed/        tablas generadas: .csv (Python) y .rmhdf5table (Altair)
processes/             procesos de Altair AI Studio (01 a 07)
models/                modelos guardados por Altair
src/                   código Python
reports/figures/       figuras generadas con Python
reports/altair/        figuras exportadas desde Altair
reports/tablas/        los números que hay detrás de cada figura
```

## Licencia de los datos

Los ficheros de `data/raw/subjective/` pertenecen al conjunto de datos SoccerMon, de Midoglu et al., publicado con licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se incluyen sin modificar.
