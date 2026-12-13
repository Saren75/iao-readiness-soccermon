# Predictor de la disposición al entrenamiento en fútbol de élite

Práctica final de Inteligencia Artificial en las Organizaciones (UC3M, curso 2026/27). Grupo 10.

Predice la disposición para entrenar (*readiness*, de 1 a 10) que una futbolista declarará mañana, con los datos subjetivos de SoccerMon. El planteamiento, los resultados y las conclusiones están en la memoria; este fichero solo explica cómo ejecutar el proyecto.

El proyecto tiene dos componentes:

- **Siete procesos de Altair AI Studio** (`processes/`, del 01 al 07): preparan los datos y entrenan y evalúan los modelos (referencias, Ridge, Random Forest, red neuronal y clasificación de días malos).
- **Diez scripts de Python** (`src/`): construyen la tabla jugadora-día y las características (los ejecutan también los procesos 01 y 03) y hacen los análisis que Altair no ofrece: prueba de Wilcoxon, SHAP, análisis de errores y de sensibilidad, umbrales de alerta y ablación de la carga.

El proyecto incluye los datos procesados, los modelos guardados por Altair y todas las figuras y tablas, así que la parte de Altair y la de Python se pueden ejecutar por separado y en cualquier orden.

## Requisitos

- **Python 3.12 o 3.13.** Con 3.14 las versiones fijadas no se instalan. Las bibliotecas y sus versiones están en `requirements.txt`: pandas 2.2.3, numpy 2.1.3, matplotlib 3.9.2, scikit-learn 1.5.2, scipy 1.18.1 y shap 0.54.1.
- **Altair AI Studio** (probado con la versión 2026.1.1) con la extensión **Python Scripting**, vinculada a un entorno de Python con pandas y numpy (sirve el que se crea más abajo).

## Ejecución en Altair AI Studio

1. Instalar la extensión Python Scripting (`Extensions → Marketplace`) y, en `Settings → Preferences → Python Scripting`, indicar el Python del entorno `.venv` creado en el apartado siguiente.
2. En el panel **Repositories**, crear un repositorio local (`+ → New local repository`) llamado exactamente **`Grupo10_SoccerMon`**, con la carpeta del proyecto como *Root Directory*.
3. En los procesos `01_Ingesta_y_Limpieza` y `03_Ingenieria_Caracteristicas`, abrir el panel **Context** y cambiar la macro **`repo_dir`** por la ruta absoluta de la carpeta del proyecto, sin barra final.
4. Ejecutar los procesos del 01 al 07 en orden. El 04 tarda unos 10 minutos; los demás, segundos o pocos minutos.

[`ALTAIR.md`](ALTAIR.md) detalla cada paso, cómo está construido cada proceso y qué resultados debe dar.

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

## Comprobar los resultados

- **Altair:** el apartado 3 de [`ALTAIR.md`](ALTAIR.md) recoge las cifras que debe mostrar cada proceso (por ejemplo, RMSE 0,995 del Random Forest en la validación por jugadoras y AUC 0,888 en la clasificación).
- **Python:** cada script sobrescribe sus figuras en `reports/figures/` y sus tablas en `reports/tablas/`, que son las que se citan en la memoria. Tras ejecutarlos, `git status` o una comparación con las tablas incluidas muestra si algo ha cambiado.

## Dependencias externas y limitaciones conocidas

- **Altair AI Studio** es software propietario y hace falta tenerlo instalado para ejecutar los procesos. La parte de Python no lo necesita.
- **No hace falta conexión a internet** salvo para instalar las bibliotecas con `pip`. Los datos ya están incluidos.
- **Ruta de los procesos 01 y 03.** Si no se cambia `repo_dir`, fallan con *Execution of script failed*. El resto de procesos no la usa, y como las tablas procesadas ya están incluidas se puede empezar directamente por el 02 o el 04.
- **Pequeñas diferencias entre Python y Altair.** Los modelos de `src/modelo_altair.py` tienen la misma configuración que los de Altair, pero cada herramienta implementa el algoritmo a su manera: el RMSE del Random Forest es 0,994 en Python y 0,995 en Altair, y el AUC de clasificación 0,890 frente a 0,888.
- **Diferencias entre equipos.** Al repetir los scripts en otro ordenador, algunas cifras pueden variar en la cuarta cifra decimal y las figuras pueden cambiar en detalles de dibujo, sin que cambie ninguna conclusión.
- **La regresión logística y la red neuronal solo están en Altair**, porque sus algoritmos (H2O y el perceptrón de Altair) no tienen un equivalente exacto en Python.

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

Los ficheros de `data/raw/subjective/` pertenecen al conjunto de datos SoccerMon, de Midoglu et al., publicado con licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se incluyen sin modificar. Son datos públicos y anonimizados: las jugadoras aparecen con un código (por ejemplo, A14), sin ningún dato personal.
