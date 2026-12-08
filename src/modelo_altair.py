"""
Los modelos de Altair AI Studio, configurados igual en Python.

Los modelos del proyecto se entrenan y evalúan en Altair (procesos 04, 05 y 07).
Este fichero define en Python modelos con la misma configuración, para poder
hacer lo que Altair no hace:
  - SHAP (explicabilidad.py), que tiene que explicar el mismo modelo.
  - La prueba de Wilcoxon por jugadora (contraste_jugadoras.py y
    evaluacion_final.py).
  - Elegir umbrales de alerta y comparar el modelo con y sin las variables de
    carga (evaluacion_final.py).

No son idénticos a los de Altair, porque cada herramienta programa los
algoritmos a su manera, pero sí equivalentes: mismos ajustes, mismo relleno de
huecos y mismo escalado. contraste_jugadoras.py comprueba que el regresor da los
mismos errores que Altair, y evaluacion_final.py que el clasificador da los
mismos resultados que el proceso 07.

Configuración de Altair:
  - Replace Missing Values con la media y Normalize (Z-transformation),
    ajustados solo con los datos de entrenamiento.
  - Linear Regression con ridge = 10 (proceso 04).
  - Random Forest de regresión (procesos 04 y 05): 100 árboles, profundidad
    máxima 10, hojas de al menos 20 ejemplos, división mínima 4, todas las
    características en cada división, semilla 1992.
  - Random Forest de clasificación (proceso 07): los mismos árboles, con el
    criterio Gini, sin ganancia mínima y sin pesos por clase (los operadores de
    Altair no los admiten).
"""

import warnings

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# En macOS numpy lanza avisos falsos al multiplicar matrices ("encountered in
# matmul"); se comprobó que los resultados son correctos.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

SEMILLA = 1992  # la misma que en los procesos de Altair


def ridge_altair():
    """Linear Regression de Altair con ridge = 10."""
    return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), Ridge(alpha=10.0))


def random_forest_altair():
    """Random Forest de Altair (100 árboles, profundidad 10, hojas de 20).
    Los árboles no necesitan escalado, así que solo se rellenan los huecos."""
    return make_pipeline(
        SimpleImputer(strategy="mean"),
        RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=20,
                              min_samples_split=4, max_features=1.0,
                              random_state=SEMILLA, n_jobs=-1),
    )


def random_forest_clasificacion_altair():
    """Random Forest de clasificación del proceso 07: los mismos árboles que en
    regresión, con el criterio Gini y sin pesos por clase."""
    return make_pipeline(
        SimpleImputer(strategy="mean"),
        RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=20,
                               min_samples_split=4, max_features=1.0, criterion="gini",
                               random_state=SEMILLA, n_jobs=-1),
    )
