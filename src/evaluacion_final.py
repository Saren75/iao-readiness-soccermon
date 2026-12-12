"""
Evaluación final del sistema de alertas y de la aportación de la carga.

Responde a las recomendaciones recibidas tras el vídeo. Usa los mismos modelos
que Altair (modelo_altair.py): el Random Forest de clasificación del proceso 07
y el de regresión de los procesos 04 y 05, con la misma configuración, el mismo
relleno de huecos (media) y la misma semilla. Así todas las cifras de la memoria
se refieren al mismo modelo.

0. COMPROBACIÓN CON ALTAIR
   Repite la validación por jugadoras del proceso 07 (50 particiones) y
   comprueba que el clasificador da los mismos resultados que Altair con el
   umbral de 0,5 (AUC 0,888, 409 días malos detectados, 48 falsas alarmas).

1. CONTRASTE POR JUGADORA EN CLASIFICACIÓN
   El AUC de la memoria (apartado 3.7) junta los días de todas las jugadoras. Aquí
   se calcula el AUC y el PR-AUC de cada jugadora por separado y se comparan el
   Random Forest y las dos reglas con la prueba de Wilcoxon (pareada por
   jugadora). Solo entran las jugadoras con días malos y normales.

2. UMBRALES ELEGIDOS EN DESARROLLO (2020) Y EVALUADOS EN 2021
   Los umbrales se eligen solo con 2020: validación por jugadoras dentro de
   2020, para tener una probabilidad fuera de muestra de cada día. Después se
   entrena con todo 2020 y se aplican esos umbrales a 2021, que no se ha usado
   para nada. Se comparan tres políticas: 0,5, el umbral con mejor F1 en 2020 y
   el más alto que detecta al menos el 75 % de los días malos de 2020.

3. ABLACIÓN DE LA CARGA
   El mismo Random Forest de regresión con y sin las 9 variables de carga, en
   las mismas 50 particiones. Dos comparaciones:
     a) las 56 características frente a las 47 sin carga;
     b) historial de readiness + contexto (17) frente a historial + contexto +
        carga (26), que mide lo que añade la carga sobre el historial.

Guarda en reports/tablas/:
    clasificacion_python_vs_altair.csv
    clasificacion_wilcoxon_jugadoras.csv   (una fila por jugadora)
    clasificacion_wilcoxon_resumen.csv
    umbrales_desarrollo_2020.csv           (precisión y sensibilidad por umbral)
    umbrales_2021.csv                      (las tres políticas en 2021)
    ablacion_carga.csv
    ablacion_carga_por_jugadora.csv
y la figura reports/figures/15_umbrales_alerta.png.

Uso (desde la carpeta del proyecto); tarda unos 15 minutos:
    .venv/bin/python src/evaluacion_final.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from features import G_CARGA, G_CONTEXTO, G_READINESS, OBJETIVO, RAIZ, TODAS, cargar_ejemplos
from modelo_altair import random_forest_altair, random_forest_clasificacion_altair

TABLAS = RAIZ / "reports" / "tablas"
FIGURAS = RAIZ / "reports" / "figures"
UMBRAL_DIA_MALO = 4          # día malo: readiness de mañana de 4 o menos
RECALL_MINIMO = 0.75         # política de alta sensibilidad
PLANTILLA = 25               # jugadoras de una plantilla tipo, para traducir las tasas
AZUL, NARANJA, VERDE, GRIS, GRIS_CLARO, TINTA = (
    "#2a78d6", "#eb6834", "#3a9e6a", "#898781", "#e1e0d9", "#52514e")


def por_jugadora(ejemplos, X, y, crear_modelo, metodo="predict"):
    """Validación por jugadoras: una partición por jugadora, entrenando con las
    demás. Devuelve la predicción fuera de muestra de cada día."""
    salida = np.zeros(len(ejemplos))
    for jugadora in sorted(ejemplos["jugadora"].unique()):
        prueba = (ejemplos["jugadora"] == jugadora).to_numpy()
        modelo = crear_modelo().fit(X[~prueba], y[~prueba])
        if metodo == "proba":
            salida[prueba] = modelo.predict_proba(X[prueba])[:, 1]
        else:
            salida[prueba] = modelo.predict(X[prueba])
    return salida


def metricas_umbral(y, prob, umbral, n_dias):
    """Métricas de una política de alerta. Las tasas se dan por cada 7 días
    evaluados de una jugadora (días con cuestionario hoy y mañana) y, para
    hacerlas tangibles, por semana en una plantilla de 25 jugadoras."""
    pred = (prob >= umbral).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    por_7 = 7 / n_dias
    return {
        "umbral": umbral,
        "sensibilidad": recall_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred),
        "TP": tp, "FP": fp, "FN": fn,
        "avisos_por_jugadora_semana": (tp + fp) * por_7,
        "falsas_alarmas_por_jugadora_semana": fp * por_7,
        "dias_malos_no_detectados_por_jugadora_semana": fn * por_7,
        f"avisos_plantilla{PLANTILLA}_semana": (tp + fp) * por_7 * PLANTILLA,
        f"aciertos_plantilla{PLANTILLA}_semana": tp * por_7 * PLANTILLA,
        f"falsas_alarmas_plantilla{PLANTILLA}_semana": fp * por_7 * PLANTILLA,
        f"no_detectados_plantilla{PLANTILLA}_semana": fn * por_7 * PLANTILLA,
    }


# ---------------------------------------------------------------------------
def bloque0_comprobacion(ejemplos, y_cls, prob):
    print("=" * 72)
    print("0. COMPROBACIÓN DEL CLASIFICADOR CON ALTAIR (proceso 07, umbral 0,5)")
    print("=" * 72)
    pred = (prob >= 0.5).astype(int)
    python = {
        "AUC": roc_auc_score(y_cls, prob),
        "recall": recall_score(y_cls, pred),
        "precision": precision_score(y_cls, pred),
        "F1": f1_score(y_cls, pred),
        "dias_malos_detectados": int(((pred == 1) & (y_cls == 1)).sum()),
        "falsas_alarmas": int(((pred == 1) & (y_cls == 0)).sum()),
    }
    altair = {"AUC": 0.888, "recall": 0.467, "precision": 0.895, "F1": 0.614,
              "dias_malos_detectados": 409, "falsas_alarmas": 48}
    tabla = pd.DataFrame({"Altair (proceso 07)": altair, "Python": python})
    print(tabla.round(3).to_string())
    tabla.to_csv(TABLAS / "clasificacion_python_vs_altair.csv", float_format="%.4f")


def bloque1_contraste(ejemplos, y_cls, prob):
    print("\n" + "=" * 72)
    print("1. CONTRASTE POR JUGADORA EN CLASIFICACIÓN (Wilcoxon)")
    print("=" * 72)
    # Puntuación de riesgo de las reglas: a menos readiness, más riesgo
    puntuaciones = {"rf": prob,
                    "pers": -ejemplos["readiness_hoy"].to_numpy(),
                    "m7": -ejemplos["readiness_media_7d"].to_numpy()}
    filas = []
    for jugadora, idx in ejemplos.groupby("jugadora").indices.items():
        yt = y_cls[idx]
        if 0 < yt.sum() < len(yt):   # el AUC necesita días malos y normales
            fila = {"jugadora": jugadora, "n_dias": len(yt), "n_malos": int(yt.sum())}
            for k, s in puntuaciones.items():
                fila[f"auc_{k}"] = roc_auc_score(yt, s[idx])
                fila[f"prauc_{k}"] = average_precision_score(yt, s[idx])
            filas.append(fila)
    jug = pd.DataFrame(filas)
    print(f"Jugadoras evaluables: {len(jug)} de {ejemplos['jugadora'].nunique()}")

    resumen = []
    n_contrastes = 4  # 2 métricas x 2 referencias
    for metrica, nombre in (("auc", "AUC-ROC"), ("prauc", "PR-AUC")):
        for ref, nombre_ref in (("m7", "Media de 7 días"), ("pers", "Persistencia")):
            p = wilcoxon(jug[f"{metrica}_rf"], jug[f"{metrica}_{ref}"]).pvalue
            resumen.append({
                "metrica": nombre, "comparacion": f"Random Forest vs {nombre_ref}",
                "media_rf": jug[f"{metrica}_rf"].mean(),
                "media_referencia": jug[f"{metrica}_{ref}"].mean(),
                "jugadoras_en_que_gana_rf": int((jug[f"{metrica}_rf"] > jug[f"{metrica}_{ref}"]).sum()),
                "jugadoras": len(jug), "p_wilcoxon": p,
                "p_bonferroni": min(1.0, p * n_contrastes),
            })
    resumen = pd.DataFrame(resumen)
    print(resumen.round(4).to_string(index=False))
    jug.to_csv(TABLAS / "clasificacion_wilcoxon_jugadoras.csv", index=False, float_format="%.4f")
    resumen.to_csv(TABLAS / "clasificacion_wilcoxon_resumen.csv", index=False, float_format="%.4g")


def bloque2_umbrales(ejemplos, X, y_cls):
    print("\n" + "=" * 72)
    print("2. UMBRALES ELEGIDOS EN 2020 Y EVALUADOS EN 2021")
    print("=" * 72)
    m20 = (ejemplos["temporada"] == 2020).to_numpy()
    m21 = (ejemplos["temporada"] == 2021).to_numpy()
    e20 = ejemplos[m20].reset_index(drop=True)
    X20, y20 = X[m20], y_cls[m20]
    X21, y21 = X[m21], y_cls[m21]

    # Probabilidad fuera de muestra de cada día de 2020 (validación por jugadoras)
    prob_dev = por_jugadora(e20, X20, y20, random_forest_clasificacion_altair, "proba")
    prec, rec, thr = precision_recall_curve(y20, prob_dev)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    umbral_f1 = float(thr[np.argmax(f1)])
    # El umbral más alto (más preciso) que aún detecta el 75 % de los días malos
    umbral_sens = float(thr[np.where(rec[:-1] >= RECALL_MINIMO)[0][-1]])

    # Barrido de umbrales en desarrollo: el compromiso precisión-sensibilidad
    rejilla = sorted(set(np.round(np.arange(0.05, 0.96, 0.05), 2)) | {umbral_f1, umbral_sens})
    dev = pd.DataFrame([metricas_umbral(y20, prob_dev, u, len(y20)) for u in rejilla])
    print(f"Desarrollo 2020: {len(y20)} días, {y20.sum()} malos ({100 * y20.mean():.1f} %), "
          f"AUC {roc_auc_score(y20, prob_dev):.3f}, PR-AUC {average_precision_score(y20, prob_dev):.3f}")
    print(f"Umbral con mejor F1 en 2020: {umbral_f1:.3f} | "
          f"umbral de alta sensibilidad (recall >= {RECALL_MINIMO:.0%}): {umbral_sens:.3f}")

    # Modelo final: todo 2020. Prueba: 2021, que no se ha usado para nada
    prob_21 = random_forest_clasificacion_altair().fit(X20, y20).predict_proba(X21)[:, 1]
    vistas = set(e20["jugadora"])
    j21 = ejemplos.loc[m21, "jugadora"]
    print(f"Prueba 2021: {len(y21)} días, {y21.sum()} malos ({100 * y21.mean():.1f} %), "
          f"AUC {roc_auc_score(y21, prob_21):.3f}, PR-AUC {average_precision_score(y21, prob_21):.3f}")
    print(f"  Jugadoras de 2021 que ya estaban en 2020: {j21[j21.isin(vistas)].nunique()} de "
          f"{j21.nunique()} ({100 * j21.isin(vistas).mean():.0f} % de los días)")

    politicas = [("Umbral por defecto", 0.5), ("Mejor F1 en 2020", umbral_f1),
                 ("Alta sensibilidad", umbral_sens)]
    filas = []
    for nombre, u in politicas:
        f_dev = metricas_umbral(y20, prob_dev, u, len(y20))
        f_test = metricas_umbral(y21, prob_21, u, len(y21))
        filas.append({"politica": nombre, "umbral": u,
                      "sensibilidad_2020": f_dev["sensibilidad"], "precision_2020": f_dev["precision"],
                      **{k: v for k, v in f_test.items() if k != "umbral"}})
    test = pd.DataFrame(filas)
    test.insert(2, "auc_2021", roc_auc_score(y21, prob_21))
    test.insert(3, "prauc_2021", average_precision_score(y21, prob_21))
    test.insert(4, "prevalencia_2021", y21.mean())
    pd.set_option("display.width", 250)
    print(test.round(3).to_string(index=False))

    dev.to_csv(TABLAS / "umbrales_desarrollo_2020.csv", index=False, float_format="%.4f")
    test.to_csv(TABLAS / "umbrales_2021.csv", index=False, float_format="%.4f")
    figura_umbrales(y20, prob_dev, y21, prob_21, politicas)


def figura_umbrales(y20, prob_dev, y21, prob_21, politicas):
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": "#c3c2b7", "axes.labelcolor": TINTA,
        "xtick.color": GRIS, "ytick.color": GRIS, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    colores = [GRIS, AZUL, NARANJA]

    # 1) Compromiso en desarrollo: precisión y sensibilidad según el umbral
    prec, rec, thr = precision_recall_curve(y20, prob_dev)
    a1.plot(thr, rec[:-1], color=VERDE, linewidth=2, label="Sensibilidad (días malos detectados)")
    a1.plot(thr, prec[:-1], color=TINTA, linewidth=2, label="Precisión (avisos acertados)")
    for (nombre, u), c in zip(politicas, colores):
        a1.axvline(u, color=c, linestyle="--", linewidth=1.2)
        a1.text(u + 0.01, 0.03, f"{u:.2f}".replace(".", ","), color=c, fontsize=8)
    a1.set_xlim(0, 1)
    a1.set_ylim(0, 1.02)
    a1.set_xlabel("Umbral de probabilidad para avisar")
    a1.set_title("Desarrollo (2020): elegir el umbral")
    a1.grid(color=GRIS_CLARO, linewidth=0.8)
    a1.legend(loc="upper right", fontsize=8)

    # 2) Prueba en 2021: curva precisión-sensibilidad con las tres políticas
    p21, r21, _ = precision_recall_curve(y21, prob_21)
    a2.plot(r21, p21, color=AZUL, linewidth=2, label="Random Forest en 2021")
    a2.axhline(y21.mean(), color=GRIS, linewidth=1, linestyle=":",
               label=f"Azar ({100 * y21.mean():.0f} % de días malos)".replace(".", ","))
    for (nombre, u), c in zip(politicas, colores):
        pred = prob_21 >= u
        r, p = recall_score(y21, pred), precision_score(y21, pred)
        a2.scatter(r, p, s=70, color=c, edgecolors="white", linewidths=1.5, zorder=3,
                   label=f"{nombre} ({u:.2f})".replace(".", ","))
    a2.set_xlim(0, 1)
    a2.set_ylim(0, 1.02)
    a2.set_xlabel("Sensibilidad (días malos detectados)")
    a2.set_ylabel("Precisión (avisos acertados)")
    a2.set_title("Prueba (2021): lo que da cada umbral")
    a2.grid(color=GRIS_CLARO, linewidth=0.8)
    a2.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURAS / "15_umbrales_alerta.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bloque3_ablacion(ejemplos):
    print("\n" + "=" * 72)
    print("3. ABLACIÓN DE LA CARGA (Random Forest de regresión, 50 particiones)")
    print("=" * 72)
    sin_carga = [c for c in TODAS if c not in G_CARGA]
    historial = G_READINESS + G_CONTEXTO
    conjuntos = {
        "Completo (56)": TODAS,
        "Sin carga (47)": sin_carga,
        "Historial + contexto (17)": historial,
        "Historial + contexto + carga (26)": historial + G_CARGA,
    }
    y = ejemplos[OBJETIVO].to_numpy()
    errores = []
    for nombre, cols in conjuntos.items():
        pred = por_jugadora(ejemplos, ejemplos[cols].to_numpy(), y, random_forest_altair)
        d = pd.DataFrame({"jugadora": ejemplos["jugadora"], "err": y - pred})
        g = d.groupby("jugadora")["err"]
        errores.append(pd.DataFrame({"conjunto": nombre, "n_caracteristicas": len(cols),
                                     "MAE": g.apply(lambda e: e.abs().mean()),
                                     "RMSE": g.apply(lambda e: np.sqrt((e ** 2).mean()))}))
        print(f"  {nombre}: hecho")
    errores = pd.concat(errores).reset_index()

    resumen = errores.groupby("conjunto", sort=False).agg(
        n_caracteristicas=("n_caracteristicas", "first"),
        RMSE_media=("RMSE", "mean"), RMSE_desv=("RMSE", "std"),
        MAE_media=("MAE", "mean"), MAE_desv=("MAE", "std")).reset_index()

    piv = {m: errores.pivot(index="jugadora", columns="conjunto", values=m) for m in ("RMSE", "MAE")}
    comparaciones = [("Completo (56)", "Sin carga (47)"),
                     ("Historial + contexto + carga (26)", "Historial + contexto (17)")]
    filas = []
    for con, sin in comparaciones:
        fila = {"comparacion": f"{con} vs {sin}"}
        for m in ("RMSE", "MAE"):
            fila[f"{m}_con_carga"] = piv[m][con].mean()
            fila[f"{m}_sin_carga"] = piv[m][sin].mean()
            fila[f"jugadoras_mejora_{m}"] = int((piv[m][con] < piv[m][sin]).sum())
            fila[f"p_wilcoxon_{m}"] = wilcoxon(piv[m][con], piv[m][sin]).pvalue
        filas.append(fila)
    contraste = pd.DataFrame(filas)
    print(resumen.round(3).to_string(index=False))
    print(contraste.round(4).to_string(index=False))

    pd.concat([resumen, contraste]).to_csv(TABLAS / "ablacion_carga.csv", index=False, float_format="%.4g")
    errores.to_csv(TABLAS / "ablacion_carga_por_jugadora.csv", index=False, float_format="%.4f")


def main() -> None:
    TABLAS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    ejemplos = cargar_ejemplos()
    X = ejemplos[TODAS].to_numpy()
    y_cls = (ejemplos[OBJETIVO] <= UMBRAL_DIA_MALO).astype(int).to_numpy()

    # Probabilidad fuera de muestra de cada día (validación por jugadoras, como el proceso 07)
    prob = por_jugadora(ejemplos, X, y_cls, random_forest_clasificacion_altair, "proba")
    bloque0_comprobacion(ejemplos, y_cls, prob)
    bloque1_contraste(ejemplos, y_cls, prob)
    bloque2_umbrales(ejemplos, X, y_cls)
    bloque3_ablacion(ejemplos)


if __name__ == "__main__":
    main()
