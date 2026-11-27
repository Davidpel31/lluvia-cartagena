"""Hito 3, paso 2: evaluación ÚNICA en prueba (2023-2025), análisis de errores, métricas por temporada y figuras.

El modelo y sus hiperparámetros se escogieron antes, solo con entrenamiento y validación (src/modelos.py).
Aquí se reentrena con 2010-2022, se vuelve a estimar el umbral fuera de muestra y se evalúa una sola vez en prueba.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, precision_score, recall_score

import modelos as M
from lineas_base import PREDICTORES, evaluar

RAIZ = Path(__file__).resolve().parents[1]
EXP = RAIZ / "experiments"
FIG = EXP / "figuras"
MODELO_FINAL = RAIZ / "models" / "modelo_final.joblib"

TEMPORADAS = {12: "Seca (dic-abr)", 1: "Seca (dic-abr)", 2: "Seca (dic-abr)", 3: "Seca (dic-abr)", 4: "Seca (dic-abr)",
              5: "Transición (may-jul)", 6: "Transición (may-jul)", 7: "Transición (may-jul)",
              8: "Lluviosa (ago-nov)", 9: "Lluviosa (ago-nov)", 10: "Lluviosa (ago-nov)", 11: "Lluviosa (ago-nov)"}

NOMBRES_VARIABLES = {"lluvia_mm": "Lluvia hoy (mm)", "llueve_hoy": "Llovió hoy (≥1 mm)", "tmax": "Temp. máxima",
                     "tmin": "Temp. mínima", "hr_max": "Humedad máx.", "hr_min": "Humedad mín.",
                     "mes_sin": "Mes (seno)", "mes_cos": "Mes (coseno)"}


def tipo_de_error(fila) -> str:
    if fila["real"] == 1:  # falso negativo: llovió y el modelo dijo que no
        if fila["lluvia_manana_mm"] < 3:
            return "FN1 Lluvia leve (1-3 mm)"
        if fila["llueve_hoy"] == 0 and fila["temporada"].startswith("Seca"):
            return "FN2 Aguacero en temporada seca"
        if fila["llueve_hoy"] == 0:
            return "FN3 Aguacero sin aviso (hoy seco)"
        return "FN4 Llovió hoy y el modelo no le dio peso"
    if 0 < fila["lluvia_manana_mm"] < 1:  # falso positivo: dijo que llovería y no llegó a 1 mm
        return "FP1 Llovizna bajo el umbral (<1 mm)"
    if fila["llueve_hoy"] == 1:
        return "FP2 Inercia: llovió hoy, mañana no"
    return "FP3 Día húmedo de temporada sin lluvia"


def metricas(y, pred) -> dict:
    return {"dias": int(len(y)), "dias_lluvia": int(y.sum()), "f1": round(f1_score(y, pred, zero_division=0), 3),
            "precision": round(precision_score(y, pred, zero_division=0), 3),
            "recall": round(recall_score(y, pred, zero_division=0), 3)}


def figuras(tabla_val, tabla_prueba, prob, y, umbral, por_temp, importancia, elegido):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    azul, gris, naranja = "#2b6cb0", "#a0aec0", "#dd6b20"

    # 1. F1 por modelo en validación y prueba
    orden = ["Mayoritario (nunca llueve)", "Persistencia (igual que hoy)", "Regresión logística", "Random Forest"]
    etiquetas = ["Mayoritario", "Persistencia", "Logística", "R. Forest"]
    v = tabla_val.set_index("modelo").loc[orden, "f1_llueve"]
    p = tabla_prueba.set_index("modelo").loc[orden, "f1_llueve"]
    x = np.arange(len(orden))
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.bar(x - 0.2, v, 0.4, label="Validación 2021-22", color=gris)
    ax.bar(x + 0.2, p, 0.4, label="Prueba 2023-25", color=azul)
    meta = tabla_prueba.set_index("modelo").loc["Persistencia (igual que hoy)", "f1_llueve"] + 0.10
    ax.axhline(meta, color=naranja, ls="--", lw=1)
    ax.text(-0.45, meta + 0.012, f"Meta en prueba = {meta:.3f}", color=naranja, fontsize=7)
    for xi, val in zip(x + 0.2, p):
        ax.text(xi, val + 0.01, f"{val:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, etiquetas, fontsize=7.5); ax.set_ylabel("F1 (clase «llueve»)"); ax.set_ylim(0, 0.78)
    ax.legend(fontsize=7, loc="upper left", frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "f1_modelos.pdf"); fig.savefig(FIG / "f1_modelos.png", dpi=200); plt.close(fig)

    # 2. Precisión, recall y F1 según el umbral (prueba), con el umbral fijado de antemano
    us = np.round(np.arange(0.05, 0.71, 0.01), 2)
    pr = [precision_score(y, (prob >= u).astype(int), zero_division=0) for u in us]
    rc = [recall_score(y, (prob >= u).astype(int), zero_division=0) for u in us]
    f1 = [f1_score(y, (prob >= u).astype(int), zero_division=0) for u in us]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.plot(us, pr, color=gris, label="Precisión"); ax.plot(us, rc, color=naranja, label="Recall")
    ax.plot(us, f1, color=azul, lw=2, label="F1")
    ax.axvline(umbral, color="black", ls=":", lw=1)
    ax.text(umbral + 0.01, 0.92, f"umbral usado = {umbral:.2f}\n(fijado sin ver prueba)", fontsize=7)
    ax.set_xlabel("Umbral de decisión"); ax.set_ylabel("Valor"); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, frameon=False, loc="center right"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "umbral.pdf"); fig.savefig(FIG / "umbral.png", dpi=200); plt.close(fig)

    # 3. F1 por temporada: modelo vs persistencia
    t = por_temp.pivot(index="temporada", columns="modelo", values="f1")
    t = t.loc[["Seca (dic-abr)", "Transición (may-jul)", "Lluviosa (ago-nov)"]]
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.bar(x - 0.2, t["Persistencia"], 0.4, color=gris, label="Persistencia")
    ax.bar(x + 0.2, t[elegido], 0.4, color=azul, label=elegido)
    for xi, val in zip(x + 0.2, t[elegido]):
        ax.text(xi, val + 0.01, f"{val:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, ["Seca\n(dic-abr)", "Transición\n(may-jul)", "Lluviosa\n(ago-nov)"], fontsize=7.5)
    ax.set_ylabel("F1 en prueba"); ax.set_ylim(0, 0.75); ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "f1_temporada.pdf"); fig.savefig(FIG / "f1_temporada.png", dpi=200); plt.close(fig)

    # 4. Importancia de variables por permutación (prueba, AUC)
    imp = importancia.sort_values("importancia")
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.barh([NOMBRES_VARIABLES[c] for c in imp["variable"]], imp["importancia"], xerr=imp["desv"], color=azul)
    ax.set_xlabel("Caída del AUC al permutar la variable", fontsize=7.5); ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "importancia.pdf"); fig.savefig(FIG / "importancia.png", dpi=200); plt.close(fig)


def descriptivas_y_estacionalidad():
    """Estadísticas de todos los datos limpios y figura de lluvia por mes (solo entrenamiento)."""
    from preparar_datos import construir_dataset
    todo = construir_dataset()
    vars_ = {"lluvia_mm": "Lluvia (mm)", "tmax": "Temp. máxima (°C)", "tmin": "Temp. mínima (°C)",
             "hr_max": "Humedad máx. (%)", "hr_min": "Humedad mín. (%)"}
    filas = []
    for c, nombre in vars_.items():
        s = todo[c]
        filas.append({"variable": nombre, "media": round(s.mean(), 1), "desv": round(s.std(), 1),
                      "min": round(s.min(), 1), "max": round(s.max(), 1),
                      "faltantes_pct": round(s.isna().mean() * 100, 1)})
    pd.DataFrame(filas).to_csv(EXP / "hito3_descriptivas.csv", index=False)

    ent = todo[todo["particion"] == "entrenamiento"]
    prob = ent.groupby("mes")["llueve_hoy"].mean() * 100
    FIG.mkdir(parents=True, exist_ok=True)
    colores = ["#a0aec0" if TEMPORADAS[m].startswith("Seca") else "#dd6b20" if TEMPORADAS[m].startswith("Trans")
               else "#2b6cb0" for m in prob.index]
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    ax.bar(prob.index, prob.values, color=colores)
    ax.set_xticks(range(1, 13), ["E", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_ylabel("% de días con lluvia"); ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#a0aec0", label="Seca"), Patch(color="#dd6b20", label="Transición"),
                       Patch(color="#2b6cb0", label="Lluviosa")], fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "lluvia_mes.pdf"); fig.savefig(FIG / "lluvia_mes.png", dpi=200); plt.close(fig)


def main(seleccion: dict | None = None) -> dict:
    descriptivas_y_estacionalidad()
    if seleccion is None:
        seleccion = json.loads((EXP / "hito3_ajuste.json").read_text(encoding="utf-8"))
        seleccion = {"elegido": seleccion["modelo_elegido"], "ajuste": seleccion["ajuste"]}
    elegido, ajuste = seleccion["elegido"], seleccion["ajuste"]

    df = M.cargar_datos()
    previo = df[df["particion"].isin(["entrenamiento", "validacion"])]
    prueba = df[df["particion"] == "prueba"].copy()
    X_prev, y_prev = previo[PREDICTORES], previo["llueve_manana"].astype(int)
    X_pru, y_pru = prueba[PREDICTORES], prueba["llueve_manana"].astype(int)

    resultados, finales = [], {}
    clase_mayor = int(y_prev.mode()[0])
    pred = np.full(len(prueba), clase_mayor)
    resultados.append(evaluar("Mayoritario (nunca llueve)", y_pru.to_numpy(), pred, pred.astype(float)))
    pred_pers = prueba["llueve_hoy"].astype(int).to_numpy()
    resultados.append(evaluar("Persistencia (igual que hoy)", y_pru.to_numpy(), pred_pers, pred_pers.astype(float)))

    for nombre, (estimador, _) in M.MODELOS.items():
        params = ajuste[nombre]["mejores_parametros"]
        modelo = clone(estimador).set_params(**params)
        umbral = M.umbral_fuera_de_muestra(modelo, X_prev, y_prev)
        modelo.fit(X_prev, y_prev)
        resultados.append(M.evaluar_con_umbral(nombre, modelo, X_pru, y_pru, umbral))
        finales[nombre] = (modelo, umbral)

    tabla = pd.DataFrame(resultados)
    f1_pers = tabla.set_index("modelo").loc["Persistencia (igual que hoy)", "f1_llueve"]
    f1_mod = tabla.set_index("modelo").loc[elegido, "f1_llueve"]
    exito = bool(f1_mod - f1_pers >= 0.10)

    # Curvas precisión-recall en prueba (recomendadas para clases desbalanceadas)
    from sklearn.metrics import precision_recall_curve, average_precision_score
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for (nombre, (m, u)), color in zip(finales.items(), ["#2b6cb0", "#dd6b20"]):
        pr_prob = m.predict_proba(X_pru)[:, 1]
        pr, rc, _ = precision_recall_curve(y_pru, pr_prob)
        ap = average_precision_score(y_pru, pr_prob)
        ax.plot(rc, pr, color=color, label=f"{nombre} (AP = {ap:.2f})")
        punto = (pr_prob >= u).astype(int)
        ax.scatter(recall_score(y_pru, punto), precision_score(y_pru, punto), color=color, s=25, zorder=3)
    ax.scatter(recall_score(y_pru, pred_pers), precision_score(y_pru, pred_pers), color="black", marker="s", s=25,
               label="Persistencia", zorder=3)
    ax.axhline(y_pru.mean(), color="#a0aec0", ls="--", lw=1)
    ax.text(0.62, y_pru.mean() + 0.02, f"Azar = {y_pru.mean():.2f}", fontsize=7, color="#718096")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precisión"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=7, frameon=False, loc="upper right"); ax.spines[["top", "right"]].set_visible(False)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(FIG / "precision_recall.pdf"); fig.savefig(FIG / "precision_recall.png", dpi=200)
    plt.close(fig)

    modelo, umbral = finales[elegido]
    prob = modelo.predict_proba(X_pru)[:, 1]
    pred = (prob >= umbral).astype(int)
    prueba["prob"], prueba["pred"], prueba["real"] = prob.round(3), pred, y_pru.to_numpy()
    prueba["temporada"] = prueba["mes"].map(TEMPORADAS)

    # Métricas por temporada (IA responsable: ¿a quién le falla más?)
    filas = []
    for temp, g in prueba.groupby("temporada"):
        filas.append({"temporada": temp, "modelo": elegido, **metricas(g["real"], g["pred"])})
        filas.append({"temporada": temp, "modelo": "Persistencia", **metricas(g["real"], g["llueve_hoy"].astype(int))})
    por_temp = pd.DataFrame(filas)

    # Análisis de errores
    errores = prueba[prueba["pred"] != prueba["real"]].copy()
    errores["tipo"] = errores.apply(tipo_de_error, axis=1)
    conteo = errores["tipo"].value_counts().sort_index()
    errores["confianza"] = np.where(errores["real"] == 1, umbral - errores["prob"], errores["prob"] - umbral)
    casos = (errores.sort_values("confianza", ascending=False).groupby("tipo").head(2)
             .sort_values(["tipo", "confianza"], ascending=[True, False]))
    cols = ["tipo", "temporada", "lluvia_mm", "tmax", "tmin", "hr_max", "hr_min", "prob", "real", "lluvia_manana_mm"]
    casos[cols].to_csv(EXP / "hito3_casos_error.csv", index_label="fecha")
    errores[cols].to_csv(EXP / "hito3_todos_los_errores.csv", index_label="fecha")

    imp = permutation_importance(modelo, X_pru, y_pru, scoring="roc_auc", n_repeats=20, random_state=M.SEMILLA)
    importancia = pd.DataFrame({"variable": PREDICTORES, "importancia": imp.importances_mean.round(4),
                                "desv": imp.importances_std.round(4)})

    tabla_val = pd.read_csv(EXP / "hito3_validacion.csv")
    figuras(tabla_val, tabla, prob, y_pru.to_numpy(), umbral, por_temp, importancia, elegido)

    MODELO_FINAL.parent.mkdir(exist_ok=True)
    joblib.dump({"modelo": modelo, "umbral": umbral, "predictores": PREDICTORES, "nombre": elegido,
                 "entrenado_con": "2010-2022", "f1_prueba": float(f1_mod)}, MODELO_FINAL)

    tabla.to_csv(EXP / "hito3_prueba.csv", index=False)
    por_temp.to_csv(EXP / "hito3_por_temporada.csv", index=False)
    importancia.to_csv(EXP / "hito3_importancia.csv", index=False)
    resumen = {
        "semilla": M.SEMILLA, "conjunto": "prueba 2023-2025 (evaluada una sola vez)", "dias_prueba": int(len(prueba)),
        "dias_por_anio": {int(k): int(v) for k, v in prueba.groupby(prueba.index.year).size().items()},
        "porcentaje_lluvia": round(float(y_pru.mean()) * 100, 1),
        "modelo_elegido": elegido, "umbral": umbral, "f1_modelo": float(f1_mod), "f1_persistencia": float(f1_pers),
        "mejora_f1": round(float(f1_mod - f1_pers), 3), "meta_mejora": 0.10, "meta_cumplida": exito,
        "errores_totales": int(len(errores)), "errores_por_tipo": {k: int(v) for k, v in conteo.items()},
    }
    (EXP / "hito3_prueba.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"PRUEBA 2023-2025 ({len(prueba)} días, {resumen['porcentaje_lluvia']} % con lluvia al día siguiente)")
    print(tabla[["modelo", "f1_llueve", "auc", "precision", "recall", "exactitud", "umbral"]].to_string(index=False))
    print(f"\nModelo elegido: {elegido} | mejora de F1 sobre persistencia: {resumen['mejora_f1']} "
          f"(meta 0,10) -> {'CUMPLIDA' if exito else 'NO CUMPLIDA'}")
    print("\nF1 por temporada:"); print(por_temp.to_string(index=False))
    print(f"\nErrores: {len(errores)}"); print(conteo.to_string())
    print(f"\nModelo final guardado en {MODELO_FINAL.relative_to(RAIZ)}; figuras en experiments/figuras/")
    return resumen


if __name__ == "__main__":
    main()
