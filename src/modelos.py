"""Hito 3, paso 1: ajusta regresión logística y Random Forest y los compara en VALIDACIÓN (2021-2022).

- Hiperparámetros: búsqueda en rejilla con validación temporal (TimeSeriesSplit, 5 cortes) sobre 2010-2020,
  optimizando AUC (métrica secundaria declarada, no depende del umbral).
- Umbral de decisión: el que maximiza F1 en las predicciones fuera de muestra de esos mismos cortes temporales.
  No se mira validación ni prueba para escogerlo.
- El modelo final se escoge por F1 en validación. El conjunto de prueba NO se usa aquí.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lineas_base import PREDICTORES, agregar_mes_ciclico, evaluar
from preparar_datos import construir_dataset

SEMILLA = 42
SEMILLAS_RF = [0, 1, 2, 3, 4]
RAIZ = Path(__file__).resolve().parents[1]
EXP = RAIZ / "experiments"
CV = TimeSeriesSplit(n_splits=5)
UMBRALES = np.round(np.arange(0.05, 0.61, 0.01), 2)

MODELOS = {
    "Regresión logística": (
        Pipeline([("escala", StandardScaler()), ("modelo", LogisticRegression(max_iter=2000, random_state=SEMILLA))]),
        {"modelo__C": [0.01, 0.1, 1, 10], "modelo__class_weight": [None, "balanced"]},
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEMILLA),
        {
            "max_depth": [4, 6, 8, None],
            "min_samples_leaf": [5, 20, 50],
            "max_features": ["sqrt", 0.5],
            "class_weight": [None, "balanced_subsample"],
        },
    ),
}


def cargar_datos() -> pd.DataFrame:
    df = agregar_mes_ciclico(construir_dataset())
    df["lluvia_manana_mm"] = df["lluvia_mm"].shift(-1)
    return df.dropna(subset=PREDICTORES + ["llueve_manana"])


def umbral_fuera_de_muestra(estimador, X: pd.DataFrame, y: pd.Series) -> float:
    """Elige el umbral que maximiza F1 usando predicciones de cortes temporales que el modelo no vio."""
    probs, reales = [], []
    for idx_ent, idx_val in CV.split(X):
        m = clone(estimador).fit(X.iloc[idx_ent], y.iloc[idx_ent])
        probs.append(m.predict_proba(X.iloc[idx_val])[:, 1])
        reales.append(y.iloc[idx_val].to_numpy())
    p, r = np.concatenate(probs), np.concatenate(reales)
    f1s = [f1_score(r, (p >= u).astype(int), zero_division=0) for u in UMBRALES]
    return float(UMBRALES[int(np.argmax(f1s))])


def evaluar_con_umbral(nombre, modelo, X, y, umbral) -> dict:
    prob = modelo.predict_proba(X)[:, 1]
    res = evaluar(nombre, y.to_numpy(), (prob >= umbral).astype(int), prob)
    res["umbral"] = umbral
    return res


def main() -> dict:
    np.random.seed(SEMILLA)
    df = cargar_datos()
    ent = df[df["particion"] == "entrenamiento"]
    val = df[df["particion"] == "validacion"]
    X_ent, y_ent = ent[PREDICTORES], ent["llueve_manana"].astype(int)
    X_val, y_val = val[PREDICTORES], val["llueve_manana"].astype(int)

    resultados = []
    clase_mayor = int(y_ent.mode()[0])
    pred = np.full(len(val), clase_mayor)
    resultados.append(evaluar("Mayoritario (nunca llueve)", y_val.to_numpy(), pred, pred.astype(float)))
    pred = val["llueve_hoy"].astype(int).to_numpy()
    resultados.append(evaluar("Persistencia (igual que hoy)", y_val.to_numpy(), pred, pred.astype(float)))

    ajuste = {}
    for nombre, (estimador, rejilla) in MODELOS.items():
        busqueda = GridSearchCV(estimador, rejilla, cv=CV, scoring="roc_auc", n_jobs=-1, refit=True)
        busqueda.fit(X_ent, y_ent)
        mejor = busqueda.best_estimator_
        i = busqueda.best_index_
        umbral = umbral_fuera_de_muestra(mejor, X_ent, y_ent)
        resultados.append(evaluar_con_umbral(nombre, mejor, X_val, y_val, umbral))
        ajuste[nombre] = {
            "mejores_parametros": {k: v for k, v in busqueda.best_params_.items()},
            "auc_cv_media": round(float(busqueda.cv_results_["mean_test_score"][i]), 3),
            "auc_cv_desv": round(float(busqueda.cv_results_["std_test_score"][i]), 3),
            "combinaciones_probadas": int(len(busqueda.cv_results_["params"])),
            "umbral": umbral,
        }
        print(f"{nombre}: {busqueda.best_params_} | AUC CV {ajuste[nombre]['auc_cv_media']} "
              f"± {ajuste[nombre]['auc_cv_desv']} | umbral {umbral}")

    # Varias corridas del Random Forest (cambia solo la semilla) para ver qué tan estable es
    rf_params = ajuste["Random Forest"]["mejores_parametros"]
    f1s, aucs = [], []
    for s in SEMILLAS_RF:
        rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=s, **rf_params).fit(X_ent, y_ent)
        r = evaluar_con_umbral("rf", rf, X_val, y_val, ajuste["Random Forest"]["umbral"])
        f1s.append(r["f1_llueve"]); aucs.append(r["auc"])
    ajuste["Random Forest"]["semillas"] = {
        "semillas": SEMILLAS_RF, "f1_media": round(float(np.mean(f1s)), 3), "f1_desv": round(float(np.std(f1s)), 3),
        "auc_media": round(float(np.mean(aucs)), 3), "auc_desv": round(float(np.std(aucs)), 3),
    }

    tabla = pd.DataFrame(resultados)
    candidatos = tabla[tabla["modelo"].isin(MODELOS.keys())].sort_values(["f1_llueve", "auc"], ascending=False)
    elegido = candidatos.iloc[0]["modelo"]

    EXP.mkdir(exist_ok=True)
    tabla.to_csv(EXP / "hito3_validacion.csv", index=False)
    meta = {"semilla": SEMILLA, "conjunto": "validacion 2021-2022", "dias_entrenamiento": int(len(ent)),
            "dias_validacion": int(len(val)), "predictores": PREDICTORES, "ajuste": ajuste,
            "modelo_elegido": elegido, "criterio": "mayor F1 en validación (desempate por AUC)"}
    (EXP / "hito3_ajuste.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nVALIDACIÓN 2021-2022")
    print(tabla[["modelo", "f1_llueve", "auc", "precision", "recall", "exactitud"]].to_string(index=False))
    s = ajuste["Random Forest"]["semillas"]
    print(f"Random Forest con 5 semillas: F1 {s['f1_media']} ± {s['f1_desv']} | AUC {s['auc_media']} ± {s['auc_desv']}")
    print(f"Modelo elegido: {elegido}\n")
    return {"elegido": elegido, "ajuste": ajuste}


if __name__ == "__main__":
    main()
