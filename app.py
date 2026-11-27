"""Prototipo: ¿Lloverá mañana en Cartagena?

Se ingresan las mediciones de hoy de la estación del Aeropuerto Rafael Núñez y el modelo final
(entrenado con 2010-2022) da la probabilidad de que mañana llueva (≥ 1 mm).

Uso:  streamlit run app.py
"""
import datetime as dt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

RUTA_MODELO = Path(__file__).resolve().parent / "models" / "modelo_final.joblib"
TEMPORADA = {12: "seca", 1: "seca", 2: "seca", 3: "seca", 4: "seca", 5: "de transición", 6: "de transición",
             7: "de transición", 8: "lluviosa", 9: "lluviosa", 10: "lluviosa", 11: "lluviosa"}

st.set_page_config(page_title="¿Lloverá mañana en Cartagena?", page_icon="🌧️", layout="centered")


@st.cache_resource
def cargar_modelo():
    return joblib.load(RUTA_MODELO)


st.title("🌧️ ¿Lloverá mañana en Cartagena?")
st.caption("Proyecto final de Inteligencia Artificial, UTB · Datos: IDEAM (DHIME), estación 14015080, "
           "Aeropuerto Rafael Núñez")

if not RUTA_MODELO.exists():
    st.error("No se encontró el modelo. Ejecuta primero `python src/main.py`.")
    st.stop()

paquete = cargar_modelo()
modelo, umbral_modelo, predictores = paquete["modelo"], paquete["umbral"], paquete["predictores"]

with st.sidebar:
    st.header("Sobre el modelo")
    st.write(f"**Modelo:** {paquete['nombre']}")
    st.write(f"**Entrenado con:** {paquete['entrenado_con']}")
    st.write(f"**F1 en prueba (2023-2025):** {paquete['f1_prueba']:.3f}")
    st.write(f"**Umbral elegido:** {umbral_modelo:.2f}")
    st.info("Es un ejercicio académico. No reemplaza los pronósticos oficiales del IDEAM ni sirve para "
            "decisiones de emergencia.")

st.subheader("1. Mediciones de hoy")
fecha = st.date_input("Fecha de hoy", value=dt.date.today(), format="DD/MM/YYYY")
c1, c2 = st.columns(2)
with c1:
    lluvia = st.number_input("Lluvia de hoy (mm)", min_value=0.0, max_value=300.0, value=0.0, step=0.5)
    tmax = st.number_input("Temperatura máxima (°C)", min_value=20.0, max_value=40.0, value=32.0, step=0.1)
    tmin = st.number_input("Temperatura mínima (°C)", min_value=18.0, max_value=32.0, value=25.5, step=0.1)
with c2:
    hr_max = st.number_input("Humedad relativa máxima (%)", min_value=30.0, max_value=100.0, value=90.0, step=1.0)
    hr_min = st.number_input("Humedad relativa mínima (%)", min_value=20.0, max_value=100.0, value=65.0, step=1.0)

st.subheader("2. Umbral de decisión")
umbral = st.slider("El modelo dice «llueve» si la probabilidad supera este valor", min_value=0.05,
                   max_value=0.70, value=float(umbral_modelo), step=0.01,
                   help="Bajarlo detecta más lluvias pero da más falsas alarmas; subirlo hace lo contrario.")

errores = []
if tmin > tmax:
    errores.append("La temperatura mínima no puede ser mayor que la máxima.")
if hr_min > hr_max:
    errores.append("La humedad mínima no puede ser mayor que la máxima.")
if errores:
    for e in errores:
        st.error(e)
    st.stop()

mes = fecha.month
entrada = pd.DataFrame([{
    "lluvia_mm": lluvia, "llueve_hoy": float(lluvia >= 1.0), "tmax": tmax, "tmin": tmin,
    "hr_max": hr_max, "hr_min": hr_min,
    "mes_sin": np.sin(2 * np.pi * mes / 12), "mes_cos": np.cos(2 * np.pi * mes / 12),
}])[predictores]
prob = float(modelo.predict_proba(entrada)[0, 1])
llueve = prob >= umbral

st.subheader("3. Resultado")
manana = fecha + dt.timedelta(days=1)
c1, c2 = st.columns(2)
c1.metric(f"Probabilidad de lluvia el {manana:%d/%m/%Y}", f"{prob:.0%}")
c2.metric("Decisión del modelo", "Sí llueve" if llueve else "No llueve",
          delta=f"umbral {umbral:.2f}", delta_color="off")
st.progress(min(prob, 1.0))

if llueve:
    st.warning("🌧️ El modelo espera lluvia mañana (1 mm o más).")
else:
    st.success("☀️ El modelo no espera lluvia mañana.")

st.caption(
    f"Estamos en temporada {TEMPORADA[mes]}. El modelo se apoya sobre todo en la época del año y en si llovió hoy; "
    "le cuesta anticipar aguaceros que llegan sin aviso o lluvias atípicas en temporada seca. "
    "En la prueba 2023-2025 detectó cerca de 3 de cada 4 días de lluvia, pero 2 de cada 3 alertas fueron falsas alarmas."
)
