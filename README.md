# ¿Lloverá mañana en Cartagena?

Proyecto final de Inteligencia Artificial (UTB). Ruta C, aprendizaje automático supervisado.

Con las mediciones de hoy en la estación del Aeropuerto Rafael Núñez (IDEAM), el sistema estima la probabilidad de que mañana llueva (≥ 1 mm) en Cartagena. Compara una **regresión logística** y un **Random Forest** contra dos líneas base: **mayoritario** («nunca llueve») y **persistencia** («mañana será igual que hoy»).

**Integrantes:** David Peláez Mejía (T00079273) · Jose Alejandro Pereira (T00079768)

## Resultado principal

En la prueba final (2023–2025, evaluada una sola vez), el modelo elegido en validación, la **regresión logística**, logra **F1 = 0,478** frente a **0,365** de la persistencia. La mejora (+0,113) supera la meta declarada en el Hito 1 (+0,10).

| Modelo | F1 validación | F1 prueba | AUC prueba |
| --- | --- | --- | --- |
| Mayoritario | 0,000 | 0,000 | 0,500 |
| Persistencia | 0,394 | 0,365 | 0,606 |
| **Regresión logística (elegido)** | **0,436** | **0,478** | **0,772** |
| Random Forest | 0,408 | 0,515 | 0,784 |

## Cómo ejecutarlo

Requiere Python 3.10 a 3.13.

```bash
git clone https://github.com/Davidpel31/lluvia-cartagena.git
cd lluvia-cartagena
pip install -r requirements.txt
python src/main.py
```

`python src/main.py` corre todo el experimento (unos 2 minutos): limpieza, líneas base, ajuste de modelos, evaluación final, análisis de errores, figuras y modelo final. Los resultados quedan en `experiments/` y el modelo en `models/modelo_final.joblib`.

**Prototipo** (el modelo ya viene entrenado en el repo):

```bash
streamlit run app.py
```

Se ingresan las mediciones de hoy y la app muestra la probabilidad de lluvia de mañana. El umbral de decisión se puede mover para ver su efecto.

## Datos

| | |
| --- | --- |
| Fuente | IDEAM, sistema DHIME (dhime.ideam.gov.co/atencionciudadano) |
| Estación | 14015080, Aeropuerto Rafael Núñez, Cartagena (Bolívar) |
| Período | 01/01/2010 – 31/12/2025, diario (5.844 días; 5.254 con todas las variables) |
| Variables | Precipitación diaria (mm), temperatura máxima y mínima (°C), humedad relativa calculada máxima y mínima (%) |
| Condiciones de uso | Uso bajo responsabilidad del usuario; prohibida la comercialización. Proyecto académico sin fines comerciales. Capturas en `docs/evidencia/`. |
| Nivel de aprobación | Mezcla de datos «Definitivo» y «Preliminar»; se declara como limitación. |

**Partición temporal** (no aleatoria, para evitar fuga de datos): entrenamiento 2010–2020, validación 2021–2022, prueba 2023–2025. La humedad de 2025 solo llega hasta febrero, así que la prueba tiene 793 días útiles.

**Descartados:** el viento (la única serie diaria de DHIME termina en febrero de 2020) y variables derivadas como lluvia acumulada de 3 días o rango térmico (no mejoraron el AUC en validación cruzada).

## Método

1. `src/preparar_datos.py`: limpia los CSV de DHIME y crea la etiqueta `llueve_manana`.
2. `src/lineas_base.py`: mayoritario y persistencia (Hito 2).
3. `src/modelos.py`: búsqueda de hiperparámetros con `TimeSeriesSplit` (5 cortes) sobre 2010–2020, optimizando AUC; el umbral de decisión se elige maximizando F1 con predicciones fuera de muestra de esos cortes. El Random Forest se repite con 5 semillas. El modelo final se elige por F1 en validación.
4. `src/evaluar_prueba.py`: reentrena con 2010–2022, evalúa una sola vez en prueba, analiza errores y métricas por temporada, genera las figuras y guarda el modelo.
5. `app.py`: prototipo en Streamlit.

## Estructura

```
app.py             prototipo en Streamlit
data/raw/          CSV originales de DHIME
data/processed/    dataset diario generado por los scripts (no se sube)
src/               preparar_datos.py, lineas_base.py, modelos.py, evaluar_prueba.py, main.py
models/            modelo final entrenado
notebooks/         exploración de los datos
experiments/       resultados (CSV y JSON), casos de error y figuras, con la semilla usada (42)
docs/              bitácora humano-IA, evidencia de la licencia e informe
```

## Uso de IA

Todo uso de asistentes de IA está registrado en `docs/bitacora_ia.md`.
