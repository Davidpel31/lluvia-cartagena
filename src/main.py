"""Corre todo el experimento del proyecto en orden.

1. Limpieza de datos y líneas base en validación (Hito 2)
2. Ajuste de regresión logística y Random Forest, comparación en validación
3. Evaluación única en prueba, análisis de errores, métricas por temporada, figuras y modelo final

Uso:  python src/main.py
"""
import lineas_base
import modelos
import evaluar_prueba

if __name__ == "__main__":
    print("=" * 70 + "\n1. Líneas base (validación)\n" + "=" * 70)
    lineas_base.main()
    print("\n" + "=" * 70 + "\n2. Ajuste de modelos (validación)\n" + "=" * 70)
    seleccion = modelos.main()
    print("=" * 70 + "\n3. Evaluación final (prueba)\n" + "=" * 70)
    evaluar_prueba.main(seleccion)
