# Test 08 — Diagnóstico de fugas y baseline

Datos originales del docente, sintéticos. No se realizó una simulación ni se entrenó un modelo. El código original se conserva únicamente para auditoría. La solución usa una semilla fija (7) y GroupShuffleSplit: el 20% de grupos se redondea hacia arriba (3 de 12).

## Reproducir
Python 3.13.5; instalar dependencias: `python -m pip install -r requirements.txt`.
Ejecutar desde la carpeta: `python pipeline_corregido.py` (sin opción -O, para mantener las aserciones). Se regeneran seis archivos en `salidas/`: control.txt, particiones.csv, escalador.csv, baseline_test.csv, error_por_viga.csv y validacion_grupos.csv. Comparar los resultados con los incluidos. `pipeline_para_auditar.py` es el original, no el procedimiento válido.

## Compilar informe
Requiere TeX Live con pdfLaTeX y BibTeX. Ejecutar `pdflatex informe.tex`, `bibtex informe`, `pdflatex informe.tex` dos veces. Para compilar, copiar las dos imágenes institucionales originales (`fondo_usach.png` y `logo_departamento.png`) desde el ZIP de entrega a la raíz de este repositorio. El ZIP también incluye las fuentes completas y el bundle Git original. Esta publicación por API tiene un hash distinto del commit original de fuentes y resultados, que se conserva en commit.tex. Ver TRAZABILIDAD.txt.

## Uso de IA
Asistencia de ChatGPT para el diagnóstico, programación, ejecución de controles y redacción/maquetación. Los resultados numéricos proceden del script ejecutado sobre el CSV entregado. Antes de entregar, el estudiante debe reproducir los controles y revisar el texto; no se declara revisión humana que no haya ocurrido.

## Material docente U4L2
Se incorporan los casos A–D de la presentación y notebook (demostración distinta del CSV oficial de 60 filas). Se conserva la semilla original 7; se verifican tres pliegues de GroupKFold exclusivamente en train, con un escalador por pliegue. No se entrena ningún modelo. Se añade RMSE, MAE por viga y máximo absoluto en mm. El cuestionario Moodle no forma parte del ZIP docente.
