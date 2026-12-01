# Informe final - Seguimiento de Empleabilidad de Egresados (Grupo 7)
_Generado por ReportGeneratorAgent el 30/11/2026 23:33_

## Tarea especificada
Tarea especificada: analizar la inserción laboral de los egresados de Ing. Industrial e Ing. de Sistemas (cohortes 2020-2025) midiendo (a) la tasa de empleo general y la de empleo afín en los primeros 6 meses, (b) el tiempo de inserción y el sueldo de entrada, (c) la brecha entre competencias que piden los avisos laborales y las que declaran los egresados, y (d) un modelo predictivo de empleo afín (AUC ≥ 0.75) que identifique los factores modificables por la facultad. Entregable: informe con recomendaciones curriculares priorizadas.

## Resultados clave
- Egresados analizados: 800; avisos laborales: 1500.
- Empleo general: 77.1%; empleo afín en ≤ 6 meses: 44.6%.
- Ingeniería Industrial: empleo afín 34.6%, mediana de inserción 5 meses, sueldo mediano S/ 3,360.
- Ingeniería de Sistemas: empleo afín 56.6%, mediana de inserción 5 meses, sueldo mediano S/ 3,950.
- Mejor modelo: Regresión Logística (AUC-CV 0.786, AUC prueba 0.754, F1 0.613).
- Factores más influyentes: n_practicas, ingles_ord, promedio_ponderado, n_competencias, Power BI.
- Equidad (ratio de paridad por sexo): 0.9206; PSI máximo entre cohortes: 0.055.

## Conclusiones
1. La inserción afín temprana (44.6%) es menor que el empleo general (77.1%): parte de los egresados trabaja fuera de su perfil.
2. Los factores con mayor peso en el modelo son el número de prácticas, el nivel de inglés, el promedio ponderado, el número de competencias, Power BI; todos, salvo el promedio, son modificables por la facultad mediante prácticas, idiomas y formación en herramientas.
3. Las brechas más grandes entre demanda y oferta están en herramientas de análisis de datos y nube.

## Recomendaciones
- Ingeniería Industrial: reforzar Power BI (brecha 31 pp), Inglés avanzado (brecha 20 pp), SQL (brecha 17 pp).
- Ingeniería de Sistemas: reforzar Power BI (brecha 23 pp), Inglés avanzado (brecha 23 pp), Cloud (AWS/Azure) (brecha 16 pp).
- Convenios de prácticas desde el 7.° ciclo y meta de al menos 2 prácticas por egresado.
- Certificación de inglés intermedio/avanzado como requisito de egreso progresivo.
- Reentrenar el modelo cada año con la nueva cohorte y vigilar PSI > 0.2.

## Figuras
- fig1_insercion_por_carrera.png
- fig2_meses_hasta_empleo.png
- fig4_salario_por_ingles.png
- fig3_brecha_competencias.png
- fig5_curvas_roc.png
- fig7_matriz_confusion.png
- fig6_importancia_permutacion.png