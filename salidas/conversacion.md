### 1. Usuario

Quiero saber qué tan empleables son nuestros egresados y qué competencias deberíamos reforzar.

### 2. TaskSpecifierAgent

Tarea especificada: analizar la inserción laboral de los egresados de Ing. Industrial e Ing. de Sistemas (cohortes 2020-2025) midiendo (a) la tasa de empleo general y la de empleo afín en los primeros 6 meses, (b) el tiempo de inserción y el sueldo de entrada, (c) la brecha entre competencias que piden los avisos laborales y las que declaran los egresados, y (d) un modelo predictivo de empleo afín (AUC ≥ 0.75) que identifique los factores modificables por la facultad. Entregable: informe con recomendaciones curriculares priorizadas.

Plan de subtareas (CRISP-ML(Q)):
  1. Preparar los datos (duplicados, nulos, carreras, sueldos) y describir la inserción laboral por carrera.
  2. Medir la brecha entre competencias demandadas en avisos y competencias declaradas por egresados.
  3. Entrenar y comparar modelos que predigan el empleo afín en 6 meses, sin fuga de información.
  4. Evaluar el mejor modelo (importancia, equidad), desplegarlo y definir el monitoreo de deriva.

### 3. Usuario

Tarea especificada para el equipo:
Tarea especificada: analizar la inserción laboral de los egresados de Ing. Industrial e Ing. de Sistemas (cohortes 2020-2025) midiendo (a) la tasa de empleo general y la de empleo afín en los primeros 6 meses, (b) el tiempo de inserción y el sueldo de entrada, (c) la brecha entre competencias que piden los avisos laborales y las que declaran los egresados, y (d) un modelo predictivo de empleo afín (AUC ≥ 0.75) que identifique los factores modificables por la facultad. Entregable: informe con recomendaciones curriculares priorizadas.

Plan de subtareas (CRISP-ML(Q)):
  1. Preparar los datos (duplicados, nulos, carreras, sueldos) y describir la inserción laboral por carrera.
  2. Medir la brecha entre competencias demandadas en avisos y competencias declaradas por egresados.
  3. Entrenar y comparar modelos que predigan el empleo afín en 6 meses, sin fuga de información.
  4. Evaluar el mejor modelo (importancia, equidad), desplegarlo y definir el monitoreo de deriva.

### 4. CoordinatorAgent

Instrucción: Preparar los datos (duplicados, nulos, carreras, sueldos) y describir la inserción laboral por carrera.
Entrada: encuesta_egresados.csv | CRISP-ML(Q) fases 1-2

### 5. DataAnalystAgent

Solución: Limpieza -> duplicados eliminados: 16; carreras normalizadas: 24; nulos imputados: nivel_ingles=25 (moda), promedio=16 (mediana por carrera). N = 800 egresados y 1500 avisos. Empleo general = 77.1%; empleo afín ≤ 6 meses = 44.6%. Ingeniería Industrial: afín 34.6%, mediana 5 meses, sueldo mediano S/ 3,365 | Ingeniería de Sistemas: afín 56.6%, mediana 5 meses, sueldo mediano S/ 3,950
Siguiente solicitud.

### 6. ValidationAgent

VALIDACIÓN RECHAZADA. Inconsistencias:
- Hay 8 sueldos > S/ 20,000 (máx. S/ 41,400), implausibles para egresados recientes: posible error de digitación.
Solicito corrección.

### 7. DataAnalystAgent

Solución: Limpieza -> duplicados eliminados: 16; carreras normalizadas: 24; nulos imputados: nivel_ingles=25 (moda), promedio=16 (mediana por carrera); sueldos con un cero de más corregidos (/10): 8. N = 800 egresados y 1500 avisos. Empleo general = 77.1%; empleo afín ≤ 6 meses = 44.6%. Ingeniería Industrial: afín 34.6%, mediana 5 meses, sueldo mediano S/ 3,340 | Ingeniería de Sistemas: afín 56.6%, mediana 5 meses, sueldo mediano S/ 3,940
Siguiente solicitud.

### 8. ValidationAgent

VALIDACIÓN RECHAZADA. Inconsistencias:
- Hay 11 sueldos de jornada completa < S/ 1,500 (mín. S/ 600). Podrían violar el mínimo legal, pero no dispongo del umbral oficial vigente.
Solicito corrección.

### 9. GroundingAgent

Conocimiento de anclaje recuperado para salir del bucle de error:
- [Remuneración Mínima Vital (RMV)] La RMV del régimen privado en Perú es S/ 1,230 desde el 1-10-2026 (D.S. N.° 015-2026-TR); un segundo tramo la llevará a S/ 1,300 en 2027. Un sueldo de jornada completa por debajo de la RMV no es legalmente válido: debe tratarse como error de registro (no como dato real). Para jornada parcial se admite un monto proporcional. (Fuente: D.S. N.° 015-2026-TR, El Peruano, 28-09-2026)

### 10. DataAnalystAgent

Solución: Limpieza -> duplicados eliminados: 16; carreras normalizadas: 24; nulos imputados: nivel_ingles=25 (moda), promedio=16 (mediana por carrera); sueldos con un cero de más corregidos (/10): 8; sueldos de jornada completa < RMV (S/ 1,230) marcados como no válidos: 11. N = 800 egresados y 1500 avisos. Empleo general = 77.1%; empleo afín ≤ 6 meses = 44.6%. Ingeniería Industrial: afín 34.6%, mediana 5 meses, sueldo mediano S/ 3,360 | Ingeniería de Sistemas: afín 56.6%, mediana 5 meses, sueldo mediano S/ 3,950
Siguiente solicitud.

### 11. ValidationAgent

VALIDACIÓN APROBADA (subtarea 1/4): cálculos coherentes.

### 12. CoordinatorAgent

Instrucción: Medir la brecha entre competencias demandadas en avisos y competencias declaradas por egresados.
Entrada: ofertas_laborales.csv + egresados limpios | fase 2 (EDA orientado al negocio)

### 13. DataAnalystAgent

Solución: Mayores brechas (demanda - oferta): Ingeniería Industrial (836 avisos): Power BI +31 pp, Inglés avanzado +20 pp, SQL +17 pp, Python +16 pp | Ingeniería de Sistemas (973 avisos): Power BI +23 pp, Inglés avanzado +23 pp, Cloud (AWS/Azure) +16 pp, Excel avanzado +13 pp
Siguiente solicitud.

### 14. ValidationAgent

VALIDACIÓN APROBADA (subtarea 2/4): cálculos coherentes.

### 15. CoordinatorAgent

Instrucción: Entrenar y comparar modelos que predigan el empleo afín en 6 meses, sin fuga de información.
Entrada: variables académicas, prácticas, inglés, certificaciones y competencias | fase 3

### 16. DataAnalystAgent

Solución: Entrenamiento 600 / prueba 200, prevalencia 44.6%. Línea base (Dummy): AUC-CV 0.500±0.000, AUC prueba 0.500, F1 0.000; Regresión Logística: AUC-CV 0.786±0.040, AUC prueba 0.754, F1 0.613; Random Forest: AUC-CV 0.766±0.054, AUC prueba 0.767, F1 0.639; Gradient Boosting: AUC-CV 0.762±0.062, AUC prueba 0.757, F1 0.655. Mejor modelo por AUC-CV: Regresión Logística.
Siguiente solicitud.

### 17. ValidationAgent

VALIDACIÓN APROBADA (subtarea 3/4): cálculos coherentes.

### 18. CoordinatorAgent

Instrucción: Evaluar el mejor modelo (importancia, equidad), desplegarlo y definir el monitoreo de deriva.
Entrada: modelo seleccionado + cohortes 2020-2023 vs 2024-2025 | fases 4-6

### 19. DataAnalystAgent

Solución: Variables más influyentes: n_practicas (0.080), ingles_ord (0.038), promedio_ponderado (0.021), n_competencias (0.020), Power BI (0.020). Ratio de paridad por sexo = 0.9206. Modelo desplegado en salidas/modelo_empleabilidad.joblib. Simulación: perfil de Sistemas con SQL+Python pasa de 78.0% a 91.3% de prob. de empleo afín al añadir Power BI. PSI entre cohortes: {'promedio_ponderado': 0.0353, 'n_practicas': 0.0197, 'ingles_ord': 0.0276, 'n_certificaciones': 0.0548, 'n_competencias': 0.0546}.
Siguiente solicitud.

### 20. ValidationAgent

VALIDACIÓN APROBADA (subtarea 4/4): cálculos coherentes.

### 21. CoordinatorAgent

<CAMEL_TASK_DONE>

### 22. ReportGeneratorAgent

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

TERMINATE

