# Sistema Multiagente para el Seguimiento de Empleabilidad de Egresados

**Práctica 4 – Grupo 7** · Analítica de Datos · FIIS – Universidad Nacional de Ingeniería · Ciclo 2026-II
Docente: Dr. Ing. Hilario Aradiel Castañeda

**Integrantes:** Gabriel Andre Crisostomo Cahuas · Alessandro del Piero Curto Meneses · Luis Miguel Rubio Zeta

## 1. Descripción del proyecto

La Oficina de Seguimiento del Egresado necesita saber **qué tan rápido y en qué condiciones se insertan laboralmente los egresados** y **qué competencias piden las empresas que la facultad no está formando lo suficiente**. Este proyecto resuelve ese problema con un **sistema multiagente** construido con **AutoGen** (paquete `ag2`) y técnicas de **CAMEL**, siguiendo el ciclo de vida **CRISP-ML(Q)**.

A partir de una solicitud general, por ejemplo *"Quiero saber qué tan empleables son nuestros egresados y qué competencias deberíamos reforzar"*, los agentes:

1. convierten la solicitud en una tarea concreta y medible;
2. limpian y analizan la encuesta de egresados y los avisos laborales;
3. miden la brecha entre competencias demandadas y competencias declaradas;
4. entrenan y evalúan un modelo que predice el **empleo afín en los primeros 6 meses**;
5. validan cada resultado, recurren a conocimiento institucional cuando se atascan y
6. generan un informe final con conclusiones y recomendaciones.

### Arquitectura (7 agentes)

```
Usuario (UserProxyAgent)
   │  solicitud general
   ▼
TaskSpecifierAgent (AssistantAgent · CAMEL Task Specifier)
   │  tarea específica + plan de 4 subtareas
   ▼
GroupChatManager ── selección de turnos programada (estática + dinámica)
   │
   ▼
CoordinatorAgent (AI-User, CAMEL)  ⇄  DataAnalystAgent (AI-Assistant, CAMEL)
                                         │
                                         ▼
                                   ValidationAgent ──(2 rechazos seguidos)──► GroundingAgent
                                         │ aprobado                              │ conocimiento
                                         ▼                                       ▼ institucional
                                   CoordinatorAgent  ◄──────────────────  DataAnalystAgent
                                         │ <CAMEL_TASK_DONE>
                                         ▼
                                ReportGeneratorAgent ──► TERMINATE ──► Resultado final
```

| Agente | Clase AutoGen | Función |
|---|---|---|
| Usuario | `UserProxyAgent` | Inicia las conversaciones; con `--interactivo` un humano aprueba la tarea |
| TaskSpecifierAgent | `AssistantAgent` | Convierte la idea general en una tarea específica (CAMEL) |
| CoordinatorAgent | `ConversableAgent` | Da una instrucción a la vez (rol *AI-User* de CAMEL) y controla el flujo |
| DataAnalystAgent | `AssistantAgent` | Limpieza, EDA, métricas, modelos y gráficos con Python (rol *AI-Assistant*) |
| ValidationAgent | `ConversableAgent` | Verifica cálculos, detecta inconsistencias y pide correcciones |
| GroundingAgent | `ConversableAgent` | Recupera conocimiento institucional (RMV, normativa) para salir de bucles de error |
| ReportGeneratorAgent | `AssistantAgent` | Redacta conclusiones, recomendaciones y el reporte final |

### Cómo se cumple lo obligatorio

| Requisito | Dónde está en `main.py` |
|---|---|
| Conversable Agents, AssistantAgent, UserProxyAgent | `construir_agentes()` |
| Conversation Programming | funciones de respuesta registradas con `register_reply()` + `seleccionar_siguiente()` |
| Flujo multiagente | `GroupChat` + `GroupChatManager` en `main()` |
| Interacciones estáticas y dinámicas | `seleccionar_siguiente()`: orden fijo Coordinador→Analista→Validador; el siguiente turno cambia según el veredicto |
| Grounding Agent | `responder_grounding()` + `BASE_CONOCIMIENTO` |
| Role Playing | Coordinador (AI-User) ⇄ Analista (AI-Assistant), formato `Instrucción:` / `Solución:` |
| Inception Prompting | `PROMPT_TASK_SPECIFIER`, `PROMPT_COORDINADOR`, `PROMPT_ANALISTA` |
| Task Specifier Agent | `responder_especificador()` |
| Prevención de Role Flipping | `GuardiasCAMEL.revisar()` (elimina instrucciones emitidas por el asistente) |
| Prevención de bucles infinitos | hash de mensajes repetidos, detección de agradecimientos, `MAX_RONDAS=30`, `MAX_FALLAS_TOTALES=4` |
| Condiciones de finalización | `<CAMEL_TASK_DONE>` (fin del role playing) y `TERMINATE` (fin del GroupChat) |

## 2. Datos

Si no se entregan archivos, el programa **genera datos simulados** con semilla fija (42) y los guarda en `datos/`:

- `encuesta_egresados.csv`: 816 filas (800 egresados + 16 duplicados), Ing. Industrial e Ing. de Sistemas, cohortes 2020-2025. Incluye promedio, prácticas, inglés, certificaciones, competencias, situación laboral, meses hasta el empleo y sueldo.
- `ofertas_laborales.csv`: 1 500 avisos (junio 2025 – noviembre 2026) con carrera objetivo, puesto, sector, modalidad, experiencia, sueldo y competencias requeridas.

Los datos traen **problemas de calidad insertados a propósito** (duplicados, nulos, carreras mal escritas, sueldos con un cero de más y sueldos de jornada completa por debajo del mínimo legal) para que el sistema demuestre la detección y corrección de errores.
Para usar datos reales basta con pasar CSV con las mismas columnas (`--egresados` y `--ofertas`).

## 3. Fases trabajadas (CRISP-ML(Q))

| Fase | Qué hace el sistema | Aseguramiento de calidad (Q) |
|---|---|---|
| 1. Comprensión del negocio y de los datos | Task Specifier define el objetivo (empleo afín ≤ 6 meses, AUC ≥ 0.75) | Criterio de éxito medible |
| 2. Ingeniería de datos | Duplicados, normalización de carreras, imputación, corrección de sueldos, variables binarias por competencia | Validation Agent rechaza sueldos implausibles y < RMV |
| 3. **Modelado** | Regresión Logística, Random Forest y Gradient Boosting frente a una línea base (Dummy), en Pipelines con imputación y escalado; partición estratificada 75/25 y validación cruzada de 5 pliegues | Sin fuga de información: se excluyen sueldo, sector, meses hasta el empleo y el sexo |
| 4. **Evaluación** | AUC, accuracy, precisión, recall, F1, Brier, curvas ROC, matriz de confusión e importancia por permutación | Mejora mínima de 0.10 de AUC sobre la línea base, desviación entre pliegues ≤ 0.05, brecha CV–prueba ≤ 0.07 y auditoría de equidad por sexo (ratio ≥ 0.8) |
| 5. Despliegue | El pipeline se guarda en `salidas/modelo_empleabilidad.joblib` y se simula un perfil de egresado | Se comprueba que el archivo exista |
| 6. Monitoreo | PSI entre cohortes 2020-2023 y 2024-2025 y AUC por cohorte | Alerta si PSI > 0.25 |

### Resultados obtenidos (modo offline, semilla 42)

- Empleo general **77.1 %**; empleo afín en ≤ 6 meses **44.6 %** (Industrial 34.6 %, Sistemas 56.6 %).
- Mejor modelo por AUC de validación cruzada: **Regresión Logística** (AUC-CV 0.786 ± 0.040; AUC en prueba 0.754).
- Factores más influyentes: número de prácticas, nivel de inglés, promedio, número de competencias y Power BI.
- Mayor brecha de competencias: **Power BI** (+31 pp en Industrial, +23 pp en Sistemas) e **inglés avanzado**.
- Conversación: 22 mensajes, 2 correcciones pedidas por el Validation Agent, 1 intervención del Grounding Agent y prueba de guardas CAMEL con 3 de 3 casos detectados.
- Modo LLM probado con un servicio simulado que invertía roles a propósito: 8 inversiones neutralizadas, 3 instrucciones reemplazadas por la plantilla y las mismas cifras que el modo offline.

## 4. Instrucciones de ejecución paso a paso

1. **Instalar Python 3.11 o superior** y abrir una terminal en la carpeta del proyecto.
2. **(Opcional) Crear un entorno virtual**
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Linux / macOS
   ```
3. **Instalar dependencias**
   ```bash
   pip install -r requirements.txt
   ```
**Alternativa: Jupyter Notebook.** `PC4_Grupo7_SMA_Empleabilidad.ipynb` contiene el mismo código dividido por secciones, con explicaciones y las salidas ya ejecutadas (conversación entre agentes, tablas y figuras). Ábrelo en Jupyter, VS Code o Google Colab y usa *Run All*; en Colab, quita el `#` de la celda de instalación.

4. **Ejecutar sin LLM** (funciona sin internet ni API key):
   ```bash
   python main.py --modo offline
   ```
5. **(Opcional) Ejecutar con un LLM.** Todos los agentes salvo el Usuario usan el modelo: el especificador redacta la tarea, el coordinador las instrucciones (si invierten los roles o rompen el formato, las guardas CAMEL las reemplazan por una plantilla), el analista interpreta, el validador sugiere correcciones, el anclaje explica la regla y el generador redacta la síntesis. Los veredictos, los turnos y todas las cifras siguen siendo de Python.
   ```bash
   # Windows (PowerShell)
   $env:OPENAI_API_KEY="sk-..."
   $env:OPENAI_MODEL="gpt-4o-mini"
   python main.py --modo llm
   ```
   Para Groq, Ollama u otro proveedor compatible, define también `OPENAI_BASE_URL` (por ejemplo `https://api.groq.com/openai/v1` o `http://localhost:11434/v1`).
6. **(Opcional) Otras opciones**
   ```bash
   python main.py --interactivo                       # un humano aprueba la tarea especificada
   python main.py --solicitud "¿Qué carrera se inserta más rápido?"
   python main.py --egresados mis_egresados.csv --ofertas mis_ofertas.csv
   ```
7. **Revisar las salidas** en la carpeta `salidas/`:
   - `reporte_final.md`: informe del ReportGeneratorAgent
   - `conversacion.md` / `conversacion.json`: diálogo completo entre agentes
   - `metricas.json`: todas las métricas, eventos de las guardas y secuencia de turnos
   - `modelo_empleabilidad.joblib`: modelo desplegado
   - `figuras/`: 7 gráficos (inserción, tiempos, brecha, sueldos, ROC, importancia, matriz de confusión)

## 5. Estructura

```
pc4_grupo7/
├── main.py              # todo el sistema (único archivo de código)
├── PC4_Grupo7_SMA_Empleabilidad.ipynb  # mismo sistema en Jupyter, con salidas
├── README.md
├── requirements.txt
├── datos/               # se crea al ejecutar
└── salidas/             # se crea al ejecutar
```

## 6. Referencias principales

- Q. Wu *et al.*, "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation", arXiv:2308.08155, 2023.
- G. Li *et al.*, "CAMEL: Communicative Agents for 'Mind' Exploration of Large Language Model Society", NeurIPS 2023.
- S. Studer *et al.*, "Towards CRISP-ML(Q): A Machine Learning Process Model with Quality Assurance Methodology", *Mach. Learn. Knowl. Extr.*, vol. 3, no. 2, 2021.
