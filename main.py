# -*- coding: utf-8 -*-
"""
===============================================================================
 PRÁCTICA 4 - SISTEMAS MULTIAGENTE PARA EL ENTORNO UNIVERSITARIO
 Grupo 7: Sistema Multiagente para el Seguimiento de Empleabilidad de Egresados
 Curso: Analítica de Datos  |  Docente: Dr. Ing. Hilario Aradiel Castañeda
 FIIS - Universidad Nacional de Ingeniería  |  Ciclo 2026-II
===============================================================================

¿Qué hace este programa?
    Implementa un sistema de 7 agentes (6 agentes de la arquitectura obligatoria
    + el agente Usuario) que, a partir de una solicitud general de la Oficina de
    Seguimiento del Egresado, analiza la inserción laboral de los egresados y
    recomienda las competencias que más demanda el mercado.

Marcos utilizados
    * AutoGen (paquete ag2, API clásica "autogen"):
        - Conversable Agents (ConversableAgent), AssistantAgent, UserProxyAgent
        - Conversation Programming (respuestas registradas + flujo programado)
        - Flujo multiagente con GroupChat + GroupChatManager
        - Interacciones estáticas (orden fijo) y dinámicas (el siguiente agente
          depende del contenido del último mensaje)
        - Grounding Agent que corta bucles de error
    * CAMEL (técnicas implementadas sobre agentes AutoGen):
        - Task Specifier Agent, Role Playing (AI-User = Coordinador,
          AI-Assistant = Analista de Datos), Inception Prompting,
          prevención de Role Flipping y de bucles infinitos,
          condición de finalización con el token <CAMEL_TASK_DONE>.
    * CRISP-ML(Q): las 6 fases del ciclo de vida de ML con aseguramiento de
      calidad (ver función `ejecutar_subtarea` y README.md).

Modos de ejecución
    * offline (por defecto si no hay API key): los agentes responden con
      funciones Python registradas en AutoGen (Conversation Programming).
      Todo el análisis numérico es real y reproducible (semilla fija).
    * llm: además, los agentes usan un LLM compatible con la API de OpenAI
      (OpenAI, Azure OpenAI, Groq, Ollama, etc.) para redactar la tarea
      especificada, las interpretaciones y el informe final.

Uso rápido
    python main.py                       # modo automático
    python main.py --modo offline        # sin LLM
    python main.py --modo llm            # requiere OPENAI_API_KEY
    python main.py --egresados mis_egresados.csv --ofertas mis_ofertas.csv
===============================================================================
"""

# =============================================================================
# 1. IMPORTACIÓN DE LIBRERÍAS
# =============================================================================
# --- Librería estándar ---------------------------------------------------------
import argparse          # lectura de argumentos de línea de comandos
import hashlib           # huella (hash) de mensajes para detectar bucles
import json              # exportar métricas y la conversación
import os                # variables de entorno (API key del LLM) y rutas
import re                # expresiones regulares para las guardas de CAMEL
import sys               # salida del programa
import warnings          # silenciar avisos no relevantes
from dataclasses import dataclass, field  # estado compartido entre agentes
from datetime import datetime              # fecha del reporte

# --- Analítica de datos ------------------------------------------------------
import numpy as np       # cálculo numérico y generación de datos simulados
import pandas as pd      # manipulación de tablas (limpieza, EDA)
import matplotlib        # gráficos
matplotlib.use("Agg")    # backend sin ventana: guarda las figuras en PNG
import matplotlib.pyplot as plt
import seaborn as sns    # estilo y gráficos estadísticos

# --- Machine Learning (scikit-learn) -----------------------------------------
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib            # guardar el modelo desplegado

# --- Sistema multiagente (AutoGen / AG2) -------------------------------------
try:
    from autogen import (AssistantAgent, ConversableAgent, GroupChat,
                         GroupChatManager, UserProxyAgent)
except ImportError:  # mensaje claro si falta la librería
    sys.exit("Falta AutoGen. Instálalo con:  pip install -r requirements.txt")

warnings.filterwarnings("ignore")

# =============================================================================
# 2. CONFIGURACIÓN GENERAL
# =============================================================================
SEMILLA = 42                                    # reproducibilidad
CARPETA_DATOS = "datos"
CARPETA_SALIDAS = "salidas"
CARPETA_FIGURAS = os.path.join(CARPETA_SALIDAS, "figuras")
TOKEN_FIN_CAMEL = "<CAMEL_TASK_DONE>"           # condición de finalización CAMEL
TOKEN_FIN_AUTOGEN = "TERMINATE"                 # condición de finalización AutoGen
MAX_RONDAS = 30                                 # tope duro de mensajes del GroupChat
MAX_FALLAS_ANTES_DE_GROUNDING = 2               # fallas seguidas => Grounding Agent
MAX_FALLAS_TOTALES = 4                          # tope para evitar bucles de error

# Paleta categórica validada (azul, naranja, aqua) y tintas de texto
AZUL, NARANJA, AQUA, GRIS = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TXT, TXT2 = "#191919", "#666666"

# Competencias analizadas (oferta = egresados, demanda = avisos laborales)
COMPETENCIAS = [
    "SQL", "Python", "Excel avanzado", "Power BI", "Inglés avanzado",
    "Cloud (AWS/Azure)", "Machine Learning", "Scrum/Agile",
    "Gestión de proyectos", "SAP", "Lean Six Sigma",
    "Análisis de procesos (BPM)", "Ciberseguridad", "Desarrollo web",
    "Comunicación efectiva",
]

# =============================================================================
# 3. BASE DE CONOCIMIENTO INSTITUCIONAL (la consulta el Grounding Agent)
# =============================================================================
# Cada entrada tiene palabras clave para recuperar el conocimiento (RAG simple).
BASE_CONOCIMIENTO = [
    {
        "tema": "Remuneración Mínima Vital (RMV)",
        "claves": ["salario", "sueldo", "rmv", "mínimo", "minimo", "jornada", "remuneración"],
        "contenido": ("La RMV del régimen privado en Perú es S/ 1,230 desde el "
                      "1-10-2026 (D.S. N.° 015-2026-TR); un segundo tramo la "
                      "llevará a S/ 1,300 en 2027. Un sueldo de jornada completa "
                      "por debajo de la RMV no es legalmente válido: debe tratarse "
                      "como error de registro (no como dato real). Para jornada "
                      "parcial se admite un monto proporcional."),
        "fuente": "D.S. N.° 015-2026-TR, El Peruano, 28-09-2026",
    },
    {
        "tema": "Empleo afín",
        "claves": ["afín", "afin", "empleabilidad", "inserción", "insercion"],
        "contenido": ("Se considera empleo afín al puesto cuyas funciones "
                      "corresponden al perfil de egreso de la carrera. El "
                      "indicador institucional usa la ventana de 6 meses "
                      "posteriores al egreso."),
        "fuente": "Definición operativa de la Oficina de Seguimiento del Egresado (supuesto del proyecto)",
    },
    {
        "tema": "Seguimiento del egresado",
        "claves": ["egresado", "seguimiento", "sunedu", "calidad", "cbc"],
        "contenido": ("La Ley Universitaria N.° 30220 y las Condiciones Básicas "
                      "de Calidad supervisadas por SUNEDU exigen a las "
                      "universidades mecanismos de seguimiento de egresados e "
                      "inserción laboral."),
        "fuente": "Ley N.° 30220; SUNEDU",
    },
    {
        "tema": "Protección de datos",
        "claves": ["datos personales", "sexo", "privacidad", "sesgo", "equidad"],
        "contenido": ("Los datos de egresados son datos personales (Ley N.° "
                      "29733). Los atributos sensibles como el sexo no deben "
                      "usarse como variables predictoras; solo para auditar "
                      "equidad del modelo."),
        "fuente": "Ley N.° 29733 de Protección de Datos Personales",
    },
]


# =============================================================================
# 4. ESTADO COMPARTIDO DEL SISTEMA
# =============================================================================
@dataclass
class Estado:
    """Memoria compartida (pizarra) que leen y escriben los agentes."""
    egresados_raw: pd.DataFrame = None
    ofertas_raw: pd.DataFrame = None
    egresados: pd.DataFrame = None           # datos limpios
    ofertas: pd.DataFrame = None
    tarea_especificada: str = ""
    subtareas: list = field(default_factory=list)
    indice_subtarea: int = 0                 # subtarea en curso
    nivel_correccion: int = 0                # 0 = 1er intento, 1, 2 = correcciones
    conocimiento_grounding: list = field(default_factory=list)
    fallas_consecutivas: int = 0
    fallas_totales: int = 0
    ultimo_veredicto: str = ""
    resultados: dict = field(default_factory=dict)
    figuras: list = field(default_factory=list)
    eventos_guardas: dict = field(default_factory=lambda: {
        "role_flipping_detectado": 0, "mensajes_repetidos": 0,
        "agradecimientos_en_bucle": 0, "intervenciones_grounding": 0,
        "correcciones_solicitadas": 0, "formato_camel_corregido": 0})
    hashes_mensajes: set = field(default_factory=set)
    usar_llm: bool = False


# =============================================================================
# 5. FASE CRISP-ML(Q) 1 - COMPRENSIÓN DEL NEGOCIO Y DE LOS DATOS
#    (generación / carga de datos)
# =============================================================================
def _sigmoide(x):
    return 1.0 / (1.0 + np.exp(-x))


def generar_datos_simulados(n_egresados=800, n_ofertas=1500, semilla=SEMILLA):
    """Genera una encuesta de egresados y un conjunto de avisos laborales SIMULADOS.

    Los datos replican la estructura de una encuesta de seguimiento de egresados
    (FIIS: Ing. Industrial e Ing. de Sistemas) y de avisos de bolsas de trabajo.
    Se insertan a propósito problemas reales de calidad (duplicados, nulos,
    errores de digitación en sueldos y carreras mal escritas) para que los
    agentes de análisis y validación tengan que detectarlos y corregirlos.

    Resultado esperado: dos DataFrames "crudos" (egresados y ofertas).
    """
    rng = np.random.default_rng(semilla)

    # --- Probabilidad de que un aviso pida cada competencia (demanda) ----------
    demanda = {  # (Industrial, Sistemas)
        "SQL": (.45, .75), "Python": (.25, .62), "Excel avanzado": (.70, .45),
        "Power BI": (.48, .50), "Inglés avanzado": (.40, .45),
        "Cloud (AWS/Azure)": (.05, .38), "Machine Learning": (.06, .25),
        "Scrum/Agile": (.22, .48), "Gestión de proyectos": (.40, .30),
        "SAP": (.30, .08), "Lean Six Sigma": (.35, .03),
        "Análisis de procesos (BPM)": (.38, .20), "Ciberseguridad": (.03, .20),
        "Desarrollo web": (.02, .30), "Comunicación efectiva": (.55, .45),
    }
    # --- Probabilidad de que un egresado declare cada competencia (oferta) -----
    oferta_comp = {
        "SQL": (.25, .70), "Python": (.15, .55), "Excel avanzado": (.45, .30),
        "Power BI": (.18, .22), "Cloud (AWS/Azure)": (.02, .15),
        "Machine Learning": (.05, .18), "Scrum/Agile": (.20, .35),
        "Gestión de proyectos": (.35, .20), "SAP": (.12, .03),
        "Lean Six Sigma": (.25, .02), "Análisis de procesos (BPM)": (.30, .20),
        "Ciberseguridad": (.02, .15), "Desarrollo web": (.03, .45),
        "Comunicación efectiva": (.50, .40),
    }

    # ------------------------------ EGRESADOS ---------------------------------
    n = n_egresados
    carrera = rng.choice(["Ingeniería Industrial", "Ingeniería de Sistemas"], n, p=[.55, .45])
    es_sis = (carrera == "Ingeniería de Sistemas").astype(int)
    anio = rng.choice(np.arange(2020, 2026), n, p=[.12, .14, .16, .18, .20, .20])
    sexo = rng.choice(["F", "M"], n, p=[.33, .67])
    promedio = np.clip(rng.normal(13.2, 1.3, n), 10.5, 18.0).round(2)
    n_practicas = np.clip(rng.poisson(1.2, n), 0, 4)
    meses_practica = (n_practicas * rng.uniform(2, 6, n)).round(0)
    ingles_ord = np.clip(np.round(rng.normal(0.85 + 0.15 * (promedio - 13.2), 0.75, n)), 0, 2).astype(int)
    nivel_ingles = np.array(["Básico", "Intermedio", "Avanzado"])[ingles_ord]
    n_cert = np.clip(rng.poisson(1.4 + 0.3 * es_sis, n), 0, 6)
    satisf = np.clip(np.round(rng.normal(3.4, 0.9, n)), 1, 5).astype(int)

    flags = {}
    for comp, (p_ind, p_sis) in oferta_comp.items():
        p = np.where(es_sis == 1, p_sis, p_ind) * (1 + 0.06 * n_cert)  # certificaciones suben la prob.
        flags[comp] = rng.random(n) < np.clip(p, 0, .95)
    flags["Inglés avanzado"] = ingles_ord == 2
    competencias = [";".join(c for c in COMPETENCIAS if flags[c][i]) for i in range(n)]

    # Mecanismo (oculto) que genera la empleabilidad afín a 6 meses
    z = (-3.6 + 0.85 * n_practicas + 0.85 * ingles_ord + 0.35 * (promedio - 13.2)
         + 0.18 * n_cert + 0.85 * flags["SQL"] + 1.00 * flags["Power BI"]
         + 0.55 * flags["Python"] + 0.45 * flags["Excel avanzado"]
         + 0.70 * flags["Cloud (AWS/Azure)"] + 0.30 * es_sis
         + rng.normal(0, 0.5, n))
    afin_6m = (rng.random(n) < _sigmoide(z)).astype(int)
    empleado = np.where(afin_6m == 1, 1, (rng.random(n) < 0.62).astype(int))
    meses_empleo = np.where(
        empleado == 1,
        np.where(afin_6m == 1, rng.integers(0, 7, n), rng.integers(4, 16, n)),
        np.nan)
    jornada = np.where(empleado == 1, rng.choice(["Completa", "Parcial"], n, p=[.88, .12]), None)
    sector = np.where(empleado == 1, rng.choice(
        ["Tecnología", "Banca y finanzas", "Manufactura", "Minería", "Consultoría",
         "Retail", "Sector público"], n, p=[.22, .20, .17, .10, .13, .10, .08]), None)
    base = 2600 + 350 * ingles_ord + 110 * np.array([len(c.split(";")) if c else 0 for c in competencias]) \
        + 550 * afin_6m + 300 * es_sis
    salario = base * rng.lognormal(0, 0.18, n)
    salario = np.where(jornada == "Parcial", salario * 0.5, salario)
    salario = np.where(empleado == 1, salario.round(-1), np.nan)

    egr = pd.DataFrame({
        "id_egresado": [f"E{i:04d}" for i in range(1, n + 1)],
        "carrera": carrera, "anio_egreso": anio, "sexo": sexo,
        "promedio_ponderado": promedio, "n_practicas": n_practicas,
        "meses_practica": meses_practica, "nivel_ingles": nivel_ingles,
        "n_certificaciones": n_cert, "competencias": competencias,
        "satisfaccion_formacion": satisf, "empleado": empleado,
        "empleado_afin_6m": afin_6m, "meses_hasta_empleo": meses_empleo,
        "jornada": jornada, "sector": sector, "salario_mensual": salario,
    })

    # --- Problemas de calidad insertados deliberadamente ----------------------
    idx = rng.choice(n, 24, replace=False)                       # carreras mal escritas
    egr.loc[idx[:12], "carrera"] = "ing. sistemas "
    egr.loc[idx[12:], "carrera"] = "INGENIERIA INDUSTRIAL"
    egr.loc[rng.choice(n, 25, replace=False), "nivel_ingles"] = np.nan  # nulos
    egr.loc[rng.choice(n, 16, replace=False), "promedio_ponderado"] = np.nan
    emp_idx = egr.index[(egr["empleado"] == 1) & (egr["jornada"] == "Completa")].to_numpy()
    typo = rng.choice(emp_idx, 8, replace=False)                 # un cero de más
    egr.loc[typo, "salario_mensual"] = egr.loc[typo, "salario_mensual"] * 10
    resto = np.setdiff1d(emp_idx, typo)
    bajo = rng.choice(resto, 11, replace=False)                  # sueldo < RMV en jornada completa
    egr.loc[bajo, "salario_mensual"] = rng.integers(60, 112, 11) * 10
    egr = pd.concat([egr, egr.sample(16, random_state=semilla)], ignore_index=True)  # duplicados

    # ------------------------------ OFERTAS -----------------------------------
    m = n_ofertas
    objetivo = rng.choice(["Ingeniería Industrial", "Ingeniería de Sistemas", "Ambas"], m, p=[.38, .42, .20])
    puestos = {
        "Ingeniería Industrial": ["Analista de procesos", "Analista de planeamiento",
                                  "Ingeniero de mejora continua", "Analista de costos",
                                  "Asistente de operaciones"],
        "Ingeniería de Sistemas": ["Analista de datos", "Desarrollador backend",
                                   "Analista de sistemas", "Ingeniero de datos",
                                   "Soporte TI / Cloud"],
        "Ambas": ["Analista de BI", "Analista de proyectos", "Consultor junior",
                  "Analista de transformación digital"],
    }
    filas = []
    for j in range(m):
        obj = objetivo[j]
        reqs = []
        for comp, (p_ind, p_sis) in demanda.items():
            p = p_ind if obj == "Ingeniería Industrial" else p_sis if obj == "Ingeniería de Sistemas" else (p_ind + p_sis) / 2
            if rng.random() < p:
                reqs.append(comp)
        exp = int(rng.choice([0, 1, 2, 3], p=[.35, .35, .2, .1]))
        sal = (2500 + 180 * len(reqs) + 600 * exp + (400 if obj != "Ingeniería Industrial" else 0)) * rng.lognormal(0, .15)
        filas.append({
            "id_oferta": f"O{j + 1:04d}",
            "fecha_publicacion": (pd.Timestamp("2025-06-01") + pd.Timedelta(days=int(rng.integers(0, 548)))).date().isoformat(),
            "carrera_objetivo": obj, "puesto": rng.choice(puestos[obj]),
            "sector": rng.choice(["Tecnología", "Banca y finanzas", "Manufactura", "Minería",
                                  "Consultoría", "Retail", "Sector público"]),
            "modalidad": rng.choice(["Presencial", "Híbrido", "Remoto"], p=[.4, .45, .15]),
            "experiencia_requerida_anios": exp,
            "salario_ofertado": round(sal, -1) if rng.random() > .35 else np.nan,  # 35 % no publica sueldo
            "competencias_requeridas": ";".join(reqs),
        })
    ofe = pd.DataFrame(filas)
    return egr, ofe


def cargar_o_generar_datos(ruta_egresados=None, ruta_ofertas=None):
    """Carga CSV reales si se indican; si no, genera y guarda los simulados."""
    os.makedirs(CARPETA_DATOS, exist_ok=True)
    if ruta_egresados and ruta_ofertas:
        return pd.read_csv(ruta_egresados), pd.read_csv(ruta_ofertas), "CSV del usuario"
    egr, ofe = generar_datos_simulados()
    egr.to_csv(os.path.join(CARPETA_DATOS, "encuesta_egresados.csv"), index=False, encoding="utf-8-sig")
    ofe.to_csv(os.path.join(CARPETA_DATOS, "ofertas_laborales.csv"), index=False, encoding="utf-8-sig")
    return egr, ofe, "simulados (semilla 42)"


# =============================================================================
# 6. HERRAMIENTAS DE ANÁLISIS (las usa el Data Analyst Agent)
#    Fases CRISP-ML(Q) 2 a 6
# =============================================================================
def _estilo_graficos():
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
        "axes.edgecolor": "#cccccc", "axes.labelcolor": TXT, "xtick.color": TXT2,
        "ytick.color": TXT2, "axes.titleweight": "bold", "axes.titlesize": 10,
        "grid.color": "#eeeeee", "legend.frameon": False,
    })


def _guardar(fig, nombre, estado):
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    ruta = os.path.join(CARPETA_FIGURAS, nombre)
    fig.tight_layout()
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    estado.figuras.append(ruta)
    return ruta


def preparar_datos(estado, tratar_atipicos=False, aplicar_rmv=None):
    """FASE 2 - Ingeniería de datos: limpieza, normalización e imputación.

    tratar_atipicos: corrige sueldos con un cero de más (> S/ 20,000).
    aplicar_rmv:     umbral de RMV entregado por el Grounding Agent; los sueldos
                     de jornada completa por debajo se marcan como no válidos.
    Resultado esperado: datos sin duplicados, carreras normalizadas, nulos
    imputados y, tras las correcciones, sueldos coherentes.
    """
    egr = estado.egresados_raw.copy()
    bitacora = []
    n0 = len(egr)
    egr = egr.drop_duplicates(subset="id_egresado").reset_index(drop=True)
    bitacora.append(f"duplicados eliminados: {n0 - len(egr)}")

    def _norm_carrera(c):
        c = str(c).lower().strip()
        return "Ingeniería de Sistemas" if "sistem" in c else "Ingeniería Industrial"
    mal = (~egr["carrera"].isin(["Ingeniería Industrial", "Ingeniería de Sistemas"])).sum()
    egr["carrera"] = egr["carrera"].map(_norm_carrera)
    bitacora.append(f"carreras normalizadas: {mal}")

    n_ing = egr["nivel_ingles"].isna().sum()
    egr["nivel_ingles"] = egr["nivel_ingles"].fillna(egr["nivel_ingles"].mode()[0])
    n_prom = egr["promedio_ponderado"].isna().sum()
    egr["promedio_ponderado"] = egr.groupby("carrera")["promedio_ponderado"].transform(
        lambda s: s.fillna(s.median()))
    bitacora.append(f"nulos imputados: nivel_ingles={n_ing} (moda), promedio={n_prom} (mediana por carrera)")

    if tratar_atipicos:
        mask = egr["salario_mensual"] > 20000
        egr.loc[mask, "salario_mensual"] = egr.loc[mask, "salario_mensual"] / 10
        bitacora.append(f"sueldos con un cero de más corregidos (/10): {int(mask.sum())}")
    if aplicar_rmv:
        mask = (egr["jornada"] == "Completa") & (egr["salario_mensual"] < aplicar_rmv)
        egr.loc[mask, "salario_mensual"] = np.nan
        egr["salario_valido"] = egr["salario_mensual"].notna()
        bitacora.append(f"sueldos de jornada completa < RMV (S/ {aplicar_rmv:,}) marcados como no válidos: {int(mask.sum())}")

    # Variables derivadas (ingeniería de características)
    egr["ingles_ord"] = egr["nivel_ingles"].map({"Básico": 0, "Intermedio": 1, "Avanzado": 2}).astype(int)
    egr["es_sistemas"] = (egr["carrera"] == "Ingeniería de Sistemas").astype(int)
    egr["competencias"] = egr["competencias"].fillna("")
    for c in COMPETENCIAS:
        egr["comp_" + c] = egr["competencias"].str.split(";").apply(lambda l: int(c in l))
    egr["n_competencias"] = egr[[f"comp_{c}" for c in COMPETENCIAS]].sum(axis=1)
    umbral = egr.groupby("carrera")["promedio_ponderado"].transform(lambda s: s.quantile(2 / 3))
    egr["tercio_superior"] = (egr["promedio_ponderado"] >= umbral).astype(int)

    ofe = estado.ofertas_raw.copy().drop_duplicates(subset="id_oferta")
    ofe["competencias_requeridas"] = ofe["competencias_requeridas"].fillna("")
    estado.egresados, estado.ofertas = egr, ofe
    return bitacora


def eda_empleabilidad(estado):
    """EDA: tasas de empleabilidad, tiempos de inserción y sueldos + figuras 1, 2 y 4."""
    egr = estado.egresados
    r = {
        "n_egresados": int(len(egr)), "n_ofertas": int(len(estado.ofertas)),
        "tasa_empleo_general": round(egr["empleado"].mean(), 4),
        "tasa_empleo_afin_6m": round(egr["empleado_afin_6m"].mean(), 4),
        "por_carrera": {},
    }
    for car, g in egr.groupby("carrera"):
        r["por_carrera"][car] = {
            "n": int(len(g)),
            "tasa_empleo_general": round(g["empleado"].mean(), 4),
            "tasa_empleo_afin_6m": round(g["empleado_afin_6m"].mean(), 4),
            "mediana_meses_hasta_empleo": float(g["meses_hasta_empleo"].median()),
            "mediana_salario": float(g["salario_mensual"].median()),
        }
    r["salario_max"] = float(egr["salario_mensual"].max())
    r["salario_min_jornada_completa"] = float(egr.loc[egr["jornada"] == "Completa", "salario_mensual"].min())
    r["empleabilidad_por_ingles"] = egr.groupby("nivel_ingles")["empleado_afin_6m"].mean().round(4).to_dict()
    r["empleabilidad_por_practicas"] = egr.groupby(egr["n_practicas"].clip(upper=3))["empleado_afin_6m"].mean().round(4).to_dict()
    r["empleabilidad_por_practicas"] = {str(k): v for k, v in r["empleabilidad_por_practicas"].items()}
    return r


def figuras_eda(estado):
    egr = estado.egresados
    carreras = ["Ingeniería Industrial", "Ingeniería de Sistemas"]
    # Figura 1: tasas por carrera
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = np.arange(len(carreras))
    t_gen = [egr.loc[egr.carrera == c, "empleado"].mean() * 100 for c in carreras]
    t_afin = [egr.loc[egr.carrera == c, "empleado_afin_6m"].mean() * 100 for c in carreras]
    b1 = ax.bar(x - 0.19, t_gen, 0.36, color=AZUL, label="Empleado (cualquier puesto)")
    b2 = ax.bar(x + 0.19, t_afin, 0.36, color=NARANJA, label="Empleo afín ≤ 6 meses")
    for barras in (b1, b2):
        for b in barras:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%",
                    ha="center", fontsize=8, color=TXT)
    ax.set_xticks(x, carreras)
    ax.set_ylabel("% de egresados")
    ax.set_ylim(0, 100)
    ax.set_title("Inserción laboral por carrera")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12), fontsize=8)
    _guardar(fig, "fig1_insercion_por_carrera.png", estado)

    # Figura 2: meses hasta el primer empleo
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    datos = [egr.loc[(egr.carrera == c) & egr.meses_hasta_empleo.notna(), "meses_hasta_empleo"] for c in carreras]
    bp = ax.boxplot(datos, tick_labels=carreras, patch_artist=True, widths=0.5,
                    medianprops={"color": TXT, "linewidth": 1.5})
    for patch, col in zip(bp["boxes"], [AZUL, NARANJA]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.set_ylabel("Meses hasta el primer empleo")
    ax.set_title("Tiempo de inserción laboral")
    _guardar(fig, "fig2_meses_hasta_empleo.png", estado)

    # Figura 4: sueldo según nivel de inglés
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    orden = ["Básico", "Intermedio", "Avanzado"]
    sub = egr[(egr.jornada == "Completa") & egr.salario_mensual.notna()]
    sns.boxplot(data=sub, x="nivel_ingles", y="salario_mensual", order=orden, color=AZUL,
                ax=ax, width=0.5, fliersize=2, boxprops={"alpha": .75})
    ax.set_xlabel("Nivel de inglés")
    ax.set_ylabel("Sueldo mensual (S/)")
    ax.set_title("Sueldo de jornada completa según inglés")
    _guardar(fig, "fig4_salario_por_ingles.png", estado)


def brecha_competencias(estado):
    """Compara % de avisos que piden cada competencia vs % de egresados que la tienen.

    Brecha = demanda - oferta (puntos porcentuales). También calcula el 'lift':
    diferencia en empleabilidad afín entre quienes tienen y no tienen la competencia.
    Resultado esperado: ranking de competencias a reforzar por carrera + figura 3.
    """
    egr, ofe = estado.egresados, estado.ofertas
    resultado = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for ax, car in zip(axes, ["Ingeniería Industrial", "Ingeniería de Sistemas"]):
        avisos = ofe[ofe["carrera_objetivo"].isin([car, "Ambas"])]
        g = egr[egr["carrera"] == car]
        filas = []
        for c in COMPETENCIAS:
            dem = avisos["competencias_requeridas"].str.split(";").apply(lambda l: c in l).mean()
            sup = g["comp_" + c].mean()
            con, sin = g.loc[g["comp_" + c] == 1, "empleado_afin_6m"], g.loc[g["comp_" + c] == 0, "empleado_afin_6m"]
            lift = (con.mean() - sin.mean()) if len(con) >= 15 else np.nan
            filas.append({"competencia": c, "demanda": dem, "oferta": sup,
                          "brecha_pp": (dem - sup) * 100, "lift_empleabilidad_pp": lift * 100 if pd.notna(lift) else np.nan,
                          "n_con_competencia": int(len(con))})
        tabla = pd.DataFrame(filas).sort_values("brecha_pp", ascending=False)
        resultado[car] = {"n_avisos": int(len(avisos)), "tabla": tabla.round(4).to_dict(orient="records")}
        top = tabla.head(10).iloc[::-1]
        y = np.arange(len(top))
        ax.barh(y + 0.19, top["demanda"] * 100, 0.36, color=AZUL, label="Demanda (avisos)")
        ax.barh(y - 0.19, top["oferta"] * 100, 0.36, color=NARANJA, label="Oferta (egresados)")
        ax.set_yticks(y, top["competencia"])
        ax.set_xlabel("% que pide / declara la competencia")
        ax.set_title(car)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Brecha de competencias: top 10 por carrera", fontweight="bold", fontsize=10)
    _guardar(fig, "fig3_brecha_competencias.png", estado)
    return resultado


# --- Variables para el modelo (sin fuga de información ni atributos sensibles) ---
VARIABLES_MODELO = (["es_sistemas", "promedio_ponderado", "tercio_superior", "n_practicas",
                     "meses_practica", "ingles_ord", "n_certificaciones", "n_competencias"]
                    + [f"comp_{c}" for c in COMPETENCIAS if c != "Inglés avanzado"])
VARIABLES_PROHIBIDAS = ["empleado", "meses_hasta_empleo", "salario_mensual", "sector", "jornada", "sexo"]
OBJETIVO = "empleado_afin_6m"


def modelar_empleabilidad(estado, robusto=False):
    """FASE 3 - Ingeniería del modelo.

    Entrena 3 modelos (Regresión Logística, Random Forest, Gradient Boosting) y
    una línea base (DummyClassifier) dentro de Pipelines (imputación + escalado),
    con partición estratificada 75/25 y validación cruzada de 5 pliegues (AUC).
    Si el Validation Agent detecta inestabilidad, se repite con validación
    cruzada repetida (5 pliegues x 3 repeticiones) y mayor regularización.
    Resultado esperado: tabla comparativa y el mejor modelo según AUC de CV.
    """
    egr = estado.egresados
    X, y = egr[VARIABLES_MODELO].astype(float), egr[OBJETIVO].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEMILLA)
    prep = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                                ("esc", StandardScaler())]), VARIABLES_MODELO)])
    modelos = {
        "Línea base (Dummy)": DummyClassifier(strategy="prior"),
        "Regresión Logística": LogisticRegression(max_iter=2000, C=0.3 if robusto else 1.0),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=5,
                                                random_state=SEMILLA, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                        max_depth=2, random_state=SEMILLA),
    }
    cv = (RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEMILLA) if robusto
          else StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA))
    tabla, ajustados, probas = [], {}, {}
    for nombre, mod in modelos.items():
        pipe = Pipeline([("prep", prep), ("modelo", mod)])
        auc_cv = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        pred = (p >= 0.5).astype(int)
        tabla.append({
            "modelo": nombre, "auc_cv_media": auc_cv.mean(), "auc_cv_std": auc_cv.std(),
            "auc_test": roc_auc_score(y_te, p), "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred, zero_division=0),
            "recall": recall_score(y_te, pred, zero_division=0),
            "f1": f1_score(y_te, pred, zero_division=0), "brier": brier_score_loss(y_te, p),
        })
        ajustados[nombre], probas[nombre] = pipe, p
    tabla = pd.DataFrame(tabla)
    candidatos = tabla[tabla.modelo != "Línea base (Dummy)"]
    mejor = candidatos.sort_values("auc_cv_media", ascending=False).iloc[0]["modelo"]
    estado.resultados["_modelado"] = {"X_tr": X_tr, "X_te": X_te, "y_tr": y_tr, "y_te": y_te,
                                      "ajustados": ajustados, "probas": probas, "mejor": mejor}

    # Figura 5: curvas ROC
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    colores = {"Regresión Logística": AZUL, "Random Forest": NARANJA, "Gradient Boosting": AQUA}
    for nombre, col in colores.items():
        fpr, tpr, _ = roc_curve(y_te, probas[nombre])
        auc = tabla.loc[tabla.modelo == nombre, "auc_test"].iloc[0]
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{nombre} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=GRIS, lw=1, label="Línea base (AUC=0.500)")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title("Curvas ROC (conjunto de prueba)")
    ax.legend(fontsize=7, loc="lower right")
    _guardar(fig, "fig5_curvas_roc.png", estado)
    return {"n_train": int(len(X_tr)), "n_test": int(len(X_te)),
            "prevalencia_objetivo": round(float(y.mean()), 4),
            "variables": VARIABLES_MODELO, "tabla": tabla.round(4).to_dict(orient="records"),
            "mejor_modelo": mejor, "validacion_cruzada": "5x3 repetida" if robusto else "5 pliegues"}


def psi(esperado, actual, bins=10):
    """Population Stability Index para monitorear deriva de datos (data drift)."""
    esperado, actual = np.asarray(esperado, float), np.asarray(actual, float)
    cortes = np.unique(np.quantile(esperado, np.linspace(0, 1, bins + 1)))
    if len(cortes) < 3:
        return 0.0
    e = np.histogram(np.clip(esperado, cortes[0], cortes[-1]), cortes)[0] / len(esperado)
    a = np.histogram(np.clip(actual, cortes[0], cortes[-1]), cortes)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def evaluar_desplegar_monitorear(estado):
    """FASES 4, 5 y 6 - Evaluación, despliegue y monitoreo.

    * Evaluación: matriz de confusión, importancia por permutación y auditoría
      de equidad por sexo (paridad de tasa de predicción positiva).
    * Despliegue: guarda el pipeline (joblib) y predice un perfil de ejemplo.
    * Monitoreo: PSI entre cohortes 2020-2023 y 2024-2025.
    Resultado esperado: métricas finales, figuras 6 y 7, modelo .joblib.
    """
    m = estado.resultados["_modelado"]
    mejor, pipe = m["mejor"], m["ajustados"][m["mejor"]]
    X_te, y_te = m["X_te"], m["y_te"]
    pred = (m["probas"][mejor] >= 0.5).astype(int)
    cm = confusion_matrix(y_te, pred)

    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No afín", "Afín"], yticklabels=["No afín", "Afín"], annot_kws={"size": 11})
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusión\n{mejor}")
    _guardar(fig, "fig7_matriz_confusion.png", estado)

    imp = permutation_importance(pipe, X_te, y_te, n_repeats=20, random_state=SEMILLA, scoring="roc_auc")
    imp_df = pd.DataFrame({"variable": X_te.columns, "importancia": imp.importances_mean,
                           "std": imp.importances_std}).sort_values("importancia", ascending=False)
    top = imp_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    etiquetas = {"n_practicas": "N.° de prácticas", "ingles_ord": "Nivel de inglés",
                 "promedio_ponderado": "Promedio ponderado", "n_competencias": "N.° de competencias",
                 "n_certificaciones": "Certificaciones", "es_sistemas": "Carrera: Sistemas",
                 "meses_practica": "Meses de práctica", "tercio_superior": "Tercio superior"}
    ax.barh([etiquetas.get(v, v.replace("comp_", "")) for v in top["variable"]], top["importancia"], xerr=top["std"],
            color=AZUL, ecolor=GRIS, capsize=2)
    ax.set_xlabel("Caída media del AUC al permutar la variable")
    ax.set_title("Importancia por permutación (top 10)")
    _guardar(fig, "fig6_importancia_permutacion.png", estado)

    # Auditoría de equidad (el sexo NO es variable del modelo; solo se audita)
    sexo_te = estado.egresados.loc[X_te.index, "sexo"]
    tasa_pos = pd.Series(pred, index=X_te.index).groupby(sexo_te).mean()
    ratio = float(tasa_pos.min() / tasa_pos.max()) if tasa_pos.max() > 0 else 1.0

    # Despliegue
    os.makedirs(CARPETA_SALIDAS, exist_ok=True)
    ruta_modelo = os.path.join(CARPETA_SALIDAS, "modelo_empleabilidad.joblib")
    joblib.dump(pipe, ruta_modelo)
    perfil = {v: 0.0 for v in VARIABLES_MODELO}
    perfil.update({"es_sistemas": 1, "promedio_ponderado": 14.5, "tercio_superior": 1, "n_practicas": 2,
                   "meses_practica": 8, "ingles_ord": 1, "n_certificaciones": 2,
                   "comp_SQL": 1, "comp_Python": 1, "comp_Power BI": 0})
    perfil["n_competencias"] = sum(perfil[f"comp_{c}"] for c in COMPETENCIAS if c != "Inglés avanzado")
    p_base = float(pipe.predict_proba(pd.DataFrame([perfil])[VARIABLES_MODELO])[:, 1][0])
    perfil2 = dict(perfil, **{"comp_Power BI": 1, "n_competencias": perfil["n_competencias"] + 1})
    p_bi = float(pipe.predict_proba(pd.DataFrame([perfil2])[VARIABLES_MODELO])[:, 1][0])

    # Monitoreo: deriva entre cohortes
    egr = estado.egresados
    antiguas, recientes = egr[egr.anio_egreso <= 2023], egr[egr.anio_egreso >= 2024]
    psis = {v: round(psi(antiguas[v], recientes[v]), 4) for v in
            ["promedio_ponderado", "n_practicas", "ingles_ord", "n_certificaciones", "n_competencias"]}
    auc_cohorte = {}
    for nombre, sub in [("2020-2023", antiguas), ("2024-2025", recientes)]:
        idx = sub.index.intersection(X_te.index)
        if y_te.loc[idx].nunique() == 2:
            auc_cohorte[nombre] = round(roc_auc_score(y_te.loc[idx], pipe.predict_proba(X_te.loc[idx])[:, 1]), 4)
    return {
        "mejor_modelo": mejor, "matriz_confusion": cm.tolist(),
        "importancia_permutacion": imp_df.round(4).head(10).to_dict(orient="records"),
        "equidad_tasa_positiva_por_sexo": tasa_pos.round(4).to_dict(), "equidad_ratio_paridad": round(ratio, 4),
        "modelo_guardado": ruta_modelo,
        "simulacion_perfil": {"prob_sin_power_bi": round(p_base, 4), "prob_con_power_bi": round(p_bi, 4)},
        "psi_cohortes": psis, "auc_por_cohorte_test": auc_cohorte,
    }


def ejecutar_subtarea(estado):
    """Despacha la subtarea actual (según el plan del Task Specifier) a su herramienta."""
    i, nivel = estado.indice_subtarea, estado.nivel_correccion
    if i == 0:   # Preparación + EDA (puede requerir correcciones)
        rmv = None
        for k in estado.conocimiento_grounding:
            mt = re.search(r"S/ ?([\d,]+) desde", k)
            if mt:
                rmv = int(mt.group(1).replace(",", ""))
        bit = preparar_datos(estado, tratar_atipicos=nivel >= 1, aplicar_rmv=rmv if nivel >= 2 else None)
        r = eda_empleabilidad(estado)
        r["bitacora_limpieza"] = bit
        if rmv and nivel >= 2:
            figuras_eda(estado)
        estado.resultados["preparacion_eda"] = r
        return r
    if i == 1:
        r = brecha_competencias(estado)
        estado.resultados["brecha_competencias"] = r
        return r
    if i == 2:
        r = modelar_empleabilidad(estado, robusto=nivel >= 1)
        estado.resultados["modelado"] = r
        return r
    if i == 3:
        r = evaluar_desplegar_monitorear(estado)
        estado.resultados["evaluacion_despliegue_monitoreo"] = r
        return r
    return {}


# =============================================================================
# 7. VALIDACIÓN (reglas del Validation Agent)
# =============================================================================
def validar(estado):
    """Verifica los resultados de la subtarea actual. Devuelve (ok, hallazgos)."""
    i, hall = estado.indice_subtarea, []
    if i == 0:
        r, egr = estado.resultados["preparacion_eda"], estado.egresados
        if egr["id_egresado"].duplicated().any():
            hall.append("Persisten registros duplicados.")
        if egr[["nivel_ingles", "promedio_ponderado"]].isna().any().any():
            hall.append("Persisten nulos en variables predictoras.")
        if not 0 <= r["tasa_empleo_afin_6m"] <= r["tasa_empleo_general"] <= 1:
            hall.append("Tasas incoherentes: el empleo afín no puede superar al empleo general.")
        if r["salario_max"] > 20000:
            n_out = int((egr["salario_mensual"] > 20000).sum())
            hall.append(f"Hay {n_out} sueldos > S/ 20,000 (máx. S/ {r['salario_max']:,.0f}), "
                        "implausibles para egresados recientes: posible error de digitación.")
        elif r["salario_min_jornada_completa"] < 1500:
            n_bajo = int(((egr["jornada"] == "Completa") & (egr["salario_mensual"] < 1500)).sum())
            hall.append(f"Hay {n_bajo} sueldos de jornada completa < S/ 1,500 (mín. S/ "
                        f"{r['salario_min_jornada_completa']:,.0f}). Podrían violar el mínimo legal, "
                        "pero no dispongo del umbral oficial vigente.")
    elif i == 1:
        for car, d in estado.resultados["brecha_competencias"].items():
            for f in d["tabla"]:
                if not (0 <= f["demanda"] <= 1 and 0 <= f["oferta"] <= 1):
                    hall.append(f"Proporción fuera de [0,1] en {car} - {f['competencia']}.")
            if d["n_avisos"] < 100:
                hall.append(f"Muestra de avisos insuficiente para {car}.")
    elif i == 2:
        r = estado.resultados["modelado"]
        fuga = [v for v in VARIABLES_PROHIBIDAS if v in r["variables"]]
        if fuga:
            hall.append(f"Fuga de información / atributo sensible en el modelo: {fuga}.")
        t = pd.DataFrame(r["tabla"]).set_index("modelo")
        best = t.loc[r["mejor_modelo"]]
        if best["auc_cv_media"] - t.loc["Línea base (Dummy)", "auc_cv_media"] < 0.10:
            hall.append("El mejor modelo no supera a la línea base en al menos 0.10 de AUC.")
        if best["auc_cv_std"] > 0.05:
            hall.append("Variabilidad alta entre pliegues (std AUC > 0.05).")
        if abs(best["auc_cv_media"] - best["auc_test"]) > 0.07:
            hall.append("Diferencia CV vs prueba > 0.07: posible sobreajuste.")
    elif i == 3:
        r = estado.resultados["evaluacion_despliegue_monitoreo"]
        if r["equidad_ratio_paridad"] < 0.8:
            hall.append(f"Posible sesgo: ratio de paridad por sexo = {r['equidad_ratio_paridad']} (< 0.8).")
        if not os.path.exists(r["modelo_guardado"]):
            hall.append("No se encontró el modelo desplegado.")
        if any(v > 0.25 for v in r["psi_cohortes"].values()):
            hall.append("Deriva significativa entre cohortes (PSI > 0.25): reentrenar.")
    return len(hall) == 0, hall


def consultar_grounding(texto):
    """Recuperación por palabras clave sobre la base de conocimiento institucional.

    Puntúa cada entrada por el número de palabras clave presentes en el texto del
    último rechazo y devuelve solo las de mayor puntaje (evita ruido).
    """
    t = texto.lower()
    puntajes = [(sum(c in t for c in k["claves"]), k) for k in BASE_CONOCIMIENTO]
    mejor = max(p for p, _ in puntajes)
    return [k for p, k in puntajes if p > 0 and p == mejor]


# =============================================================================
# 8. CAMEL: INCEPTION PROMPTS Y GUARDAS
# =============================================================================
PROMPT_TASK_SPECIFIER = """Eres el Task Specifier Agent de un sistema multiagente universitario.
Toma la idea general del usuario y conviértela en UNA tarea específica, medible y
alcanzable con los datos disponibles (encuesta de egresados y avisos laborales).
Responde en español, en máximo 120 palabras, indicando variables, métricas y entregables.
No resuelvas la tarea; solo especifícala."""

PROMPT_COORDINADOR = f"""Nunca olvides que eres el Coordinador (Jefe de la Oficina de Seguimiento del
Egresado) y que el Analista de Datos es tu asistente. Nunca inviertas los roles.
Tú das UNA instrucción a la vez con el formato:
Instrucción: <qué hacer>
Entrada: <datos o contexto>
Nunca resuelvas la tarea tú mismo. Cuando la tarea completa esté resuelta escribe
solo {TOKEN_FIN_CAMEL}. No agradezcas ni repitas instrucciones ya cumplidas."""

PROMPT_ANALISTA = """Nunca olvides que eres el Analista de Datos y que el Coordinador es quien te
instruye. Nunca inviertas los roles ni des instrucciones. Responde SIEMPRE con:
Solución: <resultado concreto con cifras>
y termina con: Siguiente solicitud."""

PROMPT_VALIDADOR = "Eres el Validation Agent: verificas cálculos, detectas inconsistencias y pides correcciones."
PROMPT_GROUNDING = ("Eres el Grounding Agent: aportas conocimiento institucional verificado cuando "
                    "los agentes fallan repetidamente, para romper bucles de error.")
PROMPT_REPORTE = ("Eres el Report Generator Agent: redactas un informe ejecutivo en español con "
                  "conclusiones y recomendaciones basadas SOLO en las cifras recibidas. "
                  f"Termina con la palabra {TOKEN_FIN_AUTOGEN}.")


class GuardiasCAMEL:
    """Detecta role flipping, mensajes repetidos y agradecimientos en bucle."""

    PATRON_INSTRUCCION = re.compile(r"\binstrucci[oó]n\s*:", re.I)
    PATRON_SOLUCION = re.compile(r"\bsoluci[oó]n\s*:", re.I)
    PATRON_GRACIAS = re.compile(r"^\W*(gracias|muchas gracias|thank you|de nada|un placer)\W*$", re.I)

    def __init__(self, estado):
        self.estado = estado

    def revisar(self, rol, texto):
        """Devuelve (texto_limpio, incidencias). rol: 'usuario_ia' o 'asistente_ia'."""
        inc = []
        if rol == "asistente_ia" and self.PATRON_INSTRUCCION.search(texto):
            inc.append("role_flipping_detectado")
            texto = self.PATRON_INSTRUCCION.sub("[instrucción eliminada por guarda CAMEL]:", texto)
        if rol == "usuario_ia" and self.PATRON_SOLUCION.search(texto):
            inc.append("role_flipping_detectado")
            texto = self.PATRON_SOLUCION.sub("[solución eliminada por guarda CAMEL]:", texto)
        h = hashlib.md5(texto.strip().lower().encode()).hexdigest()
        if h in self.estado.hashes_mensajes:
            inc.append("mensajes_repetidos")
        self.estado.hashes_mensajes.add(h)
        if self.PATRON_GRACIAS.match(texto.strip()):
            inc.append("agradecimientos_en_bucle")
        for k in inc:
            self.estado.eventos_guardas[k] += 1
        return texto, inc


def prueba_de_guardas():
    """Prueba unitaria de las guardas con mensajes problemáticos (resultado esperado: 3/3 detectados)."""
    e = Estado()
    g = GuardiasCAMEL(e)
    casos = [("asistente_ia", "Instrucción: ahora tú calcula la brecha.\nEntrada: ninguna", "role_flipping_detectado"),
             ("usuario_ia", "¡Muchas gracias!", "agradecimientos_en_bucle")]
    detectados = 0
    for rol, txt, esperado in casos:
        detectados += esperado in g.revisar(rol, txt)[1]
    g.revisar("usuario_ia", "Instrucción: limpiar datos")
    detectados += "mensajes_repetidos" in g.revisar("usuario_ia", "Instrucción: limpiar datos")[1]
    return {"casos": 3, "detectados": detectados}


# =============================================================================
# 9. UTILIDADES DE LLM (solo en modo llm)
# =============================================================================
def configurar_llm(modo):
    """Devuelve llm_config de AutoGen o False (modo offline)."""
    clave = os.getenv("OPENAI_API_KEY")
    if modo == "offline" or (modo == "auto" and not clave):
        return False
    if not clave:
        sys.exit("Modo llm: define la variable de entorno OPENAI_API_KEY.")
    cfg = {"model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"), "api_key": clave}
    if os.getenv("OPENAI_BASE_URL"):  # Groq, Ollama, Azure (compatibles con OpenAI)
        cfg["base_url"] = os.getenv("OPENAI_BASE_URL")
    return {"config_list": [cfg], "temperature": 0.2, "cache_seed": None}


def redactar_con_llm(agente, instruccion):
    """Pide al LLM del agente un texto breve. Si falla, devuelve None (se usa la plantilla)."""
    if not agente.llm_config:
        return None
    try:
        ok, rpta = agente.generate_oai_reply(messages=[{"role": "user", "content": instruccion}])
        if ok and rpta:
            return rpta if isinstance(rpta, str) else rpta.get("content")
    except Exception as exc:  # el sistema no se cae si el LLM falla
        print(f"   [aviso] LLM no disponible para {agente.name}: {exc}")
    return None


def _sin_nan(obj):
    """Reemplaza NaN/inf por None para que el JSON exportado sea válido."""
    if isinstance(obj, dict):
        return {k: _sin_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sin_nan(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _resumen_json(d, max_chars=1800):
    return json.dumps(d, ensure_ascii=False, default=str)[:max_chars]


# =============================================================================
# 10. CONSTRUCCIÓN DE LOS AGENTES (AutoGen) Y CONVERSATION PROGRAMMING
# =============================================================================
SUBTAREAS = [
    ("Preparar los datos (duplicados, nulos, carreras, sueldos) y describir la inserción laboral por carrera.",
     "encuesta_egresados.csv | CRISP-ML(Q) fases 1-2"),
    ("Medir la brecha entre competencias demandadas en avisos y competencias declaradas por egresados.",
     "ofertas_laborales.csv + egresados limpios | fase 2 (EDA orientado al negocio)"),
    ("Entrenar y comparar modelos que predigan el empleo afín en 6 meses, sin fuga de información.",
     "variables académicas, prácticas, inglés, certificaciones y competencias | fase 3"),
    ("Evaluar el mejor modelo (importancia, equidad), desplegarlo y definir el monitoreo de deriva.",
     "modelo seleccionado + cohortes 2020-2023 vs 2024-2025 | fases 4-6"),
]


def construir_agentes(estado, llm_config, interactivo=False):
    """Crea los agentes y registra sus funciones de respuesta (Conversation Programming)."""
    guardas = GuardiasCAMEL(estado)

    # --- Agente Usuario: UserProxyAgent (intervención humana opcional) --------
    usuario = UserProxyAgent(
        name="Usuario", human_input_mode="NEVER", code_execution_config=False,
        system_message="Representa a la Oficina de Seguimiento del Egresado.",
        is_termination_msg=lambda m: TOKEN_FIN_AUTOGEN in str(m.get("content", "")))

    # --- Agente 1: Task Specifier (CAMEL) - AssistantAgent --------------------
    especificador = AssistantAgent(name="TaskSpecifierAgent", system_message=PROMPT_TASK_SPECIFIER,
                                   llm_config=llm_config)

    def responder_especificador(recipient, messages, sender, config):
        idea = messages[-1]["content"]
        texto = redactar_con_llm(recipient, f"Idea del usuario: {idea}") if llm_config else None
        if not texto:
            texto = ("Tarea especificada: analizar la inserción laboral de los egresados de Ing. Industrial "
                     "e Ing. de Sistemas (cohortes 2020-2025) midiendo (a) la tasa de empleo general y la de "
                     "empleo afín en los primeros 6 meses, (b) el tiempo de inserción y el sueldo de entrada, "
                     "(c) la brecha entre competencias que piden los avisos laborales y las que declaran los "
                     "egresados, y (d) un modelo predictivo de empleo afín (AUC ≥ 0.75) que identifique los "
                     "factores modificables por la facultad. Entregable: informe con recomendaciones "
                     "curriculares priorizadas.")
        estado.tarea_especificada = texto
        estado.subtareas = SUBTAREAS
        plan = "\n".join(f"  {k + 1}. {s[0]}" for k, s in enumerate(SUBTAREAS))
        return True, f"{texto}\n\nPlan de subtareas (CRISP-ML(Q)):\n{plan}"
    especificador.register_reply([ConversableAgent, None], responder_especificador, position=0)

    # --- Agente 2: Coordinator (AI-User en el Role Playing de CAMEL) ----------
    coordinador = ConversableAgent(name="CoordinatorAgent", system_message=PROMPT_COORDINADOR,
                                   llm_config=llm_config, human_input_mode="NEVER")
    formato_instruccion = re.compile(r"^\s*Instrucci[oó]n:.+\n\s*Entrada:.+", re.S)

    def responder_coordinador(recipient, messages, sender, config):
        if estado.fallas_totales >= MAX_FALLAS_TOTALES:  # corte de bucle de error
            return True, f"Se alcanzó el límite de correcciones. {TOKEN_FIN_CAMEL}"
        if estado.indice_subtarea >= len(estado.subtareas):
            return True, TOKEN_FIN_CAMEL
        instr, entrada = estado.subtareas[estado.indice_subtarea]
        plantilla = f"Instrucción: {instr}\nEntrada: {entrada}"
        texto = plantilla
        if llm_config:  # el LLM redacta la instrucción; las guardas CAMEL la controlan
            borrador = redactar_con_llm(recipient, f"Redacta la siguiente instrucción para el Analista de Datos. "
                                                   f"Subtarea: {instr} Entrada: {entrada}. Responde solo con las "
                                                   f"dos líneas del formato Instrucción/Entrada.")
            if borrador:
                _, inc = guardas.revisar("usuario_ia", borrador)
                if not inc and formato_instruccion.match(borrador) and TOKEN_FIN_CAMEL not in borrador:
                    return True, borrador.strip()  # ya pasó por las guardas
                estado.eventos_guardas["formato_camel_corregido"] += 1  # se usa la plantilla
        texto, _ = guardas.revisar("usuario_ia", texto)
        return True, texto
    coordinador.register_reply([ConversableAgent, None], responder_coordinador, position=0)

    # --- Agente 3: Data Analyst (AI-Assistant en el Role Playing de CAMEL) ----
    analista = AssistantAgent(name="DataAnalystAgent", system_message=PROMPT_ANALISTA, llm_config=llm_config)

    def responder_analista(recipient, messages, sender, config):
        r = ejecutar_subtarea(estado)
        i = estado.indice_subtarea
        if i == 0:
            pc = r["por_carrera"]
            cuerpo = (f"Limpieza -> {'; '.join(r['bitacora_limpieza'])}. "
                      f"N = {r['n_egresados']} egresados y {r['n_ofertas']} avisos. "
                      f"Empleo general = {r['tasa_empleo_general']:.1%}; empleo afín ≤ 6 meses = "
                      f"{r['tasa_empleo_afin_6m']:.1%}. "
                      + " | ".join(f"{c}: afín {v['tasa_empleo_afin_6m']:.1%}, mediana {v['mediana_meses_hasta_empleo']:.0f} meses, "
                                   f"sueldo mediano S/ {v['mediana_salario']:,.0f}" for c, v in pc.items()))
        elif i == 1:
            partes = []
            for car, d in r.items():
                top = sorted(d["tabla"], key=lambda f: -f["brecha_pp"])[:4]
                partes.append(f"{car} ({d['n_avisos']} avisos): " + ", ".join(
                    f"{f['competencia']} +{f['brecha_pp']:.0f} pp" for f in top))
            cuerpo = "Mayores brechas (demanda - oferta): " + " | ".join(partes)
        elif i == 2:
            t = {f["modelo"]: f for f in r["tabla"]}
            cuerpo = (f"Entrenamiento {r['n_train']} / prueba {r['n_test']}, prevalencia {r['prevalencia_objetivo']:.1%}. "
                      + "; ".join(f"{k}: AUC-CV {v['auc_cv_media']:.3f}±{v['auc_cv_std']:.3f}, AUC prueba {v['auc_test']:.3f}, "
                                  f"F1 {v['f1']:.3f}" for k, v in t.items())
                      + f". Mejor modelo por AUC-CV: {r['mejor_modelo']}.")
        else:
            imp = ", ".join(f"{f['variable'].replace('comp_', '')} ({f['importancia']:.3f})" for f in r["importancia_permutacion"][:5])
            cuerpo = (f"Variables más influyentes: {imp}. Ratio de paridad por sexo = {r['equidad_ratio_paridad']}. "
                      f"Modelo desplegado en {r['modelo_guardado']}. Simulación: perfil de Sistemas con SQL+Python pasa de "
                      f"{r['simulacion_perfil']['prob_sin_power_bi']:.1%} a {r['simulacion_perfil']['prob_con_power_bi']:.1%} "
                      f"de prob. de empleo afín al añadir Power BI. PSI entre cohortes: {r['psi_cohortes']}.")
        extra = None
        if llm_config:
            extra = redactar_con_llm(recipient, "En 2 oraciones interpreta estos resultados para la facultad, "
                                                f"sin dar instrucciones: {cuerpo}")
        texto = f"Solución: {cuerpo}" + (f"\nInterpretación: {extra}" if extra else "") + "\nSiguiente solicitud."
        texto, _ = guardas.revisar("asistente_ia", texto)
        return True, texto
    analista.register_reply([ConversableAgent, None], responder_analista, position=0)

    # --- Agente 4: Validation Agent -------------------------------------------
    validador = ConversableAgent(name="ValidationAgent", system_message=PROMPT_VALIDADOR,
                                 llm_config=llm_config, human_input_mode="NEVER")

    def responder_validador(recipient, messages, sender, config):
        ok, hall = validar(estado)
        if ok:
            estado.ultimo_veredicto = "APROBADO"
            estado.fallas_consecutivas = 0
            estado.indice_subtarea += 1
            estado.nivel_correccion = 0
            return True, f"VALIDACIÓN APROBADA (subtarea {estado.indice_subtarea}/{len(estado.subtareas)}): cálculos coherentes."
        estado.ultimo_veredicto = "RECHAZADO"
        estado.fallas_consecutivas += 1
        estado.fallas_totales += 1
        estado.nivel_correccion += 1
        estado.eventos_guardas["correcciones_solicitadas"] += 1
        texto = "VALIDACIÓN RECHAZADA. Inconsistencias:\n- " + "\n- ".join(hall) + "\nSolicito corrección."
        if llm_config:  # el veredicto es determinista; el LLM solo sugiere cómo corregir
            sug = redactar_con_llm(recipient, "En una oración sugiere cómo corregir estas inconsistencias, "
                                              f"sin inventar cifras: {' '.join(hall)}")
            if sug:
                texto += f"\nSugerencia: {sug.strip()}"
        return True, texto
    validador.register_reply([ConversableAgent, None], responder_validador, position=0)

    # --- Agente 5: Grounding Agent (AutoGen) ----------------------------------
    grounding = ConversableAgent(name="GroundingAgent", system_message=PROMPT_GROUNDING,
                                 llm_config=llm_config, human_input_mode="NEVER")

    def responder_grounding(recipient, messages, sender, config):
        contexto = messages[-1].get("content", "")  # último rechazo del validador
        hallazgos = consultar_grounding(contexto)
        estado.eventos_guardas["intervenciones_grounding"] += 1
        estado.fallas_consecutivas = 0
        if not hallazgos:
            return True, "Conocimiento de anclaje: no hay regla institucional aplicable; usar criterio conservador."
        estado.conocimiento_grounding += [k["contenido"] for k in hallazgos]
        lineas = "\n".join(f"- [{k['tema']}] {k['contenido']} (Fuente: {k['fuente']})" for k in hallazgos)
        texto = f"Conocimiento de anclaje recuperado para salir del bucle de error:\n{lineas}"
        if llm_config:
            sintesis = redactar_con_llm(recipient, "En una oración explica cómo aplicar esta regla al problema, "
                                                   f"sin inventar cifras. Regla: {lineas} Problema: {contexto}")
            if sintesis:
                texto += f"\nAplicación: {sintesis.strip()}"
        return True, texto
    grounding.register_reply([ConversableAgent, None], responder_grounding, position=0)

    # --- Agente 6: Report Generator -------------------------------------------
    reportero = AssistantAgent(name="ReportGeneratorAgent", system_message=PROMPT_REPORTE, llm_config=llm_config)

    def responder_reporte(recipient, messages, sender, config):
        texto = generar_reporte(estado, recipient if llm_config else None)
        return True, texto + f"\n\n{TOKEN_FIN_AUTOGEN}"
    reportero.register_reply([ConversableAgent, None], responder_reporte, position=0)

    return usuario, especificador, coordinador, analista, validador, grounding, reportero


def seleccionar_siguiente(ultimo, groupchat):
    """Programa de conversación: combina flujo estático y decisiones dinámicas.

    Estático:  Usuario -> Coordinador -> Analista -> Validador
    Dinámico:  Validador -> Coordinador (si aprueba)
                         -> Analista    (si rechaza: corrección)
                         -> Grounding   (si rechaza 2 veces seguidas: anclaje)
               Coordinador -> Reporte    (si emite <CAMEL_TASK_DONE>)
    """
    ag = {a.name: a for a in groupchat.agents}
    msg = groupchat.messages[-1].get("content", "") if groupchat.messages else ""
    nombre = ultimo.name
    if nombre == "Usuario":
        return ag["CoordinatorAgent"]
    if nombre == "CoordinatorAgent":
        return ag["ReportGeneratorAgent"] if TOKEN_FIN_CAMEL in msg else ag["DataAnalystAgent"]
    if nombre == "DataAnalystAgent":
        return ag["ValidationAgent"]
    if nombre == "ValidationAgent":
        if ESTADO_GLOBAL.ultimo_veredicto == "APROBADO":
            return ag["CoordinatorAgent"]
        if ESTADO_GLOBAL.fallas_totales >= MAX_FALLAS_TOTALES:
            return ag["CoordinatorAgent"]
        if ESTADO_GLOBAL.fallas_consecutivas >= MAX_FALLAS_ANTES_DE_GROUNDING:
            return ag["GroundingAgent"]
        return ag["DataAnalystAgent"]
    if nombre == "GroundingAgent":
        return ag["DataAnalystAgent"]
    return None  # ReportGenerator -> fin


# =============================================================================
# 11. INFORME FINAL (Report Generator Agent)
# =============================================================================
def generar_reporte(estado, agente_llm=None):
    """Arma el informe con conclusiones y recomendaciones y lo guarda en Markdown."""
    r = estado.resultados
    faltan = [k for k in ["preparacion_eda", "brecha_competencias", "modelado",
                          "evaluacion_despliegue_monitoreo"] if k not in r]
    if faltan:  # cierre seguro si el flujo se cortó por el límite de correcciones
        texto = ("# Informe parcial - Seguimiento de Empleabilidad (Grupo 7)\n\nEl flujo se detuvo por el "
                 f"límite de correcciones. Subtareas sin validar: {faltan}.\nResultados disponibles: "
                 + _resumen_json({k: v for k, v in r.items() if not k.startswith('_')}, 3000))
        with open(os.path.join(CARPETA_SALIDAS, "reporte_final.md"), "w", encoding="utf-8") as fh:
            fh.write(texto)
        return texto
    eda, br, mo, ev = (r["preparacion_eda"], r["brecha_competencias"], r["modelado"],
                       r["evaluacion_despliegue_monitoreo"])
    t = {f["modelo"]: f for f in mo["tabla"]}
    best = t[mo["mejor_modelo"]]
    nombres = {"n_practicas": "el número de prácticas", "ingles_ord": "el nivel de inglés",
               "promedio_ponderado": "el promedio ponderado", "n_competencias": "el número de competencias",
               "n_certificaciones": "las certificaciones", "meses_practica": "los meses de práctica"}
    top_factores = ", ".join(nombres.get(f["variable"], f["variable"].replace("comp_", ""))
                             for f in ev["importancia_permutacion"][:5])
    recomendaciones = []
    for car, d in br.items():
        top = [f for f in sorted(d["tabla"], key=lambda f: -f["brecha_pp"]) if f["brecha_pp"] > 10][:3]
        recomendaciones.append(f"{car}: reforzar " + ", ".join(
            f"{f['competencia']} (brecha {f['brecha_pp']:.0f} pp)" for f in top) + ".")
    narrativa = None
    if agente_llm is not None:
        narrativa = redactar_con_llm(agente_llm, "Redacta 3 conclusiones y 3 recomendaciones (viñetas) con estas "
                                                 f"cifras, sin inventar otras: {_resumen_json({k: v for k, v in r.items() if not k.startswith('_')})}")
    md = [f"# Informe final - Seguimiento de Empleabilidad de Egresados (Grupo 7)",
          f"_Generado por ReportGeneratorAgent el {datetime.now():%d/%m/%Y %H:%M}_\n",
          "## Tarea especificada", estado.tarea_especificada, "",
          "## Resultados clave",
          f"- Egresados analizados: {eda['n_egresados']}; avisos laborales: {eda['n_ofertas']}.",
          f"- Empleo general: {eda['tasa_empleo_general']:.1%}; empleo afín en ≤ 6 meses: {eda['tasa_empleo_afin_6m']:.1%}."]
    for c, v in eda["por_carrera"].items():
        md.append(f"- {c}: empleo afín {v['tasa_empleo_afin_6m']:.1%}, mediana de inserción "
                  f"{v['mediana_meses_hasta_empleo']:.0f} meses, sueldo mediano S/ {v['mediana_salario']:,.0f}.")
    md += [f"- Mejor modelo: {mo['mejor_modelo']} (AUC-CV {best['auc_cv_media']:.3f}, AUC prueba {best['auc_test']:.3f}, "
           f"F1 {best['f1']:.3f}).",
           "- Factores más influyentes: " + ", ".join(f["variable"].replace("comp_", "") for f in ev["importancia_permutacion"][:5]) + ".",
           f"- Equidad (ratio de paridad por sexo): {ev['equidad_ratio_paridad']}; PSI máximo entre cohortes: "
           f"{max(ev['psi_cohortes'].values()):.3f}.", "",
           "## Conclusiones",
           f"1. La inserción afín temprana ({eda['tasa_empleo_afin_6m']:.1%}) es menor que el empleo general "
           f"({eda['tasa_empleo_general']:.1%}): parte de los egresados trabaja fuera de su perfil.",
           f"2. Los factores con mayor peso en el modelo son {top_factores}; todos, salvo el promedio, "
           "son modificables por la facultad mediante prácticas, idiomas y formación en herramientas.",
           "3. Las brechas más grandes entre demanda y oferta están en herramientas de análisis de datos y nube.", "",
           "## Recomendaciones"] + [f"- {x}" for x in recomendaciones] + [
           "- Convenios de prácticas desde el 7.° ciclo y meta de al menos 2 prácticas por egresado.",
           "- Certificación de inglés intermedio/avanzado como requisito de egreso progresivo.",
           "- Reentrenar el modelo cada año con la nueva cohorte y vigilar PSI > 0.2.", ""]
    if narrativa:
        md += ["## Síntesis redactada por el LLM", narrativa, ""]
    md += ["## Figuras"] + [f"- {os.path.basename(f)}" for f in estado.figuras]
    texto = "\n".join(md)
    with open(os.path.join(CARPETA_SALIDAS, "reporte_final.md"), "w", encoding="utf-8") as fh:
        fh.write(texto)
    return texto


# =============================================================================
# 12. FLUJO PRINCIPAL DE EJECUCIÓN
# =============================================================================
ESTADO_GLOBAL = None  # referencia usada por la función de selección de turnos


def main():
    global ESTADO_GLOBAL
    parser = argparse.ArgumentParser(description="SMA de seguimiento de empleabilidad de egresados (Grupo 7)")
    parser.add_argument("--modo", choices=["auto", "offline", "llm"], default="auto")
    parser.add_argument("--egresados", help="CSV de encuesta de egresados (opcional)")
    parser.add_argument("--ofertas", help="CSV de ofertas laborales (opcional)")
    parser.add_argument("--interactivo", action="store_true", help="el humano aprueba la tarea especificada")
    parser.add_argument("--solicitud", default="Quiero saber qué tan empleables son nuestros egresados "
                                                "y qué competencias deberíamos reforzar.")
    args = parser.parse_args()

    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    _estilo_graficos()
    llm_config = configurar_llm(args.modo)
    estado = Estado(usar_llm=bool(llm_config))
    ESTADO_GLOBAL = estado
    print("=" * 78)
    print(" SMA - Seguimiento de Empleabilidad de Egresados | Grupo 7 | PC4 2026-II")
    print(f" Modo: {'LLM (' + llm_config['config_list'][0]['model'] + ')' if llm_config else 'offline (Conversation Programming)'}")
    print("=" * 78)

    # FASE 1 (CRISP-ML(Q)): comprensión del negocio y de los datos
    estado.egresados_raw, estado.ofertas_raw, origen = cargar_o_generar_datos(args.egresados, args.ofertas)
    print(f"[Fase 1] Datos {origen}: {len(estado.egresados_raw)} filas de egresados, "
          f"{len(estado.ofertas_raw)} avisos.")

    agentes = construir_agentes(estado, llm_config, args.interactivo)
    usuario, especificador, coordinador, analista, validador, grounding, reportero = agentes

    # Etapa A - CAMEL Task Specifier: Usuario (UserProxyAgent) -> TaskSpecifierAgent
    print("\n[Etapa A] Especificación de la tarea (CAMEL Task Specifier)")
    chat_a = usuario.initiate_chat(especificador, message=args.solicitud, max_turns=1, silent=False)
    tarea = chat_a.chat_history[-1]["content"]
    if args.interactivo:
        ajuste = input("\n¿Apruebas la tarea especificada? (Enter = sí / escribe un ajuste): ").strip()
        if ajuste:
            tarea += f"\nAjuste del usuario: {ajuste}"

    # Etapa B - Flujo multiagente: GroupChat con selección programada de turnos
    print("\n[Etapa B] Role Playing CAMEL + GroupChat AutoGen (fases 2-6 de CRISP-ML(Q))")
    grupo = GroupChat(agents=[usuario, coordinador, analista, validador, grounding, reportero],
                      messages=[], max_round=MAX_RONDAS, speaker_selection_method=seleccionar_siguiente)
    gestor = GroupChatManager(groupchat=grupo, llm_config=False,
                              is_termination_msg=lambda m: TOKEN_FIN_AUTOGEN in str(m.get("content", "")))
    usuario.initiate_chat(gestor, message=f"Tarea especificada para el equipo:\n{tarea}", silent=False)

    # Exportación de evidencias
    conversacion = chat_a.chat_history + grupo.messages
    with open(os.path.join(CARPETA_SALIDAS, "conversacion.json"), "w", encoding="utf-8") as fh:
        json.dump(conversacion, fh, ensure_ascii=False, indent=2, default=str)
    with open(os.path.join(CARPETA_SALIDAS, "conversacion.md"), "w", encoding="utf-8") as fh:
        for k, m in enumerate(conversacion, 1):
            fh.write(f"### {k}. {m.get('name', m.get('role'))}\n\n{m.get('content')}\n\n")
    metricas = {k: v for k, v in estado.resultados.items() if not k.startswith("_")}
    metricas["guardas_camel"] = estado.eventos_guardas
    metricas["prueba_guardas"] = prueba_de_guardas()
    metricas["n_mensajes"] = len(conversacion)
    metricas["secuencia_turnos"] = [m.get("name") for m in conversacion]
    with open(os.path.join(CARPETA_SALIDAS, "metricas.json"), "w", encoding="utf-8") as fh:
        json.dump(_sin_nan(metricas), fh, ensure_ascii=False, indent=2, default=str)

    print("\n" + "=" * 78)
    print(f" Fin. Mensajes: {len(conversacion)} | Guardas: {estado.eventos_guardas}")
    print(f" Prueba de guardas CAMEL: {metricas['prueba_guardas']}")
    print(f" Salidas en ./{CARPETA_SALIDAS}/ (reporte_final.md, metricas.json, conversacion.md, figuras/)")
    print("=" * 78)


if __name__ == "__main__":
    main()
