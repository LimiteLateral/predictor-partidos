"""Configuración central del proyecto: rutas, ligas, cortes temporales y semillas.

Todas las decisiones que fijan la validación temporal viven aquí, para que
ningún script las cambie por su cuenta.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data"
CRUDOS = DATOS / "raw"
MANUAL = DATOS / "manual"
PROCESADOS = DATOS / "processed"
DB_PATH = DATOS / "predictor.duckdb"
MODELOS = RAIZ / "modelos"
REPORTES = RAIZ / "reportes"

# Fuente principal: base integrada de football-data.co.uk publicada por xgabora en GitHub.
URL_PARTIDOS = (
    "https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data-2000-2025/main/data/Matches.csv"
)

# Ligas: código de football-data -> nombre
LIGAS = {
    "E0": "Premier League",
    "SP1": "LaLiga",
    "I1": "Serie A",
    "D1": "Bundesliga",
    "F1": "Ligue 1",
}

# Temporadas (año de inicio). 2000 = 2000/01.
TEMP_INICIO = 2007          # calentamiento de estados desde 2007/08 (7 temporadas completas en la base)
TEMP_ENTRENA_INI = 2014     # 2014/15
TEMP_ENTRENA_FIN = 2023     # 2023/24
TEMP_VALIDA = 2024          # 2024/25: parada temprana, selección de modelo y umbral
TEMP_PRUEBA = 2025          # 2025/26: prueba única
TEMP_VIVO = 2026            # 2026/27: solo demostración (no se evalúa)

# Amplitud hacia atrás (v1.1). Cada modelo elige con cuántas temporadas estima sus parámetros mediante
# un estudio de origen móvil: se pronostican 2022/23, 2023/24 y 2024/25, cada una solo con datos previos,
# y se aplica una regla declarada antes de ver los resultados (predictor/amplitud.py). La configuración
# de la v1.0 es la base: una alternativa la reemplaza solo si gana con claridad. La prueba no participa.
VENTANAS_ESTUDIO = (3, 5, 7, 10)    # temporadas hacia atrás que se prueban
VIDA_MEDIA_TEMPORADAS = 3.0         # variante ponderada: 10 temporadas con peso 0,5^(antigüedad / 3)
ORIGENES = (2022, 2023, 2024)       # temporadas pronosticadas en el estudio
TEMP_MIN_ENTRENA = 2009             # ninguna ventana empieza antes: 2007/08 y 2008/09 solo calientan estados
BASE_V10 = {"M2": 5, "M1": 5, "M3": 3}  # temporadas elegidas en la v1.0 (base de la regla)
MAX_TEMPORADAS = 5                  # ventana de la búsqueda del bosque y de los controles (Elo, Dixon–Coles)
ALFA_REGLA = 0.10                   # nivel de la prueba de Diebold–Mariano en la regla

SEMILLA = 2026

# Resultado ordenado: 0 = visita, 1 = empate, 2 = local (orden para el logit ordinal)
# En las tablas de probabilidades se usa siempre el orden (pL, pE, pV).
MAX_GOLES = 10  # matriz de marcadores de 0 a 10 goles
