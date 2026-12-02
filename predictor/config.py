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

# Amplitud hacia atrás: cada modelo estima sus parámetros con a lo más 5 temporadas.
# Cuántas (3 o 5) se elige por modelo sin mirar la prueba (validación 2024/25 o pliegues por temporada).
VENTANAS_ENTRENA = [3, 5]
MAX_TEMPORADAS = 5

SEMILLA = 2026

# Resultado ordenado: 0 = visita, 1 = empate, 2 = local (orden para el logit ordinal)
# En las tablas de probabilidades se usa siempre el orden (pL, pE, pV).
MAX_GOLES = 10  # matriz de marcadores de 0 a 10 goles
