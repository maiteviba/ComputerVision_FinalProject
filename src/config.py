"""Parámetros del proyecto. Todo lo que se ajusta está aquí."""
from pathlib import Path

# ----------------------------------------------------------------- rutas
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "Output"
CALIBRATION_FILE = OUTPUT_DIR / "camera_calibration.npz"   # lo genera calibracionCamara.ipynb
LOG_DIR = OUTPUT_DIR / "logs"

# ----------------------------------------------------------------- cámara
# Webcam: 0, 1... | DroidCam: "http://IP:4747/video/force/1280x720" | vídeo: ruta al .mp4
VIDEO_SOURCE = "http://172.20.10.1:4747/video/force/1280x720"

PROC_WIDTH = 640           # ancho (px) al que se procesa cada frame; más pequeño = más rápido

# ----------------------------------------------------------------- plantilla
# 2 hojas A4 en vertical, una junto a otra; cada hoja con 2 marcos de color -> rejilla 2x2.
# Medidas en mm, origen en la esquina superior izquierda de la hoja izquierda.
SHEET_W_MM, SHEET_H_MM = 420.0, 297.0
CELL_W_MM, CELL_H_MM = 210.0, 148.5      # cada casilla de la rejilla
ZONE_INSET_MM = 6.0                      # margen entre el borde de la casilla y el marco de color

# HSV de los marcos IMPRESOS (el papel no da el mismo color que las fichas)
ZONE_COLOR_RANGES = {
    "rojo":     [((0, 100, 80), (8, 255, 255)), ((170, 100, 80), (179, 255, 255))],
    "amarillo": [((20, 160, 120), (34, 255, 255))],
    "verde":    [((35, 60, 60), (85, 255, 255))],
    "azul":     [((90, 100, 80), (125, 255, 255))],
}
ZONE_MIN_AREA_FRAC = 0.02    # un marco ocupa al menos esta fracción de la imagen
ZONE_DETECT_FRAMES = 30      # frames seguidos con los 4 marcos quietos para fijar la plantilla
ZONE_STILL_PX = 3.0          # quieta = sus esquinas se mueven menos que esto entre frames

# ----------------------------------------------------------------- fichas
# HSV de las fichas (H 0-179, S 0-255, V 0-255). El rojo necesita dos rangos.
COLOR_RANGES = {
    "rojo":     [((0, 140, 80), (8, 255, 255)), ((170, 140, 80), (179, 255, 255))],
    "amarillo": [((20, 130, 120), (34, 255, 255))],
    "verde":    [((40, 90, 50), (85, 255, 255))],
    "azul":     [((95, 130, 50), (125, 255, 255))],
}
DRAW_COLORS = {"rojo": (40, 40, 220), "amarillo": (0, 220, 255),
               "verde": (60, 180, 60), "azul": (220, 120, 30)}     # BGR

BLUR_KSIZE = 5             # filtro gaussiano (Lab 3)
MORPH_KERNEL = 5           # apertura + cierre (Lab 3)
BACKGROUND_FRAMES = 20     # frames de la plantilla vacía para el fondo (mediana)
FG_THRESHOLD = 30          # umbral de la diferencia con el fondo (Lab 5)
MIN_AREA_MM2 = 800.0       # área de una ficha vista desde arriba
MAX_AREA_MM2 = 15000.0
HAND_MIN_AREA_FRAC = 0.01  # mano = primer plano sin color de ficha y grande
HAND_MARGIN_PX = 15        # ficha a menos de esto de la mano -> está sujeta

# ----------------------------------------------------------------- tracking (Lab 5)
MATCH_MAX_DIST_MM = 45.0   # distancia máxima detección-track
MAX_MISSING_FRAMES = 45    # frames sin ver la ficha antes de borrar su track (la tapa la mano)
MIN_HITS = 3               # detecciones para confirmar un track
STILL_FRAMES = 20          # frames quieta y sin mano para darla por colocada
STILL_RADIUS_MM = 3.0      # quieta = no se aleja más que esto de su posición media
MOVE_AWAY_MM = 12.0        # una ficha colocada que se aleja esto vuelve a moverse
DEDUP_MM = 40.0            # ficha del mismo color a menos de esto de una evaluada = la misma
KALMAN_Q_POS, KALMAN_Q_VEL, KALMAN_R = 0.1, 0.5, 2.0

# ----------------------------------------------------------------- desbloqueo por formas
# Formas: "barra2", "barra3", "barra4", "cuadrado", "L3", "L4", "T4". El color da igual.
UNLOCK_SEQUENCE = ["L3", "barra2", "L3", "barra2"]
UNLOCK_SAT_MIN = 110         # saturación mínima: fichas (vivas) frente a la mesa
UNLOCK_MIN_AREA_FRAC = 0.002
UNLOCK_STABLE_FRAMES = 30    # frames quieta y con la misma forma para aceptarla
UNLOCK_MATCH_PX = 25         # a menos de esto de una ya aceptada = la misma ficha
UNLOCK_TIMEOUT = 20.0        # s sin fichas nuevas -> se olvida la secuencia
UNLOCK_RESULT_SECONDS = 2.5  # tiempo que se muestra ACCESO DENEGADO

# Hueco dentro de una ficha: es AGUJERO si es redondo y pequeño; si no, es una MANCHA (defecto).
# Medido en los vídeos: agujeros reales con circularidad >= 0.85 y <= 3.5 % del área de la ficha;
# un papel encima de la ficha dio circularidad 0.55 y 11.5 %.
HOLE_MIN_FRAC, HOLE_MAX_FRAC = 0.004, 0.07   # tamaño de un agujero respecto a la ficha
HOLE_MIN_CIRCULARITY = 0.70                  # 4·pi·área / perímetro² (1 = círculo perfecto)
APPROX_EPS = 0.025                           # tolerancia de approxPolyDP
SOLID_RECT = 0.93                            # solidez a partir de la cual es un rectángulo

FEEDBACK_SECONDS = 2.0       # tiempo que se muestra CORRECTO / INCORRECTO

# ----------------------------------------------------------------- ampliaciones
# 1. Control de calidad:
#    - MANCHA: hueco dentro de la ficha que no es un agujero redondo (papel, suciedad...). Se
#      comprueba siempre.
#    - AGUJEROS: debe tener los de su forma. Solo se comprueba si la ficha no toca un marco de
#      su mismo color (ese trozo se pierde al restar el fondo y faltarían agujeros).
EXPECTED_HOLES = {"barra2": 2, "barra3": 3, "barra4": 4, "cuadrado": 4, "L3": 3, "L4": 4, "T4": 4}

# 2. Predicción con Kalman: aviso si la ficha va hacia una zona que no es la suya
PREDICT_FRAMES = 20          # cuántos frames se extrapola la posición (x + vx·k)
PREDICT_MIN_SPEED = 1.0      # mm/frame: más lenta que esto no se predice
