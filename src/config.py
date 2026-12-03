from pathlib import Path

# Rutas --------------------------------------
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "Output"
CALIBRATION_FILE = OUTPUT_DIR / "camera_calibration.npz" 

# Cámara --------------------------------------
VIDEO_SOURCE = "http://172.20.10.1:4747/video/force/1280x720"
PROC_WIDTH = 640           # ancho (px) al que se procesa cada frame; más pequeño = más rápido

# Fondo --------------------------------------
SHEET_W_MM, SHEET_H_MM = 420.0, 297.0
CELL_W_MM, CELL_H_MM = 210.0, 148.5      # cada casilla de la rejilla
ZONE_INSET_MM = 6.0                      # margen entre el borde de la casilla y el marco de color

# Marcos --------------------------------------
ZONE_COLOR_RANGES = {
    "rojo":     [((0, 100, 80), (8, 255, 255)), ((170, 100, 80), (179, 255, 255))],
    "amarillo": [((20, 160, 120), (34, 255, 255))],
    "verde":    [((35, 60, 60), (85, 255, 255))],
    "azul":     [((90, 100, 80), (125, 255, 255))],
}
ZONE_MIN_AREA_FRAC = 0.02    
ZONE_DETECT_FRAMES = 30      # frames seguidos con los 4 marcos quietos para fijar la plantilla
ZONE_STILL_PX = 3.0          # mínimo movimiento entre frames de las esquinas para determinarse como quieto

# Fichas --------------------------------------
COLOR_RANGES = {
    "rojo":     [((0, 140, 80), (8, 255, 255)), ((170, 140, 80), (179, 255, 255))],
    "amarillo": [((20, 130, 120), (34, 255, 255))],
    "verde":    [((40, 90, 50), (85, 255, 255))],
    "azul":     [((95, 130, 50), (125, 255, 255))],
}
DRAW_COLORS = {"rojo": (40, 40, 220), "amarillo": (0, 220, 255),
               "verde": (60, 180, 60), "azul": (220, 120, 30)}     # BGR

BLUR_KSIZE = 5             # filtro gaussiano 
MORPH_KERNEL = 5           # apertura + cierre 
BACKGROUND_FRAMES = 20     
FG_THRESHOLD = 30          # umbral de la diferencia con el fondo
MIN_AREA_MM2 = 800.0       # área de una ficha vista desde arriba
MAX_AREA_MM2 = 15000.0
HAND_MIN_AREA_FRAC = 0.01  # mano = primer plano sin color de ficha y grande
HAND_MARGIN_PX = 15        # ficha a menos de esto de la mano -> está sujeta

# Tracking --------------------------------------
MATCH_MAX_DIST_MM = 45.0   # distancia máxima detección-track
MAX_MISSING_FRAMES = 45   
MIN_HITS = 3               # detecciones para confirmar un track
STILL_FRAMES = 20          # frames quieta y sin mano para darla por colocada
STILL_RADIUS_MM = 3.0      
MOVE_AWAY_MM = 12.0        # una ficha colocada que se aleja esto vuelve a moverse
DEDUP_MM = 40.0            # mínima distancia entre fichas del mismo color para considerarse distinta
KALMAN_Q_POS, KALMAN_Q_VEL, KALMAN_R = 0.1, 0.5, 2.0

# Desbloqueo --------------------------------------
UNLOCK_SEQUENCE = ["L3", "barra2", "L3", "barra2"]
UNLOCK_SAT_MIN = 110         
UNLOCK_MIN_AREA_FRAC = 0.002
UNLOCK_STABLE_FRAMES = 30    
UNLOCK_MATCH_PX = 25         
UNLOCK_TIMEOUT = 20.0        # tiempo sin fichas nuevas para olvidar la secuencia
UNLOCK_RESULT_SECONDS = 2.5  

# Hueco dentro de una ficha: es AGUJERO si es redondo y pequeño; si no, es una MANCHA (defecto).
HOLE_MIN_FRAC, HOLE_MAX_FRAC = 0.004, 0.07   # tamaño de un agujero respecto a la ficha
HOLE_MIN_CIRCULARITY = 0.70                  
APPROX_EPS = 0.025                           # tolerancia de approxPolyDP
SOLID_RECT = 0.93                            # solidez a partir de la cual es un rectángulo

FEEDBACK_SECONDS = 2.0       # tiempo que se muestra CORRECTO / INCORRECTO

# Ampliaciones --------------------------------------
    # 1. Control de calidad:
EXPECTED_HOLES = {"barra2": 2, "barra3": 3, "barra4": 4, "cuadrado": 4, "L3": 3, "L4": 4, "T4": 4}

    # 2. Predicción con Kalman
PREDICT_FRAMES = 20          
PREDICT_MIN_SPEED = 1.0      
