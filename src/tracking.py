"""Seguimiento de fichas: un filtro de Kalman por ficha (Lab 5, apartado D).

Todo en mm sobre la mesa (gracias a la homografía). Cada frame:
    1. PREDECIR  la posición de cada track con su Kalman.
    2. ASOCIAR   detecciones y tracks del mismo color (algoritmo húngaro sobre las distancias).
    3. CORREGIR  cada track con su detección; si lleva STILL_FRAMES quieto y sin la mano
                 encima, pasa a COLOCADA y se devuelve para evaluarlo.
    4. BORRAR    los tracks que llevan demasiado sin verse.
    5. CREAR     un track por cada detección sin asociar.
"""
from collections import Counter, deque
import itertools

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import config as C

MOVING, PLACED = "MOVIENDOSE", "COLOCADA"
_ids = itertools.count(1)


def make_kalman(x, y):
    """Kalman de velocidad constante como en el Lab 5: estado [x, y, vx, vy], medida [x, y]."""
    kf = cv2.KalmanFilter(4, 2)
    kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                     [0, 1, 0, 0]], np.float32)
    kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                    [0, 1, 0, 1],
                                    [0, 0, 1, 0],
                                    [0, 0, 0, 1]], np.float32)
    kf.processNoiseCov = np.diag([C.KALMAN_Q_POS, C.KALMAN_Q_POS, C.KALMAN_Q_VEL, C.KALMAN_Q_VEL]).astype(np.float32)
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * C.KALMAN_R
    kf.errorCovPost = np.eye(4, dtype=np.float32) * 10
    kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
    return kf


class Track:
    def __init__(self, det):
        self.id = next(_ids)
        self.shapes = deque([(det["shape"], det["holes"], det["stains"])], maxlen=C.STILL_FRAMES)  # votos recientes
        self.color = det["color"]
        self.kf = make_kalman(*det["center_mm"])
        self.det = det                       # última detección asociada
        self.hits, self.missing = 1, 0
        self.state = MOVING
        self.history = deque([det["center_mm"]], maxlen=C.STILL_FRAMES)   # para saber si está quieta
        self.trail = deque([det["center_px"]], maxlen=60)                 # para dibujar la trayectoria
        self.predicted = det["center_mm"]
        self.placed_mm = None
        self.result = None                   # True / False cuando se evalúa

    @property
    def shape(self):
        """(forma, agujeros, manchas) más votado en los últimos STILL_FRAMES frames: al
        colocarse, son justo los frames en que la ficha ha estado quieta."""
        return Counter(self.shapes).most_common(1)[0][0]

    @property
    def velocity(self):
        return float(self.kf.statePost[2, 0]), float(self.kf.statePost[3, 0])

    @property
    def position(self):
        return float(self.kf.statePost[0, 0]), float(self.kf.statePost[1, 0])

    def is_still(self):
        if len(self.history) < C.STILL_FRAMES:
            return False
        pts = np.array(self.history)
        return np.max(np.linalg.norm(pts - pts.mean(axis=0), axis=1)) < C.STILL_RADIUS_MM


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def update_tracks(tracks, detections):
    """Un paso del tracker. Devuelve (tracks, fichas que se acaban de colocar)."""
    placed = []
    # 1. Predecir
    for t in tracks:
        p = t.kf.predict()
        t.predicted = (float(p[0, 0]), float(p[1, 0]))

    # 2. Asociar: coste = distancia (mm) si mismo color y cerca; si no, "imposible"
    cost = np.full((len(tracks), len(detections)), 1e6)
    for i, t in enumerate(tracks):
        for j, d in enumerate(detections):
            if d["color"] == t.color:
                c = dist(t.predicted, d["center_mm"])
                if t.state == PLACED:                       # una colocada se busca en su sitio
                    c = min(c, dist(t.placed_mm, d["center_mm"]))
                if c <= C.MATCH_MAX_DIST_MM:
                    cost[i, j] = c
    rows, cols = linear_sum_assignment(cost) if cost.size else ([], [])
    matches = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < 1e6]

    # 3. Corregir y actualizar el estado
    for i, j in matches:
        t, d = tracks[i], detections[j]
        t.kf.correct(np.array([[d["center_mm"][0]], [d["center_mm"][1]]], np.float32))
        t.det, t.hits, t.missing = d, t.hits + 1, 0
        t.shapes.append((d["shape"], d["holes"], d["stains"]))
        t.history.append(d["center_mm"])
        t.trail.append(d["center_px"])
        if t.hits < C.MIN_HITS:
            continue
        if t.state == MOVING and t.is_still() and not d["near_hand"]:
            t.state, t.placed_mm = PLACED, tuple(np.mean(t.history, axis=0))
            placed.append(t)
        elif t.state == PLACED and dist(d["center_mm"], t.placed_mm) > C.MOVE_AWAY_MM:
            t.state, t.placed_mm, t.result = MOVING, None, None      # la han vuelto a coger

    # 4. Borrar los perdidos (y los no confirmados que desaparecen enseguida: ruido)
    matched = {i for i, _ in matches}
    for i, t in enumerate(tracks):
        if i not in matched:
            t.missing += 1
    tracks = [t for t in tracks if t.missing <= (C.MAX_MISSING_FRAMES if t.hits >= C.MIN_HITS else 2)]

    # 5. Crear tracks nuevos
    used = {j for _, j in matches}
    tracks += [Track(d) for j, d in enumerate(detections) if j not in used]
    return tracks, placed
