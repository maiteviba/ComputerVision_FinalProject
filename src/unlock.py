"""Sistema de seguridad: desbloqueo por la FORMA de las fichas (el color da igual).

Sobre la mesa, sin plantilla, se van dejando fichas una a una. Una ficha NUEVA que se
queda quieta y con la misma forma UNLOCK_STABLE_FRAMES frames se añade a la secuencia.
Con 4 fichas: CONCEDIDO si coincide con config.UNLOCK_SEQUENCE, DENEGADO si no (no se
dice cuál falló). La secuencia se olvida tras DENEGADO, tras UNLOCK_TIMEOUT s sin fichas
nuevas o con la tecla r.
"""
import cv2
import numpy as np

import config as C
from vision import find_shapes

READING, GRANTED, DENIED = "LEYENDO", "CONCEDIDO", "DENEGADO"


def segment_pieces(frame):
    """Fichas = píxeles muy saturados (la mesa no lo es) + apertura. Devuelve HSV y máscara."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, C.UNLOCK_SAT_MIN, 60), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return hsv, mask


def near(p, others, r=C.UNLOCK_MATCH_PX):
    return any(np.hypot(p[0] - o[0], p[1] - o[1]) < r for o in others)


class Unlock:
    def __init__(self):
        self.sequence = []
        self.state = READING
        self.used = []           # fichas ya contadas: [centro, frames sin verla]
        self.pieces = []         # fichas del último frame (para dibujar)
        self.cand, self.count = None, 0    # ficha nueva que se está mirando y frames que lleva quieta
        self.t_last = self.t_result = None

    def forget(self):
        """Empieza otra secuencia; las fichas que siguen en la mesa no se vuelven a contar."""
        self.sequence, self.state = [], READING
        self.cand, self.count = None, 0

    def update(self, frame, now):
        _, mask = segment_pieces(frame)
        self.pieces = find_shapes(mask, C.UNLOCK_MIN_AREA_FRAC * mask.size)
        if self.state == GRANTED:
            return self.state
        if self.state == DENIED:
            if now - self.t_result > C.UNLOCK_RESULT_SECONDS:
                self.forget()
            return self.state
        if self.sequence and now - self.t_last > C.UNLOCK_TIMEOUT:
            self.forget()

        # Fichas ya contadas: se sigue su posición; si dejan de verse 30 frames, se olvidan
        for u in self.used:
            close = [p["center"] for p in self.pieces if near(p["center"], [u[0]], 2 * C.UNLOCK_MATCH_PX)]
            if close:
                u[0] = min(close, key=lambda c: np.hypot(c[0] - u[0][0], c[1] - u[0][1]))
                u[1] = 0
            else:
                u[1] += 1
        self.used = [u for u in self.used if u[1] < 30]

        # Fichas nuevas = lejos de las ya contadas. Se mira la más cercana a la candidata.
        new = [p for p in self.pieces if not near(p["center"], [u[0] for u in self.used])]
        if not new:
            self.cand, self.count = None, 0
            return self.state
        ref = self.cand[0] if self.cand else new[0]["center"]
        p = min(new, key=lambda q: np.hypot(q["center"][0] - ref[0], q["center"][1] - ref[1]))
        if self.cand and p["shape"] == self.cand[1] and near(p["center"], [self.cand[0]], 5):
            self.count += 1
        else:
            self.cand, self.count = (p["center"], p["shape"]), 1

        if self.count >= C.UNLOCK_STABLE_FRAMES:          # aceptada
            self.used.append([p["center"], 0])
            self.sequence.append(p["shape"])
            self.cand, self.count = None, 0
            self.t_last = now
            if len(self.sequence) == len(C.UNLOCK_SEQUENCE):
                self.state = GRANTED if self.sequence == C.UNLOCK_SEQUENCE else DENIED
                self.t_result = now
        return self.state

    def draw(self, frame):
        for p in self.pieces:
            col = (150, 150, 150) if near(p["center"], [u[0] for u in self.used]) else (0, 255, 255)
            cv2.drawContours(frame, [p["approx"]], -1, col, 2)
            put_text(frame, p["shape"], (int(p["center"][0]) - 25, int(p["center"][1])), 0.6, col)
        n, size, gap = len(C.UNLOCK_SEQUENCE), 34, 10
        x0 = (frame.shape[1] - (n * size + (n - 1) * gap)) // 2
        for i in range(n):          # una casilla por ficha de la contraseña (rellena = ya leída)
            x = x0 + i * (size + gap)
            cv2.rectangle(frame, (x, 50), (x + size, 50 + size), (255, 255, 255), -1 if i < len(self.sequence) else 2)
        msg, col = {READING: (f"BLOQUEADO: coloca las fichas ({len(self.sequence)}/{n})", (255, 255, 255)),
                    GRANTED: ("ACCESO CONCEDIDO", (0, 200, 0)),
                    DENIED: ("ACCESO DENEGADO", (0, 0, 255))}[self.state]
        put_text(frame, msg, (15, frame.shape[0] - 20), 0.7, col)
        return frame


def put_text(img, msg, org, scale=0.7, color=(255, 255, 255)):
    """Texto con borde negro para que se lea sobre cualquier fondo."""
    cv2.putText(img, msg, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, msg, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
