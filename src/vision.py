"""Funciones de visión del proyecto, sacadas de los laboratorios.

    Lab 1  -> color_mask           (HSV + inRange + bitwise_or)
    Lab 2  -> load_calibration, undistort_maps
    Lab 3  -> clean_mask           (gaussiano, apertura y cierre)
    Lab 4  -> find_template, template_homography, to_mm   (contornos + homografía)
    Lab 5  -> make_background, foreground                 (diferencia con un fondo)
    Formas -> describe_shape, classify_shape, count_holes, find_shapes (contornos con jerarquía)
"""
import cv2
import numpy as np

import config as C


# ============================================================ Lab 2: calibración
def load_calibration(path):
    """Carga K, los coeficientes de distorsión y el tamaño (ancho, alto) de las fotos del damero,
    guardados por calibracionCamara.ipynb."""
    if not path.exists():
        return None
    data = np.load(path)
    return data["K"], data["dist"], tuple(int(v) for v in data["image_size"])


def undistort_maps(K, dist, frame_size):
    """Mapas para corregir la distorsión (se calculan una vez; luego cv2.remap en cada frame)."""
    return cv2.initUndistortRectifyMap(K, dist, None, K, frame_size, cv2.CV_16SC2)


# ============================================================ Labs 1 y 3: color y morfología
def to_hsv(frame):
    blurred = cv2.GaussianBlur(frame, (C.BLUR_KSIZE, C.BLUR_KSIZE), 0)
    return blurred, cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)


def color_mask(hsv, ranges):
    """Unión de las máscaras inRange de todos los rangos de un color (el rojo tiene dos)."""
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for light, dark in ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(light), np.array(dark)))
    return mask


def clean_mask(mask, k=C.MORPH_KERNEL):
    """Apertura (quita puntos sueltos) y cierre (rellena huecos)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


# ============================================================ Plantilla y homografía
def order_corners(pts):
    """Ordena 4 puntos: sup-izq, sup-dcha, inf-dcha, inf-izq."""
    pts = np.float32(pts).reshape(4, 2)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def find_template(frame):
    """Esquinas (px) del marco de cada color. Devuelve {color: 4 esquinas} con los que encuentra.

    El marco es un anillo, así que su contorno EXTERIOR es el rectángulo de la zona.
    """
    _, hsv = to_hsv(frame)
    min_area = C.ZONE_MIN_AREA_FRAC * frame.shape[0] * frame.shape[1]
    corners = {}
    for color, ranges in C.ZONE_COLOR_RANGES.items():
        mask = clean_mask(color_mask(hsv, ranges), 7)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < min_area:
            continue
        poly = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(poly) != 4:
            poly = cv2.boxPoints(cv2.minAreaRect(c))
        corners[color] = order_corners(poly)
    return corners


def template_homography(corners):
    """Homografía imagen -> mm con las 16 esquinas de los 4 marcos.

    La casilla de cada marco (fila, columna) se deduce de la posición de su centro, así
    que da igual qué color esté en cada sitio. Devuelve H y el rectángulo (mm) de cada zona.
    """
    centers = {c: p.mean(axis=0) for c, p in corners.items()}
    by_y = sorted(corners, key=lambda c: centers[c][1])
    img_pts, mm_pts, zones = [], [], {}
    for row in range(2):
        for col, color in enumerate(sorted(by_y[2 * row:2 * row + 2], key=lambda c: centers[c][0])):
            x0, y0 = col * C.CELL_W_MM + C.ZONE_INSET_MM, row * C.CELL_H_MM + C.ZONE_INSET_MM
            x1, y1 = (col + 1) * C.CELL_W_MM - C.ZONE_INSET_MM, (row + 1) * C.CELL_H_MM - C.ZONE_INSET_MM
            zones[color] = (x0, y0, x1, y1)
            img_pts += corners[color].tolist()
            mm_pts += [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    H, _ = cv2.findHomography(np.float32(img_pts), np.float32(mm_pts), cv2.RANSAC, 5.0)
    return H, zones


def to_mm(points, H):
    pts = np.float32(points).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def zone_at(p_mm, zones):
    """Color de la zona que contiene el punto (mm), o None."""
    for color, (x0, y0, x1, y1) in zones.items():
        if x0 <= p_mm[0] <= x1 and y0 <= p_mm[1] <= y1:
            return color
    return None


# ============================================================ Lab 5: fondo de referencia
def make_background(frames):
    """Fondo = mediana de varios frames de la plantilla vacía (suavizados).

    Se usa un fondo FIJO y no MOG2: MOG2 mete en el fondo lo que se queda quieto y una
    ficha colocada desaparecería a los pocos segundos.
    """
    blurred = [cv2.GaussianBlur(f, (C.BLUR_KSIZE, C.BLUR_KSIZE), 0) for f in frames]
    return np.median(np.stack(blurred), axis=0).astype(np.uint8)


def foreground(blurred, background):
    """Primer plano = píxeles que cambian respecto al fondo (absdiff, máximo de los 3 canales)."""
    b, g, r = cv2.split(cv2.absdiff(blurred, background))
    diff = cv2.max(cv2.max(b, g), r)          # cv2.max es mucho más rápido que .max(axis=2) de NumPy
    _, fg = cv2.threshold(diff, C.FG_THRESHOLD, 255, cv2.THRESH_BINARY)
    return cv2.dilate(fg, np.ones((5, 5), np.uint8))


def background_color_masks(background):
    """Máscara de cada color en el fondo (los marcos), algo engordada.
    Se resta a las máscaras de las fichas para que un marco nunca parezca una ficha."""
    hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
    return {c: cv2.dilate(color_mask(hsv, r), np.ones((7, 7), np.uint8)) for c, r in C.COLOR_RANGES.items()}


# ============================================================ Detección de fichas por color
def detect_pieces(frame, H, background, bg_masks):
    """Fichas de la plantilla: color AND primer plano AND NOT color del fondo.

    Devuelve (detecciones, máscaras por color, máscara de la mano). Cada detección es un dict
    con color, contorno, centro en px y en mm y si la mano la está tocando.
    """
    blurred, hsv = to_hsv(frame)
    fg = foreground(blurred, background)
    masks, detections = {}, []
    any_color = np.zeros(hsv.shape[:2], np.uint8)
    for color, ranges in C.COLOR_RANGES.items():
        mask = color_mask(hsv, ranges)
        any_color = cv2.bitwise_or(any_color, mask)
        mask = cv2.bitwise_and(mask, fg)
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(bg_masks[color]))
        masks[color] = clean_mask(mask)
        # RETR_CCOMP: los hijos de cada contorno son sus agujeros (como en find_shapes)
        contours, hierarchy = cv2.findContours(masks[color], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for k, cnt in enumerate(contours):
            if hierarchy[0][k][3] != -1 or cv2.contourArea(cnt) < 30:    # agujero o ruido
                continue
            area_mm = cv2.contourArea(to_mm(cnt, H))
            if not (C.MIN_AREA_MM2 <= area_mm <= C.MAX_AREA_MM2):
                continue
            M = cv2.moments(cnt)
            center = (M["m10"] / M["m00"], M["m01"] / M["m00"])
            holes, stains = count_holes(contours, hierarchy[0], k)
            detections.append({"color": color, "contour": cnt, "center_px": center,
                               "center_mm": tuple(to_mm([center], H)[0]),
                               "holes": holes, "stains": stains,
                               "shape": classify_shape(describe_shape(cnt, holes))})
    hand = hand_mask(fg, any_color)
    near = cv2.dilate(hand, np.ones((2 * C.HAND_MARGIN_PX + 1,) * 2, np.uint8))
    for d in detections:
        x, y, w, h = cv2.boundingRect(d["contour"])
        piece = np.zeros((h, w), np.uint8)
        cv2.drawContours(piece, [d["contour"] - (x, y)], -1, 255, -1)
        d["near_hand"] = cv2.countNonZero(cv2.bitwise_and(piece, near[y:y + h, x:x + w])) > 0
    return detections, masks, hand


def hand_mask(fg, any_color):
    """Mano = primer plano SIN color de ficha (piel, manga, sombra) que además es grande."""
    hand = cv2.bitwise_and(fg, cv2.bitwise_not(any_color))
    hand = cv2.morphologyEx(hand, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(hand)
    keep = np.zeros(n, np.uint8)                # tabla: 255 para las regiones grandes
    keep[1:][stats[1:, cv2.CC_STAT_AREA] >= C.HAND_MIN_AREA_FRAC * hand.size] = 255
    return keep[labels]


# ============================================================ Formas (desbloqueo)
def describe_shape(contour, holes):
    """Descriptores invariantes a posición, giro y escala."""
    area = cv2.contourArea(contour)
    solidity = area / max(cv2.contourArea(cv2.convexHull(contour)), 1e-6)   # 1 = rectángulo
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    elongation = max(w, h) / max(min(w, h), 1e-6)                           # lado largo / corto
    approx = cv2.approxPolyDP(contour, C.APPROX_EPS * cv2.arcLength(contour, True), True)
    return {"area": area, "solidity": solidity, "elongation": elongation,
            "vertices": len(approx), "holes": holes, "approx": approx}


def classify_shape(d):
    """barra2/3/4, cuadrado, L3, L4 o T4 a partir de los descriptores."""
    if d["solidity"] >= C.SOLID_RECT:                           # rectángulo macizo
        if d["elongation"] < 1.3:
            return "cuadrado"
        n = d["holes"] if d["holes"] in (2, 3, 4) else int(round(d["elongation"]))
        return f"barra{min(max(n, 2), 4)}"
    if d["elongation"] < 1.25:                                  # con esquina: L o T
        return "L3"
    return "T4" if d["vertices"] >= 8 else "L4"


def count_holes(contours, hierarchy, i):
    """Huecos del contorno i (sus hijos en la jerarquía de RETR_CCOMP), separados en:
        agujeros: redondos y pequeños (circularidad = 4·pi·área / perímetro²)
        manchas:  el resto de huecos de tamaño apreciable (papel, suciedad... = defecto)
    """
    area = cv2.contourArea(contours[i])
    holes, stains, child = 0, 0, hierarchy[i][2]
    while child != -1:
        a = cv2.contourArea(contours[child])
        circularity = 4 * np.pi * a / max(cv2.arcLength(contours[child], True) ** 2, 1e-6)
        if a >= C.HOLE_MIN_FRAC * area:
            if a <= C.HOLE_MAX_FRAC * area and circularity >= C.HOLE_MIN_CIRCULARITY:
                holes += 1
            else:
                stains += 1
        child = hierarchy[child][0]
    return holes, stains


def find_shapes(mask, min_area):
    """Fichas de una máscara binaria con su forma. RETR_CCOMP: los hijos son los agujeros."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]
    H, W = mask.shape
    pieces = []
    for i, c in enumerate(contours):
        area = cv2.contourArea(c)
        if hierarchy[i][3] != -1 or area < min_area:             # es un agujero o es ruido
            continue
        x, y, w, h = cv2.boundingRect(c)
        if x <= 4 or y <= 4 or x + w >= W - 4 or y + h >= H - 4:  # toca el borde: se ve a medias
            continue
        d = describe_shape(c, count_holes(contours, hierarchy, i)[0])
        M = cv2.moments(c)
        d.update(contour=c, center=(M["m10"] / M["m00"], M["m01"] / M["m00"]), shape=classify_shape(d))
        pieces.append(d)
    return pieces
