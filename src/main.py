"""Clasificador de fichas por color en tiempo real.

    python main.py                                    # cámara de config.VIDEO_SOURCE (DroidCam)
    python main.py --source 0                         # webcam
    python main.py --source ../data/clasificacion.mp4 --skip-unlock --record ../Output/demo.mp4

Fases (se pasa de una a otra sola):
    1. DESBLOQUEO     fichas sobre la mesa, sin plantilla; se reconoce su FORMA (unlock.py)
    2. PLANTILLA      los 4 marcos visibles y quietos -> homografía imagen -> mm
    3. FONDO          mediana de varios frames de la plantilla vacía
    4. CLASIFICACION  detección por color + Kalman; al colocarse, ¿está en su zona?

Teclas: q salir | r reiniciar el desbloqueo | k volver a detectar la plantilla | p pausa | e estadística
"""
import argparse
import csv
import threading
import time

import cv2
import numpy as np

import config as C
from tracking import PLACED, dist, update_tracks
from unlock import GRANTED, Unlock, put_text
from stats import draw_stats, print_stats
from vision import (background_color_masks, detect_pieces, find_template, load_calibration,
                    make_background, template_homography, to_mm, undistort_maps, zone_at)

DESBLOQUEO, PLANTILLA, FONDO, CLASIFICACION = "DESBLOQUEO", "PLANTILLA", "FONDO", "CLASIFICACION"


class LatestFrame:
    """Lee la cámara en un hilo aparte y guarda solo el ÚLTIMO frame.

    Con DroidCam por wifi, cap.read() devuelve los frames en cola: si el programa tarda un poco
    más que la cámara, se acumula retraso y la imagen va "por detrás". Así siempre se procesa
    lo que está viendo la cámara ahora. (Con un vídeo grabado no se usa: hay que leerlos todos.)
    """

    def __init__(self, cap):
        self.cap, self.frame, self.ok, self.new = cap, None, True, threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.ok:
            self.ok, frame = self.cap.read()
            if self.ok:
                self.frame = frame
                self.new.set()

    def read(self):
        self.new.wait(timeout=2.0)          # espera a que llegue un frame nuevo
        self.new.clear()
        return self.ok and self.frame is not None, self.frame


def touches_frame(t, bg_masks):
    """¿Toca la ficha un marco de su mismo color? Entonces se ve recortada y no se puede
    comprobar su calidad (le faltarían agujeros)."""
    piece = np.zeros(bg_masks[t.color].shape, np.uint8)
    cv2.drawContours(piece, [t.det["contour"]], -1, 255, -1)
    piece = cv2.dilate(piece, np.ones((9, 9), np.uint8))
    return cv2.countNonZero(cv2.bitwise_and(piece, bg_masks[t.color])) > 0


def evaluate(t, zones, bg_masks, evaluated, writer, seconds):
    """¿Está la ficha en la zona de su color y sin defectos? Devuelve (texto, color BGR) o None.

    `evaluated` guarda las fichas ya evaluadas que siguen en la plantilla: si es la misma
    (mismo color, cerca y en la misma zona; p. ej. la mano la ha empujado o el tracker la
    ha perdido un momento), no se vuelve a contar.
    """
    zone = zone_at(t.placed_mm, zones)
    if not (0 <= t.placed_mm[0] <= C.SHEET_W_MM and 0 <= t.placed_mm[1] <= C.SHEET_H_MM):
        return None                                          # fuera de las hojas
    prev = next((e for e in evaluated if e["color"] == t.color and dist(e["pos"], t.placed_mm) < C.DEDUP_MM), None)
    if prev is not None and prev["zone"] == zone:
        prev["pos"], t.result = t.placed_mm, prev["ok"]
        return None
    if prev is not None:
        evaluated.remove(prev)                               # ha cambiado de zona: se evalúa otra vez

    # Control de calidad: manchas siempre; agujeros solo si la ficha se ve entera
    shape, holes, stains = t.shape
    checked = not touches_frame(t, bg_masks)
    missing = checked and holes != C.EXPECTED_HOLES.get(shape, holes)
    defect = stains > 0 or missing
    t.result = (zone == t.color) and not defect
    evaluated.append({"color": t.color, "pos": t.placed_mm, "zone": zone, "ok": t.result})
    writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), t.id, t.color, shape, holes, stains,
                     "si" if checked else "no", int(defect), round(t.placed_mm[0], 1), round(t.placed_mm[1], 1),
                     zone, int(t.result), round(seconds, 1)])
    name = f"{t.color} {shape}"
    if stains:
        return f"DEFECTUOSA: {name} con mancha", (0, 0, 255)
    if missing:
        return f"DEFECTUOSA: {name} ({holes} agujeros)", (0, 0, 255)
    if t.result:
        return f"CORRECTO: {name}", (0, 200, 0)
    return f"INCORRECTO: {name} en zona {zone or 'ninguna'}", (0, 0, 255)


def warn_prediction(out, t, zones):
    """Ampliación: Kalman como PREDICCIÓN. Mientras la ficha se mueve se extrapola su
    posición PREDICT_FRAMES frames (x + vx·k, y + vy·k); si va a una zona que no es la
    de su color, se avisa ANTES de soltarla."""
    vx, vy = t.velocity
    if np.hypot(vx, vy) < C.PREDICT_MIN_SPEED:
        return
    x, y = t.position
    target = zone_at((x + vx * C.PREDICT_FRAMES, y + vy * C.PREDICT_FRAMES), zones)
    if target is not None and target != t.color:
        px, py = np.int32(t.det["center_px"])
        put_text(out, "ZONA INCORRECTA!", (int(px) - 60, int(py) + 30), 0.55, (0, 0, 255))


def draw(frame, H, zones, corners, tracks, stats, feedback):
    out = frame.copy()
    for color, pts in corners.items():                       # zonas
        cv2.polylines(out, [pts.astype(np.int32)], True, C.DRAW_COLORS[color], 2)
    for t in tracks:                                         # fichas
        if t.hits < C.MIN_HITS:
            continue
        col = (255, 255, 255) if t.result is None else (0, 220, 0) if t.result else (0, 0, 255)
        if t.missing == 0:                                   # bounding box girada (minAreaRect)
            box = np.int32(cv2.boxPoints(cv2.minAreaRect(t.det["contour"])))
            cv2.polylines(out, [box], True, col, 3 if t.state == PLACED else 1)
        cv2.polylines(out, [np.int32(t.trail)], False, C.DRAW_COLORS[t.color], 1)
        px = to_mm([t.position], np.linalg.inv(H))[0]        # posición estimada por Kalman
        cv2.circle(out, (int(px[0]), int(px[1])), 4, (255, 0, 255), -1)
        x, y = np.int32(t.det["center_px"])
        put_text(out, f"#{t.id} {t.color} {t.shape[0]}" + (" [colocada]" if t.state == PLACED else "")
                 + (" MANCHA" if t.shape[2] else ""),
                 (x + 10, y - 10), 0.45, col)
        if t.state != PLACED and t.missing == 0:
            warn_prediction(out, t, zones)
    ok, bad = stats["ok"], stats["bad"]
    put_text(out, f"piezas: {ok + bad}  ok: {ok}  mal: {bad}  acierto: {100 * ok / max(ok + bad, 1):.0f}%",
             (10, 28), 0.5, (0, 255, 0))
    if feedback:
        put_text(out, feedback[0], (10, out.shape[0] - 20), 0.55, feedback[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=C.VIDEO_SOURCE, help="índice de cámara, URL o vídeo")
    ap.add_argument("--skip-unlock", action="store_true", help="empezar ya desbloqueado")
    ap.add_argument("--no-undistort", action="store_true")
    ap.add_argument("--record", help="guardar el vídeo de salida (.mp4)")
    args = ap.parse_args()

    source = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la fuente de vídeo: {args.source}")
    is_file = isinstance(source, str) and not source.startswith("http")
    reader = cap if is_file else LatestFrame(cap)
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_idx = 0
    clock = (lambda: frame_idx / fps_video) if is_file else time.time   # tiempo del vídeo o real

    calib = None if args.no_undistort else load_calibration(C.CALIBRATION_FILE)
    maps = None

    phase = PLANTILLA if args.skip_unlock else DESBLOQUEO
    unlock, t_granted = Unlock(), None
    streak, last_corners = 0, None                 # plantilla: frames seguidos quieta
    bg_frames = []
    tracks, evaluated, feedback = [], [], None
    stats = {"ok": 0, "bad": 0}
    records = []                                   # estadística: una entrada por ficha evaluada
    first_seen = {}                                # id de ficha -> momento en que apareció
    show_stats = False
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = C.LOG_DIR / f"session_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_file = open(log_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(log_file)
    writer.writerow(["timestamp", "track_id", "color", "shape", "holes", "stains", "qc_checked", "defect",
                     "x_mm", "y_mm", "zone", "correct", "seconds"])
    out_video, paused, fps, t_prev = None, False, 0.0, time.time()
    window_size = None

    while True:
        if not paused:
            ok, frame = reader.read()
            if not ok:
                break
            frame_idx += 1
            if calib is not None:                  # Lab 2: corrección de la distorsión
                if maps is None:
                    maps = undistort_maps(*calib, (frame.shape[1], frame.shape[0]))
                frame = cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)
            if window_size is None:                # la ventana se muestra al tamaño ORIGINAL de la cámara
                window_size = (frame.shape[1], frame.shape[0])
                cv2.namedWindow("Clasificador", cv2.WINDOW_NORMAL)    # ventana redimensionable
                cv2.resizeWindow("Clasificador", *window_size)
            if frame.shape[1] > C.PROC_WIDTH:      # se procesa a menor resolución: 4 veces menos píxeles
                scale = C.PROC_WIDTH / frame.shape[1]
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            view = frame.copy()

            if phase == DESBLOQUEO:
                if unlock.update(frame, clock()) == GRANTED:
                    t_granted = t_granted or clock()
                    if clock() - t_granted > 2.0:
                        phase = PLANTILLA
                view = unlock.draw(view)

            elif phase == PLANTILLA:
                corners = find_template(frame)
                if len(corners) == 4:
                    pts = np.concatenate([corners[c] for c in sorted(corners)])
                    still = last_corners is not None and np.max(np.linalg.norm(pts - last_corners, axis=1)) < C.ZONE_STILL_PX
                    streak = streak + 1 if still else 0
                    last_corners = pts
                else:
                    streak, last_corners = 0, None
                if streak >= C.ZONE_DETECT_FRAMES:
                    H, zones = template_homography(corners)
                    phase = FONDO
                msg = f"Plantilla vacia: {len(corners)}/4 marcos, quieta {streak}/{C.ZONE_DETECT_FRAMES}"
                put_text(view, msg, (10, view.shape[0] - 20), 0.5, (0, 200, 255))

            elif phase == FONDO:
                bg_frames.append(frame)
                if len(bg_frames) == C.BACKGROUND_FRAMES:
                    background = make_background(bg_frames)
                    bg_masks = background_color_masks(background)
                    phase = CLASIFICACION
                put_text(view, "Capturando fondo (plantilla vacia)", (10, view.shape[0] - 20), 0.5, (0, 0, 255))

            else:
                detections, _, _ = detect_pieces(frame, H, background, bg_masks)
                tracks, placed = update_tracks(tracks, detections)
                for t in tracks:
                    first_seen.setdefault(t.id, clock())
                for t in placed:
                    seconds = clock() - first_seen[t.id]   # desde que apareció hasta que se colocó
                    msg = evaluate(t, zones, bg_masks, evaluated, writer, seconds)
                    if msg:
                        stats["ok" if t.result else "bad"] += 1
                        records.append({"color": t.color, "zone": zone_at(t.placed_mm, zones),
                                        "ok": t.result, "seconds": seconds,
                                        "shape": t.shape[0], "defect": msg[0].startswith("DEFECTUOSA")})
                        feedback = (*msg, clock() + C.FEEDBACK_SECONDS)
                        print(f"[{frame_idx}] {msg[0]}")
                if feedback and clock() > feedback[2]:
                    feedback = None
                view = draw(frame, H, zones, corners, tracks, stats, feedback)
                if show_stats:
                    view = draw_stats(cv2.resize(frame, window_size), records)   # a tamaño de ventana: cabe entero

            now = time.time()                       # FPS reales (media móvil)
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1 / max(now - t_prev, 1e-6)
            t_prev = now
            put_text(view, f"FPS: {fps:.1f}", (view.shape[1] - 110, 55), 0.5)

            if args.record:
                if out_video is None:
                    video_size = (view.shape[1], view.shape[0])
                    out_video = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), fps_video,
                                                (view.shape[1], view.shape[0]))
                out_video.write(cv2.resize(view, video_size) if view.shape[1::-1] != video_size else view)

        cv2.imshow("Clasificador", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            unlock, t_granted, phase = Unlock(), None, DESBLOQUEO
        elif key == ord("k"):                       # se ha movido la cámara o la plantilla
            streak, last_corners, bg_frames, tracks, phase = 0, None, [], [], PLANTILLA
        elif key == ord("p"):
            paused = not paused
        elif key == ord("e"):                       # estadística de la sesión
            show_stats = not show_stats

    if not is_file:
        reader.ok = False
    cap.release()
    if out_video is not None:
        out_video.release()
    log_file.close()
    cv2.destroyAllWindows()
    print(f"Fase final: {phase} | desbloqueo leído: {unlock.sequence}")
    print(f"Fichas evaluadas: {stats['ok'] + stats['bad']}  correctas: {stats['ok']}  "
          f"incorrectas: {stats['bad']}  -> {log_path}")
    if records:                                   # estadística: por consola y como imagen
        print_stats(records)
        img_path = C.OUTPUT_DIR / f"estadistica_{time.strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(str(img_path), draw_stats(cv2.resize(view, window_size), records))   # sobre la última imagen
        print("Panel guardado en", img_path)


if __name__ == "__main__":
    main()