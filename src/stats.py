"""Estadística de la sesión (ampliación).

Cada ficha evaluada se guarda como un registro: {"color", "zone", "ok", "seconds"}
  - color:   color de la ficha
  - zone:    zona donde se ha dejado (None = fuera de las zonas)
  - ok:      True si la zona es la de su color
  - seconds: tiempo desde que apareció la ficha hasta que se colocó

Con esos registros se calcula:
  - totales y porcentaje de acierto;
  - aciertos y errores por color;
  - tiempo medio por ficha;
  - matriz de confusión: filas = color de la ficha, columnas = zona donde se dejó.
    La diagonal son los aciertos; lo demás, los errores (y en qué zona se cometen).
"""
import cv2
import numpy as np

import config as C

COLORS = list(C.COLOR_RANGES)                 # rojo, amarillo, verde, azul
ZONES = COLORS + [None]                       # None = fuera de las zonas


def summary(records):
    """Totales, acierto, tiempo medio y resultados por color."""
    n = len(records)
    ok = sum(r["ok"] for r in records)
    by_color = {c: {"ok": sum(r["ok"] for r in records if r["color"] == c),
                    "bad": sum(not r["ok"] for r in records if r["color"] == c)} for c in COLORS}
    times = [r["seconds"] for r in records]
    return {"total": n, "ok": ok, "bad": n - ok, "accuracy": 100 * ok / max(n, 1),
            "mean_time": float(np.mean(times)) if times else 0.0, "by_color": by_color}


def confusion(records):
    """Matriz de confusión: M[i, j] = fichas de color COLORS[i] dejadas en la zona ZONES[j]."""
    M = np.zeros((len(COLORS), len(ZONES)), int)
    for r in records:
        M[COLORS.index(r["color"]), ZONES.index(r["zone"])] += 1
    return M


def print_stats(records):
    """Resumen por consola (al salir del programa)."""
    s, M = summary(records), confusion(records)
    print("\n===== Estadística de la sesión =====")
    print(f"Fichas: {s['total']}   correctas: {s['ok']}   incorrectas: {s['bad']}   "
          f"acierto: {s['accuracy']:.0f} %   tiempo medio por ficha: {s['mean_time']:.1f} s")
    for c, v in s["by_color"].items():
        print(f"  {c:9s} ok: {v['ok']}   mal: {v['bad']}")
    print("\nMatriz de confusión (filas: color de la ficha, columnas: zona donde se dejó)")
    print(" " * 10 + "".join(f"{z or 'fuera':>9s}" for z in ZONES))
    for c, row in zip(COLORS, M):
        print(f"{c:>10s}" + "".join(f"{v:9d}" for v in row))


def draw_stats(frame, records):
    """Panel con la estadística encima de la imagen (tecla e en main.py)."""
    s, M = summary(records), confusion(records)
    out = (frame * 0.25).astype(np.uint8)                    # oscurecer la imagen de fondo
    white, green, red, grey = (255, 255, 255), (0, 220, 0), (60, 60, 255), (170, 170, 170)

    def text(msg, x, y, scale=0.5, color=white):
        cv2.putText(out, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    text("ESTADISTICA DE LA SESION", 15, 30, 0.7)
    # text(f"Fichas: {s['total']}   ok: {s['ok']}   mal: {s['bad']}   acierto: {s['accuracy']:.0f}%", 15, 60)
    # text(f"Tiempo medio por ficha: {s['mean_time']:.1f} s", 15, 85)

    # Aciertos por color: barra verde (ok) + barra roja (mal)
    y = 115
    for c in COLORS:
        v = s["by_color"][c]
        text(c, 15, y + 12, 0.45, C.DRAW_COLORS[c])
        x = 100
        for count, col in ((v["ok"], green), (v["bad"], red)):
            cv2.rectangle(out, (x, y), (x + 18 * count, y + 14), col, -1)
            x += 18 * count
        text(f"{v['ok']} ok / {v['bad']} mal", x + 8, y + 12, 0.4, grey)
        y += 24

    # Matriz de confusión
    y += 20
    text("Matriz de confusion (filas: ficha, columnas: zona)", 15, y, 0.45)
    cell, x0, y0 = 44, 100, y + 30
    for j, z in enumerate(ZONES):
        text((z or "fuera")[:5], x0 + j * cell + 3, y0 - 8, 0.38, C.DRAW_COLORS.get(z, grey))
    for i, c in enumerate(COLORS):
        text(c, 15, y0 + i * cell + 27, 0.45, C.DRAW_COLORS[c])
        for j, z in enumerate(ZONES):
            x, yy = x0 + j * cell, y0 + i * cell
            v = M[i, j]
            fill = (0, 120, 0) if (v and c == z) else (0, 0, 150) if v else (40, 40, 40)
            cv2.rectangle(out, (x, yy), (x + cell - 4, yy + cell - 4), fill, -1)
            text(str(v), x + 14, yy + 27, 0.55)
    text("e: volver", 15, out.shape[0] - 15, 0.45, grey)
    return out
