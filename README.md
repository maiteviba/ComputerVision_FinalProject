# Proyecto Final:

## Clasificador de fichas por color con visión por ordenador

Este repositorio contiene el código desarrollado para el proyecto final de la asignatura de Visión por Ordenador I.

El objetivo es construir un sistema de visión clásica que funcione en tiempo real con la cámara de un móvil (DroidCam). El sistema reconoce fichas planas con agujeros, comprueba que cada una se deja en la zona de su color y detecta las fichas defectuosas. El proyecto se divide en:

1. Calibración de la cámara con un damero, para obtener la matriz de intrínsecos, la distorsión y el error de reproyección
2. Sistema de seguridad que reconoce la forma de las fichas y solo da acceso con la secuencia correcta: L3, barra2, L3, barra2
3. Localización de la plantilla con cuatro zonas de color y cálculo de una homografía para medir en milímetros sobre la mesa
4. Detección de las fichas por color y diferencia con el fondo, seguimiento con un filtro de Kalman por ficha y evaluación de si cada ficha está en la zona de su color
5. Ampliaciones: control de calidad por número de agujeros y manchas, aviso de zona incorrecta con la predicción de Kalman y estadísticas de la sesión


## Estructura del proyecto

Código (`src/`):

- `main.py`: archivo principal. Lee la cámara, pasa por las fases (desbloqueo, plantilla, fondo y clasificación), evalúa cada ficha y muestra el resultado
- `config.py`: todos los parámetros del sistema (rangos HSV, tamaños en mm, umbrales, Kalman y secuencia de desbloqueo)
- `vision.py`: funciones de visión: calibración, color, morfología, plantilla, homografía, fondo, detección de fichas y de la mano, y formas
- `tracking.py`: filtro de Kalman de cada ficha, asociación con el algoritmo húngaro y estado de cada ficha
- `unlock.py`: desbloqueo por la secuencia de formas
- `stats.py`: estadísticas de la sesión y matriz de confusión
- `calibracionCamara.ipynb`: calibración de la cámara con el damero
- `recorrido_paso_a_paso.ipynb`: ejecuta las mismas funciones etapa por etapa sobre los vídeos grabados y genera las figuras del informe

Datos (`Data/`):

- `image0.jpeg` a `image16.jpeg`: fotos del damero usadas en la calibración
- `FotosFiguras/`: fotos de las fichas
- `videos/desbloqueo.mp4`: vídeo de prueba del desbloqueo
- `videos/clasificacion.mp4`: vídeo de prueba de la clasificación

Resultados (`Output/`):

- `camera_calibration.npz`: parámetros de la calibración (K, distorsión, tamaño de las fotos y RMS)
- `figures/`: detección de las esquinas del damero
- `secuencia/`: figuras de cada etapa generadas por el notebook paso a paso

Otros:

- `requirements.txt`: librerías necesarias


## Ejecución

El programa se ejecuta desde la carpeta `src/`. Con la cámara del móvil (la dirección de DroidCam se cambia en `VIDEO_SOURCE` de `config.py`):

```
python main.py
```

Con uno de los vídeos de prueba o con la webcam del ordenador:

```
python main.py --source ../Data/videos/desbloqueo.mp4
python main.py --source ../Data/videos/clasificacion.mp4 --skip-unlock
python main.py --source 0
```

Las fases avanzan solas:

1. Desbloqueo: se colocan las fichas una a una sobre la mesa hasta completar la secuencia
2. Plantilla: se coloca la plantilla vacía con los cuatro marcos de color a la vista y sin moverla
3. Fondo: se captura la plantilla vacía durante unos 20 frames
4. Clasificación: se colocan las fichas y el sistema indica si cada una es correcta, incorrecta o defectuosa

Teclas: `q` salir, `r` reiniciar el desbloqueo, `k` volver a detectar la plantilla y el fondo, `p` pausa y `e` mostrar u ocultar las estadísticas.

La opción `--skip-unlock` empieza directamente en la plantilla y `--no-undistort` desactiva la corrección de la distorsión. La calibración solo se aplica si las fotos del damero tienen la misma resolución que la cámara; si no, el programa lo avisa por consola y sigue sin corregir.


## Requisitos

Para ejecutar el código es necesario tener instalado Python 3 (probado con Python 3.9 y OpenCV 4.8) y las siguientes librerías:

```
opencv-python
numpy
scipy
matplotlib
```

Se pueden instalar con:

```
pip install -r requirements.txt
```

Para usar la cámara del móvil hace falta la aplicación DroidCam, con el móvil y el ordenador en la misma red.
