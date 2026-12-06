"""Utilidades de dibujo OpenCV compartidas por la vista 2D del Modo 2.

Texto con fondo, rectángulos y polígonos translúcidos, semáforos y cajas de
detección. ``cv2.putText`` no dibuja tildes ni eñes: :func:`texto` las
translitera.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING

import cv2
import numpy as np

from config import settings

if TYPE_CHECKING:
    from src.vision.detector import Detection

FUENTE = cv2.FONT_HERSHEY_SIMPLEX
FUENTE_TITULO = cv2.FONT_HERSHEY_DUPLEX


# ---------------------------------------------------------------------------
# Utilidades de dibujo compartidas
# ---------------------------------------------------------------------------
def ascii_seguro(cadena: str) -> str:
    """Quita tildes/eñes y reemplaza flechas para ``cv2.putText``."""
    cadena = cadena.replace("→", "->").replace("←", "<-")
    normalizada = unicodedata.normalize("NFKD", cadena)
    return normalizada.encode("ascii", "ignore").decode("ascii")


def color_luz(luz: str) -> tuple[int, int, int]:
    """Color BGR de una luz (``VERDE``, ``AMARILLO``, ``ROJO``)."""
    return settings.COLOR_LUZ.get(luz, settings.COLOR_LUZ["APAGADO"])


def tamano_texto(
    cadena: str, escala: float = 0.5, grosor: int = 1, fuente: int = FUENTE
) -> tuple[int, int]:
    """``(ancho, alto)`` en píxeles del texto."""
    (ancho, alto), _base = cv2.getTextSize(ascii_seguro(cadena), fuente, escala, grosor)
    return ancho, alto


def texto(
    img: np.ndarray,
    cadena: str,
    org: tuple[int, int],
    escala: float = 0.5,
    color: tuple[int, int, int] = settings.COLOR_TEXTO,
    grosor: int = 1,
    fondo: tuple[int, int, int] | None = None,
    padding: int = 3,
    fuente: int = FUENTE,
) -> int:
    """Dibuja texto (opcionalmente sobre un rectángulo) y devuelve su ancho.

    ``org`` es la esquina inferior-izquierda de la línea base, como en OpenCV.
    """
    limpio = ascii_seguro(cadena)
    (ancho, alto), base = cv2.getTextSize(limpio, fuente, escala, grosor)
    x, y = int(org[0]), int(org[1])
    if fondo is not None:
        cv2.rectangle(
            img,
            (x - padding, y - alto - padding),
            (x + ancho + padding, y + base + padding - 1),
            fondo,
            -1,
        )
    cv2.putText(img, limpio, (x, y), fuente, escala, color, grosor, cv2.LINE_AA)
    return ancho


def rect_transparente(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float = 0.5,
) -> None:
    """Rectángulo relleno con opacidad ``alpha`` (in-place)."""
    x1, y1 = max(0, p1[0]), max(0, p1[1])
    x2, y2 = min(img.shape[1], p2[0]), min(img.shape[0], p2[1])
    if x2 <= x1 or y2 <= y1:
        return
    zona = img[y1:y2, x1:x2]
    capa = np.empty_like(zona)
    capa[:] = color
    cv2.addWeighted(capa, alpha, zona, 1.0 - alpha, 0, dst=zona)


def poligono_transparente(
    img: np.ndarray,
    puntos: Sequence[tuple[int, int]],
    color: tuple[int, int, int],
    alpha: float = 0.18,
    borde: int = 2,
) -> None:
    """Polígono translúcido con borde sólido (in-place)."""
    contorno = np.asarray(puntos, dtype=np.int32).reshape((-1, 1, 2))
    capa = img.copy()
    cv2.fillPoly(capa, [contorno], color)
    cv2.addWeighted(capa, alpha, img, 1.0 - alpha, 0, dst=img)
    if borde > 0:
        cv2.polylines(img, [contorno], True, color, borde, cv2.LINE_AA)


def dibujar_semaforo(
    img: np.ndarray,
    centro: tuple[int, int],
    luz: str,
    escala: float = 1.0,
    horizontal: bool = False,
) -> tuple[int, int, int, int]:
    """Dibuja un semáforo de 3 luces con la activa encendida.

    Returns:
        Caja ``(x1, y1, x2, y2)`` ocupada por la carcasa.
    """
    radio = max(3, int(9 * escala))
    sep = int(radio * 2.5)
    largo, corto = sep * 3, int(radio * 2.8)
    cx, cy = centro
    if horizontal:
        x1, y1, x2, y2 = (
            cx - largo // 2,
            cy - corto // 2,
            cx + largo // 2,
            cy + corto // 2,
        )
    else:
        x1, y1, x2, y2 = (
            cx - corto // 2,
            cy - largo // 2,
            cx + corto // 2,
            cy + largo // 2,
        )
    cv2.rectangle(img, (x1, y1), (x2, y2), (25, 25, 25), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (90, 90, 90), 1)
    orden = ("ROJO", "AMARILLO", "VERDE")
    for i, nombre in enumerate(orden):
        desplazamiento = (i - 1) * sep
        punto = (cx + desplazamiento, cy) if horizontal else (cx, cy + desplazamiento)
        if nombre == luz:
            cv2.circle(img, punto, radio + 2, color_luz(nombre), -1, cv2.LINE_AA)
            cv2.circle(img, punto, radio - 2, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.circle(
                img, punto, radio, settings.COLOR_LUZ["APAGADO"], -1, cv2.LINE_AA
            )
    return x1, y1, x2, y2


def dibujar_detecciones(
    img: np.ndarray,
    detecciones: Sequence[Detection],
    escala_x: float = 1.0,
    escala_y: float = 1.0,
    mostrar_conf: bool = True,
    fuente_escala: float = 0.4,
) -> None:
    """Bboxes ``car`` en verde y ``bus`` en azul con ID, confianza y km/h."""
    for det in detecciones:
        x1, y1, x2, y2 = det.bbox
        p1 = (int(x1 * escala_x), int(y1 * escala_y))
        p2 = (int(x2 * escala_x), int(y2 * escala_y))
        color = (
            settings.COLOR_BUS
            if det.clase == settings.CLASE_BUS
            else settings.COLOR_AUTO
        )
        cv2.rectangle(img, p1, p2, color, 2)
        etiqueta = f"#{det.track_id}" if det.track_id is not None else det.clase
        if mostrar_conf:
            etiqueta += f" {det.clase} {det.conf:.2f}"
        if det.velocidad_kmh > 0.5:
            etiqueta += f" {det.velocidad_kmh:.0f}km/h"
        texto(
            img,
            etiqueta,
            (p1[0] + 2, p1[1] - 4),
            fuente_escala,
            (0, 0, 0),
            fondo=color,
            padding=2,
        )
