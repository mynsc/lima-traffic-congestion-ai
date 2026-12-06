"""Modo 2: simulación animada 2D de una intersección (vista cenital).

Escena
------
* **Avenida A (vertical)** y **Avenida B (horizontal)** con **2 carriles por
  sentido** (8 carriles en total, tránsito por la derecha como en Perú)::

      A_NS: Norte -> Sur   (mitad oeste de la Av. A, baja)
      A_SN: Sur -> Norte   (mitad este de la Av. A, sube)
      B_OE: Oeste -> Este  (mitad sur de la Av. B, va a la derecha)
      B_EO: Este -> Oeste  (mitad norte de la Av. B, va a la izquierda)

  En cada sentido, el carril **exterior** (derecho) permite recto o giro a la
  derecha y el **interior** (izquierdo), recto o giro a la izquierda.
* Señalización: doble línea amarilla central, líneas blancas discontinuas
  entre carriles del mismo sentido, líneas de pare, pasos de cebra en los 4
  accesos y flechas de maniobra por carril.
* Ambientación urbana: veredas con bordillos redondeados, manzanas con
  edificios (techos, tragaluces, aires acondicionados, terrazas y sombras),
  parques con árboles y arbustos, y paraderos de bus. Todo lo estático se
  dibuja **una sola vez** en un buffer base al iniciar.

Semáforo
--------
:class:`FourPhaseController`: 4 fases exclusivas, una por sentido
(``VERDE_NS -> ... -> AMARILLO_EO``). Cuando un sentido está en verde o
amarillo, los otros 3 están en rojo. Cada sentido tiene su ROI (sus 2
carriles antes de la línea de pare) y su semáforo etiquetado.

Tráfico
-------
Llegadas de Poisson por sentido. Cada vehículo sigue un **trayecto**: un
carril recto o, si gira, su carril hasta la línea de pare, una **curva
Bézier cúbica** dentro del cruce y el carril destino de la otra avenida.
La velocidad objetivo es ``min(v_max, v_curva, sqrt(2 * dec * libre))``,
donde ``libre`` es la distancia al vehículo que va delante en cualquiera de
los carriles que ocupa (también el carril destino mientras gira) o a la
línea de pare si su luz no lo deja pasar. Así forman colas, respetan a los
que se incorporan y no se superponen. Nadie entra al cruce mientras lo ocupa
un vehículo de otro sentido.

Cámara
------
El mundo (``SIM_MUNDO_ANCHO x SIM_MUNDO_ALTO``) es más grande que el
viewport. Zoom con la rueda o ``+``/``-`` (0.7x a 2.4x), paneo arrastrando con
el clic izquierdo o con las flechas, y ``C``/``0`` para centrar. La cámara solo
transforma el mundo (calles, vehículos, ROIs, cajas y semáforos); el panel
lateral queda fijo y nítido.

Detección (encuadre estricto)
-----------------------------
Cada frame se dibuja una **capa limpia** del mundo (fondo estático +
vehículos). :class:`CalibratedSceneDetector` le resta el fondo vacío, de modo
que árboles, edificios, pasos de cebra, líneas y semáforos nunca generan
cajas. Las cajas se ajustan a cada carrocería, incluso rotada en los giros, y
se dibujan en coordenadas del mundo, así que se transforman con la cámara.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import settings
from src.controller.traffic_logic import (
    Conteo,
    EstadoCuatroFases,
    FourPhaseController,
    Luz,
)
from src.database.repository import TrafficRepository
from src.simulation.renderer import (
    FUENTE_TITULO,
    color_luz,
    dibujar_detecciones,
    dibujar_semaforo,
    rect_transparente,
    tamano_texto,
    texto,
)
from src.vision.detector import (
    BBox,
    CalibratedSceneDetector,
    Detection,
    VehicleDetector,
)
from src.vision.tracker import ROISnapshotTracker

logger = logging.getLogger(__name__)

VENTANA_MODO2: str = "Smart Traffic Lima - Modo 2: Simulacion 2D"

# Paleta de la escena (BGR).
COLOR_ASFALTO: tuple[int, int, int] = (74, 72, 70)
COLOR_VEREDA: tuple[int, int, int] = (190, 194, 197)
COLOR_VEREDA_JUNTA: tuple[int, int, int] = (176, 180, 183)
COLOR_BORDILLO: tuple[int, int, int] = (140, 144, 148)
COLOR_SUELO_MANZANA: tuple[int, int, int] = (208, 214, 216)
COLOR_CESPED: tuple[int, int, int] = (96, 168, 112)
COLOR_CESPED_OSCURO: tuple[int, int, int] = (82, 150, 98)
COLOR_ARBOL: tuple[int, int, int] = (52, 120, 62)
COLOR_ARBOL_CLARO: tuple[int, int, int] = (80, 160, 92)
COLOR_SENDERO: tuple[int, int, int] = (170, 198, 214)
COLOR_SOMBRA: tuple[int, int, int] = (150, 156, 160)
COLOR_LINEA_AMARILLA: tuple[int, int, int] = (0, 200, 240)
COLOR_LINEA_BLANCA: tuple[int, int, int] = (235, 235, 235)
COLOR_INTERMITENTE: tuple[int, int, int] = (0, 175, 255)
COLORES_TECHO: tuple[tuple[int, int, int], ...] = (
    (178, 186, 196),
    (150, 170, 196),
    (186, 176, 160),
    (160, 180, 170),
    (196, 186, 182),
    (140, 156, 170),
)
COLOR_FUERA_MUNDO: tuple[int, int, int] = (40, 42, 46)

UMBRAL_ESPERA_PX_S: float = 8.0  # bajo esta velocidad el vehículo "espera"
UMBRAL_COLA_KMH: float = 5.0
KAPPA_BEZIER: float = 0.5523  # aproximación de un cuarto de elipse

RECTO: str = "RECTO"
DERECHA: str = "DERECHA"
IZQUIERDA: str = "IZQUIERDA"

ESCENARIOS_TECLA: dict[int, str] = {
    ord("1"): "BAJO",
    ord("2"): "MEDIO",
    ord("3"): "INTENSO",
    ord("4"): "ASIMETRICO",
}
TECLAS_ZOOM_MAS: tuple[int, ...] = (ord("+"), ord("="))
TECLAS_ZOOM_MENOS: tuple[int, ...] = (ord("-"), ord("_"))
TECLAS_CENTRAR: tuple[int, ...] = (ord("c"), ord("C"), ord("0"))
# Códigos de flechas de cv2.waitKeyEx: Windows, Linux (GTK/Qt) y macOS.
FLECHAS: dict[int, tuple[int, int]] = {
    2424832: (-1, 0),
    2490368: (0, -1),
    2555904: (1, 0),
    2621440: (0, 1),
    65361: (-1, 0),
    65362: (0, -1),
    65363: (1, 0),
    65364: (0, 1),
    63234: (-1, 0),
    63232: (0, -1),
    63235: (1, 0),
    63233: (0, 1),
}
# Sentido destino de cada giro (el carril destino es el exterior si gira a
# la derecha y el interior si gira a la izquierda).
DESTINO_GIRO: dict[tuple[str, str], str] = {
    (settings.FLUJO_A_NS, DERECHA): settings.FLUJO_B_EO,
    (settings.FLUJO_A_NS, IZQUIERDA): settings.FLUJO_B_OE,
    (settings.FLUJO_A_SN, DERECHA): settings.FLUJO_B_OE,
    (settings.FLUJO_A_SN, IZQUIERDA): settings.FLUJO_B_EO,
    (settings.FLUJO_B_OE, DERECHA): settings.FLUJO_A_NS,
    (settings.FLUJO_B_OE, IZQUIERDA): settings.FLUJO_A_SN,
    (settings.FLUJO_B_EO, DERECHA): settings.FLUJO_A_SN,
    (settings.FLUJO_B_EO, IZQUIERDA): settings.FLUJO_A_NS,
}

Vec = tuple[float, float]


# ---------------------------------------------------------------------------
# Geometría: carriles y trayectos
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Carril:
    """Carril recto que atraviesa todo el mundo en un sentido.

    ``s`` es la distancia recorrida desde el borde del mundo por donde entra.
    """

    id: str
    flujo: str
    exterior: bool
    origen: Vec
    direccion: tuple[int, int]
    longitud: float
    s_centro: float

    @property
    def s_pare(self) -> float:
        """Posición de la línea de pare (inicio de la zona de giro)."""
        return self.s_centro - settings.SIM_RADIO_CRUCE

    @property
    def s_salida(self) -> float:
        """Posición donde el carril sale de la zona de giro (lado opuesto)."""
        return self.s_centro + settings.SIM_RADIO_CRUCE

    def punto(self, s: float) -> Vec:
        """Coordenadas del mundo a la distancia ``s``."""
        return (
            self.origen[0] + self.direccion[0] * s,
            self.origen[1] + self.direccion[1] * s,
        )

    @property
    def angulo(self) -> float:
        """Rumbo del carril en radianes (coordenadas de imagen)."""
        return math.atan2(self.direccion[1], self.direccion[0])


def construir_carriles() -> dict[str, Carril]:
    """Crea los 8 carriles (2 por sentido) a partir de ``settings``."""
    cx, cy = settings.SIM_CENTRO
    ancho, alto = settings.SIM_MUNDO_ANCHO, settings.SIM_MUNDO_ALTO
    carriles: dict[str, Carril] = {}
    for indice in range(settings.SIM_CARRILES_POR_SENTIDO):
        desplazamiento = settings.SIM_SEPARACION_CENTRAL + settings.SIM_ANCHO_CARRIL * (
            indice + 0.5
        )
        exterior = indice == settings.SIM_CARRILES_POR_SENTIDO - 1
        sufijo = "ext" if exterior else "int"
        definiciones = (
            (settings.FLUJO_A_NS, (cx - desplazamiento, 0.0), (0, 1), alto, cy),
            (
                settings.FLUJO_A_SN,
                (cx + desplazamiento, float(alto)),
                (0, -1),
                alto,
                alto - cy,
            ),
            (settings.FLUJO_B_OE, (0.0, cy + desplazamiento), (1, 0), ancho, cx),
            (
                settings.FLUJO_B_EO,
                (float(ancho), cy - desplazamiento),
                (-1, 0),
                ancho,
                ancho - cx,
            ),
        )
        for flujo, origen, direccion, longitud, s_centro in definiciones:
            identificador = f"{flujo}_{sufijo}"
            carriles[identificador] = Carril(
                identificador,
                flujo,
                exterior,
                origen,
                direccion,
                float(longitud),
                float(s_centro),
            )
    return carriles


def carril_de(carriles: dict[str, Carril], flujo: str, exterior: bool) -> Carril:
    """Carril exterior o interior de un sentido."""
    return carriles[f"{flujo}_{'ext' if exterior else 'int'}"]


class Trayecto:
    """Recorrido de un vehículo: recto, o carril + curva Bézier + carril destino.

    La posición del vehículo es ``d``: distancia recorrida por su frente a lo
    largo del trayecto completo.
    """

    MUESTRAS_CURVA = 48

    def __init__(
        self, origen: Carril, maniobra: str, destino: Carril | None = None
    ) -> None:
        self.origen = origen
        self.maniobra = maniobra
        self.destino = destino
        self.s_giro = origen.s_pare
        if maniobra == RECTO or destino is None:
            self.long_curva = 0.0
            self.s_union = 0.0
            self.total = origen.longitud
            self.v_curva = math.inf
            self._puntos = np.zeros((0, 2))
            self._acumulado = np.zeros(0)
            return
        p0 = np.array(origen.punto(self.s_giro))
        p3 = np.array(destino.punto(destino.s_salida))
        d0 = np.array(origen.direccion, dtype=float)
        d1 = np.array(destino.direccion, dtype=float)
        delta = p3 - p0
        a, b = abs(float(delta @ d0)), abs(float(delta @ d1))
        p1 = p0 + d0 * KAPPA_BEZIER * a
        p2 = p3 - d1 * KAPPA_BEZIER * b
        t = np.linspace(0.0, 1.0, self.MUESTRAS_CURVA)[:, None]
        puntos = (
            (1 - t) ** 3 * p0
            + 3 * (1 - t) ** 2 * t * p1
            + 3 * (1 - t) * t**2 * p2
            + t**3 * p3
        )
        tramos = np.hypot(*np.diff(puntos, axis=0).T)
        self._puntos = puntos
        self._acumulado = np.concatenate([[0.0], np.cumsum(tramos)])
        self.long_curva = float(self._acumulado[-1])
        self.s_union = destino.s_salida
        self.total = self.s_giro + self.long_curva + (destino.longitud - self.s_union)
        radio = (a + b) / 2.0
        self.v_curva = math.sqrt(settings.SIM_ACEL_LATERAL * max(radio, 1.0))

    @property
    def gira(self) -> bool:
        """``True`` si el trayecto incluye un giro."""
        return self.destino is not None and self.maniobra != RECTO

    @property
    def fin_curva(self) -> float:
        """Distancia ``d`` donde termina la curva."""
        return self.s_giro + self.long_curva

    def pose(self, d: float) -> tuple[float, float, float]:
        """``(x, y, rumbo)`` del punto del trayecto a la distancia ``d``."""
        if not self.gira or d <= self.s_giro:
            x, y = self.origen.punto(d)
            return x, y, self.origen.angulo
        assert self.destino is not None
        if d >= self.fin_curva:
            x, y = self.destino.punto(self.s_union + d - self.fin_curva)
            return x, y, self.destino.angulo
        u = d - self.s_giro
        i = int(np.searchsorted(self._acumulado, u, side="right")) - 1
        i = max(0, min(i, len(self._acumulado) - 2))
        tramo = self._acumulado[i + 1] - self._acumulado[i]
        f = (u - self._acumulado[i]) / tramo if tramo > 0 else 0.0
        p_a, p_b = self._puntos[i], self._puntos[i + 1]
        x, y = p_a + (p_b - p_a) * f
        return float(x), float(y), math.atan2(p_b[1] - p_a[1], p_b[0] - p_a[0])

    def ocupacion(self, d: float, largo: float) -> list[tuple[str, float]]:
        """Carriles que ocupa el vehículo y su posición de frente en cada uno.

        Mientras gira ocupa a la vez su carril de origen (virtualmente, para
        que los de atrás mantengan distancia) y su carril destino (con una
        posición que se acerca al punto de unión), así los vehículos del
        carril destino y los que se incorporan se respetan mutuamente.
        """
        if not self.gira or d <= self.s_giro:
            return [(self.origen.id, d)]
        assert self.destino is not None
        entradas: list[tuple[str, float]] = []
        if d <= self.fin_curva + largo:
            entradas.append((self.origen.id, d))
        entradas.append((self.destino.id, self.s_union + d - self.fin_curva))
        return entradas


def construir_rois(carriles: dict[str, Carril]) -> dict[str, list[tuple[int, int]]]:
    """ROI por sentido: sus 2 carriles, ``SIM_LONGITUD_ROI`` antes del pare."""
    rois: dict[str, list[tuple[int, int]]] = {}
    media = settings.SIM_ANCHO_CARRIL / 2
    for flujo in settings.FLUJOS:
        interior = carril_de(carriles, flujo, exterior=False)
        exterior = carril_de(carriles, flujo, exterior=True)
        inicio = interior.punto(interior.s_pare - settings.SIM_LONGITUD_ROI)
        fin = interior.punto(interior.s_pare + 4)
        if interior.direccion[0] == 0:
            xs = (interior.origen[0], exterior.origen[0])
            x1, x2 = min(xs) - media, max(xs) + media
            y1, y2 = sorted((inicio[1], fin[1]))
        else:
            ys = (interior.origen[1], exterior.origen[1])
            y1, y2 = min(ys) - media, max(ys) + media
            x1, x2 = sorted((inicio[0], fin[0]))
        x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
        rois[flujo] = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return rois


# ---------------------------------------------------------------------------
# Cámara (zoom + paneo)
# ---------------------------------------------------------------------------
class Camara:
    """Transformación mundo -> viewport con zoom acotado y bordes del mundo."""

    def __init__(
        self,
        mundo: tuple[int, int] = (settings.SIM_MUNDO_ANCHO, settings.SIM_MUNDO_ALTO),
        vista: tuple[int, int] = (settings.SIM_ANCHO, settings.SIM_ALTO),
    ) -> None:
        self.mundo = mundo
        self.vista = vista
        self.reiniciar()

    def reiniciar(self) -> None:
        """Vista centrada en el cruce con zoom 1.0x (teclas ``C`` / ``0``)."""
        self.zoom = 1.0
        self.centro_x = float(settings.SIM_CENTRO[0])
        self.centro_y = float(settings.SIM_CENTRO[1])
        self._limitar()

    @staticmethod
    def _limitar_eje(valor: float, media: float, total: float) -> float:
        if 2 * media >= total:
            return total / 2.0
        return min(max(valor, media), total - media)

    def _limitar(self) -> None:
        self.zoom = max(settings.SIM_ZOOM_MIN, min(settings.SIM_ZOOM_MAX, self.zoom))
        media_x = self.vista[0] / (2.0 * self.zoom)
        media_y = self.vista[1] / (2.0 * self.zoom)
        self.centro_x = self._limitar_eje(self.centro_x, media_x, self.mundo[0])
        self.centro_y = self._limitar_eje(self.centro_y, media_y, self.mundo[1])

    @property
    def origen(self) -> Vec:
        """Esquina superior izquierda visible, en coordenadas del mundo."""
        return (
            self.centro_x - self.vista[0] / (2.0 * self.zoom),
            self.centro_y - self.vista[1] / (2.0 * self.zoom),
        )

    def a_mundo(self, px: float, py: float) -> Vec:
        """Píxel del viewport -> coordenadas del mundo."""
        ox, oy = self.origen
        return ox + px / self.zoom, oy + py / self.zoom

    def acercar(self, factor: float, ancla: Vec | None = None) -> None:
        """Multiplica el zoom manteniendo fijo el punto bajo ``ancla``."""
        ancla = ancla or (self.vista[0] / 2.0, self.vista[1] / 2.0)
        antes = self.a_mundo(*ancla)
        self.zoom *= factor
        self._limitar()
        despues = self.a_mundo(*ancla)
        self.centro_x += antes[0] - despues[0]
        self.centro_y += antes[1] - despues[1]
        self._limitar()

    def mover(self, dx_px: float, dy_px: float) -> None:
        """Desplaza la vista ``(dx, dy)`` píxeles de pantalla."""
        self.centro_x += dx_px / self.zoom
        self.centro_y += dy_px / self.zoom
        self._limitar()

    def proyectar(self, mundo_img: np.ndarray) -> np.ndarray:
        """Recorta y escala el mundo al viewport (una sola ``warpAffine``)."""
        ox, oy = self.origen
        matriz = np.float32(
            [[self.zoom, 0, -ox * self.zoom], [0, self.zoom, -oy * self.zoom]]
        )
        interpolacion = cv2.INTER_AREA if self.zoom < 1.0 else cv2.INTER_LINEAR
        return cv2.warpAffine(
            mundo_img,
            matriz,
            self.vista,
            flags=interpolacion,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=COLOR_FUERA_MUNDO,
        )


# ---------------------------------------------------------------------------
# Vehículos y métricas
# ---------------------------------------------------------------------------
@dataclass
class Vehiculo:
    """Vehículo simulado (verdad de terreno; el HUD usa las detecciones)."""

    id: int
    flujo: str
    clase: str
    largo: float
    ancho: float
    color: tuple[int, int, int]
    v_max: float
    trayecto: Trayecto
    d: float = 0.0
    v: float = 0.0
    espera: float = 0.0
    cruzo: bool = False

    @property
    def maniobra(self) -> str:
        """``RECTO``, ``DERECHA`` o ``IZQUIERDA``."""
        return self.trayecto.maniobra


@dataclass
class EstadisticaModo:
    """Acumulados de un modo de control para la comparativa en pantalla."""

    cruces: int = 0
    espera_total: float = 0.0
    tiempo: float = 0.0

    @property
    def espera_promedio(self) -> float:
        """Segundos de espera promedio de los vehículos que cruzaron."""
        return self.espera_total / self.cruces if self.cruces else 0.0

    @property
    def vehiculos_por_min(self) -> float:
        """Vehículos atendidos por minuto en este modo."""
        return self.cruces * 60.0 / self.tiempo if self.tiempo > 1.0 else 0.0


@dataclass
class MetricasFlujo:
    """Métricas instantáneas de un sentido calculadas desde las detecciones."""

    autos: int = 0
    buses: int = 0
    en_cola: int = 0
    vel_kmh: float = 0.0
    vel_px_s: float = 0.0


@dataclass
class MetricasEspera:
    """Tiempos de espera de los vehículos de un sentido que ya cruzaron."""

    esperas: list[float] = field(default_factory=list)

    @property
    def espera_promedio(self) -> float:
        """Media de los últimos 50 tiempos de espera."""
        ultimos = self.esperas[-50:]
        return sum(ultimos) / len(ultimos) if ultimos else 0.0


def _poligono_local(
    centro: Vec, rumbo: float, u1: float, u2: float, v1: float, v2: float
) -> np.ndarray:
    """Rectángulo rotado en coordenadas locales (u adelante, v a la derecha)."""
    fx, fy = math.cos(rumbo), math.sin(rumbo)
    rx, ry = -fy, fx
    cx, cy = centro
    esquinas = [(u1, v1), (u2, v1), (u2, v2), (u1, v2)]
    return np.array(
        [[cx + fx * u + rx * v, cy + fy * u + ry * v] for u, v in esquinas],
        dtype=np.float32,
    )


def _rellenar(img: np.ndarray, poligono: np.ndarray, color: Sequence[int]) -> None:
    """``fillConvexPoly`` con precisión subpíxel (4 bits)."""
    puntos = np.round(poligono * 16).astype(np.int32)
    cv2.fillConvexPoly(img, puntos, tuple(int(c) for c in color), cv2.LINE_AA, 4)


class DetectorEscena(CalibratedSceneDetector):
    """:class:`CalibratedSceneDetector` con la diferencia por canal en OpenCV.

    El mundo del Modo 2 mide 1500x1150 px: ``ndarray.max(axis=2)`` costaba
    ~40 ms por frame. Aquí el máximo por canal se calcula con ``cv2.max`` (mismo
    resultado, ~5x más rápido) y se entrega al detector base como imagen de un
    canal frente a un fondo nulo. El resto del algoritmo no cambia.
    """

    def set_fondo(self, fondo: np.ndarray) -> None:
        """Guarda el fondo y prepara el fondo nulo de un canal."""
        super().set_fondo(fondo)
        self._cero = np.zeros(fondo.shape[:2], np.uint8)

    def _blobs(self, capa: np.ndarray) -> list[tuple[BBox, float]]:
        fondo = self.fondo
        if fondo is None or capa.ndim != 3:
            return super()._blobs(capa)
        canales = cv2.split(cv2.absdiff(capa, fondo))
        gris = cv2.max(cv2.max(canales[0], canales[1]), canales[2])
        self.fondo = self._cero
        try:
            return super()._blobs(gris)
        finally:
            self.fondo = fondo


# ---------------------------------------------------------------------------
# Motor del Modo 2
# ---------------------------------------------------------------------------
class IntersectionSimulation:
    """Motor, render y cámara del Modo 2.

    Args:
        controller: FSM de 4 fases (se crea una si es ``None``).
        repositorio: Repositorio SQLite; si es ``None`` no se persiste.
        escenario: Clave de ``settings.SIM_ESCENARIOS``.
        semilla: Semilla del generador aleatorio (reproducibilidad).
        usar_yolo: Intentar la fusión híbrida con YOLOv8 si está instalado.
    """

    def __init__(
        self,
        controller: FourPhaseController | None = None,
        repositorio: TrafficRepository | None = None,
        escenario: str = settings.SIM_ESCENARIO_INICIAL,
        semilla: int | None = settings.SIM_SEMILLA,
        usar_yolo: bool = settings.SIM_YOLO_HIBRIDO,
    ) -> None:
        if escenario not in settings.SIM_ESCENARIOS:
            raise ValueError(f"Escenario desconocido: {escenario!r}")
        self.controller = controller or FourPhaseController()
        self.repositorio = repositorio
        self.escenario = escenario
        self.rng = random.Random(semilla)
        self.carriles = construir_carriles()
        self.rois = construir_rois(self.carriles)
        self.fondo = self._dibujar_fondo()
        self.fondo_vista = self._dibujar_fondo_vista()
        self.camara = Camara()
        yolo = self._crear_yolo() if usar_yolo else None
        self.detector = DetectorEscena(
            rois=self.rois,
            metros_por_pixel=settings.SIM_METROS_POR_PIXEL,
            yolo=yolo,
            solo_roi=False,
        )
        self.detector.set_fondo(self.fondo)
        self.tracker_flujos = ROISnapshotTracker(calles=settings.FLUJOS)
        if self.repositorio is not None:
            self.repositorio.inicializar_calles(self._calles_db())
        self.pausado = False
        self.fps = 0.0
        self._arrastre: Vec | None = None
        self._reiniciar_estado()

    # ------------------------------------------------------------ ciclo de vida
    def _reiniciar_estado(self) -> None:
        self.t = 0.0
        self.vehiculos: list[Vehiculo] = []
        self.pendientes: dict[str, int] = {f: 0 for f in settings.FLUJOS}
        self._siguiente_id = 1
        self.detecciones: list[Detection] = []
        self.capa_limpia = self.fondo.copy()
        self.metricas: dict[str, MetricasFlujo] = {
            f: MetricasFlujo() for f in settings.FLUJOS
        }
        self.metricas_espera: dict[str, MetricasEspera] = {
            f: MetricasEspera() for f in settings.FLUJOS
        }
        self.estadisticas: dict[str, EstadisticaModo] = {
            m: EstadisticaModo() for m in settings.MODOS
        }
        self.ciclos_guardados = 0
        self.estado: EstadoCuatroFases = self.controller.estado()

    def reiniciar(self) -> None:
        """Tecla ``R``: vacía la escena y reinicia FSM, trackers y métricas."""
        self.controller.reiniciar()
        self.detector.reiniciar()
        self.tracker_flujos.reiniciar()
        self._reiniciar_estado()

    def cambiar_escenario(self, escenario: str) -> None:
        """Cambia la tasa de llegadas (teclas ``1``-``4``)."""
        if escenario in settings.SIM_ESCENARIOS:
            self.escenario = escenario

    @staticmethod
    def _crear_yolo() -> VehicleDetector | None:
        if importlib.util.find_spec("ultralytics") is None:
            logger.info("ultralytics no instalado: Modo 2 usa detección calibrada")
            return None
        return VehicleDetector(rois={}, conf=0.25, frame_skip=1)

    def _calles_db(self) -> dict[str, dict[str, object]]:
        return {
            flujo: {"nombre": datos["nombre"], "roi": self.rois[flujo]}
            for flujo, datos in settings.CALLES_MODO2_SENTIDOS.items()
        }

    # ------------------------------------------------------------ simulación
    def paso(self, dt: float) -> EstadoCuatroFases:
        """Avanza la simulación ``dt`` segundos (máx. 0.1 s por paso)."""
        dt = max(0.0, min(float(dt), 0.1))
        self.t += dt
        self._generar(dt)
        self._mover(dt)
        self.capa_limpia = self._dibujar_capa(self.fondo)
        self.detecciones = self.detector.detectar(self.capa_limpia, t=self.t)
        self._actualizar_trackers()
        self.estado = self.controller.tick(dt, self.tracker_flujos.snapshots(self.t))
        self._persistir(self.estado)
        self.estadisticas[self.estado.modo].tiempo += dt
        return self.estado

    def _ocupacion_por_carril(
        self,
    ) -> dict[str, list[tuple[float, Vehiculo]]]:
        """``carril -> [(s_frente, vehiculo), ...]`` ordenado por ``s``."""
        mapa: dict[str, list[tuple[float, Vehiculo]]] = {c: [] for c in self.carriles}
        for veh in self.vehiculos:
            for carril_id, s in veh.trayecto.ocupacion(veh.d, veh.largo):
                mapa[carril_id].append((s, veh))
        for lista in mapa.values():
            lista.sort(key=lambda item: item[0])
        return mapa

    def _generar(self, dt: float) -> None:
        tasas = settings.SIM_ESCENARIOS[self.escenario]
        ocupacion = self._ocupacion_por_carril()
        for flujo in settings.FLUJOS:
            lam = tasas[flujo] / 60.0
            if self.rng.random() < 1.0 - math.exp(-lam * dt):
                self.pendientes[flujo] += 1
            if not self.pendientes[flujo]:
                continue
            opciones = [
                carril_de(self.carriles, flujo, exterior) for exterior in (False, True)
            ]
            self.rng.shuffle(opciones)
            for carril in opciones:
                if self._entrada_libre(ocupacion[carril.id]):
                    self._crear_vehiculo(carril, ocupacion[carril.id])
                    self.pendientes[flujo] -= 1
                    break

    @staticmethod
    def _entrada_libre(lista: list[tuple[float, Vehiculo]]) -> bool:
        minimo = settings.SIM_DISTANCIA_SEGURIDAD + 4
        return all(s - veh.largo >= minimo for s, veh in lista)

    def _crear_vehiculo(
        self, carril: Carril, lista: list[tuple[float, Vehiculo]]
    ) -> None:
        es_bus = self.rng.random() < settings.SIM_PROB_BUS
        variacion = 1.0 + self.rng.uniform(
            -settings.SIM_VARIACION_VEL, settings.SIM_VARIACION_VEL
        )
        if es_bus:
            clase, largo, ancho = (
                settings.CLASE_BUS,
                settings.SIM_BUS_LARGO,
                settings.SIM_BUS_ANCHO,
            )
            color, v_max = settings.SIM_COLOR_BUS, settings.SIM_VEL_MAX_BUS * variacion
        else:
            clase, largo, ancho = (
                settings.CLASE_AUTO,
                settings.SIM_AUTO_LARGO,
                settings.SIM_AUTO_ANCHO,
            )
            color = self.rng.choice(settings.SIM_COLORES_AUTO)
            v_max = settings.SIM_VEL_MAX_AUTO * variacion
        maniobra = RECTO
        if self.rng.random() < settings.SIM_PROB_GIRO:
            maniobra = DERECHA if carril.exterior else IZQUIERDA
        destino = None
        if maniobra != RECTO:
            destino = carril_de(
                self.carriles,
                DESTINO_GIRO[(carril.flujo, maniobra)],
                exterior=maniobra == DERECHA,
            )
        v_inicial = v_max * 0.8
        if lista:
            s_lider, lider = lista[0]
            hueco = s_lider - lider.largo - settings.SIM_DISTANCIA_SEGURIDAD
            v_inicial = min(
                v_inicial,
                math.sqrt(2 * settings.SIM_DESACELERACION * max(0.0, hueco)),
            )
        self.vehiculos.append(
            Vehiculo(
                id=self._siguiente_id,
                flujo=carril.flujo,
                clase=clase,
                largo=float(largo),
                ancho=float(ancho),
                color=color,
                v_max=v_max,
                trayecto=Trayecto(carril, maniobra, destino),
                v=v_inicial,
            )
        )
        self._siguiente_id += 1

    def _en_cruce(self, veh: Vehiculo) -> bool:
        """``True`` si el centro del vehículo está dentro de la zona de giro."""
        x, y, _ = veh.trayecto.pose(veh.d - veh.largo / 2)
        cx, cy = settings.SIM_CENTRO
        radio = settings.SIM_RADIO_CRUCE
        return abs(x - cx) < radio and abs(y - cy) < radio

    def _debe_parar(self, veh: Vehiculo, luz: Luz, cruce_ocupado: bool) -> bool:
        s_pare = veh.trayecto.s_giro
        if veh.cruzo or veh.d > s_pare + 0.5:
            return False
        distancia = s_pare - veh.d
        frenado = veh.v**2 / (2 * settings.SIM_DESACELERACION)
        if luz == Luz.ROJO:
            return True
        if luz == Luz.AMARILLO:
            return distancia >= frenado - 2.0
        return distancia < 60 and cruce_ocupado

    def _mover(self, dt: float) -> None:
        dec = settings.SIM_DESACELERACION
        estado = self.controller.estado()
        ocupacion = self._ocupacion_por_carril()
        flujos_en_cruce = {v.flujo for v in self.vehiculos if self._en_cruce(v)}
        for veh in self.vehiculos:
            libre, tope = math.inf, math.inf
            for carril_id, s in veh.trayecto.ocupacion(veh.d, veh.largo):
                for s_otro, otro in ocupacion[carril_id]:
                    if otro is veh or s_otro <= s:
                        continue
                    hueco = s_otro - otro.largo - s
                    frenado_lider = otro.v**2 / (2 * dec)
                    libre = min(
                        libre, hueco - settings.SIM_DISTANCIA_SEGURIDAD + frenado_lider
                    )
                    tope = min(tope, veh.d + hueco - 2.0)
                    break
            cruce_ocupado = bool(flujos_en_cruce - {veh.flujo})
            if self._debe_parar(veh, estado.luz(veh.flujo), cruce_ocupado):
                libre = min(libre, veh.trayecto.s_giro - veh.d)
                tope = min(tope, veh.trayecto.s_giro)
            libre -= veh.v * settings.SIM_TIEMPO_REACCION * 0.5
            objetivo = veh.v_max
            if libre < math.inf:
                objetivo = min(objetivo, math.sqrt(2 * dec * max(0.0, libre)))
            trayecto = veh.trayecto
            if trayecto.gira and veh.d < trayecto.fin_curva:
                distancia_curva = max(0.0, trayecto.s_giro - veh.d)
                objetivo = min(
                    objetivo,
                    math.sqrt(trayecto.v_curva**2 + 2 * dec * distancia_curva),
                )
            if veh.v < objetivo:
                veh.v = min(objetivo, veh.v + settings.SIM_ACELERACION * dt)
            else:
                veh.v = max(objetivo, veh.v - 2.5 * dec * dt)
            d_previo = veh.d
            veh.d = max(d_previo, min(veh.d + veh.v * dt, tope))
            if dt > 0 and veh.d >= tope:
                veh.v = (veh.d - d_previo) / dt
            if not veh.cruzo and veh.v < UMBRAL_ESPERA_PX_S:
                veh.espera += dt
            if not veh.cruzo and d_previo <= trayecto.s_giro < veh.d:
                self._registrar_cruce(veh)
        self.vehiculos = [
            v for v in self.vehiculos if v.d - v.largo <= v.trayecto.total
        ]

    def _registrar_cruce(self, veh: Vehiculo) -> None:
        veh.cruzo = True
        self.tracker_flujos.registrar_cruce(veh.flujo, veh.id, self.t)
        self.metricas_espera[veh.flujo].esperas.append(veh.espera)
        estadistica = self.estadisticas[self.controller.modo]
        estadistica.cruces += 1
        estadistica.espera_total += veh.espera

    def _actualizar_trackers(self) -> None:
        en_roi = [d for d in self.detecciones if d.calle is not None]
        self.tracker_flujos.actualizar(en_roi, self.t)
        for flujo in settings.FLUJOS:
            propias = [d for d in en_roi if d.calle == flujo]
            ids = [d.track_id for d in propias if d.track_id is not None]
            self.metricas[flujo] = MetricasFlujo(
                autos=sum(1 for d in propias if d.clase == settings.CLASE_AUTO),
                buses=sum(1 for d in propias if d.clase == settings.CLASE_BUS),
                en_cola=sum(1 for d in propias if d.velocidad_kmh < UMBRAL_COLA_KMH),
                vel_kmh=self.detector.velocidades.promedio_kmh(ids) if ids else 0.0,
                vel_px_s=self.detector.velocidades.promedio_px_s(ids) if ids else 0.0,
            )

    def _persistir(self, estado: EstadoCuatroFases) -> None:
        for ciclo in estado.ciclos_cerrados:
            self.tracker_flujos.reiniciar_ciclo(ciclo.calle)
            if self.repositorio is not None and self.repositorio.guardar_ciclo(ciclo):
                self.ciclos_guardados += 1

    # ------------------------------------------------------------ fondo estático
    def _dibujar_fondo(self) -> np.ndarray:
        """Mundo estático (se dibuja una vez): ciudad, calzada y señalización."""
        ancho, alto = settings.SIM_MUNDO_ANCHO, settings.SIM_MUNDO_ALTO
        img = np.full((alto, ancho, 3), COLOR_SUELO_MANZANA, np.uint8)
        rng = random.Random(2024)
        self._dibujar_cuadrantes(img, rng)
        self._dibujar_calzada(img)
        self._dibujar_senalizacion(img)
        self._dibujar_mobiliario(img, rng)
        return img

    @staticmethod
    def _cuadrantes() -> list[tuple[int, int, int, int]]:
        cx, cy = settings.SIM_CENTRO
        borde = settings.SIM_MEDIA_CALZADA + settings.SIM_ANCHO_VEREDA
        ancho, alto = settings.SIM_MUNDO_ANCHO, settings.SIM_MUNDO_ALTO
        return [
            (0, 0, cx - borde, cy - borde),
            (cx + borde, 0, ancho, cy - borde),
            (0, cy + borde, cx - borde, alto),
            (cx + borde, cy + borde, ancho, alto),
        ]

    def _dibujar_cuadrantes(self, img: np.ndarray, rng: random.Random) -> None:
        """Manzanas: edificios con techos, sombras y detalles, y parques."""
        celda, margen = 132, 16
        for numero, (x1, y1, x2, y2) in enumerate(self._cuadrantes()):
            columnas = max(1, (x2 - x1 - margen) // celda)
            filas = max(1, (y2 - y1 - margen) // celda)
            # Las celdas se alinean contra la vereda (lado del cruce).
            x_base = x2 - margen - columnas * celda if numero % 2 == 0 else x1
            y_base = y2 - margen - filas * celda if numero < 2 else y1
            parque = (rng.randrange(columnas), rng.randrange(filas))
            for col in range(columnas):
                for fila in range(filas):
                    bx = x_base + margen + col * celda
                    by = y_base + margen + fila * celda
                    caja = (bx, by, bx + celda - margen, by + celda - margen)
                    es_parque = (col, fila) == parque or rng.random() < 0.1
                    if es_parque:
                        self._dibujar_parque(img, caja, rng)
                    else:
                        self._dibujar_edificio(img, caja, rng)

    @staticmethod
    def _dibujar_edificio(
        img: np.ndarray, caja: tuple[int, int, int, int], rng: random.Random
    ) -> None:
        x1, y1, x2, y2 = caja
        x1 += rng.randint(0, 10)
        y1 += rng.randint(0, 10)
        x2 -= rng.randint(0, 14)
        y2 -= rng.randint(0, 14)
        sombra = 7
        cv2.rectangle(
            img,
            (x1 + sombra, y1 + sombra),
            (x2 + sombra, y2 + sombra),
            COLOR_SOMBRA,
            -1,
        )
        techo = rng.choice(COLORES_TECHO)
        borde = tuple(max(0, int(c * 0.82)) for c in techo)
        claro = tuple(min(255, int(c * 1.12)) for c in techo)
        cv2.rectangle(img, (x1, y1), (x2, y2), techo, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), borde, 2)
        cv2.rectangle(img, (x1 + 6, y1 + 6), (x2 - 6, y2 - 6), borde, 1)
        if rng.random() < 0.4:  # terraza
            tx = x1 + (x2 - x1) // 2
            ty = y1 + 10 + (y2 - y1) // 3
            cv2.rectangle(img, (tx, y1 + 10), (x2 - 10, ty), claro, -1)
            cv2.rectangle(img, (tx, y1 + 10), (x2 - 10, ty), borde, 1)
        for _ in range(rng.randint(1, 3)):  # tragaluces
            sx = rng.randint(x1 + 12, max(x1 + 13, x2 - 30))
            sy = rng.randint(y1 + 12, max(y1 + 13, y2 - 24))
            cv2.rectangle(img, (sx, sy), (sx + 16, sy + 10), (205, 190, 160), -1)
            cv2.rectangle(img, (sx, sy), (sx + 16, sy + 10), borde, 1)
        for _ in range(rng.randint(1, 3)):  # aires acondicionados
            ax = rng.randint(x1 + 12, max(x1 + 13, x2 - 20))
            ay = rng.randint(y1 + 12, max(y1 + 13, y2 - 20))
            cv2.rectangle(img, (ax, ay), (ax + 12, ay + 12), (165, 165, 165), -1)
            cv2.circle(img, (ax + 6, ay + 6), 4, (120, 120, 120), 1, cv2.LINE_AA)

    @staticmethod
    def _arbol(img: np.ndarray, centro: tuple[int, int], radio: int) -> None:
        """Árbol cenital en dos tonos con sombra."""
        x, y = centro
        cv2.circle(img, (x + 3, y + 3), radio, COLOR_SOMBRA, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), radio, COLOR_ARBOL, -1, cv2.LINE_AA)
        copa = (x - radio // 4, y - radio // 4)
        cv2.circle(img, copa, int(radio * 0.6), COLOR_ARBOL_CLARO, -1, cv2.LINE_AA)

    def _dibujar_parque(
        self, img: np.ndarray, caja: tuple[int, int, int, int], rng: random.Random
    ) -> None:
        x1, y1, x2, y2 = caja
        cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_CESPED, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_CESPED_OSCURO, 2)
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.line(img, (x1, my), (x2, my), COLOR_SENDERO, 8)
        cv2.line(img, (mx, y1), (mx, y2), COLOR_SENDERO, 8)
        cv2.circle(img, (mx, my), 14, COLOR_SENDERO, -1, cv2.LINE_AA)
        cv2.circle(img, (mx, my), 7, (200, 150, 90), -1, cv2.LINE_AA)  # pileta
        for _ in range(rng.randint(6, 9)):
            px = rng.randint(x1 + 14, x2 - 14)
            py = rng.randint(y1 + 14, y2 - 14)
            if abs(px - mx) < 16 or abs(py - my) < 16:
                continue
            self._arbol(img, (px, py), rng.randint(9, 15))
        for _ in range(rng.randint(4, 7)):  # arbustos
            px = rng.randint(x1 + 6, x2 - 6)
            py = rng.choice((y1 + 7, y2 - 7))
            cv2.circle(img, (px, py), 5, COLOR_CESPED_OSCURO, -1, cv2.LINE_AA)

    @staticmethod
    def _dibujar_calzada(img: np.ndarray) -> None:
        """Veredas con textura y bordillos redondeados + asfalto de 8 carriles."""
        cx, cy = settings.SIM_CENTRO
        media = settings.SIM_MEDIA_CALZADA
        vereda = settings.SIM_ANCHO_VEREDA
        radio = settings.SIM_RADIO_BORDILLO
        ancho, alto = settings.SIM_MUNDO_ANCHO, settings.SIM_MUNDO_ALTO
        exterior = media + vereda
        cv2.rectangle(img, (cx - exterior, 0), (cx + exterior, alto), COLOR_VEREDA, -1)
        cv2.rectangle(img, (0, cy - exterior), (ancho, cy + exterior), COLOR_VEREDA, -1)
        # Juntas de las baldosas (textura sutil).
        franjas_h = ((cy - exterior, cy - media), (cy + media, cy + exterior))
        franjas_v = ((cx - exterior, cx - media), (cx + media, cx + exterior))
        for x in range(0, ancho, 14):
            for y0, y1 in franjas_h:
                cv2.line(img, (x, y0), (x, y1), COLOR_VEREDA_JUNTA, 1)
        for y in range(0, alto, 14):
            for x0, x1 in franjas_v:
                cv2.line(img, (x0, y), (x1, y), COLOR_VEREDA_JUNTA, 1)
        cv2.rectangle(img, (cx - media, 0), (cx + media, alto), COLOR_ASFALTO, -1)
        cv2.rectangle(img, (0, cy - media), (ancho, cy + media), COLOR_ASFALTO, -1)
        # Esquinas con bordillo redondeado.
        for sx in (-1, 1):
            for sy in (-1, 1):
                ex, ey = cx + sx * media, cy + sy * media
                esquina = (ex + sx * radio, ey + sy * radio)
                p1 = (min(ex, esquina[0]), min(ey, esquina[1]))
                p2 = (max(ex, esquina[0]), max(ey, esquina[1]))
                cv2.rectangle(img, p1, p2, COLOR_ASFALTO, -1)
                cv2.circle(img, esquina, radio, COLOR_VEREDA, -1, cv2.LINE_AA)
                cv2.circle(img, esquina, radio, COLOR_BORDILLO, 2, cv2.LINE_AA)
        # Bordillos rectos (sin cruzar las esquinas).
        for signo in (-1, 1):
            borde_x = cx + signo * media
            borde_y = cy + signo * media
            for y0, y1 in ((0, cy - media - radio), (cy + media + radio, alto)):
                cv2.line(img, (borde_x, y0), (borde_x, y1), COLOR_BORDILLO, 2)
            for x0, x1 in ((0, cx - media - radio), (cx + media + radio, ancho)):
                cv2.line(img, (x0, borde_y), (x1, borde_y), COLOR_BORDILLO, 2)

    def _dibujar_senalizacion(self, img: np.ndarray) -> None:
        """Líneas centrales, discontinuas, pare, pasos de cebra y flechas."""
        cx, cy = settings.SIM_CENTRO
        media = settings.SIM_MEDIA_CALZADA
        radio = settings.SIM_RADIO_CRUCE
        ancho, alto = settings.SIM_MUNDO_ANCHO, settings.SIM_MUNDO_ALTO
        divisoria = settings.SIM_SEPARACION_CENTRAL + settings.SIM_ANCHO_CARRIL
        # Doble línea amarilla central hasta las líneas de pare.
        for d in (-3, 3):
            for y0, y1 in ((0, cy - radio), (cy + radio, alto)):
                cv2.line(img, (cx + d, y0), (cx + d, y1), COLOR_LINEA_AMARILLA, 2)
            for x0, x1 in ((0, cx - radio), (cx + radio, ancho)):
                cv2.line(img, (x0, cy + d), (x1, cy + d), COLOR_LINEA_AMARILLA, 2)
        # Discontinuas blancas entre los 2 carriles de cada sentido.
        trazo, hueco = 20, 16
        for signo in (-1, 1):
            x = cx + signo * divisoria
            y = cy + signo * divisoria
            for inicio, fin in ((0, cy - radio), (cy + radio, alto)):
                for p in range(inicio, fin - trazo, trazo + hueco):
                    cv2.line(img, (x, p), (x, p + trazo), COLOR_LINEA_BLANCA, 2)
            for inicio, fin in ((0, cx - radio), (cx + radio, ancho)):
                for p in range(inicio, fin - trazo, trazo + hueco):
                    cv2.line(img, (p, y), (p + trazo, y), COLOR_LINEA_BLANCA, 2)
        # Pasos de cebra en los 4 accesos.
        cebra_ini = media + 3
        cebra_fin = media + settings.SIM_ANCHO_PASO_CEBRA - 1
        for signo in (-1, 1):
            y0, y1 = sorted((cy + signo * cebra_ini, cy + signo * cebra_fin))
            for x in range(cx - media + 3, cx + media - 4, 11):
                cv2.rectangle(img, (x, y0), (x + 6, y1), COLOR_LINEA_BLANCA, -1)
            x0, x1 = sorted((cx + signo * cebra_ini, cx + signo * cebra_fin))
            for y in range(cy - media + 3, cy + media - 4, 11):
                cv2.rectangle(img, (x0, y), (x1, y + 6), COLOR_LINEA_BLANCA, -1)
        # Líneas de pare (solo la mitad de aproximación) y flechas por carril.
        mitad = settings.SIM_ANCHO_CARRIL / 2
        for flujo in settings.FLUJOS:
            interior = carril_de(self.carriles, flujo, exterior=False)
            exterior = carril_de(self.carriles, flujo, exterior=True)
            a = np.array(interior.punto(interior.s_pare))
            b = np.array(exterior.punto(exterior.s_pare))
            lateral = (b - a) / max(1e-6, float(np.hypot(*(b - a))))
            p1 = tuple(int(v) for v in a - lateral * (mitad - 2))
            p2 = tuple(int(v) for v in b + lateral * (mitad - 2))
            cv2.line(img, p1, p2, COLOR_LINEA_BLANCA, 4)
            for carril in (interior, exterior):
                giro = 1 if carril.exterior else -1
                for distancia in (70, 230):
                    base = carril.punto(carril.s_pare - distancia - 40)
                    self._flecha(img, base, carril.direccion, giro)

    @staticmethod
    def _flecha(
        img: np.ndarray, base: Vec, direccion: tuple[int, int], giro: int
    ) -> None:
        """Flecha pintada: recto + giro (``giro`` 1 = derecha, -1 = izquierda)."""
        fx, fy = direccion
        rx, ry = -fy * giro, fx * giro

        def p(u: float, v: float) -> tuple[int, int]:
            return (
                int(round(base[0] + fx * u + rx * v)),
                int(round(base[1] + fy * u + ry * v)),
            )

        blanco = COLOR_LINEA_BLANCA
        cv2.line(img, p(0, 0), p(30, 0), blanco, 3, cv2.LINE_AA)
        cabeza = np.array([p(40, 0), p(28, -6), p(28, 6)], dtype=np.int32)
        cv2.fillConvexPoly(img, cabeza, blanco, cv2.LINE_AA)
        curva = np.array([p(8, 0), p(16, 2), p(20, 7), p(21, 10)], dtype=np.int32)
        cv2.polylines(img, [curva], False, blanco, 3, cv2.LINE_AA)
        cabeza_giro = np.array([p(21, 17), p(15, 9), p(27, 9)], dtype=np.int32)
        cv2.fillConvexPoly(img, cabeza_giro, blanco, cv2.LINE_AA)

    def _dibujar_mobiliario(self, img: np.ndarray, rng: random.Random) -> None:
        """Árboles en las veredas y un paradero de bus por acceso."""
        cx, cy = settings.SIM_CENTRO
        media = settings.SIM_MEDIA_CALZADA
        vereda = settings.SIM_ANCHO_VEREDA
        radio = settings.SIM_RADIO_CRUCE
        ancho, alto = settings.SIM_MUNDO_ANCHO, settings.SIM_MUNDO_ALTO
        borde = media + vereda - 8
        for signo in (-1, 1):
            for y in range(40, alto, 120):
                if abs(y - cy) > radio + 80:
                    centro = (cx + signo * borde, y + rng.randint(-10, 10))
                    self._arbol(img, centro, 8)
            for x in range(40, ancho, 120):
                if abs(x - cx) > radio + 80:
                    centro = (x + rng.randint(-10, 10), cy + signo * borde)
                    self._arbol(img, centro, 8)
        for flujo in settings.FLUJOS:
            exterior = carril_de(self.carriles, flujo, exterior=True)
            px, py = exterior.punto(exterior.s_pare - 170)
            fx, fy = exterior.direccion
            rx, ry = -fy, fx
            lateral = settings.SIM_ANCHO_CARRIL / 2 + vereda / 2 + 2
            centro = (px + rx * lateral, py + ry * lateral)
            rumbo = math.atan2(fy, fx)
            techo = _poligono_local(centro, rumbo, -22, 22, -7, 7)
            _rellenar(img, techo + 3, COLOR_SOMBRA)
            _rellenar(img, techo, (150, 110, 60))
            banca = _poligono_local(centro, rumbo, -18, 18, -2, 2)
            _rellenar(img, banca, (200, 170, 120))
            _rellenar(img, _poligono_local(centro, rumbo, 26, 30, -2, 2), (60, 60, 60))

    def _dibujar_fondo_vista(self) -> np.ndarray:
        """Fondo de presentación: el fondo + ROIs translúcidas (pre-renderizado)."""
        vista = self.fondo.copy()
        capa = vista.copy()
        contornos = {
            flujo: np.array(puntos, dtype=np.int32).reshape((-1, 1, 2))
            for flujo, puntos in self.rois.items()
        }
        for flujo, contorno in contornos.items():
            cv2.fillPoly(capa, [contorno], settings.COLOR_ROI_SENTIDO[flujo])
        cv2.addWeighted(capa, 0.16, vista, 0.84, 0, dst=vista)
        for flujo, contorno in contornos.items():
            color = settings.COLOR_ROI_SENTIDO[flujo]
            cv2.polylines(vista, [contorno], True, color, 1, cv2.LINE_AA)
        return vista

    # ------------------------------------------------------------ dibujo dinámico
    def _dibujar_vehiculo(self, img: np.ndarray, veh: Vehiculo) -> None:
        """Carrocería rotada según el trayecto, techo, parabrisas e intermitente."""
        x, y, rumbo = veh.trayecto.pose(veh.d - veh.largo / 2)
        centro = (x, y)
        ml, ma = veh.largo / 2, veh.ancho / 2
        _rellenar(img, _poligono_local(centro, rumbo, -ml, ml, -ma, ma), veh.color)
        oscuro = tuple(int(c * 0.35) for c in veh.color)
        claro = tuple(min(255, int(c * 1.15) + 20) for c in veh.color)
        if veh.clase == settings.CLASE_BUS:
            posicion = ml - 14
            while posicion - 7 > -ml + 4:
                ventana = _poligono_local(
                    centro, rumbo, posicion - 7, posicion, -ma + 3, ma - 3
                )
                _rellenar(img, ventana, claro)
                posicion -= 12
        else:
            techo = _poligono_local(centro, rumbo, -ml * 0.55, ml - 10, -ma + 3, ma - 3)
            _rellenar(img, techo, claro)
        parabrisas = _poligono_local(centro, rumbo, ml - 9, ml - 3, -ma + 3, ma - 3)
        _rellenar(img, parabrisas, oscuro)
        trayecto = veh.trayecto
        senalizando = (
            trayecto.gira
            and trayecto.s_giro - 160 < veh.d < trayecto.fin_curva + veh.largo
        )
        if senalizando and int(self.t * 3) % 2 == 0:
            lado = 1 if veh.maniobra == DERECHA else -1
            v1, v2 = sorted((lado * (ma - 5), lado * (ma - 1)))
            for u1, u2 in ((ml - 5, ml - 1), (-ml + 1, -ml + 5)):
                luz = _poligono_local(centro, rumbo, u1, u2, v1, v2)
                _rellenar(img, luz, COLOR_INTERMITENTE)

    def _dibujar_capa(self, base: np.ndarray) -> np.ndarray:
        """Copia de ``base`` con todos los vehículos dibujados."""
        capa = base.copy()
        for veh in self.vehiculos:
            self._dibujar_vehiculo(capa, veh)
        return capa

    def _posicion_semaforo(self, flujo: str) -> tuple[tuple[int, int], bool]:
        """Semáforo en la vereda exterior de cada acceso, junto al pare."""
        exterior = carril_de(self.carriles, flujo, exterior=True)
        fx, fy = exterior.direccion
        rx, ry = -fy, fx
        px, py = exterior.punto(exterior.s_pare - 28)
        lateral = settings.SIM_ANCHO_CARRIL / 2 + settings.SIM_ANCHO_VEREDA / 2 + 1
        return (int(px + rx * lateral), int(py + ry * lateral)), fx != 0

    def _dibujar_semaforo_sentido(
        self, img: np.ndarray, flujo: str, estado: EstadoCuatroFases
    ) -> None:
        (sx, sy), horizontal = self._posicion_semaforo(flujo)
        luz = estado.luz(flujo).value
        x1, y1, x2, y2 = dibujar_semaforo(
            img, (sx, sy), luz, escala=0.8, horizontal=horizontal
        )
        etiqueta = settings.FLUJO_ETIQUETA_CV[flujo]
        cuenta = f"{int(math.ceil(estado.restante(flujo))):>2d}s"
        ancho_e, alto_e = tamano_texto(etiqueta, 0.45, 1)
        ancho_c, _ = tamano_texto(cuenta, 0.6, 2)
        if flujo == settings.FLUJO_A_NS:
            ox, oy = x1 - ancho_e - 12, sy - 6
        elif flujo == settings.FLUJO_A_SN:
            ox, oy = x2 + 10, sy - 6
        elif flujo == settings.FLUJO_B_OE:
            ox, oy = sx - ancho_e // 2, y2 + 20
        else:
            ox, oy = sx - ancho_e // 2, y1 - 34
        texto(img, etiqueta, (ox, oy), 0.45, (255, 255, 255), 1, fondo=(25, 25, 25))
        texto(
            img,
            cuenta,
            (ox + (ancho_e - ancho_c) // 2, oy + alto_e + 14),
            0.6,
            color_luz(luz),
            2,
            fondo=(25, 25, 25),
        )

    def render_mundo(self) -> np.ndarray:
        """Mundo completo con vehículos, cajas y semáforos (antes de la cámara)."""
        mundo = self._dibujar_capa(self.fondo_vista)
        dibujar_detecciones(
            mundo, self.detecciones, mostrar_conf=False, fuente_escala=0.33
        )
        cx, cy = settings.SIM_CENTRO
        media = settings.SIM_MEDIA_CALZADA
        etiqueta = dict(color=(255, 255, 255), grosor=1, fondo=(50, 50, 50))
        texto(mundo, "AVENIDA A", (cx + media + 34, cy - 300), 0.55, **etiqueta)
        texto(mundo, "AVENIDA B", (cx - 440, cy - media - 40), 0.55, **etiqueta)
        for flujo in settings.FLUJOS:
            self._dibujar_semaforo_sentido(mundo, flujo, self.estado)
        return mundo

    def render(self) -> np.ndarray:
        """Viewport (mundo transformado por la cámara) + panel fijo."""
        vista = self.camara.proyectar(self.render_mundo())
        estado = self.estado
        parpadeo = int(self.t * 3) % 2 == 0
        if estado.emergencia_activa and parpadeo:
            self._banner(vista, "EMERGENCIA", settings.COLOR_EMERGENCIA)
        if self.pausado:
            self._banner(vista, "PAUSA", (90, 90, 90), y=settings.SIM_ALTO - 40)
        rect_transparente(vista, (8, 8), (150, 34), (25, 25, 25), 0.7)
        texto(vista, f"Zoom {self.camara.zoom:.2f}x", (16, 27), 0.5, (255, 255, 255))
        return np.hstack([vista, self._panel(estado)])

    @staticmethod
    def _banner(
        img: np.ndarray, mensaje: str, color: tuple[int, int, int], y: int = 60
    ) -> None:
        ancho, alto = tamano_texto(mensaje, 1.1, 3, FUENTE_TITULO)
        x = (settings.SIM_ANCHO - ancho) // 2
        cv2.rectangle(img, (x - 20, y - alto - 14), (x + ancho + 20, y + 14), color, -1)
        texto(img, mensaje, (x, y), 1.1, (255, 255, 255), 3, fuente=FUENTE_TITULO)

    def _panel(self, estado: EstadoCuatroFases) -> np.ndarray:
        """Panel lateral fijo (no le afecta la cámara)."""
        ancho, alto = settings.SIM_PANEL_ANCHO, settings.SIM_ALTO
        panel = np.full((alto, ancho, 3), settings.COLOR_PANEL, np.uint8)
        suave, normal = settings.COLOR_TEXTO_SUAVE, settings.COLOR_TEXTO
        x = 16
        texto(panel, "SMART TRAFFIC LIMA", (x, 30), 0.62, normal, fuente=FUENTE_TITULO)
        texto(panel, "Modo 2 - 4 fases por sentido", (x, 52), 0.42, suave)

        cv2.rectangle(panel, (x - 6, 64), (ancho - 10, 136), (44, 44, 50), -1)
        color_fase = color_luz(estado.luz(estado.sentido_activo).value)
        texto(panel, "FASE", (x, 84), 0.4, suave)
        texto(panel, estado.fase.value.replace("_", " "), (x, 116), 0.7, color_fase, 2)
        cuenta = f"{int(math.ceil(estado.segundos_restantes)):02d}"
        texto(panel, cuenta, (ancho - 96, 120), 1.5, normal, 3, fuente=FUENTE_TITULO)
        texto(panel, "s", (ancho - 26, 120), 0.5, suave)
        modo_color = (
            (60, 170, 60) if estado.modo == settings.MODO_ADAPTATIVO else (40, 140, 220)
        )
        texto(panel, estado.modo, (x, 160), 0.5, (255, 255, 255), fondo=modo_color)
        texto(panel, f"Verde {estado.verde_asignado:.1f}s", (x + 128, 160), 0.45)
        texto(panel, f"Trafico: {self.escenario}", (x, 184), 0.4, suave)

        y = 212
        texto(panel, "SENTIDO       AUTO BUS COLA KM/H ESP", (x, y), 0.36, suave)
        for flujo in settings.FLUJOS:
            y += 23
            metrica = self.metricas[flujo]
            espera = self.metricas_espera[flujo].espera_promedio
            color = color_luz(estado.luz(flujo).value)
            cv2.circle(panel, (x + 4, y - 5), 5, color, -1, cv2.LINE_AA)
            texto(panel, settings.FLUJO_ETIQUETA_CV[flujo], (x + 14, y), 0.38, normal)
            fila = (
                f"{metrica.autos:>3d} {metrica.buses:>3d} {metrica.en_cola:>4d}"
                f" {metrica.vel_kmh:>4.0f} {espera:>3.0f}s"
            )
            texto(panel, fila, (x + 118, y), 0.38, normal)
        y += 26
        flujos = "  ".join(
            f"{flujo[-2:]} {self.tracker_flujos.flujo_por_minuto(flujo, self.t):.0f}"
            for flujo in settings.FLUJOS
        )
        texto(panel, f"Flujo veh/min: {flujos}", (x, y), 0.38, normal)
        y += 22
        ids = [d.track_id for d in self.detecciones if d.track_id is not None]
        vel_px = self.detector.velocidades.promedio_px_s(ids) if ids else 0.0
        vel_kmh = self.detector.velocidades.promedio_kmh(ids) if ids else 0.0
        texto(
            panel,
            f"Vel. promedio: {vel_px:5.1f} px/s = {vel_kmh:4.1f} km/h",
            (x, y),
            0.4,
            normal,
        )
        y += 20
        giran = sum(1 for v in self.vehiculos if v.maniobra != RECTO)
        texto(
            panel,
            f"Detectados: {len(self.detecciones)}   Con giro: {giran}",
            (x, y),
            0.38,
            suave,
        )

        y += 30
        cv2.rectangle(panel, (x - 6, y - 18), (ancho - 10, y + 60), (44, 44, 50), -1)
        texto(panel, "COMPARATIVA      ESPERA    VEH/MIN", (x, y), 0.38, suave)
        for modo in settings.MODOS:
            y += 24
            est = self.estadisticas[modo]
            marca = ">" if modo == estado.modo else " "
            texto(panel, f"{marca} {modo:<10s}", (x, y), 0.42, normal)
            valores = f"{est.espera_promedio:5.1f}s    {est.vehiculos_por_min:5.1f}"
            texto(panel, valores, (x + 140, y), 0.42, normal)

        y = alto - 132
        texto(
            panel,
            f"Detector: {self.detector.ultimo_origen}   FPS: {self.fps:4.1f}",
            (x, y),
            0.38,
            suave,
        )
        texto(
            panel,
            f"Ciclos en SQLite: {self.ciclos_guardados}"
            f"   Zoom: {self.camara.zoom:.2f}x",
            (x, y + 18),
            0.38,
            suave,
        )
        texto(panel, "[M] Modo  [E] Emergencia  [P] Pausa", (x, y + 44), 0.4)
        texto(panel, "[R] Reiniciar  [1-4] Trafico  [Q] Menu", (x, y + 66), 0.4)
        texto(panel, "[Rueda / + -] Zoom   [C / 0] Centrar", (x, y + 88), 0.4)
        texto(panel, "[Arrastrar / Flechas] Mover la vista", (x, y + 110), 0.4)
        return panel

    # ------------------------------------------------------------ interacción
    def manejar_raton(
        self, evento: int, x: int, y: int, flags: int, _param: object = None
    ) -> None:
        """Callback de ``cv2.setMouseCallback``: rueda = zoom, arrastre = paneo."""
        dentro = x < settings.SIM_ANCHO
        if evento == cv2.EVENT_MOUSEWHEEL and dentro:
            factor = settings.SIM_ZOOM_PASO if flags > 0 else 1 / settings.SIM_ZOOM_PASO
            self.camara.acercar(factor, (float(x), float(y)))
        elif evento == cv2.EVENT_LBUTTONDOWN and dentro:
            self._arrastre = (float(x), float(y))
        elif evento == cv2.EVENT_MOUSEMOVE and self._arrastre is not None:
            if flags & cv2.EVENT_FLAG_LBUTTON:
                px, py = self._arrastre
                self.camara.mover(px - x, py - y)
                self._arrastre = (float(x), float(y))
            else:
                self._arrastre = None
        elif evento == cv2.EVENT_LBUTTONUP:
            self._arrastre = None

    def manejar_tecla(self, tecla: int) -> bool:
        """Procesa una tecla (código de ``cv2.waitKeyEx``). ``False`` = salir."""
        if tecla in (-1, 255):
            return True
        if tecla in FLECHAS:
            dx, dy = FLECHAS[tecla]
            self.camara.mover(dx * settings.SIM_PAN_PASO, dy * settings.SIM_PAN_PASO)
            return True
        tecla &= 0xFF
        if tecla in settings.TECLA_SALIR:
            return False
        if tecla in settings.TECLA_MODO:
            logger.info("Modo cambiado a %s", self.controller.cambiar_modo())
        elif tecla in settings.TECLA_EMERGENCIA:
            if self.controller.emergencia():
                logger.info("Emergencia activada")
        elif tecla in settings.TECLA_PAUSA:
            self.pausado = not self.pausado
        elif tecla in settings.TECLA_REINICIAR:
            self.reiniciar()
        elif tecla in ESCENARIOS_TECLA:
            self.cambiar_escenario(ESCENARIOS_TECLA[tecla])
        elif tecla in TECLAS_ZOOM_MAS:
            self.camara.acercar(settings.SIM_ZOOM_PASO)
        elif tecla in TECLAS_ZOOM_MENOS:
            self.camara.acercar(1 / settings.SIM_ZOOM_PASO)
        elif tecla in TECLAS_CENTRAR:
            self.camara.reiniciar()
        self.estado = self.controller.estado()
        return True

    def ejecutar(self, ventana: str = VENTANA_MODO2) -> None:
        """Bucle interactivo con ventana OpenCV hasta ``Q``/``ESC`` o cerrar."""
        cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            ventana, settings.SIM_ANCHO + settings.SIM_PANEL_ANCHO, settings.SIM_ALTO
        )
        cv2.setMouseCallback(ventana, self.manejar_raton)
        periodo = 1.0 / settings.SIM_FPS
        previo = time.perf_counter()
        try:
            while True:
                inicio = time.perf_counter()
                dt = inicio - previo
                previo = inicio
                if not self.pausado:
                    self.paso(dt)
                if dt > 0:
                    instantaneo = 1.0 / dt
                    self.fps = (
                        0.9 * self.fps + 0.1 * instantaneo if self.fps else instantaneo
                    )
                cv2.imshow(ventana, self.render())
                restante = periodo - (time.perf_counter() - inicio)
                tecla = cv2.waitKeyEx(max(1, int(restante * 1000)))
                if not self.manejar_tecla(tecla):
                    break
                if cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cv2.destroyWindow(ventana)
            cv2.waitKey(1)


def vehiculos_en_escena(sim: IntersectionSimulation) -> Sequence[Vehiculo]:
    """Lista de los vehículos simulados (útil para pruebas)."""
    return list(sim.vehiculos)


def conteo_real(sim: IntersectionSimulation, flujo: str) -> Conteo:
    """Conteo de verdad de terreno en la ROI de ``flujo`` (validación).

    Usa la misma regla que el detector: el punto inferior-central de la caja
    alineada a los ejes que encierra la carrocería (rotada) cae en la ROI.
    """
    contorno = np.array(sim.rois[flujo], dtype=np.int32).reshape((-1, 1, 2))
    autos = buses = 0
    for veh in sim.vehiculos:
        x, y, rumbo = veh.trayecto.pose(veh.d - veh.largo / 2)
        esquinas = _poligono_local(
            (x, y), rumbo, -veh.largo / 2, veh.largo / 2, -veh.ancho / 2, veh.ancho / 2
        )
        base = (
            float((esquinas[:, 0].min() + esquinas[:, 0].max()) / 2),
            float(esquinas[:, 1].max()),
        )
        if cv2.pointPolygonTest(contorno, base, False) < 0:
            continue
        if veh.clase == settings.CLASE_BUS:
            buses += 1
        else:
            autos += 1
    return Conteo(autos=autos, buses=buses)
