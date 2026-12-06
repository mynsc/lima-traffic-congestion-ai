"""Capa delgada sobre los IDs de tracking: snapshots, velocidad y flujo.

* :class:`ROISnapshotTracker` mantiene, por avenida, el historial de vehículos
  únicos (por ``track_id``) de los últimos ``SNAPSHOT_WINDOW_SEG`` = 3 s. El
  snapshot que usa la FSM es el **máximo** de autos y de buses (por separado)
  observado en esa ventana móvil: suaviza oclusiones momentáneas y parpadeos
  del detector sin inflar el conteo con vehículos que ya se fueron.
* :class:`SpeedEstimator` calcula la velocidad de cada ``track_id`` a partir
  del desplazamiento de su punto inferior-central en ~1 s, en px/s y km/h.
* :class:`CentroidTracker` asigna IDs persistentes por proximidad; lo usa el
  detector calibrado del Modo 2 cuando no se dispone de ByteTrack.

No depende de Ultralytics: solo de los datos de :class:`Detection`.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from config import settings
from src.controller.traffic_logic import Conteo

if TYPE_CHECKING:
    from src.vision.detector import Detection

Punto = tuple[float, float]
BBox = tuple[int, int, int, int]


def punto_base(bbox: Sequence[float]) -> Punto:
    """Punto inferior-central ``((x1 + x2) / 2, y2)`` de un bbox ``xyxy``."""
    x1, _y1, x2, y2 = bbox
    return (float(x1 + x2) / 2.0, float(y2))


def centro(bbox: Sequence[float]) -> Punto:
    """Centro geométrico de un bbox ``xyxy``."""
    x1, y1, x2, y2 = bbox
    return (float(x1 + x2) / 2.0, float(y1 + y2) / 2.0)


def px_s_a_kmh(px_s: float, metros_por_pixel: float) -> float:
    """Convierte px/s a km/h: ``px/s * m/px * 3.6``."""
    return px_s * metros_por_pixel * 3.6


@dataclass
class _Observacion:
    t: float
    autos: int
    buses: int


@dataclass
class _EstadoCalle:
    historial: deque[_Observacion] = field(default_factory=deque)
    actual: Conteo = field(default_factory=Conteo)
    ids_ciclo: set[int] = field(default_factory=set)
    cruces: deque[tuple[float, int]] = field(default_factory=deque)
    ids_cruzados: set[int] = field(default_factory=set)


class ROISnapshotTracker:
    """IDs únicos por avenida en una ventana móvil de 3 s.

    Args:
        calles: Códigos de las avenidas (por defecto ``("A", "B")``).
        ventana_seg: Duración de la ventana del snapshot (3 s).
        ventana_flujo_seg: Ventana para el flujo atendido (veh/min).
    """

    def __init__(
        self,
        calles: Iterable[str] = settings.CALLES,
        ventana_seg: float = settings.SNAPSHOT_WINDOW_SEG,
        ventana_flujo_seg: float = settings.THROUGHPUT_WINDOW_SEG,
    ) -> None:
        if ventana_seg <= 0:
            raise ValueError("ventana_seg debe ser positiva")
        self.ventana_seg = ventana_seg
        self.ventana_flujo_seg = ventana_flujo_seg
        self._calles: dict[str, _EstadoCalle] = {c: _EstadoCalle() for c in calles}

    @property
    def calles(self) -> tuple[str, ...]:
        """Avenidas registradas."""
        return tuple(self._calles)

    def actualizar(
        self, detections: Iterable[Detection], t: float | None = None
    ) -> dict[str, Conteo]:
        """Registra las detecciones de un frame y devuelve el conteo instantáneo.

        Cada ``track_id`` se cuenta una sola vez por frame y avenida. Las
        detecciones sin ID (tracker aún no confirmado) se cuentan por caja.
        """
        ahora = time.monotonic() if t is None else float(t)
        autos: dict[str, set[int]] = {c: set() for c in self._calles}
        buses: dict[str, set[int]] = {c: set() for c in self._calles}
        anonimos: dict[str, list[int]] = {c: [0, 0] for c in self._calles}
        for det in detections:
            if det.calle not in self._calles:
                continue
            es_bus = det.clase == settings.CLASE_BUS
            if det.track_id is None:
                anonimos[det.calle][1 if es_bus else 0] += 1
                continue
            (buses if es_bus else autos)[det.calle].add(int(det.track_id))
            self._calles[det.calle].ids_ciclo.add(int(det.track_id))
        resultado: dict[str, Conteo] = {}
        for calle, estado in self._calles.items():
            conteo = Conteo(
                autos=len(autos[calle]) + anonimos[calle][0],
                buses=len(buses[calle] - autos[calle]) + anonimos[calle][1],
            )
            estado.actual = conteo
            estado.historial.append(_Observacion(ahora, conteo.autos, conteo.buses))
            self._purgar(estado, ahora)
            resultado[calle] = conteo
        return resultado

    def snapshot(self, calle: str, t: float | None = None) -> Conteo:
        """Máximo de autos y de buses únicos en los últimos 3 s para ``calle``."""
        estado = self._calles[calle]
        if t is not None:
            self._purgar(estado, float(t))
        if not estado.historial:
            return Conteo()
        return Conteo(
            autos=max(o.autos for o in estado.historial),
            buses=max(o.buses for o in estado.historial),
        )

    def snapshots(self, t: float | None = None) -> dict[str, Conteo]:
        """Snapshot de todas las avenidas (entrada directa de ``tick``)."""
        return {calle: self.snapshot(calle, t) for calle in self._calles}

    def conteo_actual(self, calle: str) -> Conteo:
        """Conteo del último frame registrado."""
        return self._calles[calle].actual

    def ids_ciclo(self, calle: str) -> frozenset[int]:
        """IDs distintos vistos en ``calle`` desde el último reinicio de ciclo."""
        return frozenset(self._calles[calle].ids_ciclo)

    def reiniciar_ciclo(self, calle: str) -> None:
        """Vacía el set de IDs del ciclo de ``calle`` (al cerrar su verde)."""
        self._calles[calle].ids_ciclo.clear()

    def registrar_cruce(
        self, calle: str, track_id: int, t: float | None = None
    ) -> bool:
        """Registra que ``track_id`` cruzó la línea de pare (throughput).

        Returns:
            ``True`` si es la primera vez que ese ID cruza (se cuenta una vez).
        """
        estado = self._calles[calle]
        if track_id in estado.ids_cruzados:
            return False
        ahora = time.monotonic() if t is None else float(t)
        estado.ids_cruzados.add(int(track_id))
        estado.cruces.append((ahora, int(track_id)))
        return True

    def flujo_por_minuto(self, calle: str, t: float | None = None) -> float:
        """Vehículos que cruzaron en la ventana de flujo, escalado a veh/min."""
        estado = self._calles[calle]
        ahora = time.monotonic() if t is None else float(t)
        limite = ahora - self.ventana_flujo_seg
        while estado.cruces and estado.cruces[0][0] < limite:
            estado.cruces.popleft()
        return len(estado.cruces) * 60.0 / self.ventana_flujo_seg

    def total_cruces(self, calle: str) -> int:
        """Vehículos únicos que cruzaron desde el último reinicio."""
        return len(self._calles[calle].ids_cruzados)

    def reiniciar(self) -> None:
        """Borra todo el historial (tecla ``R``)."""
        self._calles = {c: _EstadoCalle() for c in self._calles}

    def _purgar(self, estado: _EstadoCalle, ahora: float) -> None:
        limite = ahora - self.ventana_seg
        while estado.historial and estado.historial[0].t < limite:
            estado.historial.popleft()


class SpeedEstimator:
    """Velocidad por ``track_id`` a partir del punto inferior-central.

    La velocidad instantánea es el desplazamiento entre la muestra más antigua
    y la más reciente dentro de ``ventana_seg`` dividido por el tiempo
    transcurrido; luego se suaviza con una media exponencial (EMA).

    Args:
        metros_por_pixel: Calibración de la escena (m/px).
        ventana_seg: Ventana de muestras para estimar el desplazamiento.
        suavizado: Factor EMA en ``(0, 1]``.
        min_muestras: Muestras mínimas antes de reportar velocidad.
        ttl_seg: Tiempo sin ver un ID tras el cual se olvida.
    """

    def __init__(
        self,
        metros_por_pixel: float = settings.SIM_METROS_POR_PIXEL,
        ventana_seg: float = settings.SPEED_WINDOW_SEG,
        suavizado: float = settings.SPEED_SMOOTHING,
        min_muestras: int = settings.SPEED_MIN_SAMPLES,
        ttl_seg: float = settings.TRACK_TTL_SEG,
    ) -> None:
        if metros_por_pixel <= 0:
            raise ValueError("metros_por_pixel debe ser positivo")
        if not 0.0 < suavizado <= 1.0:
            raise ValueError("suavizado debe estar en (0, 1]")
        self.metros_por_pixel = metros_por_pixel
        self.ventana_seg = ventana_seg
        self.suavizado = suavizado
        self.min_muestras = max(2, int(min_muestras))
        self.ttl_seg = ttl_seg
        self._muestras: dict[int, deque[tuple[float, Punto]]] = {}
        self._vel_px_s: dict[int, float] = {}
        self._visto: dict[int, float] = {}

    def actualizar(self, track_id: int, punto: Punto, t: float) -> float:
        """Añade una posición y devuelve la velocidad suavizada en km/h."""
        muestras = self._muestras.setdefault(track_id, deque())
        muestras.append((float(t), (float(punto[0]), float(punto[1]))))
        self._visto[track_id] = float(t)
        while len(muestras) > 2 and muestras[0][0] < t - self.ventana_seg:
            muestras.popleft()
        if len(muestras) >= self.min_muestras:
            t0, (x0, y0) = muestras[0]
            t1, (x1, y1) = muestras[-1]
            dt = t1 - t0
            if dt > 1e-6:
                instantanea = math.hypot(x1 - x0, y1 - y0) / dt
                previa = self._vel_px_s.get(track_id)
                self._vel_px_s[track_id] = (
                    instantanea
                    if previa is None
                    else previa + self.suavizado * (instantanea - previa)
                )
        return self.velocidad_kmh(track_id)

    def velocidad_px_s(self, track_id: int) -> float:
        """Velocidad suavizada en px/s (0.0 si aún no hay suficientes muestras)."""
        return self._vel_px_s.get(track_id, 0.0)

    def velocidad_kmh(self, track_id: int) -> float:
        """Velocidad suavizada en km/h."""
        return px_s_a_kmh(self.velocidad_px_s(track_id), self.metros_por_pixel)

    def promedio_px_s(self, track_ids: Iterable[int] | None = None) -> float:
        """Velocidad media en px/s de los IDs dados (o de todos los activos)."""
        ids = list(self._vel_px_s) if track_ids is None else list(track_ids)
        valores = [self._vel_px_s[i] for i in ids if i in self._vel_px_s]
        return sum(valores) / len(valores) if valores else 0.0

    def promedio_kmh(self, track_ids: Iterable[int] | None = None) -> float:
        """Velocidad media en km/h."""
        return px_s_a_kmh(self.promedio_px_s(track_ids), self.metros_por_pixel)

    def purgar(self, t: float) -> None:
        """Olvida los IDs que no se ven desde hace más de ``ttl_seg``."""
        viejos = [i for i, visto in self._visto.items() if t - visto > self.ttl_seg]
        for track_id in viejos:
            self._muestras.pop(track_id, None)
            self._vel_px_s.pop(track_id, None)
            self._visto.pop(track_id, None)

    def reiniciar(self) -> None:
        """Borra todas las trayectorias."""
        self._muestras.clear()
        self._vel_px_s.clear()
        self._visto.clear()


class CentroidTracker:
    """Asignación de IDs persistentes por cercanía de centros (greedy).

    Pensado para escenas 2D con vehículos que avanzan pocos píxeles por frame.

    Args:
        max_distancia: Distancia máxima (px) para asociar una caja a un ID.
        max_perdidos: Frames que un ID puede faltar antes de eliminarse.
    """

    def __init__(self, max_distancia: float = 45.0, max_perdidos: int = 8) -> None:
        self.max_distancia = max_distancia
        self.max_perdidos = max_perdidos
        self._siguiente_id = 1
        self._centros: dict[int, Punto] = {}
        self._perdidos: dict[int, int] = {}

    def actualizar(self, bboxes: Sequence[BBox]) -> list[int]:
        """Devuelve un ``track_id`` por cada bbox, en el mismo orden."""
        nuevos = [centro(b) for b in bboxes]
        ids_previos = list(self._centros)
        pares: list[tuple[float, int, int]] = []
        for j, (cx, cy) in enumerate(nuevos):
            for track_id in ids_previos:
                px, py = self._centros[track_id]
                distancia = math.hypot(cx - px, cy - py)
                if distancia <= self.max_distancia:
                    pares.append((distancia, track_id, j))
        pares.sort()
        asignados: dict[int, int] = {}
        usados: set[int] = set()
        for _dist, track_id, j in pares:
            if j in asignados or track_id in usados:
                continue
            asignados[j] = track_id
            usados.add(track_id)
        resultado: list[int] = []
        for j, punto in enumerate(nuevos):
            track_id = asignados.get(j)
            if track_id is None:
                track_id = self._siguiente_id
                self._siguiente_id += 1
            self._centros[track_id] = punto
            self._perdidos[track_id] = 0
            resultado.append(track_id)
        for track_id in ids_previos:
            if track_id not in usados:
                self._perdidos[track_id] += 1
                if self._perdidos[track_id] > self.max_perdidos:
                    self._centros.pop(track_id, None)
                    self._perdidos.pop(track_id, None)
        return resultado

    def reiniciar(self) -> None:
        """Olvida todos los IDs (los nuevos IDs vuelven a empezar en 1)."""
        self._siguiente_id = 1
        self._centros.clear()
        self._perdidos.clear()
