"""Detección de vehículos (``car``/``bus``) con encuadre estricto por ROI.

Contrato de integración (común a todos los detectores)::

    Detection(bbox, clase, conf, track_id, calle, velocidad_kmh=0.0)

Detectores disponibles:

* :class:`VehicleDetector`: YOLOv8n + ByteTrack integrado de Ultralytics
  (``imgsz=640``). El Modo 2 lo usa como clasificador opcional en la fusión
  híbrida.
* :class:`CalibratedSceneDetector` (Modo 2): detección **híbrida calibrada**
  para la escena aérea 2D. Las cajas salen de la sustracción de fondo sobre
  la *capa limpia* (solo asfalto + vehículos, antes de dibujar HUD, semáforos
  y etiquetas), por lo que encuadran exactamente cada carrocería. Si YOLO está
  disponible y reconoce el blob (IoU >= ``SIM_IOU_FUSION``) se toma su clase y
  confianza; si no (las figuras 2D suelen dar baja confianza en un modelo
  entrenado con fotos), la clase se calibra por tamaño (lado mayor
  ``>= SIM_BUS_LARGO_MIN`` px -> ``bus``) y la confianza es el grado de
  relleno del blob.

Encuadre estricto (todas las vías): solo clases COCO 2 y 5, caja recortada al
frame, área mínima/máxima, proporción ancho/alto plausible por clase y punto
inferior-central dentro del polígono ROI (``cv2.pointPolygonTest``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import settings
from src.vision.tracker import CentroidTracker, SpeedEstimator, punto_base

logger = logging.getLogger(__name__)

BBox = tuple[int, int, int, int]
Poligono = Sequence[tuple[int, int]]


@dataclass(frozen=True)
class Detection:
    """Vehículo detectado.

    Attributes:
        bbox: Caja ``(x1, y1, x2, y2)`` en píxeles enteros del frame.
        clase: ``"car"`` o ``"bus"``.
        conf: Confianza en ``[0, 1]``.
        track_id: ID persistente del tracker (``None`` si aún no asignado).
        calle: Código de la ROI que contiene el punto inferior-central
            (``"A"``, ``"B"`` o un flujo del Modo 2); ``None`` si está fuera.
        velocidad_kmh: Velocidad estimada del ``track_id``.
    """

    bbox: BBox
    clase: str
    conf: float
    track_id: int | None
    calle: str | None
    velocidad_kmh: float = 0.0

    @property
    def punto_base(self) -> tuple[float, float]:
        """Punto inferior-central usado para la pertenencia a la ROI."""
        return punto_base(self.bbox)

    @property
    def area(self) -> int:
        """Área del bbox en píxeles."""
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


# ---------------------------------------------------------------------------
# Utilidades de encuadre estricto
# ---------------------------------------------------------------------------
def roi_a_contorno(poligono: Poligono) -> np.ndarray:
    """Convierte una lista de puntos en el contorno ``int32 (N, 1, 2)`` de OpenCV."""
    puntos = np.asarray(poligono, dtype=np.int32)
    if puntos.ndim != 2 or puntos.shape[0] < 3 or puntos.shape[1] != 2:
        raise ValueError("Una ROI necesita al menos 3 puntos (x, y)")
    return puntos.reshape((-1, 1, 2))


def preparar_rois(rois: Mapping[str, Poligono]) -> dict[str, np.ndarray]:
    """Convierte todas las ROIs a contornos de OpenCV."""
    return {nombre: roi_a_contorno(poligono) for nombre, poligono in rois.items()}


def asignar_calle(bbox: Sequence[float], rois: Mapping[str, np.ndarray]) -> str | None:
    """Devuelve la ROI que contiene el punto inferior-central del bbox.

    Usa ``cv2.pointPolygonTest`` (>= 0 incluye el borde). Si el punto cae en
    varias ROIs (solapadas) gana la primera declarada.
    """
    punto = punto_base(bbox)
    for nombre, contorno in rois.items():
        if cv2.pointPolygonTest(contorno, punto, False) >= 0:
            return nombre
    return None


def recortar_bbox(bbox: Sequence[float], ancho: int, alto: int) -> BBox:
    """Redondea y recorta un bbox ``xyxy`` a los límites del frame."""
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    x1, x2 = sorted((max(0, min(ancho - 1, x1)), max(0, min(ancho - 1, x2))))
    y1, y2 = sorted((max(0, min(alto - 1, y1)), max(0, min(alto - 1, y2))))
    return x1, y1, x2, y2


def bbox_valido(bbox: BBox, clase: str, frame_shape: Sequence[int]) -> bool:
    """Filtro de forma: descarta cajas que no pueden ser un auto o un bus.

    Comprueba clase válida, área mínima en píxeles, área máxima relativa al
    frame y proporción ancho/alto dentro del rango de la clase.
    """
    if clase not in (settings.CLASE_AUTO, settings.CLASE_BUS):
        return False
    x1, y1, x2, y2 = bbox
    ancho, alto = x2 - x1, y2 - y1
    if ancho <= 1 or alto <= 1:
        return False
    area = ancho * alto
    area_frame = int(frame_shape[0]) * int(frame_shape[1])
    if area < settings.BBOX_MIN_AREA_PX:
        return False
    if area_frame > 0 and area / area_frame > settings.BBOX_MAX_AREA_RATIO:
        return False
    proporcion = ancho / alto
    return (
        settings.BBOX_ASPECT_MIN[clase] <= proporcion <= settings.BBOX_ASPECT_MAX[clase]
    )


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersección sobre unión de dos bboxes ``xyxy``."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def cargar_modelo_yolo(model_path: str | Path = settings.YOLO_MODEL_PATH) -> Any:
    """Carga YOLOv8 desde ``models/`` o, si no existe, por nombre (descarga).

    Raises:
        ImportError: Si ``ultralytics`` no está instalado.
    """
    from ultralytics import YOLO  # import diferido: es pesado

    ruta = Path(model_path)
    origen = str(ruta) if ruta.exists() else settings.YOLO_MODEL_NAME
    logger.info("Cargando modelo YOLO desde %s", origen)
    return YOLO(origen)


# ---------------------------------------------------------------------------
# YOLOv8 + ByteTrack
# ---------------------------------------------------------------------------
class VehicleDetector:
    """YOLOv8n + ByteTrack con filtro de ROI poligonal y velocidad por ID.

    Args:
        rois: ``{"A": [(x, y), ...], "B": [...]}`` en coordenadas del frame.
        model_path: Ruta a ``yolov8n.pt``.
        conf: Umbral de confianza (0.4).
        imgsz: Tamaño de inferencia (640).
        frame_skip: Inferir 1 de cada ``frame_skip`` frames; en los demás se
            reutilizan las últimas detecciones (2 por defecto).
        metros_por_pixel: Calibración para convertir px/s a km/h.
        model: Modelo ya cargado (inyección para tests o para compartirlo).
    """

    def __init__(
        self,
        rois: Mapping[str, Poligono],
        model_path: str | Path = settings.YOLO_MODEL_PATH,
        conf: float = settings.CONF_THRESHOLD,
        imgsz: int = settings.YOLO_IMGSZ,
        frame_skip: int = settings.FRAME_SKIP,
        metros_por_pixel: float = settings.SIM_METROS_POR_PIXEL,
        model: Any | None = None,
    ) -> None:
        self.rois = preparar_rois(rois)
        self.model_path = Path(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.frame_skip = max(1, int(frame_skip))
        self.velocidades = SpeedEstimator(metros_por_pixel=metros_por_pixel)
        self._model = model
        self._frame_idx = 0
        self._ultimas: list[Detection] = []

    @property
    def model(self) -> Any:
        """Modelo YOLO (se carga la primera vez que se usa)."""
        if self._model is None:
            self._model = cargar_modelo_yolo(self.model_path)
        return self._model

    def detectar(self, frame: np.ndarray, t: float | None = None) -> list[Detection]:
        """Detecta y sigue vehículos en ``frame``.

        Una sola llamada a ``model.track`` sirve para ambas ROIs. En los frames
        saltados (``FRAME_SKIP``) devuelve las detecciones anteriores.
        """
        ahora = time.monotonic() if t is None else float(t)
        indice = self._frame_idx
        self._frame_idx += 1
        if indice % self.frame_skip != 0:
            return list(self._ultimas)
        resultados = self.model.track(
            frame,
            persist=True,
            tracker=settings.TRACKER_CONFIG,
            conf=self.conf,
            classes=settings.CLASES_VALIDAS,
            imgsz=self.imgsz,
            agnostic_nms=True,
            verbose=False,
        )
        self._ultimas = self._procesar(resultados, frame.shape, ahora)
        self.velocidades.purgar(ahora)
        return list(self._ultimas)

    def predecir_cajas(
        self, frame: np.ndarray, conf: float | None = None
    ) -> list[tuple[BBox, str, float]]:
        """Inferencia sin tracking ni ROI: ``[(bbox, clase, conf), ...]``.

        La usa el detector híbrido del Modo 2 para etiquetar blobs.
        """
        resultados = self.model.predict(
            frame,
            conf=self.conf if conf is None else conf,
            classes=settings.CLASES_VALIDAS,
            imgsz=self.imgsz,
            agnostic_nms=True,
            verbose=False,
        )
        alto, ancho = frame.shape[:2]
        cajas: list[tuple[BBox, str, float]] = []
        for xyxy, cls_id, confianza, _tid in _extraer_cajas(resultados):
            clase = settings.CLASES_COCO.get(cls_id)
            if clase is None:
                continue
            cajas.append((recortar_bbox(xyxy, ancho, alto), clase, confianza))
        return cajas

    def reiniciar(self) -> None:
        """Reinicia contadores, velocidades y el estado interno de ByteTrack."""
        self._frame_idx = 0
        self._ultimas = []
        self.velocidades.reiniciar()
        predictor = getattr(self._model, "predictor", None)
        for trk in getattr(predictor, "trackers", None) or []:
            try:
                trk.reset()
            except AttributeError:
                logger.debug("El tracker no soporta reset(); se ignora")

    def _procesar(
        self, resultados: Any, frame_shape: Sequence[int], t: float
    ) -> list[Detection]:
        alto, ancho = int(frame_shape[0]), int(frame_shape[1])
        detecciones: list[Detection] = []
        for xyxy, cls_id, confianza, track_id in _extraer_cajas(resultados):
            clase = settings.CLASES_COCO.get(cls_id)
            if clase is None or confianza < self.conf:
                continue
            bbox = recortar_bbox(xyxy, ancho, alto)
            if not bbox_valido(bbox, clase, frame_shape):
                continue
            calle = asignar_calle(bbox, self.rois)
            if calle is None:
                continue
            velocidad = 0.0
            if track_id is not None:
                velocidad = self.velocidades.actualizar(track_id, punto_base(bbox), t)
            detecciones.append(
                Detection(
                    bbox=bbox,
                    clase=clase,
                    conf=round(confianza, 3),
                    track_id=track_id,
                    calle=calle,
                    velocidad_kmh=round(velocidad, 1),
                )
            )
        return detecciones


def _extraer_cajas(
    resultados: Any,
) -> list[tuple[list[float], int, float, int | None]]:
    """Normaliza la salida de Ultralytics a ``[(xyxy, cls, conf, id), ...]``."""
    if not resultados:
        return []
    boxes = getattr(resultados[0], "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy().tolist()
    clases = boxes.cls.cpu().numpy().astype(int).tolist()
    confs = boxes.conf.cpu().numpy().tolist()
    ids_tensor = getattr(boxes, "id", None)
    ids: list[int | None] = (
        ids_tensor.cpu().numpy().astype(int).tolist()
        if ids_tensor is not None
        else [None] * len(clases)
    )
    return [
        (caja, int(c), float(p), None if i is None else int(i))
        for caja, c, p, i in zip(xyxy, clases, confs, ids)
    ]


# ---------------------------------------------------------------------------
# Modo 2: detección híbrida calibrada sobre la capa limpia
# ---------------------------------------------------------------------------
class CalibratedSceneDetector:
    """Detector híbrido para la escena aérea 2D (mismo contrato ``Detection``).

    Args:
        rois: ROIs poligonales (por avenida o por flujo/carril).
        fondo: Imagen BGR de la calzada vacía (mismo tamaño que la capa limpia).
        metros_por_pixel: Calibración de la escena (``SIM_METROS_POR_PIXEL``).
        yolo: :class:`VehicleDetector` opcional para la fusión con YOLO.
        solo_roi: Si es ``True`` descarta vehículos fuera de toda ROI; si es
            ``False`` los devuelve con ``calle=None`` (útil para dibujarlos).
        frame_skip_yolo: Consultar YOLO 1 de cada N frames (coste en CPU).
    """

    def __init__(
        self,
        rois: Mapping[str, Poligono],
        fondo: np.ndarray | None = None,
        metros_por_pixel: float = settings.SIM_METROS_POR_PIXEL,
        yolo: VehicleDetector | None = None,
        solo_roi: bool = False,
        frame_skip_yolo: int = 6,
    ) -> None:
        self.rois = preparar_rois(rois)
        self.fondo = fondo
        self.yolo = yolo
        self.solo_roi = solo_roi
        self.frame_skip_yolo = max(1, int(frame_skip_yolo))
        self.velocidades = SpeedEstimator(metros_por_pixel=metros_por_pixel)
        self.ids = CentroidTracker()
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._frame_idx = 0
        self._yolo_cache: list[tuple[BBox, str, float]] = []
        self.ultimo_origen: str = "CALIBRADO"

    def set_fondo(self, fondo: np.ndarray) -> None:
        """Define la imagen de calzada vacía usada para la sustracción."""
        self.fondo = fondo.copy()

    def reiniciar(self) -> None:
        """Reinicia IDs, velocidades y caché de YOLO."""
        self.ids.reiniciar()
        self.velocidades.reiniciar()
        self._frame_idx = 0
        self._yolo_cache = []

    def detectar(
        self, capa_limpia: np.ndarray, t: float | None = None
    ) -> list[Detection]:
        """Detecta vehículos en la capa limpia (sin HUD ni semáforos).

        Raises:
            RuntimeError: Si no se definió la imagen de fondo.
        """
        if self.fondo is None:
            raise RuntimeError("CalibratedSceneDetector necesita set_fondo() previo")
        ahora = time.monotonic() if t is None else float(t)
        blobs = self._blobs(capa_limpia)
        etiquetas = self._etiquetas_yolo(capa_limpia, [b for b, _ in blobs])
        track_ids = self.ids.actualizar([b for b, _ in blobs])
        detecciones: list[Detection] = []
        for (bbox, relleno), (clase, conf), track_id in zip(
            blobs, etiquetas, track_ids
        ):
            calle = asignar_calle(bbox, self.rois)
            if calle is None and self.solo_roi:
                continue
            velocidad = self.velocidades.actualizar(track_id, punto_base(bbox), ahora)
            detecciones.append(
                Detection(
                    bbox=bbox,
                    clase=clase,
                    conf=round(conf if conf > 0 else relleno, 3),
                    track_id=track_id,
                    calle=calle,
                    velocidad_kmh=round(velocidad, 1),
                )
            )
        self.velocidades.purgar(ahora)
        return detecciones

    def _blobs(self, capa: np.ndarray) -> list[tuple[BBox, float]]:
        """Sustracción de fondo -> máscara -> contornos -> cajas ajustadas."""
        diferencia = cv2.absdiff(capa, self.fondo)
        gris = diferencia.max(axis=2) if diferencia.ndim == 3 else diferencia
        _, mascara = cv2.threshold(
            gris.astype(np.uint8), settings.SIM_DIFF_UMBRAL, 255, cv2.THRESH_BINARY
        )
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, self._kernel)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, self._kernel)
        contornos, _ = cv2.findContours(
            mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        alto, ancho = capa.shape[:2]
        blobs: list[tuple[BBox, float]] = []
        for contorno in contornos:
            area = cv2.contourArea(contorno)
            if area < settings.SIM_BLOB_AREA_MIN:
                continue
            x, y, w, h = cv2.boundingRect(contorno)
            bbox = recortar_bbox((x, y, x + w, y + h), ancho, alto)
            clase = self._clase_por_tamano(bbox)
            if not bbox_valido(bbox, clase, capa.shape):
                continue
            relleno = float(min(0.99, area / max(1.0, w * h)))
            blobs.append((bbox, relleno))
        blobs.sort(key=lambda item: (item[0][1], item[0][0]))
        return blobs

    @staticmethod
    def _clase_por_tamano(bbox: BBox) -> str:
        x1, y1, x2, y2 = bbox
        lado_mayor = max(x2 - x1, y2 - y1)
        return (
            settings.CLASE_BUS
            if lado_mayor >= settings.SIM_BUS_LARGO_MIN
            else settings.CLASE_AUTO
        )

    def _etiquetas_yolo(
        self, capa: np.ndarray, cajas: Sequence[BBox]
    ) -> list[tuple[str, float]]:
        """Clase y confianza por blob: YOLO si coincide, si no calibración."""
        calibradas = [(self._clase_por_tamano(b), 0.0) for b in cajas]
        if self.yolo is None:
            self.ultimo_origen = "CALIBRADO"
            return calibradas
        if self._frame_idx % self.frame_skip_yolo == 0:
            try:
                self._yolo_cache = self.yolo.predecir_cajas(capa, conf=0.25)
            except (ImportError, RuntimeError, OSError) as exc:
                logger.warning("YOLO no disponible en Modo 2 (%s); uso calibrado", exc)
                self.yolo = None
                self._yolo_cache = []
        self._frame_idx += 1
        coincidencias = 0
        etiquetas: list[tuple[str, float]] = []
        for caja, calibrada in zip(cajas, calibradas):
            mejor: tuple[float, str, float] | None = None
            for caja_yolo, clase, conf in self._yolo_cache:
                valor = iou(caja, caja_yolo)
                if valor >= settings.SIM_IOU_FUSION and (
                    mejor is None or valor > mejor[0]
                ):
                    mejor = (valor, clase, conf)
            if mejor is None:
                etiquetas.append(calibrada)
            else:
                coincidencias += 1
                etiquetas.append((mejor[1], mejor[2]))
        self.ultimo_origen = "HIBRIDO" if coincidencias else "CALIBRADO"
        return etiquetas


def con_velocidad(det: Detection, velocidad_kmh: float) -> Detection:
    """Copia de ``det`` con otra velocidad (las detecciones son inmutables)."""
    return replace(det, velocidad_kmh=round(float(velocidad_kmh), 1))
