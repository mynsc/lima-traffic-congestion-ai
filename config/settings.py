"""Configuración central de Smart Traffic Lima.

Todas las constantes del sistema viven aquí: rutas, parámetros de YOLO, fórmula
del tiempo verde, máquina de estados, base de datos y simulador aéreo 2D
(Modo 2). Ningún otro módulo debe definir "números mágicos".
"""

from __future__ import annotations

import logging
from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
DB_PATH: Path = DATA_DIR / "traffic_system.db"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: int = logging.INFO
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# ---------------------------------------------------------------------------
# Detección y tracking (YOLOv8 + ByteTrack de Ultralytics)
# ---------------------------------------------------------------------------
YOLO_MODEL_NAME: str = "yolov8n.pt"
YOLO_MODEL_PATH: Path = MODELS_DIR / YOLO_MODEL_NAME
YOLO_IMGSZ: int = 640
FRAME_SKIP: int = 2
CONF_THRESHOLD: float = 0.4
TRACKER_CONFIG: str = "bytetrack.yaml"

COCO_CAR_ID: int = 2
COCO_BUS_ID: int = 5
CLASE_AUTO: str = "car"
CLASE_BUS: str = "bus"
CLASES_COCO: dict[int, str] = {COCO_CAR_ID: CLASE_AUTO, COCO_BUS_ID: CLASE_BUS}
CLASES_VALIDAS: list[int] = [COCO_CAR_ID, COCO_BUS_ID]

# Filtro estricto de encuadre: descarta cajas que no tienen forma de vehículo.
# Área relativa al frame (fracción del total de píxeles).
BBOX_MIN_AREA_PX: int = 120
BBOX_MAX_AREA_RATIO: float = 0.25
# Relación ancho/alto admitida (cenital o en perspectiva, ambos sentidos).
BBOX_ASPECT_MIN: dict[str, float] = {CLASE_AUTO: 0.25, CLASE_BUS: 0.15}
BBOX_ASPECT_MAX: dict[str, float] = {CLASE_AUTO: 4.0, CLASE_BUS: 6.5}

# ---------------------------------------------------------------------------
# Ventana de snapshot y velocidad
# ---------------------------------------------------------------------------
SNAPSHOT_WINDOW_SEG: float = 3.0
SPEED_WINDOW_SEG: float = 1.0
SPEED_SMOOTHING: float = 0.35  # factor EMA (0 = sin cambio, 1 = sin suavizado)
SPEED_MIN_SAMPLES: int = 3
TRACK_TTL_SEG: float = 2.0
THROUGHPUT_WINDOW_SEG: float = 60.0

# ---------------------------------------------------------------------------
# Lógica semafórica (D5, D6, D7, D8)
# ---------------------------------------------------------------------------
PESO_AUTO: float = 2.5
PESO_BUS: float = 5.0
VERDE_BASE: float = 5.0
VERDE_MIN: float = 15.0
VERDE_MAX: float = 60.0
AMARILLO_SEG: float = 3.0
VERDE_FIJO: float = 30.0
VERDE_EMERGENCIA: float = 15.0
# Intervalo de saturación: segundos de verde que necesita cada vehículo de la
# cola para cruzar (se usa para estimar vehículos atendidos por ciclo).
SEGUNDOS_POR_VEHICULO: float = 2.0

MODO_ADAPTATIVO: str = "ADAPTATIVO"
MODO_FIJO: str = "FIJO"
MODOS: tuple[str, str] = (MODO_ADAPTATIVO, MODO_FIJO)
MODO_INICIAL: str = MODO_ADAPTATIVO

EVENTO_NORMAL: str = "NORMAL"
EVENTO_EMERGENCIA: str = "EMERGENCY_OVERRIDE"

CALLE_A: str = "A"
CALLE_B: str = "B"
CALLES: tuple[str, str] = (CALLE_A, CALLE_B)

# ---------------------------------------------------------------------------
# Teclas del Modo 2
# ---------------------------------------------------------------------------
TECLA_MODO: tuple[int, ...] = (ord("m"), ord("M"))
TECLA_EMERGENCIA: tuple[int, ...] = (ord("e"), ord("E"))
TECLA_PAUSA: tuple[int, ...] = (ord("p"), ord("P"))
TECLA_REINICIAR: tuple[int, ...] = (ord("r"), ord("R"))
TECLA_SALIR: tuple[int, ...] = (27, ord("q"), ord("Q"))  # ESC, q, Q

# ---------------------------------------------------------------------------
# Colores BGR (OpenCV)
# ---------------------------------------------------------------------------
COLOR_AUTO: tuple[int, int, int] = (60, 200, 60)  # verde
COLOR_BUS: tuple[int, int, int] = (230, 120, 30)  # azul
COLOR_LUZ: dict[str, tuple[int, int, int]] = {
    "VERDE": (40, 210, 40),
    "AMARILLO": (0, 215, 255),
    "ROJO": (40, 40, 230),
    "APAGADO": (55, 55, 55),
}
COLOR_PANEL: tuple[int, int, int] = (30, 30, 34)
COLOR_TEXTO: tuple[int, int, int] = (235, 235, 235)
COLOR_TEXTO_SUAVE: tuple[int, int, int] = (160, 160, 165)
COLOR_EMERGENCIA: tuple[int, int, int] = (0, 0, 255)

# ---------------------------------------------------------------------------
# Modo 2: simulador aéreo 2D (vista cenital fija)
# ---------------------------------------------------------------------------
SIM_ANCHO: int = 960  # viewport visible de la escena (sin panel lateral)
SIM_ALTO: int = 720
SIM_PANEL_ANCHO: int = 340
SIM_FPS: int = 30
SIM_SEMILLA: int | None = None

# Mundo 2D más amplio que el viewport (para explorar con zoom y paneo).
SIM_MUNDO_ANCHO: int = 1500
SIM_MUNDO_ALTO: int = 1150
SIM_CENTRO: tuple[int, int] = (SIM_MUNDO_ANCHO // 2, SIM_MUNDO_ALTO // 2)

# Geometría: 2 carriles por sentido, 4 por avenida, 8 en total.
SIM_CARRILES_POR_SENTIDO: int = 2
SIM_ANCHO_CARRIL: int = 34  # píxeles
SIM_SEPARACION_CENTRAL: int = 2  # mitad del ancho de la doble línea amarilla
SIM_MEDIA_CALZADA: int = (
    SIM_CARRILES_POR_SENTIDO * SIM_ANCHO_CARRIL + SIM_SEPARACION_CENTRAL
)
SIM_ANCHO_PASO_CEBRA: int = 22
SIM_DISTANCIA_PARE: int = 8  # separación entre el paso de cebra y la línea de pare
# Distancia del centro del cruce a cada línea de pare (zona de giro).
SIM_RADIO_CRUCE: int = SIM_MEDIA_CALZADA + SIM_ANCHO_PASO_CEBRA + SIM_DISTANCIA_PARE
SIM_ANCHO_VEREDA: int = 26
SIM_RADIO_BORDILLO: int = 30  # esquinas redondeadas de las veredas
SIM_METROS_POR_PIXEL: float = 0.15  # 1 px = 15 cm  (auto de 4.5 m ~ 30 px)

# Flujos: (avenida, sentido). La avenida A es vertical y la B horizontal.
FLUJO_A_NS: str = "A_NS"
FLUJO_A_SN: str = "A_SN"
FLUJO_B_OE: str = "B_OE"
FLUJO_B_EO: str = "B_EO"
FLUJOS: tuple[str, str, str, str] = (FLUJO_A_NS, FLUJO_A_SN, FLUJO_B_OE, FLUJO_B_EO)
FLUJO_AVENIDA: dict[str, str] = {
    FLUJO_A_NS: CALLE_A,
    FLUJO_A_SN: CALLE_A,
    FLUJO_B_OE: CALLE_B,
    FLUJO_B_EO: CALLE_B,
}
FLUJO_ETIQUETA: dict[str, str] = {
    FLUJO_A_NS: "AV. A (N→S)",
    FLUJO_A_SN: "AV. A (S→N)",
    FLUJO_B_OE: "AV. B (O→E)",
    FLUJO_B_EO: "AV. B (E→O)",
}
# Etiquetas ASCII para OpenCV (cv2.putText no dibuja flechas Unicode).
FLUJO_ETIQUETA_CV: dict[str, str] = {
    FLUJO_A_NS: "AV. A (N->S)",
    FLUJO_A_SN: "AV. A (S->N)",
    FLUJO_B_OE: "AV. B (O->E)",
    FLUJO_B_EO: "AV. B (E->O)",
}
# El Modo 2 registra un ciclo por sentido (4 fases exclusivas).
CALLES_MODO2_SENTIDOS: dict[str, dict[str, object]] = {
    flujo: {"nombre": f"Sim. {FLUJO_ETIQUETA[flujo]}", "roi": []} for flujo in FLUJOS
}
COLOR_ROI_SENTIDO: dict[str, tuple[int, int, int]] = {
    FLUJO_A_NS: (255, 191, 0),
    FLUJO_A_SN: (255, 120, 40),
    FLUJO_B_OE: (220, 40, 220),
    FLUJO_B_EO: (110, 70, 245),
}
# Nombres de 2 avenidas (A/B), usados por el script de datos demo.
CALLES_MODO2: dict[str, dict[str, object]] = {
    CALLE_A: {"nombre": "Sim. Avenida A (vertical)", "roi": []},
    CALLE_B: {"nombre": "Sim. Avenida B (horizontal)", "roi": []},
}

# Vehículos (dimensiones en píxeles: largo x ancho, vista cenital).
SIM_AUTO_LARGO: int = 30
SIM_AUTO_ANCHO: int = 16
SIM_BUS_LARGO: int = 66
SIM_BUS_ANCHO: int = 22
SIM_PROB_BUS: float = 0.15
# Colores de carrocería BGR de alto contraste frente al asfalto gris. Se evitan
# el blanco y el amarillo de la señalización para que la sustracción de fondo
# no parta un vehículo en dos al pasar sobre una línea de pare o una flecha.
SIM_COLORES_AUTO: tuple[tuple[int, int, int], ...] = (
    (40, 40, 220),
    (180, 105, 255),
    (30, 160, 240),
    (200, 90, 40),
    (40, 170, 60),
    (150, 60, 170),
)
SIM_COLOR_BUS: tuple[int, int, int] = (20, 200, 250)

# Cinemática (unidades: px, s).
SIM_VEL_MAX_AUTO: float = 95.0  # ~51 km/h con 0.15 m/px
SIM_VEL_MAX_BUS: float = 75.0  # ~40 km/h
SIM_ACELERACION: float = 70.0  # px/s^2
SIM_DESACELERACION: float = 160.0  # px/s^2 (frenado confortable)
SIM_DISTANCIA_SEGURIDAD: float = 10.0  # hueco mínimo entre parachoques (px)
SIM_TIEMPO_REACCION: float = 0.6  # s, añade hueco proporcional a la velocidad
SIM_VARIACION_VEL: float = 0.12  # +-12 % de velocidad deseada por conductor
SIM_ACEL_LATERAL: float = 40.0  # px/s^2: limita la velocidad en las curvas
SIM_PROB_GIRO: float = 0.3  # probabilidad de girar (der. o izq. según el carril)

# Tasas de llegada (vehículos por minuto) por flujo para cada escenario.
SIM_ESCENARIOS: dict[str, dict[str, float]] = {
    "BAJO": {FLUJO_A_NS: 4, FLUJO_A_SN: 4, FLUJO_B_OE: 4, FLUJO_B_EO: 4},
    "MEDIO": {FLUJO_A_NS: 8, FLUJO_A_SN: 8, FLUJO_B_OE: 8, FLUJO_B_EO: 8},
    "INTENSO": {FLUJO_A_NS: 13, FLUJO_A_SN: 13, FLUJO_B_OE: 13, FLUJO_B_EO: 13},
    "ASIMETRICO": {FLUJO_A_NS: 18, FLUJO_A_SN: 14, FLUJO_B_OE: 4, FLUJO_B_EO: 3},
}
SIM_ESCENARIO_INICIAL: str = "ASIMETRICO"

# Longitud de la ROI de cada sentido (sus 2 carriles, antes de la línea de pare).
SIM_LONGITUD_ROI: int = 330
# Detección calibrada (sustracción de fondo sobre la capa limpia de vehículos).
SIM_DIFF_UMBRAL: int = 38
SIM_BLOB_AREA_MIN: int = 180
SIM_BUS_LARGO_MIN: int = 48  # lado mayor (px) a partir del cual es bus
SIM_YOLO_HIBRIDO: bool = True  # intenta YOLO y usa la detección calibrada si falla
SIM_IOU_FUSION: float = 0.45

# Cámara del Modo 2 (zoom con rueda o +/-, paneo con arrastre o flechas).
SIM_ZOOM_MIN: float = 0.7
SIM_ZOOM_MAX: float = 2.4
SIM_ZOOM_PASO: float = 1.12
SIM_PAN_PASO: int = 60  # píxeles de pantalla por pulsación de flecha
