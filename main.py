"""Punto de entrada de Smart Traffic Lima.

``python main.py`` abre el launcher (customtkinter) con el **Modo 2**: una
simulación aérea 2D de una intersección de 8 carriles con 4 fases exclusivas,
detección por ROI y registro de ciclos en SQLite. El launcher también muestra
los indicadores guardados, abre el dashboard de Streamlit y exporta a CSV.

Atajo de línea de comandos (sin launcher)::

    python main.py --modo 2 --escenario INTENSO --semilla 7
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np

from config import settings
from src.controller.traffic_logic import FourPhaseController
from src.database.repository import TrafficRepository
from src.simulation.intersection_sim import IntersectionSimulation

logger = logging.getLogger("smart_traffic_lima")

DASHBOARD_APP: Path = settings.BASE_DIR / "dashboard" / "app.py"
PASOS_VISTA_PREVIA: int = 240  # 8 s simulados antes de capturar la vista previa


def configurar_logging() -> None:
    """Logging a consola con el formato de ``settings``."""
    logging.basicConfig(level=settings.LOG_LEVEL, format=settings.LOG_FORMAT)


# ---------------------------------------------------------------------------
# Modo 2
# ---------------------------------------------------------------------------
def ejecutar_modo2(
    repositorio: TrafficRepository,
    escenario: str = settings.SIM_ESCENARIO_INICIAL,
    semilla: int | None = settings.SIM_SEMILLA,
    usar_yolo: bool = settings.SIM_YOLO_HIBRIDO,
    modo: str = settings.MODO_INICIAL,
) -> None:
    """Abre la ventana OpenCV del Modo 2 (bloqueante hasta ``Q``/``ESC``)."""
    simulacion = IntersectionSimulation(
        controller=FourPhaseController(modo=modo),
        repositorio=repositorio,
        escenario=escenario,
        semilla=semilla,
        usar_yolo=usar_yolo,
    )
    simulacion.ejecutar()


def vista_previa_modo2(escenario: str, semilla: int | None) -> np.ndarray:
    """Imagen BGR del viewport del Modo 2 tras unos segundos de tráfico.

    Usa la simulación tal cual (sin base de datos ni YOLO) y solo lee su
    render: no altera la visualización 2D.
    """
    simulacion = IntersectionSimulation(
        controller=FourPhaseController(),
        repositorio=None,
        escenario=escenario,
        semilla=7 if semilla is None else semilla,
        usar_yolo=False,
    )
    for _ in range(PASOS_VISTA_PREVIA):
        simulacion.paso(1.0 / settings.SIM_FPS)
    return simulacion.camara.proyectar(simulacion.render_mundo())


# ---------------------------------------------------------------------------
# Datos y dashboard
# ---------------------------------------------------------------------------
def resumen_datos(repositorio: TrafficRepository) -> dict[str, object]:
    """KPIs globales y comparativa por modo para la vista de datos."""
    detalle = repositorio.ciclos_detalle()
    comparativa = TrafficRepository.comparativa_modos(detalle)
    return {
        "kpis": TrafficRepository.resumen_kpis(detalle),
        "comparativa": comparativa.to_dict("records"),
    }


def exportar_csv(repositorio: TrafficRepository, ruta: str | Path) -> int:
    """Exporta el detalle de ciclos a CSV y devuelve el número de filas."""
    detalle = repositorio.ciclos_detalle()
    detalle.to_csv(ruta, index=False, encoding="utf-8")
    logger.info("Exportadas %d filas a %s", len(detalle), ruta)
    return len(detalle)


def abrir_dashboard() -> subprocess.Popen[bytes]:
    """Lanza ``streamlit run dashboard/app.py`` en un proceso aparte."""
    if not DASHBOARD_APP.exists():
        raise FileNotFoundError(f"No existe {DASHBOARD_APP}")
    if importlib.util.find_spec("streamlit") is None:
        raise ModuleNotFoundError("Instala streamlit: pip install -r requirements.txt")
    logger.info("Abriendo dashboard: %s", DASHBOARD_APP)
    return subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(DASHBOARD_APP)],
        cwd=str(settings.BASE_DIR),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parsear_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    """Argumentos opcionales para saltar el launcher."""
    parser = argparse.ArgumentParser(description="Smart Traffic Lima")
    parser.add_argument("--modo", choices=("2",), help="Ejecuta el Modo 2 directo")
    parser.add_argument(
        "--escenario",
        choices=tuple(settings.SIM_ESCENARIOS),
        default=settings.SIM_ESCENARIO_INICIAL,
        help="Tráfico inicial del Modo 2",
    )
    parser.add_argument("--semilla", type=int, default=settings.SIM_SEMILLA)
    parser.add_argument("--sin-yolo", action="store_true", help="No cargar YOLOv8")
    parser.add_argument("--db", default=str(settings.DB_PATH), help="Ruta de SQLite")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Arranca el launcher o el Modo 2 directo."""
    configurar_logging()
    args = parsear_argumentos(argv)
    repositorio = TrafficRepository(args.db)
    usar_yolo = not args.sin_yolo

    if args.modo == "2":
        ejecutar_modo2(repositorio, args.escenario, args.semilla, usar_yolo)
        return 0

    from src.ui.launcher import Launcher, OpcionesModo2

    def modo2(opciones: OpcionesModo2) -> None:
        ejecutar_modo2(
            repositorio,
            opciones.escenario,
            opciones.semilla,
            opciones.usar_yolo,
            opciones.modo,
        )

    Launcher(
        on_modo2=modo2,
        on_dashboard=abrir_dashboard,
        on_exportar=lambda ruta: exportar_csv(repositorio, ruta),
        obtener_resumen=lambda: resumen_datos(repositorio),
        generar_vista_previa=vista_previa_modo2,
        opciones_iniciales=OpcionesModo2(
            escenario=args.escenario,
            modo=settings.MODO_INICIAL,
            semilla=args.semilla,
            usar_yolo=usar_yolo,
        ),
    ).ejecutar()
    return 0


if __name__ == "__main__":
    sys.exit(main())
