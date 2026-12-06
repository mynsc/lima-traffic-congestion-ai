"""Genera datos sintéticos realistas para desarrollar y demostrar el dashboard.

Simula, segundo a segundo, una intersección con colas reales y usa la MISMA
máquina de estados (:class:`TrafficController`) y el MISMO repositorio que el
sistema en vivo, así que cada ciclo cumple las reglas del proyecto (fórmula
con clamp, amarillo de 3 s, rojo simétrico, emergencias de 15 s):

* Llegadas de Poisson por avenida con horas punta de Lima (07-09 h y
  17-20 h) y la Av. A más cargada que la Av. B.
* Salida en verde con un intervalo de saturación de ~2 s por vehículo.
* El snapshot que recibe la FSM es la cola real, limitada a lo que cabe en
  la ROI (``--capacidad-roi``), separada en autos y buses (~12 % buses).
* Días alternos en modo ``ADAPTATIVO`` y ``FIJO`` para la comparativa.
* Emergencias aleatorias (``EMERGENCY_OVERRIDE``), unas 2 por hora.

Uso::

    python scripts/seed_demo_data.py                 # 4 días, BD por defecto
    python scripts/seed_demo_data.py --dias 6 --reset --semilla 7
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from config import settings  # noqa: E402
from src.controller.traffic_logic import Conteo, Luz, TrafficController  # noqa: E402
from src.database.repository import TrafficRepository  # noqa: E402

logger = logging.getLogger("seed_demo_data")

HORA_INICIO = 6
HORA_FIN = 22
PROPORCION_BUSES = 0.12
EMERGENCIAS_POR_HORA = 2.0
# Vehículos por minuto en hora valle; las horas punta multiplican la tasa.
TASA_BASE_VEH_MIN: dict[str, float] = {settings.CALLE_A: 9.0, settings.CALLE_B: 5.0}


@dataclass
class Cola:
    """Cola de una avenida: autos y buses esperando."""

    autos: float = 0.0
    buses: float = 0.0

    @property
    def total(self) -> float:
        """Vehículos en cola."""
        return self.autos + self.buses


def factor_hora(hora: float) -> float:
    """Multiplicador de demanda según la hora del día (dos picos gaussianos)."""
    manana = 1.6 * math.exp(-(((hora - 8.0) / 1.0) ** 2))
    tarde = 1.8 * math.exp(-(((hora - 18.5) / 1.3) ** 2))
    return 0.55 + manana + tarde


def poisson(rng: random.Random, lam: float) -> int:
    """Muestra de Poisson (Knuth), suficiente para tasas pequeñas por segundo."""
    if lam <= 0:
        return 0
    limite, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limite:
            return k
        k += 1


def simular_dia(
    repositorio: TrafficRepository,
    dia: datetime,
    modo: str,
    rng: random.Random,
    capacidad_roi: int,
) -> tuple[int, int]:
    """Simula un día de ``HORA_INICIO`` a ``HORA_FIN`` en el modo dado.

    Returns:
        ``(ciclos guardados, emergencias activadas)``.
    """
    inicio = dia.replace(hour=HORA_INICIO, minute=0, second=0, microsecond=0)
    reloj_seg = [0.0]

    def reloj() -> datetime:
        return inicio + timedelta(seconds=reloj_seg[0])

    controller = TrafficController(modo=modo, reloj=reloj)
    colas = {calle: Cola() for calle in settings.CALLES}
    duracion = (HORA_FIN - HORA_INICIO) * 3600
    guardados = emergencias = 0
    prob_emergencia = EMERGENCIAS_POR_HORA / 3600.0
    for segundo in range(duracion):
        hora = HORA_INICIO + segundo / 3600.0
        estado = controller.estado()
        for calle, cola in colas.items():
            lam = TASA_BASE_VEH_MIN[calle] * factor_hora(hora) / 60.0
            for _ in range(poisson(rng, lam)):
                if rng.random() < PROPORCION_BUSES:
                    cola.buses += 1
                else:
                    cola.autos += 1
            if estado.luz(calle) == Luz.VERDE and cola.total > 0:
                atendidos = min(cola.total, 1.0 / settings.SEGUNDOS_POR_VEHICULO)
                parte_bus = cola.buses / cola.total
                cola.buses = max(0.0, cola.buses - atendidos * parte_bus)
                cola.autos = max(0.0, cola.autos - atendidos * (1 - parte_bus))
        if rng.random() < prob_emergencia and controller.emergencia():
            emergencias += 1
        conteos = {
            calle: _snapshot(cola, capacidad_roi) for calle, cola in colas.items()
        }
        estado = controller.tick(1.0, conteos)
        reloj_seg[0] = controller.tiempo_simulado
        for ciclo in estado.ciclos_cerrados:
            if repositorio.guardar_ciclo(ciclo) is not None:
                guardados += 1
    return guardados, emergencias


def _snapshot(cola: Cola, capacidad_roi: int) -> Conteo:
    """Lo que vería la cámara: la cola recortada a la capacidad de la ROI."""
    total = cola.total
    if total <= 0:
        return Conteo()
    visibles = min(total, float(capacidad_roi))
    buses = int(round(visibles * cola.buses / total))
    autos = int(round(visibles)) - buses
    return Conteo(autos=max(0, autos), buses=max(0, buses))


def borrar_base(db_path: Path) -> None:
    """Elimina la base y sus archivos WAL/SHM."""
    for sufijo in ("", "-wal", "-shm"):
        ruta = Path(f"{db_path}{sufijo}")
        if ruta.exists():
            ruta.unlink()


def parsear_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Datos demo de Smart Traffic Lima")
    parser.add_argument("--db", default=str(settings.DB_PATH), help="Ruta SQLite")
    parser.add_argument("--dias", type=int, default=4, help="Días a simular (>= 2)")
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--capacidad-roi", type=int, default=25)
    parser.add_argument(
        "--reset", action="store_true", help="Borra la base antes de sembrar"
    )
    parser.add_argument(
        "--hasta",
        default=None,
        help="Último día simulado (YYYY-MM-DD). Por defecto: ayer",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Siembra la base de datos y muestra un resumen por modo."""
    logging.basicConfig(level=logging.WARNING, format=settings.LOG_FORMAT)
    args = parsear_argumentos(argv)
    db_path = Path(args.db)
    if args.reset:
        borrar_base(db_path)
    repositorio = TrafficRepository(db_path)
    repositorio.inicializar_calles(settings.CALLES_MODO2)
    rng = random.Random(args.semilla)
    dias = max(2, args.dias)
    ultimo = (
        datetime.strptime(args.hasta, "%Y-%m-%d")
        if args.hasta
        else datetime.now() - timedelta(days=1)
    )
    total_ciclos = total_emergencias = 0
    for i in range(dias):
        dia = ultimo - timedelta(days=dias - 1 - i)
        modo = settings.MODO_ADAPTATIVO if i % 2 == 0 else settings.MODO_FIJO
        ciclos, emergencias = simular_dia(
            repositorio, dia, modo, rng, args.capacidad_roi
        )
        total_ciclos += ciclos
        total_emergencias += emergencias
        print(
            f"{dia:%Y-%m-%d}  {modo:<10s}  ciclos={ciclos:5d}  "
            f"emergencias={emergencias}"
        )
    detalle = repositorio.ciclos_detalle()
    print(f"\nTotal: {total_ciclos} ciclos, {total_emergencias} emergencias")
    print(f"Base de datos: {db_path.resolve()}")
    print("\nComparativa por modo:")
    print(TrafficRepository.comparativa_modos(detalle).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
