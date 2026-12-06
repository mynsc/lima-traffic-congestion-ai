"""Pruebas del controlador de 4 fases exclusivas del Modo 2."""

from __future__ import annotations

import math
from datetime import datetime

from config import settings
from src.controller.traffic_logic import (
    CicloCerrado,
    Conteo,
    FaseSentido,
    FourPhaseController,
    Luz,
    TrafficController,
)

NS, SN, OE, EO = settings.FLUJOS


def reloj() -> datetime:
    return datetime(2026, 1, 1, 8, 0, 0)


def avanzar(
    ctrl: FourPhaseController,
    segundos: float,
    conteos: dict[str, Conteo] | None = None,
    paso: float = 0.1,
) -> list[CicloCerrado]:
    ciclos: list[CicloCerrado] = []
    for _ in range(int(math.ceil(segundos / paso - 1e-9))):
        ciclos.extend(ctrl.tick(paso, conteos).ciclos_cerrados)
    return ciclos


def test_orden_de_fases() -> None:
    ctrl = FourPhaseController(modo=settings.MODO_FIJO, reloj=reloj)
    vistas = [ctrl.fase]
    for _ in range(8):
        ctrl.tick(ctrl.estado().segundos_restantes + 1e-6)
        vistas.append(ctrl.fase)
    assert [f.value for f in vistas] == [
        "VERDE_NS",
        "AMARILLO_NS",
        "VERDE_SN",
        "AMARILLO_SN",
        "VERDE_OE",
        "AMARILLO_OE",
        "VERDE_EO",
        "AMARILLO_EO",
        "VERDE_NS",
    ]


def test_exclusion_mutua_estricta() -> None:
    ctrl = FourPhaseController(reloj=reloj)
    for paso in range(4000):
        estado = ctrl.tick(0.1, {NS: Conteo(paso % 13, 1)})
        no_rojos = [s for s in settings.FLUJOS if estado.luz(s) != Luz.ROJO]
        assert no_rojos == [estado.sentido_activo]


def test_amarillo_dura_tres_segundos() -> None:
    ctrl = FourPhaseController(modo=settings.MODO_FIJO, reloj=reloj)
    avanzar(ctrl, settings.VERDE_FIJO + 0.05)
    assert ctrl.fase == FaseSentido.AMARILLO_NS
    assert math.isclose(ctrl.estado().duracion_fase, settings.AMARILLO_SEG)


def test_verde_adaptativo_usa_snapshot_del_sentido() -> None:
    ctrl = FourPhaseController(reloj=reloj)
    conteos = {SN: Conteo(5, 2), OE: Conteo(30, 0), EO: Conteo(0, 0)}
    ctrl.tick(ctrl.estado().segundos_restantes + 3.0 + 1e-6, conteos)
    estado = ctrl.estado()
    assert estado.fase == FaseSentido.VERDE_SN
    assert math.isclose(estado.verde_asignado, 27.5)


def test_modo_fijo_da_30_segundos() -> None:
    ctrl = FourPhaseController(reloj=reloj)
    ctrl.cambiar_modo()
    ctrl.tick(ctrl.estado().segundos_restantes + 3.0 + 1e-6, {SN: Conteo(30, 0)})
    assert math.isclose(ctrl.estado().verde_asignado, float(settings.VERDE_FIJO))


def test_emergencia_va_a_la_mayor_cola_y_reanuda() -> None:
    ctrl = FourPhaseController(modo=settings.MODO_FIJO, reloj=reloj)
    conteos = {SN: Conteo(2, 0), OE: Conteo(3, 0), EO: Conteo(9, 1)}
    ctrl.tick(1.0, conteos)
    assert ctrl.emergencia() is True
    assert ctrl.emergencia() is False  # antirrebote
    assert ctrl.fase == FaseSentido.AMARILLO_NS
    ciclos = avanzar(ctrl, settings.AMARILLO_SEG + 0.05, conteos)
    estado = ctrl.estado()
    assert estado.fase == FaseSentido.VERDE_EO
    assert estado.tipo_evento == settings.EVENTO_EMERGENCIA
    assert math.isclose(estado.duracion_fase, float(settings.VERDE_EMERGENCIA))
    assert [c.calle for c in ciclos] == [NS]  # verde NS cortado por la emergencia
    ciclos = avanzar(ctrl, settings.VERDE_EMERGENCIA + settings.AMARILLO_SEG, conteos)
    assert ciclos[0].calle == EO
    assert ciclos[0].tipo_evento == settings.EVENTO_EMERGENCIA
    assert ctrl.fase == FaseSentido.VERDE_SN
    assert ctrl.emergencia_activa is False


def test_ciclos_usan_el_codigo_del_sentido() -> None:
    ctrl = FourPhaseController(modo=settings.MODO_FIJO, reloj=reloj)
    ciclos = avanzar(ctrl, 4 * (settings.VERDE_FIJO + settings.AMARILLO_SEG), paso=0.5)
    assert [c.calle for c in ciclos] == list(settings.FLUJOS)
    assert ciclos[1].segundos_rojo > 0


def test_controlador_dos_fases_intacto() -> None:
    ctrl = TrafficController(reloj=reloj)
    assert ctrl.estado().luz(settings.CALLE_A) == Luz.VERDE
