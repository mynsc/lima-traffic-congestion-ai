"""Tests unitarios de la lógica semafórica pura (sin OpenCV ni SQLite)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pytest

from config import settings
from src.controller.traffic_logic import (
    CicloCerrado,
    Conteo,
    Fase,
    Luz,
    TrafficController,
    calcular_verde,
    clamp,
)

A, B = settings.CALLE_A, settings.CALLE_B


class RelojFalso:
    """Reloj determinista que avanza a mano."""

    def __init__(self) -> None:
        self.ahora = datetime(2026, 1, 1, 8, 0, 0)

    def __call__(self) -> datetime:
        return self.ahora


def avanzar(
    controller: TrafficController,
    segundos: float,
    conteos: dict[str, Conteo] | None = None,
    paso: float = 0.1,
) -> list[CicloCerrado]:
    """Avanza en pasos pequeños y acumula los ciclos cerrados."""
    ciclos: list[CicloCerrado] = []
    pasos = int(math.ceil(segundos / paso - 1e-9))
    for _ in range(pasos):
        ciclos.extend(controller.tick(paso, conteos).ciclos_cerrados)
    return ciclos


# ---------------------------------------------------------------------------
# calcular_verde (D5)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("autos", "buses", "esperado"),
    [
        (0, 0, 15.0),
        (3, 0, 15.0),
        (10, 0, 30.0),
        (30, 0, 60.0),
        (5, 2, 27.5),
    ],
)
def test_calcular_verde_casos_obligatorios(
    autos: int, buses: int, esperado: float
) -> None:
    assert calcular_verde(autos, buses) == pytest.approx(esperado)


def test_calcular_verde_tres_autos_se_recorta_desde_12_5() -> None:
    bruto = 3 * settings.PESO_AUTO + settings.VERDE_BASE
    assert bruto == pytest.approx(12.5)
    assert calcular_verde(3, 0) == settings.VERDE_MIN


def test_calcular_verde_respeta_limites() -> None:
    for autos in range(0, 100):
        for buses in range(0, 10):
            valor = calcular_verde(autos, buses)
            assert settings.VERDE_MIN <= valor <= settings.VERDE_MAX


def test_calcular_verde_es_monotona() -> None:
    previos = [calcular_verde(n, 0) for n in range(40)]
    assert previos == sorted(previos)


def test_prioridad_bus_mismo_numero_de_vehiculos() -> None:
    """US 2.2: igual cantidad de vehículos, más buses => más verde."""
    calle_solo_autos = calcular_verde(8, 0)  # 8 * 2.5 + 5 = 25
    calle_con_buses = calcular_verde(5, 3)  # 5 * 2.5 + 3 * 5 + 5 = 32.5
    assert calle_solo_autos == pytest.approx(25.0)
    assert calle_con_buses == pytest.approx(32.5)
    assert calle_con_buses > calle_solo_autos


def test_bus_pesa_el_doble_que_un_auto() -> None:
    assert calcular_verde(6, 0) - calcular_verde(4, 0) == pytest.approx(
        calcular_verde(4, 1) - calcular_verde(4, 0)
    )


def test_calcular_verde_rechaza_negativos() -> None:
    with pytest.raises(ValueError):
        calcular_verde(-1, 0)
    with pytest.raises(ValueError):
        calcular_verde(0, -2)


def test_clamp() -> None:
    assert clamp(5, 15, 60) == 15
    assert clamp(75, 15, 60) == 60
    assert clamp(27.5, 15, 60) == 27.5
    with pytest.raises(ValueError):
        clamp(1, 10, 5)


def test_conteo_total() -> None:
    assert Conteo(4, 2).total == 6
    assert Conteo().total == 0


# ---------------------------------------------------------------------------
# FSM (D6)
# ---------------------------------------------------------------------------
def test_estado_inicial() -> None:
    controller = TrafficController()
    estado = controller.estado()
    assert estado.fase == Fase.VERDE_A
    assert estado.luz_A == Luz.VERDE
    assert estado.luz_B == Luz.ROJO
    assert estado.segundos_restantes == pytest.approx(settings.VERDE_MIN)
    assert estado.modo == settings.MODO_ADAPTATIVO
    assert not estado.emergencia_activa


def test_secuencia_de_fases_y_amarillo_fijo() -> None:
    controller = TrafficController(modo=settings.MODO_FIJO)
    fases = [controller.estado().fase]
    duraciones = []
    for _ in range(4):
        duraciones.append(controller.estado().duracion_fase)
        estado = controller.tick(controller.estado().segundos_restantes)
        fases.append(estado.fase)
    assert fases == [
        Fase.VERDE_A,
        Fase.AMARILLO_A,
        Fase.VERDE_B,
        Fase.AMARILLO_B,
        Fase.VERDE_A,
    ]
    assert duraciones == [30.0, 3.0, 30.0, 3.0]


def test_luces_por_fase() -> None:
    controller = TrafficController()
    esperado = {
        Fase.VERDE_A: (Luz.VERDE, Luz.ROJO),
        Fase.AMARILLO_A: (Luz.AMARILLO, Luz.ROJO),
        Fase.VERDE_B: (Luz.ROJO, Luz.VERDE),
        Fase.AMARILLO_B: (Luz.ROJO, Luz.AMARILLO),
    }
    for _ in range(4):
        estado = controller.estado()
        assert (estado.luz_A, estado.luz_B) == esperado[estado.fase]
        controller.tick(estado.segundos_restantes)


def test_verde_adaptativo_usa_snapshot_al_terminar_el_rojo() -> None:
    controller = TrafficController()
    conteos = {A: Conteo(0, 0), B: Conteo(10, 0)}
    avanzar(controller, settings.VERDE_MIN + settings.AMARILLO_SEG + 0.05, conteos)
    estado = controller.estado()
    assert estado.fase == Fase.VERDE_B
    assert estado.verde_asignado == pytest.approx(30.0)
    assert estado.conteo_usado == Conteo(10, 0)


def test_modo_fijo_ignora_conteos() -> None:
    controller = TrafficController(modo=settings.MODO_FIJO)
    conteos = {A: Conteo(30, 5), B: Conteo(0, 0)}
    avanzar(controller, 33.05, conteos)
    assert controller.estado().fase == Fase.VERDE_B
    assert controller.estado().verde_asignado == settings.VERDE_FIJO


def test_cambiar_modo_alterna_y_aplica_al_siguiente_verde() -> None:
    controller = TrafficController()
    assert controller.cambiar_modo() == settings.MODO_FIJO
    assert controller.estado().verde_asignado == settings.VERDE_MIN  # actual intacto
    avanzar(controller, settings.VERDE_MIN + settings.AMARILLO_SEG + 0.05)
    assert controller.estado().verde_asignado == settings.VERDE_FIJO
    assert controller.cambiar_modo() == settings.MODO_ADAPTATIVO


def test_modo_invalido() -> None:
    with pytest.raises(ValueError):
        TrafficController(modo="TURBO")
    with pytest.raises(ValueError):
        TrafficController().set_modo("OTRO")


def test_rojo_simetrico() -> None:
    """rojo_A = verde_B + amarillo_B  y  rojo_B = verde_A + amarillo_A."""
    controller = TrafficController()
    conteos = {A: Conteo(12, 1), B: Conteo(5, 2)}
    ciclos = avanzar(controller, 400, conteos)
    assert len(ciclos) >= 6
    for previo, actual in zip(ciclos, ciclos[1:]):
        assert previo.calle != actual.calle
        esperado = previo.segundos_verde_asignados + settings.AMARILLO_SEG
        assert actual.segundos_rojo == pytest.approx(esperado, abs=0.11)


def test_restante_por_calle_en_rojo_incluye_amarillo_contrario() -> None:
    controller = TrafficController()
    estado = controller.tick(5.0)
    assert estado.restante(A) == pytest.approx(10.0)
    assert estado.restante(B) == pytest.approx(13.0)
    with pytest.raises(KeyError):
        estado.luz("Z")


def test_tick_grande_encadena_transiciones() -> None:
    controller = TrafficController(modo=settings.MODO_FIJO)
    estado = controller.tick(66.0 + 1.0)  # ciclo completo + 1 s
    assert estado.fase == Fase.VERDE_A
    assert len(estado.ciclos_cerrados) == 2
    assert estado.segundos_restantes == pytest.approx(29.0)


def test_tick_negativo_o_cero_no_avanza() -> None:
    controller = TrafficController()
    assert controller.tick(-5).segundos_restantes == pytest.approx(15.0)
    assert controller.tick(0).segundos_restantes == pytest.approx(15.0)


def test_ciclo_cerrado_contiene_datos_para_la_bd() -> None:
    reloj = RelojFalso()
    controller = TrafficController(reloj=reloj, conteo_inicial=Conteo(10, 0))
    inicio = reloj.ahora
    reloj.ahora = inicio + timedelta(seconds=30)
    ciclos = avanzar(controller, 30.05)
    assert len(ciclos) == 1
    ciclo = ciclos[0]
    assert ciclo.calle == A
    assert ciclo.fase_inicio == inicio
    assert ciclo.timestamp == inicio + timedelta(seconds=30)
    assert ciclo.segundos_verde_asignados == pytest.approx(30.0)
    assert ciclo.modo == settings.MODO_ADAPTATIVO
    assert ciclo.tipo_evento == settings.EVENTO_NORMAL
    assert (ciclo.autos, ciclo.buses) == (10, 0)
    assert ciclo.segundos_rojo == 0.0


def test_espera_promedio_es_mitad_del_rojo() -> None:
    ciclo = CicloCerrado(
        calle=A,
        fase_inicio=datetime(2026, 1, 1),
        segundos_verde_asignados=20,
        modo=settings.MODO_FIJO,
        tipo_evento=settings.EVENTO_NORMAL,
        autos=3,
        buses=1,
        segundos_rojo=33.0,
        timestamp=datetime(2026, 1, 1),
    )
    assert ciclo.espera_promedio_seg == pytest.approx(16.5)


def test_reiniciar_vuelve_al_inicio() -> None:
    controller = TrafficController()
    avanzar(controller, 50)
    controller.emergencia()
    controller.reiniciar(modo=settings.MODO_FIJO)
    estado = controller.estado()
    assert estado.fase == Fase.VERDE_A
    assert estado.modo == settings.MODO_FIJO
    assert not estado.emergencia_activa
    assert controller.tiempo_simulado == 0.0


# ---------------------------------------------------------------------------
# Emergencia (D7)
# ---------------------------------------------------------------------------
def test_emergencia_en_verde_pasa_a_amarillo_y_da_15s_a_la_otra() -> None:
    controller = TrafficController(modo=settings.MODO_FIJO)
    controller.tick(10.0)
    assert controller.emergencia() is True
    estado = controller.tick(0.0)
    assert estado.fase == Fase.AMARILLO_A
    assert estado.segundos_restantes == pytest.approx(settings.AMARILLO_SEG)
    assert estado.emergencia_activa
    (ciclo_cortado,) = estado.ciclos_cerrados
    assert ciclo_cortado.segundos_verde_asignados == pytest.approx(10.0)
    assert ciclo_cortado.tipo_evento == settings.EVENTO_NORMAL

    estado = controller.tick(settings.AMARILLO_SEG + 0.01)
    assert estado.fase == Fase.VERDE_B
    assert estado.duracion_fase == settings.VERDE_EMERGENCIA
    assert estado.tipo_evento == settings.EVENTO_EMERGENCIA


def test_emergencia_registra_ciclo_override_y_reanuda() -> None:
    controller = TrafficController(modo=settings.MODO_FIJO)
    controller.tick(5.0)
    controller.emergencia()
    ciclos = avanzar(
        controller, settings.AMARILLO_SEG + settings.VERDE_EMERGENCIA + 0.1
    )
    override = [c for c in ciclos if c.tipo_evento == settings.EVENTO_EMERGENCIA]
    assert len(override) == 1
    assert override[0].calle == B
    assert override[0].segundos_verde_asignados == pytest.approx(15.0)
    avanzar(controller, settings.AMARILLO_SEG)
    estado = controller.estado()
    assert estado.fase == Fase.VERDE_A
    assert estado.tipo_evento == settings.EVENTO_NORMAL
    assert not estado.emergencia_activa
    assert estado.duracion_fase == settings.VERDE_FIJO


def test_emergencia_antirrebote() -> None:
    controller = TrafficController()
    assert controller.emergencia() is True
    assert controller.emergencia() is False
    avanzar(controller, settings.AMARILLO_SEG + 1)
    assert controller.emergencia() is False  # sigue activa en el verde prioritario


def test_emergencia_durante_amarillo_respeta_amarillo_restante() -> None:
    controller = TrafficController(modo=settings.MODO_FIJO)
    controller.tick(31.0)  # 1 s dentro de AMARILLO_A
    assert controller.emergencia()
    estado = controller.tick(0.0)
    assert estado.fase == Fase.AMARILLO_A
    assert estado.segundos_restantes == pytest.approx(2.0)
    estado = controller.tick(2.01)
    assert estado.fase == Fase.VERDE_B
    assert estado.duracion_fase == settings.VERDE_EMERGENCIA


def test_emergencia_estando_b_en_verde_prioriza_a() -> None:
    controller = TrafficController(modo=settings.MODO_FIJO)
    controller.tick(33.0 + 4.0)  # VERDE_B
    assert controller.estado().fase == Fase.VERDE_B
    controller.emergencia()
    estado = controller.tick(settings.AMARILLO_SEG + 0.01)
    assert estado.fase == Fase.VERDE_A
    assert estado.tipo_evento == settings.EVENTO_EMERGENCIA
