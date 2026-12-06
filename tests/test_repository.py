"""Tests del esquema SQLite (WAL) y del repositorio transaccional."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from config import settings
from src.controller.traffic_logic import CicloCerrado
from src.database import repository as repo_mod
from src.database.connection import conexion, get_connection, init_db, journal_mode
from src.database.repository import TrafficRepository

A, B = settings.CALLE_A, settings.CALLE_B
INICIO = datetime(2026, 3, 2, 8, 0, 0)


def ciclo(
    calle: str = A,
    minutos: int = 0,
    verde: float = 30.0,
    modo: str = settings.MODO_ADAPTATIVO,
    tipo: str = settings.EVENTO_NORMAL,
    autos: int = 10,
    buses: int = 0,
    rojo: float = 33.0,
) -> CicloCerrado:
    """Crea un ciclo de prueba."""
    fase_inicio = INICIO + timedelta(minutes=minutos)
    return CicloCerrado(
        calle=calle,
        fase_inicio=fase_inicio,
        segundos_verde_asignados=verde,
        modo=modo,
        tipo_evento=tipo,
        autos=autos,
        buses=buses,
        segundos_rojo=rojo,
        timestamp=fase_inicio + timedelta(seconds=verde),
    )


CALLES_PRUEBA: dict[str, dict[str, object]] = {
    A: {"nombre": "Sim. Avenida A (vertical)", "roi": [(0, 0), (40, 0), (40, 90)]},
    B: {"nombre": "Sim. Avenida B (horizontal)", "roi": [(0, 0), (90, 0), (90, 40)]},
}


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "test_traffic.db"


@pytest.fixture()
def repo(db_path: Path) -> TrafficRepository:
    repositorio = TrafficRepository(db_path)
    repositorio.inicializar_calles(CALLES_PRUEBA)
    return repositorio


# ---------------------------------------------------------------------------
# Conexión y esquema
# ---------------------------------------------------------------------------
def test_init_db_crea_tablas_y_activa_wal(db_path: Path) -> None:
    init_db(db_path)
    assert journal_mode(db_path) == "wal"
    with conexion(db_path) as conn:
        tablas = {
            fila["name"]
            for fila in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert {
        "calle",
        "ciclo_semaforo",
        "registro_vehiculos",
        "metricas_espera",
    } <= tablas


def test_init_db_es_idempotente(db_path: Path) -> None:
    init_db(db_path)
    init_db(db_path)
    assert journal_mode(db_path) == "wal"


def test_columnas_del_esquema(db_path: Path) -> None:
    init_db(db_path)
    esperado = {
        "calle": {"id_calle", "nombre", "roi_json"},
        "ciclo_semaforo": {
            "id_ciclo",
            "id_calle",
            "fase_inicio",
            "segundos_verde_asignados",
            "modo",
            "tipo_evento",
        },
        "registro_vehiculos": {
            "id_registro",
            "id_ciclo",
            "cantidad_autos",
            "cantidad_buses",
            "timestamp",
        },
        "metricas_espera": {
            "id_metrica",
            "id_ciclo",
            "segundos_rojo",
            "espera_promedio_seg",
        },
    }
    with conexion(db_path) as conn:
        for tabla, columnas in esperado.items():
            reales = {
                fila["name"] for fila in conn.execute(f"PRAGMA table_info({tabla})")
            }
            assert columnas <= reales, tabla


def test_foreign_keys_rechaza_ciclo_huerfano(db_path: Path) -> None:
    init_db(db_path)
    with conexion(db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            with conn:
                conn.execute(
                    "INSERT INTO ciclo_semaforo (id_calle, fase_inicio, "
                    "segundos_verde_asignados, modo, tipo_evento) "
                    "VALUES (999, '2026-01-01 00:00:00', 20, 'FIJO', 'NORMAL')"
                )


def test_solo_lectura_no_permite_escribir(repo: TrafficRepository) -> None:
    conn = get_connection(repo.db_path, read_only=True)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO calle (nombre) VALUES ('X')")
    finally:
        conn.close()


def test_lectura_concurrente_durante_escritura(repo: TrafficRepository) -> None:
    """WAL: un lector abierto no bloquea las inserciones del simulador."""
    lector = get_connection(repo.db_path, read_only=True)
    try:
        lector.execute("BEGIN")
        lector.execute("SELECT COUNT(*) FROM ciclo_semaforo").fetchone()
        assert repo.guardar_ciclo(ciclo()) is not None
        lector.execute("COMMIT")
    finally:
        lector.close()


# ---------------------------------------------------------------------------
# Calles
# ---------------------------------------------------------------------------
def test_inicializar_calles_devuelve_ids_y_guarda_roi(repo: TrafficRepository) -> None:
    ids = repo.ids_calle
    assert set(ids) == {A, B}
    calles = repo.obtener_calles()
    assert list(calles["nombre"]) == [
        "Sim. Avenida A (vertical)",
        "Sim. Avenida B (horizontal)",
    ]
    assert calles.loc[0, "roi_json"].startswith("[[")


def test_inicializar_calles_no_duplica(repo: TrafficRepository) -> None:
    primero = repo.ids_calle
    segundo = repo.inicializar_calles(CALLES_PRUEBA)
    assert primero == segundo
    assert repo.contar_filas()["calle"] == 2


# ---------------------------------------------------------------------------
# Guardado transaccional
# ---------------------------------------------------------------------------
def test_guardar_ciclo_inserta_en_las_tres_tablas(repo: TrafficRepository) -> None:
    id_ciclo = repo.guardar_ciclo(ciclo(autos=7, buses=2, rojo=40.0))
    assert isinstance(id_ciclo, int)
    assert repo.contar_filas() == {
        "calle": 2,
        "ciclo_semaforo": 1,
        "registro_vehiculos": 1,
        "metricas_espera": 1,
    }
    with conexion(repo.db_path) as conn:
        fila = conn.execute(
            "SELECT r.cantidad_autos, r.cantidad_buses, m.segundos_rojo, "
            "m.espera_promedio_seg, c.modo, c.tipo_evento "
            "FROM ciclo_semaforo c "
            "JOIN registro_vehiculos r ON r.id_ciclo = c.id_ciclo "
            "JOIN metricas_espera m ON m.id_ciclo = c.id_ciclo "
            "WHERE c.id_ciclo = ?",
            (id_ciclo,),
        ).fetchone()
    assert tuple(fila) == (7, 2, 40.0, 20.0, settings.MODO_ADAPTATIVO, "NORMAL")


def test_guardar_ciclo_calle_desconocida_devuelve_none(repo: TrafficRepository) -> None:
    assert repo.guardar_ciclo(ciclo(calle="Z")) is None
    assert repo.contar_filas()["ciclo_semaforo"] == 0


def test_fallo_de_insert_hace_rollback_sin_excepcion(
    repo: TrafficRepository, caplog: pytest.LogCaptureFixture
) -> None:
    """Un modo inválido viola el CHECK: se loguea y no queda nada a medias."""
    with caplog.at_level("ERROR"):
        resultado = repo.guardar_ciclo(ciclo(modo="TURBO"))
    assert resultado is None
    assert "Error al guardar" in caplog.text
    assert repo.contar_filas()["ciclo_semaforo"] == 0


def test_fallo_en_segundo_insert_revierte_el_primero(repo: TrafficRepository) -> None:
    """Si falla registro_vehiculos, tampoco queda el ciclo (atomicidad)."""
    assert repo.guardar_ciclo(ciclo(autos=-3)) is None  # CHECK cantidad_autos >= 0
    filas = repo.contar_filas()
    assert filas["ciclo_semaforo"] == 0
    assert filas["registro_vehiculos"] == 0
    assert filas["metricas_espera"] == 0


def test_error_de_conexion_no_propaga(
    repo: TrafficRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    def conexion_rota(*_args: object, **_kwargs: object) -> None:
        raise sqlite3.OperationalError("disco lleno")

    monkeypatch.setattr(repo_mod, "conexion", conexion_rota)
    assert repo.guardar_ciclo(ciclo()) is None


def test_repositorio_solo_lectura_no_guarda(repo: TrafficRepository) -> None:
    lector = TrafficRepository(repo.db_path, read_only=True)
    assert lector.guardar_ciclo(ciclo()) is None


def test_guardar_ciclos_varios(repo: TrafficRepository) -> None:
    ids = repo.guardar_ciclos([ciclo(minutos=i) for i in range(5)] + [ciclo(calle="Z")])
    assert len(ids) == 5


# ---------------------------------------------------------------------------
# Consultas analíticas
# ---------------------------------------------------------------------------
@pytest.fixture()
def repo_con_datos(repo: TrafficRepository) -> TrafficRepository:
    repo.guardar_ciclos(
        [
            ciclo(A, 0, verde=30, modo="ADAPTATIVO", autos=10, buses=0, rojo=20),
            ciclo(B, 1, verde=17, modo="ADAPTATIVO", autos=4, buses=1, rojo=33),
            ciclo(
                A,
                2,
                verde=15,
                modo="ADAPTATIVO",
                tipo=settings.EVENTO_EMERGENCIA,
                autos=2,
                buses=0,
                rojo=20,
            ),
            ciclo(A, 60 * 24, verde=30, modo="FIJO", autos=12, buses=2, rojo=33),
            ciclo(B, 60 * 24 + 1, verde=30, modo="FIJO", autos=6, buses=0, rojo=33),
        ]
    )
    return repo


def test_ciclos_detalle_columnas_y_totales(repo_con_datos: TrafficRepository) -> None:
    detalle = repo_con_datos.ciclos_detalle()
    assert list(detalle.columns) == repo_mod.COLUMNAS_DETALLE
    assert len(detalle) == 5
    assert detalle["total_vehiculos"].sum() == 37
    assert pd.api.types.is_datetime64_any_dtype(detalle["fase_inicio"])
    assert (detalle["espera_promedio_seg"] == detalle["segundos_rojo"] / 2).all()


def test_filtros_por_calle_fecha_y_modo(repo_con_datos: TrafficRepository) -> None:
    id_a = repo_con_datos.ids_calle[A]
    assert len(repo_con_datos.ciclos_detalle(id_calles=[id_a])) == 3
    primer_dia = INICIO.date()
    assert len(repo_con_datos.ciclos_detalle(desde=primer_dia, hasta=primer_dia)) == 3
    segundo_dia = primer_dia + timedelta(days=1)
    assert len(repo_con_datos.ciclos_detalle(desde=segundo_dia)) == 2
    assert len(repo_con_datos.ciclos_detalle(modos=["FIJO"])) == 2
    assert repo_con_datos.ciclos_detalle(hasta=date(2000, 1, 1)).empty


def test_rango_fechas(repo: TrafficRepository) -> None:
    assert repo.rango_fechas() == (None, None)
    repo.guardar_ciclos([ciclo(minutos=0), ciclo(minutos=90)])
    ini, fin = repo.rango_fechas()
    assert ini == INICIO
    assert fin == INICIO + timedelta(minutes=90)


def test_emergencias_por_calle(repo_con_datos: TrafficRepository) -> None:
    detalle = repo_con_datos.ciclos_detalle()
    emergencias = TrafficRepository.emergencias_por_calle(detalle).set_index("calle")
    assert emergencias.loc["Sim. Avenida A (vertical)", "emergencias"] == 1
    assert emergencias.loc["Sim. Avenida B (horizontal)", "emergencias"] == 0


def test_vehiculos_por_hora_formato_largo(repo_con_datos: TrafficRepository) -> None:
    por_hora = TrafficRepository.vehiculos_por_hora(repo_con_datos.ciclos_detalle())
    assert set(por_hora.columns) == {"hora", "calle", "clase", "cantidad"}
    assert set(por_hora["clase"]) == {settings.CLASE_AUTO, settings.CLASE_BUS}
    assert por_hora["cantidad"].sum() == 37


def test_espera_acumulada_es_media_expansiva(repo_con_datos: TrafficRepository) -> None:
    espera = TrafficRepository.espera_acumulada(repo_con_datos.ciclos_detalle())
    serie = espera[
        (espera["calle"] == "Sim. Avenida A (vertical)")
        & (espera["modo"] == "ADAPTATIVO")
    ]
    assert list(serie["espera_acumulada"]) == pytest.approx([10.0, 10.0])


def test_comparativa_modos(repo_con_datos: TrafficRepository) -> None:
    comparativa = TrafficRepository.comparativa_modos(
        repo_con_datos.ciclos_detalle()
    ).set_index("modo")
    assert comparativa.loc["ADAPTATIVO", "ciclos"] == 3
    assert comparativa.loc["FIJO", "ciclos"] == 2
    # Espera: ADAPTATIVO (10 + 16.5 + 10) / 3 ; FIJO 16.5
    assert comparativa.loc["ADAPTATIVO", "espera_promedio_seg"] == pytest.approx(12.17)
    assert comparativa.loc["FIJO", "espera_promedio_seg"] == pytest.approx(16.5)
    # Minutos FIJO = (30 + 3) * 2 / 60 = 1.1
    assert comparativa.loc["FIJO", "minutos_operacion"] == pytest.approx(1.1)
    assert (comparativa["vehiculos_por_min"] > 0).all()


def test_vehiculos_atendidos_limitado_por_capacidad_del_verde() -> None:
    detalle = pd.DataFrame(
        {
            "segundos_rojo": [33.0, 33.0, 0.0],
            "segundos_verde": [30.0, 30.0, 20.0],
            "total_vehiculos": [6, 40, 5],
        }
    )
    atendidos = TrafficRepository.vehiculos_atendidos(detalle)
    # 6 llegaron en 33 s de rojo => en el ciclo de 66 s llegan 12; caben 15.
    assert atendidos[0] == pytest.approx(12.0)
    # 40 en cola: el verde de 30 s solo despacha 15.
    assert atendidos[1] == pytest.approx(15.0)
    # Sin rojo previo se usa el total observado.
    assert atendidos[2] == pytest.approx(5.0)


def test_resumen_kpis(repo_con_datos: TrafficRepository) -> None:
    kpis = TrafficRepository.resumen_kpis(repo_con_datos.ciclos_detalle())
    assert kpis["ciclos"] == 5
    assert kpis["vehiculos"] == 37
    assert kpis["emergencias"] == 1
    vacio = TrafficRepository.resumen_kpis(pd.DataFrame())
    assert vacio["ciclos"] == 0


def test_agregados_con_detalle_vacio(repo: TrafficRepository) -> None:
    vacio = repo.ciclos_detalle()
    assert vacio.empty
    assert TrafficRepository.comparativa_modos(vacio).empty
    assert TrafficRepository.vehiculos_por_hora(vacio).empty
    assert TrafficRepository.espera_acumulada(vacio).empty
    assert TrafficRepository.emergencias_por_calle(vacio).empty
