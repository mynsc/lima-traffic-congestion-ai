"""Conexión a SQLite en modo WAL y creación del esquema relacional.

El modo WAL (Write-Ahead Logging, decisión D10) permite que la simulación
(Modo 2) escriba ciclos mientras el dashboard de Streamlit lee la misma
base de datos sin bloqueos "database is locked".

Se usan conexiones cortas por operación: cada función abre, usa y cierra su
conexión con el gestor de contexto :func:`conexion`.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from config import settings

logger = logging.getLogger(__name__)

BUSY_TIMEOUT_MS: int = 5000

ESQUEMA_SQL: str = """
CREATE TABLE IF NOT EXISTS calle (
    id_calle INTEGER PRIMARY KEY AUTOINCREMENT,
    nombre   TEXT    NOT NULL UNIQUE,
    roi_json TEXT    NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS ciclo_semaforo (
    id_ciclo                 INTEGER PRIMARY KEY AUTOINCREMENT,
    id_calle                 INTEGER NOT NULL,
    fase_inicio              TEXT    NOT NULL,
    segundos_verde_asignados REAL    NOT NULL CHECK (segundos_verde_asignados >= 0),
    modo                     TEXT    NOT NULL CHECK (modo IN ('ADAPTATIVO', 'FIJO')),
    tipo_evento              TEXT    NOT NULL DEFAULT 'NORMAL'
                             CHECK (tipo_evento IN ('NORMAL', 'EMERGENCY_OVERRIDE')),
    FOREIGN KEY (id_calle) REFERENCES calle (id_calle) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS registro_vehiculos (
    id_registro    INTEGER PRIMARY KEY AUTOINCREMENT,
    id_ciclo       INTEGER NOT NULL,
    cantidad_autos INTEGER NOT NULL DEFAULT 0 CHECK (cantidad_autos >= 0),
    cantidad_buses INTEGER NOT NULL DEFAULT 0 CHECK (cantidad_buses >= 0),
    timestamp      TEXT    NOT NULL,
    FOREIGN KEY (id_ciclo) REFERENCES ciclo_semaforo (id_ciclo) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS metricas_espera (
    id_metrica          INTEGER PRIMARY KEY AUTOINCREMENT,
    id_ciclo            INTEGER NOT NULL,
    segundos_rojo       REAL    NOT NULL CHECK (segundos_rojo >= 0),
    espera_promedio_seg REAL    NOT NULL CHECK (espera_promedio_seg >= 0),
    FOREIGN KEY (id_ciclo) REFERENCES ciclo_semaforo (id_ciclo) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_ciclo_calle ON ciclo_semaforo (id_calle);
CREATE INDEX IF NOT EXISTS idx_ciclo_inicio ON ciclo_semaforo (fase_inicio);
CREATE INDEX IF NOT EXISTS idx_registro_ciclo ON registro_vehiculos (id_ciclo);
CREATE INDEX IF NOT EXISTS idx_metrica_ciclo ON metricas_espera (id_ciclo);
"""


def _resolver_ruta(db_path: str | Path | None) -> Path:
    """Devuelve la ruta de la base de datos (por defecto ``settings.DB_PATH``)."""
    return Path(db_path) if db_path is not None else Path(settings.DB_PATH)


def get_connection(
    db_path: str | Path | None = None, read_only: bool = False
) -> sqlite3.Connection:
    """Abre una conexión SQLite configurada para el sistema.

    Args:
        db_path: Ruta del archivo ``.db``. ``None`` usa ``settings.DB_PATH``.
        read_only: Si es ``True`` abre la base en modo solo lectura (URI
            ``mode=ro``), pensado para el dashboard de Streamlit.

    Returns:
        Conexión con ``row_factory = sqlite3.Row``, ``foreign_keys=ON`` y, en
        escritura, ``journal_mode=WAL``.

    Raises:
        sqlite3.OperationalError: Si la base no existe en modo solo lectura.
    """
    ruta = _resolver_ruta(db_path)
    if read_only:
        uri = f"{ruta.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(
            uri, uri=True, timeout=BUSY_TIMEOUT_MS / 1000, check_same_thread=False
        )
    else:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(ruta), timeout=BUSY_TIMEOUT_MS / 1000, check_same_thread=False
        )
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS};")
    return conn


@contextmanager
def conexion(
    db_path: str | Path | None = None, read_only: bool = False
) -> Iterator[sqlite3.Connection]:
    """Gestor de contexto de conexión corta: abre, entrega y cierra siempre.

    No hace ``commit`` implícito: las transacciones se controlan con
    ``with conn:`` dentro del bloque (commit al salir, rollback si hay error).
    """
    conn = get_connection(db_path, read_only=read_only)
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> Path:
    """Crea las tablas e índices si no existen y activa el modo WAL.

    Es idempotente: puede llamarse en cada arranque de ``main.py``,
    del seed de datos o de los tests.

    Returns:
        Ruta absoluta de la base de datos inicializada.
    """
    ruta = _resolver_ruta(db_path)
    with conexion(ruta) as conn:
        conn.executescript(ESQUEMA_SQL)
        conn.commit()
    logger.info("Base de datos lista (WAL) en %s", ruta)
    return ruta.resolve()


def journal_mode(db_path: str | Path | None = None) -> str:
    """Devuelve el ``journal_mode`` actual (``'wal'`` si está bien configurado)."""
    with conexion(db_path) as conn:
        fila = conn.execute("PRAGMA journal_mode;").fetchone()
    return str(fila[0]).lower()
