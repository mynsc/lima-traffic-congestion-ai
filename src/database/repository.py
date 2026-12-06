"""Repositorio de datos: calles, guardado transaccional por ciclo y analítica.

* :meth:`TrafficRepository.inicializar_calles` registra (o actualiza) las
  avenidas con su ROI en JSON y devuelve el mapa ``código -> id_calle``.
* :meth:`TrafficRepository.guardar_ciclo` inserta en **una sola transacción**
  ``ciclo_semaforo``, ``registro_vehiculos`` y ``metricas_espera``. Si algo
  falla, hace rollback, registra el error en el log y devuelve ``None`` sin
  propagar la excepción: la simulación nunca se detiene por la base de datos.
* Las consultas analíticas devuelven ``pandas.DataFrame`` listos para el
  dashboard de Streamlit (que abre la base en solo lectura).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime, time
from pathlib import Path
from typing import cast

import pandas as pd

from config import settings
from src.controller.traffic_logic import CicloCerrado
from src.database.connection import conexion, init_db

logger = logging.getLogger(__name__)

FORMATO_FECHA: str = "%Y-%m-%d %H:%M:%S"

CONSULTA_DETALLE: str = """
SELECT
    c.id_ciclo                  AS id_ciclo,
    c.id_calle                  AS id_calle,
    ca.nombre                   AS calle,
    c.fase_inicio               AS fase_inicio,
    c.segundos_verde_asignados  AS segundos_verde,
    c.modo                      AS modo,
    c.tipo_evento               AS tipo_evento,
    COALESCE(r.cantidad_autos, 0) AS autos,
    COALESCE(r.cantidad_buses, 0) AS buses,
    r.timestamp                 AS timestamp,
    COALESCE(m.segundos_rojo, 0)       AS segundos_rojo,
    COALESCE(m.espera_promedio_seg, 0) AS espera_promedio_seg
FROM ciclo_semaforo AS c
JOIN calle AS ca ON ca.id_calle = c.id_calle
LEFT JOIN registro_vehiculos AS r ON r.id_ciclo = c.id_ciclo
LEFT JOIN metricas_espera AS m ON m.id_ciclo = c.id_ciclo
"""

COLUMNAS_DETALLE: list[str] = [
    "id_ciclo",
    "id_calle",
    "calle",
    "fase_inicio",
    "segundos_verde",
    "modo",
    "tipo_evento",
    "autos",
    "buses",
    "timestamp",
    "segundos_rojo",
    "espera_promedio_seg",
    "total_vehiculos",
]


def formatear_fecha(valor: datetime) -> str:
    """Serializa un ``datetime`` como texto ISO ordenable (``YYYY-MM-DD HH:MM:SS``)."""
    return valor.strftime(FORMATO_FECHA)


def _limite_fecha(valor: date | datetime | None, fin_de_dia: bool) -> str | None:
    """Convierte un filtro de fecha en texto comparable con ``fase_inicio``."""
    if valor is None:
        return None
    if isinstance(valor, datetime):
        return formatear_fecha(valor)
    hora = time(23, 59, 59) if fin_de_dia else time(0, 0, 0)
    return formatear_fecha(datetime.combine(valor, hora))


class TrafficRepository:
    """Acceso a datos de Smart Traffic Lima (conexiones cortas por operación)."""

    def __init__(
        self, db_path: str | Path | None = None, read_only: bool = False
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else settings.DB_PATH
        self.read_only = read_only
        self._ids_calle: dict[str, int] = {}
        if not read_only:
            init_db(self.db_path)

    # ------------------------------------------------------------ calles
    @property
    def ids_calle(self) -> dict[str, int]:
        """Mapa ``código de calle ('A'/'B') -> id_calle`` de la sesión actual."""
        return dict(self._ids_calle)

    def inicializar_calles(
        self, calles: Mapping[str, Mapping[str, object]]
    ) -> dict[str, int]:
        """Inserta o actualiza las calles y memoriza su ``id_calle``.

        Args:
            calles: ``{"A": {"nombre": "...", "roi": [(x, y), ...]}, "B": ...}``
                (por ejemplo ``settings.CALLES_MODO2_SENTIDOS``).

        Returns:
            Diccionario ``{"A": id_calle, "B": id_calle}``.
        """
        ids: dict[str, int] = {}
        with conexion(self.db_path) as conn:
            with conn:
                for codigo, datos in calles.items():
                    nombre = str(datos["nombre"])
                    roi = cast(Sequence[Sequence[float]], datos.get("roi", []))
                    roi_json = json.dumps([[int(v) for v in punto] for punto in roi])
                    conn.execute(
                        "INSERT INTO calle (nombre, roi_json) VALUES (?, ?) "
                        "ON CONFLICT(nombre) DO UPDATE SET "
                        "roi_json = excluded.roi_json",
                        (nombre, roi_json),
                    )
                    fila = conn.execute(
                        "SELECT id_calle FROM calle WHERE nombre = ?", (nombre,)
                    ).fetchone()
                    ids[codigo] = int(fila["id_calle"])
        self._ids_calle.update(ids)
        logger.info("Calles inicializadas: %s", ids)
        return ids

    # ------------------------------------------------------------ escritura
    def guardar_ciclo(self, ciclo: CicloCerrado) -> int | None:
        """Guarda un ciclo verde->amarillo de forma atómica.

        Inserta, en una sola transacción: ``ciclo_semaforo`` (calle, inicio de
        fase, verde asignado, modo, tipo de evento), ``registro_vehiculos``
        (autos, buses, timestamp) y ``metricas_espera`` (rojo previo y
        ``espera_promedio_seg = segundos_rojo / 2``).

        Returns:
            ``id_ciclo`` insertado o ``None`` si falló (el error queda logueado).
        """
        if self.read_only:
            logger.error("Repositorio en solo lectura: no se guarda el ciclo")
            return None
        id_calle = self._ids_calle.get(ciclo.calle)
        if id_calle is None:
            logger.error("Calle %r no inicializada; ciclo descartado", ciclo.calle)
            return None
        try:
            with conexion(self.db_path) as conn:
                with conn:  # BEGIN ... COMMIT / ROLLBACK automático
                    cursor = conn.execute(
                        "INSERT INTO ciclo_semaforo (id_calle, fase_inicio, "
                        "segundos_verde_asignados, modo, tipo_evento) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            id_calle,
                            formatear_fecha(ciclo.fase_inicio),
                            float(ciclo.segundos_verde_asignados),
                            ciclo.modo,
                            ciclo.tipo_evento,
                        ),
                    )
                    id_ciclo = int(cursor.lastrowid)
                    conn.execute(
                        "INSERT INTO registro_vehiculos (id_ciclo, cantidad_autos, "
                        "cantidad_buses, timestamp) VALUES (?, ?, ?, ?)",
                        (
                            id_ciclo,
                            int(ciclo.autos),
                            int(ciclo.buses),
                            formatear_fecha(ciclo.timestamp),
                        ),
                    )
                    conn.execute(
                        "INSERT INTO metricas_espera (id_ciclo, segundos_rojo, "
                        "espera_promedio_seg) VALUES (?, ?, ?)",
                        (
                            id_ciclo,
                            float(ciclo.segundos_rojo),
                            float(ciclo.espera_promedio_seg),
                        ),
                    )
            return id_ciclo
        except sqlite3.Error as exc:
            logger.error(
                "Error al guardar el ciclo de la calle %s: %s", ciclo.calle, exc
            )
            return None

    def guardar_ciclos(self, ciclos: Iterable[CicloCerrado]) -> list[int]:
        """Guarda varios ciclos (cada uno en su transacción); devuelve los ids OK."""
        ids: list[int] = []
        for ciclo in ciclos:
            id_ciclo = self.guardar_ciclo(ciclo)
            if id_ciclo is not None:
                ids.append(id_ciclo)
        return ids

    # ------------------------------------------------------------ lectura
    def _leer(self, sql: str, params: Sequence[object] = ()) -> pd.DataFrame:
        with conexion(self.db_path, read_only=self.read_only) as conn:
            return pd.read_sql_query(sql, conn, params=list(params))

    def obtener_calles(self) -> pd.DataFrame:
        """Todas las calles registradas (``id_calle``, ``nombre``, ``roi_json``)."""
        return self._leer(
            "SELECT id_calle, nombre, roi_json FROM calle ORDER BY id_calle"
        )

    def rango_fechas(self) -> tuple[datetime | None, datetime | None]:
        """Primera y última ``fase_inicio`` registradas (``None`` si no hay datos)."""
        df = self._leer(
            "SELECT MIN(fase_inicio) AS ini, MAX(fase_inicio) AS fin "
            "FROM ciclo_semaforo"
        )
        ini, fin = df.loc[0, "ini"], df.loc[0, "fin"]
        if ini is None or fin is None or pd.isna(ini) or pd.isna(fin):
            return None, None
        return (
            datetime.strptime(str(ini), FORMATO_FECHA),
            datetime.strptime(str(fin), FORMATO_FECHA),
        )

    def ciclos_detalle(
        self,
        id_calles: Sequence[int] | None = None,
        desde: date | datetime | None = None,
        hasta: date | datetime | None = None,
        modos: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Detalle de ciclos unido con vehículos y espera, con filtros opcionales.

        Args:
            id_calles: Lista de ``id_calle`` a incluir (``None`` = todas).
            desde: Fecha/hora mínima de ``fase_inicio`` (inclusive).
            hasta: Fecha/hora máxima de ``fase_inicio`` (inclusive; una
                ``date`` se interpreta hasta las 23:59:59).
            modos: ``["ADAPTATIVO"]``, ``["FIJO"]`` o ambos (``None`` = todos).

        Returns:
            DataFrame con ``COLUMNAS_DETALLE`` y ``fase_inicio`` como datetime.
        """
        condiciones: list[str] = []
        params: list[object] = []
        if id_calles:
            marcas = ", ".join("?" for _ in id_calles)
            condiciones.append(f"c.id_calle IN ({marcas})")
            params.extend(int(i) for i in id_calles)
        limite_ini = _limite_fecha(desde, fin_de_dia=False)
        if limite_ini is not None:
            condiciones.append("c.fase_inicio >= ?")
            params.append(limite_ini)
        limite_fin = _limite_fecha(hasta, fin_de_dia=True)
        if limite_fin is not None:
            condiciones.append("c.fase_inicio <= ?")
            params.append(limite_fin)
        if modos:
            marcas = ", ".join("?" for _ in modos)
            condiciones.append(f"c.modo IN ({marcas})")
            params.extend(modos)
        sql = CONSULTA_DETALLE
        if condiciones:
            sql += " WHERE " + " AND ".join(condiciones)
        sql += " ORDER BY c.fase_inicio, c.id_ciclo"
        df = self._leer(sql, params)
        df["fase_inicio"] = pd.to_datetime(df["fase_inicio"], format=FORMATO_FECHA)
        df["timestamp"] = pd.to_datetime(df["timestamp"], format=FORMATO_FECHA)
        df["total_vehiculos"] = df["autos"] + df["buses"]
        return df[COLUMNAS_DETALLE]

    # --------------------------------------------- agregados para el dashboard
    @staticmethod
    def vehiculos_por_hora(detalle: pd.DataFrame) -> pd.DataFrame:
        """Autos y buses por hora y calle (formato largo: ``hora, calle, clase,
        cantidad``)."""
        if detalle.empty:
            return pd.DataFrame(columns=["hora", "calle", "clase", "cantidad"])
        df = detalle.assign(hora=detalle["fase_inicio"].dt.floor("h"))
        agrupado = df.groupby(["hora", "calle"], as_index=False)[
            ["autos", "buses"]
        ].sum()
        largo = agrupado.melt(
            id_vars=["hora", "calle"],
            value_vars=["autos", "buses"],
            var_name="clase",
            value_name="cantidad",
        )
        largo["clase"] = largo["clase"].map(
            {"autos": settings.CLASE_AUTO, "buses": settings.CLASE_BUS}
        )
        return largo.sort_values(["hora", "calle", "clase"]).reset_index(drop=True)

    @staticmethod
    def espera_acumulada(detalle: pd.DataFrame) -> pd.DataFrame:
        """Espera promedio acumulada (media móvil expansiva) por calle y modo."""
        if detalle.empty:
            return pd.DataFrame(
                columns=["fase_inicio", "calle", "modo", "espera_acumulada"]
            )
        df = detalle.sort_values("fase_inicio").copy()
        df["espera_acumulada"] = df.groupby(["calle", "modo"])[
            "espera_promedio_seg"
        ].transform(lambda s: s.expanding().mean())
        return df[["fase_inicio", "calle", "modo", "espera_acumulada"]].reset_index(
            drop=True
        )

    @staticmethod
    def emergencias_por_calle(detalle: pd.DataFrame) -> pd.DataFrame:
        """Cantidad de ciclos ``EMERGENCY_OVERRIDE`` por calle."""
        if detalle.empty:
            return pd.DataFrame(columns=["calle", "emergencias"])
        df = detalle[detalle["tipo_evento"] == settings.EVENTO_EMERGENCIA]
        conteo = df.groupby("calle").size().rename("emergencias").reset_index()
        calles = pd.DataFrame({"calle": sorted(detalle["calle"].unique())})
        resultado = calles.merge(conteo, on="calle", how="left").fillna(
            {"emergencias": 0}
        )
        resultado["emergencias"] = resultado["emergencias"].astype(int)
        return resultado

    @staticmethod
    def vehiculos_atendidos(detalle: pd.DataFrame) -> pd.Series:
        """Vehículos atendidos estimados por ciclo (ver :meth:`comparativa_modos`)."""
        rojo = detalle["segundos_rojo"].astype(float)
        verde = detalle["segundos_verde"].astype(float)
        total = detalle["total_vehiculos"].astype(float)
        ciclo = rojo + verde + settings.AMARILLO_SEG
        llegadas = (total * ciclo / rojo.where(rojo > 0)).fillna(total)
        capacidad = verde / settings.SEGUNDOS_POR_VEHICULO
        return llegadas.clip(upper=capacidad).round(2)

    @staticmethod
    def comparativa_modos(detalle: pd.DataFrame) -> pd.DataFrame:
        """Comparativa ``ADAPTATIVO`` vs ``FIJO`` (US 4.3).

        * ``espera_promedio_seg``: media de la espera estimada por ciclo.
        * ``vehiculos_atendidos``: estimación por ciclo. El snapshot cuenta
          los vehículos que llegaron durante el rojo, así que la tasa de
          llegada es ``total / segundos_rojo``; extrapolada al ciclo completo
          da ``llegadas = total * (rojo + verde + amarillo) / rojo``. El verde
          despacha como máximo ``verde / SEGUNDOS_POR_VEHICULO`` (intervalo de
          saturación), por lo que ``atendidos = min(llegadas, capacidad)``.
          Si un ciclo no tiene rojo previo (el primero) se usa ``total``.
        * ``vehiculos_por_min``: vehículos atendidos / minutos de operación,
          donde cada ciclo dura ``verde + amarillo`` (el rojo de una avenida es
          el verde + amarillo de la otra, así que no se cuenta dos veces).
        """
        columnas = [
            "modo",
            "ciclos",
            "vehiculos",
            "vehiculos_atendidos",
            "espera_promedio_seg",
            "verde_promedio_seg",
            "minutos_operacion",
            "vehiculos_por_min",
        ]
        if detalle.empty:
            return pd.DataFrame(columns=columnas)
        df = detalle.assign(
            duracion_seg=detalle["segundos_verde"] + settings.AMARILLO_SEG,
            atendidos=TrafficRepository.vehiculos_atendidos(detalle),
        )
        agrupado = df.groupby("modo").agg(
            ciclos=("id_ciclo", "count"),
            vehiculos=("total_vehiculos", "sum"),
            vehiculos_atendidos=("atendidos", "sum"),
            espera_promedio_seg=("espera_promedio_seg", "mean"),
            verde_promedio_seg=("segundos_verde", "mean"),
            duracion_total_seg=("duracion_seg", "sum"),
        )
        agrupado["minutos_operacion"] = agrupado["duracion_total_seg"] / 60.0
        agrupado["vehiculos_por_min"] = agrupado["vehiculos_atendidos"] / agrupado[
            "minutos_operacion"
        ].where(agrupado["minutos_operacion"] > 0)
        agrupado = agrupado.fillna({"vehiculos_por_min": 0.0}).reset_index()
        return agrupado[columnas].round(2)

    @staticmethod
    def resumen_kpis(detalle: pd.DataFrame) -> dict[str, float]:
        """Indicadores globales para las tarjetas del dashboard."""
        if detalle.empty:
            return {
                "ciclos": 0,
                "vehiculos": 0,
                "espera_promedio_seg": 0.0,
                "emergencias": 0,
                "verde_promedio_seg": 0.0,
            }
        return {
            "ciclos": int(len(detalle)),
            "vehiculos": int(detalle["total_vehiculos"].sum()),
            "espera_promedio_seg": float(
                round(detalle["espera_promedio_seg"].mean(), 2)
            ),
            "emergencias": int(
                (detalle["tipo_evento"] == settings.EVENTO_EMERGENCIA).sum()
            ),
            "verde_promedio_seg": float(round(detalle["segundos_verde"].mean(), 2)),
        }

    def contar_filas(self) -> dict[str, int]:
        """Cantidad de filas por tabla (útil para tests y diagnósticos)."""
        tablas = ("calle", "ciclo_semaforo", "registro_vehiculos", "metricas_espera")
        resultado: dict[str, int] = {}
        with conexion(self.db_path, read_only=self.read_only) as conn:
            for tabla in tablas:
                fila = conn.execute(f"SELECT COUNT(*) FROM {tabla}").fetchone()
                resultado[tabla] = int(fila[0])
        return resultado
