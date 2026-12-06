"""Dashboard analítico de Smart Traffic Lima (Streamlit, solo lectura).

Lee la base SQLite en modo ``mode=ro``. Como la base está en WAL, puede
abrirse mientras ``main.py`` escribe. La sección de datos se refresca sola
cada 5 s con ``@st.fragment(run_every=5)``.

Ejecutar::

    streamlit run dashboard/app.py

Si la base está vacía::

    python scripts/seed_demo_data.py
"""

from __future__ import annotations

import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from config import settings  # noqa: E402
from src.database.repository import TrafficRepository  # noqa: E402

# Paleta categórica validada (orden fijo; el color sigue a la entidad).
COLOR_AUTO = "#257de0"
COLOR_BUS = "#f47230"
COLOR_ADAPTATIVO = "#00b894"
COLOR_FIJO = "#6a4ce2"
COLOR_EMERGENCIA = "#ec4647"
ESCALA_CLASE = alt.Scale(
    domain=[settings.CLASE_AUTO, settings.CLASE_BUS], range=[COLOR_AUTO, COLOR_BUS]
)
ESCALA_MODO = alt.Scale(
    domain=[settings.MODO_ADAPTATIVO, settings.MODO_FIJO],
    range=[COLOR_ADAPTATIVO, COLOR_FIJO],
)
REFRESCO_SEG = 5
MAX_CICLOS_GRAFICO = 400

st.set_page_config(
    page_title="Smart Traffic Lima - Dashboard", page_icon="🚦", layout="wide"
)


def repositorio_lectura() -> TrafficRepository | None:
    """Repositorio en solo lectura, o ``None`` si la base aún no existe."""
    if not Path(settings.DB_PATH).exists():
        return None
    return TrafficRepository(settings.DB_PATH, read_only=True)


def sidebar_filtros(
    repo: TrafficRepository,
) -> tuple[list[int], date, date, list[str]]:
    """Filtros por calle, rango de fechas y modo (fuera del fragmento)."""
    st.sidebar.header("Filtros")
    calles = repo.obtener_calles()
    opciones = dict(zip(calles["nombre"], calles["id_calle"]))
    elegidas = st.sidebar.multiselect(
        "Calles", list(opciones), default=list(opciones), placeholder="Todas"
    )
    ini, fin = repo.rango_fechas()
    hoy = date.today()
    minimo = ini.date() if ini else hoy - timedelta(days=7)
    maximo = fin.date() if fin else hoy
    rango = st.sidebar.date_input(
        "Rango de fechas",
        value=(minimo, maximo),
        min_value=minimo,
        max_value=max(maximo, hoy),
    )
    if isinstance(rango, (tuple, list)) and len(rango) == 2:
        desde, hasta = rango[0], rango[1]
    else:
        desde = hasta = rango if isinstance(rango, date) else minimo
    modos = st.sidebar.multiselect(
        "Modo de control", list(settings.MODOS), default=list(settings.MODOS)
    )
    st.sidebar.caption(
        f"Base: `{Path(settings.DB_PATH).name}` (solo lectura, WAL). "
        f"Se actualiza cada {REFRESCO_SEG} s."
    )
    return [int(opciones[n]) for n in elegidas], desde, hasta, modos


def grafico_vehiculos_por_ciclo(detalle: pd.DataFrame) -> alt.Chart:
    """Autos y buses por ciclo (barras apiladas, últimos ciclos)."""
    recientes = detalle.tail(MAX_CICLOS_GRAFICO)
    largo = recientes.melt(
        id_vars=["id_ciclo", "fase_inicio", "calle", "modo"],
        value_vars=["autos", "buses"],
        var_name="clase",
        value_name="cantidad",
    )
    largo["clase"] = largo["clase"].map(
        {"autos": settings.CLASE_AUTO, "buses": settings.CLASE_BUS}
    )
    return (
        alt.Chart(largo)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X("fase_inicio:T", title="Inicio del verde"),
            y=alt.Y("sum(cantidad):Q", title="Vehículos en la cola", stack="zero"),
            color=alt.Color("clase:N", scale=ESCALA_CLASE, title="Clase"),
            tooltip=[
                alt.Tooltip("id_ciclo:Q", title="Ciclo"),
                alt.Tooltip("calle:N", title="Calle"),
                alt.Tooltip("modo:N", title="Modo"),
                alt.Tooltip("clase:N", title="Clase"),
                alt.Tooltip("sum(cantidad):Q", title="Vehículos"),
                alt.Tooltip("fase_inicio:T", title="Inicio", format="%d/%m %H:%M"),
            ],
        )
        .properties(height=280)
    )


def grafico_vehiculos_por_hora(por_hora: pd.DataFrame) -> alt.Chart:
    """Vehículos por hora y clase (barras apiladas)."""
    return (
        alt.Chart(por_hora)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X("hora:T", title="Hora"),
            y=alt.Y("sum(cantidad):Q", title="Vehículos", stack="zero"),
            color=alt.Color("clase:N", scale=ESCALA_CLASE, title="Clase"),
            tooltip=[
                alt.Tooltip("hora:T", title="Hora", format="%d/%m %H:00"),
                alt.Tooltip("clase:N", title="Clase"),
                alt.Tooltip("sum(cantidad):Q", title="Vehículos"),
            ],
        )
        .properties(height=280)
    )


def grafico_espera_acumulada(espera: pd.DataFrame) -> alt.Chart:
    """Espera promedio acumulada por modo y calle (líneas de 2 px)."""
    espera = espera.assign(serie=espera["modo"] + " · " + espera["calle"])
    return (
        alt.Chart(espera)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("fase_inicio:T", title="Tiempo"),
            y=alt.Y("espera_acumulada:Q", title="Espera promedio acumulada (s)"),
            color=alt.Color("modo:N", scale=ESCALA_MODO, title="Modo"),
            strokeDash=alt.StrokeDash("calle:N", title="Calle"),
            detail="serie:N",
            tooltip=[
                alt.Tooltip("modo:N", title="Modo"),
                alt.Tooltip("calle:N", title="Calle"),
                alt.Tooltip("espera_acumulada:Q", title="Espera (s)", format=".1f"),
                alt.Tooltip("fase_inicio:T", title="Tiempo", format="%d/%m %H:%M"),
            ],
        )
        .properties(height=280)
    )


def grafico_comparativa(
    comparativa: pd.DataFrame, campo: str, titulo: str
) -> alt.Chart:
    """Barra por modo con su valor rotulado (un gráfico por métrica)."""
    base = alt.Chart(comparativa).encode(
        x=alt.X("modo:N", title=None, sort=list(settings.MODOS)),
        y=alt.Y(f"{campo}:Q", title=titulo),
        tooltip=[
            alt.Tooltip("modo:N", title="Modo"),
            alt.Tooltip(f"{campo}:Q", title=titulo, format=".2f"),
            alt.Tooltip("ciclos:Q", title="Ciclos"),
        ],
    )
    barras = base.mark_bar(
        size=56, cornerRadiusTopLeft=4, cornerRadiusTopRight=4
    ).encode(color=alt.Color("modo:N", scale=ESCALA_MODO, legend=None))
    etiquetas = base.mark_text(dy=-8, fontSize=13).encode(
        text=alt.Text(f"{campo}:Q", format=".1f")
    )
    return (barras + etiquetas).properties(height=240)


def grafico_emergencias(emergencias: pd.DataFrame) -> alt.Chart:
    """Emergencias por calle (barra horizontal, un solo color)."""
    return (
        alt.Chart(emergencias)
        .mark_bar(color=COLOR_EMERGENCIA, cornerRadiusEnd=4, size=26)
        .encode(
            y=alt.Y("calle:N", title=None),
            x=alt.X("emergencias:Q", title="Ciclos EMERGENCY_OVERRIDE"),
            tooltip=[
                alt.Tooltip("calle:N", title="Calle"),
                alt.Tooltip("emergencias:Q", title="Emergencias"),
            ],
        )
        .properties(height=150)
    )


@st.fragment(run_every=REFRESCO_SEG)
def panel_datos(
    id_calles: list[int], desde: date, hasta: date, modos: list[str]
) -> None:
    """Sección que se refresca sola cada 5 s (solo lectura)."""
    repo = repositorio_lectura()
    if repo is None:
        st.info("Aún no hay base de datos.")
        return
    if not modos:
        st.warning("Selecciona al menos un modo de control.")
        return
    try:
        detalle = repo.ciclos_detalle(
            id_calles=id_calles or None, desde=desde, hasta=hasta, modos=modos
        )
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        st.error(f"No se pudo leer la base de datos: {exc}")
        return
    if detalle.empty:
        st.info("No hay ciclos para los filtros elegidos.")
        return

    kpis = TrafficRepository.resumen_kpis(detalle)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Ciclos registrados", f"{kpis['ciclos']:,}")
    c2.metric("Vehículos en cola (snapshots)", f"{kpis['vehiculos']:,}")
    c3.metric("Espera promedio", f"{kpis['espera_promedio_seg']:.1f} s")
    c4.metric("Verde promedio", f"{kpis['verde_promedio_seg']:.1f} s")
    c5.metric("Emergencias", f"{kpis['emergencias']:,}")

    st.subheader("Adaptativo vs fijo")
    comparativa = TrafficRepository.comparativa_modos(detalle)
    izq, der = st.columns(2)
    izq.altair_chart(
        grafico_comparativa(comparativa, "espera_promedio_seg", "Espera promedio (s)"),
        use_container_width=True,
    )
    der.altair_chart(
        grafico_comparativa(
            comparativa, "vehiculos_por_min", "Vehículos atendidos por minuto"
        ),
        use_container_width=True,
    )
    if set(comparativa["modo"]) == set(settings.MODOS):
        fila = comparativa.set_index("modo")
        adapt, fijo = fila.loc[settings.MODO_ADAPTATIVO], fila.loc[settings.MODO_FIJO]
        if fijo["espera_promedio_seg"] > 0:
            mejora = 1 - adapt["espera_promedio_seg"] / fijo["espera_promedio_seg"]
            st.caption(
                f"El modo adaptativo reduce la espera promedio un {mejora:.0%} "
                f"({adapt['espera_promedio_seg']:.1f} s frente a "
                f"{fijo['espera_promedio_seg']:.1f} s) y atiende "
                f"{adapt['vehiculos_por_min']:.1f} frente a "
                f"{fijo['vehiculos_por_min']:.1f} vehículos/min."
            )
    with st.expander("Tabla comparativa"):
        st.dataframe(comparativa, hide_index=True, width="stretch")

    st.subheader("Vehículos")
    izq, der = st.columns(2)
    izq.markdown(f"**Por ciclo y clase** (últimos {MAX_CICLOS_GRAFICO} ciclos)")
    izq.altair_chart(
        grafico_vehiculos_por_ciclo(detalle), use_container_width=True
    )
    der.markdown("**Por hora y clase**")
    der.altair_chart(
        grafico_vehiculos_por_hora(TrafficRepository.vehiculos_por_hora(detalle)),
        use_container_width=True,
    )

    st.subheader("Espera y emergencias")
    izq, der = st.columns([2, 1])
    izq.markdown("**Espera promedio acumulada** (`segundos_rojo / 2`)")
    izq.altair_chart(
        grafico_espera_acumulada(TrafficRepository.espera_acumulada(detalle)),
        use_container_width=True,
    )
    der.markdown("**Emergencias por calle**")
    der.altair_chart(
        grafico_emergencias(TrafficRepository.emergencias_por_calle(detalle)),
        use_container_width=True,
    )

    with st.expander("Últimos ciclos registrados"):
        st.dataframe(
            detalle.sort_values("fase_inicio", ascending=False).head(200),
            hide_index=True,
            width="stretch",
        )


def main() -> None:
    """Cabecera, filtros y sección auto-refrescable."""
    st.title("🚦 Smart Traffic Lima")
    st.caption("Control semafórico inteligente · Métricas por ciclo desde SQLite (WAL)")
    repo = repositorio_lectura()
    if repo is None:
        st.warning(
            "No se encontró la base de datos. Ejecuta `python main.py` o "
            "`python scripts/seed_demo_data.py` para generar datos."
        )
        return
    id_calles, desde, hasta, modos = sidebar_filtros(repo)
    panel_datos(id_calles, desde, hasta, modos)


main()
