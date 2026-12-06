"""Lógica semafórica pura: fórmula del tiempo verde y máquina de estados (FSM).

Este módulo NO depende de OpenCV ni de SQLite (contrato de integración del
spec): recibe conteos, avanza el tiempo con :meth:`TrafficController.tick` y
devuelve un :class:`EstadoSemaforo` inmutable. La persistencia la hace quien
lo usa (``main.py``) a partir de los :class:`CicloCerrado` que emite la FSM.

Decisiones implementadas:

* **D5** ``verde = clamp(autos * 2.5 + buses * 5.0 + 5, 15, 60)``.
* **D6** Fases ``VERDE_A -> AMARILLO_A -> VERDE_B -> AMARILLO_B`` con
  amarillo fijo de 3 s. **Rojo simétrico**: una avenida está en rojo
  exactamente mientras la contraria está en verde + amarillo, por lo que
  ``rojo_A = verde_B + amarillo_B`` y ``rojo_B = verde_A + amarillo_A``.
* **D7** Emergencia: la avenida en verde cierra con 3 s de amarillo y la
  avenida en rojo recibe 15 s de verde prioritario (``EMERGENCY_OVERRIDE``);
  luego se reanuda el ciclo normal. Pulsar ``E`` con una emergencia activa se
  ignora (anti-rebote).
* **D8** Modo ``ADAPTATIVO`` (fórmula) o ``FIJO`` (30 s por avenida).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from config import settings


class Fase(str, Enum):
    """Fases de la FSM de 2 avenidas."""

    VERDE_A = "VERDE_A"
    AMARILLO_A = "AMARILLO_A"
    VERDE_B = "VERDE_B"
    AMARILLO_B = "AMARILLO_B"


class Luz(str, Enum):
    """Color de la luz de una avenida."""

    VERDE = "VERDE"
    AMARILLO = "AMARILLO"
    ROJO = "ROJO"


SIGUIENTE_FASE: dict[Fase, Fase] = {
    Fase.VERDE_A: Fase.AMARILLO_A,
    Fase.AMARILLO_A: Fase.VERDE_B,
    Fase.VERDE_B: Fase.AMARILLO_B,
    Fase.AMARILLO_B: Fase.VERDE_A,
}
CALLE_DE_FASE: dict[Fase, str] = {
    Fase.VERDE_A: settings.CALLE_A,
    Fase.AMARILLO_A: settings.CALLE_A,
    Fase.VERDE_B: settings.CALLE_B,
    Fase.AMARILLO_B: settings.CALLE_B,
}
FASE_VERDE: dict[str, Fase] = {
    settings.CALLE_A: Fase.VERDE_A,
    settings.CALLE_B: Fase.VERDE_B,
}
CALLE_CONTRARIA: dict[str, str] = {
    settings.CALLE_A: settings.CALLE_B,
    settings.CALLE_B: settings.CALLE_A,
}


def clamp(valor: float, minimo: float, maximo: float) -> float:
    """Limita ``valor`` al intervalo cerrado ``[minimo, maximo]``."""
    if minimo > maximo:
        raise ValueError("minimo no puede ser mayor que maximo")
    return max(minimo, min(maximo, valor))


def calcular_verde(autos: int, buses: int) -> float:
    """Calcula los segundos de verde para una avenida (función pura, D5).

    ``verde = clamp(autos * 2.5 + buses * 5.0 + 5, 15, 60)``

    Ejemplos obligatorios: 0 autos -> 15; 3 autos -> 15 (12.5 recortado);
    10 autos -> 30; 30 autos -> 60; 5 autos + 2 buses -> 27.5.

    Args:
        autos: Vehículos de clase ``car`` en la cola (snapshot).
        buses: Vehículos de clase ``bus`` en la cola; pesan el doble
            (prioridad al transporte público, US 2.2).

    Raises:
        ValueError: Si algún conteo es negativo.
    """
    if autos < 0 or buses < 0:
        raise ValueError("Los conteos de vehículos no pueden ser negativos")
    bruto = autos * settings.PESO_AUTO + buses * settings.PESO_BUS + settings.VERDE_BASE
    return float(clamp(bruto, settings.VERDE_MIN, settings.VERDE_MAX))


@dataclass(frozen=True)
class Conteo:
    """Snapshot de vehículos únicos en la ROI de una avenida."""

    autos: int = 0
    buses: int = 0

    @property
    def total(self) -> int:
        """Autos + buses."""
        return self.autos + self.buses


@dataclass(frozen=True)
class CicloCerrado:
    """Ciclo verde de una avenida que acaba de pasar de verde a amarillo.

    Contiene todo lo que el repositorio guarda en una sola transacción:
    ``ciclo_semaforo`` + ``registro_vehiculos`` + ``metricas_espera``.
    """

    calle: str
    fase_inicio: datetime
    segundos_verde_asignados: float
    modo: str
    tipo_evento: str
    autos: int
    buses: int
    segundos_rojo: float
    timestamp: datetime

    @property
    def espera_promedio_seg(self) -> float:
        """Espera promedio estimada = ``segundos_rojo / 2``.

        Supone llegadas uniformes durante el rojo (US 3.3): el primer vehículo
        espera casi todo el rojo y el último casi nada, en promedio la mitad.
        """
        return self.segundos_rojo / 2.0


@dataclass(frozen=True)
class EstadoSemaforo:
    """Fotografía inmutable del semáforo tras un ``tick``."""

    fase: Fase
    luz_A: Luz
    luz_B: Luz
    segundos_restantes: float
    duracion_fase: float
    verde_asignado: float
    modo: str
    emergencia_activa: bool
    tipo_evento: str
    restante_por_calle: dict[str, float] = field(default_factory=dict)
    conteo_usado: Conteo = field(default_factory=Conteo)
    ciclos_cerrados: tuple[CicloCerrado, ...] = ()

    @property
    def calle_activa(self) -> str:
        """Avenida que tiene verde o amarillo en esta fase."""
        return CALLE_DE_FASE[self.fase]

    def luz(self, calle: str) -> Luz:
        """Luz de la avenida ``calle`` (``'A'`` o ``'B'``)."""
        if calle == settings.CALLE_A:
            return self.luz_A
        if calle == settings.CALLE_B:
            return self.luz_B
        raise KeyError(f"Calle desconocida: {calle!r}")

    def restante(self, calle: str) -> float:
        """Segundos hasta el próximo cambio de luz de ``calle``."""
        return self.restante_por_calle.get(calle, 0.0)


class TrafficController:
    """Máquina de estados finitos del semáforo de una intersección de 2 avenidas.

    Uso típico en el bucle principal::

        controller = TrafficController()
        estado = controller.tick(dt, {"A": Conteo(4, 1), "B": Conteo(9, 0)})
        for ciclo in estado.ciclos_cerrados:
            repositorio.guardar_ciclo(ciclo)

    Los conteos deben ser el snapshot (máximo en los últimos 3 s) de cada ROI.
    Se leen solo al terminar el rojo de una avenida, para fijar su verde.
    """

    def __init__(
        self,
        modo: str = settings.MODO_INICIAL,
        reloj: Callable[[], datetime] = datetime.now,
        conteo_inicial: Conteo | None = None,
    ) -> None:
        self._validar_modo(modo)
        self._reloj = reloj
        self._modo = modo
        self._conteo_inicial = conteo_inicial or Conteo()
        self.reiniciar()

    # ------------------------------------------------------------------ API
    @property
    def modo(self) -> str:
        """Modo de control actual (``ADAPTATIVO`` o ``FIJO``)."""
        return self._modo

    @property
    def fase(self) -> Fase:
        """Fase actual de la FSM."""
        return self._fase

    @property
    def emergencia_activa(self) -> bool:
        """``True`` desde que se pulsa ``E`` hasta que termina el override."""
        return self._emergencia_activa

    @property
    def tiempo_simulado(self) -> float:
        """Segundos acumulados por ``tick`` desde el último reinicio."""
        return self._t

    def reiniciar(self, modo: str | None = None) -> None:
        """Vuelve al estado inicial (``VERDE_A``) conservando o cambiando el modo."""
        if modo is not None:
            self._validar_modo(modo)
            self._modo = modo
        self._t = 0.0
        self._fase = Fase.VERDE_A
        self._transcurrido = 0.0
        self._tipo_evento = settings.EVENTO_NORMAL
        self._emergencia_activa = False
        self._emergencia_pendiente = False
        self._pendientes: list[CicloCerrado] = []
        self._conteo_fase = self._conteo_inicial
        self._modo_fase = self._modo
        self._duracion = self._verde_para(self._conteo_fase)
        self._verde_asignado = self._duracion
        self._inicio_verde_dt = self._reloj()
        # Instante (tiempo simulado) en que cada avenida entró en rojo.
        self._inicio_rojo: dict[str, float | None] = {
            settings.CALLE_A: None,
            settings.CALLE_B: 0.0,
        }
        self._rojo_previo: dict[str, float] = {
            settings.CALLE_A: 0.0,
            settings.CALLE_B: 0.0,
        }

    def set_modo(self, modo: str) -> None:
        """Fija el modo; se aplica al calcular el próximo verde."""
        self._validar_modo(modo)
        self._modo = modo

    def cambiar_modo(self) -> str:
        """Alterna ``ADAPTATIVO`` <-> ``FIJO`` (tecla ``M``) y devuelve el nuevo."""
        nuevo = (
            settings.MODO_FIJO
            if self._modo == settings.MODO_ADAPTATIVO
            else settings.MODO_ADAPTATIVO
        )
        self._modo = nuevo
        return nuevo

    def emergencia(self) -> bool:
        """Activa el override de emergencia (tecla ``E``).

        * Si hay una avenida en verde, pasa inmediatamente a 3 s de amarillo.
        * Si ya estaba en amarillo, ese amarillo termina normalmente.
        * La avenida que estaba en rojo recibe 15 s de verde prioritario.

        Returns:
            ``True`` si se activó; ``False`` si se ignoró por anti-rebote.
        """
        if self._emergencia_activa:
            return False
        self._emergencia_activa = True
        self._emergencia_pendiente = True
        if self._fase in (Fase.VERDE_A, Fase.VERDE_B):
            self._entrar_amarillo()
        return True

    def tick(
        self, dt: float, conteos: Mapping[str, Conteo] | None = None
    ) -> EstadoSemaforo:
        """Avanza la FSM ``dt`` segundos y devuelve el estado resultante.

        Si ``dt`` cruza varias fases (p. ej. tras una pausa larga) se encadenan
        todas las transiciones. Los ciclos cerrados (verde -> amarillo) desde el
        último ``tick`` se devuelven en ``EstadoSemaforo.ciclos_cerrados``.
        """
        conteos = conteos or {}
        restante_dt = max(0.0, float(dt))
        while restante_dt > 0.0:
            falta = self._duracion - self._transcurrido
            if restante_dt < falta:
                self._transcurrido += restante_dt
                self._t += restante_dt
                restante_dt = 0.0
            else:
                restante_dt -= falta
                self._t += falta
                self._transcurrido = self._duracion
                self._avanzar(conteos)
        estado = self._construir_estado(tuple(self._pendientes))
        self._pendientes.clear()
        return estado

    def estado(self) -> EstadoSemaforo:
        """Estado actual sin avanzar el tiempo ni vaciar los ciclos pendientes."""
        return self._construir_estado(tuple(self._pendientes))

    # ------------------------------------------------------------ internos
    @staticmethod
    def _validar_modo(modo: str) -> None:
        if modo not in settings.MODOS:
            raise ValueError(f"Modo inválido: {modo!r}. Use uno de {settings.MODOS}")

    def _verde_para(self, conteo: Conteo) -> float:
        if self._modo == settings.MODO_FIJO:
            return float(settings.VERDE_FIJO)
        return calcular_verde(conteo.autos, conteo.buses)

    def _entrar_amarillo(self) -> None:
        """Verde -> amarillo: cierra el ciclo de la avenida activa."""
        calle = CALLE_DE_FASE[self._fase]
        self._pendientes.append(
            CicloCerrado(
                calle=calle,
                fase_inicio=self._inicio_verde_dt,
                segundos_verde_asignados=round(self._transcurrido, 3),
                modo=self._modo_fase,
                tipo_evento=self._tipo_evento,
                autos=self._conteo_fase.autos,
                buses=self._conteo_fase.buses,
                segundos_rojo=round(self._rojo_previo[calle], 3),
                timestamp=self._reloj(),
            )
        )
        self._fase = SIGUIENTE_FASE[self._fase]
        self._duracion = float(settings.AMARILLO_SEG)
        self._transcurrido = 0.0

    def _entrar_verde(self, conteos: Mapping[str, Conteo]) -> None:
        """Amarillo -> verde de la avenida contraria (que estaba en rojo)."""
        calle_sale = CALLE_DE_FASE[self._fase]
        calle_entra = CALLE_CONTRARIA[calle_sale]
        self._inicio_rojo[calle_sale] = self._t
        inicio_rojo = self._inicio_rojo[calle_entra]
        self._rojo_previo[calle_entra] = (
            self._t - inicio_rojo if inicio_rojo is not None else 0.0
        )
        if self._tipo_evento == settings.EVENTO_EMERGENCIA:
            # Termina el ciclo de emergencia: se reanuda el ciclo normal.
            self._emergencia_activa = False
        conteo = conteos.get(calle_entra, Conteo())
        self._conteo_fase = conteo
        self._modo_fase = self._modo
        if self._emergencia_pendiente:
            self._emergencia_pendiente = False
            self._tipo_evento = settings.EVENTO_EMERGENCIA
            self._duracion = float(settings.VERDE_EMERGENCIA)
        else:
            self._tipo_evento = settings.EVENTO_NORMAL
            self._duracion = self._verde_para(conteo)
        self._verde_asignado = self._duracion
        self._fase = FASE_VERDE[calle_entra]
        self._transcurrido = 0.0
        self._inicio_verde_dt = self._reloj()

    def _avanzar(self, conteos: Mapping[str, Conteo]) -> None:
        if self._fase in (Fase.VERDE_A, Fase.VERDE_B):
            self._entrar_amarillo()
        else:
            self._entrar_verde(conteos)

    def _construir_estado(self, ciclos: tuple[CicloCerrado, ...]) -> EstadoSemaforo:
        restante = max(0.0, self._duracion - self._transcurrido)
        activa = CALLE_DE_FASE[self._fase]
        contraria = CALLE_CONTRARIA[activa]
        en_verde = self._fase in (Fase.VERDE_A, Fase.VERDE_B)
        luz_activa = Luz.VERDE if en_verde else Luz.AMARILLO
        restante_rojo = restante + (settings.AMARILLO_SEG if en_verde else 0.0)
        luces = {activa: luz_activa, contraria: Luz.ROJO}
        return EstadoSemaforo(
            fase=self._fase,
            luz_A=luces[settings.CALLE_A],
            luz_B=luces[settings.CALLE_B],
            segundos_restantes=restante,
            duracion_fase=self._duracion,
            verde_asignado=self._verde_asignado,
            modo=self._modo,
            emergencia_activa=self._emergencia_activa,
            tipo_evento=self._tipo_evento,
            restante_por_calle={activa: restante, contraria: restante_rojo},
            conteo_usado=self._conteo_fase,
            ciclos_cerrados=ciclos,
        )


# ===========================================================================
# Modo 2: controlador de 4 fases exclusivas (una por sentido)
# ===========================================================================
class FaseSentido(str, Enum):
    """Fases de la FSM de 4 sentidos (exclusión mutua estricta)."""

    VERDE_NS = "VERDE_NS"
    AMARILLO_NS = "AMARILLO_NS"
    VERDE_SN = "VERDE_SN"
    AMARILLO_SN = "AMARILLO_SN"
    VERDE_OE = "VERDE_OE"
    AMARILLO_OE = "AMARILLO_OE"
    VERDE_EO = "VERDE_EO"
    AMARILLO_EO = "AMARILLO_EO"


ORDEN_SENTIDOS: tuple[str, str, str, str] = settings.FLUJOS
SUFIJO_SENTIDO: dict[str, str] = {
    settings.FLUJO_A_NS: "NS",
    settings.FLUJO_A_SN: "SN",
    settings.FLUJO_B_OE: "OE",
    settings.FLUJO_B_EO: "EO",
}
FASE_VERDE_SENTIDO: dict[str, FaseSentido] = {
    s: FaseSentido[f"VERDE_{SUFIJO_SENTIDO[s]}"] for s in ORDEN_SENTIDOS
}
FASE_AMARILLO_SENTIDO: dict[str, FaseSentido] = {
    s: FaseSentido[f"AMARILLO_{SUFIJO_SENTIDO[s]}"] for s in ORDEN_SENTIDOS
}
SENTIDO_DE_FASE: dict[FaseSentido, str] = {
    **{fase: s for s, fase in FASE_VERDE_SENTIDO.items()},
    **{fase: s for s, fase in FASE_AMARILLO_SENTIDO.items()},
}


def siguiente_sentido(sentido: str) -> str:
    """Sentido que sigue a ``sentido`` en el orden NS -> SN -> OE -> EO."""
    indice = ORDEN_SENTIDOS.index(sentido)
    return ORDEN_SENTIDOS[(indice + 1) % len(ORDEN_SENTIDOS)]


@dataclass(frozen=True)
class EstadoCuatroFases:
    """Fotografía inmutable del controlador de 4 sentidos."""

    fase: FaseSentido
    sentido_activo: str
    luces: dict[str, Luz]
    segundos_restantes: float
    duracion_fase: float
    verde_asignado: float
    modo: str
    emergencia_activa: bool
    tipo_evento: str
    restante_por_sentido: dict[str, float] = field(default_factory=dict)
    conteo_usado: Conteo = field(default_factory=Conteo)
    ciclos_cerrados: tuple[CicloCerrado, ...] = ()

    @property
    def calle_activa(self) -> str:
        """Alias de ``sentido_activo`` (misma API que :class:`EstadoSemaforo`)."""
        return self.sentido_activo

    def luz(self, sentido: str) -> Luz:
        """Luz del sentido (``'A_NS'``, ``'A_SN'``, ``'B_OE'`` o ``'B_EO'``)."""
        if sentido not in self.luces:
            raise KeyError(f"Sentido desconocido: {sentido!r}")
        return self.luces[sentido]

    def restante(self, sentido: str) -> float:
        """Segundos hasta el próximo cambio de luz de ``sentido``.

        Para el sentido activo es exacto. Para los sentidos en rojo es una
        estimación: los verdes futuros se calculan con el último snapshot.
        """
        return self.restante_por_sentido.get(sentido, 0.0)


class FourPhaseController:
    """FSM de 4 fases exclusivas para el Modo 2 (una fase por sentido).

    ``VERDE_NS -> AMARILLO_NS -> VERDE_SN -> AMARILLO_SN -> VERDE_OE ->
    AMARILLO_OE -> VERDE_EO -> AMARILLO_EO``. Mientras un sentido está en verde
    o amarillo, los otros 3 están en rojo.

    Reutiliza :func:`calcular_verde` (clamp 15-60 s), el amarillo de 3 s, el
    modo ``FIJO`` (30 s) y la emergencia: el sentido activo pasa a 3 s de
    amarillo y el sentido en rojo con **mayor cola** recibe 15 s de verde
    prioritario (``EMERGENCY_OVERRIDE``). Después se reanuda el orden normal
    donde se interrumpió. No modifica ni depende de :class:`TrafficController`.

    Cada :class:`CicloCerrado` emitido usa como ``calle`` el código del
    sentido (``'A_NS'``...), y ``segundos_rojo`` es el rojo real que precedió
    a ese verde (la suma de los verdes + amarillos de los otros 3 sentidos).
    """

    def __init__(
        self,
        modo: str = settings.MODO_INICIAL,
        reloj: Callable[[], datetime] = datetime.now,
        conteo_inicial: Conteo | None = None,
    ) -> None:
        TrafficController._validar_modo(modo)
        self._reloj = reloj
        self._modo = modo
        self._conteo_inicial = conteo_inicial or Conteo()
        self.reiniciar()

    # ------------------------------------------------------------------ API
    @property
    def modo(self) -> str:
        """Modo de control actual."""
        return self._modo

    @property
    def fase(self) -> FaseSentido:
        """Fase actual."""
        return self._fase

    @property
    def emergencia_activa(self) -> bool:
        """``True`` desde que se pulsa ``E`` hasta que termina el override."""
        return self._emergencia_activa

    @property
    def tiempo_simulado(self) -> float:
        """Segundos acumulados por ``tick`` desde el último reinicio."""
        return self._t

    def reiniciar(self, modo: str | None = None) -> None:
        """Vuelve a ``VERDE_NS`` conservando o cambiando el modo."""
        if modo is not None:
            TrafficController._validar_modo(modo)
            self._modo = modo
        self._t = 0.0
        self._sentido = ORDEN_SENTIDOS[0]
        self._fase = FASE_VERDE_SENTIDO[self._sentido]
        self._transcurrido = 0.0
        self._tipo_evento = settings.EVENTO_NORMAL
        self._emergencia_activa = False
        self._emergencia_pendiente = False
        self._reanudar_en: str | None = None
        self._pendientes: list[CicloCerrado] = []
        self._ultimos_conteos: dict[str, Conteo] = {}
        self._conteo_fase = self._conteo_inicial
        self._modo_fase = self._modo
        self._duracion = self._verde_para(self._conteo_fase)
        self._verde_asignado = self._duracion
        self._inicio_verde_dt = self._reloj()
        self._inicio_rojo: dict[str, float | None] = {
            s: (None if s == self._sentido else 0.0) for s in ORDEN_SENTIDOS
        }
        self._rojo_previo: dict[str, float] = {s: 0.0 for s in ORDEN_SENTIDOS}

    def set_modo(self, modo: str) -> None:
        """Fija el modo; se aplica desde el próximo verde."""
        TrafficController._validar_modo(modo)
        self._modo = modo

    def cambiar_modo(self) -> str:
        """Alterna ``ADAPTATIVO`` <-> ``FIJO`` (tecla ``M``)."""
        self._modo = (
            settings.MODO_FIJO
            if self._modo == settings.MODO_ADAPTATIVO
            else settings.MODO_ADAPTATIVO
        )
        return self._modo

    def emergencia(self) -> bool:
        """Override de emergencia (tecla ``E``); ``False`` si ya hay uno activo."""
        if self._emergencia_activa:
            return False
        self._emergencia_activa = True
        self._emergencia_pendiente = True
        if self._fase == FASE_VERDE_SENTIDO[self._sentido]:
            self._entrar_amarillo()
        return True

    def tick(
        self, dt: float, conteos: Mapping[str, Conteo] | None = None
    ) -> EstadoCuatroFases:
        """Avanza ``dt`` segundos con los snapshots por sentido."""
        if conteos:
            self._ultimos_conteos.update(conteos)
        restante_dt = max(0.0, float(dt))
        while restante_dt > 0.0:
            falta = self._duracion - self._transcurrido
            if restante_dt < falta:
                self._transcurrido += restante_dt
                self._t += restante_dt
                restante_dt = 0.0
            else:
                restante_dt -= falta
                self._t += falta
                self._transcurrido = self._duracion
                self._avanzar()
        estado = self._construir_estado(tuple(self._pendientes))
        self._pendientes.clear()
        return estado

    def estado(self) -> EstadoCuatroFases:
        """Estado actual sin avanzar el tiempo."""
        return self._construir_estado(tuple(self._pendientes))

    # ------------------------------------------------------------ internos
    def _verde_para(self, conteo: Conteo) -> float:
        if self._modo == settings.MODO_FIJO:
            return float(settings.VERDE_FIJO)
        return calcular_verde(conteo.autos, conteo.buses)

    def _en_verde(self) -> bool:
        return self._fase == FASE_VERDE_SENTIDO[self._sentido]

    def _avanzar(self) -> None:
        if self._en_verde():
            self._entrar_amarillo()
        else:
            self._entrar_verde()

    def _entrar_amarillo(self) -> None:
        self._pendientes.append(
            CicloCerrado(
                calle=self._sentido,
                fase_inicio=self._inicio_verde_dt,
                segundos_verde_asignados=round(self._transcurrido, 3),
                modo=self._modo_fase,
                tipo_evento=self._tipo_evento,
                autos=self._conteo_fase.autos,
                buses=self._conteo_fase.buses,
                segundos_rojo=round(self._rojo_previo[self._sentido], 3),
                timestamp=self._reloj(),
            )
        )
        self._fase = FASE_AMARILLO_SENTIDO[self._sentido]
        self._duracion = float(settings.AMARILLO_SEG)
        self._transcurrido = 0.0

    def _elegir_emergencia(self, saliente: str) -> str:
        """Sentido en rojo con mayor cola; empate -> el primero en el orden."""
        candidatos: list[str] = []
        actual = saliente
        for _ in range(len(ORDEN_SENTIDOS) - 1):
            actual = siguiente_sentido(actual)
            candidatos.append(actual)
        return max(
            candidatos,
            key=lambda s: (
                self._ultimos_conteos.get(s, Conteo()).total,
                -candidatos.index(s),
            ),
        )

    def _entrar_verde(self) -> None:
        saliente = self._sentido
        self._inicio_rojo[saliente] = self._t
        if self._tipo_evento == settings.EVENTO_EMERGENCIA:
            self._emergencia_activa = False
        if self._emergencia_pendiente:
            entrante = self._elegir_emergencia(saliente)
            siguiente_normal = siguiente_sentido(saliente)
            self._reanudar_en = (
                siguiente_normal
                if siguiente_normal != entrante
                else siguiente_sentido(entrante)
            )
        elif self._reanudar_en is not None:
            entrante, self._reanudar_en = self._reanudar_en, None
        else:
            entrante = siguiente_sentido(saliente)
        inicio_rojo = self._inicio_rojo[entrante]
        self._rojo_previo[entrante] = (
            self._t - inicio_rojo if inicio_rojo is not None else 0.0
        )
        self._inicio_rojo[entrante] = None
        conteo = self._ultimos_conteos.get(entrante, Conteo())
        self._conteo_fase = conteo
        self._modo_fase = self._modo
        if self._emergencia_pendiente:
            self._emergencia_pendiente = False
            self._tipo_evento = settings.EVENTO_EMERGENCIA
            self._duracion = float(settings.VERDE_EMERGENCIA)
        else:
            self._tipo_evento = settings.EVENTO_NORMAL
            self._duracion = self._verde_para(conteo)
        self._verde_asignado = self._duracion
        self._sentido = entrante
        self._fase = FASE_VERDE_SENTIDO[entrante]
        self._transcurrido = 0.0
        self._inicio_verde_dt = self._reloj()

    def _construir_estado(self, ciclos: tuple[CicloCerrado, ...]) -> EstadoCuatroFases:
        restante = max(0.0, self._duracion - self._transcurrido)
        en_verde = self._en_verde()
        luces = {s: Luz.ROJO for s in ORDEN_SENTIDOS}
        luces[self._sentido] = Luz.VERDE if en_verde else Luz.AMARILLO
        restantes = {self._sentido: restante}
        espera = restante + (settings.AMARILLO_SEG if en_verde else 0.0)
        actual = self._reanudar_en if self._reanudar_en else None
        orden: list[str] = []
        cursor = self._sentido
        if actual is not None and not self._emergencia_pendiente:
            orden.append(actual)
            cursor = actual
        while len(orden) < len(ORDEN_SENTIDOS) - 1:
            cursor = siguiente_sentido(cursor)
            if cursor != self._sentido and cursor not in orden:
                orden.append(cursor)
        for sentido in orden:
            restantes[sentido] = espera
            estimado = self._verde_para(self._ultimos_conteos.get(sentido, Conteo()))
            espera += estimado + settings.AMARILLO_SEG
        return EstadoCuatroFases(
            fase=self._fase,
            sentido_activo=self._sentido,
            luces=luces,
            segundos_restantes=restante,
            duracion_fase=self._duracion,
            verde_asignado=self._verde_asignado,
            modo=self._modo,
            emergencia_activa=self._emergencia_activa,
            tipo_evento=self._tipo_evento,
            restante_por_sentido=restantes,
            conteo_usado=self._conteo_fase,
            ciclos_cerrados=ciclos,
        )
