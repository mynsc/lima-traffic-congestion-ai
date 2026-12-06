"""Launcher de Smart Traffic Lima (customtkinter, estilo claro tipo macOS).

Estructura::

    +-----------+------------------------------------------------+
    | Sidebar   |  Modo 2                               Iniciar  |
    |  Modo 2   |  +-------------------------+  +--------------+ |
    |  Datos    |  | Vista previa (weight=1) |  | Simulación   | |
    |           |  |                         |  | Teclas       | |
    |  Salir    |  +-------------------------+  +--------------+ |
    +-----------+------------------------------------------------+

* Textos de 1 a 3 palabras; toda explicación vive en tooltips (:class:`Tooltip`).
* La visualización 2D sigue siendo la ventana OpenCV del Modo 2: el launcher
  solo la abre (y se oculta mientras corre) y muestra una vista previa
  estática generada con la simulación sin modificarla.
* La lógica (simulación, base de datos, dashboard) llega por callbacks desde
  ``main.py``, así que este módulo solo contiene interfaz.
"""

from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from tkinter import filedialog, font as tkfont, messagebox
from typing import Any

import customtkinter as ctk
import numpy as np
from PIL import Image

from config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Design system
# ---------------------------------------------------------------------------
FONDO_VENTANA = "#F8F9FC"
FONDO_SIDEBAR = "#F1F3F9"
LINEA = "#E2E8F0"
TARJETA = "#FFFFFF"
ACENTO = "#4F46E5"
ACENTO_HOVER = "#4338CA"
TEXTO_TITULO = "#0F172A"
TEXTO_ENCABEZADO = "#1E293B"
TEXTO_ETIQUETA = "#334155"
TEXTO_SUAVE = "#64748B"
TEXTO_TENUE = "#94A3B8"
BLANCO = "#FFFFFF"
TOOLTIP_FONDO = "#1E293B"
TOOLTIP_TEXTO = "#F8FAFC"
CHIP = "#F1F5F9"

# Botones secundarios pastel: (fondo, hover).
PASTEL_AZUL = ("#EFF6FF", "#DBEAFE")
PASTEL_VIOLETA = ("#F5F3FF", "#EDE9FE")
PASTEL_VERDE = ("#F0FDF4", "#DCFCE7")

ANCHO_SIDEBAR = 220
ANCHO_CONTROLES = 300
FAMILIAS_PREFERIDAS: tuple[str, ...] = (
    "Plus Jakarta Sans",
    "Inter",
    "SF Pro Text",
    "Segoe UI",
)

# Espaciado: entre tarjetas e interno.
PAD_X, PAD_Y = 16, 12
PAD_IN_X, PAD_IN_Y = 14, 10

ESCENARIOS: dict[str, str] = {
    "BAJO": "Bajo",
    "MEDIO": "Medio",
    "INTENSO": "Intenso",
    "ASIMETRICO": "Asimétrico",
}
MODOS: dict[str, str] = {
    settings.MODO_ADAPTATIVO: "Adaptativo",
    settings.MODO_FIJO: "Fijo",
}
TECLAS: tuple[tuple[str, str, str], ...] = (
    ("M", "Modo", "Alterna entre control adaptativo y tiempo fijo de 30 s."),
    ("E", "Emergencia", "Da 15 s de verde al sentido con la cola más larga."),
    ("P", "Pausa", "Congela la simulación."),
    ("R", "Reiniciar", "Vacía la escena y reinicia el semáforo."),
    ("1-4", "Tráfico", "Bajo, medio, intenso y asimétrico."),
    ("Rueda", "Zoom", "Rueda del ratón o teclas + y -, de 0.7x a 2.4x."),
    ("Flechas", "Mover", "También arrastrando con el clic izquierdo."),
    ("C", "Centrar", "Vuelve a la vista centrada a 1.0x (también 0)."),
    ("Q", "Volver", "Cierra la simulación y regresa aquí (también ESC)."),
)


@dataclass(frozen=True)
class OpcionesModo2:
    """Parámetros con los que se abre el Modo 2."""

    escenario: str = settings.SIM_ESCENARIO_INICIAL
    modo: str = settings.MODO_INICIAL
    semilla: int | None = settings.SIM_SEMILLA
    usar_yolo: bool = settings.SIM_YOLO_HIBRIDO


AccionModo2 = Callable[[OpcionesModo2], None]
Accion = Callable[[], Any]
Exportar = Callable[[str], int]
Resumen = Callable[[], Mapping[str, Any]]
VistaPrevia = Callable[[str, "int | None"], np.ndarray]


# ---------------------------------------------------------------------------
# Tipografía
# ---------------------------------------------------------------------------
class Tipografia:
    """Fuentes de la jerarquía (se crean tras la ventana raíz)."""

    def __init__(self, raiz: tk.Misc) -> None:
        disponibles = set(tkfont.families(raiz))
        familia = next((f for f in FAMILIAS_PREFERIDAS if f in disponibles), None)
        self.familia = familia or tkfont.nametofont("TkDefaultFont").actual("family")
        self.titulo = ctk.CTkFont(self.familia, 18, "bold")
        self.encabezado = ctk.CTkFont(self.familia, 13, "bold")
        self.etiqueta = ctk.CTkFont(self.familia, 12)
        self.boton = ctk.CTkFont(self.familia, 13)
        self.boton_fuerte = ctk.CTkFont(self.familia, 13, "bold")
        self.valor = ctk.CTkFont(self.familia, 22, "bold")
        self.tooltip = ctk.CTkFont(self.familia, 11)


# ---------------------------------------------------------------------------
# Tooltip
# ---------------------------------------------------------------------------
class Tooltip:
    """Tooltip ligero con ``CTkToplevel``: fondo oscuro y esquinas redondeadas.

    Aparece tras un breve retardo al pasar el cursor y se oculta al salir o
    hacer clic. En Windows y macOS el fondo de la ventana es transparente para
    que se vean las esquinas redondeadas del marco interno.
    """

    RETARDO_MS = 450
    ANCHO_MAX = 240
    COLOR_TRANSPARENTE = "#010203"

    def __init__(self, widget: tk.Misc, texto: str, fuente: ctk.CTkFont) -> None:
        self.widget = widget
        self.texto = texto
        self.fuente = fuente
        self._programado: str | None = None
        self._ventana: ctk.CTkToplevel | None = None
        widget.bind("<Enter>", self._programar, add="+")
        widget.bind("<Leave>", self._ocultar, add="+")
        widget.bind("<ButtonPress>", self._ocultar, add="+")

    def _programar(self, _evento: tk.Event | None = None) -> None:
        self._cancelar()
        self._programado = self.widget.after(self.RETARDO_MS, self._mostrar)

    def _cancelar(self) -> None:
        if self._programado is not None:
            self.widget.after_cancel(self._programado)
            self._programado = None

    def _fondo_transparente(self, ventana: ctk.CTkToplevel) -> None:
        sistema = ventana.tk.call("tk", "windowingsystem")
        try:
            if sistema == "win32":
                ventana.configure(fg_color=self.COLOR_TRANSPARENTE)
                ventana.wm_attributes("-transparentcolor", self.COLOR_TRANSPARENTE)
                return
            if sistema == "aqua":
                ventana.configure(fg_color="systemTransparent")
                ventana.wm_attributes("-transparent", True)
                return
        except tk.TclError:
            pass
        ventana.configure(fg_color=TOOLTIP_FONDO)

    def _mostrar(self) -> None:
        self._programado = None
        if self._ventana is not None or not self.widget.winfo_exists():
            return
        ventana = ctk.CTkToplevel(self.widget)
        ventana.withdraw()
        ventana.overrideredirect(True)
        ventana.attributes("-topmost", True)
        self._fondo_transparente(ventana)
        marco = ctk.CTkFrame(
            ventana, fg_color=TOOLTIP_FONDO, corner_radius=8, border_width=0
        )
        marco.pack()
        ctk.CTkLabel(
            marco,
            text=self.texto,
            text_color=TOOLTIP_TEXTO,
            font=self.fuente,
            wraplength=self.ANCHO_MAX,
            justify="left",
        ).pack(padx=10, pady=6)
        ventana.update_idletasks()
        x = self.widget.winfo_pointerx() + 14
        y = self.widget.winfo_pointery() + 18
        ancho, alto = ventana.winfo_reqwidth(), ventana.winfo_reqheight()
        x = min(x, self.widget.winfo_screenwidth() - ancho - 8)
        y = min(y, self.widget.winfo_screenheight() - alto - 8)
        ventana.geometry(f"+{max(0, x)}+{max(0, y)}")
        ventana.deiconify()
        self._ventana = ventana

    def _ocultar(self, _evento: tk.Event | None = None) -> None:
        self._cancelar()
        if self._ventana is not None:
            self._ventana.destroy()
            self._ventana = None


# ---------------------------------------------------------------------------
# Piezas reutilizables
# ---------------------------------------------------------------------------
def tarjeta(padre: tk.Misc) -> ctk.CTkFrame:
    """Contenedor blanco con borde sutil y esquinas de 12 px."""
    return ctk.CTkFrame(
        padre,
        fg_color=TARJETA,
        corner_radius=12,
        border_width=1,
        border_color=LINEA,
    )


def boton_principal(
    padre: tk.Misc, texto: str, comando: Accion, fuente: ctk.CTkFont
) -> ctk.CTkButton:
    """Acción principal en índigo."""
    return ctk.CTkButton(
        padre,
        text=texto,
        command=comando,
        fg_color=ACENTO,
        hover_color=ACENTO_HOVER,
        text_color=BLANCO,
        corner_radius=8,
        height=36,
        width=120,
        font=fuente,
    )


def boton_secundario(
    padre: tk.Misc,
    texto: str,
    comando: Accion,
    colores: tuple[str, str],
    fuente: ctk.CTkFont,
) -> ctk.CTkButton:
    """Botón secundario en tono pastel."""
    return ctk.CTkButton(
        padre,
        text=texto,
        command=comando,
        fg_color=colores[0],
        hover_color=colores[1],
        text_color=TEXTO_ENCABEZADO,
        corner_radius=10,
        height=32,
        width=104,
        font=fuente,
    )


# ---------------------------------------------------------------------------
# Ventana principal
# ---------------------------------------------------------------------------
class Launcher:
    """Ventana principal: sidebar, vista Modo 2 y vista Datos.

    Args:
        on_modo2: Abre el Modo 2 con las opciones elegidas (bloqueante).
        on_dashboard: Abre el dashboard de Streamlit (no bloqueante).
        on_exportar: Exporta el detalle de ciclos a la ruta dada; devuelve filas.
        obtener_resumen: ``{"kpis": {...}, "comparativa": [{...}, ...]}``.
        generar_vista_previa: Imagen BGR del Modo 2 para un escenario y semilla.
        opciones_iniciales: Valores con los que arrancan los controles.
    """

    def __init__(
        self,
        on_modo2: AccionModo2,
        on_dashboard: Accion,
        on_exportar: Exportar,
        obtener_resumen: Resumen,
        generar_vista_previa: VistaPrevia | None = None,
        opciones_iniciales: OpcionesModo2 | None = None,
    ) -> None:
        self._on_modo2 = on_modo2
        self._on_dashboard = on_dashboard
        self._on_exportar = on_exportar
        self._obtener_resumen = obtener_resumen
        self._generar_vista_previa = generar_vista_previa
        self._opciones = opciones_iniciales or OpcionesModo2()
        self._ocupado = False
        self._imagen_previa: Image.Image | None = None
        self._resultados: queue.Queue[tuple[int, Image.Image | Exception]] = (
            queue.Queue()
        )
        self._pedido_previa = 0
        self._ajuste_programado: str | None = None
        self._tooltips: list[Tooltip] = []

        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")
        self.root = ctk.CTk(fg_color=FONDO_VENTANA)
        self.root.title("Smart Traffic Lima")
        self.root.minsize(980, 620)
        self.fuentes = Tipografia(self.root)

        self.root.grid_columnconfigure(2, weight=1)
        self.root.grid_rowconfigure(0, weight=1)
        self._construir_sidebar()
        ctk.CTkFrame(self.root, width=1, fg_color=LINEA, corner_radius=0).grid(
            row=0, column=1, sticky="ns"
        )
        self._paginas: dict[str, ctk.CTkFrame] = {
            "modo2": self._construir_modo2(),
            "datos": self._construir_datos(),
        }
        self.mostrar("modo2")
        self._centrar(1180, 740)
        self.root.after(150, self.actualizar_vista_previa)
        self.root.after(100, self._revisar_resultados)

    # ------------------------------------------------------------ utilidades
    def _tooltip(self, widget: tk.Misc, texto: str) -> None:
        self._tooltips.append(Tooltip(widget, texto, self.fuentes.tooltip))

    def _etiqueta(
        self,
        padre: tk.Misc,
        texto: str,
        fuente: ctk.CTkFont | None = None,
        color: str = TEXTO_ETIQUETA,
    ) -> ctk.CTkLabel:
        return ctk.CTkLabel(
            padre,
            text=texto,
            font=fuente or self.fuentes.etiqueta,
            text_color=color,
            anchor="w",
        )

    def _centrar(self, ancho: int, alto: int) -> None:
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() - ancho) // 2
        y = (self.root.winfo_screenheight() - alto) // 3
        self.root.geometry(f"{ancho}x{alto}+{max(0, x)}+{max(0, y)}")

    # ------------------------------------------------------------ sidebar
    def _construir_sidebar(self) -> None:
        barra = ctk.CTkFrame(
            self.root, width=ANCHO_SIDEBAR, fg_color=FONDO_SIDEBAR, corner_radius=0
        )
        barra.grid(row=0, column=0, sticky="ns")
        barra.grid_propagate(False)
        barra.grid_columnconfigure(0, weight=1)
        barra.grid_rowconfigure(3, weight=1)

        marca = self._etiqueta(
            barra, "Smart Traffic", self.fuentes.titulo, TEXTO_TITULO
        )
        marca.grid(row=0, column=0, sticky="ew", padx=PAD_X, pady=(22, 18))
        self._tooltip(marca, "Control semafórico inteligente para Lima.")

        self._items: dict[str, ctk.CTkButton] = {}
        navegacion = (
            ("modo2", "Modo 2", "Simulación 2D de la intersección."),
            ("datos", "Datos", "Indicadores guardados, dashboard y exportación."),
        )
        for fila, (clave, texto, ayuda) in enumerate(navegacion, start=1):
            item = ctk.CTkButton(
                barra,
                text=texto,
                anchor="w",
                height=36,
                corner_radius=8,
                font=self.fuentes.boton,
                command=lambda c=clave: self.mostrar(c),
            )
            item.grid(row=fila, column=0, sticky="ew", padx=12, pady=3)
            self._tooltip(item, ayuda)
            self._items[clave] = item

        salir = ctk.CTkButton(
            barra,
            text="Salir",
            anchor="w",
            height=36,
            corner_radius=8,
            font=self.fuentes.boton,
            fg_color="transparent",
            hover_color=LINEA,
            text_color=TEXTO_ETIQUETA,
            command=self.root.destroy,
        )
        salir.grid(row=4, column=0, sticky="ew", padx=12, pady=(0, 18))
        self._tooltip(salir, "Cierra la aplicación.")

    def mostrar(self, clave: str) -> None:
        """Muestra una página y marca su ítem del sidebar como activo."""
        for nombre, pagina in self._paginas.items():
            if nombre == clave:
                pagina.grid(row=0, column=2, sticky="nsew")
            else:
                pagina.grid_remove()
        for nombre, item in self._items.items():
            activo = nombre == clave
            item.configure(
                fg_color=ACENTO if activo else "transparent",
                hover_color=ACENTO_HOVER if activo else LINEA,
                text_color=BLANCO if activo else TEXTO_ETIQUETA,
            )
        if clave == "datos":
            self.actualizar_datos()

    # ------------------------------------------------------------ página Modo 2
    def _construir_modo2(self) -> ctk.CTkFrame:
        pagina = ctk.CTkFrame(self.root, fg_color=FONDO_VENTANA, corner_radius=0)
        pagina.grid_columnconfigure(0, weight=1)
        pagina.grid_columnconfigure(1, weight=0, minsize=ANCHO_CONTROLES)
        pagina.grid_rowconfigure(1, weight=1)

        cabecera = ctk.CTkFrame(pagina, fg_color="transparent")
        cabecera.grid(
            row=0, column=0, columnspan=2, sticky="ew", padx=PAD_X, pady=(20, 0)
        )
        cabecera.grid_columnconfigure(0, weight=1)
        titulo = self._etiqueta(cabecera, "Modo 2", self.fuentes.titulo, TEXTO_TITULO)
        titulo.grid(row=0, column=0, sticky="w")
        self._tooltip(
            titulo,
            "Intersección de 8 carriles con 4 fases exclusivas, detección por "
            "zona y registro de cada ciclo en SQLite.",
        )
        iniciar = boton_principal(
            cabecera, "Iniciar", self._iniciar_modo2, self.fuentes.boton_fuerte
        )
        iniciar.grid(row=0, column=1, sticky="e")
        self._tooltip(
            iniciar,
            "Abre la simulación 2D con estas opciones. Pulsa Q o ESC para volver.",
        )

        self._construir_previa(pagina)
        lateral = ctk.CTkFrame(pagina, fg_color="transparent", width=ANCHO_CONTROLES)
        lateral.grid(row=1, column=1, sticky="nsew", padx=(0, PAD_X), pady=PAD_Y)
        lateral.grid_columnconfigure(0, weight=1)
        self._construir_controles(lateral)
        self._construir_teclas(lateral)
        return pagina

    def _construir_previa(self, pagina: ctk.CTkFrame) -> None:
        caja = tarjeta(pagina)
        caja.grid(row=1, column=0, sticky="nsew", padx=PAD_X, pady=PAD_Y)
        caja.grid_columnconfigure(0, weight=1)
        caja.grid_rowconfigure(1, weight=1)

        cabecera = ctk.CTkFrame(caja, fg_color="transparent")
        cabecera.grid(
            row=0, column=0, sticky="ew", padx=PAD_IN_X, pady=(PAD_IN_Y + 2, 0)
        )
        cabecera.grid_columnconfigure(0, weight=1)
        encabezado = self._etiqueta(
            cabecera, "Vista previa", self.fuentes.encabezado, TEXTO_ENCABEZADO
        )
        encabezado.grid(row=0, column=0, sticky="w")
        self._tooltip(
            encabezado,
            "Captura de la escena tras 8 s de tráfico con el escenario elegido. "
            "La simulación real se abre con Iniciar.",
        )
        actualizar = boton_secundario(
            cabecera,
            "Actualizar",
            self.actualizar_vista_previa,
            PASTEL_AZUL,
            self.fuentes.etiqueta,
        )
        actualizar.grid(row=0, column=1, sticky="e")
        self._tooltip(actualizar, "Genera otra vista previa con las opciones.")

        self._marco_previa = ctk.CTkFrame(caja, fg_color="transparent")
        self._marco_previa.grid(
            row=1, column=0, sticky="nsew", padx=PAD_IN_X, pady=(PAD_IN_Y, PAD_IN_Y + 4)
        )
        self._previa = ctk.CTkLabel(
            self._marco_previa,
            text="Cargando",
            text_color=TEXTO_TENUE,
            font=self.fuentes.etiqueta,
        )
        self._previa.place(relx=0.5, rely=0.5, anchor="center")
        self._marco_previa.bind("<Configure>", self._programar_ajuste, add="+")

    def _construir_controles(self, lateral: ctk.CTkFrame) -> None:
        caja = tarjeta(lateral)
        caja.grid(row=0, column=0, sticky="ew", pady=(0, PAD_Y))
        caja.grid_columnconfigure(0, weight=1)
        encabezado = self._etiqueta(
            caja, "Simulación", self.fuentes.encabezado, TEXTO_ENCABEZADO
        )
        encabezado.grid(
            row=0, column=0, sticky="ew", padx=PAD_IN_X, pady=(PAD_IN_Y + 2, 4)
        )
        self._tooltip(encabezado, "Opciones con las que se abre el Modo 2.")

        def campo(fila: int, texto: str, ayuda: str) -> None:
            etiqueta = self._etiqueta(caja, texto)
            etiqueta.grid(row=fila, column=0, sticky="ew", padx=PAD_IN_X, pady=(6, 0))
            self._tooltip(etiqueta, ayuda)

        campo(1, "Tráfico", "Llegadas por minuto en cada sentido. Teclas 1 a 4.")
        self._escenario = ctk.CTkOptionMenu(
            caja,
            values=list(ESCENARIOS.values()),
            fg_color=PASTEL_AZUL[0],
            button_color=PASTEL_AZUL[1],
            button_hover_color="#BFDBFE",
            text_color=TEXTO_ENCABEZADO,
            dropdown_fg_color=TARJETA,
            dropdown_hover_color=PASTEL_AZUL[0],
            dropdown_text_color=TEXTO_ENCABEZADO,
            corner_radius=10,
            font=self.fuentes.etiqueta,
            dropdown_font=self.fuentes.etiqueta,
            command=lambda _v: self.actualizar_vista_previa(),
        )
        self._escenario.set(ESCENARIOS.get(self._opciones.escenario, "Medio"))
        self._escenario.grid(row=2, column=0, sticky="ew", padx=PAD_IN_X, pady=(4, 4))

        campo(
            3,
            "Control",
            "Adaptativo calcula el verde con la cola detectada (15 a 60 s). "
            "Fijo da 30 s. Tecla M.",
        )
        self._modo = ctk.CTkSegmentedButton(
            caja,
            values=list(MODOS.values()),
            selected_color=ACENTO,
            selected_hover_color=ACENTO_HOVER,
            unselected_color=CHIP,
            unselected_hover_color=LINEA,
            fg_color=CHIP,
            text_color=TEXTO_ENCABEZADO,
            corner_radius=8,
            font=self.fuentes.etiqueta,
            command=self._pintar_modo,
        )
        self._modo.set(MODOS.get(self._opciones.modo, "Adaptativo"))
        self._modo.grid(row=4, column=0, sticky="ew", padx=PAD_IN_X, pady=(4, 4))
        self._pintar_modo(self._modo.get())

        campo(5, "Semilla", "Número para repetir el mismo tráfico. Vacío: aleatorio.")
        validar = (self.root.register(lambda v: v == "" or v.isdigit()), "%P")
        self._semilla = ctk.CTkEntry(
            caja,
            placeholder_text="Aleatoria",
            fg_color=TARJETA,
            border_color=LINEA,
            border_width=1,
            corner_radius=8,
            text_color=TEXTO_ENCABEZADO,
            placeholder_text_color=TEXTO_TENUE,
            font=self.fuentes.etiqueta,
            validate="key",
            validatecommand=validar,
        )
        if self._opciones.semilla is not None:
            self._semilla.insert(0, str(self._opciones.semilla))
        self._semilla.grid(row=6, column=0, sticky="ew", padx=PAD_IN_X, pady=(4, 4))

        self._yolo = ctk.CTkSwitch(
            caja,
            text="YOLO",
            progress_color=ACENTO,
            button_color=BLANCO,
            button_hover_color=CHIP,
            fg_color=LINEA,
            text_color=TEXTO_ETIQUETA,
            font=self.fuentes.etiqueta,
        )
        if self._opciones.usar_yolo:
            self._yolo.select()
        self._yolo.grid(
            row=7, column=0, sticky="w", padx=PAD_IN_X, pady=(10, PAD_IN_Y + 4)
        )
        self._tooltip(
            self._yolo,
            "Fusiona la detección calibrada con YOLOv8 si está instalado. "
            "Desactivado arranca más rápido.",
        )

    def _pintar_modo(self, valor: str) -> None:
        """Texto blanco sobre el segmento activo, oscuro en el resto."""
        for texto, boton in self._modo._buttons_dict.items():  # noqa: SLF001
            boton.configure(text_color=BLANCO if texto == valor else TEXTO_ENCABEZADO)

    def _construir_teclas(self, lateral: ctk.CTkFrame) -> None:
        caja = tarjeta(lateral)
        caja.grid(row=1, column=0, sticky="ew")
        caja.grid_columnconfigure((1, 3), weight=1)
        encabezado = self._etiqueta(
            caja, "Teclas", self.fuentes.encabezado, TEXTO_ENCABEZADO
        )
        encabezado.grid(
            row=0,
            column=0,
            columnspan=4,
            sticky="ew",
            padx=PAD_IN_X,
            pady=(PAD_IN_Y + 2, 4),
        )
        self._tooltip(encabezado, "Controles dentro de la ventana de simulación.")
        filas = (len(TECLAS) + 1) // 2
        for indice, (tecla, texto, ayuda) in enumerate(TECLAS):
            fila, par = 1 + indice % filas, indice // filas
            abajo = PAD_IN_Y + 4 if fila == filas else 3
            chip = ctk.CTkLabel(
                caja,
                text=tecla,
                fg_color=CHIP,
                corner_radius=6,
                text_color=TEXTO_ENCABEZADO,
                font=self.fuentes.etiqueta,
                width=52,
                height=24,
            )
            chip.grid(
                row=fila,
                column=par * 2,
                sticky="w",
                padx=(PAD_IN_X if par == 0 else 4, 8),
                pady=(3, abajo),
            )
            etiqueta = self._etiqueta(caja, texto)
            etiqueta.grid(
                row=fila,
                column=par * 2 + 1,
                sticky="ew",
                padx=(0, PAD_IN_X if par == 1 else 4),
                pady=(3, abajo),
            )
            for widget in (chip, etiqueta):
                self._tooltip(widget, ayuda)

    # ------------------------------------------------------------ vista previa
    def opciones(self) -> OpcionesModo2:
        """Opciones elegidas en los controles."""
        escenario = next(
            (k for k, v in ESCENARIOS.items() if v == self._escenario.get()),
            settings.SIM_ESCENARIO_INICIAL,
        )
        modo = next(
            (k for k, v in MODOS.items() if v == self._modo.get()),
            settings.MODO_INICIAL,
        )
        texto = self._semilla.get().strip()
        return OpcionesModo2(
            escenario=escenario,
            modo=modo,
            semilla=int(texto) if texto.isdigit() else None,
            usar_yolo=bool(self._yolo.get()),
        )

    def actualizar_vista_previa(self) -> None:
        """Genera la vista previa en un hilo para no congelar la interfaz."""
        if self._generar_vista_previa is None:
            self._previa.configure(text="Sin vista previa", image=None)
            return
        self._pedido_previa += 1
        pedido = self._pedido_previa
        opciones = self.opciones()
        generar = self._generar_vista_previa
        if self._imagen_previa is None:
            self._previa.configure(text="Cargando")

        def trabajo() -> None:
            try:
                bgr = generar(opciones.escenario, opciones.semilla)
                rgb = np.ascontiguousarray(bgr[:, :, ::-1])
                self._resultados.put((pedido, Image.fromarray(rgb)))
            except Exception as exc:  # noqa: BLE001 - se muestra en la tarjeta
                self._resultados.put((pedido, exc))

        threading.Thread(target=trabajo, name="VistaPrevia", daemon=True).start()

    def _revisar_resultados(self) -> None:
        try:
            while True:
                pedido, resultado = self._resultados.get_nowait()
                if pedido != self._pedido_previa:
                    continue
                if isinstance(resultado, Exception):
                    logger.warning("Vista previa no disponible: %s", resultado)
                    self._previa.configure(text="Sin vista previa", image=None)
                    self._imagen_previa = None
                else:
                    self._imagen_previa = resultado
                    self._ajustar_previa()
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(100, self._revisar_resultados)

    def _programar_ajuste(self, _evento: tk.Event | None = None) -> None:
        if self._ajuste_programado is not None:
            self.root.after_cancel(self._ajuste_programado)
        self._ajuste_programado = self.root.after(80, self._ajustar_previa)

    def _ajustar_previa(self) -> None:
        """Escala la imagen al espacio disponible manteniendo la proporción."""
        self._ajuste_programado = None
        if self._imagen_previa is None:
            return
        escala = ctk.ScalingTracker.get_widget_scaling(self._marco_previa)
        ancho = self._marco_previa.winfo_width() / escala
        alto = self._marco_previa.winfo_height() / escala
        if ancho < 40 or alto < 40:
            return
        origen_ancho, origen_alto = self._imagen_previa.size
        factor = min(ancho / origen_ancho, alto / origen_alto)
        tamano = (int(origen_ancho * factor), int(origen_alto * factor))
        imagen = ctk.CTkImage(light_image=self._imagen_previa, size=tamano)
        self._previa.configure(image=imagen, text="")

    # ------------------------------------------------------------ página Datos
    def _construir_datos(self) -> ctk.CTkFrame:
        pagina = ctk.CTkFrame(self.root, fg_color=FONDO_VENTANA, corner_radius=0)
        pagina.grid_columnconfigure(0, weight=1)
        pagina.grid_rowconfigure(2, weight=1)

        cabecera = ctk.CTkFrame(pagina, fg_color="transparent")
        cabecera.grid(row=0, column=0, sticky="ew", padx=PAD_X, pady=(20, 0))
        cabecera.grid_columnconfigure(0, weight=1)
        titulo = self._etiqueta(cabecera, "Datos", self.fuentes.titulo, TEXTO_TITULO)
        titulo.grid(row=0, column=0, sticky="w")
        self._tooltip(titulo, "Resumen de todos los ciclos guardados en SQLite.")
        self._aviso = self._etiqueta(cabecera, "", color=TEXTO_SUAVE)
        self._aviso.grid(row=0, column=1, sticky="e", padx=(0, 12))
        botones: Sequence[tuple[str, Accion, tuple[str, str], str]] = (
            (
                "Actualizar",
                self.actualizar_datos,
                PASTEL_AZUL,
                "Vuelve a leer la base.",
            ),
            (
                "Exportar",
                self._exportar,
                PASTEL_VERDE,
                "Guarda el detalle de ciclos en un archivo CSV.",
            ),
            (
                "Dashboard",
                self._abrir_dashboard,
                PASTEL_VIOLETA,
                "Abre los gráficos de Streamlit en el navegador.",
            ),
        )
        for columna, (texto, comando, colores, ayuda) in enumerate(botones, start=2):
            boton = boton_secundario(
                cabecera, texto, comando, colores, self.fuentes.etiqueta
            )
            boton.grid(row=0, column=columna, padx=(8, 0))
            self._tooltip(boton, ayuda)

        indicadores = ctk.CTkFrame(pagina, fg_color="transparent")
        indicadores.grid(row=1, column=0, sticky="ew", padx=PAD_X - 6, pady=PAD_Y)
        definiciones = (
            ("ciclos", "Ciclos", "Fases verdes cerradas y guardadas."),
            ("vehiculos", "Vehículos", "Suma de las colas detectadas por ciclo."),
            (
                "espera_promedio_seg",
                "Espera media",
                "Segundos de espera estimados por vehículo.",
            ),
            ("emergencias", "Emergencias", "Ciclos con prioridad de emergencia."),
        )
        self._valores: dict[str, ctk.CTkLabel] = {}
        for columna, (clave, texto, ayuda) in enumerate(definiciones):
            indicadores.grid_columnconfigure(columna, weight=1, uniform="kpi")
            caja = tarjeta(indicadores)
            caja.grid(row=0, column=columna, sticky="ew", padx=6)
            valor = self._etiqueta(caja, "0", self.fuentes.valor, TEXTO_TITULO)
            valor.pack(fill="x", padx=PAD_IN_X, pady=(PAD_IN_Y + 4, 0))
            nombre = self._etiqueta(caja, texto, color=TEXTO_SUAVE)
            nombre.pack(fill="x", padx=PAD_IN_X, pady=(0, PAD_IN_Y + 4))
            for widget in (caja, valor, nombre):
                self._tooltip(widget, ayuda)
            self._valores[clave] = valor

        self._tabla = tarjeta(pagina)
        self._tabla.grid(row=2, column=0, sticky="new", padx=PAD_X, pady=(0, PAD_Y))
        return pagina

    def actualizar_datos(self) -> None:
        """Relee KPIs y comparativa por modo desde la base de datos."""
        try:
            resumen = self._obtener_resumen()
        except Exception as exc:  # noqa: BLE001 - se informa en la vista
            logger.exception("No se pudo leer la base de datos")
            self._avisar("Sin acceso")
            resumen = {"kpis": {}, "comparativa": []}
            logger.debug("Detalle: %s", exc)
        kpis: Mapping[str, float] = resumen.get("kpis", {})
        for clave, etiqueta in self._valores.items():
            valor = kpis.get(clave, 0)
            texto = (
                f"{float(valor):.1f} s"
                if clave == "espera_promedio_seg"
                else f"{int(valor):,}".replace(",", " ")
            )
            etiqueta.configure(text=texto)
        self._pintar_tabla(resumen.get("comparativa", []))

    def _pintar_tabla(self, filas: Sequence[Mapping[str, Any]]) -> None:
        for hijo in self._tabla.winfo_children():
            hijo.destroy()
        encabezado = self._etiqueta(
            self._tabla, "Comparativa", self.fuentes.encabezado, TEXTO_ENCABEZADO
        )
        encabezado.grid(
            row=0, column=0, columnspan=5, sticky="ew", padx=PAD_IN_X, pady=(12, 6)
        )
        self._tooltip(
            encabezado,
            "Adaptativo frente a tiempo fijo con todos los ciclos guardados.",
        )
        columnas = (
            ("modo", "Modo", "Modo de control del semáforo."),
            ("ciclos", "Ciclos", "Fases verdes registradas."),
            ("espera_promedio_seg", "Espera", "Espera media por ciclo, en segundos."),
            ("verde_promedio_seg", "Verde", "Verde medio asignado, en segundos."),
            ("vehiculos_por_min", "Veh/min", "Vehículos atendidos por minuto."),
        )
        for indice in range(len(columnas)):
            self._tabla.grid_columnconfigure(indice, weight=1, uniform="tabla")
        for indice, (_clave, texto, ayuda) in enumerate(columnas):
            cabeza = self._etiqueta(self._tabla, texto, color=TEXTO_SUAVE)
            cabeza.grid(row=1, column=indice, sticky="ew", padx=PAD_IN_X, pady=4)
            self._tooltip(cabeza, ayuda)
        ctk.CTkFrame(self._tabla, height=1, fg_color=LINEA, corner_radius=0).grid(
            row=2, column=0, columnspan=len(columnas), sticky="ew", padx=PAD_IN_X
        )
        if not filas:
            self._etiqueta(self._tabla, "Sin datos", color=TEXTO_TENUE).grid(
                row=3,
                column=0,
                columnspan=len(columnas),
                sticky="ew",
                padx=PAD_IN_X,
                pady=(8, 14),
            )
            return
        for numero, fila in enumerate(filas, start=3):
            ultima = numero == len(filas) + 2
            for indice, (clave, _texto, _ayuda) in enumerate(columnas):
                valor = fila.get(clave, "")
                if clave == "modo":
                    texto = MODOS.get(str(valor), str(valor))
                elif clave == "ciclos":
                    texto = str(int(valor))
                else:
                    texto = f"{float(valor):.1f}"
                self._etiqueta(self._tabla, texto).grid(
                    row=numero,
                    column=indice,
                    sticky="ew",
                    padx=PAD_IN_X,
                    pady=(6, 14 if ultima else 2),
                )

    def _avisar(self, texto: str) -> None:
        """Mensaje breve junto a los botones (se borra a los 3 s)."""
        self._aviso.configure(text=texto)
        self.root.after(3000, lambda: self._aviso.configure(text=""))

    def _exportar(self) -> None:
        ruta = filedialog.asksaveasfilename(
            parent=self.root,
            title="Exportar",
            defaultextension=".csv",
            initialfile="ciclos_smart_traffic.csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not ruta:
            return
        try:
            filas = self._on_exportar(ruta)
        except Exception as exc:  # noqa: BLE001 - se informa al usuario
            logger.exception("No se pudo exportar")
            messagebox.showerror("Exportar", str(exc), parent=self.root)
            return
        self._avisar(f"{filas} filas")

    def _abrir_dashboard(self) -> None:
        try:
            self._on_dashboard()
        except Exception as exc:  # noqa: BLE001 - se informa al usuario
            logger.exception("No se pudo abrir el dashboard")
            messagebox.showerror("Dashboard", str(exc), parent=self.root)
            return
        self._avisar("Abriendo")

    # ------------------------------------------------------------ ejecución
    def _iniciar_modo2(self) -> None:
        """Oculta el launcher, ejecuta el Modo 2 y lo vuelve a mostrar."""
        if self._ocupado:
            return
        self._ocupado = True
        opciones = self.opciones()
        self.root.withdraw()
        self.root.update()
        error: Exception | None = None
        try:
            self._on_modo2(opciones)
        except Exception as exc:  # noqa: BLE001 - se informa al usuario
            logger.exception("Error en el Modo 2")
            error = exc
        finally:
            self._ocupado = False
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()
            self.actualizar_datos()
        if error is not None:
            messagebox.showerror("Modo 2", str(error), parent=self.root)

    def ejecutar(self) -> None:
        """Bucle principal de la interfaz."""
        self.root.mainloop()
