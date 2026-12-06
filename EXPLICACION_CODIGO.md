# Smart Traffic Lima: explicación del código

Sistema inteligente de control semafórico basado en visión computacional.
Simula una intersección de Lima vista desde arriba, detecta autos y buses en
cada acceso, decide cuánto verde dar a cada sentido y compara el control
**adaptativo** con un semáforo **fijo** convencional.

---

## 1. Arquitectura completa

```text
                           python main.py
                                 │
                                 ▼
        ┌──────────────────────────────────────────────────┐
        │ Launcher (customtkinter, estilo claro)           │ src/ui/launcher.py
        │ Sidebar: Modo 2 · Datos                          │
        │ Modo 2: vista previa + opciones + Iniciar        │
        │ Datos: KPIs, comparativa, Exportar, Dashboard    │
        └──────────────┬─────────────────────────┬─────────┘
                       │ Iniciar                 └─► streamlit run dashboard/app.py
                       ▼
        ┌──────────────────────────────────────────────────┐
        │ MODO 2: SIMULACIÓN AÉREA 2D (ventana OpenCV)     │
        │ src/simulation/intersection_sim.py               │
        │ 8 carriles · giros Bézier · cámara zoom/paneo    │
        │ Llegadas Poisson ─► física de seguimiento        │
        │            │                                     │
        │            ▼                                     │
        │ CAPA LIMPIA (fondo estático + vehículos)         │
        │            │                                     │
        │            ▼                                     │
        │ CalibratedSceneDetector (híbrido)                │
        │  fondo − capa → blobs → bbox (+ YOLO opcional)   │
        └────────────┬─────────────────────────────────────┘
                     │ list[Detection]
                     ▼
        ┌───────────────────────────────────┐
        │ ROISnapshotTracker + SpeedEstimator│ src/vision/tracker.py
        │  máx. IDs únicos en ventana de 3 s │
        └─────────────────┬─────────────────┘
                          │ dict[sentido, Conteo]
                          ▼
        ┌───────────────────────────────────┐
        │ FourPhaseController (FSM pura)    │ src/controller/traffic_logic.py
        │ VERDE_NS→…→AMARILLO_EO            │
        │ calcular_verde() con clamp 15–60  │
        │ emergencia a la mayor cola · M    │
        └───────┬───────────────────┬───────┘
                │ EstadoCuatroFases │ CicloCerrado (verde→amarillo)
                ▼                   ▼
        ┌──────────────┐  ┌──────────────────────────────────┐
        │ HUD OpenCV   │  │ TrafficRepository                │
        │ renderer.py  │  │ 1 transacción = ciclo + vehículos│
        └──────────────┘  │ + métrica de espera              │
                          └────────────────┬─────────────────┘
                                           ▼
                          ┌──────────────────────────────────┐
                          │ SQLite  data/traffic_system.db   │
                          │ PRAGMA journal_mode=WAL          │
                          └────────────────┬─────────────────┘
                                           │ lectura (mode=ro)
                                           ▼
                          ┌──────────────────────────────────┐
                          │ Dashboard Streamlit              │
                          │ dashboard/app.py                 │
                          └──────────────────────────────────┘
```

**Principio de diseño:** la FSM no sabe nada de OpenCV ni de SQLite. Recibe
conteos, avanza el tiempo y emite estados y ciclos cerrados. Así se prueba con
`pytest` sin ventanas, y la simulación y el script de datos demo comparten la
misma lógica.

---

## 2. Guía archivo por archivo

### Configuración

| Archivo | Qué hace |
|---|---|
| `requirements.txt` | Versiones fijadas: ultralytics, lap (ByteTrack), OpenCV, numpy, customtkinter, Pillow, streamlit, pandas, altair, pytest, black y flake8. |
| `.flake8` / `pyproject.toml` | `max-line-length = 88`; black con `line-length = 88`; pytest con `pythonpath = ["."]`. |
| `config/settings.py` | Única fuente de constantes: rutas, YOLO, fórmula (pesos 2.5 / 5.0, base 5, clamp 15–60), amarillo 3 s, fijo 30 s, emergencia 15 s, colores, teclas y todos los parámetros del simulador 2D (mundo, carriles, giros, cámara, escenarios de tráfico). |

### Base de datos

**`src/database/connection.py`**
- `get_connection()` abre la base con `PRAGMA journal_mode=WAL`, `foreign_keys=ON` y `busy_timeout=5000`. Con `read_only=True` abre la URI `file:...?mode=ro`, que usa el dashboard.
- `init_db()` crea las 4 tablas con `CHECK` (modo `ADAPTATIVO`/`FIJO`, evento `NORMAL`/`EMERGENCY_OVERRIDE`, conteos no negativos) e índices. Es idempotente.
- **Por qué WAL:** las escrituras van a un archivo `-wal` aparte y los lectores siguen viendo la última versión confirmada, así la simulación inserta ciclos mientras Streamlit lee sin errores `database is locked`.

**`src/database/repository.py`**
- `inicializar_calles()` hace un upsert por nombre. El Modo 2 registra 4 sentidos: «Sim. AV. A (N→S)», «Sim. AV. A (S→N)», «Sim. AV. B (O→E)» y «Sim. AV. B (E→O)». El script demo usa «Sim. Avenida A/B».
- `guardar_ciclo()` inserta **en una sola transacción** las filas de `ciclo_semaforo`, `registro_vehiculos` y `metricas_espera`. Si algo falla, SQLite revierte todo y la simulación sigue.
- Consultas: `ciclos_detalle()`, `vehiculos_por_hora()`, `espera_acumulada()`, `emergencias_por_calle()`, `comparativa_modos()` y `resumen_kpis()`. El launcher usa las dos últimas en la vista Datos.

### Lógica semafórica: `src/controller/traffic_logic.py`

- **`calcular_verde(autos, buses)`**: `clamp(autos·2.5 + buses·5.0 + 5, 15, 60)`. Casos: 0 → 15, 3 → 15, 10 → 30, 30 → 60, 5 autos + 2 buses → 27.5.
- **`FourPhaseController`** (Modo 2): 4 fases exclusivas, una por sentido: `VERDE_NS → AMARILLO_NS → VERDE_SN → AMARILLO_SN → VERDE_OE → AMARILLO_OE → VERDE_EO → AMARILLO_EO`. Mientras un sentido está en verde o amarillo, los otros 3 están en rojo.
  - El verde de cada sentido se calcula con el snapshot de su ROI al empezar.
  - **Modo (`M`):** `ADAPTATIVO` usa la fórmula y `FIJO` da 30 s.
  - **Emergencia (`E`):** el sentido en verde pasa a 3 s de amarillo y el sentido en rojo con **mayor cola** recibe 15 s (`EMERGENCY_OVERRIDE`). Luego se reanuda el orden. Un segundo `E` durante la emergencia se ignora.
  - Cada `CicloCerrado` usa el código del sentido como `calle` y guarda el rojo real que lo precedió.
- **`TrafficController`**: FSM de 2 fases (`VERDE_A → AMARILLO_A → VERDE_B → AMARILLO_B`) con rojo simétrico. La usa el script de datos demo y sus pruebas.
- `CicloCerrado.espera_promedio_seg = segundos_rojo / 2` (llegadas uniformes durante el rojo).

### Visión: `src/vision/`

**`detector.py`**
- Contrato común: `Detection(bbox, clase, conf, track_id, calle, velocidad_kmh=0.0)`.
- `CalibratedSceneDetector` (**híbrido documentado**): resta el fondo vacío a la **capa limpia** (fondo estático + vehículos, sin HUD ni semáforos), aplica apertura y cierre morfológicos, toma los contornos externos y su `boundingRect`. Así cada caja encierra exactamente una carrocería, incluso rotada en un giro, y nunca aparece sobre árboles, edificios, pasos de cebra o líneas. La clase la pone YOLO si reconoce el blob (IoU ≥ 0.45); si no, se calibra por tamaño (lado mayor ≥ 48 px = bus).
- `VehicleDetector`: YOLOv8n + ByteTrack (clases COCO 2 y 5, `imgsz=640`). El Modo 2 lo usa solo como clasificador opcional.
- Encuadre estricto: caja recortada al frame, área y proporción plausibles, y **punto inferior-central** dentro del polígono ROI (`cv2.pointPolygonTest`).

**`tracker.py`**
- `ROISnapshotTracker`: por sentido, el **máximo** de autos y buses únicos en los **últimos 3 s**, más cruces y flujo por minuto.
- `SpeedEstimator`: desplazamiento del punto inferior-central en 1 s, suavizado con EMA (α = 0.35), convertido con `SIM_METROS_POR_PIXEL = 0.15` (un auto de 4.5 m ocupa unos 30 px).
- `CentroidTracker`: IDs estables por cercanía de centroides.

### Simulación y UI

| Archivo | Qué hace |
|---|---|
| `src/simulation/intersection_sim.py` | Modo 2. Mundo de 1500×1150 px con 2 carriles por sentido (8 en total), señalización, veredas, edificios y parques pre-renderizados una sola vez. El carril exterior va recto o gira a la derecha y el interior recto o a la izquierda, con curvas Bézier cúbicas e intermitente. Cada vehículo respeta al de adelante en todos los carriles que ocupa (también al incorporarse) y la línea de pare según su luz. Cámara con zoom 0.7x–2.4x (rueda, `+`/`-`), paneo (arrastre, flechas) y `C`/`0` para centrar; el panel lateral es fijo. |
| `src/simulation/renderer.py` | Utilidades de dibujo OpenCV que usa la vista 2D: texto sin tildes, semáforos, polígonos translúcidos y cajas de detección. |
| `src/ui/launcher.py` | Launcher en customtkinter con estilo claro: sidebar de 220 px (Modo 2, Datos, Salir), tarjetas blancas con borde sutil, acción principal en índigo y botones secundarios en tonos pastel. Textos de 1 a 3 palabras; las explicaciones están en tooltips (`Tooltip`, un `CTkToplevel` oscuro con esquinas redondeadas). La vista Modo 2 muestra una vista previa de la escena, las opciones (tráfico, control, semilla, YOLO) y las teclas; la vista Datos muestra KPIs, la comparativa por modo, `Exportar` (CSV) y `Dashboard`. |
| `main.py` | Conecta el launcher con la simulación, la base de datos y el dashboard. Acepta `--modo 2`, `--escenario`, `--semilla`, `--sin-yolo` y `--db`. |

### Datos, dashboard y tests

| Archivo | Qué hace |
|---|---|
| `scripts/seed_demo_data.py` | Simula días completos (06:00 a 22:00) con colas reales, horas punta y emergencias, usando la misma FSM y el mismo repositorio. Alterna días `ADAPTATIVO` y `FIJO`. |
| `dashboard/app.py` | Streamlit en solo lectura con refresco cada 5 s y filtros por calle, fecha y modo: KPIs, comparativa, vehículos por hora, espera acumulada y emergencias. |
| `tests/test_traffic_logic.py` | Fórmula, límites, prioridad de bus, fases, rojo simétrico, modo fijo y emergencias de la FSM de 2 fases. |
| `tests/test_cuatro_fases.py` | Orden de las 4 fases, exclusión mutua, amarillo de 3 s, verde adaptativo y fijo, emergencia a la mayor cola y ciclos por sentido. |
| `tests/test_repository.py` | WAL, claves foráneas, esquema, transacción atómica, filtros y agregados del dashboard. |

---

## 3. Comandos

### Instalación (Windows, macOS o Linux; Python 3.10 a 3.13)

```bash
python -m venv venv
# Windows:  venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate
pip install -r requirements.txt
```

- El modelo `yolov8n.pt` se descarga solo la primera vez (o cópialo a `models/yolov8n.pt`). Sin `ultralytics`, el Modo 2 usa solo la detección calibrada.
- En Linux, tkinter se instala aparte: `sudo apt install python3-tk`.
- La fuente preferida es Plus Jakarta Sans o Inter; si no están instaladas se usa SF Pro Text (macOS), Segoe UI (Windows) o la fuente del sistema.

### Ejecución

```bash
python main.py                                   # launcher
python main.py --modo 2 --escenario ASIMETRICO --semilla 7
python main.py --modo 2 --sin-yolo               # solo detección calibrada

python scripts/seed_demo_data.py --reset         # datos demo (4 días)
streamlit run dashboard/app.py                   # dashboard en http://localhost:8501
```

Teclas en la simulación: `M` adaptativo/fijo · `E` emergencia · `P` pausa ·
`R` reiniciar · `1` a `4` tráfico · rueda o `+`/`-` zoom · flechas o arrastre
para mover · `C`/`0` centrar · `Q` o `ESC` volver al launcher.

### Calidad

```bash
black src/ config/ tests/ scripts/ main.py dashboard/
flake8 src/ config/ tests/ scripts/ main.py dashboard/
pytest -q
```

---

## 4. Limitaciones conocidas

- Solo se detectan `car` y `bus`; motos, camiones y peatones quedan fuera del alcance.
- La espera `rojo / 2` es una estimación con llegadas uniformes. La espera real medida está en el panel del Modo 2.
- Los vehículos atendidos por minuto que se guardan en la base son una estimación a partir de la tasa de llegada. En el Modo 2, el valor en vivo cuenta los cruces reales.
- En Linux los tooltips tienen esquinas rectas: X11 no permite fondos de ventana transparentes. En Windows y macOS se ven redondeados.
- Con tráfico intenso y simétrico, el verde fijo de 30 s puede atender un poco más que el adaptativo, porque los ciclos cortos pierden más tiempo en amarillo.
